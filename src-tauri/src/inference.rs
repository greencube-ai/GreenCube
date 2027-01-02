use crate::llm_text::{AddBos, ModelText};
use std::num::NonZeroU32;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result};

use crate::draft_depth::{BlockDraftGate, DraftDepth};
use crate::routing::Route;
use llama_cpp_2::{
    context::{
        params::{KvCacheType, LlamaContextParams},
        session::{LlamaStateSeqFlags, SeqState},
        LlamaContext,
    },
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{params::LlamaModelParams, LlamaModel},
    sampling::LlamaSampler,
    token::{data::LlamaTokenData, data_array::LlamaTokenDataArray, LlamaToken},
};

// ── Reading the same words twice ────────────────────────────────────────────
//
// Every reply used to start from nothing: a fresh context, then the WHOLE
// prompt read again — system instructions, the kept history, the new message —
// before a single word came back. Measured on a 16 GB CPU-only PC on
// 2026-09-16: ~22 tokens a second of reading, so a 1,746-token prompt cost 80
// seconds. The user typed "😂😂😂", waited two and a half minutes, and got
// "ok". One token of writing, everything else re-reading what it had already
// read a minute earlier.
//
// The fix is to keep what the model already worked out. After a reply, the
// sequence state (its memory of every token so far) is captured. On the next
// message the new prompt usually starts with exactly the same tokens — same
// instructions, same history — so that state is restored, the part that
// differs is dropped, and only the genuinely new tokens are read.
//
// Kept honest by three rules:
//   * one entry, for the model currently loaded. Switching model or window
//     throws it away rather than restoring a state shaped for another model.
//   * a restore that fails for any reason falls back to reading everything,
//     exactly as before. llama.cpp's deserializer checks the shape itself.
//   * nothing is kept if the snapshot is large next to free memory, because a
//     Seed machine needs that memory more than it needs the speed.
struct PrefixCache {
    /// Identity of the loaded model. A pointer is enough: the state is only
    /// valid for the model instance that produced it, and it is discarded the
    /// moment a different one is in front of us.
    model_key: usize,
    n_ctx: u32,
    tokens: Vec<LlamaToken>,
    state: SeqState,
}

static PREFIX_CACHE: OnceLock<Mutex<Option<PrefixCache>>> = OnceLock::new();

/// Handle held inside `ResidentContext`: either a plain `LlamaContext` or an
/// MTP speculative context (target + shared-KV draft context) for Gemma 4 MTP.
enum ResidentHandle {
    Plain(LlamaContext<'static>),
    Mtp(llama_cpp_2::speculative::MtpSpeculative<'static>),
}

impl ResidentHandle {
    fn target_ctx(&self) -> &LlamaContext<'static> {
        match self {
            Self::Plain(ctx) => ctx,
            Self::Mtp(mtp) => mtp.target_context(),
        }
    }

    fn target_ctx_mut(&mut self) -> &mut LlamaContext<'static> {
        match self {
            Self::Plain(ctx) => ctx,
            Self::Mtp(mtp) => mtp.target_context_mut(),
        }
    }

    fn mtp_mut(&mut self) -> Option<&mut llama_cpp_2::speculative::MtpSpeculative<'static>> {
        match self {
            Self::Plain(_) => None,
            Self::Mtp(mtp) => Some(mtp),
        }
    }
}

/// Persistent main inference context kept warm between chat turns so we avoid
/// tearing down and reallocating Vulkan/CPU compute + KV buffers on every turn,
/// and avoid serializing/deserializing `SeqState` when the live KV cache already
/// holds the shared conversation prefix.
struct ResidentContext {
    handle: ResidentHandle,
    model_key: usize,
    n_ctx: u32,
    requested_n_ctx: u32,
    quantized_kv: bool,
    requested_qkv: bool,
    processor_only: bool,
    mtp_active: bool,
    live_tokens: Vec<LlamaToken>,
    way_points: Vec<WayPoint>,
}

/// A point inside what the live context has read that it can go back to, for engines that
/// cannot rewind. Only their running state is copied: the rest is still in the context.
/// So it stays small however long the chat is (50 MB for Qwen3.5 4B, where a whole copy
/// grows with every word and is refused when memory is short), and several fit.
struct WayPoint {
    /// Tokens read at this point.
    at: usize,
    state: SeqState,
}

/// Tokens read between two way points in a long prompt.
const WAY_POINT_EVERY: usize = 4_096;

/// A prompt with this much to read also gets a way point just before its end: the next
/// question about the same document parts there.
const LONG_READ: usize = 1_024;

/// The furthest way point inside the `shared` start of the new prompt, when it saves
/// clearly more reading than the `reused` tokens already there.
fn way_point_to_use(points: &[usize], shared: usize, reused: usize) -> Option<usize> {
    points.iter().copied().filter(|&at| at <= shared && at >= reused + MIN_PREFIX_REUSE).max()
}

/// Which way point to give up when they do not all fit: the one whose neighbours are
/// closest together, so the rest stay spread over the text. Never the newest.
fn way_point_to_drop(points: &[usize]) -> Option<usize> {
    let gap = |i: usize| points[i + 1] - if i == 0 { 0 } else { points[i - 1] };
    (0..points.len().saturating_sub(1)).min_by_key(|&i| gap(i))
}

/// Go back to way point `at`: its running state, and every later word forgotten.
fn return_to_way_point(
    ctx: &mut LlamaContext,
    points: &[WayPoint],
    at: usize,
    sliding_window: Option<usize>,
    can_rewind: bool,
) -> bool {
    let Some(point) = points.iter().find(|point| point.at == at) else {
        return false;
    };
    ctx.state_seq_set(&point.state, 0).is_ok()
        && matches!(ctx.clear_kv_cache_seq(Some(0), Some(at as u32), None), Ok(true))
        && ctx.kv_cache_seq_pos_max(0) == at as i32 - 1
        && prefix_intact(
            ctx.kv_cache_seq_pos_min(0),
            ctx.kv_cache_seq_pos_max(0),
            at,
            sliding_window,
            can_rewind,
        )
}

/// Short unrelated side calls (for example, a coding agent requesting a chat
/// title or short summary right after a long turn) should run in a tiny
/// temporary context instead of wiping a long live resident KV cache.
const SIDE_CALL_MIN_RESIDENT_TOKENS: usize = 2_048;
const SIDE_CALL_MAX_PROMPT_TOKENS: usize = 1_024;
const SIDE_CALL_MAX_TOTAL_TOKENS: usize = 4_096;

fn should_preserve_resident_for_side_call(
    live_tokens: &[LlamaToken],
    prompt_tokens: &[LlamaToken],
    max_tokens: u32,
) -> bool {
    live_tokens.len() >= SIDE_CALL_MIN_RESIDENT_TOKENS
        && prompt_tokens.len() <= SIDE_CALL_MAX_PROMPT_TOKENS
        && prompt_tokens.len().saturating_add(max_tokens as usize) <= SIDE_CALL_MAX_TOTAL_TOKENS
        && common_prefix_len(live_tokens, prompt_tokens) < MIN_PREFIX_REUSE
}

fn ephemeral_side_window(prompt_tokens: usize, max_tokens: u32) -> u32 {
    prompt_tokens
        .saturating_add(max_tokens as usize)
        .saturating_add(256)
        .clamp(1_024, SIDE_CALL_MAX_TOTAL_TOKENS) as u32
}

/// Whether `ResidentContext` should record lightweight `PARTIAL_ONLY` way points
/// during prefill: needed for both recurrent/hybrid models (`!can_rewind`) and
/// sliding-window models (`sliding_window.is_some()`), where a full snapshot can
/// exceed tight RAM budgets while `PARTIAL_ONLY` saves only the small window/state.
fn should_use_way_points(
    use_resident: bool,
    can_rewind: bool,
    sliding_window: Option<usize>,
) -> bool {
    use_resident && (!can_rewind || sliding_window.is_some())
}

/// Keep a way point after `at` tokens, within the memory all saved states share.
fn keep_way_point(ctx: &LlamaContext, points: &mut Vec<WayPoint>, at: usize) {
    if no_checkpoints() || points.last().is_some_and(|last| last.at >= at) {
        return;
    }
    let Ok(state) = ctx.state_seq_get(0, LlamaStateSeqFlags::PARTIAL_ONLY) else {
        return;
    };
    points.push(WayPoint { at, state });
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let available = crate::hardware::available_memory_bytes(&sys) as usize;
    let others = total_snapshot_bytes();
    while !snapshot_fits_budget(others, 0, points.iter().map(|point| point.state.byte_len()).sum(), available).0 {
        let places: Vec<usize> = points.iter().map(|point| point.at).collect();
        match way_point_to_drop(&places) {
            Some(index) => drop(points.remove(index)),
            None => {
                points.clear();
                return;
            }
        }
    }
}

/// Pure reuse predicate for `ResidentContext`.
///
/// Reuses a stepped-down or KV-fallback context when the caller is still asking
/// for the same `(requested_n_ctx, requested_qkv)` (avoiding recreating a doomed
/// context on every turn), while immediately shrinking if `want_window` drops
/// below the live `cached_n_ctx`.
#[allow(clippy::too_many_arguments)]
fn resident_context_matches(
    cached_model_key: usize,
    cached_n_ctx: u32,
    cached_requested_n_ctx: u32,
    cached_requested_qkv: bool,
    cached_processor_only: bool,
    cached_mtp_active: bool,
    want_model_key: usize,
    want_window: u32,
    want_qkv: bool,
    want_cpu: bool,
    want_mtp: bool,
) -> bool {
    cached_model_key == want_model_key
        && cached_requested_qkv == want_qkv
        && cached_processor_only == want_cpu
        && cached_mtp_active == want_mtp
        && (cached_n_ctx == want_window
            || (cached_requested_n_ctx == want_window && cached_n_ctx <= want_window))
}

// SAFETY: A llama.cpp context may be used from any thread, one at a time;
// the Mutex around ResidentContext enforces exclusive access, and LoadedModel::drop
// + clear_mtp_draft_model() + forget_prefix_cache() always drop ResidentContext
// before its LlamaModel and any companion MTP draft LlamaModel.
unsafe impl Send for ResidentContext {}

static RESIDENT_CONTEXT: OnceLock<Mutex<Option<ResidentContext>>> = OnceLock::new();

fn resident_context() -> &'static Mutex<Option<ResidentContext>> {
    RESIDENT_CONTEXT.get_or_init(|| Mutex::new(None))
}

struct MtpDraftSlot {
    target_model_sig: (u64, i32),
    draft_model: Box<LlamaModel>,
    on_gpu: bool,
    kind: llama_cpp_2::speculative::SpeculativeKind,
}

// SAFETY: `LlamaModel` is immutable once loaded; guarded by Mutex and always
// dropped AFTER `RESIDENT_CONTEXT` via `clear_mtp_draft_model()`.
unsafe impl Send for MtpDraftSlot {}

static MTP_DRAFT_MODEL: OnceLock<Mutex<Option<MtpDraftSlot>>> = OnceLock::new();

fn mtp_draft_slot() -> &'static Mutex<Option<MtpDraftSlot>> {
    MTP_DRAFT_MODEL.get_or_init(|| Mutex::new(None))
}

pub(crate) fn mtp_enabled() -> bool {
    !cfg!(test)
        && !is_force_processor_only()
        && !crate::engine_tuning::helper_off()
}

/// Normalize a GGUF filename into lowercase alphanumeric tokens for general
/// family + size companion matching (works for Gemma 4, Qwen 3.5/3.6/3.8/4,
/// Llama 3.x, LFM 2.5, and any user-brought GGUF without hardcoded model lists).
fn model_identity_tokens(filename: &str) -> (Option<&'static str>, Option<String>) {
    let lower = filename.to_ascii_lowercase();
    let family = if lower.contains("gemma-4") || lower.contains("gemma4") {
        Some("gemma4")
    } else if lower.contains("gemma-3") || lower.contains("gemma3") {
        Some("gemma3")
    } else if lower.contains("qwen4") || lower.contains("qwen-4") {
        Some("qwen4")
    } else if lower.contains("qwen3.8")
        || lower.contains("qwen-3.8")
        || lower.contains("qwen38")
        || lower.contains("qwen-38")
    {
        Some("qwen3.8")
    } else if lower.contains("qwen3.6")
        || lower.contains("qwen-3.6")
        || lower.contains("qwen36")
        || lower.contains("qwen-36")
    {
        Some("qwen3.6")
    } else if lower.contains("qwen3.5")
        || lower.contains("qwen-3.5")
        || lower.contains("qwen35")
        || lower.contains("qwen-35")
    {
        Some("qwen3.5")
    } else if lower.contains("qwen3") || lower.contains("qwen-3") {
        Some("qwen3")
    } else if lower.contains("llama-3.3")
        || lower.contains("llama3.3")
        || lower.contains("llama33")
    {
        Some("llama3.3")
    } else if lower.contains("llama-3.2")
        || lower.contains("llama3.2")
        || lower.contains("llama32")
    {
        Some("llama3.2")
    } else if lower.contains("llama-3.1")
        || lower.contains("llama3.1")
        || lower.contains("llama31")
    {
        Some("llama3.1")
    } else if lower.contains("lfm3") || lower.contains("lfm-3") {
        Some("lfm3")
    } else if lower.contains("lfm2.5")
        || lower.contains("lfm-2.5")
        || lower.contains("lfm25")
        || lower.contains("lfm-25")
    {
        Some("lfm2.5")
    } else if lower.contains("muse-glimmer") || lower.contains("muse_glimmer") || lower.contains("glimmer") {
        Some("muse-glimmer")
    } else if lower.contains("inkling-2") || lower.contains("inkling2") {
        Some("inkling2")
    } else if lower.contains("ornith") {
        Some("ornith")
    } else if lower.contains("deepseek") {
        Some("deepseek")
    } else if lower.contains("glm-5") || lower.contains("glm5") {
        Some("glm5")
    } else {
        None
    };

    // Extract parameter-size token such as "e2b", "e4b", "4b", "9b", "12b", "26b", "27b", "31b", "35b".
    let size = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .find(|tok| {
            let bytes = tok.as_bytes();
            if bytes.len() < 2 || *bytes.last().unwrap_or(&0) != b'b' {
                return false;
            }
            let body = &tok[..tok.len() - 1];
            let digits = body.strip_prefix('e').unwrap_or(body);
            !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        })
        .map(str::to_string);

    (family, size)
}

/// Whether CPU-only / integrated-graphics machines should enable block-diffusion
/// speculative drafters (DFlash/DFlash2) alongside `BlockDraftGate`.
/// Enabled automatically on PCs with >= 12 GiB RAM (measured +35% to +57% on 16 GB
/// ultrabooks and 2.9x to 4.3x on desktop CPUs; `BlockDraftGate` rests on plain chat).
pub(crate) fn allow_cpu_block_drafters(total_ram_bytes: u64, env_override: Option<&str>) -> bool {
    if let Some(raw) = env_override {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => return false,
            "1" | "on" | "true" => return true,
            _ => {}
        }
    }
    const MIN_RAM_BYTES: u64 = 12 * 1024 * 1024 * 1024;
    total_ram_bytes >= MIN_RAM_BYTES
}

pub(crate) fn cpu_block_drafters_enabled_here() -> bool {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    allow_cpu_block_drafters(
        sys.total_memory(),
        std::env::var("GREENCUBE_CPU_DFLASH").ok().as_deref(),
    )
}

/// Companion drafter preference rank (lower = preferred).
/// On discrete GPUs, block-diffusion DFlash2/DFlash and EAGLE-3 outpace sequential MTP;
/// on CPUs, only MTP is enabled by default until CPU block-diffusion wins are measured.
fn companion_kind_rank(lower_name: &str, prefer_gpu_drafters: bool) -> Option<u8> {
    if lower_name.contains("dflash2") {
        return prefer_gpu_drafters.then_some(0);
    }
    if lower_name.contains("dflash") || lower_name.contains("dspark") || lower_name.contains("lilicorr") {
        return prefer_gpu_drafters.then_some(1);
    }
    if lower_name.contains("eagle3") || lower_name.contains("eagle-3") {
        return prefer_gpu_drafters.then_some(2);
    }
    if lower_name.contains("mtp") {
        return Some(if prefer_gpu_drafters { 3 } else { 0 });
    }
    None
}

/// Find a companion speculative drafter GGUF (DFlash, DFlash2, EAGLE-3, or MTP)
/// beside `model_path` or in `MTP/`, `dflash/`, `eagle3/`, `draft/` subfolders.
pub(crate) fn speculative_companion_path(
    model_path: &str,
    prefer_gpu_drafters: bool,
) -> Option<std::path::PathBuf> {
    let path = std::path::Path::new(model_path);
    let fname = path.file_name()?.to_string_lossy().to_ascii_lowercase();
    let (target_family, target_size) = model_identity_tokens(&fname);
    let (Some(target_family), Some(target_size)) = (target_family, target_size) else {
        return None;
    };

    let dir = path.parent()?;
    // Windows NTFS is case-insensitive: scanning both `dflash` and `DFlash` (or `MTP` and `mtp`)
    // walks the same folder twice and lets ASCII uppercase sort ahead of the real folder name.
    let subdirs: &[&str] = if cfg!(windows) {
        &["dflash", "MTP", "eagle3", "draft"]
    } else {
        &["dflash", "DFlash", "MTP", "mtp", "eagle3", "draft"]
    };
    let mut search_dirs = Vec::with_capacity(1 + subdirs.len());
    search_dirs.push(dir.to_path_buf());
    for sub in subdirs {
        search_dirs.push(dir.join(sub));
    }
    let mut candidates: Vec<(u8, u8, std::path::PathBuf)> = Vec::new();
    for search_dir in search_dirs {
        let Ok(entries) = std::fs::read_dir(&search_dir) else { continue };
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() || p == path {
                continue;
            }
            let lower = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if !lower.ends_with(".gguf") {
                continue;
            }
            let Some(kind_rank) = companion_kind_rank(&lower, prefer_gpu_drafters) else {
                continue;
            };
            let (cand_family, cand_size) = model_identity_tokens(&lower);
            if cand_family != Some(target_family) || cand_size.as_deref() != Some(target_size.as_str()) {
                continue;
            }
            // Prefer compact Q4_0 / Q4_K / Q8_0 over bulky F16/BF16 when several exist.
            let quant_rank = if lower.contains("q4_0")
                || lower.contains("q4_k")
                || (!lower.contains("bf16") && !lower.contains("f16") && !lower.contains("q8"))
            {
                0
            } else if lower.contains("q8") {
                1
            } else {
                2
            };
            candidates.push((kind_rank, quant_rank, p));
        }
    }
    candidates.sort_by_key(|(kr, qr, p)| (*kr, *qr, p.clone()));
    candidates.into_iter().next().map(|(_, _, p)| p)
}

/// Find a companion speculative drafter GGUF beside `model_path` (backwards-compatible entry point).
pub(crate) fn mtp_companion_path(model_path: &str) -> Option<std::path::PathBuf> {
    speculative_companion_path(model_path, true)
}

/// Drop any cached resident context and any loaded MTP companion draft model (safe drop order).
pub(crate) fn clear_mtp_draft_model() {
    drop_resident_context();
    if let Ok(mut slot) = mtp_draft_slot().lock() {
        *slot = None;
    }
    if let Ok(mut learned) = DRAFT_DEPTH.lock() {
        *learned = None;
    }
    if let Ok(mut gate) = BLOCK_DRAFT_GATE.lock() {
        *gate = None;
    }
    if let Ok(mut cost) = DFLASH_COST_MODEL.lock() {
        *cost = None;
    }
    if let Ok(mut pld) = PURE_PLD_DEPTH.lock() {
        *pld = None;
    }
    if let Ok(mut corpus) = SESSION_PLD_CORPUS.lock() {
        *corpus = None;
    }
}

/// What the loaded engine and its helper have taught `DraftDepth` so far, kept
/// from one answer to the next: for the helper's guesses, and for the words copied
/// from the text so far.
static DRAFT_DEPTH: Mutex<Option<(DraftDepth, DraftDepth)>> = Mutex::new(None);
/// Learned `OFF` vs `HALF_BLOCK` vs `FULL_BLOCK` timings for parallel block drafters.
static BLOCK_DRAFT_GATE: Mutex<Option<BlockDraftGate>> = Mutex::new(None);
/// Live per-length verify cost model for entropy-sliced DFlash/DSpark verification.
static DFLASH_COST_MODEL: Mutex<Option<crate::dflash_slice::DFlashCostModel>> = Mutex::new(None);
/// Learned Prompt Lookup copy depth when no MTP/DFlash helper is loaded.
static PURE_PLD_DEPTH: Mutex<Option<DraftDepth>> = Mutex::new(None);
/// Persistent per-model cross-turn token corpus for PLD 2.0 (`GREENCUBE_PLD2=0|1`).
static SESSION_PLD_CORPUS: Mutex<Option<crate::pld_corpus::SessionCorpus>> = Mutex::new(None);

/// Where to place the companion MTP speculative drafter relative to the target model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MtpPlacement {
    /// Load companion drafter on GPU (target is on GPU and the Auto-Fit Ladder
    /// confirmed comfortable VRAM headroom).
    Gpu,
    /// Load companion drafter on CPU (target itself is running on CPU, so both
    /// share system RAM without cross-device copies).
    Cpu,
    /// Skip MTP completely: target is on GPU, but VRAM is too tight for GPU MTP,
    /// and putting a CPU drafter beside a GPU target forces cross-device PCIe
    /// sync on every token (measured 14.05 vs 25.32 tok/s and 8.6s vs 0.65s
    /// cold TTFT on RX 5700 XT with Cube 12B Compact).
    Skip,
}

fn decide_mtp_placement(
    target_on_gpu: bool,
    ladder_allows_gpu_mtp: bool,
) -> MtpPlacement {
    match (target_on_gpu, ladder_allows_gpu_mtp) {
        (true, true) => MtpPlacement::Gpu,
        (true, false) => MtpPlacement::Skip,
        // A fixed number of guesses made processors slower in chat, so the helper used
        // to stay off there. `DraftDepth` rests when guessing does not pay (Gemma E4B on
        // a Core Ultra 5 125U, 23 Dec 2026: chat -3 to +1%, corrections and JSON +80%).
        (false, _) => MtpPlacement::Cpu,
    }
}

/// Whether parallel block drafters (DFlash/DFlash2/DSpark) should be preferred over
/// sequential MTP for this target model:
/// - Under `-cmoe` + LRFU MoE caching, wide block drafters thrash host experts -> false.
/// - On sparse MoEs (e.g. Gemma 4 26B-A4B, Qwen 4 35B-A3B), verifying 8-16 tokens in one
///   pass activates 4-5x unique experts (17ms -> 50-80ms), whereas sequential MTP keeps
///   depth at 2-3 (~1.4x cost) and beats DFlash by +60-90% on plain chat while PLD handles
///   code bursts -> prefer sequential MTP (built-in NextN or external MTP) when present.
/// - On dense models (Qwen 3.5 4B/9B, Gemma 4 E4B/12B), 16-token verify reads weights once
///   -> DFlash stays #1 unless explicitly disabled.
fn prefer_block_drafter_for_model(
    is_moe: bool,
    moe_cache_active: bool,
    use_gpu: bool,
    cpu_block_enabled: bool,
    env_prefer_block: Option<&str>,
) -> bool {
    if moe_cache_active {
        return false;
    }
    if let Some(raw) = env_prefer_block {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" => return use_gpu || cpu_block_enabled,
            "0" | "off" | "false" => return false,
            _ => {}
        }
    }
    if is_moe {
        return false;
    }
    use_gpu || cpu_block_enabled
}

/// Auto-discover and load a companion MTP speculative draft model for `target_model`.
pub fn load_mtp_companion(
    backend: &'static LlamaBackend,
    target_model: &LlamaModel,
    model_path: &str,
    use_gpu: bool,
) {
    clear_mtp_draft_model();
    if !mtp_enabled() {
        return;
    }
    let moe_cache_active = crate::runtime::auto_moe_cache_fit_active();
    let is_moe = model_is_moe(target_model);
    let cpu_block = cpu_block_drafters_enabled_here();
    let env_prefer_block = std::env::var("GREENCUBE_MTP_PREFER_BLOCK").ok();
    let allow_block = prefer_block_drafter_for_model(
        is_moe,
        moe_cache_active,
        use_gpu,
        cpu_block,
        env_prefer_block.as_deref(),
    );
    // On sparse MoEs with built-in NextN MTP (e.g. Qwen 4 35B-A3B), prefer the zero-VRAM
    // built-in NextN MTP over external wide DFlash unless explicitly overridden.
    if is_moe && target_model.n_layer_nextn() > 0 && !allow_block {
        log::info!(
            "Using built-in NextN MTP ({} layer(s)) on sparse MoE instead of external block drafter",
            target_model.n_layer_nextn()
        );
        return;
    }
    // Prefer sequential MTP on sparse MoEs; if no sequential MTP companion exists on disk
    // and we are not under `-cmoe`, fall back to a block drafter (guarded by BlockDraftGate).
    let Some(draft_path) = speculative_companion_path(model_path, allow_block)
        .or_else(|| {
            (!allow_block && !moe_cache_active && (use_gpu || cpu_block))
                .then(|| speculative_companion_path(model_path, true))
                .flatten()
        })
    else {
        return;
    };
    let draft_kind = llama_cpp_2::speculative::SpeculativeKind::infer_from_gguf(&draft_path);
    let allowed = draft_kind.needs_mtp_context()
        || (!moe_cache_active && (use_gpu || (cpu_block && draft_kind.is_block_drafter())));
    if !allowed {
        log::info!(
            "Skipping speculative drafter {} ({}) (use_gpu={use_gpu}, moe_cache={moe_cache_active})",
            draft_path.file_name().unwrap_or_default().to_string_lossy(),
            draft_kind.label()
        );
        return;
    }
    let draft_str = draft_path.to_string_lossy();
    let placement = decide_mtp_placement(
        use_gpu,
        crate::runtime::gpu_mtp_allowed(),
    );
    let loaded: Option<(LlamaModel, bool)> = match placement {
        MtpPlacement::Skip => {
            log::info!(
                "Skipping MTP speculative drafter (target_on_gpu={use_gpu}, rung={})",
                crate::runtime::fit_rung().label()
            );
            return;
        }
        MtpPlacement::Gpu => {
            let gpu_params = LlamaModelParams::default().with_n_gpu_layers(999);
            match LlamaModel::load_from_file(backend, &draft_path, &gpu_params) {
                Ok(m) => Some((m, true)),
                Err(e) => {
                    log::warn!("MTP companion GPU load failed ({e}); skipping MTP to avoid CPU↔GPU sync: {draft_str}");
                    None
                }
            }
        }
        MtpPlacement::Cpu => {
            let cpu_params = LlamaModelParams::default().with_n_gpu_layers(0);
            match LlamaModel::load_from_file(backend, &draft_path, &cpu_params) {
                Ok(m) => Some((m, false)),
                Err(e) => {
                    log::warn!("MTP companion load failed ({e}): {draft_str}");
                    None
                }
            }
        }
    };
    if let Some((draft_model, on_gpu)) = loaded {
        if !llama_cpp_2::speculative::SpeculativeKind::is_compatible(target_model, &draft_model) {
            log::warn!(
                "Skipping speculative drafter {} ({}): vocabulary does not match loaded target model",
                draft_path.file_name().unwrap_or_default().to_string_lossy(),
                draft_kind.label()
            );
            return;
        }
        let target_model_sig = (target_model.size(), target_model.n_vocab());
        log::info!(
            "Speculative drafter loaded: {} (kind={}, gpu={on_gpu}, sig={:?})",
            draft_path.file_name().unwrap_or_default().to_string_lossy(),
            draft_kind.label(),
            target_model_sig
        );
        if let Ok(mut slot) = mtp_draft_slot().lock() {
            *slot = Some(MtpDraftSlot {
                target_model_sig,
                draft_model: Box::new(draft_model),
                on_gpu,
                kind: draft_kind,
            });
        }
    }
}

/// Whether a conversation is kept loaded between messages right now (in use counts as kept).
pub(crate) fn holds_resident_context() -> bool {
    resident_context().try_lock().map_or(true, |slot| slot.is_some())
}

/// Drop the cached resident context unconditionally (e.g. before explicit reset).
pub(crate) fn drop_resident_context() {
    if let Ok(mut slot) = resident_context().lock() {
        *slot = None;
    }
}

/// Drop the cached resident context ONLY when it borrows from `model_key`,
/// so dropping side copies (startup benchmarks, vision checks) never evicts
/// the main chat model's warm KV context.
pub(crate) fn drop_resident_context_for_model(model_key: usize) {
    if let Ok(mut slot) = resident_context().lock() {
        if slot.as_ref().is_some_and(|r| r.model_key == model_key) {
            *slot = None;
        }
    }
}

fn resident_context_enabled() -> bool {
    !cfg!(test)
        && !is_force_processor_only()
        && !std::env::var("GREENCUBE_NO_RESIDENT_CTX").is_ok_and(|v| v.trim() == "1")
}

/// Total bytes currently held across all in-RAM SeqState snapshots (PREFIX_CACHE + CHECKPOINT).
fn total_snapshot_bytes() -> usize {
    let prefix_bytes = prefix_cache()
        .lock()
        .ok()
        .and_then(|c| c.as_ref().map(|p| p.state.byte_len()))
        .unwrap_or(0);
    let ckpt_bytes = checkpoint()
        .lock()
        .ok()
        .map(|c| {
            c.base.as_ref().map_or(0, |p| p.state.byte_len())
                + c.recent.as_ref().map_or(0, |p| p.state.byte_len())
                + c.instructions.iter().map(|p| p.state.byte_len()).sum::<usize>()
        })
        .unwrap_or(0);
    prefix_bytes + ckpt_bytes
}

/// Tokens the last generation actually had to read, after reuse. The prompt
/// length alone stopped being the truth the moment reuse existed: a 1,023-token
/// prompt of which 1,005 were already known reads as "1,057 tokens a second",
/// and that number is not cosmetic — it is fed back into the prefill budget,
/// which would then believe this machine can afford far more history than it
/// can and hand itself a prompt it cannot read in time.
static LAST_TOKENS_READ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many prompt tokens the most recent generation read from scratch.
pub fn last_tokens_read() -> usize {
    LAST_TOKENS_READ.load(std::sync::atomic::Ordering::Relaxed)
}

fn prefix_cache() -> &'static Mutex<Option<PrefixCache>> {
    PREFIX_CACHE.get_or_init(|| Mutex::new(None))
}

/// A second snapshot, for engines that cannot rewind (see `reusable_prefix_len`):
/// the state at the point where the last two prompts parted — the end of the
/// instructions, or of the history both share. Without it such an engine read
/// every prompt from nothing: a new message moves the per-turn instructions, so
/// it is never an exact continuation of the last one. Measured 2026-09-28 on
/// Granite 4 H-Tiny, every answer took 18-24 s on the laptop, "Canberra."
/// included, where Gemma E2B took under a second.
static CHECKPOINT: OnceLock<Mutex<Checkpoints>> = OnceLock::new();

/// Two of them. One checkpoint alone kept moving: two Spanish questions in a
/// row share more than the instructions, the checkpoint moved there, and the
/// next English question parted before it and was read from nothing again —
/// 14 of H-Tiny's 40 answers (2026-09-28). The shortest shared start (usually
/// the instructions alone) is kept as `base`; the latest longer one as `recent`.
#[derive(Default)]
struct Checkpoints {
    base: Option<PrefixCache>,
    recent: Option<PrefixCache>,
    /// Exactly where the fixed chat instructions end, read once after the
    /// engine loads (see `prime_instructions`). It never moves: base and recent
    /// sit wherever the last two prompts happened to part, so a new chat of a
    /// different kind (Spanish, about GreenCube, code) started from nothing and
    /// read all ~1,300 instruction tokens — 25-41 s on E2B, up to 67 s on E4B
    /// (2026-09-30).
    ///
    /// One per kind of instructions — everyday chat, coding, study material —
    /// because they start differently and share nothing: with one slot, a
    /// coding question in Chat read all 1,119 tokens every time (22.6 s on
    /// E2B, 2026-10-01). At most `INSTRUCTION_SNAPSHOTS`.
    instructions: Vec<PrefixCache>,
}

/// Everyday chat, the card rules read after it, coding, study material, web
/// answers, the searches written for a web question and a message rewritten in
/// its conversation each have their own.
const INSTRUCTION_SNAPSHOTS: usize = 7;

/// Keep a new instructions snapshot. When the list is full the first one goes:
/// every use moves a snapshot to the end (`mark_instructions_used`), so that is
/// the one unused longest. Generic so the order is tested without a model.
fn keep_instructions<T>(kept: &mut Vec<T>, new: T) {
    if kept.len() >= INSTRUCTION_SNAPSHOTS {
        kept.remove(0);
    }
    kept.push(new);
}

/// Move the snapshot at `index` to the end, as the one used last. Dropped in the
/// order they were made, the everyday snapshot (made first, at load) went first
/// however often it was used: a session with cards, coding, study, a web answer
/// and a maths question pushed it out until the next load (review, 21 Dec).
fn mark_instructions_used<T>(kept: &mut Vec<T>, index: usize) {
    let used = kept.remove(index);
    kept.push(used);
}

fn checkpoint() -> &'static Mutex<Checkpoints> {
    CHECKPOINT.get_or_init(|| Mutex::new(Checkpoints::default()))
}

/// Where to take a new checkpoint while reading `prompt`: where it parts from
/// what was read last time, if that is worth keeping and not already restored.
/// Pure so it can be tested without a model.
fn checkpoint_split(previously_read: &[LlamaToken], prompt: &[LlamaToken], restored: usize) -> Option<usize> {
    let split = common_prefix_len(previously_read, prompt).min(prompt.len().saturating_sub(1));
    (split >= MIN_PREFIX_REUSE && split > restored).then_some(split)
}

/// Measuring only: GREENCUBE_NO_CHECKPOINT=1 keeps and restores no saved state, every prompt read whole (Gemma on the
/// processor wrote "<pad>" in the app and not in llama-cli, 10 Dec: is the restored state the difference?).
fn no_checkpoints() -> bool {
    std::env::var("GREENCUBE_NO_CHECKPOINT").is_ok_and(|value| value.trim() == "1")
}

/// Whether a new checkpoint of `new_len` tokens replaces the base (the
/// shortest start) rather than the recent one.
fn replaces_base(base_len: Option<usize>, new_len: usize) -> bool {
    base_len.map_or(true, |len| new_len <= len)
}

/// The longest checkpoint that is the start of this prompt.
fn longest_checkpoint<'a>(cache: &'a Checkpoints, model_key: usize, ctx_window: u32, tokens: &[LlamaToken]) -> Option<&'a PrefixCache> {
    let fits = |saved: &&PrefixCache| {
        let covers = saved.tokens.len();
        // Any window it fits in, not only the one it was read in: free memory
        // moves the window between messages (see `steady_window`), and an
        // exact match threw away the startup read-ahead whenever it did.
        saved.model_key == model_key
            && covers < ctx_window as usize
            && covers < tokens.len()
            && tokens[..covers] == saved.tokens[..]
    };
    [cache.recent.as_ref(), cache.base.as_ref()]
        .into_iter()
        .flatten()
        .chain(cache.instructions.iter())
        .filter(fits)
        .max_by_key(|saved| saved.tokens.len())
}

/// How many tokens of this prompt the longest checkpoint covers, or zero.
fn checkpoint_covers(model_key: usize, ctx_window: u32, tokens: &[LlamaToken]) -> usize {
    if no_checkpoints() {
        return 0;
    }
    checkpoint()
        .lock()
        .ok()
        .and_then(|cache| longest_checkpoint(&cache, model_key, ctx_window, tokens).map(|saved| saved.tokens.len()))
        .unwrap_or(0)
}

/// Whether to drop what the live context already holds for a checkpoint: only
/// when the checkpoint covers clearly more (by the same margin that makes any
/// reuse worth it). The live context keeps only what the last message read, so
/// after an everyday message it ends before the card rules a longer message
/// carries, while the rules read ahead after loading sit in a checkpoint: a
/// study-guide message after a greeting read 1,127 tokens instead of ~420
/// (Gemma E2B, laptop, 21 Dec).
fn checkpoint_beats_live(live: usize, saved: usize) -> bool {
    live > 0 && saved >= live + MIN_PREFIX_REUSE
}

/// Start from the longest checkpoint that is the start of this prompt. Returns
/// how many tokens it covers, or zero.
fn restore_checkpoint(ctx: &mut LlamaContext, model_key: usize, ctx_window: u32, tokens: &[LlamaToken]) -> usize {
    if no_checkpoints() {
        return 0;
    }
    let Ok(mut cache) = checkpoint().lock() else {
        return 0;
    };
    let Some(saved) = longest_checkpoint(&cache, model_key, ctx_window, tokens) else {
        return 0;
    };
    if let Err(error) = ctx.state_seq_set(&saved.state, 0) {
        log::warn!("Could not start from the saved checkpoint; reading it again: {error}");
        ctx.clear_kv_cache();
        return 0;
    }
    let covers = saved.tokens.len();
    let used = cache.instructions.iter().position(|kept| std::ptr::eq(kept, saved));
    if let Some(index) = used {
        mark_instructions_used(&mut cache.instructions, index);
    }
    covers
}

/// Read the part every chat prompt starts with, once, and keep the state there
/// as the `instructions` checkpoint. `prompts` are chat prompts for different
/// kinds of first message; what they all share is the fixed instructions, so
/// the snapshot ends before any note that depends on the message. Returns how
/// many tokens it covers (0 when there is nothing worth keeping).
pub fn prime_instructions(backend: &LlamaBackend, model: &LlamaModel, prompts: &[String], n_ctx: u32) -> Result<usize> {
    prime_instructions_with(backend, model, prompts, n_ctx, false)
}

/// The same for a read-ahead nothing waits on, such as the card rules at launch:
/// in small pieces, and given up (nothing kept) as soon as a chat message waits,
/// which then reads what it needs itself. Read in one go while the launch held the
/// engine, they kept a message sent at once waiting 2 s (E2B) to 8 s (Qwen3.5 4B)
/// more, card or not (laptop, review 21 Dec).
pub fn prime_instructions_giving_way(backend: &LlamaBackend, model: &LlamaModel, prompts: &[String], n_ctx: u32) -> Result<usize> {
    prime_instructions_with(backend, model, prompts, n_ctx, true)
}

fn prime_instructions_with(backend: &LlamaBackend, model: &LlamaModel, prompts: &[String], n_ctx: u32, give_way: bool) -> Result<usize> {
    if no_checkpoints() {
        return Ok(0);
    }
    let tokenized = prompts
        .iter()
        .map(|prompt| model.str_to_token(prompt, AddBos::Always))
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("Failed to tokenize the instructions")?;
    let Some(first) = tokenized.first() else { return Ok(0) };
    let shared = tokenized[1..].iter().map(|other| common_prefix_len(first, other)).min().unwrap_or(0);
    if shared < MIN_PREFIX_REUSE {
        return Ok(0);
    }
    let model_key = model.identity_key();
    // Before making a context: asked on every message of a kind that has its
    // own instructions, this must cost nothing once they are kept.
    if let Ok(mut cache) = checkpoint().lock() {
        let already = cache
            .instructions
            .iter()
            .position(|saved| saved.model_key == model_key && saved.tokens[..] == first[..shared]);
        if let Some(index) = already {
            mark_instructions_used(&mut cache.instructions, index);
            return Ok(shared);
        }
    }
    let _busy = crate::benchmark::EngineBusy::start();
    let (mut ctx, ctx_window, quantized_kv) = new_context_with_fallback_ex(backend, model, n_ctx)?;
    let instr_slice = &first[..shared];

    // Fast path: restore the warmed-up instruction KV state straight from SSD (~30-100 ms
    // instead of 5-20 s cold prefill on startup). Self-healing on any format mismatch.
    let restored_from_disk = try_load_disk_instr(&mut ctx, model, quantized_kv, instr_slice);
    if !restored_from_disk {
        // Pieces as small as `read_ahead`'s when giving way, so a message waits for one at most.
        let chunk = if give_way { 128 } else { ctx_window.min(2048) as usize };
        // From the longest snapshot already kept that this one starts with: the card
        // rules come right after the everyday instructions, read just before them.
        let mut pos = restore_checkpoint(&mut ctx, model_key, ctx_window, instr_slice);
        while pos < shared {
            if give_way && someone_waits() {
                log::info!("Read-ahead stopped for a new message at {pos} of {shared} tokens");
                return Ok(0);
            }
            let end = (pos + chunk).min(shared);
            let mut batch = LlamaBatch::new(end - pos, 1);
            for (i, &token) in first[pos..end].iter().enumerate() {
                // The last token's output is asked for, though nothing is answered
                // here: read with no output at all, llama.cpp b12211 skipped Gemma
                // 4's upper layers on every piece, and E2B started its first message
                // from a broken state and wrote "<pad><pad>…" (robot, 2026-11-08).
                batch
                    .add(token, (pos + i) as i32, &[0], pos + i + 1 == shared)
                    .context("Failed to add token to batch")?;
            }
            ctx.decode(&mut batch).map_err(|error| anyhow::anyhow!("Failed to read the instructions: {error}"))?;
            pos = end;
        }
        // Only here: a state restored from disk never ran on the card.
        crate::cuda_check::engine_worked();
        crate::hip_check::engine_worked();
        save_disk_instr(&ctx, model, quantized_kv, instr_slice);
    }
    let state = ctx
        .state_seq_get(0, LlamaStateSeqFlags::empty())
        .map_err(|error| anyhow::anyhow!("Failed to keep the instructions: {error}"))?;
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let available = sys.available_memory() as usize;
    let total_after = total_snapshot_bytes().saturating_add(state.byte_len());
    if available > 0 && total_after > available / 4 {
        log::info!(
            "Not keeping the instructions read ahead: {} MB total snapshots against {} MB free",
            total_after / 1_048_576,
            available / 1_048_576
        );
        return Ok(0);
    }
    log::info!("Instructions snapshot: {} MB", state.byte_len() / 1_048_576);
    if let Ok(mut cache) = checkpoint().lock() {
        cache.instructions.retain(|saved| saved.model_key == model_key);
        keep_instructions(&mut cache.instructions, PrefixCache { model_key, n_ctx: ctx_window, tokens: first[..shared].to_vec(), state });
    }
    Ok(shared)
}

/// How many wait for the engine: a chat message, a coding agent, a change of engine.
/// Work done ahead of time stops between two pieces for them.
static ENGINE_WANTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Held from before the engine's lock is asked for until it is there.
pub struct EngineWanted(());

pub fn engine_wanted() -> EngineWanted {
    ENGINE_WANTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    EngineWanted(())
}

impl Drop for EngineWanted {
    fn drop(&mut self) {
        ENGINE_WANTED.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

fn someone_waits() -> bool {
    ENGINE_WANTED.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// Read the start the next message's prompt will share (instructions and the whole
/// conversation so far) while the person reads the answer, and keep it as a checkpoint.
/// Each follow-up re-read its last exchange, card included: 600-1,500 tokens, 5-8 s on
/// Cube 4B with a graphics card, far longer on a processor (robot logs, 11-12). Stops as
/// soon as a message is waiting; returns the tokens now kept (0 for none).
pub fn read_ahead(backend: &LlamaBackend, model: &LlamaModel, text: &str, n_ctx: u32) -> Result<usize> {
    let tokens = model.str_to_token(text, AddBos::Always).context("Failed to tokenize the conversation")?;
    if tokens.len() < MIN_PREFIX_REUSE || someone_waits() {
        return Ok(0);
    }
    let model_key = model.identity_key();
    if let Ok(cache) = checkpoint().lock() {
        let kept = [cache.recent.as_ref(), cache.base.as_ref()].into_iter().flatten().any(|saved| saved.model_key == model_key && saved.tokens == tokens);
        if kept {
            return Ok(tokens.len());
        }
    }
    let _busy = crate::benchmark::EngineBusy::start();
    let (mut ctx, ctx_window) = new_context_with_fallback(backend, model, n_ctx)?;
    if tokens.len() + 64 >= ctx_window as usize {
        return Ok(0);
    }
    let mut pos = restore_checkpoint(&mut ctx, model_key, ctx_window, &tokens);
    let started = pos;
    // Small pieces and a time cap: anything else that needs the engine (a switch, the
    // Code tab, a picture) waits behind this, and a processor-only PC reads ~40 tokens a
    // second. Past the cap it gives up; the message reads it then, as before.
    let chunk = 128usize;
    let clock = std::time::Instant::now();
    while pos < tokens.len() {
        if someone_waits() {
            log::info!("Read-ahead stopped for a new message at {pos} of {} tokens", tokens.len());
            return Ok(0);
        }
        if clock.elapsed().as_secs() >= 6 {
            log::info!("Read-ahead gave up after 6 s at {pos} of {} tokens", tokens.len());
            return Ok(0);
        }
        let end = (pos + chunk).min(tokens.len());
        let mut batch = LlamaBatch::new(end - pos, 1);
        for (i, &token) in tokens[pos..end].iter().enumerate() {
            // The last token's output is asked for (see `prime_instructions`).
            batch.add(token, (pos + i) as i32, &[0], pos + i + 1 == tokens.len()).context("Failed to add token to batch")?;
        }
        ctx.decode(&mut batch).map_err(|error| anyhow::anyhow!("Failed to read ahead: {error}"))?;
        pos = end;
    }
    log::info!("Read ahead the next message's start: {} tokens ({} new)", tokens.len(), tokens.len() - started);
    remember_checkpoint(&ctx, model_key, ctx_window, tokens);
    Ok(pos)
}

/// Where the NEXT message's prompt will part from the one about to be read:
/// the start of this turn's own instructions, which sit after the history and
/// move on every turn (see `commands::with_turn_instructions`). Set by the chat
/// just before it reads a prompt.
///
/// A sliding-window engine keeps only its window in a saved state, so the
/// state saved at the END of an answer cannot be cut back to that point
/// (`window_intact`), and the checkpoint taken where this prompt parted from
/// the last one is one turn behind. On the laptop every follow-up re-read the
/// whole conversation after the instructions: 1,100-1,600 tokens, ~7 s on E2B
/// and ~13 s on E4B (2026-10-19). A checkpoint taken here instead leaves the
/// next follow-up to read only the last exchange.
enum NextPartingHint {
    Text(String),
    Tokens { hash: u64, len: usize },
}

static NEXT_PARTING: Mutex<Option<NextPartingHint>> = Mutex::new(None);

/// The chat prompt's text up to where the next message's prompt will part.
pub fn next_message_parts_after(prefix: String) {
    if let Ok(mut slot) = NEXT_PARTING.lock() {
        *slot = Some(NextPartingHint::Text(prefix));
    }
}

/// Pre-tokenized variant of `next_message_parts_after`: avoids re-tokenizing a
/// 10K-32K coding-agent prompt a second time inside `take_next_parting`.
pub fn next_message_parts_after_tokens(prefix: &[LlamaToken]) {
    if prefix.len() < MIN_PREFIX_REUSE {
        return;
    }
    if let Ok(mut slot) = NEXT_PARTING.lock() {
        *slot = Some(NextPartingHint::Tokens {
            hash: hash_tokens(prefix),
            len: prefix.len(),
        });
    }
}

/// The parting point in `tokens`, when the hint is the start of this prompt.
/// Taken only then: another prompt read in between (a title, a classifier)
/// leaves it for the chat's own.
fn take_next_parting(model: &LlamaModel, tokens: &[LlamaToken]) -> Option<usize> {
    let mut slot = NEXT_PARTING.lock().ok()?;
    let matched_len = match slot.as_ref()? {
        NextPartingHint::Text(prefix) => {
            let hint = model.str_to_token(prefix, AddBos::Always).ok()?;
            if hint.len() < MIN_PREFIX_REUSE
                || hint.len() >= tokens.len()
                || tokens[..hint.len()] != hint[..]
            {
                return None;
            }
            hint.len()
        }
        NextPartingHint::Tokens { hash, len } => {
            if *len < MIN_PREFIX_REUSE
                || *len >= tokens.len()
                || hash_tokens(&tokens[..*len]) != *hash
            {
                return None;
            }
            *len
        }
    };
    *slot = None;
    Some(matched_len)
}

/// Whether storing a new snapshot of `new_bytes` (replacing `replaced_bytes`
/// already counted in `current_total`) fits within the 1/4-of-free-RAM budget.
fn snapshot_fits_budget(
    current_total: usize,
    replaced_bytes: usize,
    new_bytes: usize,
    available_bytes: usize,
) -> (bool, usize) {
    let total_after = current_total
        .saturating_sub(replaced_bytes)
        .saturating_add(new_bytes);
    let ok = available_bytes == 0 || total_after <= available_bytes / 4;
    (ok, total_after)
}

/// Keep the state after `tokens` as a checkpoint, on the same memory terms as
/// `remember_prefix`.
fn remember_checkpoint(ctx: &LlamaContext, model_key: usize, ctx_window: u32, tokens: Vec<LlamaToken>) {
    let Ok(state) = ctx.state_seq_get(0, LlamaStateSeqFlags::empty()) else {
        return;
    };
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let available = crate::hardware::available_memory_bytes(&sys) as usize;
    let new_len = tokens.len();
    let replaced_bytes = checkpoint()
        .lock()
        .ok()
        .map(|cache| {
            let base_len = cache
                .base
                .as_ref()
                .filter(|base| base.model_key == model_key && base.n_ctx == ctx_window)
                .map(|base| base.tokens.len());
            if replaces_base(base_len, new_len) {
                cache.base.as_ref().map_or(0, |p| p.state.byte_len())
            } else {
                cache.recent.as_ref().map_or(0, |p| p.state.byte_len())
            }
        })
        .unwrap_or(0);
    let (fits, total_after) = snapshot_fits_budget(
        total_snapshot_bytes(),
        replaced_bytes,
        state.byte_len(),
        available,
    );
    if !fits {
        log::info!(
            "Not keeping a checkpoint: {} MB total snapshots against {} MB free",
            total_after / 1_048_576,
            available / 1_048_576
        );
        return;
    }
    if let Ok(mut cache) = checkpoint().lock() {
        let base_len = cache
            .base
            .as_ref()
            .filter(|base| base.model_key == model_key && base.n_ctx == ctx_window)
            .map(|base| base.tokens.len());
        let saved = PrefixCache { model_key, n_ctx: ctx_window, tokens, state };
        if replaces_base(base_len, saved.tokens.len()) {
            cache.base = Some(saved);
        } else {
            cache.recent = Some(saved);
        }
    }
}

/// Below this there is nothing to win: restoring costs a memory copy, and a few
/// hundred tokens are read faster than the copy takes.
const MIN_PREFIX_REUSE: usize = 256;

// --- Disk Prompt Cache (instant startup & chat switching across restarts) ---

const DISK_CACHE_VERSION: u32 = 1;
const DISK_CACHE_MAX_TOTAL_BYTES: u64 = 1_024 * 1024 * 1024; // 1 GiB cap across all snapshots
const DISK_CACHE_MAX_CHAT_BYTES: u64 = 256 * 1024 * 1024;
const DISK_CACHE_MIN_CHAT_TOKENS: usize = 512;
/// Minimum static coding-agent prefix (`system + tools`) worth persisting across sessions.
pub const MIN_AGENT_PREFIX_TOKENS: usize = 512;

static STATIC_AGENT_PREFIX: Mutex<Option<(u64, usize)>> = Mutex::new(None);

/// Remember the exact static `system + tools` token prefix boundary of the next
/// coding-agent request so brand-new sessions (and app restarts) skip re-prefilling
/// thousands of identical tool schemas — even on recurrent/hybrid models that cannot rewind.
pub fn remember_static_agent_prefix(prefix_tokens: &[LlamaToken]) {
    if prefix_tokens.len() < MIN_AGENT_PREFIX_TOKENS {
        return;
    }
    if let Ok(mut slot) = STATIC_AGENT_PREFIX.lock() {
        *slot = Some((hash_tokens(prefix_tokens), prefix_tokens.len()));
    }
}

/// Consume the remembered static agent prefix boundary if and only if it matches
/// the start of `tokens` (leaving it intact if an unrelated side call runs in between).
fn take_static_agent_prefix(tokens: &[LlamaToken]) -> Option<usize> {
    let mut slot = STATIC_AGENT_PREFIX.lock().ok()?;
    let (expected_hash, prefix_len) = (*slot)?;
    if prefix_len < MIN_AGENT_PREFIX_TOKENS
        || prefix_len >= tokens.len()
        || hash_tokens(&tokens[..prefix_len]) != expected_hash
    {
        return None;
    }
    *slot = None;
    Some(prefix_len)
}

fn disk_prompt_cache_enabled() -> bool {
    !no_checkpoints()
        && !std::env::var("GREENCUBE_DISK_CACHE")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
}

/// The app's data folder, for the parts that run without the app around them.
pub(crate) fn app_data_base() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("GREENCUBE_DATA_DIR").filter(|v| !v.is_empty()) {
        Some(std::path::PathBuf::from(dir))
    } else if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
        Some(std::path::PathBuf::from(appdata).join("com.greencube.desktop"))
    } else {
        let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
        Some(std::path::PathBuf::from(home).join(".local/share/com.greencube.desktop"))
    }
}

fn disk_prompt_cache_dir() -> Option<std::path::PathBuf> {
    let dir = app_data_base()?.join("prompt_cache");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_tokens(tokens: &[LlamaToken]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for tok in tokens {
        for b in tok.0.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn kv_cache_mode_tag(quantized_kv: bool) -> &'static str {
    if !quantized_kv {
        return "f16";
    }
    use crate::engine_tuning::Cache;
    match crate::engine_tuning::cache() {
        Some(shrunk @ (Cache::Q4 | Cache::Q8Q4)) => shrunk.name(),
        Some(_) => Cache::Q8.name(),
        None if crate::runtime::fit_kv_mode() == crate::runtime::FitKvMode::Q8Q4 => Cache::Q8Q4.name(),
        None => Cache::Q8.name(),
    }
}

fn disk_cache_model_sig(model: &LlamaModel, quantized_kv: bool) -> u64 {
    let arch = model.meta_val_str("general.architecture").unwrap_or_default();
    let name = model.meta_val_str("general.name").unwrap_or_default();
    let size = model.size();
    let n_params = model.n_params();
    let kv_tag = kv_cache_mode_tag(quantized_kv);
    let cpu = is_processor_only_context();
    // A state saved with room to step back only loads into a context with the same room.
    let step_back = if can_rewind(model) { 0 } else { step_back_room() };
    // A new llama.cpp reads the text itself: what another one computed is not quite the same.
    let engine = llama_cpp_2::LLAMA_CPP_VERSION;
    let sig = format!("v{DISK_CACHE_VERSION}|{engine}|{arch}|{name}|{size}|{n_params}|{kv_tag}|cpu={cpu}|back={step_back}{}", crate::engine_tuning::saved_chats_tag());
    fnv1a_64(sig.as_bytes())
}

fn disk_instr_path(model: &LlamaModel, quantized_kv: bool, tokens: &[LlamaToken]) -> Option<std::path::PathBuf> {
    let dir = disk_prompt_cache_dir()?;
    let msig = disk_cache_model_sig(model, quantized_kv);
    let thash = hash_tokens(tokens);
    Some(dir.join(format!("instr_{msig:016x}_{thash:016x}_{}.bin", tokens.len())))
}

fn disk_agent_prefix_path(model: &LlamaModel, quantized_kv: bool, tokens: &[LlamaToken]) -> Option<std::path::PathBuf> {
    let dir = disk_prompt_cache_dir()?;
    let msig = disk_cache_model_sig(model, quantized_kv);
    let thash = hash_tokens(tokens);
    Some(dir.join(format!("agent_{msig:016x}_{thash:016x}_{}.bin", tokens.len())))
}

fn disk_agent_prefix_exists(model: &LlamaModel, quantized_kv: bool, tokens: &[LlamaToken]) -> bool {
    disk_prompt_cache_enabled()
        && disk_agent_prefix_path(model, quantized_kv, tokens).is_some_and(|p| p.exists())
}

fn try_load_disk_agent_prefix(
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    quantized_kv: bool,
    expected_tokens: &[LlamaToken],
) -> bool {
    if !disk_prompt_cache_enabled() {
        return false;
    }
    let Some(path) = disk_agent_prefix_path(model, quantized_kv, expected_tokens) else {
        return false;
    };
    if !path.exists() {
        return false;
    }
    let t0 = std::time::Instant::now();
    match ctx.state_seq_load_file(&path, 0, expected_tokens.len()) {
        Ok((loaded_tokens, bytes)) if loaded_tokens == expected_tokens => {
            let pos_min = ctx.kv_cache_seq_pos_min(0);
            let pos_max = ctx.kv_cache_seq_pos_max(0);
            if !prefix_intact(pos_min, pos_max, loaded_tokens.len(), sliding_window(model), can_rewind(model)) {
                ctx.clear_kv_cache();
                return false;
            }
            log::info!(
                "Disk prompt cache HIT (agent prefix): {} tokens ({:.1} MB) restored in {} ms",
                loaded_tokens.len(),
                bytes as f64 / 1_048_576.0,
                t0.elapsed().as_millis()
            );
            note_instructions_in_use(&path);
            let _ = std::fs::File::options()
                .write(true)
                .open(&path)
                .and_then(|file| file.set_modified(std::time::SystemTime::now()));
            true
        }
        Ok(_) => {
            log::warn!("Disk agent prefix token mismatch; rebuilding {}", path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(path.with_extension("tok"));
            false
        }
        Err(err) => {
            log::warn!("Disk agent prefix load failed ({err}); removing stale {}", path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(path.with_extension("tok"));
            false
        }
    }
}

#[derive(Debug, Clone)]
struct AgentDiskMatch {
    common_len: usize,
    saved_len: usize,
    bin_path: std::path::PathBuf,
    tok_path: std::path::PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AgentPrefixPlan {
    None,
    /// Exact saved prefix length matches the start of `tokens`: loads with zero
    /// rewind across ALL architectures (Pure-KV, SWA Gemma 4, Hybrid Qwen 3.5 / 4).
    LoadExact,
    /// Partial match on a pure-KV (non-SWA, rewindable) model: load and trim KV.
    LoadLcp,
    /// Partial match on an SWA (Gemma 4) or hybrid/recurrent (Qwen 3.5 / Qwen 4)
    /// model where a dynamic tail changed: checkpoint at `invariant_len` during
    /// prefill so every future session gets an exact zero-rewind SSD hit!
    DiscoverInvariant { invariant_len: usize },
}

fn plan_agent_disk_match(
    common_len: usize,
    saved_len: usize,
    reused: usize,
    can_rewind_kv: bool,
    has_sliding_window: bool,
) -> AgentPrefixPlan {
    if common_len < MIN_AGENT_PREFIX_TOKENS {
        return AgentPrefixPlan::None;
    }
    if common_len == saved_len {
        if common_len > reused {
            AgentPrefixPlan::LoadExact
        } else {
            AgentPrefixPlan::None
        }
    } else if can_rewind_kv && !has_sliding_window {
        if common_len > reused {
            AgentPrefixPlan::LoadLcp
        } else {
            AgentPrefixPlan::None
        }
    } else {
        AgentPrefixPlan::DiscoverInvariant {
            invariant_len: common_len,
        }
    }
}

/// Scan `agent_{msig}_*.tok` sidecars in <0.2 ms across ALL architectures (Pure-KV,
/// SWA Gemma 4, and hybrid Qwen 3.5 / Qwen 4 / LFM 2.5). Exact prefix hits
/// (`common_len == saved_len`) always rank ahead of partial dynamic-tail matches.
fn find_best_disk_agent_prefix_match(
    model: &LlamaModel,
    quantized_kv: bool,
    ctx_window: u32,
    tokens: &[LlamaToken],
) -> Option<AgentDiskMatch> {
    if !disk_prompt_cache_enabled() || tokens.len() <= MIN_AGENT_PREFIX_TOKENS {
        return None;
    }
    let dir = disk_prompt_cache_dir()?;
    let msig = disk_cache_model_sig(model, quantized_kv);
    let prefix = format!("agent_{msig:016x}_");
    let rd = std::fs::read_dir(&dir).ok()?;
    let mut best: Option<AgentDiskMatch> = None;
    for entry in rd.flatten() {
        let tok_path = entry.path();
        if tok_path.extension().and_then(|s| s.to_str()) != Some("tok") {
            continue;
        }
        let Some(fname) = tok_path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.starts_with(&prefix) {
            continue;
        }
        let bin_path = tok_path.with_extension("bin");
        if !bin_path.exists() {
            continue;
        }
        let Some(sidecar_tokens) = read_token_sidecar(&tok_path) else {
            continue;
        };
        let saved_len = sidecar_tokens.len();
        if saved_len < MIN_AGENT_PREFIX_TOKENS || saved_len >= ctx_window as usize {
            continue;
        }
        let common_len = common_prefix_len(&sidecar_tokens, tokens).min(tokens.len().saturating_sub(1));
        if common_len < MIN_AGENT_PREFIX_TOKENS {
            continue;
        }
        let is_exact = common_len == saved_len;
        let better = match &best {
            None => true,
            Some(prev) => {
                let prev_exact = prev.common_len == prev.saved_len;
                (is_exact, common_len) > (prev_exact, prev.common_len)
            }
        };
        if better {
            best = Some(AgentDiskMatch {
                common_len,
                saved_len,
                bin_path,
                tok_path,
            });
        }
    }
    best
}

fn try_load_disk_agent_prefix_exact_path(
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    bin_path: &std::path::Path,
    tok_path: &std::path::Path,
    expected_tokens: &[LlamaToken],
) -> bool {
    let t0 = std::time::Instant::now();
    match ctx.state_seq_load_file(bin_path, 0, expected_tokens.len()) {
        Ok((loaded_tokens, bytes)) if loaded_tokens == expected_tokens => {
            let pos_min = ctx.kv_cache_seq_pos_min(0);
            let pos_max = ctx.kv_cache_seq_pos_max(0);
            if !prefix_intact(pos_min, pos_max, loaded_tokens.len(), sliding_window(model), can_rewind(model)) {
                ctx.clear_kv_cache();
                return false;
            }
            log::info!(
                "Disk prompt cache HIT (agent invariant prefix): {} tokens ({:.1} MB) restored in {} ms",
                loaded_tokens.len(),
                bytes as f64 / 1_048_576.0,
                t0.elapsed().as_millis()
            );
            note_instructions_in_use(bin_path);
            let _ = std::fs::File::options()
                .write(true)
                .open(bin_path)
                .and_then(|file| file.set_modified(std::time::SystemTime::now()));
            true
        }
        Ok(_) => {
            log::warn!("Disk agent invariant prefix token mismatch; removing {}", bin_path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(bin_path);
            let _ = std::fs::remove_file(tok_path);
            false
        }
        Err(err) => {
            log::warn!("Disk agent invariant prefix load failed ({err}); removing stale {}", bin_path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(bin_path);
            let _ = std::fs::remove_file(tok_path);
            false
        }
    }
}

fn try_load_disk_agent_prefix_lcp(
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    ctx_window: u32,
    tokens: &[LlamaToken],
    bin_path: &std::path::Path,
    tok_path: &std::path::Path,
) -> usize {
    let t0 = std::time::Instant::now();
    let (loaded_tokens, bytes) = match ctx.state_seq_load_file(bin_path, 0, ctx_window as usize) {
        Ok(res) => res,
        Err(err) => {
            log::warn!("Disk agent LCP prefix load failed ({err}); removing stale {}", bin_path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(bin_path);
            let _ = std::fs::remove_file(tok_path);
            return 0;
        }
    };
    if loaded_tokens.len() >= ctx_window as usize {
        ctx.clear_kv_cache();
        return 0;
    }
    let reusable = reusable_prefix_len(&loaded_tokens, tokens, true);
    if reusable < MIN_AGENT_PREFIX_TOKENS {
        ctx.clear_kv_cache();
        return 0;
    }
    if ctx.clear_kv_cache_seq(Some(0), Some(reusable as u32), None).is_err() {
        ctx.clear_kv_cache();
        return 0;
    }
    let pos_min = ctx.kv_cache_seq_pos_min(0);
    let pos_max = ctx.kv_cache_seq_pos_max(0);
    if !prefix_intact(pos_min, pos_max, reusable, sliding_window(model), true) {
        ctx.clear_kv_cache();
        return 0;
    }
    log::info!(
        "Disk prompt cache HIT (agent prefix LCP): reused {reusable}/{} tokens ({:.1} MB) in {} ms",
        tokens.len(),
        bytes as f64 / 1_048_576.0,
        t0.elapsed().as_millis()
    );
    note_instructions_in_use(bin_path);
    let _ = std::fs::File::options()
        .write(true)
        .open(bin_path)
        .and_then(|file| file.set_modified(std::time::SystemTime::now()));
    reusable
}

fn save_disk_agent_prefix(ctx: &LlamaContext, model: &LlamaModel, quantized_kv: bool, tokens: &[LlamaToken]) {
    if !disk_prompt_cache_enabled() || tokens.len() < MIN_AGENT_PREFIX_TOKENS {
        return;
    }
    if let Some(path) = disk_agent_prefix_path(model, quantized_kv, tokens) {
        let tok_path = path.with_extension("tok");
        if path.exists() {
            if !tok_path.exists() {
                write_token_sidecar(&tok_path, tokens);
            }
            return;
        }
        note_instructions_in_use(&path);
        atomic_save_seq_file(ctx, &path, tokens, DISK_CACHE_MAX_CHAT_BYTES);
        if path.exists() {
            write_token_sidecar(&tok_path, tokens);
        }
    }
}

const DISK_CACHE_MAX_CHAT_SLOTS: usize = 3;

fn disk_chat_slot_paths(dir: &std::path::Path, msig: u64, slot: usize) -> (std::path::PathBuf, std::path::PathBuf) {
    (
        dir.join(format!("chat_{msig:016x}_s{slot}.bin")),
        dir.join(format!("chat_{msig:016x}_s{slot}.tok")),
    )
}

fn write_token_sidecar(path: &std::path::Path, tokens: &[LlamaToken]) {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        bytes.extend_from_slice(&t.0.to_le_bytes());
    }
    let tmp = path.with_extension("tok.tmp");
    if std::fs::write(&tmp, &bytes).is_ok() {
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(path);
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

fn read_token_sidecar(path: &std::path::Path) -> Option<Vec<LlamaToken>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 4 || bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(LlamaToken(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])));
    }
    Some(out)
}

/// The saved instructions this launch loaded or wrote. Every start needs them again.
static INSTRUCTIONS_IN_USE: Mutex<Vec<std::path::PathBuf>> = Mutex::new(Vec::new());

fn note_instructions_in_use(path: &std::path::Path) {
    if let Ok(mut kept) = INSTRUCTIONS_IN_USE.lock() {
        if !kept.iter().any(|known| known == path) {
            kept.push(path.to_path_buf());
        }
    }
}

/// A saved state on disk: where, its bytes, when it was last used.
type SavedState = (std::path::PathBuf, u64, std::time::SystemTime);

/// What has to go so that the rest fits in `limit`: the oldest first, the instructions
/// in use last. By age alone they went before the chats saved after them, and an engine
/// with big states (Qwen3.5 4B, 74 MB each) read them again at every start, 7 to 8 s.
fn states_to_drop(mut saved: Vec<SavedState>, in_use: &[std::path::PathBuf], limit: u64) -> Vec<std::path::PathBuf> {
    let mut total: u64 = saved.iter().map(|state| state.1).sum();
    saved.sort_by_key(|state| (in_use.contains(&state.0), state.2));
    let mut dropped = Vec::new();
    for (path, bytes, _) in saved {
        if total <= limit {
            break;
        }
        total -= bytes;
        dropped.push(path);
    }
    dropped
}

fn prune_disk_cache(dir: &std::path::Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let saved = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("bin") {
                return None;
            }
            let meta = e.metadata().ok()?;
            Some((p, meta.len(), meta.modified().unwrap_or(std::time::UNIX_EPOCH)))
        })
        .collect();
    let in_use = INSTRUCTIONS_IN_USE.lock().map(|kept| kept.clone()).unwrap_or_default();
    for path in states_to_drop(saved, &in_use, DISK_CACHE_MAX_TOTAL_BYTES) {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(path.with_extension("tok"));
    }
}

fn atomic_save_seq_file(ctx: &LlamaContext, path: &std::path::Path, tokens: &[LlamaToken], max_bytes: u64) {
    if ctx.get_state_size() as u64 > max_bytes.saturating_mul(2) {
        return;
    }
    let tmp = path.with_extension("bin.tmp");
    match ctx.state_seq_save_file(&tmp, 0, tokens) {
        Ok(bytes) if (bytes as u64) <= max_bytes => {
            if std::fs::rename(&tmp, path).is_err() {
                let _ = std::fs::remove_file(path);
                let _ = std::fs::rename(&tmp, path);
            }
            if let Some(dir) = path.parent() {
                prune_disk_cache(dir);
            }
            log::info!(
                "Disk prompt cache saved: {} ({} tokens, {:.1} MB)",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("cache"),
                tokens.len(),
                bytes as f64 / 1_048_576.0
            );
        }
        Ok(_) => {
            let _ = std::fs::remove_file(&tmp);
        }
        Err(err) => {
            let _ = std::fs::remove_file(&tmp);
            log::debug!("Disk prompt cache save skipped: {err}");
        }
    }
}

fn try_load_disk_instr(
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    quantized_kv: bool,
    expected_tokens: &[LlamaToken],
) -> bool {
    if !disk_prompt_cache_enabled() {
        return false;
    }
    let Some(path) = disk_instr_path(model, quantized_kv, expected_tokens) else {
        return false;
    };
    if !path.exists() {
        return false;
    }
    let t0 = std::time::Instant::now();
    match ctx.state_seq_load_file(&path, 0, expected_tokens.len()) {
        Ok((loaded_tokens, bytes)) if loaded_tokens == expected_tokens => {
            log::info!(
                "Disk prompt cache HIT (instructions): {} tokens ({:.1} MB) restored in {} ms",
                loaded_tokens.len(),
                bytes as f64 / 1_048_576.0,
                t0.elapsed().as_millis()
            );
            note_instructions_in_use(&path);
            // Used now: for another engine's chats, it is not the oldest any more.
            let _ = std::fs::File::options().write(true).open(&path).and_then(|file| file.set_modified(std::time::SystemTime::now()));
            true
        }
        Ok(_) => {
            log::warn!("Disk prompt cache token mismatch; rebuilding {}", path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(&path);
            false
        }
        Err(err) => {
            log::warn!("Disk prompt cache load failed ({err}); removing stale {}", path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(&path);
            false
        }
    }
}

fn save_disk_instr(ctx: &LlamaContext, model: &LlamaModel, quantized_kv: bool, tokens: &[LlamaToken]) {
    if !disk_prompt_cache_enabled() {
        return;
    }
    if let Some(path) = disk_instr_path(model, quantized_kv, tokens) {
        note_instructions_in_use(&path);
        atomic_save_seq_file(ctx, &path, tokens, DISK_CACHE_MAX_CHAT_BYTES);
    }
}

fn try_load_disk_chat(
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    quantized_kv: bool,
    ctx_window: u32,
    tokens: &[LlamaToken],
) -> usize {
    if !disk_prompt_cache_enabled() {
        return 0;
    }
    let Some(dir) = disk_prompt_cache_dir() else {
        return 0;
    };
    let msig = disk_cache_model_sig(model, quantized_kv);
    let rewind = can_rewind(model);

    // Check up to 3 cached conversations in <0.1 ms via tiny .tok prefix sidecars,
    // picking the slot with the longest reusable prefix BEFORE touching any .bin file.
    let mut best: Option<(usize, usize, std::path::PathBuf, std::path::PathBuf)> = None;
    for slot in 0..DISK_CACHE_MAX_CHAT_SLOTS {
        let (bin_path, tok_path) = disk_chat_slot_paths(&dir, msig, slot);
        if !bin_path.exists() || !tok_path.exists() {
            continue;
        }
        let Some(sidecar_tokens) = read_token_sidecar(&tok_path) else {
            continue;
        };
        if sidecar_tokens.len() >= ctx_window as usize {
            continue;
        }
        let reusable = reusable_prefix_len(&sidecar_tokens, tokens, rewind);
        if reusable > best.as_ref().map_or(0, |b| b.0) {
            best = Some((reusable, slot, bin_path, tok_path));
        }
    }

    let Some((_, slot, bin_path, tok_path)) = best else {
        return 0;
    };

    let t0 = std::time::Instant::now();
    let (loaded_tokens, bytes) = match ctx.state_seq_load_file(&bin_path, 0, ctx_window as usize) {
        Ok(res) => res,
        Err(err) => {
            log::warn!("Disk chat cache slot {slot} load failed ({err}); removing stale {}", bin_path.display());
            ctx.clear_kv_cache();
            let _ = std::fs::remove_file(&bin_path);
            let _ = std::fs::remove_file(&tok_path);
            return 0;
        }
    };
    if loaded_tokens.len() >= ctx_window as usize {
        ctx.clear_kv_cache();
        return 0;
    }
    let reusable = reusable_prefix_len(&loaded_tokens, tokens, rewind);
    if reusable == 0 {
        ctx.clear_kv_cache();
        return 0;
    }
    if ctx.clear_kv_cache_seq(Some(0), Some(reusable as u32), None).is_err() {
        ctx.clear_kv_cache();
        return 0;
    }
    let pos_min = ctx.kv_cache_seq_pos_min(0);
    let pos_max = ctx.kv_cache_seq_pos_max(0);
    if !prefix_intact(pos_min, pos_max, reusable, sliding_window(model), rewind) {
        ctx.clear_kv_cache();
        return 0;
    }
    log::info!(
        "Disk prompt cache HIT (chat slot {slot}): reused {reusable}/{} tokens ({:.1} MB) in {} ms",
        tokens.len(),
        bytes as f64 / 1_048_576.0,
        t0.elapsed().as_millis()
    );
    reusable
}

fn save_disk_chat(ctx: &LlamaContext, model: &LlamaModel, quantized_kv: bool, tokens: &[LlamaToken]) {
    if !disk_prompt_cache_enabled() || tokens.len() < DISK_CACHE_MIN_CHAT_TOKENS {
        return;
    }
    let Some(dir) = disk_prompt_cache_dir() else {
        return;
    };
    let msig = disk_cache_model_sig(model, quantized_kv);
    let rewind = can_rewind(model);

    // Choose which of the 3 slots to write:
    // 1. Update an existing slot if this turn continues that same conversation (high prefix overlap).
    // 2. Otherwise use the first empty slot.
    // 3. Otherwise evict the oldest slot (LRU).
    let mut chosen_slot: Option<usize> = None;
    let mut empty_slot: Option<usize> = None;
    let mut oldest_slot: (usize, std::time::SystemTime) = (0, std::time::SystemTime::now());
    let mut best_overlap = 0usize;

    for slot in 0..DISK_CACHE_MAX_CHAT_SLOTS {
        let (bin_path, tok_path) = disk_chat_slot_paths(&dir, msig, slot);
        if !bin_path.exists() {
            if empty_slot.is_none() {
                empty_slot = Some(slot);
            }
            continue;
        }
        if let Some(prev) = read_token_sidecar(&tok_path) {
            let shared = common_prefix_len(&prev, tokens);
            // Must share more than just system instructions (i.e. same conversation turn 1+).
            if shared > best_overlap && shared >= prev.len().min(tokens.len()).saturating_sub(64) && shared >= DISK_CACHE_MIN_CHAT_TOKENS {
                best_overlap = shared;
                chosen_slot = Some(slot);
            } else if rewind && shared > best_overlap && shared > 1_024 {
                best_overlap = shared;
                chosen_slot = Some(slot);
            }
        }
        let mtime = std::fs::metadata(&bin_path)
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        if mtime < oldest_slot.1 {
            oldest_slot = (slot, mtime);
        }
    }

    let slot = chosen_slot.or(empty_slot).unwrap_or(oldest_slot.0);
    let (bin_path, tok_path) = disk_chat_slot_paths(&dir, msig, slot);
    atomic_save_seq_file(ctx, &bin_path, tokens, DISK_CACHE_MAX_CHAT_BYTES);
    if bin_path.exists() {
        write_token_sidecar(&tok_path, tokens);
    }
}

/// Minimum new tokens accumulated in the same conversation before rewriting the
/// multi-megabyte `chat_s*.bin` SSD checkpoint (cuts SSD wear & turn-end stalls
/// on rapid follow-ups while always persisting brand-new or long chats).
const DISK_CHAT_THROTTLE_DELTA_TOKENS: usize = 1_024;

static LAST_DISK_CHAT_SAVE: OnceLock<Mutex<Option<(usize, u32, usize)>>> = OnceLock::new();

fn last_disk_chat_save() -> &'static Mutex<Option<(usize, u32, usize)>> {
    LAST_DISK_CHAT_SAVE.get_or_init(|| Mutex::new(None))
}

fn should_skip_throttled_disk_chat(
    last_saved: Option<(usize, u32, usize)>,
    model_key: usize,
    ctx_window: u32,
    current_tokens: usize,
) -> bool {
    match last_saved {
        Some((saved_model, saved_window, saved_tokens))
            if saved_model == model_key
                && saved_window == ctx_window
                && current_tokens >= saved_tokens =>
        {
            current_tokens - saved_tokens < DISK_CHAT_THROTTLE_DELTA_TOKENS
        }
        _ => false,
    }
}

// --- Zero-RAM Prompt Lookup Decoding (n-gram speculative drafting for ALL models) ---

/// Minimum Prompt Lookup draft length on non-rewindable models without larger `n_rs_seq`.
const PROMPT_LOOKUP_DRAFT: usize = 6;
/// Most words Prompt Lookup guesses in one step when KV rewinding or `n_rs_seq >= 15`
/// allows single-pass 16-token verification (`DraftDepth::copied` still stops earlier
/// on slower CPUs).
const PROMPT_LOOKUP_DRAFT_KV: usize = 15;
/// Minimum verbatim match length (at strict 6-8 gram precision) required for
/// zero-cost Prompt Lookup to bypass a neural DFlash forward pass while active.
const PLD_DFLASH_BYPASS_MIN_LEN: usize = 8;

fn prompt_lookup_max_draft(can_rewind_kv: bool, n_rs_seq: u32) -> usize {
    if can_rewind_kv {
        PROMPT_LOOKUP_DRAFT_KV
    } else {
        (n_rs_seq as usize).clamp(PROMPT_LOOKUP_DRAFT, PROMPT_LOOKUP_DRAFT_KV)
    }
}

fn pld_overrides_active_block(block_active: bool, pld_draft_len: usize, pld_max: usize) -> bool {
    block_active && pld_max >= 12 && pld_draft_len >= PLD_DFLASH_BYPASS_MIN_LEN
}

/// Half-block DFlash (`15 -> 7 -> 0`, with 2-step promotion back to `15`) saves
/// compute wherever 15-token verification costs much more than 7-token verification:
/// wide MoEs (more active experts) and non-CUDA (Vulkan) discrete GPUs. Dense CUDA
/// GPUs stay on full-15; CPUs rest immediately via BlockDraftGate without extra
/// half-block probe steps on plain prose.
fn should_use_half_block_dflash(is_moe: bool, want_cpu: bool, is_cuda: bool) -> bool {
    is_moe || (!want_cpu && !is_cuda)
}

fn model_is_moe(model: &LlamaModel) -> bool {
    let Ok(arch) = model.meta_val_str("general.architecture") else {
        return false;
    };
    model
        .meta_val_str(&format!("{arch}.expert_count"))
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .is_some_and(|n| n > 1)
}
/// Room for the helper model's guesses in one step, not a target: `DraftDepth` goes one
/// deeper only while that is faster on this computer, so slow ones never get near it.
const DEEPEST_DRAFT: i32 = 32;

/// llama.cpp's Vulkan engine has a separate graphics program for a step of 1, 2, ... 8
/// words and one kind for all longer ones, and makes each when it is first needed. On a
/// new install that took an Intel laptop chip 6.8 and 9.3 s, in the middle of an answer.
const STEP_SIZES: usize = 9;
/// Seconds after which no further step size is made ready: a slow computer goes on at the next launch.
const PATIENCE: u64 = 90;

/// The note that says every step of this engine was made ready on this computer. The graphics
/// driver keeps the programs on disk, so once is enough until llama.cpp or the driver changes.
fn steps_note(model: &LlamaModel) -> Option<std::path::PathBuf> {
    let engine = disk_cache_model_sig(model, should_use_quantized_kv(model));
    let sig = format!("{engine:016x}|{}|helper={}", crate::hardware::graphics_drivers(), helper_on_card(model));
    Some(disk_prompt_cache_dir()?.join(format!("steps_{:016x}.ready", fnv1a_64(sig.as_bytes()))))
}

/// The helper of this engine is loaded, on the graphics card.
fn helper_on_card(model: &LlamaModel) -> bool {
    mtp_enabled() && mtp_draft_slot().lock().is_ok_and(|slot| slot.as_ref().is_some_and(|h| h.on_gpu && h.target_model_sig == (model.size(), model.n_vocab())))
}

/// Take a step of each size once, on a small conversation that is thrown away, right after
/// the launch and while nobody waits. A message stops it, for good: made ready between
/// answers, it held the next message back up to 9 s (Gemma E4B, 26 Dec). What is not ready
/// then is made in the answer that needs it. Done once per computer (`steps_note`); the
/// launches after that only read a short message (`read_like_a_message`).
pub(crate) fn prepare_step_sizes(backend: &LlamaBackend, model: &LlamaModel) {
    let on_vulkan = crate::engine_backends::gpu_engine() == Some(crate::engine_backends::GpuEngine::Vulkan) && !is_processor_only_context();
    if !on_vulkan {
        return;
    }
    // Every engine reads messages and writes word by word; longer steps are for guesses.
    let guesses = prompt_lookup_enabled() && can_undo_guesses(can_rewind(model), step_back_room());
    let longest = if guesses { STEP_SIZES } else { 1 };
    let note = steps_note(model);
    if note.as_ref().is_some_and(|note| note.exists()) {
        match read_like_a_message(backend, model) {
            Ok(took) => log::info!("First message made ready, ms {took:?}"),
            Err(error) => log::info!("First message not made ready: {error}"),
        }
        return;
    }
    let started = std::time::Instant::now();
    if !prepare_reading(backend, model) || !prepare_helper_first(backend, model) {
        log::info!("Steps not made ready: a message came first");
        return;
    }
    let took = walk_step_sizes(longest, || someone_waits() || started.elapsed().as_secs() >= PATIENCE, {
        let mut context = None;
        move |size| {
            if context.is_none() {
                let params = context_params_at(256, should_use_quantized_kv(model)).with_n_batch(32).with_n_ubatch(32);
                context = Some(model.new_context(backend, params).context("no room for a small conversation")?);
            }
            let ctx = context.as_mut().expect("made just above");
            ctx.clear_kv_cache();
            let word = *model.str_to_token("ok", AddBos::Always)?.first().context("no words")?;
            let mut batch = LlamaBatch::new(size, 1);
            for at in 0..size {
                // Every word's output is asked for, as when guesses are checked.
                batch.add(word, at as i32, &[0], true)?;
            }
            ctx.decode(&mut batch)?;
            ctx.synchronize();
            Ok(())
        }
    });
    log::info!("Steps made ready up to {} of {longest} words, ms {took:?}", took.len());
    if took.len() == longest {
        if let Some(Err(error)) = note.map(|note| std::fs::write(note, "")) {
            log::info!("No note that the steps are ready: {error}");
        }
    }
}

/// Words read one after the other in one conversation. llama.cpp reads up to 32, up to 64
/// and more words at once with a program each, and takes others again when the message times
/// the conversation is large, as in every real chat: hence the long start. The instructions
/// bring the first one, but not when they come from the disk, as after a new graphics
/// driver: the first message then waited 6 to 7 s (Gemma E2B, Core Ultra 5, 25 Dec).
const MESSAGE_SIZES: [usize; 3] = [512, 48, 24];

/// What every first answer needs before its first word: reading a message.
/// False when a message is waiting.
fn prepare_reading(backend: &LlamaBackend, model: &LlamaModel) -> bool {
    const AT_ONCE: usize = 128;
    let mut took = Vec::new();
    let mut read_all = || -> Result<bool> {
        let params = context_params_at(1024, should_use_quantized_kv(model))
            .with_n_batch(AT_ONCE as u32)
            .with_n_ubatch(AT_ONCE as u32);
        let mut ctx = model.new_context(backend, params).context("no room for a small conversation")?;
        let word = *model.str_to_token("ok", AddBos::Always)?.first().context("no words")?;
        let mut batch = LlamaBatch::new(AT_ONCE, 1);
        let mut at = 0;
        for size in MESSAGE_SIZES {
            let started = std::time::Instant::now();
            let end = at + size;
            while at < end {
                if someone_waits() {
                    return Ok(false);
                }
                batch.clear();
                for _ in 0..AT_ONCE.min(end - at) {
                    batch.add(word, at as i32, &[0], at + 1 == end)?;
                    at += 1;
                }
                ctx.decode(&mut batch)?;
                ctx.synchronize();
            }
            took.push(started.elapsed().as_millis());
        }
        Ok(true)
    };
    match read_all() {
        Ok(true) => {}
        Ok(false) => return false,
        Err(error) => log::info!("Reading not made ready: {error}"),
    }
    log::info!("Reading made ready, ms {took:?} (messages of {MESSAGE_SIZES:?} words)");
    true
}

/// What the driver does not keep: llama.cpp makes some programs new in every process, at
/// the first reading. After the instructions came from the disk that was the first message,
/// 1 to 1.7 s longer (Core Ultra 5, 26 Dec). So a short one is read here as a real one is,
/// after the kept instructions, in three pieces; a message goes first between two of them.
fn read_like_a_message(backend: &LlamaBackend, model: &LlamaModel) -> Result<Vec<u128>> {
    // A first message is about 100 words long; shorter ones have a program each up to 64 and 32.
    const PIECES: [usize; 3] = [100, 48, 24];
    let mut took = Vec::new();
    if someone_waits() {
        return Ok(took);
    }
    let kept = checkpoint().lock().map_err(|_| anyhow::anyhow!("the kept instructions are locked"))?;
    let key = model.identity_key();
    let instructions = kept.instructions.iter().find(|saved| saved.model_key == key).context("no instructions kept")?;
    let mut at = instructions.tokens.len();
    let window = (at + PIECES.iter().sum::<usize>() + 1).next_multiple_of(256) as u32;
    let mut ctx = model
        .new_context(backend, context_params_at(window, should_use_quantized_kv(model)))
        .context("no room for a small conversation")?;
    ctx.state_seq_set(&instructions.state, 0).map_err(|error| anyhow::anyhow!("the instructions do not load: {error}"))?;
    drop(kept);
    let word = *model.str_to_token("ok", AddBos::Never)?.first().context("no words")?;
    for size in PIECES {
        if someone_waits() {
            break;
        }
        let started = std::time::Instant::now();
        let mut batch = LlamaBatch::new(size, 1);
        for i in 0..size {
            batch.add(word, (at + i) as i32, &[0], i + 1 == size)?;
        }
        ctx.decode(&mut batch)?;
        ctx.synchronize();
        at += size;
        took.push(started.elapsed().as_millis());
    }
    Ok(took)
}

/// The helper, when it is on the card. False when a message is waiting.
fn prepare_helper_first(backend: &LlamaBackend, model: &LlamaModel) -> bool {
    if !helper_on_card(model) {
        return true;
    }
    if someone_waits() {
        return false;
    }
    let started = std::time::Instant::now();
    if let Err(error) = prepare_helper(backend, model) {
        log::info!("Helper not made ready: {error}");
    }
    log::info!("Helper made ready in {} ms", started.elapsed().as_millis());
    true
}

/// True when the speculative draft context owns its own KV cache (standalone
/// drafters like DFlash/EAGLE-3/Simple, or built-in NextN MTP layers like
/// Qwen 4 / DeepSeek that run their own attention layer instead of sharing
/// `target_ctx`'s KV cache as Gemma 4 MTP does).
fn draft_has_own_kv(
    kind: llama_cpp_2::speculative::SpeculativeKind,
    target_n_layer_nextn: u32,
) -> bool {
    !kind.needs_mtp_context() || target_n_layer_nextn > 0
}

/// The helper's context: the engine's own settings, configured for the exact
/// speculative kind (Gemma 4 shared-KV MTP vs built-in NextN MTP vs
/// DFlash/DFlash2/DSpark/LiliCorr vs EAGLE-3).
fn helper_params_for_kind(
    params: LlamaContextParams,
    window: u32,
    on_card: bool,
    kind: llama_cpp_2::speculative::SpeculativeKind,
    n_max: i32,
    full_prefill_batch: bool,
) -> LlamaContextParams {
    let ctx_type = if kind.needs_mtp_context() {
        llama_cpp_2::context::params::LlamaContextType::Mtp
    } else {
        llama_cpp_2::context::params::LlamaContextType::Default
    };
    let mut params = params
        .with_n_ctx(NonZeroU32::new(window))
        .with_context_type(ctx_type)
        .with_n_rs_seq(0)
        // Draft helpers (MTP / DFlash / EAGLE-3) are dense models and must never
        // inherit the target MoE model's `-cmoe` expert cache settings (llama.cpp
        // rejects `moe_cache_size > 0` on any non-MoE draft model).
        .with_moe_cache_size(0)
        .with_moe_cache_cpu_share(0.0);
    // Built-in NextN MTP (Qwen 4 / DeepSeek) decodes every prefill chunk into
    // `ctx_dft` in a single `llama_process()` call, so it must keep the target's
    // prefill batch size. Block drafters (DFlash/DSpark/LiliCorr) also prefill
    // target features across the full prompt, so give them a 512-token microbatch
    // instead of 64 (8x fewer GPU/iGPU prefill dispatches on 2K-8K prompts).
    if !full_prefill_batch {
        let draft_batch = if kind.is_block_drafter() { window.min(512).max(64) } else { 64 };
        params = params.with_n_batch(draft_batch).with_n_ubatch(draft_batch);
    }
    if kind.is_block_drafter() {
        // DFlash/DFlash2/DSpark/LiliCorr decode anchor + n_max masks in one pass
        // and attach a backend sampler that needs n_max + 1 outputs per sequence.
        let per_seq = (n_max + 1).max(1) as u32;
        params = params
            .with_n_outputs_max(per_seq)
            .with_n_outputs_max_per_seq(per_seq);
    }
    if on_card { params } else { params.with_op_offload(false) }
}

/// The helper has programs of its own on the graphics chip: for reading a message, for a
/// guess, and for reading what became of it. Made ready with one round in a small
/// conversation; in the first answer they took 11 s (Gemma E2B, Core Ultra 5, 25 Dec).
fn prepare_helper(backend: &LlamaBackend, model: &LlamaModel) -> Result<()> {
    const WINDOW: u32 = 256;
    if !mtp_enabled() {
        return Ok(());
    }
    // Kept locked, so the helper cannot be unloaded meanwhile.
    let slot = mtp_draft_slot().lock().map_err(|_| anyhow::anyhow!("the helper is not available"))?;
    let Some(helper) = slot.as_ref().filter(|h| h.on_gpu && h.target_model_sig == (model.size(), model.n_vocab())) else {
        return Ok(());
    };
    let n_max = if helper.kind.is_block_drafter() { DEEPEST_DRAFT } else { 1 };
    let params = || context_params_at(WINDOW, should_use_quantized_kv(model)).with_n_batch(64).with_n_ubatch(64);
    let ctx = model.new_context(backend, params())?;
    let draft_params = helper_params_for_kind(params(), WINDOW, true, helper.kind, n_max, false);
    let draft_ctx = helper.draft_model.new_context_with_ctx_other(backend, draft_params, &ctx)?;
    let settings = llama_cpp_2::speculative::MtpSpeculativeParams { n_max, n_min: 0, p_min: 0.0 };
    let mut mtp = llama_cpp_2::speculative::MtpSpeculative::new_with_kind(ctx, draft_ctx, helper.kind, settings)?;

    let word = *model.str_to_token("ok", AddBos::Always)?.first().context("no words")?;
    let mut read = vec![word; 24];
    mtp.begin(&read)?;
    let mut batch = LlamaBatch::new(read.len(), 1);
    for at in 0..read.len() {
        batch.add(word, at as i32, &[0], at + 1 == read.len())?;
    }
    mtp.target_context_mut().decode(&mut batch)?;
    mtp.process(&batch)?;
    for _ in 0..2 {
        let at = read.len() as i32;
        let drafted = mtp.draft(at, word, &read, n_max as usize)?;
        if helper.kind.is_block_drafter() {
            let _ = mtp.draft_context_mut().clear_kv_cache_seq(Some(0), Some(at as u32), None);
        }
        let Some(guess) = drafted.first().copied() else { break };
        batch.clear();
        batch.add(word, at, &[0], true)?;
        batch.add(guess, at + 1, &[0], true)?;
        mtp.target_context_mut().decode(&mut batch)?;
        mtp.process(&batch)?;
        mtp.accept(1)?;
        read.extend([word, guess]);
    }
    mtp.target_context_mut().synchronize();
    Ok(())
}

/// The order of `prepare_step_sizes`, apart from the engine: runs `step` for each size up to
/// `longest`, until `stop` or an error. Returns what each took, in milliseconds.
fn walk_step_sizes(longest: usize, stop: impl Fn() -> bool, mut step: impl FnMut(usize) -> Result<()>) -> Vec<u128> {
    let mut took = Vec::new();
    for size in 1..=longest {
        if stop() {
            break;
        }
        let started = std::time::Instant::now();
        if let Err(error) = step(size) {
            log::info!("Steps not made ready: {error}");
            break;
        }
        took.push(started.elapsed().as_millis());
    }
    took
}

/// Words every conversation with the engine in use can take back after a wrong guess,
/// decided once as it loads (`decide_step_back_room`). Fitting an engine to the card,
/// before it loads, leaves it out: it is only ever taken when it is small.
static STEP_BACK_ROOM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub(crate) fn step_back_room() -> u32 {
    // The speed test's copy on the processor: an engine loaded there has no room either.
    if is_force_processor_only() {
        return 0;
    }
    STEP_BACK_ROOM.load(std::sync::atomic::Ordering::Relaxed)
}

/// The room to take back a guess may cost this share of the engine's own size.
const STEP_BACK_SHARE: u64 = 100;
/// Full block_size=16 rewind room for hybrid models paired with DFlash/DFlash2 drafters
/// (up to 15 rejected draft tokens in one verification batch).
const DFLASH_STEP_BACK_ROOM: u32 = 16;
const BLOCK_DRAFTER_STEP_BACK_SHARE: u64 = 50;

fn step_back_is_cheap(extra: u64, engine: u64) -> bool {
    extra <= engine / STEP_BACK_SHARE
}

fn block_drafter_step_back_is_cheap(extra: u64, engine: u64) -> bool {
    extra <= engine / BLOCK_DRAFTER_STEP_BACK_SHARE
}

fn should_request_step_back_room(
    copies: bool,
    has_builtin_mtp: bool,
    has_block_drafter: bool,
    auto_pays: bool,
    cpu_block_enabled: bool,
    can_rewind: bool,
) -> bool {
    let allow_block_room = has_block_drafter && (auto_pays || cpu_block_enabled);
    (copies || has_builtin_mtp || allow_block_room) && !can_rewind
}

/// Decide whether this engine's conversations keep room to take back wrong guesses.
/// Only models with a running state (Qwen3.5, LFM2, LFM3, Nemotron-H...) need it asked for.
/// Some keep a few numbers per word, others a whole copy of the state (Nemotron 3 Nano
/// 4B: 81 MB grew to 568), so the difference is measured on two tiny conversations.
/// Compared with the engine's size, not with free memory: the answer must stay the same
/// between two starts, or the conversations saved on disk would no longer load.
pub(crate) fn decide_step_back_room(backend: &LlamaBackend, model: &LlamaModel, model_path: &str) {
    let bytes = |room: u32| -> Option<u64> {
        let params = context_params_at(256, should_use_quantized_kv(model))
            .with_n_batch(32)
            .with_n_ubatch(32)
            .with_n_rs_seq(room);
        // llama.cpp gives no room to a model that cannot step back whatever it is asked.
        model.new_context(backend, params).ok().filter(|context| context.n_rs_seq() == room).map(|context| context.context_bytes() as u64)
    };
    let has_block_drafter = mtp_enabled()
        && speculative_companion_path(model_path, true).is_some_and(|p| {
            llama_cpp_2::speculative::SpeculativeKind::infer_from_gguf(&p).is_block_drafter()
        });
    let has_builtin_mtp = mtp_enabled() && model.n_layer_nextn() > 0;
    let auto_pays = copying_pays_with_running_state(
        crate::runtime::gpu_layers_in_use(),
        crate::runtime::experts_run_from_memory(),
    );
    let copies = crate::engine_tuning::copying().unwrap_or(auto_pays);
    let needs_room = should_request_step_back_room(
        copies,
        has_builtin_mtp,
        has_block_drafter,
        auto_pays,
        cpu_block_drafters_enabled_here(),
        can_rewind(model),
    );
    let room = if !needs_room {
        0
    } else if let Some(without) = bytes(0) {
        let mut chosen = 0u32;
        if has_block_drafter {
            if let Some(with_block) = bytes(DFLASH_STEP_BACK_ROOM) {
                let extra = with_block.saturating_sub(without);
                let cheap = block_drafter_step_back_is_cheap(extra, model.size());
                log::info!(
                    "Room to take back {DFLASH_STEP_BACK_ROOM} words (block drafter): {} KB more per conversation, {}",
                    extra / 1024,
                    if cheap { "kept" } else { "too much for this engine, checking 6-word room" }
                );
                if cheap {
                    chosen = DFLASH_STEP_BACK_ROOM;
                }
            }
        }
        if chosen == 0 && (copies || has_builtin_mtp) {
            let wanted = PROMPT_LOOKUP_DRAFT as u32;
            if let Some(with) = bytes(wanted) {
                let extra = with.saturating_sub(without);
                let cheap = step_back_is_cheap(extra, model.size());
                log::info!(
                    "Room to take back {wanted} words: {} KB more per conversation, {}",
                    extra / 1024,
                    if cheap { "kept" } else { "too much for this engine, so no guessing from the text" }
                );
                if cheap {
                    chosen = wanted;
                }
            }
        }
        chosen
    } else {
        0
    };
    STEP_BACK_ROOM.store(room, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a wrong guess can be undone: the model keeps one entry per word, or its
/// running state can be taken back by a whole guess.
fn can_undo_guesses(rewinds: bool, step_back: u32) -> bool {
    rewinds || step_back as usize >= PROMPT_LOOKUP_DRAFT
}

/// Take back every word from `from` on. llama.cpp may refuse for a model with a running
/// state; writing on would then mix the wrong guesses into the answer.
fn undo_guesses(ctx: &mut LlamaContext, from: i32) -> Result<()> {
    match ctx.clear_kv_cache_seq(Some(0), Some(from as u32), None) {
        Ok(true) => Ok(()),
        Ok(false) => anyhow::bail!("The engine could not take back its wrong guesses"),
        Err(error) => Err(error).context("The engine could not take back its wrong guesses"),
    }
}

/// Whether copying from the text pays for a model with a running state: only with all of
/// it on the graphics card, its experts too. The room to take a wrong guess back slows every word a little.
/// On a laptop's chip that cost plain answers 3 to 5%, and tables and edits won 28 to 120%;
/// on its processor nearly everything lost (Qwen3.5 4B, LFM2.5, LFM3, 25 Dec).
fn copying_pays_with_running_state(layers: Option<(u32, u32)>, experts_in_memory: bool) -> bool {
    !experts_in_memory && layers.is_some_and(|(on_card, total)| total > 0 && on_card >= total)
}

fn prompt_lookup_enabled() -> bool {
    crate::engine_tuning::copying() != Some(false)
}

/// Full-context O(1) incremental 4-gram hash index for Prompt Lookup Decoding.
///
/// Replaces the fixed 8,192-token linear scan so long coding-agent sessions and
/// 32K-131K documents still trigger instant 15-token zero-cost speculative drafts
/// even when the referenced file was read tens of thousands of tokens earlier.
/// Stores the 4 most recent end positions per 4-gram (fixed inline array, zero
/// per-bucket heap allocations) and verifies exact token equality on every hit.
struct PromptLookupIndex {
    table: std::collections::HashMap<u64, [u32; 4]>,
    indexed_len: usize,
}

impl PromptLookupIndex {
    fn new(capacity_hint: usize) -> Self {
        Self {
            table: std::collections::HashMap::with_capacity(capacity_hint.min(65_536)),
            indexed_len: 0,
        }
    }

    #[inline]
    fn hash4(a: LlamaToken, b: LlamaToken, c: LlamaToken, d: LlamaToken) -> u64 {
        let mut h = (a.0 as u32 as u64) | ((b.0 as u32 as u64) << 32);
        h = h.wrapping_mul(0x9e3779b97f4a7c15);
        h ^= (c.0 as u32 as u64) | ((d.0 as u32 as u64) << 32);
        h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        h ^ (h >> 31)
    }

    fn sync(&mut self, history: &[LlamaToken]) {
        if history.len() < self.indexed_len {
            self.table.clear();
            self.indexed_len = 0;
        }
        let start = self.indexed_len.max(3);
        let limit = history.len().min(u32::MAX as usize);
        for end in start..limit {
            let h = Self::hash4(
                history[end - 3],
                history[end - 2],
                history[end - 1],
                history[end],
            );
            let slot = self.table.entry(h).or_insert([u32::MAX; 4]);
            let pos = end as u32;
            if slot[0] != pos {
                slot[3] = slot[2];
                slot[2] = slot[1];
                slot[1] = slot[0];
                slot[0] = pos;
            }
        }
        self.indexed_len = limit;
    }

    fn draft(
        &mut self,
        history: &[LlamaToken],
        last_token: LlamaToken,
        min_n: usize,
        max_n: usize,
        max_draft: usize,
    ) -> Vec<LlamaToken> {
        if max_draft == 0 || min_n < 4 || history.len() < 3 || history.len() + 1 < min_n {
            return Vec::new();
        }
        self.sync(history);
        let len = history.len();
        let h = Self::hash4(
            history[len - 3],
            history[len - 2],
            history[len - 1],
            last_token,
        );
        let Some(&candidates) = self.table.get(&h) else {
            return Vec::new();
        };
        let upper_n = max_n.min(len + 1);
        for n in (min_n..=upper_n).rev() {
            let prefix_len = n - 1;
            if len < prefix_len + 2 {
                continue;
            }
            let tail_prefix = &history[len - prefix_len..];
            for &raw_end in &candidates {
                if raw_end == u32::MAX {
                    break;
                }
                let end = raw_end as usize;
                if end < prefix_len || end + 1 >= len {
                    continue;
                }
                if history[end] == last_token && &history[end - prefix_len..end] == tail_prefix {
                    let start = end + 1;
                    let avail = (len - start).min(max_draft);
                    if avail > 0 {
                        return history[start..start + avail].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

/// Find the most recent occurrence of the trailing n-gram `[..., last_token]` inside
/// `history` (prompt + previously generated tokens) and return up to `max_draft` tokens
/// that followed it. Pure, zero-RAM, ~2-5 us per step, 100% lossless once verified.
#[cfg_attr(not(test), allow(dead_code))]
fn prompt_lookup_draft(
    history: &[LlamaToken],
    last_token: LlamaToken,
    min_n: usize,
    max_n: usize,
    max_draft: usize,
) -> Vec<LlamaToken> {
    if max_draft == 0 || min_n < 2 || history.len() + 1 < min_n {
        return Vec::new();
    }
    let scan_start = history.len().saturating_sub(8_192);
    let upper_n = max_n.min(history.len() + 1);
    for n in (min_n..=upper_n).rev() {
        let prefix_len = n - 1;
        if history.len() < prefix_len + 2 {
            continue;
        }
        let tail_prefix = &history[history.len() - prefix_len..];
        let last_possible = history.len() - 2; // needs at least 1 token after `end`
        let first_possible = scan_start + prefix_len;
        if last_possible < first_possible {
            continue;
        }
        let mut end = last_possible;
        loop {
            if history[end] == last_token && &history[end - prefix_len..end] == tail_prefix {
                let start = end + 1;
                let avail = (history.len() - start).min(max_draft);
                if avail > 0 {
                    return history[start..start + avail].to_vec();
                }
            }
            if end == first_possible {
                break;
            }
            end -= 1;
        }
    }
    Vec::new()
}

fn common_prefix_len(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// How much of `prompt` the model has already read, given what it read last
/// time. Pure so the rule that protects the reply can be tested without a
/// model: the last token is ALWAYS re-read, because sampling needs its logits
/// and a restored state carries none. Reuse the whole prompt and the model has
/// nothing to predict from.
///
/// `can_rewind` is false for engines whose memory is a running state rather
/// than one entry per token — recurrent and hybrid designs (LFM2, Qwen3.5,
/// Mamba-style, Granite 4…). They cannot be taken back to an earlier word: the
/// state is where the LAST read ended. Reusing part of it anyway handed the
/// engine new words at a position it had already passed, and every second
/// message failed with "Failed to run prefill batch" (Hector's Code attempts
/// with LFM2.5 and both Qwen3.5 engines, 2026-09-26). For them only an exact
/// continuation counts: everything read last time is the start of this prompt.
fn reusable_prefix_len(previously_read: &[LlamaToken], prompt: &[LlamaToken], can_rewind: bool) -> usize {
    let shared = common_prefix_len(previously_read, prompt).min(prompt.len().saturating_sub(1));
    if shared < MIN_PREFIX_REUSE || (!can_rewind && shared < previously_read.len()) {
        0
    } else {
        shared
    }
}

/// Whether this engine's memory can be cut back to an earlier word. See
/// `reusable_prefix_len`: false for recurrent and hybrid designs, true for the
/// ordinary kind that keeps one entry per word.
pub(crate) fn can_rewind(model: &LlamaModel) -> bool {
    !(model.is_recurrent() || model.is_hybrid())
}

/// The engine refused a pass: what it had read so far is no longer usable.
fn pass_failed(pass: &str, error: impl std::fmt::Display) -> anyhow::Error {
    forget_prefix_cache();
    if !is_processor_only_context() {
        crate::cuda_check::engine_failed();
        crate::hip_check::engine_failed();
    }
    anyhow::anyhow!("Failed to run {pass}: {error}")
}

/// Drop anything remembered for this model — called when a model is unloaded or
/// swapped, so a stale state can never meet a different set of weights.
pub fn forget_prefix_cache() {
    if let Ok(mut slot) = resident_context().lock() {
        *slot = None;
    }
    if let Ok(mut cache) = prefix_cache().lock() {
        *cache = None;
    }
    if let Ok(mut cache) = checkpoint().lock() {
        *cache = Checkpoints::default();
    }
    // The routing instructions' state belongs to the same model.
    if let Ok(mut cache) = route_prefix().lock() {
        *cache = None;
    }
    // A new engine has its own appetite: its window is chosen afresh.
    forget_steady_windows();
    if let Ok(mut last) = last_disk_chat_save().lock() {
        *last = None;
    }
    if let Ok(mut corpus) = SESSION_PLD_CORPUS.lock() {
        *corpus = None;
    }
}

/// Restore as much of this prompt as the model has already read. Returns the
/// number of leading tokens now present in the context, which is where prefill
/// starts. Zero means "read it all", which is what always used to happen.
fn reuse_prefix(
    ctx: &mut LlamaContext,
    model: &LlamaModel,
    model_key: usize,
    ctx_window: u32,
    tokens: &[LlamaToken],
) -> usize {
    let Ok(cache) = prefix_cache().lock() else {
        return 0;
    };
    let Some(cached) = cache.as_ref() else {
        return 0;
    };
    // Any window it fits in (see `restore_checkpoint`); llama.cpp refuses a
    // state that does not fit, and the read below starts from nothing then.
    if cached.model_key != model_key || cached.tokens.len() >= ctx_window as usize {
        return 0;
    }
    let reusable = reusable_prefix_len(&cached.tokens, tokens, can_rewind(model));
    if reusable == 0 {
        return 0;
    }
    if let Err(error) = ctx.state_seq_set(&cached.state, 0) {
        log::warn!("Could not reuse what the model already read; reading it again: {error}");
        ctx.clear_kv_cache();
        return 0;
    }
    // The restored state may run past where the prompts diverge — that tail
    // belongs to a different conversation now, so it goes.
    if let Err(error) = ctx.clear_kv_cache_seq(Some(0), Some(reusable as u32), None) {
        log::warn!("Could not trim the reused context; reading it again: {error}");
        ctx.clear_kv_cache();
        return 0;
    }
    // An engine with sliding-window attention keeps only the last few hundred
    // words in most layers. Cut back to `reusable`, those layers must still
    // hold the window just before it, or the engine carries on with a hole in
    // its recent memory. Gemma 4 E2B (window 512) twice answered as if no
    // question had been asked — "Please provide a question or a topic" to
    // "Explain photosynthesis." (2026-09-28). llama.cpp's own server makes the
    // same check before reusing a cache.
    let pos_min = ctx.kv_cache_seq_pos_min(0);
    let pos_max = ctx.kv_cache_seq_pos_max(0);
    if !prefix_intact(pos_min, pos_max, reusable, sliding_window(model), can_rewind(model)) {
        log::info!(
            "Not reusing {reusable} tokens: the sliding window before them is gone (oldest kept {pos_min}, newest {pos_max})"
        );
        ctx.clear_kv_cache();
        return 0;
    }
    reusable
}

/// The engine's sliding-attention window in tokens, from its own file, or
/// None when it attends to everything.
fn sliding_window(model: &LlamaModel) -> Option<usize> {
    let arch = model.meta_val_str("general.architecture").ok()?;
    let window: usize = model
        .meta_val_str(&format!("{arch}.attention.sliding_window"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    (window > 0).then_some(window)
}

/// Whether the positions a reused prefix needs are still in memory: the
/// window before `reused` for a sliding-window engine, everything otherwise.
/// `pos_min` is the oldest position kept (-1 when nothing is).
///
/// Nothing kept is not intact. -1 passed as "old enough": after a long answer
/// the sliding-window layers hold only positions past the shared start, the cut
/// back to it empties them, and E2B carried on with no recent memory at all —
/// "tell me what you'd like to ask" to a clear question (2026-10-04, a 621-token
/// answer before it).
fn window_intact(pos_min: i32, reused: usize, window: Option<usize>) -> bool {
    let needed_from = match window {
        Some(window) => reused.saturating_sub(window),
        None => 0,
    };
    pos_min >= 0 && pos_min <= needed_from as i32
}

/// Whether the cached state covering `0..reused` is intact for reuse across all
/// llama.cpp memory types:
/// - Ordinary / sliding-window KV (`can_rewind = true`): checks `window_intact`.
/// - Recurrent and hybrid Attention+Recurrent (`can_rewind = false`, e.g. Qwen 3.5,
///   Qwen 4, LFM 2.5, Nemotron-H, Mamba): the recurrent layer holds a single running
///   cell at `reused - 1`, so `llama_memory_hybrid::seq_pos_min` returns
///   `max(attn_min, recr_min) == reused - 1` and `seq_pos_max` returns
///   `min(attn_max, recr_max) == reused - 1` (or `-1` if either cache is empty).
fn prefix_intact(
    pos_min: i32,
    pos_max: i32,
    reused: usize,
    window: Option<usize>,
    can_rewind: bool,
) -> bool {
    if reused == 0 {
        return false;
    }
    if !can_rewind {
        return pos_min >= 0 && pos_max == (reused as i32) - 1;
    }
    window_intact(pos_min, reused, window)
}

/// Remember what the model has read, for the next message to start from.
fn remember_prefix(ctx: &LlamaContext, model_key: usize, ctx_window: u32, tokens: Vec<LlamaToken>) {
    let state = match ctx.state_seq_get(0, LlamaStateSeqFlags::empty()) {
        Ok(state) => state,
        Err(error) => {
            log::warn!("Could not keep what the model read: {error}");
            return;
        }
    };
    // A snapshot is worth memory, not all of it. On a machine with little left
    // the copy is the wrong trade, so it is simply not kept.
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let available = crate::hardware::available_memory_bytes(&sys) as usize;
    let snapshot = state.byte_len();
    let replaced_bytes = prefix_cache()
        .lock()
        .ok()
        .and_then(|c| c.as_ref().map(|p| p.state.byte_len()))
        .unwrap_or(0);
    let (fits, total_after) = snapshot_fits_budget(
        total_snapshot_bytes(),
        replaced_bytes,
        snapshot,
        available,
    );
    if !fits {
        log::info!(
            "Not keeping the read context: {} MB total snapshots against {} MB free",
            total_after / 1_048_576,
            available / 1_048_576
        );
        if let Ok(mut cache) = prefix_cache().lock() {
            *cache = None;
        }
        return;
    }
    if let Ok(mut cache) = prefix_cache().lock() {
        *cache = Some(PrefixCache {
            model_key,
            n_ctx: ctx_window,
            tokens,
            state,
        });
    }
}

/// Clamp the requested context window to what available RAM can safely hold (so
/// the KV cache fits). Pure (RAM passed in) for testability. CRITICAL: this same
/// clamped value must drive the prompt-length guard and output-token cap in the
/// generate functions — otherwise a prompt that fits the *requested* window but
/// not the RAM-clamped one slips past the guard and crashes llama.cpp mid-decode
/// ("failed to find a memory slot for batch").
fn clamp_ctx_to_available_ram(requested: u32, avail_gb: u64, quantized_kv: bool) -> u32 {
    // Q8 KV is roughly half the size of F16. Applying its ceilings unchanged
    // to the F16 fallback can overcommit memory and native-abort, so the safe
    // F16 tiers are intentionally lower.
    // The bands keep rising past 8 GB, where this used to hand back whatever
    // was asked for. That was safe only because every model in the catalog
    // declared a small context; the moment a model declares the window it was
    // actually trained for, "plenty of memory" stops being a reason to skip the
    // check and becomes the reason to make it.
    //
    // Measured from the GGUF headers (2026-09-21), KV cache at Q8_0:
    //   Gemma 4 E4B    32k = 2.6 GB    64k = 5.3 GB    128k = 10.5 GB
    //   Gemma 4 E2B    32k = 1.1 GB    64k = 2.2 GB    128k = 4.4 GB
    //   Phi-4 Mini     32k = 2.0 GB    64k = 4.0 GB    128k = 8.0 GB
    //   Qwen3.5 9B     32k = 2.0 GB    64k = 4.0 GB    128k = 8.0 GB
    // Each band below leaves roughly twice the cache's size free, because the
    // cache is not the only thing that has to fit and a failed allocation deep
    // inside ggml aborts the process rather than returning an error.
    if quantized_kv {
        if avail_gb < 2 {
            requested.min(4_096)
        } else if avail_gb < 4 {
            requested.min(8_192)
        } else if avail_gb < 8 {
            requested.min(16_384)
        } else if avail_gb < 14 {
            requested.min(32_768)
        } else if avail_gb < 26 {
            requested.min(65_536)
        } else if avail_gb < 50 {
            requested.min(131_072)
        } else {
            requested
        }
    } else if avail_gb < 4 {
        requested.min(4_096)
    } else if avail_gb < 8 {
        requested.min(8_192)
    } else if avail_gb < 14 {
        requested.min(16_384)
    } else if avail_gb < 26 {
        requested.min(32_768)
    } else if avail_gb < 50 {
        requested.min(65_536)
    } else {
        requested
    }
}

/// The window last used for this request, while it is still safe. Free memory
/// moves a little between messages, and at a band's edge the window flipped:
/// friends' 0.1.42 logs (2026-10-01) read 32k at 13 GB free then 64k at 14 GB,
/// and 32k then 16k, and since every snapshot belongs to one window size, the
/// next message read its whole prompt again. Shrinking when memory really
/// drops stays immediate; growing waits for the next engine load.
#[cfg(test)]
fn steady_window(requested: u32, quantized_kv: bool, safe_now: u32) -> u32 {
    steady_window_inner(requested, quantized_kv, safe_now, true)
}

fn steady_window_inner(requested: u32, quantized_kv: bool, safe_now: u32, commit: bool) -> u32 {
    let Ok(mut windows) = steady_windows().lock() else {
        return safe_now;
    };
    let (chosen, higher_in_a_row) = steady_choice(windows.get(&(requested, quantized_kv)).copied(), safe_now);
    if commit {
        windows.insert((requested, quantized_kv), (chosen, higher_in_a_row));
    }
    chosen
}

/// The window to use and how many checks in a row a bigger one has been safe. Down at
/// once when memory is short; back up only after five checks in a row allow it. It used
/// to go down only: one tight moment (a load, a browser) held a 16 GB laptop at 4,096
/// for the rest of the session (robot logs, every turn, 12-13 Nov).
fn steady_choice(last: Option<(u32, u32)>, safe_now: u32) -> (u32, u32) {
    const UP_AFTER: u32 = 5;
    match last {
        Some((window, _)) if window > safe_now => (safe_now, 0),
        Some((window, higher)) if window < safe_now => {
            if higher + 1 >= UP_AFTER {
                (safe_now, 0)
            } else {
                (window, higher + 1)
            }
        }
        Some((window, _)) => (window, 0),
        None => (safe_now, 0),
    }
}

fn steady_windows() -> &'static Mutex<std::collections::HashMap<(u32, bool), (u32, u32)>> {
    static WINDOWS: OnceLock<Mutex<std::collections::HashMap<(u32, bool), (u32, u32)>>> = OnceLock::new();
    WINDOWS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn forget_steady_windows() {
    if let Ok(mut windows) = steady_windows().lock() {
        windows.clear();
    }
}

/// How many threads to generate on, given the machine's PHYSICAL core count.
///
/// Leaving a core free keeps the interface responsive while the model works,
/// which is worth a little throughput on a big machine and is ruinous on a
/// small one: subtracting one from a dual-core meant generating on a SINGLE
/// core, with half the computer idle, and generation is the part the user sits
/// and waits through. A laptop reporting one minute per answer is exactly where
/// that tax is least affordable.
///
/// So the core is only held back where there are enough of them to spare it.
/// Below that, the machine that most needs the speed gets all of it.
fn inference_threads(physical_cores: usize) -> usize {
    const ENOUGH_TO_SPARE_ONE: usize = 4;
    if physical_cores >= ENOUGH_TO_SPARE_ONE {
        physical_cores - 1
    } else {
        physical_cores.max(1)
    }
}

/// Default thread count for auxiliary contexts (vision, agents) so they do not
/// fall back to llama.cpp's hardcoded 4-thread default on bigger CPUs.
pub(crate) fn default_threads() -> i32 {
    if let Some(n) = std::env::var("GREENCUBE_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
        .filter(|&n| n > 0)
    {
        return n;
    }
    let mut sys = sysinfo::System::new();
    sys.refresh_cpu();
    inference_threads(sys.physical_core_count().unwrap_or(4)) as i32
}

/// Decode thread count (single-token matmul is memory-bandwidth bound and stalls
/// on slow LP-E barrier stragglers on hybrid Intel/AMD CPUs; uses hardware
/// topology `fast_decode_cores`, overridable via `GREENCUBE_DECODE_THREADS` or
/// `GREENCUBE_THREADS` for sweeps).
fn decode_threads(topology: crate::hardware::CpuTopology) -> i32 {
    crate::engine_tuning::threads().unwrap_or(topology.fast_decode_cores as i32)
}

fn batch_threads(topology: crate::hardware::CpuTopology) -> i32 {
    crate::engine_tuning::reading_threads().unwrap_or(inference_threads(topology.physical_cores) as i32)
}

/// The threads an answer is written and read with now: what Settings shows.
pub(crate) fn threads_now() -> (i32, i32) {
    let topology = crate::hardware::cpu_core_topology();
    (decode_threads(topology), batch_threads(topology))
}

/// Whether sliding-window attention layers (e.g. Gemma 4's 5:1 SWA layers) use
/// compact ring-buffer KV caches (`swa_full = false`). GreenCube always runs
/// `n_seq_max = 1` and validates `window_intact()` before prefix reuse. Set
/// `GREENCUBE_SWA_FULL=1` to force full-size SWA caches for A/B benchmarks.
pub(crate) fn use_compact_swa() -> bool {
    !crate::engine_tuning::full_sliding_window()
}

/// Device LRFU MoE expert cache size in bytes when routed experts live in system
/// RAM (`experts_run_from_memory() == true`). Explicit `GREENCUBE_MOE_CACHE_MIB`
/// (`0` = disabled) takes precedence over the runtime auto-sized cache.
fn moe_cache_bytes_for(
    env_mib: Option<&str>,
    auto_cache_mib: u32,
    _experts_in_memory: bool,
    _processor_only: bool,
    _integrated: bool,
    _fit_margin_mib: u32,
) -> usize {
    if let Some(raw) = env_mib {
        if let Ok(mib) = raw.trim().parse::<usize>() {
            return mib.saturating_mul(1024 * 1024);
        }
    }
    if auto_cache_mib > 0 {
        return (auto_cache_mib as usize).saturating_mul(1024 * 1024);
    }
    0
}

/// The window (tokens) of the last context made for an answer, 0 before the first. What the app sizes
/// the emails and files it attaches to: 14,000 characters of email overflowed a 4,096 window on Qwen
/// (set g, m41). Side contexts (`new_side_context`) never set it.
pub static LAST_WINDOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A context for work beside the answer (the route check at 2,048, the load probe at 1,024, a
/// benchmark): it leaves `LAST_WINDOW` as the answer left it. The route check runs before every
/// answer, so its 2,048 was what every attachment was sized to: on a 4,096 window the lease got
/// 3,000 characters (clauses 1-5) and the pet, guest and deposit clauses never reached the engine
/// (set g, m43, 26 Nov).
/// Small asks (the 2,048 title and name checks, the 1,024 probe) are side work, not an answer; the
/// first context of all is noted whatever its size, so a machine run at 2,048 still has a window.
fn note_answer_window(requested: u32, made: u32) {
    if requested > 2_048 || LAST_WINDOW.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        LAST_WINDOW.store(made, std::sync::atomic::Ordering::Relaxed);
    }
}

/// For Settings: what the conversation really runs with. Small side work says nothing about it.
fn note_running(requested: u32, made: u32, quantized_kv: bool) {
    if requested > 2_048 {
        crate::engine_tuning::note_running(made, kv_cache_mode_tag(quantized_kv));
    }
}

/// Right after an engine loads with a window chosen by hand: make a conversation that long
/// once, so every message is sized to one there is really room for.
pub(crate) fn make_room_for_chosen_window(backend: &LlamaBackend, model: &LlamaModel, asked: u32) {
    // The conversation, or the part of it whose layers stayed behind, sits in the PC's memory
    // beside the card, where nobody measured what a token costs.
    let beside_the_card = (crate::engine_tuning::cache_in_memory() && !is_processor_only_context()) || crate::runtime::is_partial_gpu_offload();
    let fits = if beside_the_card {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        let free_gb = crate::hardware::available_memory_bytes(&sys) / (1024 * 1024 * 1024);
        clamp_ctx_to_available_ram(asked, free_gb, should_use_quantized_kv(model))
    } else {
        crate::runtime::window_that_fits_in_ram(asked)
    };
    let made = new_side_context(backend, model, fits).map_or(crate::runtime::MIN_FIT_CONTEXT, |(_, window)| window);
    if made < asked {
        log::info!("Window chosen by hand: {asked} tokens, room for {made}");
    }
    crate::engine_tuning::note_window_made(made);
}

pub(crate) fn new_side_context<'a>(backend: &LlamaBackend, model: &'a LlamaModel, n_ctx: u32) -> Result<(LlamaContext<'a>, u32)> {
    let answer_window = LAST_WINDOW.load(std::sync::atomic::Ordering::Relaxed);
    let made = new_context_with_fallback(backend, model, n_ctx);
    LAST_WINDOW.store(answer_window, std::sync::atomic::Ordering::Relaxed);
    made
}

/// Characters of attached text that fit the last window, keeping ~2,400 tokens for the app's own
/// prompt, the question and the answer, at ~2.6 characters a token (Spanish on small engines' tokenizers).
/// `fallback` before any context exists.
pub fn attach_room(fallback: usize) -> usize {
    let window = LAST_WINDOW.load(std::sync::atomic::Ordering::Relaxed) as usize;
    if window == 0 {
        return fallback;
    }
    // 2,400 tokens kept for the app's instructions (~1,200), the question and the answer: with
    // 1,600, files sized to a 4,096 window overflowed it and came back as "only the start and the
    // end" six times in 41 items on Cube (m44, 27 Nov), where the old 3,000-character floor never did.
    // What the prompt fitting leaves (commands.rs): a third of the window for the answer and ~1,500 tokens for
    // the instructions and the question. At "window - 2,400" the files overflowed a 4,096 window whenever they
    // filled their room, and were cut again with a "read its start and end" note (21 times in 90 min, m65, 2 Dec).
    (window.saturating_sub(window / 3 + 1_500) * 26 / 10).clamp(3_000, fallback)
}

/// The window a context made now for this engine would get: read-only memory
/// check matching `new_context_with_fallback` without mutating hysteresis state.
pub fn window_now(model: &LlamaModel, n_ctx: u32) -> u32 {
    if should_use_quantized_kv(model) {
        build_ctx_params_inner(n_ctx, true, false).1
    } else {
        build_ctx_params_inner(n_ctx.min(f16_window_cap()), false, false).1
    }
}

/// The largest window for an engine on a 16-bit cache (see `new_context_with_fallback`).
fn f16_window_cap() -> u32 {
    if let Some(chosen) = crate::engine_tuning::window() {
        return chosen;
    }
    // On the processor, a 16-bit window measured for this engine replaces the guess:
    // 8,192 was too short for a coding agent's first request (about 10,000 tokens).
    if crate::runtime::window_in_ram_kv() == Some(false) {
        if let Some(window) = crate::runtime::window_in_ram() {
            return window;
        }
    }
    if crate::commands::no_usable_card() { 8_192 } else { 32_768 }
}

fn build_ctx_params(n_ctx: u32, quantized_kv: bool) -> (LlamaContextParams, u32) {
    build_ctx_params_inner(n_ctx, quantized_kv, true)
}

/// Pure context-window clamping core:
/// - Full offload on a dedicated card: the card's fitted window decides (never
///   shrunk by small system RAM when the KV cache lives wholly in VRAM).
/// - Partial offload on a dedicated card (Rung 4): offloaded layers' KV still
///   lives in VRAM while spilled layers' KV lives in RAM, so clamp to BOTH the
///   card's fitted/capped window AND available system RAM.
/// - Integrated GPU or processor-only (`card_window == None`): clamp to RAM
///   (unless an explicit sweep/fixed-window env override is active).
fn resolve_safe_context_window(
    requested: u32,
    card_window: Option<u32>,
    ram_window: Option<u32>,
    is_partial_offload: bool,
    avail_gb: u64,
    quantized_kv: bool,
    unclamped_env: bool,
) -> u32 {
    match card_window {
        Some(w) if is_partial_offload => requested
            .min(w)
            .min(clamp_ctx_to_available_ram(requested, avail_gb, quantized_kv)),
        Some(w) => requested.min(w),
        None if unclamped_env => requested,
        // Measured for this engine once it was in (`runtime::window_in_ram`): its real
        // cost per token, against the memory free now.
        None => match ram_window {
            Some(w) => requested.min(w),
            None => clamp_ctx_to_available_ram(requested, avail_gb, quantized_kv),
        },
    }
}

/// Builds context params clamped to available VRAM/RAM. Returns the params AND the
/// effective context window the context is actually created with — callers MUST
/// use the returned window (not the requested `n_ctx`) for the prompt guard and
/// output cap.
fn build_ctx_params_inner(n_ctx: u32, quantized_kv: bool, commit_hysteresis: bool) -> (LlamaContextParams, u32) {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();

    // Shared helper, not sys.available_memory(): on macOS the latter reads ~0
    // whatever is free, which would clamp every Mac to the smallest context
    // window regardless of how much memory it has. See
    // hardware::available_memory_bytes.
    let avail_gb = crate::hardware::available_memory_bytes(&sys) / (1024 * 1024 * 1024);
    // The cache's home decides the clamp: a dedicated card's fitted window caps
    // both full offload and partial offload (so a VRAM-starved card never blows
    // up to 32,768 tokens from system RAM), while integrated/CPU loads use RAM.
    let card_window = crate::runtime::window_on_card();
    let is_partial = crate::runtime::is_partial_gpu_offload();
    let unclamped_env = std::env::var_os("GREENCUBE_WINDOW_SWEEP").is_some()
        || std::env::var_os("GREENCUBE_FIXED_WINDOW").is_some();
    let safe_now = match crate::engine_tuning::window() {
        // Chosen by hand, and held to what fits when the engine came in.
        Some(chosen) => n_ctx.min(chosen),
        None => resolve_safe_context_window(
            n_ctx,
            card_window,
            crate::runtime::window_in_ram(),
            is_partial,
            avail_gb,
            quantized_kv,
            unclamped_env,
        ),
    };
    let safe_ctx = steady_window_inner(n_ctx, quantized_kv, safe_now, commit_hysteresis);

    if commit_hysteresis && safe_ctx < n_ctx {
        if let Some(card_w) = card_window {
            log::info!(
                "Sized context {} -> {} for graphics card headroom (card window {}, RAM free {} GB)",
                n_ctx,
                safe_ctx,
                card_w,
                avail_gb
            );
        } else {
            log::warn!(
                "Clamped context {} -> {} due to low available RAM ({} GB)",
                n_ctx,
                safe_ctx,
                avail_gb
            );
        }
    }

    let mut params = context_params_at(safe_ctx, quantized_kv);
    // Reserve multi-output backend sampling room on discrete CUDA GPUs so speculative
    // verify batches sample all accepted/draft positions directly on the GPU without
    // transferring 10-17 MB of raw f32 logits over PCIe per step.
    if gpu_backend_sampling_enabled() {
        let per_seq = ((DEEPEST_DRAFT + 1) as u32).min(params.n_batch().max(1));
        params = params
            .with_n_outputs_max(per_seq)
            .with_n_outputs_max_per_seq(per_seq);
    }
    // Attach the dynamic LRFU MoE expert cache ONLY on the real persistent conversation
    // context, never on throwaway warmup/probe/helper contexts.
    let moe_cache = moe_cache_bytes_for(
        std::env::var("GREENCUBE_MOE_CACHE_MIB").ok().as_deref(),
        crate::runtime::auto_moe_cache_mib(),
        crate::runtime::experts_run_from_memory(),
        is_processor_only_context(),
        graphics_is_integrated(),
        crate::runtime::fit_margin_mib(),
    );
    if moe_cache > 0 {
        params = params.with_moe_cache_size(moe_cache);
        let cpu_share = moe_cache_cpu_share_for(
            std::env::var("GREENCUBE_MOE_CACHE_CPU_SHARE").ok().as_deref(),
        );
        if cpu_share > 0.0 {
            params = params.with_moe_cache_cpu_share(cpu_share);
            let logical = std::thread::available_parallelism()
                .map(|n| n.get() as i32)
                .unwrap_or(4);
            // llama_moe_cache only runs in-graph CPU miss overlap when n_threads <= n_cpu - 2.
            let max_in_graph_threads = (logical - 2).max(2);
            if params.n_threads() > max_in_graph_threads {
                params = params.with_n_threads(max_in_graph_threads);
            }
        }
        if std::env::var_os("GREENCUBE_UBATCH").is_none() {
            params = params
                .with_n_batch(safe_ctx.min(4096))
                .with_n_ubatch(safe_ctx.min(2048));
        }
    }
    (params, safe_ctx)
}

/// Parse optional `GREENCUBE_MOE_CACHE_CPU_SHARE` (`0.0..=1.0`, default `0.0`).
/// Kept off by default because weak CPUs slowed down at 0.25/0.50; exposed for
/// real-PC tuning and future autotuner gating on fast multi-core desktop CPUs.
fn moe_cache_cpu_share_for(env_override: Option<&str>) -> f32 {
    env_override
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(0.0)
}

/// Maximum speculative draft depth while `-cmoe` + LRFU MoE caching is active:
/// keeps the verify batch (`1 + n_draft <= 6`) strictly inside `llama_moe_cache`'s
/// `max_in_graph = 8` threshold so expert lookup and DMA stay inside the CUDA graph.
const MOE_CACHE_MAX_DRAFT_TOKENS: i32 = 5;

fn effective_speculative_n_max(base_n_max: i32, moe_cache_mib: u32) -> i32 {
    if moe_cache_mib > 0 {
        base_n_max.min(MOE_CACHE_MAX_DRAFT_TOKENS)
    } else {
        base_n_max
    }
}

/// The two types of a quantized cache: explicit tuning (`engine_tuning::Cache`), or
/// `Q8_0/Q4_0` when the Auto-Fit Ladder rescued a tight card with asymmetric KV, else `Q8_0`.
pub(crate) fn quantized_cache_types() -> (KvCacheType, KvCacheType) {
    use crate::engine_tuning::Cache;
    match crate::engine_tuning::cache() {
        Some(Cache::Q4) => (KvCacheType::Q4_0, KvCacheType::Q4_0),
        Some(Cache::Q8Q4) => (KvCacheType::Q8_0, KvCacheType::Q4_0),
        Some(_) => (KvCacheType::Q8_0, KvCacheType::Q8_0),
        None if crate::runtime::fit_kv_mode() == crate::runtime::FitKvMode::Q8Q4 => {
            (KvCacheType::Q8_0, KvCacheType::Q4_0)
        }
        None => (KvCacheType::Q8_0, KvCacheType::Q8_0),
    }
}

/// Optimal `(n_batch, n_ubatch)` for prompt prefill across every hardware tier:
/// - Laptops, integrated GPUs, and 4-10 GB discrete GPUs keep the proven lean
///   `(2048, 512)` work buffer so VRAM stays reserved for weights and KV cache.
/// - 12-16 GB discrete GPUs double the physical micro-batch to `(2048, 1024)`.
/// - 20-48 GB discrete GPUs scale to `(4096, 2048)` to saturate Tensor Cores on
///   long coding-agent and PDF prefills.
/// Shared by `context_params_at` and `runtime::fitted_gpu_params` so the Auto-Fit
/// Ladder measures the exact work buffer size inference allocates.
pub(crate) fn preferred_batch_sizes(window: u32, dedicated_vram_gb: u64, on_cpu: bool) -> (u32, u32) {
    if on_cpu || dedicated_vram_gb < 12 {
        (window.min(2048), window.min(512))
    } else if dedicated_vram_gb >= 20 {
        (window.min(4096), window.min(2048))
    } else {
        (window.min(2048), window.min(1024))
    }
}

/// The answer's own context settings for a window of `window` tokens: threads, batch,
/// cache type and attention, exactly as the engine will answer with them. Also what
/// `runtime` measures a window's memory with, so the measurement matches the answer.
pub(crate) fn context_params_at(window: u32, quantized_kv: bool) -> LlamaContextParams {
    let topology = crate::hardware::cpu_core_topology();
    let n_threads = decode_threads(topology);
    let n_threads_batch = batch_threads(topology);
    let safe_ctx = window;
    let dedicated_vram_gb = if graphics_is_integrated() {
        0
    } else {
        crate::hardware::detect().gpu_vram_gb
    };
    let (n_batch, default_ubatch) =
        preferred_batch_sizes(safe_ctx, dedicated_vram_gb, is_processor_only_context());
    let n_ubatch = crate::engine_tuning::read_step()
        .map_or(default_ubatch, |u| u.min(n_batch));
    let mut params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(safe_ctx))
        .with_n_threads(n_threads)
        .with_n_threads_batch(n_threads_batch)
        .with_n_batch(n_batch)
        .with_n_ubatch(n_ubatch)
        .with_n_rs_seq(step_back_room())
        .with_swa_full(!use_compact_swa());

    if quantized_kv {
        // Quantized V requires flash attention.
        let (type_k, type_v) = quantized_cache_types();
        params = params
            .with_type_k(type_k)
            .with_type_v(type_v)
            .with_flash_attention_policy(1);
    }

    // Keep the conversation memory in RAM while the engine sits on the card, which
    // frees card room for more layers.
    if crate::engine_tuning::cache_in_memory() {
        params = params.with_offload_kqv(false);
    }

    let params = if quantized_kv { measuring_flash_attention(params) } else { f16_cache_attention(params) };
    on_processor_only(params)
}

/// The engine wholly on the processor with a graphics chip present: llama.cpp still sends long batches to the chip ("op
/// offload"), and Gemma 4 E2B and E4B answered "<pad><pad>..." on every message, on the old and the new llama.cpp (Intel
/// graphics, 10 Dec). Disable op_offload whenever the resident model is on CPU OR a benchmark CPU-only copy is active.
pub(crate) fn on_processor_only(params: LlamaContextParams) -> LlamaContextParams {
    if is_processor_only_context() && !crate::runtime::cpu_op_offload_enabled() {
        params.with_op_offload(false)
    } else {
        params
    }
}

pub(crate) fn is_processor_only_context() -> bool {
    is_force_processor_only()
        || crate::runtime::gpu_layers_in_use().is_some_and(|(on_card, _)| on_card == 0)
}

/// Flash attention policy for a 16-bit KV cache, grounded in Pawel's 5-PC tuning
/// data (origin/auto-tuning):
/// - CUDA: Flash Attention ON (turning FA off lost 4-15% on RTX 3050 CUDA).
/// - Integrated graphics or non-NVIDIA Vulkan (AMD/Intel): Flash Attention OFF
///   (avoids Intel iGPU E4B hangs and wins +16-60% on AMD Vulkan).
/// - NVIDIA on Vulkan: leave llama.cpp's default (needed for large contexts on 5 GB cards).
/// Decide the flash attention policy for a 16-bit KV cache:
/// - `Some(1)`: Force Flash Attention ON (CUDA on GPU).
/// - `Some(0)`: Force Flash Attention OFF (running on integrated GPU or non-NVIDIA Vulkan,
///   where Intel iGPU can hang on E4B and AMD Vulkan gains +16-60% without FA).
/// - `None`: Leave llama.cpp's default (CPU runs and NVIDIA Vulkan; keeps FA auto-enabled
///   on CPU even on laptops that have an integrated GPU, which gave +13.6% real-chat prefill
///   and +4.2% decode on Cube 2B on Core Ultra 5 125U, 19 Dec 3-run medians).
fn f16_flash_attention_policy(
    is_cuda: bool,
    is_processor_only: bool,
    is_integrated_gpu: bool,
    is_vulkan_build: bool,
    has_nvidia: bool,
) -> Option<i32> {
    if is_processor_only {
        return None;
    }
    if is_cuda || is_integrated_gpu {
        // CUDA and modern Vulkan integrated GPUs (Intel Core Ultra / AMD iGPU on b13604+)
        // gain +4% decode and +63% prefill with F16 KV + Flash Attention ON.
        return Some(1);
    }
    let is_discrete_amd_vulkan = is_vulkan_build && !has_nvidia;
    if is_discrete_amd_vulkan {
        Some(0)
    } else {
        None
    }
}

pub(crate) fn f16_cache_attention(params: LlamaContextParams) -> LlamaContextParams {
    let is_cuda = crate::engine_backends::gpu_engine() == Some(crate::engine_backends::GpuEngine::Cuda);
    let policy = f16_flash_attention_policy(
        is_cuda,
        is_processor_only_context(),
        graphics_is_integrated(),
        cfg!(feature = "vulkan"),
        crate::hardware::nvidia_adapter_present(),
    );
    let params = match crate::engine_tuning::flash_attention().map(i32::from).or(policy) {
        Some(p) => params.with_flash_attention_policy(p),
        None => params,
    };
    measuring_flash_attention(on_processor_only(params))
}

/// Whether the engine's graphics is an integrated chip sharing the computer's
/// memory (llama.cpp's own device list: an integrated GPU and no dedicated one).
pub(crate) fn graphics_is_integrated() -> bool {
    static INTEGRATED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *INTEGRATED.get_or_init(|| {
        use llama_cpp_2::LlamaBackendDeviceType;
        let devices = llama_cpp_2::list_llama_ggml_backend_devices();
        let dedicated = devices.iter().any(|d| d.device_type == LlamaBackendDeviceType::Gpu);
        let integrated = devices.iter().any(|d| d.device_type == LlamaBackendDeviceType::IntegratedGpu);
        log::info!(
            "Graphics: {}",
            if integrated && !dedicated {
                "integrated (GPU flash attention on, CPU flash attention on)"
            } else {
                "dedicated or none"
            }
        );
        integrated && !dedicated
    })
}

/// Measuring only (probe_fa_hang, the image reader's self-test): GREENCUBE_FA
/// forces flash attention on or off. Unset, the 8-bit cache turns it on and
/// every other context leaves it to llama.cpp, which turns it on wherever the
/// chip supports it.
pub(crate) fn measuring_flash_attention(params: LlamaContextParams) -> LlamaContextParams {
    match std::env::var("GREENCUBE_FA").as_deref().map(str::trim) {
        Ok("on" | "1" | "true") => params.with_flash_attention_policy(1),
        Ok("off" | "0" | "false") => params.with_flash_attention_policy(0),
        _ => params,
    }
}

/// Whether this engine is verified safe for the Q8_0 KV cache + flash-attention
/// fast path (≈2x context per GB of RAM). That path provokes a native
/// `GGML_ASSERT` → `abort()` on some architectures on this CPU backend (observed
/// on Phi-4 / `phi3`, a standard transformer) — and a native abort CANNOT be
/// caught from Rust, so the `Err` fallback below never runs. We must therefore
/// AVOID provoking it rather than recover after the fact: only architectures we
/// have actually run without aborting are opted in; every other engine — and any
/// unknown one — uses the universally-safe F16 path. This is the first seam of
/// the per-engine adapter (P1); add an architecture here only after verifying on
/// the CPU build that it does not abort.
/// The window a context asked for `n_ctx` would get right now (the memory clamp, the F16
/// cap), without making one: what a long document's passages must fit, not the window asked
/// for (19,790 characters of a chat budgeted for the asked window were 10,906 tokens for a
/// 4,096 one, 21 Nov).
pub(crate) fn planned_window(model: &LlamaModel, n_ctx: u32) -> u32 {
    window_now(model, n_ctx)
}

/// Hardware-aware KV cache choice (grounded in Pawel's discrete-GPU data + our 11 Dec
/// integrated-GPU laptop paired A/B):
/// - `GREENCUBE_KV=f16` / `q8` explicitly overrides for A/B benchmarks.
/// - Integrated GPUs sharing system DDR5 RAM (Intel Core Ultra / Iris Xe / AMD iGPU):
///   **Q8_0 + Flash Attention ON** wins massively (+57% on Cube 2B: 19.06 vs 12.14 tok/s;
///   +48% on Cube 4B: 10.68 vs 7.20 tok/s) AND doubles safe context window (8192 vs 4096)!
/// - Discrete non-NVIDIA Vulkan cards (AMD RX 5700 XT / RX 6600 / RX 580 with fast dedicated VRAM):
///   **F16 + Flash Attention OFF** wins (+16-21% in Pawel's 5,750-run study) when VRAM has room.
/// - NVIDIA, on CUDA as on Vulkan: **Q8_0 + FA ON**. F16 wrote no faster on a T4 (E2B, 20 Dec)
///   and its window stops at 32,768 tokens, so a 45,000-token document got no answer.
/// - Tight RAM (< 4 GB) falls back to Q8_0 + FA ON where supported so context stays usable.
/// Pure decision core for `should_use_quantized_kv`, separated so unit tests can
/// verify how `GREENCUBE_KV`, `FitKvMode` locks from the Auto-Fit Ladder, CPU
/// fallback, iGPU, and discrete AMD Vulkan interact.
#[allow(clippy::too_many_arguments)]
fn decide_quantized_kv(
    env_kv: Option<&str>,
    model_supported: bool,
    processor_only: bool,
    fit_kv: crate::runtime::FitKvMode,
    is_integrated: bool,
    is_discrete_amd_vulkan: bool,
    card_window: Option<u32>,
    avail_gb: u64,
) -> bool {
    if let Some(val) = env_kv {
        match val.trim() {
            "f16" => return false,
            "q8" | "q8_q4" | "q4" => return model_supported,
            _ => {}
        }
    }
    if !model_supported {
        return false;
    }
    if processor_only {
        // Pure CPU: Q8_0 saves RAM when memory is tight; F16 when plenty free.
        return avail_gb < 6;
    }
    // Honour the Auto-Fit Ladder's locked KV mode for the loaded GPU model so
    // inference never allocates a heavier F16 cache when the ladder fitted Q8_0
    // (or vice versa on AMD Vulkan).
    match fit_kv {
        crate::runtime::FitKvMode::Q8_0 | crate::runtime::FitKvMode::Q8Q4 => return true,
        crate::runtime::FitKvMode::F16 => return false,
        crate::runtime::FitKvMode::Auto => {}
    }
    // Integrated laptop GPUs (shared system memory): Q8_0 + FA ON cuts memory bandwidth in half,
    // wins +13% on Gemma 4 E4B MTP chat and 2x faster Qwen 3.5 4B code TTFT, and gives 3x context.
    if is_integrated {
        return true;
    }
    // Discrete non-NVIDIA Vulkan (AMD RX cards): F16 + FA OFF wins when dedicated VRAM fits.
    if is_discrete_amd_vulkan {
        if let Some(card_w) = card_window {
            if card_w >= 8_192 {
                return false;
            }
        }
        return avail_gb < 4;
    }
    true
}

pub(crate) fn should_use_quantized_kv(model: &LlamaModel) -> bool {
    let chosen_kv = crate::engine_tuning::cache().map(crate::engine_tuning::Cache::name);
    let model_supported = model_supports_quantized_kv(model);
    let processor_only = is_processor_only_context();
    let fit_kv = crate::runtime::fit_kv_mode();
    let is_cuda =
        crate::engine_backends::gpu_engine() == Some(crate::engine_backends::GpuEngine::Cuda);
    let is_integrated = !processor_only && !is_cuda && graphics_is_integrated();
    let is_discrete_amd_vulkan = !processor_only && crate::runtime::is_discrete_amd_vulkan();
    let card_window = crate::runtime::window_on_card();

    // The window in memory was measured for one cache type (`runtime::window_in_ram`): keep
    // it, or a 16-bit cache would be twice the size that window was fitted for.
    if processor_only && chosen_kv.is_none() && model_supported {
        if let Some(q8) = crate::runtime::window_in_ram_kv() {
            return q8;
        }
    }

    // Only refresh system memory when the decision branch actually needs it.
    let needs_ram = processor_only
        || (fit_kv == crate::runtime::FitKvMode::Auto
            && is_discrete_amd_vulkan
            && !card_window.is_some_and(|w| w >= 8_192));
    let avail_gb = if needs_ram {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        crate::hardware::available_memory_bytes(&sys) / (1024 * 1024 * 1024)
    } else {
        0
    };

    decide_quantized_kv(
        chosen_kv,
        model_supported,
        processor_only,
        fit_kv,
        is_integrated,
        is_discrete_amd_vulkan,
        card_window,
        avail_gb,
    )
}

/// Shared architecture allowlist for Q8_0 KV cache + flash attention. Kept in
/// sync between `runtime::fitted_gpu_params` (which reads the GGUF header before
/// loading, always for a graphics card) and `inference::model_supports_quantized_kv`
/// (after loading).
/// Gemma 4 and LFM are safe everywhere. Llama 3, Qwen 3/3.5/4 and Inkling 2 run
/// cleanly with Q8_0 KV + flash attention on a graphics card (~2x context per GB
/// and +40-50% faster on integrated laptop GPUs, 11 Dec Llama 3.2 3B audit); on
/// the processor alone they stay on 16-bit (Phi-4/phi3 aborted on CPU Q8_0).
pub(crate) fn architecture_supports_quantized_kv(arch: &str, on_graphics: bool) -> bool {
    let arch = arch.to_lowercase();
    if arch.contains("lfm") || arch.contains("gemma4") {
        return true;
    }
    on_graphics && (arch.contains("llama") || arch.contains("qwen") || arch.contains("inkling"))
}

fn model_supports_quantized_kv(model: &LlamaModel) -> bool {
    if crate::engine_tuning::cache() == Some(crate::engine_tuning::Cache::F16) {
        return false;
    }
    match model.meta_val_str("general.architecture") {
        Ok(arch) => architecture_supports_quantized_kv(&arch, !is_processor_only_context()),
        // Unknown architecture → safe default (never risk an uncatchable abort).
        Err(_) => false,
    }
}

/// The smallest window worth starting a conversation in. Below this there is
/// nothing left to say.
const MIN_USABLE_CONTEXT: u32 = 1_024;

/// Window sizes to try, largest first, halving down to the floor. Pure so the
/// retreat itself can be tested without a model file — the thing that actually
/// has to be right is that it always ends at the floor and always terminates.
fn context_window_ladder(from: u32) -> Vec<u32> {
    let mut ladder = Vec::new();
    let mut window = from.max(MIN_USABLE_CONTEXT);
    loop {
        ladder.push(window);
        if window <= MIN_USABLE_CONTEXT {
            return ladder;
        }
        window = (window / 2).max(MIN_USABLE_CONTEXT);
    }
}

/// Create the inference context. For engines verified safe (see
/// `model_supports_quantized_kv`) we prefer a Q8_0 KV cache + flash attention
/// (≈2x the context per GB of RAM) and fall back to a standard F16 cache. Every
/// other engine goes straight to the universally-safe F16 path, so an unsupported
/// architecture can never trip the native abort. F16 is capped at 8192 tokens:
/// large enough for the shipped code scaffolds plus a complete response, while
/// still bounding the larger cache to a known-safe size on consumer machines.
/// Returns the context and the effective window the caller MUST use for its
/// prompt guard and output cap.
/// Starting window for the F16 fallback ladder. When Q8_0 already failed down
/// to `MIN_USABLE_CONTEXT` (typically due to tight VRAM/RAM), start F16 at half
/// the failed Q8_0 initial window (~same memory footprint) instead of jumping
/// back up to 32,768 F16 tokens.
fn f16_fallback_start(
    requested_n_ctx: u32,
    max_safe_f16_context: u32,
    failed_q8_initial: Option<u32>,
) -> u32 {
    let base = requested_n_ctx.min(max_safe_f16_context);
    match failed_q8_initial {
        Some(q_init) => base.min((q_init / 2).max(MIN_USABLE_CONTEXT)),
        None => base,
    }
}

/// Create the inference context, returning `(context, effective_window, actual_quantized_kv)`.
///
/// Returning `actual_quantized_kv` lets callers (MTP draft context, disk prefix
/// cache, `ResidentContext`) stay in lockstep even when Q8_0 falls back to F16.
pub(crate) fn new_context_with_fallback_ex<'a>(
    backend: &LlamaBackend,
    model: &'a LlamaModel,
    n_ctx: u32,
) -> Result<(LlamaContext<'a>, u32, bool)> {
    new_context_with_fallback_seqs(backend, model, n_ctx, None)
}

fn new_context_with_fallback_seqs<'a>(
    backend: &LlamaBackend,
    model: &'a LlamaModel,
    n_ctx: u32,
    tree_seqs: Option<u32>,
) -> Result<(LlamaContext<'a>, u32, bool)> {
    let apply_tree_seqs = |params: LlamaContextParams| -> LlamaContextParams {
        match tree_seqs.filter(|&n| n > 1) {
            Some(n) => params.with_kv_unified(true).with_n_seq_max(n),
            None => params,
        }
    };
    let mut failed_q8_initial: Option<u32> = None;
    if should_use_quantized_kv(model) {
        let initial_q = build_ctx_params_inner(n_ctx, true, false).1;
        failed_q8_initial = Some(initial_q);
        for requested in context_window_ladder(initial_q) {
            let (q_params, q_window) = build_ctx_params(requested, true);
            let q_params = apply_tree_seqs(q_params);
            match model.new_context(backend, q_params) {
                Ok(ctx) => {
                    log::info!("Inference context: Q8_0 KV cache, window {q_window} tokens");
                    note_answer_window(n_ctx, q_window);
                    note_running(n_ctx, q_window, true);
                    return Ok((ctx, q_window, true));
                }
                Err(err) => {
                    while crate::runtime::auto_moe_cache_mib() > 0 {
                        let next_cache = crate::runtime::step_down_auto_moe_cache();
                        log::warn!(
                            "Quantized KV context failed at window {q_window} with auto MoE cache ({err}); stepping MoE cache down to {next_cache} MiB and retrying full window"
                        );
                        let (retry_params, retry_window) = build_ctx_params(requested, true);
                        let retry_params = apply_tree_seqs(retry_params);
                        if let Ok(ctx) = model.new_context(backend, retry_params) {
                            log::info!("Inference context: Q8_0 KV cache, window {retry_window} tokens (MoE cache {next_cache} MiB)");
                            note_answer_window(n_ctx, retry_window);
                            return Ok((ctx, retry_window, true));
                        }
                    }
                    log::warn!("Quantized KV context failed at window {q_window} ({err}); stepping down");
                }
            }
        }
        log::warn!("Quantized KV context failed down to {MIN_USABLE_CONTEXT}; falling back to F16 cache");
    }

    // The F16 path used to hard-code 2048 REGARDLESS of what was asked for, so
    // every engine outside the quantized-KV allowlist silently ran at a quarter
    // of its intended window. That was survivable while the allowlist covered
    // the default engine — and became a live bug the moment Llama 3.2 (arch
    // `llama`, not on the list) became the 8 GB default: prompts were budgeted
    // for one window and executed in another, so a normal conversation hit
    // "prompt is too long" and long answers were cut off mid-sentence, which is
    // also what left artifact JSON unterminated.
    //
    // Respect the caller's window, capped at a conservative F16 ceiling: an F16
    // cache is roughly twice the size of Q8_0, so the same RAM holds about half
    // the context.
    // 8,192 where it was set, on machines without a usable card; up to 32,768 with one,
    // where Qwen, Mellum, Llama and any engine a person brings were held to 8,192 on a
    // 24 GB card (audit, 14 Nov). The memory clamp and the step-down below still apply.
    let max_safe_f16_context = f16_window_cap();

    // Step DOWN rather than give up. Allocating the KV cache is the single
    // largest thing the app asks the OS for after the model itself, and on a
    // machine that is already tight it can simply fail — reported live as
    // "Error: Failed to create inference context" on a one-line message, where
    // quitting and reopening the app fixed it. It failed because it asked for
    // one size and had no second answer, not because the machine could not have
    // held a smaller window.
    //
    // The RAM clamp above reads memory that is FREE RIGHT NOW, which is a
    // snapshot: a browser can take the difference between the check and the
    // allocation. So the clamp is a starting guess and this is the recovery.
    //
    // Every caller already sizes its prompt guard and its output cap from the
    // returned window, so a smaller window is a smaller conversation, never a
    // crash. A short message — the case that failed — fits any of these.
    let mut last_error = None;
    let f16_start = f16_fallback_start(n_ctx, max_safe_f16_context, failed_q8_initial);
    for requested in context_window_ladder(f16_start) {
        let (f_params, f_window) = build_ctx_params(requested, false);
        let f_params = apply_tree_seqs(f_params);
        match model.new_context(backend, f_params) {
            Ok(ctx) => {
                log::info!("Inference context: F16 KV cache, window {f_window} tokens");
                note_answer_window(n_ctx, f_window);
                note_running(n_ctx, f_window, false);
                return Ok((ctx, f_window, false));
            }
            Err(err) => {
                while crate::runtime::auto_moe_cache_mib() > 0 {
                    let next_cache = crate::runtime::step_down_auto_moe_cache();
                    log::warn!(
                        "F16 context failed at window {f_window} with auto MoE cache ({err}); stepping MoE cache down to {next_cache} MiB and retrying full window"
                    );
                    let (retry_params, retry_window) = build_ctx_params(requested, false);
                    let retry_params = apply_tree_seqs(retry_params);
                    if let Ok(ctx) = model.new_context(backend, retry_params) {
                        log::info!("Inference context: F16 KV cache, window {retry_window} tokens (MoE cache {next_cache} MiB)");
                        note_answer_window(n_ctx, retry_window);
                        return Ok((ctx, retry_window, false));
                    }
                }
                log::warn!("Context creation failed at window {requested} ({err}); halving");
                last_error = Some(err);
            }
        }
    }

    // Below the floor there is no conversation left to have, so this is a real
    // failure — but say what it means, because the user can act on it.
    Err(anyhow::anyhow!(
        "{NO_ROOM_TO_START} ({}). Closing other apps — a browser \
         with many tabs is the usual cause — should be enough; restarting GreenCube also \
         frees it.",
        last_error
            .map(|e| e.to_string())
            .unwrap_or_else(|| "unknown".into())
    ))
}

pub(crate) fn new_context_with_fallback<'a>(
    backend: &LlamaBackend,
    model: &'a LlamaModel,
    n_ctx: u32,
) -> Result<(LlamaContext<'a>, u32)> {
    let (ctx, window, _) = new_context_with_fallback_ex(backend, model, n_ctx)?;
    Ok((ctx, window))
}

/// How the error above begins. The chat recognises it by this, so the two can
/// never drift apart (see the image-projector recovery in commands.rs).
pub const NO_ROOM_TO_START: &str = "Not enough free memory to start the model";

/// Found 2026-09-23: once a lazy grammar's trigger appears, llama.cpp replays
/// the trigger text itself INTO the grammar (llama-grammar.cpp,
/// `llama_grammar_accept_impl`). The grammar began at the `{`, so the `<` of the
/// tag left it no way forward and llama.cpp threw a C++ exception, which Rust
/// cannot catch: the whole app closed. The grammar now starts with the tag.
///
/// STILL OFF after that fix, measured the same day (docs/MEASUREMENTS.md,
/// "Artifact grammar"): Phi-4-mini still crashed the process at the `>` of the
/// tag — the token that completes the trigger carries more text than `>`, and
/// that text is fed to the grammar before the grammar could have forbidden it.
/// Any model can do that, so a lazy text trigger can never be made safe here.
/// And where it worked (E2B) one reply took 515 s instead of 15 s: the grammar
/// checks the whole 262k-token vocabulary at every step. The safe design is
/// two-phase — stop at the tag, then continue under a NON-lazy grammar that only
/// ever sees tokens it allowed — plus a sample-first-then-check speed-up.
///
/// Constrained artifact decoding is DORMANT. The lazy GBNF grammar below is
/// correct and arms successfully, but the multi-token lazy trigger interferes
/// with generation before it fires — the model dies at the `<` of the artifact
/// tag (observed on LFM2.5 and Phi-4), which is worse than no grammar. Kept
/// behind this flag (code preserved) until the trigger mechanism is fixed
/// (likely `grammar_lazy_patterns` with a regex trigger, or token-id triggers).
/// Until then the robust frontend extractor handles artifact rendering.
static ARTIFACT_GRAMMAR_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// For measurement tools (`examples/probe_artifact_grammar.rs`): try the
/// grammar through the real chat path without shipping it on.
pub fn set_artifact_grammar_enabled(enabled: bool) {
    ARTIFACT_GRAMMAR_ENABLED.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// The tag whose appearance arms the artifact grammar. Lazy grammars stay
/// dormant until this exact trigger is generated, so ordinary prose is never
/// constrained — only the JSON that follows the tag is.
pub const ARTIFACT_GRAMMAR_TRIGGER: &str = "<greencube_artifact>";

/// GBNF grammar constraining the artifact JSON to the shapes the renderer
/// accepts. Slides were missing until 2026-10-07: a deck could not get past
/// the grammar, so no engine ever put one in chat. Applied lazily (see ARTIFACT_GRAMMAR_TRIGGER),
/// it makes malformed artifact JSON *impossible* for ANY engine — the sampler
/// masks every token that would break the shape — so a weak model can no longer
/// emit unquoted keys, wrapper objects, or a half-broken card. Keys are forced
/// in a fixed order and compact (no whitespace) so the output always parses.
///
/// A document's text may hold a quote the engine did not escape: only `"}`
/// ends it. Read as a plain JSON string, the first unescaped quote ended the
/// document mid-sentence ("often referred to as the", "un sistema de") and
/// only 3 of 115 saved documents held a quote at all (2026-10-20). The quotes
/// are escaped afterwards (`commands::with_document_quotes_escaped`).
/// `" }` ends it too: Mellum closed with a space, `" }}>`, which read as more
/// text, and it wrote on to the length cap, 2,636 tokens for 649 words kept
/// (2026-10-21).
pub const ARTIFACT_GRAMMAR: &str = r#"
root ::= "<greencube_artifact>" artifact "</greencube_artifact>"
artifact ::= flashcards | quiz | table | document | slides
flashcards ::= "{\"type\":\"flashcards\",\"title\":" string ",\"cards\":[" card ("," card)* "]}"
card ::= "{\"front\":" string ",\"back\":" string "}"
quiz ::= "{\"type\":\"quiz\",\"title\":" string ",\"questions\":[" question ("," question)* "]}"
question ::= "{\"question\":" string ",\"choices\":[" string ("," string)* "],\"answerIndex\":" int ( ",\"explanation\":" string )? "}"
table ::= "{\"type\":\"table\",\"title\":" string ",\"columns\":[" string ("," string)* "],\"rows\":[" row ("," row)* "]}"
row ::= "[" string ("," string)* "]"
document ::= "{\"type\":\"document\",\"title\":" string ",\"markdown\":\"" mdchar* "\"" " "? "}"
mdchar ::= char | "\"" mdnext
mdnext ::= [^ }"\\\x00-\x1F<] | " " mdspace | "\\" [^\x00-\x1F]
mdspace ::= [^}"\\\x00-\x1F<] | "\\" [^\x00-\x1F]
slides ::= "{\"type\":\"slides\",\"title\":" string ",\"slides\":[" slide ("," slide)* "]}"
slide ::= "{\"title\":" string ( ",\"subtitle\":" string )? ( ",\"bullets\":[" string ("," string)* "]" )? "}"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1F] | "\\" [^\x00-\x1F]
hex ::= [0-9a-fA-F]
int ::= "0" | [1-9] [0-9]*
"#;

thread_local! {
    /// A grammar every token must follow from the very first one — not lazy,
    /// so no trigger can go wrong. Set by `generate_forced_artifact` for the
    /// one call it makes, on this thread only.
    static FORCED_GRAMMAR: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// Repeats penalised for one generation: the retry after a loop stopped in its first words (see `AntiLoop`).
    static ANTI_LOOP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Force `op_offload=false` on this thread regardless of the resident model's GPU layers
    /// (used by `benchmark::processor_rates` when measuring a temporary CPU-only copy).
    static FORCE_PROCESSOR_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn is_force_processor_only() -> bool {
    FORCE_PROCESSOR_ONLY.with(|on| on.get())
}

/// While alive, contexts built on this thread treat the model as CPU-only
/// (`op_offload = false`) and never touch the resident context cache.
pub(crate) struct ForceProcessorOnly;

impl ForceProcessorOnly {
    pub(crate) fn set() -> Self {
        FORCE_PROCESSOR_ONLY.with(|on| on.set(true));
        Self
    }
}

impl Drop for ForceProcessorOnly {
    fn drop(&mut self) {
        FORCE_PROCESSOR_ONLY.with(|on| on.set(false));
    }
}

/// While alive, generations on this thread penalise repeated tokens (last 64, 1.2). Greedy sampling loops the same way
/// on the same prompt: "Si no tens forn, pots fer una paella de" came back stopped (E12, m86 Qwen).
pub struct AntiLoop;

impl AntiLoop {
    pub fn set() -> Self {
        ANTI_LOOP.with(|on| on.set(true));
        Self
    }
}

impl Drop for AntiLoop {
    fn drop(&mut self) {
        ANTI_LOOP.with(|on| on.set(false));
    }
}

/// While held, every token generated on this thread follows `grammar`: a
/// reply that IS a card from its first token, not one rewritten afterwards.
pub struct ForcedGrammar;

impl ForcedGrammar {
    pub fn set(grammar: String) -> Self {
        FORCED_GRAMMAR.with(|forced| *forced.borrow_mut() = Some(grammar));
        Self
    }
}

impl Drop for ForcedGrammar {
    fn drop(&mut self) {
        FORCED_GRAMMAR.with(|forced| *forced.borrow_mut() = None);
    }
}

/// A table whose every row has one cell for each column, however many columns it opens with. Free to go on, Qwen 4B wrote
/// eighteen cells in the first of its three-column rows and then rows of commas. The cells are short: written again with
/// the 5 rows asked, E4B ran on inside one until the size cap and the table could not be read (robot, 2026-10-28).
/// One cell more in every row is let through: a comparison often has a heading for each thing and none for the names of
/// its rows, and held to its headings it lost the last thing's cells (`table_card::put_right` writes the empty heading).
fn fitted_table_rules(rows: Option<usize>) -> String {
    /// The months of a year, a column of names and one of totals.
    const MOST_COLUMNS: usize = 14;
    let mut rules = "table ::= \"{\\\"type\\\":\\\"table\\\",\\\"title\\\":\" celltext \",\\\"columns\\\":[\" celltext columns1".to_string();
    let list = |width: usize| {
        let row = format!("row{width}");
        match rows {
            Some(n) => vec![row.as_str(); n.clamp(1, 40)].join(" \",\" "),
            None => format!("{row} (\",\" {row}){{0,59}}"),
        }
    };
    for width in 1..=MOST_COLUMNS {
        let one_more = if width < MOST_COLUMNS { format!(" | \",\" celltext columns{}", width + 1) } else { String::new() };
        rules.push_str(&format!("\ncolumns{width} ::= \"],\\\"rows\\\":[\" ({} | {}) \"]}}\"{one_more}", list(width), list(width + 1)));
    }
    for width in 1..=MOST_COLUMNS + 1 {
        rules.push_str(&format!("\nrow{width} ::= \"[\" {} \"]\"", vec!["celltext"; width].join(" \",\" ")));
    }
    rules
}

/// The artifact rules with `root` set to one kind ("flashcards" or "quiz")
/// and the closing tag: what a forced card may consist of, and nothing else.
/// With `count`, the cards or questions are exactly that many: "12 flashcards"
/// came back as 10, and a list rule cannot miscount.
pub fn forced_artifact_grammar(kind: &str, count: Option<usize>) -> String {
    let exactly = |item: &str| -> String {
        let n = count.unwrap_or(1).clamp(1, 40);
        let mut list = item.to_string();
        for _ in 1..n {
            list.push_str(&format!(" \",\" {item}"));
        }
        list
    };
    let rules: String = ARTIFACT_GRAMMAR
        .lines()
        .filter(|line| !line.starts_with("root ::=") && !line.starts_with("row ::="))
        .map(|line| match count {
            Some(_) if line.starts_with("flashcards ::=") => line.replace("card (\",\" card)*", &exactly("card")),
            Some(_) if line.starts_with("quiz ::=") => line.replace("question (\",\" question)*", &exactly("question")),
            _ if line.starts_with("table ::=") => fitted_table_rules(count),
            // No number asked: at most 15. Left open, Qwen3.5 wrote heart cards
            // until the 4,096-token cap and a round more, 13,839 characters and
            // 8 minutes, and the set never closed (robot, 2026-10-27).
            // And at least 5: built from the first token, LFM2.5 closed a set
            // on the parts of a flower after one card; written freely, every
            // engine wrote 5 to 11 (robot, 2026-10-27).
            None if line.starts_with("flashcards ::=") => line.replace("card (\",\" card)*", "card (\",\" card){4,14}"),
            None if line.starts_with("quiz ::=") => line.replace("question (\",\" question)*", "question (\",\" question){4,14}"),
            // A deck of at least four slides: written again under the grammar,
            // E2B and Mellum stopped after one, 5 decks of 16 (2026-10-07).
            // After the first, every slide teaches: 3-5 points, each a whole
            // fact. E2B's water-cycle deck held 13 points on 8 slides, 130
            // words in all (Hector, 2026-10-20: "too little writing").
            // And at most 14, or the number asked for: asked for a quick
            // 4-slide deck, E4B wrote "Summary", "Thank You", "Key Takeaway",
            // "Final Reminder"... for 13 minutes until the loop guard cut it,
            // and the deck never closed (2026-10-20).
            // Only in a deck's own grammar: elsewhere `fullslide` is not
            // defined, and a rule naming an undefined one fails the grammar.
            _ if line.starts_with("slides ::=") && kind == "slides" => {
                // At least 4, not more: held to 6, E4B ran out of subject after
                // 5 and chatted for 9 slides ("Recuerda que soy GreenCube",
                // "¡Hasta pronto!") up to the cap (2026-10-21).
                // A number asked for is given exactly: asked for 8, a deck of
                // 4 to 8 was allowed, and "8 slides" came back as fewer
                // (Hector, 2026-10-21: "it should give u that").
                let most = count.map_or(14, |n| n.clamp(2, 20));
                let least = if count.is_some() { most } else { most.min(4) };
                // A number of slides counts the cover, as the deck on screen and PowerPoint do:
                // so the first is the cover. Free to open on a point, Cube 4B wrote 4 for
                // "4 diapos máximo", the cover added after made 5, and "ahora en inglés"
                // rewrote those 5 with the cover's title over the first point's bullets,
                // every title one slide off, then a new cover: 6 (Breaker R2-07, 18 Nov).
                let first = if count.is_some() { "coverslide" } else { "slide" };
                line.replace("slide (\",\" slide)*", &format!("{first} (\",\" fullslide){{{},{}}}", least - 1, most - 1))
            }
            // No brackets inside card text: E4B ended a card with `)}]}`,
            // leaving its string open, and wrote on inside it until the length
            // cap (2026-09-30). Barred here, the only way on is the closing quote.
            // Four choices and an answer among them, so the answer can never
            // point past the choices.
            _ if line.starts_with("question ::=") => line
                .replace(
                    "\",\\\"choices\\\":[\" string (\",\" string)* \"],\\\"answerIndex\\\":\" int",
                    "\",\\\"choices\\\":[\" string \",\" string \",\" string \",\" string \"],\\\"answerIndex\\\":\" [0-3]",
                ),
            // A document's text does not open in lowercase: left free, Mellum
            // filled the field as a flag, "markdown":"true", for 4 of 4 long
            // English documents (2026-10-21). No written one did (a heading,
            // a name, "Dear", "[Your name]"), and a heading forced instead
            // turned a cover letter into "## Greeting", "## Opening Paragraph".
            // Nor can it close before 200 characters: barred from "true",
            // Mellum wrote the title alone and closed (2026-10-21). The
            // shortest one written, three study tips, held 115 words.
            _ if line.starts_with("document ::=") && kind == "document" => {
                line.replace(r##"",\"markdown\":\"" mdchar*"##, r##"",\"markdown\":\"" [^a-z"\\\x00-\x20<] mdchar{199,}"##)
            }
            // A document's text is Markdown: tables, links and "[Your name]"
            // gaps need the brackets.
            _ if line.starts_with("char ::=") && kind == "document" => line.replace(r#"[^"\\\x00-\x1F]"#, r#"[^"\\\x00-\x1F<]"#),
            _ if line.starts_with("char ::=") => line.replace(r#"[^"\\\x00-\x1F]"#, r#"[^"\\\x00-\x1F{}\[\]<]"#),
            _ => line.to_string(),
        })
        // A card's text: no backslash and at most 300 characters. In the
        // rewrite E2B began a formula ("\textstyle") and repeated it until the
        // length cap, so the 5 cards asked for never closed and the 2 it had
        // first written stayed; a quiz explanation that argued with itself
        // ("Wait, that's incorrect…") ran out the same way (2026-10-14).
        .map(|line| {
            let card_line = ["flashcards ::=", "card ::=", "quiz ::=", "question ::="].iter().any(|rule| line.starts_with(rule));
            // A deck's titles too: written again, Qwen3.5 began escaping its own
            // quotes inside a slide title and wrote on until the length cap,
            // 12,452 characters, and no deck could be read (robot, 2026-11-08).
            // Its points were already held (`fact`).
            let slide_line = kind == "slides" && (line.starts_with("slides ::=") || line.starts_with("slide ::="));
            if card_line {
                line.replace(" string", " cardtext")
            } else if slide_line {
                // And the opening slide's points, at most 7 like every other
                // slide's: left open, Qwen3.5 wrote points on the first slide
                // until the length cap (8,945 to 12,900 characters), no slide
                // was whole, and no deck could be kept (robot, 2026-11-08).
                line.replace(" string", " slidetext").replace("(\",\" slidetext)*", "(\",\" slidetext){0,6}")
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let grammar = format!(
        "root ::= {kind} \"</greencube_artifact>\"\n{rules}\ncardtext ::= \"\\\"\" cardchar{{1,300}} \"\\\"\"\ncelltext ::= \"\\\"\" cardchar{{1,160}} \"\\\"\"\nslidetext ::= \"\\\"\" cardchar{{1,240}} \"\\\"\"\ncardchar ::= [^\"\\\\\\x00-\\x1F{{}}\\[\\]<]"
    );
    if kind == "slides" && count.is_some() {
        format!("{grammar}\n{SLIDE_POINTS}\ncoverslide ::= \"{{\\\"title\\\":\" slidetext ( \",\\\"subtitle\\\":\" slidetext )? \"}}\"")
    } else if kind == "slides" {
        format!("{grammar}\n{SLIDE_POINTS}")
    } else {
        grammar
    }
}

/// A deck asked for with few words: two or three short points a slide, not up to seven
/// long ones. "8 slides, few words per slide" got four full sentences a slide, filler
/// among them ("Start your journey to private AI today"), 14 Nov.
pub fn with_few_words(grammar: String) -> String {
    grammar
        .replace(r#"("," fact)? ("," fact)? ("," fact)? ("," fact)? ("," fact)?"#, r#"("," fact)?"#)
        .replace(r#"fact ::= "\"" cardchar{12,240} "\"""#, r#"fact ::= "\"" cardchar{8,90} "\"""#)
}

/// A deck held to the outline the person gave: slide k's title opens with point k's label
/// (`None`: that slide is free). Given eight numbered points and eight slides, E4B split
/// one point over two slides and dropped the last ("Try it: greencube.app"), 14 Nov.
pub fn held_to_outline(grammar: String, titles: &[Option<String>]) -> String {
    let n = titles.len();
    let open = format!("slide (\",\" fullslide){{{},{}}}", n.saturating_sub(1), n.saturating_sub(1));
    // The person's points are the slides: the first opens as they wrote it, not as a cover.
    let grammar = grammar.replacen(&format!("cover{open}"), &open, 1);
    if n < 2 || !grammar.contains(&open) {
        return grammar;
    }
    let mut rules = Vec::new();
    let names: Vec<String> = titles
        .iter()
        .enumerate()
        .map(|(i, title)| match title {
            Some(label) => {
                let name = format!("outline{}", i + 1);
                // The label, then a few more words if the engine wants them, after a space or a
                // colon: glued on, "The business" became "The businesses" (14 Nov).
                let head = format!("\"{{\\\"title\\\":\\\"{label}\" ( [ :] cardchar{{0,58}} )? \"\\\"\"");
                if i == 0 {
                    rules.push(format!("{name} ::= {head} ( \",\\\"subtitle\\\":\" slidetext )? ( \",\\\"bullets\\\":[\" slidetext (\",\" slidetext){{0,6}} \"]\" )? \"}}\""));
                } else {
                    rules.push(format!("{name} ::= {head} \",\\\"bullets\\\":[\" fact \",\" fact (\",\" fact)? (\",\" fact)? (\",\" fact)? (\",\" fact)? (\",\" fact)? \"]}}\""));
                }
                name
            }
            None if i == 0 => "slide".to_string(),
            None => "fullslide".to_string(),
        })
        .collect();
    let held = names.join(" \",\" ");
    format!("{}\n{}", grammar.replacen(&open, &held, 1), rules.join("\n"))
}

/// More items for a set whose start the app wrote itself, up to the comma
/// after its last item: exactly `count` new ones (3 to 5 when no number was
/// asked), then the set closes.
pub fn forced_more_items_grammar(kind: &str, count: Option<usize>) -> String {
    let full = forced_artifact_grammar(kind, count);
    let item = match kind {
        "flashcards" => "card",
        "quiz" => "question",
        // More slides for a deck: whole teaching slides only.
        "slides" => "fullslide",
        _ => return full,
    };
    let list = match count {
        Some(n) => vec![item; n.clamp(1, 40)].join(" \",\" "),
        None => format!("{item} (\",\" {item}){{2,4}}"),
    };
    full.replacen(
        &format!("root ::= {kind} \"</greencube_artifact>\""),
        &format!("root ::= {list} \"]}}\" \"</greencube_artifact>\""),
        1,
    )
}

/// A document that teaches opens with its heading. Left to open as it liked,
/// Mellum wrote one paragraph about the printing press ("This document
/// explores...") and closed it, 55 words, three builds running (2026-10-21);
/// held to a heading, it wrote 496-815 words for every lesson asked. Only for
/// a lesson: a cover letter held to one became "## Greeting", "## Opening
/// Paragraph".
pub fn forced_lesson_grammar() -> String {
    forced_artifact_grammar("document", None).replace(
        r##"",\"markdown\":\"" [^a-z"\\\x00-\x20<] mdchar{199,}"##,
        r##"",\"markdown\":\"#" mdchar{199,}"##,
    )
}

/// A slide that teaches: 2-7 points (the engine is asked for 3-5; a floor of 3
/// made E2B pad a finished slide with ">End of Presentation...", 2026-10-21;
/// a ceiling of 5 cut "a weekly meal plan" at Friday, E2B and E4B alike),
/// each at least 12 characters, so not a bare
/// label, and at most 240, so it cannot run on, with no quote or backslash, so
/// it cannot open a formula that loops (see `cardtext`). A 35-character floor
/// made E2B glue a short, whole point to the next ones ("Fin del Absolutismo
/// Monárquico.','Ascenso de la burguesía...", 2026-10-21).
const SLIDE_POINTS: &str = r#"fullslide ::= "{\"title\":" slidetext ",\"bullets\":[" fact "," fact ("," fact)? ("," fact)? ("," fact)? ("," fact)? ("," fact)? "]}"
fact ::= "\"" cardchar{12,240} "\"""#;

/// Write one artifact under a grammar that allows nothing else. `prompt` must
/// already end with the opening `<greencube_artifact>` tag; what comes back is
/// the JSON and the closing tag. For engines that answer a card request with
/// ordinary text: Qwen3.5 wrote "### Tarjeta 1…" instead of cards every time.
pub fn generate_forced_artifact(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    n_ctx: u32,
    kind: &str,
    count: Option<usize>,
) -> Result<String> {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            FORCED_GRAMMAR.with(|forced| *forced.borrow_mut() = None);
        }
    }
    FORCED_GRAMMAR.with(|forced| *forced.borrow_mut() = Some(forced_artifact_grammar(kind, count)));
    let _clear = Clear;
    let mut out = String::new();
    // No stopping on the closing tag: an engine can type it INSIDE a string the
    // grammar is still holding open, and stopping there cut a 12-card set short
    // (E4B, 2026-09-30). The grammar ends the output itself once the card is
    // complete; the size cap is only a safety net.
    // About 150 tokens a card is plenty; a runaway stops in seconds, not minutes.
    // A deck is longer than eight cards: E4B's ran past 1,400 tokens and was
    // cut off mid-slide, three decks of eight (2026-10-07).
    let cap = if kind == "slides" || kind == "document" { 3_000 } else { (count.unwrap_or(8).clamp(1, 40) * 150 + 200) as u32 };
    generate_streaming(backend, model, prompt, cap, n_ctx, None, |piece| {
        out.push_str(&piece);
        out.len() < 40_000
    })?;
    Ok(out)
}

/// Fill one short form under a grammar of the caller's own, the way
/// `generate_forced_artifact` writes a card: `prompt` ends where the form
/// starts, and the grammar ends the output itself. For forms that are not
/// cards (a graph's functions and range, see `graph::FORM_GRAMMAR`).
pub fn generate_form(backend: &LlamaBackend, model: &LlamaModel, prompt: &str, n_ctx: u32, grammar: &str, cap: u32) -> Result<String> {
    generate_form_watched(backend, model, prompt, n_ctx, grammar, cap, || true)
}

/// `generate_form`, for a longer form: `keep_going` is asked after every token.
pub fn generate_form_watched(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    n_ctx: u32,
    grammar: &str,
    cap: u32,
    keep_going: impl Fn() -> bool,
) -> Result<String> {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            FORCED_GRAMMAR.with(|forced| *forced.borrow_mut() = None);
        }
    }
    FORCED_GRAMMAR.with(|forced| *forced.borrow_mut() = Some(grammar.to_string()));
    let _clear = Clear;
    let mut out = String::new();
    generate_streaming(backend, model, prompt, cap, n_ctx, None, |piece| {
        out.push_str(&piece);
        out.len() < 8_000 && keep_going()
    })?;
    Ok(out)
}

/// The numbers an engine answers with when nothing is set by hand: what Settings shows
/// beside "Automatic".
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct AutomaticSampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
}

pub(crate) fn automatic_sampling(architecture: &str) -> AutomaticSampling {
    let profile = SamplingProfile::for_architecture(architecture);
    AutomaticSampling {
        temperature: profile.temp,
        top_k: profile.top_k,
        top_p: profile.top_p,
        min_p: profile.min_p,
        repeat_penalty: profile.repeat_penalty,
        presence_penalty: profile.presence_penalty,
    }
}

/// How many recent tokens the repeat rule looks back on.
const REPEAT_WINDOW: i32 = 64;

/// Per-engine chat sampling profile (general across all architectures via GGUF
/// metadata). Overridable via `GREENCUBE_SAMPLER` (`greedy` | `gemma_official`),
/// `GREENCUBE_TEMP`, and `GREENCUBE_SEED` for fair A/B benchmarking.
#[derive(Debug, Clone, Copy)]
struct SamplingProfile {
    temp: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    presence_penalty: f32,
    greedy: bool,
    /// None: a new one for each answer.
    seed: Option<u32>,
}

impl SamplingProfile {
    fn for_model(model: &LlamaModel, anti_loop: bool) -> Self {
        if let Ok(mode) = std::env::var("GREENCUBE_SAMPLER") {
            match mode.trim().to_ascii_lowercase().as_str() {
                "greedy" => {
                    return Self {
                        temp: 0.0,
                        top_k: 0,
                        top_p: 1.0,
                        min_p: 0.0,
                        repeat_penalty: if anti_loop { 1.2 } else { 1.0 },
                        presence_penalty: 0.0,
                        greedy: true,
                        seed: None,
                    };
                }
                "gemma_official" => {
                    return Self {
                        temp: 1.0,
                        top_k: 64,
                        top_p: 0.95,
                        min_p: 0.0,
                        repeat_penalty: if anti_loop { 1.2 } else { 1.0 },
                        presence_penalty: if anti_loop { 0.4 } else { 0.0 },
                        greedy: false,
                        seed: None,
                    };
                }
                _ => {}
            }
        }
        let mut p = Self::for_architecture(&model.meta_val_str("general.architecture").unwrap_or_default());
        if let Some(t) = std::env::var("GREENCUBE_TEMP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
        {
            p = p.at_temperature(t);
        }
        if anti_loop { p.against_loops() } else { p }
    }

    fn at_temperature(self, temp: f32) -> Self {
        Self { greedy: temp <= 0.0, temp: temp.max(0.0), ..self }
    }

    fn against_loops(self) -> Self {
        Self { repeat_penalty: self.repeat_penalty.max(1.2), presence_penalty: self.presence_penalty.max(0.4), ..self }
    }

    /// With what the person set by hand on top. Only for answers people read: the app's own
    /// small questions to the engine (a title, what to remember) keep their numbers.
    fn set_by_hand(self, tuning: &crate::engine_tuning::Tuning) -> Self {
        let warm = tuning.temperature.map_or(self, |temp| self.at_temperature(temp));
        Self {
            top_k: tuning.top_k.unwrap_or(warm.top_k),
            top_p: tuning.top_p.unwrap_or(warm.top_p),
            min_p: tuning.min_p.unwrap_or(warm.min_p),
            repeat_penalty: tuning.repeat_penalty.unwrap_or(warm.repeat_penalty),
            presence_penalty: tuning.presence_penalty.unwrap_or(warm.presence_penalty),
            seed: tuning.seed,
            ..warm
        }
    }

    /// The numbers GreenCube uses by itself for an engine of this architecture.
    fn for_architecture(architecture: &str) -> Self {
        let arch = architecture.to_ascii_lowercase();
        if arch.contains("gemma") {
            // Google's official Gemma 4 recipe (top_k=64, top_p=0.95, repeat_penalty=1.0)
            // with moderate temp + min_p; ANTI_LOOP still catches any repetition loop
            // automatically while zero default penalties preserve code/JSON fidelity and
            // unlock GPU-native transactional backend sampling on CUDA.
            Self {
                temp: 0.7,
                top_k: 64,
                top_p: 0.95,
                min_p: 0.05,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                greedy: false,
                seed: None,
            }
        } else if arch.contains("qwen") {
            // Matches Qwen 3 / 3.5 / 4 official non-thinking recipe (repeat_penalty=1.0;
            // ANTI_LOOP catches any repetition loop automatically and zero default
            // penalties unlock GPU-native transactional backend sampling on CUDA).
            Self {
                temp: 0.7,
                top_k: 20,
                top_p: 0.80,
                min_p: 0.05,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                greedy: false,
                seed: None,
            }
        } else if arch.contains("muse") {
            // Meta's own settings, also written in its files (general.sampling.*).
            Self {
                temp: 1.0,
                top_k: 64,
                top_p: 0.95,
                min_p: 0.0,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                greedy: false,
                seed: None,
            }
        } else {
            // Balanced default for any unseen GGUF (Llama, Phi, LFM, Nanbeige, Granite...).
            Self {
                temp: 0.6,
                top_k: 40,
                top_p: 0.90,
                min_p: 0.05,
                repeat_penalty: 1.05,
                presence_penalty: 0.0,
                greedy: false,
                seed: None,
            }
        }
    }

    fn seed(&self) -> u32 {
        if let Some(s) = std::env::var("GREENCUBE_SEED")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
        {
            return s;
        }
        if let Some(chosen) = self.seed {
            return chosen;
        }
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(42);
        ((nanos ^ (nanos >> 32)) as u32).max(1)
    }

    fn has_penalties(&self) -> bool {
        self.repeat_penalty > 1.001 || self.presence_penalty > 0.001
    }

    fn build_chain(&self, model: &LlamaModel, prefix: Vec<LlamaSampler>) -> LlamaSampler {
        let mut chain = prefix;
        if self.has_penalties() {
            chain.push(LlamaSampler::penalties(
                model.n_vocab(),
                REPEAT_WINDOW,
                self.repeat_penalty,
                0.0,
                self.presence_penalty,
            ));
        }
        if self.greedy {
            chain.push(LlamaSampler::greedy());
        } else {
            if self.top_k > 0 {
                chain.push(LlamaSampler::top_k(self.top_k));
            }
            if self.top_p < 1.0 {
                chain.push(LlamaSampler::top_p(self.top_p, 1));
            }
            if self.min_p > 0.0 {
                chain.push(LlamaSampler::min_p(self.min_p, 1));
            }
            chain.push(LlamaSampler::temp(self.temp));
            chain.push(LlamaSampler::dist(self.seed()));
        }
        LlamaSampler::chain_simple(chain)
    }

    /// How many of the highest raw scores `build_chain` needs to pick exactly what
    /// it would pick from all of them. The repeat rule and the bans only lower
    /// scores, so the winners are among the top `top_k` plus the tokens those can
    /// lower. None when the chain has no `top_k` to bound it.
    fn enough_scores(&self, bans: usize) -> Option<usize> {
        let wanted = if self.greedy { 1 } else { usize::try_from(self.top_k).ok().filter(|k| *k > 0)? };
        let penalty_margin = if self.has_penalties() { REPEAT_WINDOW as usize } else { 0 };
        (self.repeat_penalty >= 1.0 && self.presence_penalty >= 0.0).then_some(wanted + penalty_margin + bans)
    }
}

/// Whether GPU-native transactional backend sampling should be enabled on this context.
/// Default OFF after paired NVIDIA T4 A/B testing (`GREENCUBE_GPU_SAMPLING=1` vs `0` on
/// Gemma 4 E4B & Qwen 3.5 4B): llama.cpp's un-fused per-row CUDA sampling graph + per-turn
/// `set_sampler` re-reserve caused 17-125s first-turn stalls and lost 4-12% tok/s vs our
/// AVX2 `shortlist.rs` CPU sampler. Kept opt-in via `GREENCUBE_GPU_SAMPLING=1` for future
/// fused CUDA sampler kernels.
fn gpu_backend_sampling_enabled() -> bool {
    if let Ok(v) = std::env::var("GREENCUBE_GPU_SAMPLING") {
        let s = v.trim();
        return s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on");
    }
    false
}

fn should_attach_gpu_sampler(
    backend_sampling_enabled: bool,
    processor_only: bool,
    has_grammar: bool,
    has_penalties: bool,
) -> bool {
    backend_sampling_enabled && !processor_only && !has_grammar && !has_penalties
}

/// Build the token sampler. Forced grammars (strict JSON cards/forms) remain
/// greedy for structural reliability; normal chat and lazy-artifact replies use
/// per-engine sampling profiles (`SamplingProfile::for_model`). `in_chat`: the person reads
/// this as the answer, so the numbers they set by hand count.
fn build_sampler(model: &LlamaModel, artifact_grammar: Option<&str>, prompt: &str, client: Option<&ClientTurn>, in_chat: bool) -> TokenPicker {
    if let Some(turn) = client {
        return client_sampler(model, turn);
    }
    if let Some(forced) = FORCED_GRAMMAR.with(|forced| forced.borrow().clone()) {
        match LlamaSampler::grammar(model, &forced, "root") {
            Ok(grammar) => {
                // A card's text fields take any characters, a banned marker's too.
                let (plain, banned) = bans(model, Some(prompt));
                let (mut with_grammar, _) = bans(model, Some(prompt));
                with_grammar.push(grammar);
                return TokenPicker {
                    plain: greedy_after(plain),
                    enough_scores: Some(1 + banned),
                    with_grammar: Some(greedy_after(with_grammar)),
                    has_penalties: false,
                    backend_attached: false,
                };
            }
            Err(e) => log::warn!("Forced artifact grammar failed to initialise ({e}); plain greedy"),
        }
    }
    let anti_loop = ANTI_LOOP.with(|on| on.get());
    if anti_loop {
        log::info!("Repeats penalised for this generation (a retry after a loop)");
    }
    let mut profile = SamplingProfile::for_model(model, anti_loop);
    if in_chat {
        profile = profile.set_by_hand(&crate::engine_tuning::active());
        if anti_loop {
            profile = profile.against_loops();
        }
    }
    let (plain_prefix, banned) = bans(model, Some(prompt));
    let enough_scores = profile.enough_scores(banned);
    let has_penalties = profile.has_penalties();
    let plain = profile.build_chain(model, plain_prefix);

    if let Some(grammar) = artifact_grammar.filter(|_| ARTIFACT_GRAMMAR_ENABLED.load(std::sync::atomic::Ordering::Relaxed)) {
        match LlamaSampler::grammar_lazy(model, grammar, "root", [ARTIFACT_GRAMMAR_TRIGGER], &[]) {
            Ok(g) => {
                log::info!("Artifact grammar armed (lazy, trigger {ARTIFACT_GRAMMAR_TRIGGER:?})");
                let (mut gram_prefix, _) = bans(model, Some(prompt));
                gram_prefix.push(g);
                let with_grammar = profile.build_chain(model, gram_prefix);
                return TokenPicker {
                    plain,
                    enough_scores,
                    with_grammar: Some(with_grammar),
                    has_penalties,
                    backend_attached: false,
                };
            }
            Err(e) => log::warn!(
                "Artifact grammar failed to initialise ({e}); falling back to plain sampler"
            ),
        }
    }
    TokenPicker {
        plain,
        enough_scores,
        with_grammar: None,
        has_penalties,
        backend_attached: false,
    }
}

/// A client's sampler: the engine's profile, what the person set by hand, then what the
/// client set, and the template's tool-call grammar when it has one.
fn client_sampler(model: &LlamaModel, turn: &ClientTurn) -> TokenPicker {
    let mut profile = SamplingProfile::for_model(model, false).set_by_hand(&crate::engine_tuning::active());
    let asked = turn.sampling;
    if let Some(temp) = asked.temperature {
        profile.greedy = temp <= 0.0;
        profile.temp = temp.max(0.0);
    }
    if let Some(top_p) = asked.top_p.filter(|p| *p > 0.0 && *p <= 1.0) {
        profile.top_p = top_p;
    }
    if let Some(top_k) = asked.top_k.filter(|k| *k >= 0) {
        profile.top_k = top_k;
    }
    if let Some(min_p) = asked.min_p.filter(|p| (0.0..1.0).contains(p)) {
        profile.min_p = min_p;
    }
    if let Some(presence) = asked.presence_penalty.filter(|p| p.is_finite()) {
        profile.presence_penalty = presence.max(0.0);
    }
    let (prefix, banned) = bans(model, None);
    let enough_scores = profile.enough_scores(banned);
    let has_penalties = profile.has_penalties();
    let plain = profile.build_chain(model, prefix);
    let Some(grammar) = turn.grammar.as_ref().filter(|g| !g.grammar.trim().is_empty()) else {
        return TokenPicker {
            plain,
            enough_scores,
            with_grammar: None,
            has_penalties,
            backend_attached: false,
        };
    };
    let built = if grammar.lazy {
        LlamaSampler::grammar_lazy_patterns(model, &grammar.grammar, "root", &grammar.trigger_patterns, &grammar.trigger_tokens).map_err(|e| e.to_string())
    } else {
        LlamaSampler::grammar(model, &grammar.grammar, "root").map_err(|e| e.to_string()).and_then(|mut built| {
            // As llama.cpp's own server does. Without it the engine has to write the opening a second time, and the
            // reply cannot be read (Muse Glimmer, 26 Dec 2026: every tool call came back as raw text).
            for token in model.str_to_token(&grammar.opening, AddBos::Never).map_err(|e| e.to_string())? {
                built.try_accept(token).map_err(|e| format!("it does not take the reply's opening: {e}"))?;
            }
            Ok(built)
        })
    };
    match built {
        Ok(g) => {
            let (mut prefix, _) = bans(model, None);
            prefix.push(g);
            TokenPicker {
                plain,
                enough_scores,
                with_grammar: Some(profile.build_chain(model, prefix)),
                has_penalties,
                backend_attached: false,
            }
        }
        Err(e) => {
            log::warn!("Client tool-call grammar failed to initialise ({e}); plain sampler");
            TokenPicker {
                plain,
                enough_scores,
                with_grammar: None,
                has_penalties,
                backend_attached: false,
            }
        }
    }
}

/// Picks each next token. Under a grammar, llama.cpp checks EVERY token the
/// engine knows before choosing (262,144 for Gemma): a document written under
/// the grammar came out at 4 tokens a second, where the same engine writes
/// 12-14 without one (E2B, robot, 2026-10-17). Greedy takes the top token, so
/// whenever the grammar allows the top token it IS the answer: ask the grammar
/// about that one token, and check them all only when it says no. The tokens
/// chosen are exactly the same; llama.cpp's own sampler does the same.
struct TokenPicker {
    plain: LlamaSampler,
    /// See `SamplingProfile::enough_scores`. None: `plain` gets every score.
    enough_scores: Option<usize>,
    with_grammar: Option<LlamaSampler>,
    has_penalties: bool,
    backend_attached: bool,
}

impl TokenPicker {
    fn pick(&mut self, ctx: &LlamaContext) -> LlamaToken {
        self.pick_ith(ctx, -1)
    }

    fn pick_ith(&mut self, ctx: &LlamaContext, idx: i32) -> LlamaToken {
        let first = self.pick_plain(ctx, idx);
        let Some(full) = self.with_grammar.as_mut() else { return first };
        let mut one = LlamaTokenDataArray::new(vec![LlamaTokenData::new(first, 0.0, 0.0)], false);
        full.apply(&mut one);
        if one.data.first().is_some_and(|token| token.logit().is_finite()) {
            full.accept(first);
            first
        } else {
            // `sample` accepts the token it returns.
            full.sample(ctx, idx)
        }
    }

    /// `plain` on the few scores that can win: the same token, without walking
    /// the engine's whole vocabulary. When attached to the GPU backend (CUDA),
    /// reads the already-sampled token ID directly without copying raw logits.
    fn pick_plain(&mut self, ctx: &LlamaContext, idx: i32) -> LlamaToken {
        if self.backend_attached {
            if let Some(token) = ctx.sampled_token_ith(idx) {
                self.plain.accept(token);
                return token;
            }
        }
        let Some(enough) = self.enough_scores else {
            return self.plain.sample(ctx, idx);
        };
        let scores = crate::shortlist::shortlist(ctx.get_logits_ith(idx), enough);
        let mut scores = LlamaTokenDataArray::new(scores, false);
        scores.apply_sampler(&mut self.plain);
        let Some(token) = scores.selected_token() else {
            return self.plain.sample(ctx, idx);
        };
        self.plain.accept(token);
        token
    }
}

fn greedy_after(bans: Vec<LlamaSampler>) -> LlamaSampler {
    let mut chain = bans;
    chain.push(LlamaSampler::greedy());
    LlamaSampler::chain_simple(chain)
}

/// The likeliest token each time, never one the engine's file bans: for the
/// loops outside this file (pictures, the agent).
pub(crate) fn greedy_sampler(model: &LlamaModel) -> LlamaSampler {
    greedy_after(bans(model, None).0)
}

/// The bans every chain starts with, and how many tokens they cover (for
/// `SamplingProfile::enough_scores`): the engine file's own, then, after a
/// prompt that closed thinking, reopening it.
fn bans(model: &LlamaModel, prompt: Option<&str>) -> (Vec<LlamaSampler>, usize) {
    let mut chain = Vec::new();
    let mut banned = 0;
    if let Some((ban, n)) = file_bans(model) {
        chain.push(ban);
        banned += n;
    }
    if let Some(ban) = prompt.and_then(|prompt| no_rethink_bias(model, prompt)) {
        chain.push(ban);
        banned += 1;
    }
    (chain, banned)
}

/// The tokens the engine's own file says never to write
/// (`tokenizer.ggml.suppress_tokens`), banned the way llama.cpp's own sampler
/// bans them (common/sampling.cpp). Gemma 4 12B lists its end-of-image and
/// end-of-audio markers there; without the ban one came out in the middle of a
/// plain-text answer, 3 runs of 3 (T4, 2026-12-22). None when the file lists none.
fn file_bans(model: &LlamaModel) -> Option<(LlamaSampler, usize)> {
    let banned: Vec<llama_cpp_2::token::logit_bias::LlamaLogitBias> = model
        .vocab()
        .suppress_tokens()
        .iter()
        .map(|token| llama_cpp_2::token::logit_bias::LlamaLogitBias::new(*token, f32::NEG_INFINITY))
        .collect();
    (!banned.is_empty()).then(|| (LlamaSampler::logit_bias(model.n_vocab(), &banned), banned.len()))
}

/// Whether a prompt closed the engine's thinking before its answer: it ends
/// with the empty `<think></think>` block the no-think path adds.
fn thinking_was_closed(prompt: &str) -> bool {
    prompt.trim_end().ends_with("</think>")
}

/// When the prompt closed thinking, forbid opening it again. Qwen3.5 did
/// exactly that on "who are you and do my chats leave this computer?": after
/// the empty closed block it wrote `<think>` anyway and deliberated for 4-6
/// minutes over the identity instructions, every time, on the 4B and the 9B
/// (round 3, 2026-09-28). Only when `<think>` is one special token for this
/// engine, so ordinary text is never touched.
fn no_rethink_bias(model: &LlamaModel, prompt: &str) -> Option<LlamaSampler> {
    if !thinking_was_closed(prompt) {
        return None;
    }
    let tokens = model.str_to_token("<think>", AddBos::Never).ok()?;
    let [think] = tokens.as_slice() else {
        return None;
    };
    Some(LlamaSampler::logit_bias(
        model.n_vocab(),
        &[llama_cpp_2::token::logit_bias::LlamaLogitBias::new(*think, f32::NEG_INFINITY)],
    ))
}

/// The grammar that makes routing answerable in one token.
///
/// A grammar is not an instruction — it is a lock on what the sampler is
/// ALLOWED to emit. Asked in plain words to reply with a single label, engines
/// say "Sure! I'd classify this as SEARCH because…", and one of the models we
/// tested answered a single unrelated word to all twelve routing prompts
/// (docs/MEASUREMENTS.md, LFM2.5-2.6B). That was a format failure, not a
/// capability failure, and this makes it impossible rather than unlikely: the
/// only token sequences that exist here are the three labels.
pub const ROUTE_GRAMMAR: &str = r#"root ::= "CHAT" | "SEARCH" | "CODE" | "IMAGE""#;

/// Ask the resident engine which route a message belongs to.
///
/// The slow half of routing. `routing::classify` decides the clear messages in
/// under a millisecond (how many: the table on `routing::CONFIDENCE_FLOOR`);
/// everything it declines is meant to arrive here, where
/// the engine reads the question properly. It costs a prefill — roughly a
/// second on a laptop — which is why it is the fallback rather than the rule.
///
/// Returns the label text; the caller parses it with `Route::from_label`. A
/// grammar failure falls back to plain sampling rather than failing the turn:
/// the worst case is then an unparseable answer, which the caller treats the
/// same as "no opinion", and chat carries on.
pub fn classify_route_with(
    backend: &LlamaBackend,
    model: &LlamaModel,
    message: &str,
    n_ctx: u32,
) -> Result<String> {
    classify_route_timed(backend, model, message, n_ctx).map(|(label, _)| label)
}

/// Where one routing call's time went. For `examples/measure_route_fallback.rs`:
/// before shortening or caching the prompt, know whether the seconds are spent
/// setting up, reading, or answering.
#[derive(Debug, Clone, Copy, Default)]
pub struct RouteTiming {
    /// Creating the context — the KV cache and working buffers.
    pub setup: std::time::Duration,
    /// Tokenizing and reading the whole prompt (the prefill).
    pub read: std::time::Duration,
    /// Sampling the label, including any extra decode steps.
    pub answer: std::time::Duration,
    /// How many tokens the prompt was.
    pub prompt_tokens: usize,
    /// How many of them were restored rather than read (the instructions, once
    /// they have been read for this model).
    pub reused_tokens: usize,
    /// How many tokens the label took to spell out.
    pub answer_tokens: usize,
}

/// The routing prompt. Kept as ONE template so what the model sees cannot drift
/// between the part that is cached and the part that is not.
const ROUTE_PROMPT_TEMPLATE: &str = "Decide where this message should go.
         CHAT: you can answer it from what you already know.
         SEARCH: it needs the live internet — today's news, prices, scores, weather, a link.
         CODE: it asks you to write or fix something that runs.

         Message: {message}
         Answer:";

/// The prompt as (fixed instructions, the part carrying this message). The
/// split falls just before the space in front of the message, so the message
/// tokenizes exactly as it would inside the whole prompt — checked by
/// `route_prompt_splits_cleanly` over the corpus.
fn route_prompt_parts(message: &str) -> (&'static str, String) {
    let at = ROUTE_PROMPT_TEMPLATE
        .find(" {message}")
        .expect("the routing template has a message slot");
    let (head, tail) = ROUTE_PROMPT_TEMPLATE.split_at(at);
    (head, tail.replacen("{message}", message, 1))
}

/// Whether reading the prompt in two parts gives exactly the tokens of reading
/// it whole — if not, the cached path would feed the model a different prompt.
/// For the measuring tool.
pub fn route_prompt_splits_cleanly(
    model: &LlamaModel,
    model_path: &str,
    prompt: RoutePrompt,
    today: &str,
    message: &str,
) -> bool {
    let Ok((head, tail)) = route_prompt_split(model, model_path, prompt, today, message) else {
        return false;
    };
    let whole = format!("{head}{tail}");
    let (Ok(mut split), Ok(tail_tokens), Ok(whole_tokens)) = (
        model.str_to_token(&head, AddBos::Always),
        model.str_to_token(&tail, AddBos::Never),
        model.str_to_token(&whole, AddBos::Always),
    ) else {
        return false;
    };
    split.extend(tail_tokens);
    split == whole_tokens
}

/// The routing instructions, already read, for the loaded model. Its own entry,
/// apart from the chat's `PREFIX_CACHE`, so the two never evict each other.
struct RoutePrefix {
    model_key: usize,
    n_ctx: u32,
    tokens: Vec<LlamaToken>,
    state: SeqState,
}

static ROUTE_PREFIX: OnceLock<Mutex<Option<RoutePrefix>>> = OnceLock::new();

fn route_prefix() -> &'static Mutex<Option<RoutePrefix>> {
    ROUTE_PREFIX.get_or_init(|| Mutex::new(None))
}

/// Put the already-read instructions back. False means read them now — which
/// is also what happens if anything about the restore goes wrong.
fn restore_route_prefix(
    ctx: &mut LlamaContext,
    model_key: usize,
    ctx_window: u32,
    tokens: &[LlamaToken],
) -> bool {
    let Ok(cache) = route_prefix().lock() else {
        return false;
    };
    let Some(cached) = cache.as_ref() else {
        return false;
    };
    if cached.model_key != model_key || cached.n_ctx != ctx_window || cached.tokens != tokens {
        return false;
    }
    if let Err(error) = ctx.state_seq_set(&cached.state, 0) {
        log::warn!("Could not reuse the routing instructions; reading them again: {error}");
        ctx.clear_kv_cache();
        return false;
    }
    true
}

fn remember_route_prefix(ctx: &LlamaContext, model_key: usize, ctx_window: u32, tokens: Vec<LlamaToken>) {
    // A few dozen tokens of state: small enough to keep without the memory
    // check the chat's much larger snapshot needs.
    match ctx.state_seq_get(0, LlamaStateSeqFlags::empty()) {
        Ok(state) => {
            if let Ok(mut cache) = route_prefix().lock() {
                *cache = Some(RoutePrefix {
                    model_key,
                    n_ctx: ctx_window,
                    tokens,
                    state,
                });
            }
        }
        Err(error) => log::warn!("Could not keep the routing instructions: {error}"),
    }
}

/// `classify_route_with`, reporting where the time went.
pub fn classify_route_timed(
    backend: &LlamaBackend,
    model: &LlamaModel,
    message: &str,
    n_ctx: u32,
) -> Result<(String, RouteTiming)> {
    classify_route_prompt(backend, model, "", message, n_ctx, RoutePrompt::V1, "")
}

/// Which routing prompt to use. V1 is the original raw-text instruction; Lean
/// and Rich go through the model's own chat format, tell the engine today's
/// date and that its knowledge stops at its training, and Rich adds examples.
/// Measured side by side by `examples/measure_route_fallback.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutePrompt {
    V1,
    Lean,
    Rich,
}

/// The rules every v2 prompt shares. `{today}` is filled in per day; the whole
/// text is the cached part, so it is read once a day per model, not per message.
const ROUTE_RULES: &str = "Today is {today}. What you know stops at your training, so anything that \
changes — results, scores, prices, weather, opening hours, schedules, releases, news, anything \
\"today\", \"now\" or \"this week\" — needs the internet, even if you think you know it.

Where should the user's message go? Answer with one word.
CHAT: answer from general knowledge, or it is conversation — greetings, thanks, writing, \
rewriting, explaining, advice.
SEARCH: it needs current or local information from the internet, opens a link, or asks about \
a company, product, app or living person by name — the internet knows them better than you.
CODE: it asks to write, fix or change code, a website or an app.
IMAGE: it asks you to make a new picture — draw, paint, generate or design an image, a logo, a poster, a wallpaper. Questions ABOUT pictures, or describing a photo, are CHAT.";

/// Rich's examples. Written fresh and checked against the 500 test messages on
/// 2026-09-23: no sentence, and no topic, appears there — examples copied from
/// the exam would make the score measure memory instead of routing. The pair
/// about a named company and a person of history, with the SEARCH rule's
/// "by name", were added on 2026-10-11 and checked the same way against every
/// file in scripts/routing: the engine had sent 0 of 14 held-out questions
/// about a named company or person to the web ("tell me about sivers
/// semiconductors", answered with a made-up company). With them, 11 of 14, the
/// whole corpus 87% -> 94%, pictures unchanged; four examples found 13 of 14
/// but turned two questions about a photo into picture requests.
const ROUTE_EXAMPLES: &str = "

Examples:
\"how much is silver per ounce today\" → SEARCH
\"¿a qué hora abre la farmacia de guardia esta noche?\" → SEARCH
\"are there delays on the metro this morning\" → SEARCH
\"explain how vaccines work\" → CHAT
\"what does the company zalando do\" → SEARCH
\"who was julius caesar\" → CHAT
\"escríbeme un poema corto sobre el mar\" → CHAT
\"write a function that checks if a word is a palindrome\" → CODE
\"convierte esta función a typescript\" → CODE
\"make me an image of a snowy owl on a branch\" → IMAGE
\"hazme un dibujo de una ballena nadando en el espacio\" → IMAGE";

/// Stands in for the message while the chat template is rendered, so the
/// rendered prompt can be split into its fixed part and the part per message.
const ROUTE_MESSAGE_SLOT: &str = "\u{1}ROUTE_MESSAGE\u{1}";

/// (fixed instructions, the part carrying this message) for a prompt variant.
fn route_prompt_split(
    model: &LlamaModel,
    model_path: &str,
    prompt: RoutePrompt,
    today: &str,
    message: &str,
) -> Result<(String, String)> {
    if prompt == RoutePrompt::V1 {
        let (head, tail) = route_prompt_parts(message);
        return Ok((head.to_string(), tail));
    }
    let mut system = ROUTE_RULES.replace("{today}", today);
    if prompt == RoutePrompt::Rich {
        system.push_str(ROUTE_EXAMPLES);
    }
    // The model's own chat format, exactly as the chat wraps a message — with
    // the same fallback for engines whose embedded template llama.cpp cannot
    // render (Gemma 4, see apply_chat_template_fitted).
    let mut rendered = crate::models::render_chat_prompt(Some(model), model_path, &system, &[], ROUTE_MESSAGE_SLOT)
        .or_else(|_| crate::models::render_chat_prompt(None, model_path, &system, &[], ROUTE_MESSAGE_SLOT))
        .map_err(|e| anyhow::anyhow!("could not format the routing prompt: {e}"))?;
    let address = crate::models::answer_address(Some(model), model_path, &rendered);
    rendered.push_str(address);
    let at = rendered
        .find(ROUTE_MESSAGE_SLOT)
        .ok_or_else(|| anyhow::anyhow!("the chat format dropped the message"))?;
    let head = rendered[..at].to_string();
    let tail = format!("{message}{}", &rendered[at + ROUTE_MESSAGE_SLOT.len()..]);
    Ok((head, tail))
}

/// Today as the routing prompt says it: "Tuesday 23 September 2026". UTC is
/// close enough — the rule is about "your knowledge is old", not the hour.
pub fn today_for_prompt() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() / 86_400)
        .unwrap_or(0) as i64;
    date_for_prompt(days)
}

/// Days since 1970-01-01 to "Weekday D Month YYYY" (the civil-from-days
/// algorithm; no date library needed for one line of text).
fn date_for_prompt(days: i64) -> String {
    const WEEKDAYS: [&str; 7] = ["Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday"];
    const MONTHS: [&str; 12] = [
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December",
    ];
    let weekday = WEEKDAYS[days.rem_euclid(7) as usize];
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{weekday} {day} {} {year}", MONTHS[(month - 1) as usize])
}

/// Route one message with a chosen prompt, reporting where the time went.
pub fn classify_route_prompt(
    backend: &LlamaBackend,
    model: &LlamaModel,
    model_path: &str,
    message: &str,
    n_ctx: u32,
    prompt: RoutePrompt,
    today: &str,
) -> Result<(String, RouteTiming)> {
    let mut timing = RouteTiming::default();

    let started = std::time::Instant::now();
    let (mut ctx, ctx_window) = new_side_context(backend, model, n_ctx.min(2048))?;
    timing.setup = started.elapsed();
    let started = std::time::Instant::now();

    let (head, tail) = route_prompt_split(model, model_path, prompt, today, message)?;
    let head_tokens = model
        .str_to_token(&head, AddBos::Always)
        .context("Failed to tokenize routing instructions")?;
    let tail_tokens = model
        .str_to_token(&tail, AddBos::Never)
        .context("Failed to tokenize routing message")?;
    timing.prompt_tokens = head_tokens.len() + tail_tokens.len();
    if timing.prompt_tokens >= ctx_window as usize || tail_tokens.is_empty() {
        // A message too long to even ask about is not a routing question.
        return Err(anyhow::anyhow!("routing prompt does not fit the window"));
    }

    // The instructions are the same on every call, and reading them was ~90%
    // of the time (measured 2026-09-22: 1.3 s of 1.45 s on E2B, 2.8 s of 3.0 s
    // on E4B, laptop processor). Read them once per loaded model, keep the
    // state, and from then on read only the message.
    let model_key = model.identity_key();
    if restore_route_prefix(&mut ctx, model_key, ctx_window, &head_tokens) {
        timing.reused_tokens = head_tokens.len();
    } else {
        let mut batch = LlamaBatch::new(head_tokens.len(), 1);
        for (i, &token) in head_tokens.iter().enumerate() {
            // The last output asked for, as in `prime_instructions`.
            batch
                .add(token, i as i32, &[0], i + 1 == head_tokens.len())
                .context("Failed to add routing token")?;
        }
        ctx.decode(&mut batch).context("Failed routing prefill")?;
        remember_route_prefix(&ctx, model_key, ctx_window, head_tokens.clone());
    }

    let mut batch = LlamaBatch::new(tail_tokens.len(), 1);
    for (i, &token) in tail_tokens.iter().enumerate() {
        batch
            .add(
                token,
                (head_tokens.len() + i) as i32,
                &[0],
                i == tail_tokens.len() - 1,
            )
            .context("Failed to add routing token")?;
    }
    ctx.decode(&mut batch).context("Failed routing prefill")?;
    let n_prompt = timing.prompt_tokens as i32;
    timing.read = started.elapsed();
    let started = std::time::Instant::now();

    let mut sampler = match LlamaSampler::grammar(model, ROUTE_GRAMMAR, "root") {
        Ok(g) => LlamaSampler::chain_simple([g, LlamaSampler::greedy()]),
        Err(e) => {
            log::warn!("Route grammar failed to compile ({e}); routing falls back to plain sampling");
            LlamaSampler::greedy()
        }
    };

    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut out = String::new();
    let mut n_cur = n_prompt;
    let mut step = LlamaBatch::new(1, 1);

    // "SEARCH" is a handful of tokens at most. The cap is a guard against a
    // grammar that failed to arm, not a real limit.
    for _ in 0..8 {
        // NO separate `accept` here. llama.cpp's `llama_sampler_sample` already
        // accepts the token it returns (llama-sampler.cpp), so accepting again
        // feeds the grammar every token twice: after "CH" it tries to match "CH"
        // where only "AT" may follow, runs out of valid paths, and the next
        // sample hits GGML_ASSERT(!stacks.empty()) — which ABORTS the process,
        // uncatchably. Found the first time this was ever run (2026-09-22).
        // The other generation loops still double-accept; harmless with the
        // stateless greedy sampler they use, fatal with any grammar.
        let next = sampler.sample(&ctx, -1);
        if model.is_eog_token(next) {
            break;
        }
        timing.answer_tokens += 1;
        out.push_str(&model.token_to_piece(next, &mut decoder, true, None)?);
        if Route::from_label(&out).is_some() {
            break;
        }
        step.clear();
        step.add(next, n_cur, &[0], true)
            .context("Failed to add routing token")?;
        n_cur += 1;
        ctx.decode(&mut step).context("Failed routing decode")?;
    }
    timing.answer = started.elapsed();
    Ok((out.trim().to_string(), timing))
}

/// Core generation logic. Takes an already-loaded backend and model.
/// This is the function called on every chat message — the model stays in memory.
/// One-shot generation: study passes, classifiers, benchmarks. No reuse — these
/// prompts do not continue a conversation — but it still records what it read,
/// so a measurement is never attributed to the wrong call.
pub fn generate_with(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    max_tokens: u32,
    n_ctx: u32,
) -> Result<String> {
    generate_with_cancel(backend, model, prompt, max_tokens, n_ctx, || false)
}

/// Like `generate_with`, but polls `should_stop()` between prefill chunks and
/// after every generated token so callers (such as pre-turn compaction) can
/// honor Stop clicks and wall-clock time budgets immediately.
pub fn generate_with_cancel<F: Fn() -> bool>(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    max_tokens: u32,
    n_ctx: u32,
    should_stop: F,
) -> Result<String> {
    let started = std::time::Instant::now();
    let (mut ctx, ctx_window) = new_context_with_fallback(backend, model, n_ctx)?;

    let tokens = model
        .str_to_token(prompt, AddBos::Always)
        .context("Failed to tokenize prompt")?;

    let n_prompt = tokens.len() as i32;
    LAST_TOKENS_READ.store(tokens.len(), std::sync::atomic::Ordering::Relaxed);

    // Guard against the EFFECTIVE (RAM-clamped) window, not the requested n_ctx —
    // otherwise a prompt that fits the request but not the clamped window slips
    // past here and crashes llama.cpp during decode. Clean error instead of crash.
    if tokens.len() >= ctx_window as usize {
        return Err(anyhow::anyhow!(
            "Prompt is too long ({} tokens) for this model's context window ({} tokens). \
             The attached file or conversation history is too large — try a shorter message, \
             a smaller file, or start a new conversation.",
            tokens.len(),
            ctx_window
        ));
    }

    // Cap output tokens so prompt + output never overflows the context window.
    let available_output = (ctx_window as usize).saturating_sub(tokens.len());
    let max_tokens = max_tokens.min(available_output as u32);

    // Prefill in chunks matching n_batch — llama.cpp aborts if batch > n_batch.
    // Using the full n_batch size is faster than smaller chunks (fewer decode calls).
    let prefill_chunk = ctx_window.min(2048) as usize;
    let n_tokens = tokens.len();
    // A one-off job with fixed instructions of its own (web answers) may have
    // them read ahead (`prime_instructions`); only an exact start matches, so
    // nothing else is ever restored here.
    let model_key = model.identity_key();
    let reused = restore_checkpoint(&mut ctx, model_key, ctx_window, &tokens);
    let mut pos = reused;
    while pos < n_tokens {
        if should_stop() {
            return Err(anyhow::anyhow!("cancelled"));
        }
        let end = (pos + prefill_chunk).min(n_tokens);
        let mut batch = LlamaBatch::new(end - pos, 1);
        for (i, &token) in tokens[pos..end].iter().enumerate() {
            let actual_pos = pos + i;
            let is_last = actual_pos == n_tokens - 1;
            batch
                .add(token, actual_pos as i32, &[0], is_last)
                .context("Failed to add token to batch")?;
        }
        ctx.decode(&mut batch)
            .context("Failed to run prefill batch")?;
        pos = end;
    }

    let mut sampler = greedy_after(bans(model, Some(prompt)).0);
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut output = String::new();
    let mut n_cur = n_prompt;
    let mut batch = LlamaBatch::new(1, 1);

    loop {
        if should_stop() {
            return Err(anyhow::anyhow!("cancelled"));
        }
        let next_token = sampler.sample(&ctx, -1);

        if model.is_eog_token(next_token) || n_cur >= n_prompt + max_tokens as i32 {
            break;
        }

        let piece = model
            .token_to_piece(next_token, &mut decoder, true, None)
            .context("Failed to decode token to string")?;
        output.push_str(&piece);

        if output.contains("<|eot_id|>") || output.contains("<|im_end|>") {
            output.truncate(
                output
                    .find("<|eot_id|>")
                    .or_else(|| output.find("<|im_end|>"))
                    .unwrap_or(output.len()),
            );
            break;
        }

        batch.clear();
        batch
            .add(next_token, n_cur, &[0], true)
            .context("Failed to add generated token to batch")?;
        n_cur += 1;

        ctx.decode(&mut batch)
            .context("Failed to run forward pass")?;
    }

    // Web answers and other one-off jobs go through here, with no reuse: say
    // what they cost, so a slow lookup shows where its time went.
    if tokens.len() > 300 {
        log::info!(
            "One-off generation: read {} tokens ({} reused), wrote {} in {} ms",
            tokens.len() - reused,
            reused,
            n_cur - n_prompt,
            started.elapsed().as_millis()
        );
    }
    Ok(output)
}

/// Streaming version of generate_with.
/// Calls `on_token` with each text fragment as it is produced.
/// When this function returns the generation is complete.
/// Why a streaming generation stopped — lets the caller decide whether to
/// CONTINUE (Cap = ran out of room) or finish (Eos/Halted = natural/user end).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamStop {
    /// Model emitted end-of-generation (or a chat stop marker) — a natural finish.
    Eos,
    /// Hit the output-token / context ceiling — the answer was cut off.
    Cap,
    /// The on_token callback asked to stop (user stop, or a caller stop-string).
    Halted,
}

/// Prefill batch size for work that must be able to get out of the way. Small
/// enough that a cancel is honoured in about a second on a slow CPU, which is
/// the whole point; the extra decode calls cost background work a little speed
/// and cost the user nothing.
const INTERRUPTIBLE_PREFILL_CHUNK: usize = 128;

pub fn generate_streaming<F>(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    max_tokens: u32,
    n_ctx: u32,
    artifact_grammar: Option<&str>,
    on_token: F,
) -> Result<StreamStop>
where
    F: FnMut(String) -> bool, // return false to stop early
{
    generate_streaming_interruptible(
        backend,
        model,
        prompt,
        max_tokens,
        n_ctx,
        artifact_grammar,
        None,
        on_token,
    )
}

/// As `generate_streaming`, but `keep_going` is polled DURING PREFILL as well.
///
/// `on_token` can already stop a run — but it only fires once tokens are coming
/// out, and prefill produces none. Background memory capture builds the largest
/// prompt in the app (a dozen messages plus up to 48 existing memories) and
/// holds the model lock for the whole of it, so a user sending a message sat
/// waiting on that lock for the better part of a minute with the UI still
/// showing "Reading memory". It was cancellable in principle and uncancellable
/// in practice, because it never got as far as its first token.
pub fn generate_streaming_interruptible<F>(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    max_tokens: u32,
    n_ctx: u32,
    artifact_grammar: Option<&str>,
    keep_going: Option<&dyn Fn() -> bool>,
    on_token: F,
) -> Result<StreamStop>
where
    F: FnMut(String) -> bool, // return false to stop early
{
    let stops = keep_going.map(|check| (check, INTERRUPTIBLE_PREFILL_CHUNK));
    generate_with_stops(backend, model, prompt, None, max_tokens, n_ctx, artifact_grammar, stops, None, false, on_token)
}

/// The chat's own generation: Stop is honoured while the prompt is still
/// being read, not only once words come out. Read in one 2,048-token batch,
/// a long prompt on a slow engine could not be stopped: Qwen 9B with 1 GB
/// free read for 26 s after Stop, holding up the next message (Hector,
/// 2026-10-17). 512 is llama.cpp's own unit of work (n_ubatch), so the bigger
/// batch was split into these pieces anyway: stopping costs no speed.
/// Measured on the laptop, E2B, 2,000 tokens (examples/probe_prefill_chunks):
/// processor 222 tok/s in 2,048-token batches and 225 in 512s; card 375 and
/// 376. Smaller costs real speed (128: 165 and 258), so 512 it is: Stop lands
/// within 2.3 s on the processor and 1.4 s on the card, from 9.2 and 5.5.
/// Optimal stop-checkable prefill chunk for foreground chat and coding agents:
/// matches the context's physical micro-batch (`n_ubatch`) so 12-48 GB discrete
/// GPUs and `-cmoe` MoE models never get chopped down to 512-token batches
/// (which would leave Tensor Cores under-filled and multiply PCIe expert sweeps
/// by up to 4x), while laptops / CPUs / 4-10 GB GPUs stay at 512 tokens so Stop
/// remains responsive.
fn foreground_prefill_chunk(
    window: u32,
    dedicated_vram_gb: u64,
    on_cpu: bool,
    moe_cache_active: bool,
    read_step_override: Option<u32>,
) -> usize {
    const MIN_CHAT_PREFILL_CHUNK: usize = 512;
    let (n_batch, default_ubatch) = if moe_cache_active {
        (window.min(4096), window.min(2048))
    } else {
        preferred_batch_sizes(window, dedicated_vram_gb, on_cpu)
    };
    let ubatch = read_step_override
        .map_or(default_ubatch, |u| u.min(n_batch))
        .min(window) as usize;
    ubatch.max(MIN_CHAT_PREFILL_CHUNK).min(window as usize)
}

/// Whether `static_agent_prefix_at` still adds enough uncached tokens over an
/// already-reused prefix to justify writing another `agent_*.bin` file to SSD.
/// Once an invariant coding-agent prefix already covers >= 90% (or leaves fewer
/// than `MIN_AGENT_PREFIX_TOKENS` new tokens, e.g. a 30-60 token dynamic git /
/// timestamp tail), writing a new per-tail snapshot on every session wastes
/// 150-400 ms of synchronous SSD I/O and churns the 1 GiB disk cache.
fn should_save_static_agent_prefix(static_at: usize, reused: usize) -> bool {
    if static_at <= reused {
        return false;
    }
    if reused < MIN_AGENT_PREFIX_TOKENS {
        return true;
    }
    let extra = static_at - reused;
    extra >= MIN_AGENT_PREFIX_TOKENS && reused.saturating_mul(10) < static_at.saturating_mul(9)
}

/// Skip writing `chat_s*.bin` immediately after `save_disk_agent_prefix` when the
/// turn only added a short tail (`< MIN_PREFIX_REUSE` tokens) beyond the agent
/// prefix we just persisted — avoids a redundant 33-150 MB synchronous SSD write
/// on Turn 1 of a coding-agent session.
fn should_skip_redundant_disk_chat(
    saved_agent_prefix_len: Option<usize>,
    total_read_tokens: usize,
) -> bool {
    saved_agent_prefix_len
        .is_some_and(|saved| total_read_tokens.saturating_sub(saved) < MIN_PREFIX_REUSE)
}

pub fn generate_streaming_stoppable<F>(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    max_tokens: u32,
    n_ctx: u32,
    artifact_grammar: Option<&str>,
    keep_going: &dyn Fn() -> bool,
    on_token: F,
) -> Result<StreamStop>
where
    F: FnMut(String) -> bool,
{
    generate_with_stops(backend, model, prompt, None, max_tokens, n_ctx, artifact_grammar, Some((keep_going, chat_prefill_chunk(n_ctx))), None, true, on_token)
}

/// How much of a message is read before Stop is looked at: tracks the active
/// context's `n_ubatch` (512 on laptops/4-10 GB dense, 1024 on 12-16 GB,
/// 2048 on 20-48 GB GPUs and `-cmoe` MoEs) so large GPUs saturate Tensor Cores
/// and MoE caches avoid 4x redundant PCIe sweeps.
fn chat_prefill_chunk(window: u32) -> usize {
    let on_cpu = is_processor_only_context();
    let integrated = graphics_is_integrated();
    let dedicated_vram_gb = if integrated {
        0
    } else {
        crate::hardware::detect().gpu_vram_gb
    };
    let moe_cache_active = moe_cache_bytes_for(
        std::env::var("GREENCUBE_MOE_CACHE_MIB").ok().as_deref(),
        crate::runtime::auto_moe_cache_mib(),
        crate::runtime::experts_run_from_memory(),
        on_cpu,
        integrated,
        crate::runtime::fit_margin_mib(),
    ) > 0;
    foreground_prefill_chunk(
        window,
        dedicated_vram_gb,
        on_cpu,
        moe_cache_active,
        crate::engine_tuning::read_step(),
    )
}

/// Sampling a client asked for; what it leaves out comes from the engine's own profile.
#[derive(Debug, Clone, Copy, Default)]
pub struct ClientSampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
}

/// The grammar a model's own template asks for, so its tool calls come out well formed.
/// Lazy: it only holds once one of the triggers appears, plain words before that are free.
#[derive(Debug, Clone, Default)]
pub struct ClientGrammar {
    pub grammar: String,
    pub lazy: bool,
    pub trigger_patterns: Vec<String>,
    pub trigger_tokens: Vec<LlamaToken>,
    /// The start of the reply that the prompt already holds ("<|start|>assistant"). A grammar that is not lazy covers
    /// the reply from there, so it has to read this first.
    pub opening: String,
}

/// One turn asked by another app over the local server (a coding agent): the
/// prompt is already rendered with the model's template, the reply goes back raw.
#[derive(Debug, Clone, Default)]
pub struct ClientTurn {
    pub sampling: ClientSampling,
    pub grammar: Option<ClientGrammar>,
}

/// A client's turn on the same engine path as the chat: the conversation kept
/// in memory between turns, the helper model writing ahead, the hardware rules.
/// Stop is honoured while the prompt is read, as in the chat.
#[allow(clippy::too_many_arguments)]
pub fn generate_for_client<F>(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    max_tokens: u32,
    n_ctx: u32,
    turn: &ClientTurn,
    keep_going: &dyn Fn() -> bool,
    on_token: F,
) -> Result<StreamStop>
where
    F: FnMut(String) -> bool,
{
    generate_for_client_tokenized(backend, model, prompt, None, max_tokens, n_ctx, turn, keep_going, on_token)
}

/// Variant of `generate_for_client` that accepts already-tokenized prompt tokens
/// so coding-agent turns never tokenize a 10K-32K prompt twice.
#[allow(clippy::too_many_arguments)]
pub fn generate_for_client_tokenized<F>(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    pretokenized: Option<Vec<LlamaToken>>,
    max_tokens: u32,
    n_ctx: u32,
    turn: &ClientTurn,
    keep_going: &dyn Fn() -> bool,
    on_token: F,
) -> Result<StreamStop>
where
    F: FnMut(String) -> bool,
{
    generate_with_stops(backend, model, prompt, pretokenized, max_tokens, n_ctx, None, Some((keep_going, chat_prefill_chunk(n_ctx))), Some(turn), true, on_token)
}

/// Gemma 4 thinks in a channel of its own, `<|channel>thought\n ... <channel|>`, and so does gpt-oss, which names every
/// part of a reply: `<|channel|>analysis<|message|> ... <|end|><|start|>assistant<|channel|>final<|message|>`, then the
/// answer. The rest of the app knows one form,
/// `<think> ... </think>`: the chat folds it away, and a reply that is only thinking is asked again. The channel's tags
/// are single tokens, so they are put in that form here, where every engine's words pass. Until 14 Dec the chat looked
/// for tags Gemma does not write, and its thinking was shown as the answer. An empty channel leaves nothing.
/// Muse Glimmer addresses its messages instead: ` to=self<|message|> ... <|eom|><|start|>assistant to=user<|message|>`,
/// then the answer. Its prompt ends before the first address, so a reply may start inside one (`at_start`).
#[derive(PartialEq)]
enum ThoughtChannel {
    Closed,
    /// The channel's name so far, never shown. Also what stands between two channels.
    Named(String),
    /// Nothing thought yet.
    Empty,
    Open,
}

impl ThoughtChannel {
    /// Where a reply to this prompt starts: in the text, or in the name of a message the prompt left open.
    fn at_start(prompt: &str) -> Self {
        if prompt.ends_with("<|start|>assistant") {
            ThoughtChannel::Named(String::new())
        } else {
            ThoughtChannel::Closed
        }
    }

    /// Whether a message with this name or address is for the person. One with neither is.
    fn is_answer(name: &str) -> bool {
        let name = name.trim_start().trim_start_matches("<|start|>").trim_start_matches("assistant").trim();
        name.is_empty() || name.starts_with("final") || (name.starts_with("to=") && name != "to=self")
    }

    fn in_think_tags(&mut self, piece: String) -> String {
        match (piece.as_str(), &*self) {
            ("<|channel>" | "<|channel|>", _) => {
                *self = ThoughtChannel::Named(String::new());
                String::new()
            }
            ("<|message|>", ThoughtChannel::Named(name)) => {
                *self = if Self::is_answer(name) { ThoughtChannel::Closed } else { ThoughtChannel::Empty };
                String::new()
            }
            ("<|end|>" | "<|eom|>", ThoughtChannel::Open | ThoughtChannel::Empty) => {
                let close = if *self == ThoughtChannel::Open { "\n</think>\n\n" } else { "" };
                *self = ThoughtChannel::Named(String::new());
                close.to_string()
            }
            // One message for the person is over and another follows.
            ("<|eom|>", ThoughtChannel::Closed) => {
                *self = ThoughtChannel::Named(String::new());
                "\n\n".to_string()
            }
            ("<channel|>", state) => {
                let close = if *state == ThoughtChannel::Open { "\n</think>\n\n" } else { "" };
                *self = ThoughtChannel::Closed;
                close.to_string()
            }
            (_, ThoughtChannel::Named(name)) => match piece.split_once('\n') {
                Some((_, rest)) => {
                    *self = ThoughtChannel::Empty;
                    self.in_think_tags(rest.to_string())
                }
                None => {
                    *self = ThoughtChannel::Named(format!("{name}{piece}"));
                    String::new()
                }
            },
            (_, ThoughtChannel::Empty) if piece.trim().is_empty() => String::new(),
            (_, ThoughtChannel::Empty) => {
                *self = ThoughtChannel::Open;
                format!("<think>\n{piece}")
            }
            _ => piece,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_with_stops<F>(
    backend: &LlamaBackend,
    model: &LlamaModel,
    prompt: &str,
    pretokenized: Option<Vec<LlamaToken>>,
    max_tokens: u32,
    n_ctx: u32,
    artifact_grammar: Option<&str>,
    stops: Option<(&dyn Fn() -> bool, usize)>,
    client: Option<&ClientTurn>,
    in_chat: bool,
    mut on_token: F,
) -> Result<StreamStop>
where
    F: FnMut(String) -> bool, // return false to stop early
{
    // A client reads the reply with the template's own reader, which knows the
    // engine's thinking marks: it gets the words exactly as written.
    let raw = client.is_some();
    let mut thought = ThoughtChannel::at_start(prompt);
    let mut trial = crate::engine_tuning::trial();
    let mut on_token = move |piece: String| {
        if let Some(trial) = trial.take() {
            trial.passed();
        }
        if raw { on_token(piece) } else { on_token(thought.in_think_tags(piece)) }
    };
    let keep_going = stops.map(|(check, _)| check);
    // Every generation in the app funnels through here, which makes this the
    // one honest place to say "the engine is in use". The startup measurement
    // waits for quiet before it starts, so it never competes with somebody's
    // question for the same processor.
    let _busy = crate::benchmark::EngineBusy::start();

    let tokens = match pretokenized {
        Some(toks) => toks,
        None => model
            .str_to_token(prompt, AddBos::Always)
            .context("Failed to tokenize prompt")?,
    };

    let model_key = model.identity_key();
    let want_qkv = should_use_quantized_kv(model);
    let want_cpu = is_processor_only_context();
    let want_window = if want_qkv {
        build_ctx_params_inner(n_ctx, true, false).1
    } else {
        build_ctx_params_inner(n_ctx.min(f16_window_cap()), false, false).1
    };
    // Only main chat windows (>= 4096 tokens) own the persistent ResidentContext.
    // Short helper calls (e.g. 1024-token title generation or memory extraction)
    // must use a small temporary context without evicting the live chat KV cache!
    let mut use_resident = resident_context_enabled() && want_window >= 4096;
    let model_sig = (model.size(), model.n_vocab());
    let has_external_mtp = use_resident
        && mtp_enabled()
        && mtp_draft_slot()
            .lock()
            .ok()
            .is_some_and(|s| s.as_ref().is_some_and(|d| d.target_model_sig == model_sig));
    let has_builtin_mtp = use_resident
        && !has_external_mtp
        && mtp_enabled()
        && model.n_layer_nextn() > 0
        && (want_cpu || crate::runtime::gpu_mtp_allowed());
    let has_matching_mtp = has_external_mtp || has_builtin_mtp;

    // When a coding agent or chat already has a long warmed ResidentContext and
    // fires a short unrelated background call (e.g. title or summary generation)
    // through the same full-window endpoint, serve the side call in a small
    // temporary context so the long conversation's KV cache is not wiped.
    let mut is_side_call = false;
    let mut side_ctx_result = None;
    if use_resident {
        let should_keep_resident = resident_context()
            .lock()
            .ok()
            .is_some_and(|slot| {
                slot.as_ref().is_some_and(|r| {
                    resident_context_matches(
                        r.model_key,
                        r.n_ctx,
                        r.requested_n_ctx,
                        r.requested_qkv,
                        r.processor_only,
                        r.mtp_active,
                        model_key,
                        want_window,
                        want_qkv,
                        want_cpu,
                        has_matching_mtp,
                    ) && should_preserve_resident_for_side_call(&r.live_tokens, &tokens, max_tokens)
                })
            });
        if should_keep_resident {
            let side_window = ephemeral_side_window(tokens.len(), max_tokens);
            let static_model: &'static LlamaModel = unsafe { &*(model as *const LlamaModel) };
            match new_context_with_fallback_ex(backend, static_model, side_window) {
                Ok(created) => {
                    log::info!(
                        "Serving short unrelated request ({} prompt tokens) in ephemeral {} context; keeping resident KV cache warm",
                        tokens.len(),
                        created.1
                    );
                    side_ctx_result = Some(created);
                    use_resident = false;
                    is_side_call = true;
                }
                Err(e) => {
                    log::debug!("Ephemeral side context unavailable ({e}); falling back to resident context");
                }
            }
        }
    }

    // Reuse the resident context directly when model, window, KV mode, MTP state and
    // processor-only flag match — avoids per-turn Vulkan/RAM buffer teardown
    // and avoids SeqState memcpy when the live KV cache already holds the prefix.
    let reused_resident = if use_resident {
        resident_context()
            .lock()
            .ok()
            .and_then(|mut slot| {
                let matches = slot.as_ref().is_some_and(|r| {
                    resident_context_matches(
                        r.model_key,
                        r.n_ctx,
                        r.requested_n_ctx,
                        r.requested_qkv,
                        r.processor_only,
                        r.mtp_active,
                        model_key,
                        want_window,
                        want_qkv,
                        want_cpu,
                        has_matching_mtp,
                    )
                });
                if matches { slot.take() } else { *slot = None; None }
            })
    } else {
        None
    };

    let mut way_points: Vec<WayPoint> = Vec::new();
    let (mut handle, ctx_window, actual_qkv, live_tokens_opt) = if let Some((ctx, w, actual_qkv)) = side_ctx_result {
        (ResidentHandle::Plain(ctx), w, actual_qkv, None)
    } else {
        match reused_resident {
            Some(res) => {
                way_points = res.way_points;
                (res.handle, res.n_ctx, res.quantized_kv, Some(res.live_tokens))
            }
            None => {
                // SAFETY: when `use_resident` is true, LoadedModel::drop and
                // clear_mtp_draft_model() + forget_prefix_cache() always drop
                // RESIDENT_CONTEXT before `model` or any companion MTP draft model
                // is freed; when false, `handle` is dropped before this function returns.
                let static_model: &'static LlamaModel = unsafe { &*(model as *const LlamaModel) };
                let draft_info: Option<(*const LlamaModel, bool, llama_cpp_2::speculative::SpeculativeKind)> =
                    if has_matching_mtp && use_resident {
                        mtp_draft_slot()
                            .lock()
                            .ok()
                            .and_then(|s| {
                                s.as_ref()
                                    .filter(|d| d.target_model_sig == model_sig)
                                    .map(|d| ((&*d.draft_model) as *const LlamaModel, d.on_gpu, d.kind))
                            })
                            .or_else(|| {
                                has_builtin_mtp.then_some((
                                    static_model as *const LlamaModel,
                                    !want_cpu,
                                    llama_cpp_2::speculative::SpeculativeKind::Mtp,
                                ))
                            })
                    } else {
                        None
                    };
                // Shared-KV MTP (e.g. Gemma 4 E2B/E4B/12B/26B) supports zero-copy coupled-sequence
                // speculative tree verification when allocated with `kv_unified = true`.
                // Allocate only the hardware's real leaf cap (2 on iGPU/CPU/MoE, 4 on discrete dense GPU)
                // so SWA KV cache stays tight on 16 GB laptops.
                let tree_is_cuda =
                    crate::engine_backends::gpu_engine() == Some(crate::engine_backends::GpuEngine::Cuda);
                let tree_is_integrated = !want_cpu && !tree_is_cuda && graphics_is_integrated();
                let tree_seq_cap = if model_is_moe(model) || tree_is_integrated || want_cpu {
                    2
                } else {
                    crate::speculative_tree::SPEC_TREE_MAX_LEAVES
                };
                let want_tree_seqs = draft_info.and_then(|(_, _, kind)| {
                    (crate::speculative_tree::spec_tree_enabled()
                        && kind.needs_mtp_context()
                        && !draft_has_own_kv(kind, model.n_layer_nextn())
                        && can_rewind(model))
                    .then_some(tree_seq_cap)
                });
                let (ctx, mut w, mut actual_qkv) =
                    new_context_with_fallback_seqs(backend, static_model, n_ctx, want_tree_seqs)?;
                let handle = if let Some((ptr, draft_on_gpu, draft_kind)) = draft_info {
                    let static_draft: &'static LlamaModel = unsafe { &*ptr };
                    let target_ctx_len = ctx.n_ctx();
                    // Only the ceiling, the same for every computer: `DraftDepth`
                    // finds the best depth below it while writing (block drafters
                    // run their full trained block in one parallel pass).
                    let base_n_max = crate::engine_tuning::helper_depth()
                        .filter(|n| (1..=DEEPEST_DRAFT).contains(n))
                        .unwrap_or(DEEPEST_DRAFT);
                    let n_max = effective_speculative_n_max(base_n_max, crate::runtime::auto_moe_cache_mib());
                    let (draft_params, _) = build_ctx_params_inner(target_ctx_len, actual_qkv, false);
                    let full_prefill_batch =
                        draft_kind.needs_mtp_context() && model.n_layer_nextn() > 0;
                    let mut draft_params = helper_params_for_kind(
                        draft_params,
                        target_ctx_len,
                        draft_on_gpu,
                        draft_kind,
                        n_max,
                        full_prefill_batch,
                    );
                    if let Some(seqs) = want_tree_seqs {
                        draft_params = draft_params.with_kv_unified(true).with_n_seq_max(seqs);
                    }
                    // Pass `ctx_other = &ctx` for every speculative kind (matching llama.cpp's
                    // `common_speculative_init_result`): DFlash, DFlash2, EAGLE-3, and Gemma 4 MTP
                    // all read target layer state or shared tensors from `ctx_other`.
                    match static_draft.new_context_with_ctx_other(backend, draft_params, &ctx) {
                        Ok(draft_ctx) => {
                            let mtp_params = llama_cpp_2::speculative::MtpSpeculativeParams {
                                n_max,
                                n_min: 0,
                                p_min: 0.0,
                            };
                            match llama_cpp_2::speculative::MtpSpeculative::new_with_kind(ctx, draft_ctx, draft_kind, mtp_params) {
                                Ok(mtp) => {
                                    log::info!(
                                        "Speculative context initialized (kind={}, n_max={n_max}, window={w}, tree_seqs={})",
                                        draft_kind.label(),
                                        want_tree_seqs.unwrap_or(1),
                                    );
                                    ResidentHandle::Mtp(mtp)
                                }
                                Err(e) => {
                                    log::warn!("Speculative init failed (kind={}, err={e}); using plain decode", draft_kind.label());
                                    let (fallback_ctx, fb_w, fb_qkv) =
                                        new_context_with_fallback_ex(backend, static_model, w)?;
                                    w = fb_w;
                                    actual_qkv = fb_qkv;
                                    ResidentHandle::Plain(fallback_ctx)
                                }
                            }
                        }
                        Err(e) => {
                            log::warn!("MTP draft context init failed ({e}); using plain decode");
                            ResidentHandle::Plain(ctx)
                        }
                    }
                } else {
                    ResidentHandle::Plain(ctx)
                };
                (handle, w, actual_qkv, None)
            }
        }
    };

    let n_prompt = tokens.len() as i32;

    // Guard against the EFFECTIVE (RAM-clamped) window, not the requested n_ctx —
    // otherwise a prompt that fits the request but not the clamped window slips
    // past here and crashes llama.cpp during decode. Clean error instead of crash.
    if tokens.len() >= ctx_window as usize {
        if use_resident {
            let mtp_active = matches!(handle, ResidentHandle::Mtp(_));
            if let Ok(mut slot) = resident_context().lock() {
                *slot = Some(ResidentContext {
                    handle,
                    model_key,
                    n_ctx: ctx_window,
                    requested_n_ctx: want_window,
                    quantized_kv: actual_qkv,
                    requested_qkv: want_qkv,
                    processor_only: want_cpu,
                    mtp_active,
                    live_tokens: live_tokens_opt.unwrap_or_default(),
                    way_points,
                });
            }
        }
        return Err(anyhow::anyhow!(
            "Prompt is too long ({} tokens) for this model's context window ({} tokens). \
             The attached file or conversation history is too large — try a shorter message, \
             a smaller file, or start a new conversation.",
            tokens.len(),
            ctx_window
        ));
    }

    // Cap output tokens so prompt + output never overflows the context window.
    let available_output = (ctx_window as usize).saturating_sub(tokens.len());
    let max_tokens = max_tokens.min(available_output as u32);

    let prefill_chunk = match stops {
        Some((_, chunk)) => chunk.min(ctx_window as usize),
        None => ctx_window.min(2048) as usize,
    };
    let n_tokens = tokens.len();

    // Try live in-place KV reuse on the resident context first (0 ms memcpy!),
    // then fall back to PREFIX_CACHE / CHECKPOINT snapshots.
    let mut reused = 0usize;
    let mut reused_from_live = false;
    let swa = sliding_window(model);
    let use_way_points = should_use_way_points(use_resident, can_rewind(model), swa);
    if let Some(live_tokens) = live_tokens_opt.as_ref() {
        let raw_candidate = reusable_prefix_len(live_tokens, &tokens, can_rewind(model));
        let live_pos_min = handle.target_ctx().kv_cache_seq_pos_min(0);
        let live_pos_max = handle.target_ctx().kv_cache_seq_pos_max(0);
        // On sliding-window models, live truncation only works when the window
        // before `raw_candidate` is still intact; otherwise prefer a lightweight
        // `PARTIAL_ONLY` way point captured before the previous reply moved it.
        let candidate = if raw_candidate > 0
            && prefix_intact(live_pos_min, live_pos_max, raw_candidate, swa, can_rewind(model))
        {
            raw_candidate
        } else {
            0
        };
        let shared = common_prefix_len(live_tokens, &tokens).min(n_tokens.saturating_sub(1));
        way_points.retain(|point| point.at <= shared);
        let places: Vec<usize> = way_points.iter().map(|point| point.at).collect();
        let saved_elsewhere = checkpoint_covers(model_key, ctx_window, &tokens);
        let way_point = way_point_to_use(&places, shared, candidate).filter(|&at| at >= saved_elsewhere);
        if let Some(at) = way_point {
            if return_to_way_point(handle.target_ctx_mut(), &way_points, at, swa, can_rewind(model)) {
                reused = at;
                reused_from_live = true;
            } else {
                log::warn!("Could not go back to a way point; reading it again");
                handle.target_ctx_mut().clear_kv_cache();
            }
        } else if candidate > 0 {
            if handle.target_ctx_mut().clear_kv_cache_seq(Some(0), Some(candidate as u32), None).is_ok() {
                let pos_min = handle.target_ctx().kv_cache_seq_pos_min(0);
                let pos_max = handle.target_ctx().kv_cache_seq_pos_max(0);
                if prefix_intact(pos_min, pos_max, candidate, swa, can_rewind(model)) {
                    reused = candidate;
                    reused_from_live = true;
                } else {
                    handle.target_ctx_mut().clear_kv_cache();
                }
            } else {
                handle.target_ctx_mut().clear_kv_cache();
            }
        } else {
            handle.target_ctx_mut().clear_kv_cache();
        }
    }
    if checkpoint_beats_live(reused, checkpoint_covers(model_key, ctx_window, &tokens)) {
        // From a cleared cache, as when nothing live is reusable. Restored over
        // the live cells, Gemma's helper then wrote 2-3x slower with the same
        // drafts accepted (laptop, 21 Dec); without the helper it made no difference.
        handle.target_ctx_mut().clear_kv_cache();
        reused = restore_checkpoint(handle.target_ctx_mut(), model_key, ctx_window, &tokens);
        reused_from_live = false;
    }
    if reused == 0 {
        reused = reuse_prefix(handle.target_ctx_mut(), model, model_key, ctx_window, &tokens);
    }
    let mut checkpoint_at = None;
    if reused == 0 {
        reused = restore_checkpoint(handle.target_ctx_mut(), model_key, ctx_window, &tokens);
    }
    if reused == 0 {
        reused = try_load_disk_chat(handle.target_ctx_mut(), model, actual_qkv, ctx_window, &tokens);
    }
    let static_agent_prefix_at = if use_resident {
        take_static_agent_prefix(&tokens)
    } else {
        None
    };
    if let Some(agent_at) = static_agent_prefix_at {
        if agent_at > reused && disk_agent_prefix_exists(model, actual_qkv, &tokens[..agent_at]) {
            if reused > 0 {
                handle.target_ctx_mut().clear_kv_cache();
                reused = 0;
                reused_from_live = false;
            }
            if try_load_disk_agent_prefix(handle.target_ctx_mut(), model, actual_qkv, &tokens[..agent_at]) {
                reused = agent_at;
            }
        }
    }
    // Self-discovering invariant coding-agent prefix cache across ALL architectures:
    // - Exact prefix match (`common_len == saved_len`): loads with ZERO rewind on
    //   Pure-KV, SWA (Gemma 4), AND hybrid/recurrent (Qwen 3.5 / Qwen 4 / LFM 2.5).
    // - Dynamic-tail partial match (`common_len < saved_len`):
    //   * Pure-KV (non-SWA, rewindable) restores `common_len` immediately via LCP.
    //   * SWA / hybrid discovers the exact invariant boundary `common_len` and saves
    //     a clean checkpoint right before the dynamic tail during this turn's prefill,
    //     so every future session hits 95-99% KV from SSD in ~40-90 ms!
    let mut discovered_invariant_at: Option<usize> = None;
    if use_resident {
        if let Some(agent_match) =
            find_best_disk_agent_prefix_match(model, actual_qkv, ctx_window, &tokens)
        {
            match plan_agent_disk_match(
                agent_match.common_len,
                agent_match.saved_len,
                reused,
                can_rewind(model),
                sliding_window(model).is_some(),
            ) {
                AgentPrefixPlan::LoadExact => {
                    if reused > 0 {
                        handle.target_ctx_mut().clear_kv_cache();
                        reused = 0;
                        reused_from_live = false;
                    }
                    if try_load_disk_agent_prefix_exact_path(
                        handle.target_ctx_mut(),
                        model,
                        &agent_match.bin_path,
                        &agent_match.tok_path,
                        &tokens[..agent_match.saved_len],
                    ) {
                        reused = agent_match.saved_len;
                    }
                }
                AgentPrefixPlan::LoadLcp => {
                    if reused > 0 {
                        handle.target_ctx_mut().clear_kv_cache();
                        reused = 0;
                        reused_from_live = false;
                    }
                    let loaded = try_load_disk_agent_prefix_lcp(
                        handle.target_ctx_mut(),
                        model,
                        ctx_window,
                        &tokens,
                        &agent_match.bin_path,
                        &agent_match.tok_path,
                    );
                    if loaded > 0 {
                        reused = loaded;
                    }
                }
                AgentPrefixPlan::DiscoverInvariant { invariant_len } => {
                    if invariant_len > reused
                        && !disk_agent_prefix_exists(model, actual_qkv, &tokens[..invariant_len])
                    {
                        log::info!(
                            "Discovered invariant coding-agent prefix boundary at {invariant_len} tokens (trimmed {}-token dynamic tail)",
                            agent_match.saved_len.saturating_sub(invariant_len)
                        );
                        discovered_invariant_at = Some(invariant_len);
                    }
                }
                AgentPrefixPlan::None => {}
            }
        }
    }
    let save_agent_prefix_at = discovered_invariant_at.or_else(|| {
        static_agent_prefix_at.filter(|&at| {
            should_save_static_agent_prefix(at, reused)
                && !disk_agent_prefix_exists(model, actual_qkv, &tokens[..at])
        })
    });
    let mut saved_agent_prefix_len: Option<usize> = None;
    if !can_rewind(model) || sliding_window(model).is_some() {
        checkpoint_at = live_tokens_opt
            .as_deref()
            .and_then(|prev| checkpoint_split(prev, &tokens, reused))
            .or_else(|| {
                prefix_cache()
                    .lock()
                    .ok()
                    .and_then(|cache| {
                        cache
                            .as_ref()
                            .filter(|cached| cached.model_key == model_key && cached.n_ctx == ctx_window)
                            .and_then(|cached| checkpoint_split(&cached.tokens, &tokens, reused))
                    })
            });
        // Better still, where the NEXT prompt will part (see `NEXT_PARTING`).
        if let Some(at) = take_next_parting(model, &tokens).filter(|&at| at > reused) {
            checkpoint_at = Some(at);
        }
    }
    // Keep draft KV caches (DFlash, EAGLE-3, Simple, and built-in NextN MTP) aligned
    // with `target_ctx` across multi-turn resident reuse so new feature injections never
    // collide with old positions. Gemma 4 MTP shares `target_ctx`'s KV and needs no trim.
    if let Some(mtp) = handle.mtp_mut() {
        if draft_has_own_kv(mtp.kind(), model.n_layer_nextn()) {
            if reused_from_live && reused > 0 {
                if mtp
                    .draft_context_mut()
                    .clear_kv_cache_seq(Some(0), Some(reused as u32), None)
                    .is_err()
                {
                    mtp.draft_context_mut().clear_kv_cache();
                }
            } else {
                mtp.draft_context_mut().clear_kv_cache();
            }
        }
    }

    // A state restored from elsewhere holds only its own start of the prompt.
    way_points.retain(|point| point.at <= reused);
    LAST_TOKENS_READ.store(n_tokens - reused, std::sync::atomic::Ordering::Relaxed);
    if reused > 0 {
        log::info!(
            "Reused {reused} of {n_tokens} prompt tokens already read; reading {} more",
            n_tokens - reused
        );
    }
    let near_end = (use_way_points && n_tokens - reused >= LONG_READ).then(|| n_tokens - MIN_PREFIX_REUSE);
    let mut pos = reused;
    while pos < n_tokens {
        if let Some(check) = keep_going {
            if !check() {
                // Keep everything read so far in ResidentContext so cancelling
                // mid-prefill (e.g. pressing Esc in a coding agent) never throws
                // away thousands of already-decoded KV tokens on the next turn.
                if use_resident {
                    let mtp_active = matches!(handle, ResidentHandle::Mtp(_));
                    if let Ok(mut slot) = resident_context().lock() {
                        *slot = Some(ResidentContext {
                            handle,
                            model_key,
                            n_ctx: ctx_window,
                            requested_n_ctx: want_window,
                            quantized_kv: actual_qkv,
                            requested_qkv: want_qkv,
                            processor_only: want_cpu,
                            mtp_active,
                            live_tokens: tokens[..pos].to_vec(),
                            way_points,
                        });
                    }
                }
                return Ok(StreamStop::Halted);
            }
        }
        let end = (pos + prefill_chunk).min(n_tokens);
        // Stop the batch exactly at the checkpoint or static agent prefix boundary, so the state there can be kept.
        let end = [checkpoint_at, near_end, save_agent_prefix_at].into_iter().flatten().filter(|&at| pos < at && at < end).min().unwrap_or(end);
        let last_point = way_points.last().map_or(0, |point| point.at);
        let keep_point = use_way_points
            && end < n_tokens
            && end >= MIN_PREFIX_REUSE
            && (checkpoint_at == Some(end) || near_end == Some(end) || end >= last_point + WAY_POINT_EVERY);
        let mut batch = LlamaBatch::new(end - pos, 1);
        for (i, &token) in tokens[pos..end].iter().enumerate() {
            let actual_pos = pos + i;
            // Request logits at the final prompt token AND any intermediate
            // checkpoint / agent-prefix boundary so Gemma 4 never skips upper layers on snapshot.
            let is_last = actual_pos == n_tokens - 1
                || checkpoint_at == Some(actual_pos + 1)
                || save_agent_prefix_at == Some(actual_pos + 1);
            batch
                .add(token, actual_pos as i32, &[0], is_last)
                .context("Failed to add token to batch")?;
        }
        if let Err(error) = handle.target_ctx_mut().decode(&mut batch) {
            // Say WHICH failure it was. "Failed to run prefill batch" on its own
            // sent a real user round in circles (2026-09-20): the cause —
            // the engine having no room left for this batch — never reached
            // the screen or the log.
            //
            // And forget what was remembered. The saved reading state is the
            // only thing that survives between messages, so a poisoned one
            // meant every following message failed the same way until the app
            // was restarted, which is exactly what that user saw.
            return Err(pass_failed("prefill batch", error));
        }
        if let Some(mtp) = handle.mtp_mut() {
            let _ = mtp.process(&batch);
        }
        if save_agent_prefix_at == Some(end) {
            save_disk_agent_prefix(handle.target_ctx(), model, actual_qkv, &tokens[..end]);
            saved_agent_prefix_len = Some(end);
        }
        if checkpoint_at == Some(end) {
            remember_checkpoint(handle.target_ctx(), model_key, ctx_window, tokens[..end].to_vec());
        }
        if keep_point {
            keep_way_point(handle.target_ctx(), &mut way_points, end);
        }
        pos = end;
    }

    let mut sampler = build_sampler(model, artifact_grammar, prompt, client, in_chat);
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut n_cur = n_prompt;
    let mut produced = String::new();
    // Exactly what the context has read, so the next message can pick up from
    // it. Only tokens actually decoded belong here — a sampled token that ends
    // the reply is never fed back in, and claiming it was would put the cache
    // one token out of step with the model's real memory.
    let mut read_tokens = tokens.clone();
    const STOP_MARKERS: &[&str] = &["<|eot_id|>", "<|im_end|>"];

    let pld_on = prompt_lookup_enabled() && can_undo_guesses(can_rewind(model), handle.target_ctx().n_rs_seq());
    let pld2_on = pld_on && crate::pld_corpus::pld2_enabled();
    let mut pld_index = pld_on.then(|| PromptLookupIndex::new(read_tokens.len()));
    let mut pld3_index = pld2_on.then(|| crate::pld_corpus::Turn3GramIndex::new(read_tokens.len()));
    let mut session_corpus = pld2_on.then(|| {
        SESSION_PLD_CORPUS
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .filter(|c| c.model_key() == model_key)
            .unwrap_or_else(|| crate::pld_corpus::SessionCorpus::new(model_key))
    });
    let is_cuda =
        crate::engine_backends::gpu_engine() == Some(crate::engine_backends::GpuEngine::Cuda);
    let has_tree_ctx = matches!(
        &handle,
        ResidentHandle::Mtp(mtp)
            if crate::speculative_tree::spec_tree_enabled()
                && !mtp.kind().is_block_drafter()
                && mtp.kind().needs_mtp_context()
                && !draft_has_own_kv(mtp.kind(), model.n_layer_nextn())
                && can_rewind(model)
                && mtp.target_context().n_seq_max() > 1
    );
    let want_gpu_sampler = !has_tree_ctx
        && should_attach_gpu_sampler(
            gpu_backend_sampling_enabled(),
            want_cpu,
            sampler.with_grammar.is_some(),
            sampler.has_penalties,
        );
    // Pick the first token from prefill logits BEFORE attaching the backend sampler
    // (prefill ran with no backend sampler attached, so raw logits are ready at idx -1).
    let mut first_token = Some(sampler.pick_ith(handle.target_ctx(), -1));
    if want_gpu_sampler {
        // SAFETY: `sampler` stays alive and unmoved until AFTER the decode closure exits
        // below, where `set_sampler(0, None)` is unconditionally called before returning.
        let attached = unsafe {
            handle
                .target_ctx_mut()
                .set_sampler(0, Some(&mut sampler.plain))
        };
        sampler.backend_attached = attached;
        if attached {
            log::info!("GPU backend transactional sampling attached on target context");
        }
    }

    let decode_result: Result<StreamStop> = (|| -> Result<StreamStop> {
    let stop_reason = if handle.mtp_mut().is_some() {
        let mtp = handle.mtp_mut().expect("checked above");
        let _ = mtp.begin(&tokens);
        let mut next_token = first_token.take().expect("picked above");
        let raw_deepest = mtp.n_max();
        let n_rs_seq = mtp.target_context().n_rs_seq();
        let step_back_cap = if can_rewind(model) {
            raw_deepest
        } else {
            n_rs_seq as usize
        };
        let deepest = raw_deepest.min(step_back_cap);
        let pld_max = prompt_lookup_max_draft(can_rewind(model), n_rs_seq);
        let is_block_drafter = mtp.kind().is_block_drafter();
        let is_moe = model_is_moe(model);
        let is_integrated = !want_cpu && !is_cuda && graphics_is_integrated();
        let tree_active = crate::speculative_tree::spec_tree_enabled()
            && !is_block_drafter
            && mtp.kind().needs_mtp_context()
            && !draft_has_own_kv(mtp.kind(), model.n_layer_nextn())
            && can_rewind(model)
            && mtp.target_context().n_seq_max() > 1;
        let verify_max_seqs = if tree_active {
            mtp.target_context().n_seq_max() as usize
        } else {
            1
        };
        let tree_max_nodes = if tree_active { 12 } else { 0 };
        let mut verify_batch =
            LlamaBatch::new(raw_deepest.max(pld_max).max(tree_max_nodes) + 1, verify_max_seqs as i32);
        let mut accepted_batch = LlamaBatch::new(pld_max + 1, 1);
        let mut drafted_total = 0usize;
        let mut accepted_total = 0usize;
        let mut pld_drafted_total = 0usize;
        let mut pld_accepted_total = 0usize;
        let mut tree_steps_total = 0usize;
        let mut tree_branch_saves_total = 0usize;
        // Parallel block drafters (DFlash/DFlash2/DSpark/LiliCorr) use `BlockDraftGate`
        // (OFF vs HALF_BLOCK on MoE/CPU/non-CUDA vs FULL_BLOCK) instead of DraftDepth's
        // sequential 1->2->3 ladder, unless `GREENCUBE_MTP_N_MAX` forces a fixed depth.
        let half_slice = should_use_half_block_dflash(is_moe, want_cpu, is_cuda);
        let fixed_depth = std::env::var_os("GREENCUBE_MTP_N_MAX").is_some();
        let learned = DRAFT_DEPTH.lock().ok().and_then(|mut learned| learned.take());
        let (mut depth, mut copied) = learned
            .filter(|(depth, copied)| depth.deepest() == deepest && copied.deepest() == pld_max)
            .unwrap_or_else(|| (DraftDepth::new(deepest), DraftDepth::copied(pld_max)));
        depth.begin_answer();
        copied.begin_answer();
        let mut block_gate = is_block_drafter.then(|| {
            let mut g = BLOCK_DRAFT_GATE
                .lock()
                .ok()
                .and_then(|mut slot| slot.take())
                .filter(|g| g.deepest() == deepest)
                .unwrap_or_else(|| BlockDraftGate::with_half_slice(deepest, half_slice));
            g.begin_answer();
            g
        });
        let dflash_slice_on = is_block_drafter && crate::dflash_slice::dflash_slice_enabled();
        let dflash_slice_alpha = crate::dflash_slice::dflash_slice_alpha();
        let mut dflash_cost = dflash_slice_on.then(|| {
            DFLASH_COST_MODEL
                .lock()
                .ok()
                .and_then(|mut slot| slot.take())
                .unwrap_or_default()
        });
        let mut dflash_slice_steps = 0usize;
        let mut dflash_slice_raw_total = 0usize;
        let mut dflash_slice_kept_total = 0usize;
        // The first step of an answer can include one-off work of the graphics driver.
        let mut first_step = true;
        // When a block drafter (DFlash) is resting, we skip `mtp.process` completely
        // (eliminating 2-34 ms/tok of hidden draft-model forward passes on every resting
        // token) and mark `ctx_dft` stale so we reset & re-seed it cleanly right before
        // the next probe step or at end of turn.
        let mut draft_kv_stale = false;
        let profile_step = std::env::var("GREENCUBE_PROFILE_STEP")
            .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        let mut prof_draft_us = 0u64;
        let mut prof_target_us = 0u64;
        let mut prof_process_us = 0u64;
        let mut prof_sample_us = 0u64;
        let mut prof_rollback_us = 0u64;
        let mut prof_rest_steps = 0u32;
        let mut prof_active_steps = 0u32;
        let mut prof_pld_steps = 0u32;

        let reason = loop {
            if model.is_eog_token(next_token) {
                break StreamStop::Eos;
            }
            if n_cur >= n_prompt + max_tokens as i32 {
                break StreamStop::Cap;
            }
            let piece = model
                .token_to_piece(next_token, &mut decoder, true, None)
                .context("Failed to decode token to string")?;
            let prev_len = produced.len();
            produced.push_str(&piece);
            if let Some(idx) = STOP_MARKERS.iter().filter_map(|m| produced.find(m)).min() {
                if idx > prev_len {
                    on_token(produced[prev_len..idx].to_string());
                }
                break StreamStop::Eos;
            }
            if !on_token(piece) {
                break StreamStop::Halted;
            }

            let rem_after = (n_prompt + max_tokens as i32 - n_cur - 1)
                .min(ctx_window as i32 - n_cur - 2)
                .max(0) as usize;
            let step_started = std::time::Instant::now();

            // Hybrid Prompt Lookup + MTP / DFlash:
            // - When block drafter is resting or sequential MTP is running: copy on exact
            //   5-gram+ matches whenever Prompt Lookup is faster than neural drafting.
            // - Even while DFlash is active: on a strict 6-8 gram verbatim match yielding
            //   >= 8 tokens (`pld_overrides_active_block`), skip the 12-100 ms neural
            //   DFlash pass in 0.05 ms and verify up to 15 copied tokens in one pass!
            let block_active = block_gate.as_ref().is_some_and(|g| !g.is_resting());
            let resting_min_n = if want_cpu && pld_max > PROMPT_LOOKUP_DRAFT { 6 } else { 5 };
            let mut pld_draft = if rem_after > 0 && !block_active {
                let mut d = pld_index
                    .as_mut()
                    .map(|idx| idx.draft(&read_tokens, next_token, resting_min_n, 6, rem_after.min(pld_max)))
                    .unwrap_or_default();
                if d.is_empty() {
                    if let Some(corpus) = session_corpus.as_ref() {
                        d = corpus.draft_5gram(&read_tokens, next_token, rem_after.min(pld_max));
                    }
                }
                d
            } else if rem_after >= PLD_DFLASH_BYPASS_MIN_LEN && block_active && pld_max >= 12 {
                pld_index
                    .as_mut()
                    .map(|idx| idx.draft(&read_tokens, next_token, 6, 8, rem_after.min(pld_max)))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let pld_fast_bypass = pld_overrides_active_block(block_active, pld_draft.len(), pld_max);
            // A strict 5..6-gram verbatim prompt copy yielding >= 6 tokens costs ~0.05 ms
            // (vs 15-40 ms for sequential neural MTP), so never let a heavily-damped `copied`
            // prior lock it out when MTP speed rises (e.g. Gemma 4 E4B `code_edit` at cols=16).
            let pld_verbatim_mtp_win = !block_active && pld_draft.len() >= 6;
            let using_pld = pld_fast_bypass
                || (!pld_draft.is_empty()
                    && !block_active
                    && (fixed_depth || pld_verbatim_mtp_win || copied.preferred_to(&depth)));
            if using_pld && !fixed_depth && !pld_fast_bypass {
                pld_draft.truncate(copied.next_copied());
            }
            let mut silent_guess = None;
            let mut target_guesses = deepest;
            let mut tree_draft_timed = false;
            let mut dflash_step_draft_ms: Option<f32> = None;
            let t_draft = profile_step.then(std::time::Instant::now);
            let raw_draft = if using_pld {
                pld_draft
            } else if rem_after > 0 {
                let guesses = if fixed_depth {
                    deepest
                } else if let Some(gate) = block_gate.as_mut() {
                    gate.next()
                } else {
                    depth.next()
                };
                target_guesses = guesses;
                if tree_active && guesses >= 2 && rem_after >= 2 {
                    let (max_nodes, max_leaves) = crate::speculative_tree::tree_spec_budget(
                        is_moe,
                        is_integrated,
                        want_cpu,
                        guesses,
                    );
                    let max_nodes = max_nodes.min(tree_max_nodes);
                    let max_leaves = crate::speculative_tree::spec_tree_max_leaves_override()
                        .map_or(max_leaves, |cap| max_leaves.min(cap))
                        .min(verify_max_seqs);
                    if max_leaves > 1 {
                        // Zero-copy bitmask copy in kv_unified so frontier nodes 0..max_leaves-1
                        // share the frozen target prefix without duplicating KV cells.
                        for s in 1..max_leaves as i32 {
                            let _ = mtp.target_context_mut().kv_cache_seq_cp(0, s, None, None);
                        }
                        let tree_nodes = mtp
                            .draft_tree(
                                n_cur,
                                next_token,
                                guesses.min(rem_after),
                                max_nodes,
                                max_leaves,
                                crate::speculative_tree::spec_tree_branch_thresh(),
                                crate::speculative_tree::spec_tree_min_branch_p(),
                            )
                            .unwrap_or_default();
                        tree_draft_timed = true;
                        if let Some(t) = t_draft {
                            prof_draft_us += t.elapsed().as_micros() as u64;
                        }
                        if !tree_nodes.is_empty() {
                            let plan = crate::speculative_tree::TreeVerifyPlan::build(&tree_nodes);
                            let max_tree_depth = tree_nodes
                                .iter()
                                .map(|n| n.depth as usize)
                                .max()
                                .unwrap_or(0);
                            if plan.n_leaves == 1 {
                                // Entropy gate stayed linear (e.g. code/JSON): drop extra seq
                                // bitmasks before decode so target runs exact 1-seq verify.
                                mtp.target_context_mut().llama_kv_cache_seq_keep(0);
                            } else {
                                tree_steps_total += 1;
                                for s in plan.n_leaves..max_leaves {
                                    let _ = mtp
                                        .target_context_mut()
                                        .clear_kv_cache_seq(Some(s as u32), None, None);
                                }
                            }
                            prof_active_steps += 1;
                            let pos0 = n_cur;
                            verify_batch.clear();
                            verify_batch
                                .add(next_token, pos0, &plan.root_seqs, true)
                                .context("Failed to add root to speculative tree verify batch")?;
                            for (i, node) in tree_nodes.iter().enumerate() {
                                verify_batch
                                    .add(node.token, pos0 + node.depth, &plan.node_seqs[i], true)
                                    .context("Failed to add node to speculative tree verify batch")?;
                            }
                            let t_target = profile_step.then(std::time::Instant::now);
                            if let Err(error) = mtp.target_context_mut().decode(&mut verify_batch) {
                                mtp.target_context_mut().llama_kv_cache_seq_keep(0);
                                return Err(pass_failed("MTP tree verify pass", error));
                            }
                            if let Some(t) = t_target {
                                prof_target_us += t.elapsed().as_micros() as u64;
                            }
                            read_tokens.push(next_token);
                            n_cur += 1;

                            let t_samp = profile_step.then(std::time::Instant::now);
                            let outcome = crate::speculative_tree::walk_verified_tree(
                                &tree_nodes,
                                &plan,
                                rem_after,
                                |row| sampler.pick_ith(mtp.target_context(), row),
                            );
                            if let Some(t) = t_samp {
                                prof_sample_us += t.elapsed().as_micros() as u64;
                            }

                            let mut n_accepted = 0usize;
                            let mut early_stop: Option<StreamStop> = None;
                            for &verified in &outcome.accepted {
                                if model.is_eog_token(verified) {
                                    early_stop = Some(StreamStop::Eos);
                                    break;
                                }
                                if n_cur >= n_prompt + max_tokens as i32 {
                                    early_stop = Some(StreamStop::Cap);
                                    break;
                                }
                                let piece = model
                                    .token_to_piece(verified, &mut decoder, true, None)
                                    .context("Failed to decode accepted tree token")?;
                                let prev_len = produced.len();
                                produced.push_str(&piece);
                                if let Some(idx) = STOP_MARKERS.iter().filter_map(|m| produced.find(m)).min() {
                                    if idx > prev_len {
                                        on_token(produced[prev_len..idx].to_string());
                                    }
                                    early_stop = Some(StreamStop::Eos);
                                    break;
                                }
                                if !on_token(piece) {
                                    early_stop = Some(StreamStop::Halted);
                                    break;
                                }
                                n_accepted += 1;
                                read_tokens.push(verified);
                                n_cur += 1;
                            }

                            let t_rb = profile_step.then(std::time::Instant::now);
                            {
                                let tctx = mtp.target_context_mut();
                                if plan.n_leaves > 1 {
                                    tctx.llama_kv_cache_seq_keep(outcome.winning_seq);
                                    if outcome.winning_seq != 0 {
                                        let _ = tctx.kv_cache_seq_cp(outcome.winning_seq, 0, None, None);
                                        tctx.llama_kv_cache_seq_keep(0);
                                    }
                                }
                                if plan.n_leaves > 1 || n_accepted < max_tree_depth {
                                    undo_guesses(tctx, n_cur)?;
                                }
                            }
                            if let Some(t) = t_rb {
                                prof_rollback_us += t.elapsed().as_micros() as u64;
                            }
                            let t_proc = profile_step.then(std::time::Instant::now);
                            let _ = mtp.sync_row(outcome.winning_batch_row);
                            if let Some(t) = t_proc {
                                prof_process_us += t.elapsed().as_micros() as u64;
                            }

                            drafted_total += max_tree_depth;
                            accepted_total += n_accepted;
                            tree_branch_saves_total += outcome.branch_saves;

                            if let Some(stop) = early_stop {
                                break stop;
                            }
                            next_token = outcome.bonus_token;
                            let seconds = (!first_step).then(|| step_started.elapsed().as_secs_f32());
                            depth.learn(guesses, n_accepted, seconds);
                            first_step = false;
                            continue;
                        } else {
                            mtp.target_context_mut().llama_kv_cache_seq_keep(0);
                            Vec::new()
                        }
                    } else {
                        mtp.draft(n_cur, next_token, &read_tokens, guesses.min(rem_after))
                            .unwrap_or_default()
                    }
                } else {
                    if guesses == 0 && !is_block_drafter && depth.wants_silent_guess() {
                        let guess = mtp.draft(n_cur, next_token, &read_tokens, 1).unwrap_or_default();
                        silent_guess = guess.first().copied();
                    }
                    if guesses == 0 {
                        Vec::new()
                    } else if is_block_drafter && draft_kv_stale {
                        // Safety guard: never draft from a stale draft KV cache; let this
                        // step run `mtp.process` to re-seed `ctx_dft` cleanly first.
                        Vec::new()
                    } else if is_block_drafter
                        && dflash_slice_on
                        && !dflash_cost.as_ref().is_some_and(|c| c.has_batch9_cliff())
                    {
                        let t_df = std::time::Instant::now();
                        let (mut drafted, probs) = mtp
                            .draft_with_probs(n_cur, next_token, &read_tokens, guesses.min(rem_after))
                            .unwrap_or_default();
                        let df_ms = t_df.elapsed().as_secs_f32() * 1000.0;
                        dflash_step_draft_ms = Some(df_ms);
                        // DFlash/DFlash2/DSpark/LiliCorr write their temporary noise block at
                        // `n_cur..` into `ctx_dft`'s KV cache during `draft()`. Clear those
                        // noise slots before `process(&verify_batch)` injects real target
                        // features starting at `n_cur` (otherwise llama_batch_allocr rejects
                        // non-consecutive positions).
                        let _ = mtp
                            .draft_context_mut()
                            .clear_kv_cache_seq(Some(0), Some(n_cur as u32), None);
                        if !drafted.is_empty() && probs.len() == drafted.len() {
                            if let Some(cost) = dflash_cost.as_ref() {
                                let raw_n = drafted.len();
                                let (k_star, _) = cost.optimal_prefix(
                                    &probs,
                                    1,
                                    raw_n,
                                    dflash_slice_alpha,
                                );
                                if k_star > 0 && k_star < raw_n {
                                    drafted.truncate(k_star);
                                }
                                dflash_slice_steps += 1;
                                dflash_slice_raw_total += raw_n;
                                dflash_slice_kept_total += drafted.len();
                            }
                        }
                        drafted
                    } else {
                        let drafted = mtp
                            .draft(n_cur, next_token, &read_tokens, guesses.min(rem_after))
                            .unwrap_or_default();
                        if is_block_drafter {
                            // DFlash/DFlash2/DSpark/LiliCorr write their temporary noise block at
                            // `n_cur..` into `ctx_dft`'s KV cache during `draft()`. Clear those
                            // noise slots before `process(&verify_batch)` injects real target
                            // features starting at `n_cur` (otherwise llama_batch_allocr rejects
                            // non-consecutive positions).
                            let _ = mtp
                                .draft_context_mut()
                                .clear_kv_cache_seq(Some(0), Some(n_cur as u32), None);
                        }
                        drafted
                    }
                }
            } else {
                Vec::new()
            };
            if !tree_draft_timed {
                if let Some(t) = t_draft {
                    prof_draft_us += t.elapsed().as_micros() as u64;
                }
            }
            let mtp_draft_pending = !using_pld && (!raw_draft.is_empty() || silent_guess.is_some());
            let max_step_draft = if using_pld { pld_max } else { target_guesses.min(deepest) };
            let draft_len = raw_draft.len().min(rem_after).min(max_step_draft);
            let draft = &raw_draft[..draft_len];
            if using_pld {
                pld_drafted_total += draft.len();
                prof_pld_steps += 1;
            } else {
                drafted_total += draft.len();
                if draft.is_empty() {
                    prof_rest_steps += 1;
                } else {
                    prof_active_steps += 1;
                }
            }

            let pos0 = n_cur;
            verify_batch.clear();
            verify_batch
                .add(next_token, pos0, &[0], true)
                .context("Failed to add token to MTP verify batch")?;
            for (i, &dtok) in draft.iter().enumerate() {
                verify_batch
                    .add(dtok, pos0 + 1 + i as i32, &[0], true)
                    .context("Failed to add draft token to MTP verify batch")?;
            }
            let t_target = profile_step.then(std::time::Instant::now);
            if let Err(error) = mtp.target_context_mut().decode(&mut verify_batch) {
                if mtp_draft_pending {
                    let _ = mtp.accept(0);
                }
                return Err(pass_failed("MTP verify pass", error));
            }
            if let Some(t) = t_target {
                prof_target_us += t.elapsed().as_micros() as u64;
            }
            let own_draft_kv = draft_has_own_kv(mtp.kind(), model.n_layer_nextn());
            let nextn_own_kv = mtp.kind().needs_mtp_context() && model.n_layer_nextn() > 0;
            let block_resting_now = is_block_drafter && block_gate.as_ref().is_some_and(|g| g.is_resting());
            let block_waking_for_probe = block_gate.as_ref().is_some_and(|g| g.will_probe_next());
            let skip_resting_block_process = block_resting_now
                && draft.is_empty()
                && target_guesses == 0
                && !block_waking_for_probe;
            let t_proc = profile_step.then(std::time::Instant::now);
            if !using_pld {
                if skip_resting_block_process {
                    draft_kv_stale = true;
                } else {
                    if is_block_drafter && draft_kv_stale {
                        let _ = mtp.draft_context_mut().clear_kv_cache_seq(Some(0), None, None);
                        draft_kv_stale = false;
                    }
                    // Built-in NextN MTP (`draft()`) wrote speculative draft tokens at
                    // positions `>= pos0` into `ctx_dft`; trim them before `process()`
                    // writes the verified target hidden states at `pos0..`, avoiding
                    // M-RoPE `X >= Y` position collisions.
                    if nextn_own_kv {
                        let _ = mtp
                            .draft_context_mut()
                            .clear_kv_cache_seq(Some(0), Some(pos0 as u32), None);
                    }
                    let _ = mtp.process(&verify_batch);
                }
            }
            if let Some(t) = t_proc {
                prof_process_us += t.elapsed().as_micros() as u64;
            }

            read_tokens.push(next_token);
            n_cur += 1;

            let mut n_accepted = 0u16;
            let mut early_stop: Option<StreamStop> = None;
            let mut replacement_next: Option<LlamaToken> = None;
            let t_samp = profile_step.then(std::time::Instant::now);

            for (i, &dtok) in draft.iter().enumerate() {
                let verified = sampler.pick_ith(mtp.target_context(), i as i32);
                if verified == dtok {
                    if model.is_eog_token(verified) {
                        early_stop = Some(StreamStop::Eos);
                        break;
                    }
                    if n_cur >= n_prompt + max_tokens as i32 {
                        early_stop = Some(StreamStop::Cap);
                        break;
                    }
                    let piece = model
                        .token_to_piece(verified, &mut decoder, true, None)
                        .context("Failed to decode accepted MTP token")?;
                    let prev_len = produced.len();
                    produced.push_str(&piece);
                    if let Some(idx) = STOP_MARKERS.iter().filter_map(|m| produced.find(m)).min() {
                        if idx > prev_len {
                            on_token(produced[prev_len..idx].to_string());
                        }
                        early_stop = Some(StreamStop::Eos);
                        break;
                    }
                    if !on_token(piece) {
                        early_stop = Some(StreamStop::Halted);
                        break;
                    }
                    n_accepted += 1;
                    read_tokens.push(verified);
                    n_cur += 1;
                } else {
                    replacement_next = Some(verified);
                    break;
                }
            }
            if let Some(t) = t_samp {
                prof_sample_us += t.elapsed().as_micros() as u64;
            }

            // Keep MTP's hidden-state cursor (`pending_h`) aligned to the exact last
            // accepted token when Prompt Lookup supplied this step's draft — except when
            // a block drafter is resting (zero-overhead resting path).
            let t_proc2 = profile_step.then(std::time::Instant::now);
            if using_pld {
                if block_resting_now && !block_waking_for_probe {
                    draft_kv_stale = true;
                } else {
                    if is_block_drafter && draft_kv_stale {
                        let _ = mtp.draft_context_mut().clear_kv_cache_seq(Some(0), None, None);
                        draft_kv_stale = false;
                    }
                    if nextn_own_kv {
                        let _ = mtp
                            .draft_context_mut()
                            .clear_kv_cache_seq(Some(0), Some(pos0 as u32), None);
                    }
                    accepted_batch.clear();
                    let _ = accepted_batch.add(next_token, pos0, &[0], true);
                    for (i, &dtok) in draft[..n_accepted as usize].iter().enumerate() {
                        let _ = accepted_batch.add(dtok, pos0 + 1 + i as i32, &[0], true);
                    }
                    let _ = mtp.process(&accepted_batch);
                }
            }
            if let Some(t) = t_proc2 {
                prof_process_us += t.elapsed().as_micros() as u64;
            }

            let t_rb = profile_step.then(std::time::Instant::now);
            if (n_accepted as usize) < draft.len() {
                undo_guesses(mtp.target_context_mut(), n_cur)?;
                if own_draft_kv && !draft_kv_stale {
                    // `process(&verify_batch)` wrote KV entries for every verified
                    // position including rejected drafts; trim draft KV caches
                    // (DFlash, DFlash2, EAGLE-3, Simple, and built-in NextN MTP) to
                    // `n_cur` so the next step stays consecutive with `target_ctx`.
                    let _ = mtp
                        .draft_context_mut()
                        .clear_kv_cache_seq(Some(0), Some(n_cur as u32), None);
                }
            }
            if mtp_draft_pending {
                let _ = mtp.accept(n_accepted);
            }
            if let Some(t) = t_rb {
                prof_rollback_us += t.elapsed().as_micros() as u64;
            }
            if using_pld {
                pld_accepted_total += n_accepted as usize;
            } else {
                accepted_total += n_accepted as usize;
            }

            if let Some(stop) = early_stop {
                break stop;
            }
            let t_samp2 = profile_step.then(std::time::Instant::now);
            next_token = match replacement_next {
                Some(tok) => tok,
                None => sampler.pick_ith(mtp.target_context(), draft.len() as i32),
            };
            if let Some(t) = t_samp2 {
                prof_sample_us += t.elapsed().as_micros() as u64;
            }
            let seconds = (!first_step && silent_guess.is_none()).then(|| step_started.elapsed().as_secs_f32());
            if let Some(guess) = silent_guess {
                depth.learn_silent(guess == next_token);
            }
            if using_pld {
                copied.learn(draft.len(), n_accepted as usize, seconds);
            } else if let Some(gate) = block_gate.as_mut() {
                gate.learn(draft.len(), n_accepted as usize, seconds);
                if let (Some(cost), Some(step_s)) = (dflash_cost.as_mut(), seconds) {
                    let step_ms = step_s * 1000.0;
                    if draft.is_empty() {
                        cost.observe_off(step_ms);
                    } else if let Some(df_ms) = dflash_step_draft_ms {
                        let verify_ms = (step_ms - df_ms).max(0.5);
                        cost.observe_step(df_ms, draft.len(), verify_ms);
                    }
                }
                if draft.is_empty() {
                    copied.learn(0, 0, seconds);
                }
            } else {
                depth.learn(draft.len(), n_accepted as usize, seconds);
                if draft.is_empty() {
                    copied.learn(0, 0, seconds);
                }
            }
            first_step = false;
        };
        if draft_kv_stale {
            // Reset stale draft KV so the next turn's prefill starts at a clean position.
            let _ = mtp.draft_context_mut().clear_kv_cache_seq(Some(0), None, None);
        }
        if profile_step {
            let total_steps = (prof_rest_steps + prof_active_steps + prof_pld_steps).max(1) as u64;
            log::info!(
                "Step profile ({}): steps={} (rest={}, active={}, pld={}) | total ms: draft={:.1}, target={:.1}, process={:.1}, sample={:.1}, rollback={:.1} | avg us/step: draft={}, target={}, process={}, sample={}",
                mtp.kind().label(),
                total_steps,
                prof_rest_steps,
                prof_active_steps,
                prof_pld_steps,
                prof_draft_us as f64 / 1000.0,
                prof_target_us as f64 / 1000.0,
                prof_process_us as f64 / 1000.0,
                prof_sample_us as f64 / 1000.0,
                prof_rollback_us as f64 / 1000.0,
                prof_draft_us / total_steps,
                prof_target_us / total_steps,
                prof_process_us / total_steps,
                prof_sample_us / total_steps,
            );
        }
        if let Some(mut corpus) = session_corpus.take() {
            corpus.ingest(&read_tokens);
            if let Ok(mut slot) = SESSION_PLD_CORPUS.lock() {
                *slot = Some(corpus);
            }
        }
        let (best_depth, step_ms, copy_ms) = (depth.best(), depth.milliseconds(), copied.milliseconds());
        if let Ok(mut learned) = DRAFT_DEPTH.lock() {
            *learned = Some((depth, copied));
        }
        if let Some(cost) = dflash_cost {
            if dflash_slice_steps > 0 {
                let pruned = dflash_slice_raw_total.saturating_sub(dflash_slice_kept_total);
                log::info!(
                    "DFlash entropy slice: steps={dflash_slice_steps}, avg_k={:.2}/{:.2}, pruned={pruned} dead tokens, draft_ms={:.1}, verify_curve={:?}",
                    dflash_slice_kept_total as f64 / dflash_slice_steps as f64,
                    dflash_slice_raw_total as f64 / dflash_slice_steps as f64,
                    cost.effective_draft_ms(),
                    cost.measured_curve()
                );
            }
            if let Ok(mut slot) = DFLASH_COST_MODEL.lock() {
                *slot = Some(cost);
            }
        }
        if let Some(gate) = block_gate {
            let (off_ms, on_ms, mean_toks, rested) = gate.summary();
            log::info!(
                "Block drafter gate ({}): off={off_ms}ms, on={on_ms}ms, mean_toks={mean_toks:.2}, rested={rested}",
                mtp.kind().label()
            );
            if let Ok(mut slot) = BLOCK_DRAFT_GATE.lock() {
                *slot = Some(gate);
            }
        }

        if drafted_total > 0 {
            log::info!(
                "MTP speculative stats: accepted {accepted_total}/{drafted_total} drafts ({:.0}%), best depth now {best_depth}, step ms by guesses {step_ms:?}, tree_steps={tree_steps_total}, branch_saves={tree_branch_saves_total}",
                (accepted_total as f64 / drafted_total as f64) * 100.0
            );
        }
        if pld_drafted_total > 0 {
            log::info!(
                "Prompt Lookup stats (hybrid): accepted {pld_accepted_total}/{pld_drafted_total} drafts ({:.0}%), step ms by words {copy_ms:?}",
                (pld_accepted_total as f64 / pld_drafted_total as f64) * 100.0
            );
        }
        reason
    } else if pld_on {
        // Universal Zero-RAM Prompt Lookup Decoding for every non-MTP model that can take
        // a wrong guess back (`can_undo_guesses`): 0 ms overhead on creative replies,
        // up to 16 tokens/pass on pure-KV GPU code edits, PDFs, rewrites, and quotes,
        // with `DraftDepth::copied` automatically capping depth on slower CPUs.
        let mut next_token = first_token.take().expect("picked above");
        let pld_max = prompt_lookup_max_draft(can_rewind(model), handle.target_ctx().n_rs_seq());
        let mut verify_batch = LlamaBatch::new(pld_max + 1, 1);
        let mut copied = PURE_PLD_DEPTH
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .filter(|c| c.deepest() == pld_max)
            .unwrap_or_else(|| DraftDepth::copied(pld_max));
        copied.begin_answer();
        let mut first_step = true;
        let mut pld_drafted_total = 0usize;
        let mut pld_accepted_total = 0usize;
        let mut pld2_3g_drafted = 0usize;
        let mut pld2_3g_accepted = 0usize;
        let mut pld2_sess_drafted = 0usize;
        let mut pld2_sess_accepted = 0usize;

        let reason = loop {
            if model.is_eog_token(next_token) {
                break StreamStop::Eos;
            }
            if n_cur >= n_prompt + max_tokens as i32 {
                break StreamStop::Cap;
            }
            let piece = model
                .token_to_piece(next_token, &mut decoder, true, None)
                .context("Failed to decode token to string")?;
            let prev_len = produced.len();
            produced.push_str(&piece);
            if let Some(idx) = STOP_MARKERS.iter().filter_map(|m| produced.find(m)).min() {
                if idx > prev_len {
                    on_token(produced[prev_len..idx].to_string());
                }
                break StreamStop::Eos;
            }
            if !on_token(piece) {
                break StreamStop::Halted;
            }

            let rem_after = (n_prompt + max_tokens as i32 - n_cur - 1)
                .min(ctx_window as i32 - n_cur - 2)
                .max(0) as usize;
            let step_started = std::time::Instant::now();
            let draft_cap = rem_after.min(copied.next_copied().max(1).min(pld_max));
            let (draft, draft_src) = if rem_after > 0 && draft_cap > 0 {
                // Priority 1: current-turn 4..6-gram O(1) lookup (identical to PLD 1.0).
                let d4 = pld_index
                    .as_mut()
                    .map(|idx| idx.draft(&read_tokens, next_token, 4, 6, draft_cap))
                    .unwrap_or_default();
                if !d4.is_empty() {
                    (d4, Some(crate::pld_corpus::PldDraftSource::Turn4Gram))
                } else if pld2_on {
                    // Priority 2: current-turn unanimous repeated 3-gram (hits >= 2, 100% consensus).
                    if let Some((d, src)) = pld3_index
                        .as_mut()
                        .and_then(|idx| idx.draft_unanimous_or_unique(&read_tokens, next_token, draft_cap, false))
                    {
                        (d, Some(src))
                    } else if let Some(d_sess) = session_corpus
                        .as_ref()
                        .map(|c| c.draft_5gram(&read_tokens, next_token, draft_cap))
                        .filter(|d| !d.is_empty())
                    {
                        // Priority 3: persistent per-model cross-turn session corpus (strict 5..8-gram).
                        (d_sess, Some(crate::pld_corpus::PldDraftSource::Session5Gram))
                    } else if let Some((d, src)) = pld3_index
                        .as_mut()
                        .and_then(|idx| idx.draft_unanimous_or_unique(&read_tokens, next_token, draft_cap, true))
                    {
                        // Priority 4: unique single-occurrence 3-gram (compact <= 3 tok, auto-mutes if <35% accept).
                        (d, Some(src))
                    } else {
                        (Vec::new(), None)
                    }
                } else {
                    (Vec::new(), None)
                }
            } else {
                (Vec::new(), None)
            };
            pld_drafted_total += draft.len();
            match draft_src {
                Some(crate::pld_corpus::PldDraftSource::TurnUnanimous3Gram | crate::pld_corpus::PldDraftSource::TurnUnique3Gram) => {
                    pld2_3g_drafted += draft.len();
                }
                Some(crate::pld_corpus::PldDraftSource::Session5Gram) => {
                    pld2_sess_drafted += draft.len();
                }
                _ => {}
            }

            verify_batch.clear();
            verify_batch
                .add(next_token, n_cur, &[0], true)
                .context("Failed to add token to Prompt Lookup batch")?;
            for (i, &dtok) in draft.iter().enumerate() {
                verify_batch
                    .add(dtok, n_cur + 1 + i as i32, &[0], true)
                    .context("Failed to add draft token to Prompt Lookup batch")?;
            }
            if let Err(error) = handle.target_ctx_mut().decode(&mut verify_batch) {
                return Err(pass_failed("forward pass", error));
            }

            read_tokens.push(next_token);
            n_cur += 1;

            let mut n_accepted = 0usize;
            let mut early_stop: Option<StreamStop> = None;
            let mut replacement_next: Option<LlamaToken> = None;

            for (i, &dtok) in draft.iter().enumerate() {
                let verified = sampler.pick_ith(handle.target_ctx(), i as i32);
                if verified == dtok {
                    if model.is_eog_token(verified) {
                        early_stop = Some(StreamStop::Eos);
                        break;
                    }
                    if n_cur >= n_prompt + max_tokens as i32 {
                        early_stop = Some(StreamStop::Cap);
                        break;
                    }
                    let piece = model
                        .token_to_piece(verified, &mut decoder, true, None)
                        .context("Failed to decode accepted Prompt Lookup token")?;
                    let prev_len = produced.len();
                    produced.push_str(&piece);
                    if let Some(idx) = STOP_MARKERS.iter().filter_map(|m| produced.find(m)).min() {
                        if idx > prev_len {
                            on_token(produced[prev_len..idx].to_string());
                        }
                        early_stop = Some(StreamStop::Eos);
                        break;
                    }
                    if !on_token(piece) {
                        early_stop = Some(StreamStop::Halted);
                        break;
                    }
                    n_accepted += 1;
                    read_tokens.push(verified);
                    n_cur += 1;
                } else {
                    replacement_next = Some(verified);
                    break;
                }
            }

            if n_accepted < draft.len() {
                undo_guesses(handle.target_ctx_mut(), n_cur)?;
            }
            pld_accepted_total += n_accepted;
            match draft_src {
                Some(crate::pld_corpus::PldDraftSource::TurnUnanimous3Gram) => {
                    pld2_3g_accepted += n_accepted;
                }
                Some(crate::pld_corpus::PldDraftSource::TurnUnique3Gram) => {
                    pld2_3g_accepted += n_accepted;
                    if let Some(idx3) = pld3_index.as_mut() {
                        idx3.observe_unique_outcome(draft.len(), n_accepted);
                    }
                }
                Some(crate::pld_corpus::PldDraftSource::Session5Gram) => {
                    pld2_sess_accepted += n_accepted;
                }
                _ => {}
            }

            if let Some(stop) = early_stop {
                break stop;
            }
            next_token = match replacement_next {
                Some(tok) => tok,
                None => sampler.pick_ith(handle.target_ctx(), draft.len() as i32),
            };
            let seconds = (!first_step).then(|| step_started.elapsed().as_secs_f32());
            copied.learn(draft.len(), n_accepted, seconds);
            first_step = false;
        };

        if let Some(mut corpus) = session_corpus.take() {
            corpus.ingest(&read_tokens);
            if let Ok(mut slot) = SESSION_PLD_CORPUS.lock() {
                *slot = Some(corpus);
            }
        }
        let copy_ms = copied.milliseconds();
        if let Ok(mut slot) = PURE_PLD_DEPTH.lock() {
            *slot = Some(copied);
        }
        if pld_drafted_total > 0 {
            log::info!(
                "Prompt Lookup stats: accepted {pld_accepted_total}/{pld_drafted_total} drafts ({:.0}%), 3g={pld2_3g_accepted}/{pld2_3g_drafted}, sess={pld2_sess_accepted}/{pld2_sess_drafted}, step ms by words {copy_ms:?}",
                (pld_accepted_total as f64 / pld_drafted_total as f64) * 100.0
            );
        }
        reason
    } else {
        let mut batch = LlamaBatch::new(1, 1);
        let mut next_token = first_token.take().expect("picked above");
        loop {
            if model.is_eog_token(next_token) {
                break StreamStop::Eos;
            }
            if n_cur >= n_prompt + max_tokens as i32 {
                break StreamStop::Cap;
            }

            let piece = model
                .token_to_piece(next_token, &mut decoder, true, None)
                .context("Failed to decode token to string")?;

            // Track running output and stop cleanly at chat-template stop markers
            // (a fallback for tokenizers that don't surface them as EOG tokens).
            let prev_len = produced.len();
            produced.push_str(&piece);
            if let Some(idx) = STOP_MARKERS.iter().filter_map(|m| produced.find(m)).min() {
                if idx > prev_len {
                    on_token(produced[prev_len..idx].to_string());
                }
                break StreamStop::Eos;
            }

            // Forward the piece to the caller; the closure returns false to stop early.
            if !on_token(piece) {
                break StreamStop::Halted;
            }

            batch.clear();
            batch
                .add(next_token, n_cur, &[0], true)
                .context("Failed to add generated token to batch")?;
            n_cur += 1;

            if let Err(error) = handle.target_ctx_mut().decode(&mut batch) {
                return Err(pass_failed("forward pass", error));
            }
            read_tokens.push(next_token);
            next_token = sampler.pick(handle.target_ctx());
        }
    };
    Ok(stop_reason)
    })();

    // ALWAYS detach the backend sampler before `sampler` drops or any `?` returns,
    // so `ResidentContext` never retains a dangling sampler pointer across turns.
    if sampler.backend_attached {
        unsafe {
            handle.target_ctx_mut().set_sampler(0, None);
        }
        sampler.backend_attached = false;
    }
    let stop_reason = decode_result?;

    crate::cuda_check::engine_worked();
    crate::hip_check::engine_worked();

    // Persist the active conversation's warmed KV state to SSD so reopening the app
    // resumes this chat without re-reading thousands of tokens. Short side calls,
    // immediate post-agent-prefix turns, and rapid small follow-ups (<1,024 new tokens)
    // skip redundant 100+ MB rewrites.
    let last_saved_chat = last_disk_chat_save().lock().ok().and_then(|s| *s);
    if !is_side_call
        && !should_skip_redundant_disk_chat(saved_agent_prefix_len, read_tokens.len())
        && !should_skip_throttled_disk_chat(last_saved_chat, model_key, ctx_window, read_tokens.len())
    {
        save_disk_chat(handle.target_ctx(), model, actual_qkv, &read_tokens);
        if read_tokens.len() >= DISK_CACHE_MIN_CHAT_TOKENS {
            if let Ok(mut last) = last_disk_chat_save().lock() {
                *last = Some((model_key, ctx_window, read_tokens.len()));
            }
        }
    }

    if use_resident {
        // Also keep a SeqState snapshot for sliding-window / non-rewindable models
        // so Turn 2+ never loses the Turn 1 prefix if an in-place rewind hits the window edge.
        if sliding_window(model).is_some() || !can_rewind(model) {
            remember_prefix(handle.target_ctx(), model_key, ctx_window, read_tokens.clone());
        }
        let mtp_active = matches!(handle, ResidentHandle::Mtp(_));
        if let Ok(mut slot) = resident_context().lock() {
            *slot = Some(ResidentContext {
                handle,
                model_key,
                n_ctx: ctx_window,
                requested_n_ctx: want_window,
                quantized_kv: actual_qkv,
                requested_qkv: want_qkv,
                processor_only: want_cpu,
                mtp_active,
                live_tokens: read_tokens,
                way_points,
            });
        }
    } else if !is_side_call {
        remember_prefix(handle.target_ctx(), model_key, ctx_window, read_tokens);
    }

    Ok(stop_reason)
}

/// Convenience wrapper: loads a model from a file path, then generates.
/// Used in tests so they don't need to manage the backend/model themselves.
pub fn generate(model_path: &str, prompt: &str, max_tokens: u32) -> Result<String> {
    crate::engine_backends::ensure_loaded();
    let backend = LlamaBackend::init().context("Failed to initialize llama.cpp backend")?;
    let model_params = LlamaModelParams::default();
    let model = LlamaModel::load_from_file(&backend, model_path, &model_params)
        .context("Failed to load model file — check the path is correct")?;
    generate_with(&backend, &model, prompt, max_tokens, 8_192)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_set_by_hand_sit_on_top_of_the_engine_s_own() {
        use crate::engine_tuning::Tuning;
        let own = SamplingProfile::for_architecture("qwen3");
        let untouched = own.set_by_hand(&Tuning::default());
        assert_eq!((untouched.temp, untouched.top_k, untouched.greedy, untouched.seed), (own.temp, own.top_k, false, None));

        let set = own.set_by_hand(&Tuning { temperature: Some(1.1), seed: Some(7), ..Tuning::default() });
        assert_eq!((set.temp, set.top_k, set.seed()), (1.1, own.top_k, 7));

        // 0 is the likeliest word every time; a retry after a loop still guards against one.
        let exact = own.set_by_hand(&Tuning { temperature: Some(0.0), repeat_penalty: Some(1.0), ..Tuning::default() });
        assert!(exact.greedy && exact.against_loops().repeat_penalty >= 1.2);
    }

    /// A window that is still safe stays; one that is no longer safe shrinks at once; a
    /// larger one comes back only after five checks in a row allow it (a tight moment at
    /// load held the window low for a whole session, 12-13 Nov).
    #[test]
    fn the_window_holds_still_while_it_is_safe() {
        forget_steady_windows();
        assert_eq!(steady_window(65_536, true, 32_768), 32_768); // 13 GB free
        assert_eq!(steady_window(65_536, true, 65_536), 32_768); // 14 GB: no flip up yet
        assert_eq!(steady_window(65_536, true, 16_384), 16_384); // memory dropped: shrink now
        for _ in 0..4 {
            assert_eq!(steady_window(65_536, true, 65_536), 16_384); // not yet
        }
        assert_eq!(steady_window(65_536, true, 65_536), 65_536); // fifth in a row: back up
        assert_eq!(steady_window(65_536, true, 32_768), 32_768); // and down at once again
        forget_steady_windows(); // a new engine chooses afresh
        assert_eq!(steady_window(65_536, true, 65_536), 65_536);
        forget_steady_windows();
    }

    /// The routing prompt tells the engine today's date — worked out without a
    /// date library, so pinned against dates checked independently.
    #[test]
    fn the_routing_prompt_knows_what_day_it_is() {
        assert_eq!(date_for_prompt(0), "Thursday 1 January 1970");
        assert_eq!(date_for_prompt(20_719), "Wednesday 23 September 2026");
        assert_eq!(date_for_prompt(11_016), "Tuesday 29 February 2000"); // leap day
        assert_eq!(date_for_prompt(20_088), "Tuesday 31 December 2024");
    }

    /// The router reads its instructions once and then only the message. The
    /// two parts must add up to exactly the prompt it would read whole, or the
    /// cached path shows the model something different from the measured one.
    #[test]
    fn the_routing_prompt_splits_without_changing_a_character() {
        for message in ["who won the game last night", "hazme una web", "a {message} b", ""] {
            let (head, tail) = route_prompt_parts(message);
            assert_eq!(
                format!("{head}{tail}"),
                ROUTE_PROMPT_TEMPLATE.replacen("{message}", message, 1),
                "{message:?}"
            );
            // The fixed part carries no trace of the message, so it can be
            // shared by every call.
            assert!(!head.contains("{message}"));
            assert!(!message.is_empty() == tail.contains(message) || message.is_empty());
        }
    }

    fn toks(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().copied().map(LlamaToken).collect()
    }

    /// The rule that keeps a reused context honest. Getting this wrong does not
    /// fail loudly — it answers from a context that does not match the prompt,
    /// which reads as the model losing its mind.
    #[test]
    fn a_reused_prefix_stops_where_the_conversation_changed() {
        let long_prefix: Vec<i32> = (0..500).collect();

        // Same conversation, one more message on the end: everything shared is
        // reusable except the final token, which must be read for its logits.
        let read = toks(&long_prefix);
        let mut next = long_prefix.clone();
        next.extend([9_001, 9_002]);
        assert_eq!(reusable_prefix_len(&read, &toks(&next), true), 500);

        // The prompts diverge early (history was dropped, a memory changed):
        // only the part before the divergence may be kept.
        let mut diverged = long_prefix.clone();
        diverged[300] = 42;
        assert_eq!(reusable_prefix_len(&read, &toks(&diverged), true), 300);

        // An identical prompt must still leave the last token to read, or there
        // is nothing for the model to predict from.
        assert_eq!(reusable_prefix_len(&read, &read, true), 499);

        // Too little in common to be worth a memory copy.
        assert_eq!(reusable_prefix_len(&read, &toks(&[0, 1, 2, 3]), true), 0);
        assert_eq!(reusable_prefix_len(&[], &toks(&long_prefix), true), 0);

        // A divergence inside the first few tokens (a different system block)
        // is not reuse at all.
        let mut early = long_prefix.clone();
        early[3] = 7;
        assert_eq!(reusable_prefix_len(&read, &toks(&early), true), 0);
    }

    /// A recurrent or hybrid engine (LFM2, Qwen3.5) cannot be wound back to an
    /// earlier word, so only an exact continuation of what it read is reused.
    #[test]
    fn a_running_state_engine_is_never_wound_back() {
        let long_prefix: Vec<i32> = (0..500).collect();
        let read = toks(&long_prefix);

        // Everything it read, plus the new message: the state is exactly there.
        let mut next = long_prefix.clone();
        next.extend([9_001, 9_002]);
        assert_eq!(reusable_prefix_len(&read, &toks(&next), false), 500);

        // Diverged part-way: the ordinary engine keeps 300, this one nothing.
        let mut diverged = long_prefix.clone();
        diverged[300] = 42;
        assert_eq!(reusable_prefix_len(&read, &toks(&diverged), false), 0);

        // What Code's second round looked like: the shared instructions, then
        // a different request. It used to reuse 560 and fail.
        let mut second_round: Vec<i32> = (0..300).collect();
        second_round.extend([7; 250]);
        assert_eq!(reusable_prefix_len(&read, &toks(&second_round), false), 0);
        assert_eq!(reusable_prefix_len(&read, &toks(&second_round), true), 300);

        // An identical prompt would need winding back one word: not allowed.
        assert_eq!(reusable_prefix_len(&read, &read, false), 0);
    }

    /// A sliding-window engine reuses a prefix only while the window before it
    /// is still in memory.
    #[test]
    fn a_sliding_window_prefix_is_reused_only_with_its_window() {
        // Window 512, reusing 1,000 tokens: positions 488.. must be kept.
        assert!(window_intact(400, 1_000, Some(512)));
        assert!(window_intact(488, 1_000, Some(512)));
        assert!(!window_intact(700, 1_000, Some(512)));
        // Shorter than the window: everything from the start is needed.
        assert!(window_intact(0, 300, Some(512)));
        assert!(!window_intact(10, 300, Some(512)));
        // An engine that attends to everything keeps everything.
        assert!(window_intact(0, 1_000, None));
        // Nothing kept (llama.cpp's -1) is a hole, never "old enough".
        assert!(!window_intact(-1, 1_325, Some(512)));
        assert!(!window_intact(-1, 1_000, None));
    }

    #[test]
    fn hybrid_and_recurrent_prefixes_stay_intact_at_tail_position() {
        // Hybrid DeltaNet/Mamba + Attention (Qwen 3.5, Qwen 4, LFM 2.5):
        // llama_memory_hybrid::seq_pos_min returns max(attn_min=0, recr_min=reused-1) == reused-1.
        assert!(prefix_intact(4303, 4303, 4304, None, false));
        // Empty either side (pos_max == -1) or truncated length must fail.
        assert!(!prefix_intact(4303, -1, 4304, None, false));
        assert!(!prefix_intact(-1, -1, 4304, None, false));
        assert!(!prefix_intact(2000, 2000, 4304, None, false));
        assert!(!prefix_intact(0, 0, 0, None, false));
        // Rewindable KV / SWA models still obey window_intact.
        assert!(prefix_intact(0, 999, 1_000, None, true));
        assert!(!prefix_intact(10, 999, 1_000, None, true));
        assert!(prefix_intact(488, 999, 1_000, Some(512), true));
        assert!(!prefix_intact(700, 999, 1_000, Some(512), true));
    }

    #[test]
    fn nextn_mtp_owns_draft_kv_and_keeps_full_prefill_batch() {
        use llama_cpp_2::speculative::SpeculativeKind;
        // Gemma 4 shared-KV MTP (`n_layer_nextn == 0`) shares target KV.
        assert!(!draft_has_own_kv(SpeculativeKind::Mtp, 0));
        // Qwen 4 / DeepSeek built-in NextN MTP owns its own attention KV cache.
        assert!(draft_has_own_kv(SpeculativeKind::Mtp, 1));
        // Standalone drafters always own their own KV cache.
        assert!(draft_has_own_kv(SpeculativeKind::DFlash, 0));
        assert!(draft_has_own_kv(SpeculativeKind::DFlash2, 0));
        assert!(draft_has_own_kv(SpeculativeKind::Eagle3, 0));
    }

    #[test]
    fn a_thought_channel_comes_out_in_think_tags() {
        let said = |pieces: &[&str]| {
            let mut channel = super::ThoughtChannel::Closed;
            pieces.iter().map(|p| channel.in_think_tags(p.to_string())).collect::<String>()
        };
        assert_eq!(said(&["<|channel>", "thought", "\n", "2 and 2", "\nis 4", "<channel|>", "Four."]), "<think>\n2 and 2\nis 4\n</think>\n\nFour.");
        assert_eq!(said(&["<|channel>", "thought\nAdd", " them", "<channel|>", "Four."]), "<think>\nAdd them\n</think>\n\nFour.", "the name and the first words in one piece");
        assert_eq!(said(&["<|channel>", "thought", "\n", "<channel|>", "Four."]), "Four.", "an empty channel");
        let named = ["<|channel|>", "analysis", "<|message|>", "2 and 2", "<|end|>", "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", "Four", "."];
        assert_eq!(said(&named), "<think>\n2 and 2\n</think>\n\nFour.", "every part of the reply named");
        assert_eq!(said(&named[7..]), "Four.", "straight to the answer");
        assert_eq!(said(&named[..4]), "<think>\n2 and 2", "stopped while it thinks");
        assert_eq!(said(&["Use ", "<|end|>", " here"]), "Use <|end|> here", "no channel is open");
        assert_eq!(said(&["A thought", "\n", "on its own"]), "A thought\non its own");
        assert_eq!(said(&["<think>", "x", "</think>", "y"]), "<think>x</think>y", "other engines as they are");
    }

    #[test]
    fn addressed_messages_come_out_as_thinking_and_answer() {
        let said = |prompt: &str, pieces: &[&str]| {
            let mut channel = super::ThoughtChannel::at_start(prompt);
            pieces.iter().map(|p| channel.in_think_tags(p.to_string())).collect::<String>()
        };
        let open = "<|start|>user<|message|>Hi<|eot|><|start|>assistant";
        let both = [" to", "=self", "<|message|>", "2 and 2", "\nis 4", "<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>", "Four", "."];
        assert_eq!(said(open, &both), "<think>\n2 and 2\nis 4\n</think>\n\nFour.");
        assert_eq!(said(open, &both[8..]), "Four.", "straight to the answer");
        assert_eq!(said(open, &["<|message|>", "Four."]), "Four.", "no address is the person's");
        assert_eq!(said(open, &both[..4]), "<think>\n2 and 2", "stopped while it thinks");
        let update = [" to", "=commentary", "<|message|>", "Looking.", "<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>", "Four."];
        assert_eq!(said(open, &update), "Looking.\n\nFour.", "a word on the way, then the answer");
        assert_eq!(said(&format!("{open} to=user<|message|>"), &["Four", "."]), "Four.", "addressed by the prompt");
        let gpt_oss = ["<|channel|>", "analysis", "<|message|>", "2 and 2", "<|end|>", "<|start|>", "assistant", "<|channel|>", "final", "<|message|>", "Four."];
        assert_eq!(said(open, &gpt_oss), "<think>\n2 and 2\n</think>\n\nFour.", "gpt-oss opens the same way");
    }

    /// Only a prompt that closed thinking forbids reopening it.
    #[test]
    fn thinking_stays_closed_only_when_the_prompt_closed_it() {
        assert!(thinking_was_closed("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(!thinking_was_closed("<|im_start|>assistant\n"));
        assert!(!thinking_was_closed("<|turn>model\n"));
    }

    /// Such an engine keeps a checkpoint where two prompts part instead: the
    /// shared instructions are read once, not on every message.
    #[test]
    fn a_running_state_engine_checkpoints_where_prompts_part() {
        let read = toks(&(0..500).collect::<Vec<i32>>());
        let mut second: Vec<i32> = (0..300).collect();
        second.extend([7; 250]);
        // Parts at 300: keep the state there for the next message.
        assert_eq!(checkpoint_split(&read, &toks(&second), 0), Some(300));
        // Already started from a checkpoint that far: nothing new to keep.
        assert_eq!(checkpoint_split(&read, &toks(&second), 300), None);
        // Too little shared to be worth a snapshot.
        let mut short: Vec<i32> = (0..100).collect();
        short.extend([7; 400]);
        assert_eq!(checkpoint_split(&read, &toks(&short), 0), None);
        // Never the whole prompt: the last word is always read for its logits.
        assert_eq!(checkpoint_split(&read, &read, 0), Some(499));
        // The shortest start stays the base; a longer one only becomes recent.
        assert!(replaces_base(None, 900));
        assert!(replaces_base(Some(900), 850));
        assert!(!replaces_base(Some(850), 1_200));
        // A checkpoint replaces the live context only when it covers clearly more.
        assert!(checkpoint_beats_live(886, 1_618));
        assert!(!checkpoint_beats_live(886, 1_000));
        assert!(!checkpoint_beats_live(5_000, 1_618));
        // With nothing live, the usual order already starts from a checkpoint.
        assert!(!checkpoint_beats_live(0, 1_618));
    }

    /// Kept in use, the everyday snapshot outlives every other kind; dropped in
    /// the order made, it was the first to go.
    #[test]
    fn instruction_snapshots_drop_the_one_unused_longest() {
        let mut kept = Vec::new();
        // At load: everyday chat (0), then the card rules (1).
        keep_instructions(&mut kept, 0);
        keep_instructions(&mut kept, 1);
        // One more kind than there is room for, everyday chat used in between.
        for kind in 2..=INSTRUCTION_SNAPSHOTS {
            keep_instructions(&mut kept, kind);
            let everyday = kept.iter().position(|&k| k == 0).expect("everyday snapshot kept");
            mark_instructions_used(&mut kept, everyday);
        }
        assert_eq!(kept.len(), INSTRUCTION_SNAPSHOTS);
        assert!(kept.contains(&0), "{kept:?}");
        assert!(!kept.contains(&1), "the card rules, unused since load, go first: {kept:?}");
    }

    /// A tight machine can fail to hand over the KV cache — reported live as
    /// "Failed to create inference context" on a one-line message, cured by
    /// quitting and reopening. There was one attempt and no second answer. The
    /// retreat must always reach a window small enough to be grantable, and must
    /// always stop.
    /// A laptop reporting a minute per answer had 2 physical cores, and
    /// "leave one free" meant generating on ONE of them — half the machine idle
    /// during the only part the user actually waits for. The courtesy is worth
    /// paying where there are cores to spare and nowhere else.
    #[test]
    fn small_machines_are_not_taxed_a_core_they_cannot_spare() {
        // The machines this was hurting.
        assert_eq!(inference_threads(1), 1);
        assert_eq!(
            inference_threads(2),
            2,
            "a dual-core must not generate on one"
        );
        assert_eq!(inference_threads(3), 3);

        // Big enough to keep one back for the interface.
        assert_eq!(inference_threads(4), 3);
        assert_eq!(inference_threads(8), 7);
        assert_eq!(inference_threads(16), 15);

        // Never zero, whatever sysinfo reports.
        assert!(inference_threads(0) >= 1);
    }

    #[test]
    fn the_context_retreat_always_bottoms_out_and_terminates() {
        assert_eq!(
            context_window_ladder(8192),
            vec![8192, 4096, 2048, 1024],
            "halve from the asked-for window down to the floor"
        );
        // Never below the floor, whatever it started from, and never empty:
        // a window is always attempted at least once.
        for from in [0u32, 1, 999, 1024, 1025, 3000, 8192, 16384] {
            let ladder = context_window_ladder(from);
            assert!(!ladder.is_empty());
            assert_eq!(*ladder.last().unwrap(), MIN_USABLE_CONTEXT);
            assert!(ladder.iter().all(|w| *w >= MIN_USABLE_CONTEXT));
            assert!(
                ladder.windows(2).all(|pair| pair[0] > pair[1]),
                "each step must be strictly smaller or the loop never ends: {ladder:?}"
            );
        }
    }

    #[test]
    fn clamp_ctx_matches_ram_tiers_and_never_inflates_request() {
        // The clamp ceiling rises with available RAM.
        assert_eq!(clamp_ctx_to_available_ram(8192, 1, true), 4096); // <2GB -> 4096 (Q8 KV)
        assert_eq!(clamp_ctx_to_available_ram(8192, 3, true), 8192); // <4GB -> 8192 (Q8 KV)
        assert_eq!(clamp_ctx_to_available_ram(8192, 6, true), 8192); // <8GB -> request fits under 16384
        assert_eq!(clamp_ctx_to_available_ram(8192, 32, true), 8192); // plenty -> full request
        assert_eq!(clamp_ctx_to_available_ram(32768, 32, true), 32768); // honours larger requests
        // Past 8 GB the bands keep rising rather than waving everything
        // through. A model asking for the whole window it was trained on must
        // still be cut to what this machine can hold: 128k of Gemma E4B's cache
        // is 10.5 GB, which a 12 GB machine does not have spare.
        assert_eq!(clamp_ctx_to_available_ram(131_072, 12, true), 32_768);
        assert_eq!(clamp_ctx_to_available_ram(131_072, 20, true), 65_536);
        assert_eq!(clamp_ctx_to_available_ram(131_072, 40, true), 131_072);
        assert_eq!(clamp_ctx_to_available_ram(262_144, 40, true), 131_072);
        // A workstation with memory to spare gets what it asked for.
        assert_eq!(clamp_ctx_to_available_ram(262_144, 64, true), 262_144);
        // F16 costs twice as much, so every band is one step more cautious.
        assert_eq!(clamp_ctx_to_available_ram(131_072, 12, false), 16_384);
        assert_eq!(clamp_ctx_to_available_ram(131_072, 40, false), 65_536);
        assert_eq!(clamp_ctx_to_available_ram(8192, 3, false), 4096); // F16 uses the lower tier
        assert_eq!(clamp_ctx_to_available_ram(8192, 6, false), 8192);
        // A request already smaller than the tier ceiling is never inflated.
        assert_eq!(clamp_ctx_to_available_ram(1024, 1, true), 1024);
        assert_eq!(clamp_ctx_to_available_ram(2048, 64, false), 2048);
    }

    /// Regression test for the RX 5700 XT (8 GB VRAM, 48 GB RAM) partial-offload
    /// context blow-up: when layers spill to CPU, context must stay capped by the
    /// card's fitted window AND system RAM, never inflated to 32,768 from 48 GB RAM.
    #[test]
    fn partial_offload_context_stays_capped_even_with_48gb_system_ram() {
        // 48 GB RAM (40 GB free), partial offload with card_window=4096 -> stays 4096!
        assert_eq!(
            resolve_safe_context_window(32_768, Some(4_096), None, true, 40, false, false),
            4_096
        );
        // Partial offload with 8192 card cap and 40 GB free RAM -> 8192, not 32768.
        assert_eq!(
            resolve_safe_context_window(32_768, Some(8_192), None, true, 40, true, false),
            8_192
        );
        // Partial offload on a RAM-tight machine (1 GB free) respects BOTH card & RAM.
        assert_eq!(
            resolve_safe_context_window(8_192, Some(8_192), None, true, 1, true, false),
            4_096
        );
        // Full offload on a dedicated card is NOT shrunk by small system RAM (5 GB free).
        assert_eq!(
            resolve_safe_context_window(32_768, Some(49_664), None, false, 5, false, false),
            32_768
        );
        // Integrated GPU / CPU (no dedicated card window) still uses RAM tiers.
        assert_eq!(
            resolve_safe_context_window(32_768, None, None, false, 40, false, false),
            32_768
        );
        assert_eq!(
            resolve_safe_context_window(32_768, None, None, false, 6, false, false),
            8_192
        );

        // With no card, the window llama.cpp measured in memory before the load decides,
        // not the bands: free memory after the load already has the engine in it.
        assert_eq!(
            resolve_safe_context_window(131_072, None, Some(32_512), false, 1, true, false),
            32_512
        );
        assert_eq!(
            resolve_safe_context_window(16_384, None, Some(u32::MAX), false, 1, true, false),
            16_384
        );
    }

    /// Auto-Fit Ladder's locked KV mode takes precedence over the generic AMD
    /// Vulkan F16 preference, while respecting explicit `GREENCUBE_KV`, model
    /// safety allowlist, and temporary CPU-only benchmark contexts.
    #[test]
    fn decide_quantized_kv_honours_auto_fit_ladder_lock_and_safety_guards() {
        use crate::runtime::FitKvMode;

        // Rung 2 / Rung 3b locked Q8_0 overrides discrete AMD Vulkan's default F16 preference!
        assert!(decide_quantized_kv(
            None,
            true,
            false,
            FitKvMode::Q8_0,
            false,
            true,
            Some(16_384),
            40,
        ));
        // Rung 1 / Rung 3a locked F16 keeps F16 on AMD Vulkan even at 4096 window / low RAM.
        assert!(!decide_quantized_kv(
            None,
            true,
            false,
            FitKvMode::F16,
            false,
            true,
            Some(4_096),
            2,
        ));
        // FitKvMode::Auto preserves hardware-aware defaults: iGPU -> Q8_0, roomy AMD -> F16.
        assert!(decide_quantized_kv(
            None,
            true,
            false,
            FitKvMode::Auto,
            true,
            false,
            None,
            10,
        ));
        assert!(!decide_quantized_kv(
            None,
            true,
            false,
            FitKvMode::Auto,
            false,
            true,
            Some(32_768),
            40,
        ));
        // Unsupported model architecture NEVER gets Q8_0, even if locked or env-requested.
        assert!(!decide_quantized_kv(
            Some("q8"),
            false,
            false,
            FitKvMode::Q8_0,
            true,
            false,
            Some(8_192),
            4,
        ));
        // Explicit GREENCUBE_KV=f16 overrides ladder Q8_0 for A/B benchmarks.
        assert!(!decide_quantized_kv(
            Some("f16"),
            true,
            false,
            FitKvMode::Q8_0,
            false,
            true,
            Some(16_384),
            40,
        ));
        // Temporary CPU benchmark context ignores the resident GPU model's Q8_0 lock.
        assert!(!decide_quantized_kv(
            None,
            true,
            true,
            FitKvMode::Q8_0,
            false,
            true,
            Some(16_384),
            40,
        ));
        // An NVIDIA card keeps the long window, whichever engine it runs on.
        assert!(decide_quantized_kv(None, true, false, FitKvMode::Auto, false, false, Some(131_072), 40));
        // Sparse MoE drafter policy: prefer sequential MTP over wide DFlash on sparse MoEs,
        // keep DFlash #1 on dense models, and respect GREENCUBE_MTP_PREFER_BLOCK overrides.
        assert!(prefer_block_drafter_for_model(false, false, true, false, None));
        assert!(!prefer_block_drafter_for_model(true, false, true, false, None));
        assert!(prefer_block_drafter_for_model(true, false, true, false, Some("1")));
        assert!(!prefer_block_drafter_for_model(true, true, true, false, Some("1")));
        // MTP placement gate honours the ladder's gpu_mtp_allowed decision,
        // skips cross-device CPU MTP when target is on GPU, and keeps the helper
        // beside an engine that runs on the processor.
        assert_eq!(decide_mtp_placement(true, true), MtpPlacement::Gpu);
        assert_eq!(decide_mtp_placement(true, false), MtpPlacement::Skip);
        assert_eq!(decide_mtp_placement(false, true), MtpPlacement::Cpu);
        assert_eq!(decide_mtp_placement(false, false), MtpPlacement::Cpu);
    }

    #[test]
    fn f16_flash_attention_stays_default_on_cpu_for_igpu_laptops() {
        // Integrated GPU laptop running on CPU must NOT disable flash attention.
        assert_eq!(f16_flash_attention_policy(false, true, true, true, false), None);
        // Same laptop running ON the integrated GPU enables flash attention (+63% prefill on E4B).
        assert_eq!(f16_flash_attention_policy(false, false, true, true, false), Some(1));
        // Discrete AMD Vulkan on GPU disables flash attention; on CPU leaves default.
        assert_eq!(f16_flash_attention_policy(false, false, false, true, false), Some(0));
        assert_eq!(f16_flash_attention_policy(false, true, false, true, false), None);
        // CUDA on GPU forces flash attention ON; NVIDIA Vulkan leaves default.
        assert_eq!(f16_flash_attention_policy(true, false, false, true, true), Some(1));
        assert_eq!(f16_flash_attention_policy(false, false, false, true, true), None);
    }

    /// F16 fallback after Q8_0 failure must halve the window (~same memory
    /// footprint) instead of inflating back to 32,768 F16 tokens, and
    /// `ResidentContext` reuse must not thrash after a step-down or KV fallback.
    #[test]
    fn fallback_cap_and_resident_context_reuse_prevent_thrashing() {
        // Normal F16 path (no prior Q8_0 failure) preserves the full F16 cap.
        assert_eq!(f16_fallback_start(32_768, 32_768, None), 32_768);
        assert_eq!(f16_fallback_start(32_768, 8_192, None), 8_192);
        // After Q8_0 failed starting at 4864, F16 fallback starts at 2432 (not 32768).
        assert_eq!(f16_fallback_start(32_768, 32_768, Some(4_864)), 2_432);
        // Floor stays at MIN_USABLE_CONTEXT (1024).
        assert_eq!(f16_fallback_start(32_768, 32_768, Some(1_024)), 1_024);

        // ResidentContext exact match reuses normally.
        assert!(resident_context_matches(
            1, 4_864, 4_864, true, false, false, 1, 4_864, true, false, false
        ));
        // Stepped-down ResidentContext (requested 4864, got 2432) is reused on the
        // next turn instead of thrashing Vulkan context allocation every message.
        assert!(resident_context_matches(
            1, 2_432, 4_864, true, false, false, 1, 4_864, true, false, false
        ));
        // If memory tightens further so want_window drops below cached n_ctx, rebuild!
        assert!(!resident_context_matches(
            1, 2_432, 4_864, true, false, false, 1, 2_048, true, false, false
        ));
        // Different model, KV request, CPU flag, or MTP state invalidates reuse.
        assert!(!resident_context_matches(
            1, 4_864, 4_864, true, false, false, 2, 4_864, true, false, false
        ));
        assert!(!resident_context_matches(
            1, 4_864, 4_864, true, false, false, 1, 4_864, false, false, false
        ));
        assert!(!resident_context_matches(
            1, 4_864, 4_864, true, false, false, 1, 4_864, true, false, true
        ));
    }

    // Reproduces the flag-#2 crash scenario: on a RAM-tight box the context is
    // clamped (e.g. to 2048) but the caller still requests 8192. A prompt that
    // sits BETWEEN the clamped window and the requested one used to slip past the
    // old `tokens >= n_ctx` guard and crash llama.cpp mid-decode ("failed to find
    // a memory slot"). It must now return the clean prompt-too-long error instead.
    //   $env:GREENCUBE_MODEL_PATH="C:\models\LFM2.5-8B-A1B-Q4_K_M.gguf"
    //   cargo test manual_overflow_returns_clean_error_not_crash -- --ignored --nocapture
    #[test]
    #[ignore]
    fn manual_overflow_returns_clean_error_not_crash() {
        let model_path = std::env::var("GREENCUBE_MODEL_PATH")
            .expect("Set GREENCUBE_MODEL_PATH to the path of your .gguf file");
        crate::engine_backends::ensure_loaded();
        let backend = LlamaBackend::init().expect("backend init");
        let model_params = LlamaModelParams::default();
        let model =
            LlamaModel::load_from_file(&backend, &model_path, &model_params).expect("load model");

        // ~3000+ tokens: above a clamped 2048 window, below the requested 8192.
        let big = "photosynthesis ".repeat(3000);
        // Request 8192; on a RAM-tight box build_ctx_params clamps this below 3000.
        let r = generate_with(&backend, &model, &big, 64, 8192);

        // The crucial property: we got HERE (no abort/panic). And if it errored, it
        // must be the clean guard error — never the decode crash.
        match r {
            Ok(out) => println!(
                "(RAM was ample, clamp not triggered — generated {} chars)",
                out.len()
            ),
            Err(e) => {
                let m = e.to_string();
                println!("OVERFLOW -> {m}");
                assert!(
                    m.to_lowercase().contains("too long"),
                    "expected the clean prompt-too-long error, got: {m}"
                );
                assert!(
                    !m.to_lowercase().contains("forward pass"),
                    "decode crash leaked past the guard: {m}"
                );
            }
        }
    }

    // Run with:
    //   $env:GREENCUBE_MODEL_PATH="C:\models\Qwen3-14B-Q4_K_M.gguf"
    //   cargo test test_basic_inference -- --ignored --nocapture
    #[test]
    #[ignore]
    fn test_basic_inference() {
        let model_path = std::env::var("GREENCUBE_MODEL_PATH")
            .expect("Set GREENCUBE_MODEL_PATH to the path of your .gguf file");

        let result = generate(&model_path, "The capital of France is", 20);

        assert!(result.is_ok(), "Inference failed: {:?}", result.err());
        let text = result.unwrap();
        println!("\n--- Model output ---\n{}\n--------------------", text);
        assert!(!text.is_empty(), "Expected non-empty output");
    }
}

#[cfg(test)]
mod forced_artifact_grammar_tests {
    use super::forced_artifact_grammar;

    #[test]
    fn the_forced_grammar_allows_only_the_asked_kind_and_the_closing_tag() {
        let grammar = forced_artifact_grammar("quiz", None);
        assert!(grammar.starts_with("root ::= quiz \"</greencube_artifact>\""), "{grammar}");
        assert_eq!(grammar.matches("root ::=").count(), 1);
        assert!(grammar.contains("quiz ::="));
        assert!(grammar.contains("string ::="));
    }

    #[test]
    fn a_count_makes_exactly_that_many_items() {
        let grammar = forced_artifact_grammar("flashcards", Some(3));
        let line = grammar.lines().find(|line| line.starts_with("flashcards ::=")).unwrap();
        assert_eq!(line.matches(" card ").count() + line.matches(" card\"").count(), 3, "{line}");
        assert!(!line.contains(")*"), "{line}");
        // No number asked: 5 to 15.
        for (kind, item) in [("flashcards", "card"), ("quiz", "question")] {
            let grammar = forced_artifact_grammar(kind, None);
            let line = grammar.lines().find(|line| line.starts_with(&format!("{kind} ::="))).unwrap();
            assert!(line.contains(&format!("{item} (\",\" {item}){{4,14}}")), "{line}");
        }
    }

    #[test]
    fn a_table_has_a_cell_for_every_column() {
        let grammar = forced_artifact_grammar("table", Some(2));
        let rule = |name: &str| grammar.lines().find(|line| line.starts_with(&format!("{name} ::="))).unwrap_or_else(|| panic!("{name}: {grammar}")).to_string();
        assert_eq!(rule("table"), r#"table ::= "{\"type\":\"table\",\"title\":" celltext ",\"columns\":[" celltext columns1"#);
        assert_eq!(rule("columns3"), r#"columns3 ::= "],\"rows\":[" (row3 "," row3 | row4 "," row4) "]}" | "," celltext columns4"#);
        assert_eq!(rule("row3"), r#"row3 ::= "[" celltext "," celltext "," celltext "]""#);
        assert!(!rule("columns14").contains("columns15") && !grammar.contains("row ::="), "the widest table");
        let open = forced_artifact_grammar("table", None);
        assert!(open.contains(r#"(row2 ("," row2){0,59} | row3 ("," row3){0,59}) "]}""#), "{open}");
    }

    #[test]
    fn a_forced_question_has_four_choices_and_an_answer_among_them() {
        let grammar = forced_artifact_grammar("quiz", Some(2));
        let line = grammar.lines().find(|line| line.starts_with("question ::=")).unwrap();
        assert!(line.contains("[0-3]"), "{line}");
        assert!(!line.contains(" int"), "{line}");
    }

    /// No formula loop, no rambling: a card's text has no backslash and at
    /// most 300 characters (E2B, 2026-10-14).
    #[test]
    fn card_text_is_plain_and_short_in_the_forced_grammar() {
        let grammar = forced_artifact_grammar("quiz", Some(2));
        let question = grammar.lines().find(|line| line.starts_with("question ::=")).unwrap();
        assert!(question.contains(" cardtext") && !question.contains(" string"), "{question}");
        assert!(grammar.contains("cardtext ::= \"\\\"\" cardchar{1,300} \"\\\"\""), "{grammar}");
        let cardchar = grammar.lines().find(|line| line.starts_with("cardchar ::= [^")).unwrap();
        assert!(cardchar.contains("{}") && cardchar.contains('<') && cardchar.matches('\\').count() >= 2, "{cardchar}");
        // Documents keep their formatting.
        let document = forced_artifact_grammar("document", None);
        assert!(document.lines().any(|line| line.starts_with("document ::=") && line.contains(" string")));
    }

    /// No text in a deck can run on: titles are held like its points.
    #[test]
    fn a_decks_titles_are_held_in_the_forced_grammar() {
        let grammar = forced_artifact_grammar("slides", None);
        for rule in ["slides ::=", "slide ::=", "fullslide ::="] {
            let line = grammar.lines().find(|line| line.starts_with(rule)).unwrap();
            assert!(!line.contains(" string") && line.contains(" slidetext"), "{line}");
        }
        assert!(grammar.contains("slidetext ::= \"\\\"\" cardchar{1,240} \"\\\"\""), "{grammar}");
        // The opening slide's points are counted too.
        let opening = grammar.lines().find(|line| line.starts_with("slide ::=")).unwrap();
        assert!(opening.contains("slidetext){0,6}") && !opening.contains("slidetext)*"), "{opening}");
        // Every rule named is defined.
        for name in ["slidetext", "cardchar", "fact", "fullslide", "slide"] {
            assert!(grammar.lines().any(|line| line.starts_with(&format!("{name} ::="))), "{name}");
        }
    }

    #[test]
    fn card_text_cannot_hold_brackets_in_the_forced_grammar() {
        let grammar = forced_artifact_grammar("flashcards", Some(2));
        let chars = grammar.lines().find(|line| line.starts_with("char ::=")).unwrap();
        assert!(chars.contains("{}"), "{chars}");
        assert!(chars.contains('<'), "{chars}");
    }

    #[test]
    fn a_document_can_hold_brackets_but_no_tags_in_the_forced_grammar() {
        let grammar = forced_artifact_grammar("document", None);
        assert!(grammar.starts_with("root ::= document "), "{grammar}");
        let chars = grammar.lines().find(|line| line.starts_with("char ::=")).unwrap();
        assert!(!chars.contains("{}") && !chars.contains(r"\["), "{chars}");
        assert!(chars.contains('<'), "{chars}");
        // An unescaped quote inside the text does not end it; only `"}` does.
        let document = grammar.lines().find(|line| line.starts_with("document ::=")).unwrap();
        assert!(document.contains("mdchar") && document.ends_with(r#""\"" " "? "}""#), "{document}");
        // A quote, a space and a brace end it; a quote and a space alone do not.
        assert!(grammar.contains(r#"mdnext ::= [^ }"\\\x00-\x1F<] | " " mdspace"#), "{grammar}");
        // It cannot open in lowercase or close at once, so the field cannot be
        // filled as a flag or with the title alone.
        assert!(document.contains(r##"",\"markdown\":\"" [^a-z"\\\x00-\x20<] mdchar{199,}"##), "{document}");
        assert!(!super::ARTIFACT_GRAMMAR.contains("[^a-z"));
        // A lesson opens with its heading; nothing else changes.
        let lesson = super::forced_lesson_grammar();
        assert!(lesson.contains(r##"",\"markdown\":\"#" mdchar{199,}"##), "{lesson}");
        assert_eq!(lesson.replace(r##"\"#" mdchar"##, r##"\"" [^a-z"\\\x00-\x20<] mdchar"##), grammar);
        assert!(grammar.contains("mdchar ::= char | \"\\\"\" mdnext"), "{grammar}");
    }

    #[test]
    fn goes_back_to_the_furthest_way_point_the_new_prompt_still_shares() {
        use super::way_point_to_use;
        let points = [4_096, 8_192, 12_288];
        assert_eq!(way_point_to_use(&points, 9_000, 0), Some(8_192));
        assert_eq!(way_point_to_use(&points, 8_192, 0), Some(8_192));
        assert_eq!(way_point_to_use(&points, 4_095, 0), None);
        // Not for a handful of tokens more than is already there.
        assert_eq!(way_point_to_use(&points, 9_000, 8_100), None);
        assert_eq!(way_point_to_use(&[], 9_000, 0), None);
    }

    #[test]
    fn gives_up_the_most_crowded_way_point_and_never_the_newest() {
        use super::way_point_to_drop;
        assert_eq!(way_point_to_drop(&[4_096, 8_192, 9_000, 16_384]), Some(1));
        assert_eq!(way_point_to_drop(&[300, 8_192]), Some(0));
        assert_eq!(way_point_to_drop(&[4_096]), None);
        assert_eq!(way_point_to_drop(&[]), None);
    }

    #[test]
    fn one_who_got_the_engine_does_not_hide_another_who_waits() {
        let coding_agent = super::engine_wanted();
        drop(super::engine_wanted());
        assert!(super::someone_waits());
        drop(coding_agent);
    }

    #[test]
    fn a_message_stops_the_steps_being_made_ready() {
        use super::{walk_step_sizes, STEP_SIZES};
        use std::cell::Cell;
        let done = Cell::new(0);
        let step = |size: usize| {
            done.set(size);
            Ok(())
        };
        assert_eq!((walk_step_sizes(STEP_SIZES, || true, step).len(), done.get()), (0, 0));
        assert_eq!((walk_step_sizes(STEP_SIZES, || done.get() == 3, step).len(), done.get()), (3, 3));
        assert_eq!((walk_step_sizes(STEP_SIZES, || false, step).len(), done.get()), (STEP_SIZES, STEP_SIZES));
        assert!(walk_step_sizes(STEP_SIZES, || false, |_| anyhow::bail!("no memory")).is_empty());
    }

    #[test]
    fn a_running_state_copies_only_with_the_whole_engine_on_the_card() {
        use super::copying_pays_with_running_state;
        assert!(copying_pays_with_running_state(Some((33, 33)), false));
        assert!(!copying_pays_with_running_state(Some((33, 33)), true));
        assert!(!copying_pays_with_running_state(Some((20, 33)), false));
        assert!(!copying_pays_with_running_state(Some((0, 33)), false));
        assert!(!copying_pays_with_running_state(None, false));
    }

    #[test]
    fn a_running_state_guesses_only_with_room_to_take_a_whole_guess_back() {
        use super::{can_undo_guesses, PROMPT_LOOKUP_DRAFT};
        assert!(can_undo_guesses(true, 0));
        assert!(can_undo_guesses(false, PROMPT_LOOKUP_DRAFT as u32));
        assert!(!can_undo_guesses(false, PROMPT_LOOKUP_DRAFT as u32 - 1));
        assert!(!can_undo_guesses(false, 0));
    }

    /// Sizes measured on real engines: a few numbers per word are worth it, six whole
    /// copies of a large running state are not.
    #[test]
    fn room_to_take_back_a_guess_must_be_small_next_to_the_engine() {
        use super::step_back_is_cheap;
        const MB: u64 = 1 << 20;
        assert!(step_back_is_cheap(9 * MB, 2_600 * MB));
        assert!(step_back_is_cheap(4 * MB, 1_000 * MB));
        assert!(!step_back_is_cheap(487 * MB, 2_700 * MB));
        // Full 16-word DFlash/DFlash2 rewind room on Qwen 3.5 4B (~25 MB) & LFM3 1.7B (~10 MB).
        assert!(super::block_drafter_step_back_is_cheap(26 * MB, 2_600 * MB));
        assert!(super::block_drafter_step_back_is_cheap(10 * MB, 1_090 * MB));
        assert!(!super::block_drafter_step_back_is_cheap(487 * MB, 2_700 * MB));
    }

    #[test]
    fn prompt_lookup_finds_most_recent_exact_ngram_match() {
        use super::{prompt_lookup_draft, LlamaToken};
        let toks = |xs: &[i32]| xs.iter().copied().map(LlamaToken).collect::<Vec<_>>();
        // Earlier occurrence: [1, 2, 3, 4] -> [10, 11, 12]
        // Later occurrence:   [1, 2, 3, 4] -> [20, 21, 22, 23, 24]
        // Current suffix:     [1, 2, 3] + last_token=4
        let history = toks(&[1, 2, 3, 4, 10, 11, 12, 99, 1, 2, 3, 4, 20, 21, 22, 23, 24, 88, 1, 2, 3]);
        let draft = prompt_lookup_draft(&history, LlamaToken(4), 3, 5, 4);
        assert_eq!(draft, toks(&[20, 21, 22, 23]));
    }

    #[test]
    fn prompt_lookup_falls_back_to_shorter_ngram_and_handles_no_match() {
        use super::{prompt_lookup_draft, LlamaToken};
        let toks = |xs: &[i32]| xs.iter().copied().map(LlamaToken).collect::<Vec<_>>();
        // Only a 3-gram [7, 8, 9] matches, not a 4-gram [6, 7, 8, 9].
        let history = toks(&[50, 7, 8, 9, 30, 31, 6, 7, 8]);
        assert_eq!(prompt_lookup_draft(&history, LlamaToken(9), 4, 5, 4), Vec::<LlamaToken>::new());
        assert_eq!(prompt_lookup_draft(&history, LlamaToken(9), 3, 5, 4), toks(&[30, 31, 6, 7]));
        // No match at all returns empty.
        assert_eq!(prompt_lookup_draft(&history, LlamaToken(999), 3, 5, 4), Vec::<LlamaToken>::new());
        // Pure-KV models rewind freely up to 15 copied tokens; recurrent models use their
        // allocated `n_rs_seq` rollback budget (16 -> 15 copied tokens, clamped to 6..=15).
        assert_eq!(super::prompt_lookup_max_draft(true, 0), 15);
        assert_eq!(super::prompt_lookup_max_draft(false, 0), 6);
        assert_eq!(super::prompt_lookup_max_draft(false, 8), 8);
        assert_eq!(super::prompt_lookup_max_draft(false, 16), 15);
    }

    #[test]
    fn token_hashing_distinguishes_prefix_changes() {
        use super::{hash_tokens, LlamaToken};
        let a = vec![LlamaToken(1), LlamaToken(2), LlamaToken(3)];
        let b = vec![LlamaToken(1), LlamaToken(2), LlamaToken(4)];
        assert_ne!(hash_tokens(&a), hash_tokens(&b));
        assert_eq!(hash_tokens(&a), hash_tokens(&a));
    }

    /// Three chats saved after the instructions pushed them out of the 256 MB, on every
    /// engine with states of 65 MB and more (Qwen3.5 4B, 26 Dec).
    #[test]
    fn the_instructions_in_use_outlast_the_saved_chats() {
        let at = |seconds: u64| std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds);
        let state = |name: &str, megabytes: u64, seconds: u64| (std::path::PathBuf::from(name), megabytes, at(seconds));
        let names = |dropped: Vec<std::path::PathBuf>| dropped.iter().map(|path| path.display().to_string()).collect::<Vec<_>>();
        let saved = vec![state("instr", 74, 1), state("chat0", 80, 2), state("chat1", 82, 3), state("chat2", 78, 4)];
        let in_use = vec![std::path::PathBuf::from("instr")];
        assert_eq!(names(super::states_to_drop(saved.clone(), &in_use, 256)), ["chat0"]);
        // Everything fits: nothing goes.
        assert!(super::states_to_drop(saved.clone(), &in_use, 314).is_empty());
        // Another engine's instructions go by their age, like the chats.
        let mut two = saved;
        two.push(state("other instr", 60, 0));
        assert_eq!(names(super::states_to_drop(two, &in_use, 256)), ["other instr", "chat0"]);
        // The limit holds, also when the instructions alone are over it.
        assert_eq!(names(super::states_to_drop(vec![state("instr", 300, 1), state("chat0", 10, 2)], &in_use, 256)), ["chat0", "instr"]);
    }

    #[test]
    fn token_sidecar_roundtrips_cleanly() {
        use super::{read_token_sidecar, write_token_sidecar, LlamaToken};
        let p = std::env::temp_dir().join("gc_test_sidecar_roundtrip.tok");
        let sample = vec![LlamaToken(1), LlamaToken(42), LlamaToken(99_999), LlamaToken(-5)];
        write_token_sidecar(&p, &sample);
        assert_eq!(read_token_sidecar(&p), Some(sample));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn snapshot_budget_subtracts_replaced_slot() {
        use super::snapshot_fits_budget;
        const MB: usize = 1024 * 1024;
        let (ok, after) = snapshot_fits_budget(172 * MB, 172 * MB, 175 * MB, 1_173 * MB);
        assert!(ok, "replacing the existing 172 MB slot should fit");
        assert_eq!(after, 175 * MB);

        let (ok2, after2) = snapshot_fits_budget(172 * MB, 0, 175 * MB, 1_173 * MB);
        assert!(!ok2);
        assert_eq!(after2, 347 * MB);
    }

    #[test]
    fn bindings_match_the_linked_llama_cpp() {
        let wrong = llama_cpp_2::layout_mismatches();
        assert!(wrong.is_empty(), "update the bindings in vendor/llama-cpp-sys-2/src: {wrong:#?}");
    }

    #[test]
    fn moe_cache_is_opt_in_until_dedicated_gpu_benchmark() {
        use super::moe_cache_bytes_for;
        const MIB: usize = 1024 * 1024;
        // Default OFF when neither env nor runtime auto-fit populated a budget.
        assert_eq!(moe_cache_bytes_for(None, 0, true, false, false, 1_536), 0);
        assert_eq!(moe_cache_bytes_for(None, 0, true, false, false, 768), 0);
        assert_eq!(moe_cache_bytes_for(Some("0"), 4096, true, false, false, 1_536), 0);
        // Runtime auto-fit cache budget applies cleanly when populated.
        assert_eq!(moe_cache_bytes_for(None, 5151, true, false, false, 1_536), 5151 * MIB);
        // Explicit opt-in via GREENCUBE_MOE_CACHE_MIB still overrides cleanly.
        assert_eq!(moe_cache_bytes_for(Some("512"), 4096, true, false, false, 1_536), 512 * MIB);
        assert_eq!(moe_cache_bytes_for(Some("1024"), 0, false, false, false, 0), 1024 * MIB);
    }

    #[test]
    fn universal_companion_discovery_matches_family_size_and_prefers_dflash_on_gpu() {
        use super::speculative_companion_path;
        let root = std::env::temp_dir().join(format!("gc_spec_disc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("MTP")).unwrap();
        std::fs::create_dir_all(root.join("dflash")).unwrap();

        let qwen_target = root.join("Qwen3.5-4B-Q4_K_M.gguf");
        let qwen_mtp = root.join("MTP").join("Qwen3.5-4B-MTP-Q4_K.gguf");
        let qwen_dflash = root.join("dflash").join("Qwen3.5-4B-DFlash-Q8_0.gguf");
        let wrong_size = root.join("MTP").join("mtp-Qwen4-35B-A3B-Q4_K.gguf");
        let gemma_target = root.join("gemma-4-31B-it-Q4_K_M.gguf");
        let gemma_dflash = root.join("gemma-4-31B-it-DFlash-Q8_0.gguf");
        let lfm3_target = root.join("LFM3-1.7B-Q4_K_M.gguf");
        let lfm3_dflash2 = root.join("dflash").join("LFM3-1.7B-DFlash2-Q8_0.gguf");

        for f in [&qwen_target, &qwen_mtp, &qwen_dflash, &wrong_size, &gemma_target, &gemma_dflash, &lfm3_target, &lfm3_dflash2] {
            std::fs::write(f, b"stub").unwrap();
        }

        // GPU prefers DFlash over MTP for Qwen3.5 4B; CPU picks MTP only.
        assert_eq!(
            speculative_companion_path(&qwen_target.to_string_lossy(), true),
            Some(qwen_dflash.clone())
        );
        assert_eq!(
            speculative_companion_path(&qwen_target.to_string_lossy(), false),
            Some(qwen_mtp.clone())
        );
        // Gemma 4 31B and LiquidAI LFM3 1.7B discover their DFlash/DFlash2 companions on GPU, skip on CPU.
        assert_eq!(
            speculative_companion_path(&gemma_target.to_string_lossy(), true),
            Some(gemma_dflash.clone())
        );
        assert_eq!(
            speculative_companion_path(&gemma_target.to_string_lossy(), false),
            None
        );
        assert_eq!(
            speculative_companion_path(&lfm3_target.to_string_lossy(), true),
            Some(lfm3_dflash2.clone())
        );
        assert_eq!(
            speculative_companion_path(&lfm3_target.to_string_lossy(), false),
            None
        );
        // Unmatched size never steals a different model's drafter.
        let orphan = root.join("Qwen3.5-9B-Q4_K_M.gguf");
        std::fs::write(&orphan, b"stub").unwrap();
        assert_eq!(speculative_companion_path(&orphan.to_string_lossy(), true), None);

        // Dotless real Hugging Face filenames (e.g. `qwen35-4b-dflash-Q4_K_M.gguf`,
        // `gemma4-26b-a4b-it-dflash-Q4_K_M.gguf`) match their dotted targets and prefer Q4 over Q8.
        let qwen_dflash_q4 = root.join("dflash").join("qwen35-4b-dflash-Q4_K_M.gguf");
        let gemma26_target = root.join("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf");
        let gemma26_dflash = root.join("dflash").join("gemma4-26b-a4b-it-dflash-Q4_K_M.gguf");
        let lfm3_dflash2_q4 = root.join("dflash").join("LFM3-1.7B-DFlash2-Q4_0.gguf");
        for f in [&qwen_dflash_q4, &gemma26_target, &gemma26_dflash, &lfm3_dflash2_q4] {
            std::fs::write(f, b"stub").unwrap();
        }
        assert_eq!(
            speculative_companion_path(&qwen_target.to_string_lossy(), true),
            Some(qwen_dflash_q4)
        );
        assert_eq!(
            speculative_companion_path(&gemma26_target.to_string_lossy(), true),
            Some(gemma26_dflash)
        );
        assert_eq!(
            speculative_companion_path(&lfm3_target.to_string_lossy(), true),
            Some(lfm3_dflash2_q4)
        );
        // Muse Glimmer 1.5 30B matches its Unsloth DFlash helper on GPU.
        let glimmer_target = root.join("Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf");
        let glimmer_dflash = root.join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        std::fs::write(&glimmer_target, b"stub").unwrap();
        std::fs::write(&glimmer_dflash, b"stub").unwrap();
        assert_eq!(
            speculative_companion_path(&glimmer_target.to_string_lossy(), true),
            Some(glimmer_dflash)
        );
        assert_eq!(speculative_companion_path(&glimmer_target.to_string_lossy(), false), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn block_drafter_classification_and_output_limits_roundtrip() {
        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::speculative::SpeculativeKind;

        assert!(SpeculativeKind::DFlash.is_block_drafter());
        assert!(SpeculativeKind::DFlash2.is_block_drafter());
        assert!(SpeculativeKind::DSpark.is_block_drafter());
        assert!(SpeculativeKind::LiliCorr.is_block_drafter());
        assert!(!SpeculativeKind::Mtp.is_block_drafter());
        assert!(!SpeculativeKind::Eagle3.is_block_drafter());
        assert!(!SpeculativeKind::Simple.is_block_drafter());

        assert!(SpeculativeKind::Mtp.needs_mtp_context());
        assert!(!SpeculativeKind::DFlash.needs_mtp_context());
        assert!(!SpeculativeKind::Eagle3.needs_mtp_context());

        let params = LlamaContextParams::default()
            .with_n_rs_seq(0)
            .with_n_outputs_max(16)
            .with_n_outputs_max_per_seq(16);
        assert_eq!(params.n_rs_seq(), 0);
        assert_eq!(params.n_outputs_max(), 16);
        assert_eq!(params.n_outputs_max_per_seq(), 16);
    }

    #[test]
    fn moe_cache_cpu_share_and_in_graph_draft_depth_cap() {
        use super::{effective_speculative_n_max, moe_cache_cpu_share_for};
        assert_eq!(moe_cache_cpu_share_for(None), 0.0);
        assert_eq!(moe_cache_cpu_share_for(Some("0.25")), 0.25);
        assert_eq!(moe_cache_cpu_share_for(Some("2.0")), 1.0);
        assert_eq!(moe_cache_cpu_share_for(Some("-0.5")), 0.0);
        assert_eq!(moe_cache_cpu_share_for(Some("NaN")), 0.0);

        // Without MoE cache, full draft depth is preserved.
        assert_eq!(effective_speculative_n_max(16, 0), 16);
        assert_eq!(effective_speculative_n_max(8, 0), 8);
        // With MoE cache active, draft depth clamps to <= 5 so verify batch <= 6 <= max_in_graph(8).
        assert_eq!(effective_speculative_n_max(16, 4096), 5);
        assert_eq!(effective_speculative_n_max(3, 4096), 3);
    }

    #[test]
    fn side_call_preserves_long_resident_context_without_affecting_followups() {
        use llama_cpp_2::token::LlamaToken;
        use super::{ephemeral_side_window, should_preserve_resident_for_side_call};
        let live: Vec<LlamaToken> = (0..12_000).map(LlamaToken).collect();
        // Short unrelated title-generation call after a 12k coding-agent turn.
        let title_prompt: Vec<LlamaToken> = (90_000..90_180).map(LlamaToken).collect();
        assert!(should_preserve_resident_for_side_call(&live, &title_prompt, 64));
        assert_eq!(ephemeral_side_window(title_prompt.len(), 64), 1_024);
        assert_eq!(ephemeral_side_window(900, 1_500), 2_656);

        // A continuation sharing the 12k prefix must reuse ResidentContext, never a side call.
        let mut followup: Vec<LlamaToken> = (0..600).map(LlamaToken).collect();
        followup.push(LlamaToken(99_999));
        assert!(!should_preserve_resident_for_side_call(&live, &followup, 512));

        // A long brand-new conversation (> 1024 prompt tokens) legitimately replaces ResidentContext.
        let new_long_chat: Vec<LlamaToken> = (50_000..52_000).map(LlamaToken).collect();
        assert!(!should_preserve_resident_for_side_call(&live, &new_long_chat, 512));

        // A short existing ResidentContext (< 2048 tokens) does not need side-call protection.
        let short_live: Vec<LlamaToken> = (0..500).map(LlamaToken).collect();
        assert!(!should_preserve_resident_for_side_call(&short_live, &title_prompt, 64));

        // Large max_tokens that cannot fit inside the 4096 side-context ceiling stays on ResidentContext.
        assert!(!should_preserve_resident_for_side_call(&live, &title_prompt, 4_096));
    }

    #[test]
    fn sliding_window_and_recurrent_models_both_enable_lightweight_way_points() {
        use super::should_use_way_points;
        assert!(!should_use_way_points(false, false, Some(1024)));
        assert!(!should_use_way_points(true, true, None));
        // Recurrent / hybrid models (e.g. Qwen 3.5) cannot rewind KV directly.
        assert!(should_use_way_points(true, false, None));
        // Sliding-window models (e.g. Gemma 4 E4B) need PARTIAL_ONLY way points
        // so Turn 2+ reuses the prefix even when RAM is too tight for a 230 MB full snapshot.
        assert!(should_use_way_points(true, true, Some(1024)));
    }

    #[test]
    fn cpu_block_drafter_gate_requires_12gb_ram_and_respects_override() {
        use super::allow_cpu_block_drafters;
        let gib = 1024 * 1024 * 1024u64;
        assert!(!allow_cpu_block_drafters(8 * gib, None));
        assert!(allow_cpu_block_drafters(12 * gib, None));
        assert!(allow_cpu_block_drafters(16 * gib, None));
        assert!(!allow_cpu_block_drafters(32 * gib, Some("0")));
        assert!(allow_cpu_block_drafters(8 * gib, Some("1")));
    }

    #[test]
    fn static_agent_prefix_hint_matches_exact_prefix_and_survives_side_calls() {
        use llama_cpp_2::token::LlamaToken;
        use super::{remember_static_agent_prefix, take_static_agent_prefix};

        let static_prefix: Vec<LlamaToken> = (1..=600).map(LlamaToken).collect();
        let mut full_prompt = static_prefix.clone();
        full_prompt.extend((9000..9040).map(LlamaToken));
        let unrelated_side_call: Vec<LlamaToken> = (70_000..70_050).map(LlamaToken).collect();

        // Short prefixes below MIN_AGENT_PREFIX_TOKENS are ignored.
        remember_static_agent_prefix(&static_prefix[..128]);
        assert_eq!(take_static_agent_prefix(&full_prompt), None);

        // A valid >= 512 prefix survives an unrelated side call and is consumed by the real prompt.
        remember_static_agent_prefix(&static_prefix);
        assert_eq!(take_static_agent_prefix(&unrelated_side_call), None);
        assert_eq!(take_static_agent_prefix(&full_prompt), Some(600));
        // Consumed once.
        assert_eq!(take_static_agent_prefix(&full_prompt), None);
    }

    #[test]
    fn step_back_room_unlocks_cpu_dflash_on_hybrid_models() {
        use super::should_request_step_back_room;
        // Pure-KV models already rewind natively -> never need extra n_rs_seq slots.
        assert!(!should_request_step_back_room(true, true, true, true, true, true));
        // Hybrid model on CPU with compact DFlash enabled (e.g. Qwen3.5 4B on 16 GB laptop)
        // MUST allocate step-back room even though `auto_pays` (GPU-only PLD) is false.
        assert!(should_request_step_back_room(false, false, true, false, true, false));
        // Hybrid model on CPU with CPU DFlash disabled stays at 0.
        assert!(!should_request_step_back_room(false, false, true, false, false, false));
        // Hybrid model with built-in NextN MTP (e.g. Qwen4 35B) always requests room.
        assert!(should_request_step_back_room(false, true, false, false, false, false));
    }

    #[test]
    fn preferred_batch_sizes_scale_from_laptops_and_4gb_to_48gb_gpus() {
        use super::preferred_batch_sizes;
        // CPU, integrated GPUs, and 4-8 GB cards stay lean at (2048, 512).
        assert_eq!(preferred_batch_sizes(16_384, 0, true), (2048, 512));
        assert_eq!(preferred_batch_sizes(16_384, 24, true), (2048, 512));
        assert_eq!(preferred_batch_sizes(16_384, 4, false), (2048, 512));
        assert_eq!(preferred_batch_sizes(16_384, 6, false), (2048, 512));
        assert_eq!(preferred_batch_sizes(16_384, 8, false), (2048, 512));
        // 12-16 GB discrete GPUs double micro-batch to (2048, 1024).
        assert_eq!(preferred_batch_sizes(16_384, 12, false), (2048, 1024));
        assert_eq!(preferred_batch_sizes(16_384, 16, false), (2048, 1024));
        // 20-48 GB discrete GPUs scale to (4096, 2048) for Tensor Core prefill throughput.
        assert_eq!(preferred_batch_sizes(32_768, 24, false), (4096, 2048));
        assert_eq!(preferred_batch_sizes(32_768, 32, false), (4096, 2048));
        assert_eq!(preferred_batch_sizes(32_768, 48, false), (4096, 2048));
        // Small context windows clamp safely.
        assert_eq!(preferred_batch_sizes(1024, 48, false), (1024, 1024));
    }

    #[test]
    fn token_sidecar_roundtrip_for_agent_lcp() {
        use llama_cpp_2::token::LlamaToken;
        use super::{read_token_sidecar, write_token_sidecar};
        let path = std::env::temp_dir().join(format!("greencube-agent-lcp-{}.tok", std::process::id()));
        let tokens: Vec<LlamaToken> = (100..700).map(LlamaToken).collect();
        write_token_sidecar(&path, &tokens);
        assert_eq!(read_token_sidecar(&path), Some(tokens));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn agent_prefix_plan_discovers_invariant_boundary_for_swa_and_hybrid_models() {
        use super::{plan_agent_disk_match, AgentPrefixPlan};
        // Exact prefix match works across ALL architectures (Pure-KV, SWA Gemma 4, Hybrid Qwen 3.5).
        assert_eq!(plan_agent_disk_match(2725, 2725, 0, true, false), AgentPrefixPlan::LoadExact);
        assert_eq!(plan_agent_disk_match(2725, 2725, 0, true, true), AgentPrefixPlan::LoadExact);
        assert_eq!(plan_agent_disk_match(2725, 2725, 0, false, false), AgentPrefixPlan::LoadExact);
        // Never downgrade a longer live prefix.
        assert_eq!(plan_agent_disk_match(2725, 2725, 2800, true, true), AgentPrefixPlan::None);
        // Dynamic-tail divergence: Pure-KV restores immediately via LCP rewind.
        assert_eq!(
            plan_agent_disk_match(2725, 2744, 0, true, false),
            AgentPrefixPlan::LoadLcp
        );
        // Dynamic-tail divergence on SWA (Gemma 4) or Hybrid (Qwen 3.5 / 4): discovers exact
        // invariant boundary so Session 3+ hits zero-rewind exact restore!
        assert_eq!(
            plan_agent_disk_match(2725, 2744, 0, true, true),
            AgentPrefixPlan::DiscoverInvariant { invariant_len: 2725 }
        );
        assert_eq!(
            plan_agent_disk_match(2725, 2744, 0, false, false),
            AgentPrefixPlan::DiscoverInvariant { invariant_len: 2725 }
        );
        // Short common prefixes below MIN_AGENT_PREFIX_TOKENS are ignored.
        assert_eq!(plan_agent_disk_match(128, 2744, 0, true, true), AgentPrefixPlan::None);
    }

    #[test]
    fn prompt_lookup_index_finds_matches_beyond_8k_tokens_and_prefers_longest_ngram() {
        use llama_cpp_2::token::LlamaToken;
        use super::PromptLookupIndex;
        let toks = |xs: &[i32]| xs.iter().copied().map(LlamaToken).collect::<Vec<_>>();

        // Build a 30,000-token history with a unique 6-gram at position 500 (well beyond old 8,192 cap).
        let mut history: Vec<LlamaToken> = (10_000..40_000).map(LlamaToken).collect();
        let needle = toks(&[42, 43, 44, 45, 46, 47, 777, 778, 779, 780]);
        for (i, t) in needle.iter().enumerate() {
            history[500 + i] = *t;
        }
        // Also place a shorter 4-gram match closer to the end to verify 6-gram wins over 4-gram.
        let shorter = toks(&[99, 98, 44, 45, 46, 47, 888, 889]);
        for (i, t) in shorter.iter().enumerate() {
            history[29_500 + i] = *t;
        }
        // Trailing prefix [42, 43, 44, 45, 46] + last_token=47 -> 6-gram match at 505 -> drafts [777..780].
        history.extend(toks(&[42, 43, 44, 45, 46]));
        let mut idx = PromptLookupIndex::new(history.len());
        let draft = idx.draft(&history, LlamaToken(47), 4, 6, 4);
        assert_eq!(draft, toks(&[777, 778, 779, 780]));

        // With only a 4-gram match ([1, 2, 44, 45, 46] + 47), picks the most recent 4-gram at 29_505 -> [888, 889].
        history.extend(toks(&[1, 2, 44, 45, 46]));
        let draft4 = idx.draft(&history, LlamaToken(47), 4, 6, 2);
        assert_eq!(draft4, toks(&[888, 889]));
        // 5-gram minimum rejects the 4-gram-only match cleanly.
        assert!(idx.draft(&history, LlamaToken(47), 5, 6, 2).is_empty());
    }

    #[test]
    fn foreground_prefill_chunk_matches_gpu_tier_and_moe_cache_ubatch() {
        use super::foreground_prefill_chunk;
        // Laptops, iGPUs, and 4-10 GB dense GPUs stay at 512 for responsive Stop.
        assert_eq!(foreground_prefill_chunk(16_384, 0, true, false, None), 512);
        assert_eq!(foreground_prefill_chunk(16_384, 0, false, false, None), 512);
        assert_eq!(foreground_prefill_chunk(16_384, 4, false, false, None), 512);
        assert_eq!(foreground_prefill_chunk(16_384, 8, false, false, None), 512);
        // 12-16 GB dense GPUs unlock 1024-token chunks matching their n_ubatch.
        assert_eq!(foreground_prefill_chunk(16_384, 12, false, false, None), 1024);
        assert_eq!(foreground_prefill_chunk(16_384, 16, false, false, None), 1024);
        // 20-48 GB dense GPUs unlock 2048-token chunks.
        assert_eq!(foreground_prefill_chunk(32_768, 24, false, false, None), 2048);
        assert_eq!(foreground_prefill_chunk(32_768, 48, false, false, None), 2048);
        // `-cmoe` MoEs on ANY 8-48 GB GPU unlock 2048-token chunks (4x fewer PCIe expert sweeps).
        assert_eq!(foreground_prefill_chunk(16_384, 8, false, true, None), 2048);
        assert_eq!(foreground_prefill_chunk(16_384, 12, false, true, None), 2048);
        // Explicit tuning override is honored cleanly.
        assert_eq!(foreground_prefill_chunk(16_384, 8, false, false, Some(1024)), 1024);
    }

    #[test]
    fn redundant_agent_and_chat_disk_writes_are_skipped_cleanly() {
        use super::{should_save_static_agent_prefix, should_skip_redundant_disk_chat};
        // Session 1 cold (reused = 0) saves the baseline static agent prefix.
        assert!(should_save_static_agent_prefix(2753, 0));
        // Session 3+ after invariant prefix hit (2720/2760 = 98.6% covered) skips redundant per-tail SSD write.
        assert!(!should_save_static_agent_prefix(2760, 2720));
        // Large new toolset expansion (+2,800 new static tokens) still persists.
        assert!(should_save_static_agent_prefix(5520, 2720));

        // Turn 1 short reply right after saving agent prefix skips duplicate 130 MB chat_s0 write.
        assert!(should_skip_redundant_disk_chat(Some(2753), 2840));
        // Long reply (+400 tokens) or ordinary chat (None) still persists chat_s0.
        assert!(!should_skip_redundant_disk_chat(Some(2753), 3200));
        assert!(!should_skip_redundant_disk_chat(None, 2840));
    }

    #[test]
    fn wave5_gpu_sampling_pld_dflash_and_disk_chat_throttling_rules() {
        use super::{
            pld_overrides_active_block, should_attach_gpu_sampler,
            should_skip_throttled_disk_chat, should_use_half_block_dflash, LlamaContextParams,
            SamplingProfile,
        };
        // GPU transactional backend sampling attaches only on GPU without grammar or penalties.
        assert!(should_attach_gpu_sampler(true, false, false, false));
        assert!(!should_attach_gpu_sampler(false, false, false, false));
        assert!(!should_attach_gpu_sampler(true, true, false, false));
        assert!(!should_attach_gpu_sampler(true, false, true, false));
        assert!(!should_attach_gpu_sampler(true, false, false, true));

        // Official zero-penalty recipes unlock GPU backend sampling on Gemma 4 & Qwen 3.5/4.
        assert!(!SamplingProfile::for_architecture("gemma4").has_penalties());
        assert!(!SamplingProfile::for_architecture("qwen35").has_penalties());
        assert!(!SamplingProfile::for_architecture("muse").has_penalties());
        assert!(SamplingProfile::for_architecture("gemma4").against_loops().has_penalties());

        // Half-block DFlash activates on MoEs and non-CUDA discrete GPUs (Vulkan), while
        // dense CUDA GPUs stay full-15 and CPUs rest cleanly without half-block probes.
        assert!(should_use_half_block_dflash(true, false, true));
        assert!(should_use_half_block_dflash(true, true, false));
        assert!(!should_use_half_block_dflash(false, true, false));
        assert!(should_use_half_block_dflash(false, false, false));
        assert!(!should_use_half_block_dflash(false, false, true));

        // Helper context params must always clear inherited target MoE cache settings.
        let target_moe_params = LlamaContextParams::default()
            .with_moe_cache_size(8 * 1024 * 1024 * 1024)
            .with_moe_cache_cpu_share(0.25);
        let helper_params = super::helper_params_for_kind(
            target_moe_params,
            8_192,
            true,
            llama_cpp_2::speculative::SpeculativeKind::Mtp,
            32,
            false,
        );
        assert_eq!(helper_params.moe_cache_size(), 0);
        assert_eq!(helper_params.moe_cache_cpu_share(), 0.0);

        // Strict 6-8 gram Prompt Lookup bypasses active DFlash only for >= 8 verbatim tokens.
        assert!(pld_overrides_active_block(true, 15, 15));
        assert!(pld_overrides_active_block(true, 8, 15));
        assert!(!pld_overrides_active_block(true, 7, 15));
        assert!(!pld_overrides_active_block(true, 10, 6));
        assert!(!pld_overrides_active_block(false, 15, 15));

        // Multi-turn disk chat throttling skips <1,024-token rewrites on the same conversation,
        // but writes immediately on new/shorter chats, model/window swaps, or >=1,024-token growth.
        assert!(!should_skip_throttled_disk_chat(None, 1, 8192, 1200));
        assert!(should_skip_throttled_disk_chat(Some((1, 8192, 1200)), 1, 8192, 1600));
        assert!(!should_skip_throttled_disk_chat(Some((1, 8192, 1200)), 1, 8192, 2224));
        assert!(!should_skip_throttled_disk_chat(Some((1, 8192, 1200)), 1, 8192, 900));
        assert!(!should_skip_throttled_disk_chat(Some((1, 8192, 1200)), 2, 8192, 1400));
        assert!(!should_skip_throttled_disk_chat(Some((1, 8192, 1200)), 1, 16384, 1400));
    }
}
