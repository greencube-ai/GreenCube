//! Experimental wrappers for llama.cpp speculative decoding helpers.

use crate::context::LlamaContext;
use crate::llama_batch::LlamaBatch;
use crate::model::LlamaModel;
use crate::ptr::Ptr;
use crate::status_is_ok;
use crate::token::LlamaToken;
use std::ffi::CString;
use std::path::Path;

/// Speculative decoding method supported by llama.cpp's common speculative layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SpeculativeKind {
    /// Standalone small draft model with matching vocabulary.
    Simple = 0,
    /// Multi-Token Prediction (MTP) shared-KV companion head (Gemma 4, Qwen 3.5/4).
    Mtp = 1,
    /// DFlash block-diffusion parallel drafter.
    DFlash = 2,
    /// DFlash2 block-diffusion drafter with selector.
    DFlash2 = 3,
    /// DSpark (DFlash + Markov head).
    DSpark = 4,
    /// LiliCorr (DFlash + scorer).
    LiliCorr = 5,
    /// EAGLE-3 hidden-state draft head.
    Eagle3 = 6,
}

impl SpeculativeKind {
    /// Read the draft GGUF header metadata to determine the matching speculative method,
    /// with a filename fallback for MTP drafters (such as Gemma 4 MTP) whose GGUF tensor
    /// names do not match llama.cpp's Qwen/DeepSeek `nextn.eh_proj.weight` heuristic.
    #[must_use]
    pub fn infer_from_gguf(draft_path: &Path) -> Self {
        let code = draft_path
            .to_str()
            .and_then(|raw| CString::new(raw).ok())
            .map_or(0, |c_path| unsafe {
                llama_cpp_sys_2::llama_rs_speculative_kind_from_gguf(c_path.as_ptr())
            });
        let fname = draft_path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        Self::from_code_or_filename(code, &fname)
    }

    #[must_use]
    fn from_code_or_filename(code: i32, lower_filename: &str) -> Self {
        match code {
            1 => Self::Mtp,
            2 => Self::DFlash,
            3 => Self::DFlash2,
            4 => Self::DSpark,
            5 => Self::LiliCorr,
            6 => Self::Eagle3,
            _ => {
                if lower_filename.contains("dflash2") {
                    Self::DFlash2
                } else if lower_filename.contains("dflash") {
                    Self::DFlash
                } else if lower_filename.contains("dspark") {
                    Self::DSpark
                } else if lower_filename.contains("lilicorr") {
                    Self::LiliCorr
                } else if lower_filename.contains("eagle3") || lower_filename.contains("eagle-3") {
                    Self::Eagle3
                } else if lower_filename.starts_with("mtp-")
                    || lower_filename.starts_with("mtp_")
                    || lower_filename.contains("-mtp-")
                    || lower_filename.contains("-mtp.")
                    || lower_filename.contains("_mtp_")
                    || lower_filename.contains("_mtp.")
                {
                    Self::Mtp
                } else {
                    Self::Simple
                }
            }
        }
    }

    /// True when target and draft models share a compatible vocabulary.
    #[must_use]
    pub fn is_compatible(target: &LlamaModel, draft: &LlamaModel) -> bool {
        unsafe {
            llama_cpp_sys_2::llama_rs_speculative_are_compatible(
                target.model.as_ptr(),
                draft.model.as_ptr(),
            )
        }
    }

    /// True when the draft context must be created with `LlamaContextType::Mtp`.
    #[must_use]
    pub const fn needs_mtp_context(self) -> bool {
        matches!(self, Self::Mtp)
    }

    /// True for parallel block-diffusion drafters (`DFlash` family) that decode a full block
    /// of tokens in a single forward pass and sample every block position on the backend.
    #[must_use]
    pub const fn is_block_drafter(self) -> bool {
        matches!(
            self,
            Self::DFlash | Self::DFlash2 | Self::DSpark | Self::LiliCorr
        )
    }

    /// Short human-readable label for logs.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Simple => "draft-simple",
            Self::Mtp => "draft-mtp",
            Self::DFlash => "draft-dflash",
            Self::DFlash2 => "draft-dflash2",
            Self::DSpark => "draft-dspark",
            Self::LiliCorr => "draft-lilicorr",
            Self::Eagle3 => "draft-eagle3",
        }
    }
}

/// Parameters for same-model MTP speculative decoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpSpeculativeParams {
    /// Maximum number of draft tokens to propose.
    pub n_max: i32,
    /// Minimum number of draft tokens required before returning a draft.
    pub n_min: i32,
    /// Minimum draft probability accepted by llama.cpp's MTP drafter.
    pub p_min: f32,
}

impl Default for MtpSpeculativeParams {
    fn default() -> Self {
        Self {
            n_max: 3,
            n_min: 0,
            p_min: 0.0,
        }
    }
}

/// Errors returned by the MTP speculative wrapper.
#[derive(Debug, Eq, PartialEq, thiserror::Error)]
pub enum MtpSpeculativeError {
    /// Invalid parameters were provided.
    #[error("invalid MTP speculative parameters")]
    InvalidParams,
    /// llama.cpp returned a null speculative handle.
    #[error("llama.cpp failed to initialize MTP speculative decoding")]
    InitFailed,
    /// llama.cpp rejected a wrapper call.
    #[error("llama.cpp MTP speculative call failed with status {0}")]
    Status(i32),
    /// The draft output exceeded the caller-provided bound.
    #[error("llama.cpp MTP draft exceeded configured maximum")]
    DraftOverflow,
}

/// RAII owner for a same-model MTP speculative context.
///
/// This wrapper currently binds llama.cpp's speculative state to sequence 0.
/// Batches passed to [`Self::process`] must therefore contain only sequence 0.
#[derive(Debug)]
pub struct MtpSpeculative<'model> {
    raw: Ptr<llama_cpp_sys_2::llama_rs_mtp_speculative>,
    // Drop `draft_context` BEFORE `target_context`: shared-KV drafters (e.g. Gemma 4)
    // hold `ctx_other = target_context` and must be freed while `target_context` is still alive.
    draft_context: LlamaContext<'model>,
    target_context: LlamaContext<'model>,
    kind: SpeculativeKind,
    n_max: usize,
}

// SAFETY: Similar to `LlamaContext`; not bound to any particular thread, but
// also cannot be used from multiple threads at a time.
unsafe impl Send for MtpSpeculative<'_> {}

impl<'model> MtpSpeculative<'model> {
    /// Create a new MTP speculative helper from a target context and an MTP
    /// draft context.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters are invalid or llama.cpp cannot
    /// initialize the speculative implementation for the loaded model.
    pub fn new(
        target_context: LlamaContext<'model>,
        draft_context: LlamaContext<'model>,
        params: MtpSpeculativeParams,
    ) -> Result<Self, MtpSpeculativeError> {
        Self::new_with_kind(target_context, draft_context, SpeculativeKind::Mtp, params)
    }

    /// Create a universal speculative helper (`Mtp`, `DFlash`, `DFlash2`, `Eagle3`, `Simple`, etc.)
    /// from a target context and a draft context.
    ///
    /// # Errors
    ///
    /// Returns an error if parameters are invalid, vocabularies are incompatible, or llama.cpp
    /// cannot initialize the requested speculative implementation.
    pub fn new_with_kind(
        mut target_context: LlamaContext<'model>,
        mut draft_context: LlamaContext<'model>,
        kind: SpeculativeKind,
        params: MtpSpeculativeParams,
    ) -> Result<Self, MtpSpeculativeError> {
        if params.n_max <= 0 || params.n_min < 0 || params.n_min > params.n_max {
            return Err(MtpSpeculativeError::InvalidParams);
        }
        let n_max =
            usize::try_from(params.n_max).map_err(|_| MtpSpeculativeError::InvalidParams)?;

        let raw = unsafe {
            llama_cpp_sys_2::llama_rs_speculative_init_ex(
                target_context.context.as_mut_ptr(),
                draft_context.context.as_mut_ptr(),
                kind as i32,
                params.n_max,
                params.n_min,
                params.p_min,
            )
        };
        let raw = Ptr::new(raw).ok_or(MtpSpeculativeError::InitFailed)?;

        Ok(Self {
            raw,
            target_context,
            draft_context,
            kind,
            n_max,
        })
    }

    /// The speculative decoding method active on this wrapper.
    #[must_use]
    pub const fn kind(&self) -> SpeculativeKind {
        self.kind
    }

    /// Access the target context.
    #[must_use]
    pub fn target_context(&self) -> &LlamaContext<'model> {
        &self.target_context
    }

    /// Access the target context for decode and cache rollback operations.
    pub fn target_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.target_context
    }

    /// Access the draft context for cache rollback operations.
    pub fn draft_context_mut(&mut self) -> &mut LlamaContext<'model> {
        &mut self.draft_context
    }

    /// Begin a new generation from the given prompt tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn begin(&mut self, prompt_tokens: &[LlamaToken]) -> Result<(), MtpSpeculativeError> {
        let prompt = tokens_to_raw(prompt_tokens);
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_begin(
                self.raw.as_mut_ptr(),
                prompt.as_ptr(),
                prompt.len(),
            )
        };
        status_to_result(status)
    }

    /// Process a batch that was just decoded by the target context.
    ///
    /// The batch must contain token input for sequence 0 only.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp cannot update the MTP draft context.
    pub fn process(&mut self, batch: &LlamaBatch<'_>) -> Result<(), MtpSpeculativeError> {
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_process(
                self.raw.as_mut_ptr(),
                std::ptr::from_ref(&batch.llama_batch),
            )
        };
        status_to_result(status)
    }

    /// Generate up to `at_most` draft tokens after `id_last` (and never more than
    /// the `n_max` this was made with).
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the draft operation or emits more
    /// draft tokens than requested.
    pub fn draft(
        &mut self,
        n_past: i32,
        id_last: LlamaToken,
        prompt_tokens: &[LlamaToken],
        at_most: usize,
    ) -> Result<Vec<LlamaToken>, MtpSpeculativeError> {
        if n_past < 0 {
            return Err(MtpSpeculativeError::InvalidParams);
        }
        if at_most == 0 {
            return Ok(Vec::new());
        }

        let prompt = tokens_to_raw(prompt_tokens);
        let mut raw_out = vec![0; self.n_max.min(at_most)];
        let mut out_len = 0_usize;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_draft(
                self.raw.as_mut_ptr(),
                n_past,
                id_last.0,
                prompt.as_ptr(),
                prompt.len(),
                raw_out.as_mut_ptr(),
                raw_out.len(),
                &raw mut out_len,
            )
        };
        if status == llama_cpp_sys_2::LLAMA_RS_STATUS_ALLOCATION_FAILED {
            return Err(MtpSpeculativeError::DraftOverflow);
        }
        status_to_result(status)?;
        raw_out.truncate(out_len);
        Ok(raw_out.into_iter().map(LlamaToken).collect())
    }

    /// Draft up to `at_most` speculative tokens along with their T=1.0 top-1 confidence
    /// probabilities (populated by block drafters such as DFlash / DSpark; `1.0` otherwise).
    pub fn draft_with_probs(
        &mut self,
        n_past: i32,
        id_last: LlamaToken,
        prompt: &[LlamaToken],
        at_most: usize,
    ) -> Result<(Vec<LlamaToken>, Vec<f32>), MtpSpeculativeError> {
        if n_past < 0 {
            return Err(MtpSpeculativeError::InvalidParams);
        }
        let cap = self.n_max.min(at_most);
        if cap == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let raw_prompt = tokens_to_raw(prompt);
        let mut raw_out = vec![0; cap];
        let mut raw_probs = vec![1.0_f32; cap];
        let mut out_len = 0_usize;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_draft_with_probs(
                self.raw.as_mut_ptr(),
                n_past,
                id_last.0,
                raw_prompt.as_ptr(),
                raw_prompt.len(),
                raw_out.as_mut_ptr(),
                raw_probs.as_mut_ptr(),
                raw_out.len(),
                &raw mut out_len,
            )
        };
        if status == llama_cpp_sys_2::LLAMA_RS_STATUS_ALLOCATION_FAILED {
            return Err(MtpSpeculativeError::DraftOverflow);
        }
        status_to_result(status)?;
        raw_out.truncate(out_len);
        raw_probs.truncate(out_len);
        Ok((raw_out.into_iter().map(LlamaToken).collect(), raw_probs))
    }

    /// Notify llama.cpp how many draft tokens the target context accepted.
    ///
    /// # Errors
    ///
    /// Returns an error if llama.cpp rejects the call.
    pub fn accept(&mut self, n_accepted: u16) -> Result<(), MtpSpeculativeError> {
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_accept(self.raw.as_mut_ptr(), n_accepted)
        };
        status_to_result(status)
    }

    /// Draft an entropy-gated branching tree for shared-KV MTP models (e.g. Gemma 4 MTP).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree(
        &mut self,
        n_past: i32,
        id_last: LlamaToken,
        max_depth: usize,
        max_nodes: usize,
        max_leaves: usize,
        branch_p_thresh: f32,
        min_branch_p: f32,
    ) -> Result<Vec<TreeDraftNode>, MtpSpeculativeError> {
        if n_past < 0 || max_depth == 0 || max_nodes == 0 || max_leaves == 0 {
            return Ok(Vec::new());
        }
        let mut raw_nodes = vec![
            llama_cpp_sys_2::llama_rs_tree_node {
                token: 0,
                parent_idx: -1,
                depth: 0,
                prob: 0.0,
            };
            max_nodes
        ];
        let mut out_len = 0_usize;
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_draft_tree(
                self.raw.as_mut_ptr(),
                n_past,
                id_last.0,
                max_depth as i32,
                max_nodes as i32,
                max_leaves as i32,
                branch_p_thresh,
                min_branch_p,
                raw_nodes.as_mut_ptr(),
                raw_nodes.len(),
                &raw mut out_len,
            )
        };
        status_to_result(status)?;
        raw_nodes.truncate(out_len);
        Ok(raw_nodes
            .into_iter()
            .map(|n| TreeDraftNode {
                token: LlamaToken(n.token),
                parent_idx: n.parent_idx,
                depth: n.depth,
                prob: n.prob,
            })
            .collect())
    }

    /// Align MTP's pending hidden state to the exact winning target batch row after tree verification.
    pub fn sync_row(&mut self, winning_batch_row: i32) -> Result<(), MtpSpeculativeError> {
        let status = unsafe {
            llama_cpp_sys_2::llama_rs_mtp_speculative_sync_row(
                self.raw.as_mut_ptr(),
                winning_batch_row,
            )
        };
        status_to_result(status)
    }
}

/// One node in an entropy-gated speculative draft tree (root is implicit at `parent_idx == -1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeDraftNode {
    /// Draft token proposed at this tree node.
    pub token: LlamaToken,
    /// Index into the returned node slice for this node's parent, or `-1` if child of root.
    pub parent_idx: i32,
    /// Distance from root (`1..=max_depth`).
    pub depth: i32,
    /// Draft softmax probability of this token given its parent.
    pub prob: f32,
}

impl MtpSpeculative<'_> {
    /// The most draft tokens one call to [`Self::draft`] can return.
    #[must_use]
    pub fn n_max(&self) -> usize {
        self.n_max
    }
}

impl Drop for MtpSpeculative<'_> {
    fn drop(&mut self) {
        unsafe { llama_cpp_sys_2::llama_rs_mtp_speculative_free(self.raw.as_mut_ptr()) }
    }
}

fn tokens_to_raw(tokens: &[LlamaToken]) -> Vec<llama_cpp_sys_2::llama_token> {
    tokens.iter().map(|token| token.0).collect()
}

fn status_to_result(status: llama_cpp_sys_2::llama_rs_status) -> Result<(), MtpSpeculativeError> {
    if status_is_ok(status) {
        Ok(())
    } else {
        Err(MtpSpeculativeError::Status(status as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static_assertions::assert_impl_all!(MtpSpeculative<'static>: Send);
    // This would be unsound, see `impl Send for MtpSpeculative`.
    static_assertions::assert_not_impl_any!(MtpSpeculative<'static>: Sync);

    #[test]
    fn gguf_kind_fallback_classifies_gemma4_mtp_and_dflash_drafters() {
        // Gemma 4 MTP files do not use Qwen/DeepSeek's `nextn.eh_proj.weight` tensor name,
        // so llama.cpp's metadata heuristic returns 0; filename fallback must recover Mtp.
        for mtp in [
            "mtp-gemma-4-e2b-it-q8_0.gguf",
            "mtp-gemma-4-e4b-it-q8_0.gguf",
            "mtp-gemma-4-12b-it-q8_0.gguf",
            "mtp-gemma-4-26b-a4b-it-q8_0.gguf",
            "qwen3.5-4b-mtp-q4_k.gguf",
        ] {
            assert_eq!(SpeculativeKind::from_code_or_filename(0, mtp), SpeculativeKind::Mtp);
        }
        assert_eq!(
            SpeculativeKind::from_code_or_filename(2, "gemma-4-12b-it-dflash-q4_k_m.gguf"),
            SpeculativeKind::DFlash
        );
        assert_eq!(
            SpeculativeKind::from_code_or_filename(0, "qwen4-35b-a3b-dflash2-q4_k_m.gguf"),
            SpeculativeKind::DFlash2
        );
        assert_eq!(
            SpeculativeKind::from_code_or_filename(0, "llama-3.1-8b-eagle3-q8_0.gguf"),
            SpeculativeKind::Eagle3
        );
        assert_eq!(
            SpeculativeKind::from_code_or_filename(0, "tiny-draft-0.5b-q4_k_m.gguf"),
            SpeculativeKind::Simple
        );
    }
}
