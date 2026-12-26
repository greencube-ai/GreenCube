//! What a person sets by hand for an engine (Settings > Engine > Tune).
//!
//! Every setting left alone is `None`, and `None` is exactly what GreenCube decides by
//! itself: the hardware rules in `inference` and `runtime` stay the default for everybody.
//! Settings belong to one engine file, so a long window for a small engine never lands on
//! a big one.
//!
//! This is also the one place that reads the `GREENCUBE_*` switches the tests use for the
//! same things. A switch wins over a setting, so a measurement is never bent by one.
//!
//! Some combinations make llama.cpp abort the whole program, which nothing here can catch.
//! So the first run with settings made by hand leaves a note on disk (`Trial`), taken away
//! once the engine has written. A note still there at the next start means GreenCube
//! closed in the middle: that engine goes back to automatic, its settings kept but paused.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use serde::{Deserialize, Serialize};

const SETTINGS_FILE: &str = "engine-settings.json";
const TRIAL_FILE: &str = "engine-settings.trying";

/// How exactly the engine keeps what it has read: smaller holds longer chats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cache {
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "q8")]
    Q8,
    /// Keys in 8 bits, values in 4.
    #[serde(rename = "q8_q4")]
    Q8Q4,
    #[serde(rename = "q4")]
    Q4,
}

impl Cache {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q8Q4 => "q8_q4",
            Self::Q4 => "q4",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        [Self::F16, Self::Q8, Self::Q8Q4, Self::Q4].into_iter().find(|cache| cache.name() == name)
    }
}

/// One engine's settings. `None` = automatic.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tuning {
    // How it answers: used from the next message, nothing to load again.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u32>,

    // How it runs: the engine starts again with them.
    /// Tokens of conversation it holds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache: Option<Cache>,
    /// Keep the conversation in the PC's memory and leave the card to the engine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_in_memory: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_attention: Option<bool>,
    /// Full-size caches for layers that only look back a little.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_sliding_window: Option<bool>,
    /// Layers on the graphics card; `ALL_LAYERS` or more is every one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reading_threads: Option<u32>,
    /// Tokens read in one go.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_step: Option<u32>,
    /// The small helper engine that guesses ahead. Only "off" can be chosen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub helper: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub helper_depth: Option<u32>,
    /// Guessing ahead by copying from the text already in the chat.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copying: Option<bool>,
}

pub const ALL_LAYERS: u32 = 999;

fn within(value: Option<f32>, low: f32, high: f32) -> Option<f32> {
    value.filter(|v| v.is_finite()).map(|v| v.clamp(low, high))
}

impl Tuning {
    /// The same settings with every number inside what the engine accepts.
    fn checked(self) -> Self {
        let shrunk = matches!(self.cache, Some(Cache::Q8 | Cache::Q8Q4 | Cache::Q4));
        Self {
            temperature: within(self.temperature, 0.0, 2.0),
            top_k: self.top_k.map(|k| k.clamp(0, 1_000)),
            top_p: within(self.top_p, 0.05, 1.0),
            min_p: within(self.min_p, 0.0, 0.95),
            repeat_penalty: within(self.repeat_penalty, 1.0, 2.0),
            presence_penalty: within(self.presence_penalty, 0.0, 2.0),
            seed: self.seed,
            window: self.window.map(|w| w.clamp(crate::runtime::MIN_FIT_CONTEXT, 1 << 20) / 256 * 256),
            cache: self.cache,
            cache_in_memory: self.cache_in_memory.filter(|on| *on),
            // llama.cpp needs flash attention for a shrunk cache.
            flash_attention: self.flash_attention.filter(|on| *on || !shrunk),
            full_sliding_window: self.full_sliding_window.filter(|on| *on),
            gpu_layers: self.gpu_layers.map(|l| l.min(ALL_LAYERS)),
            threads: self.threads.map(|n| n.clamp(1, 256)),
            reading_threads: self.reading_threads.map(|n| n.clamp(1, 256)),
            read_step: self.read_step.map(|n| n.clamp(32, 2_048)),
            helper: self.helper.filter(|on| !on),
            helper_depth: self.helper_depth.map(|n| n.max(1)),
            copying: self.copying,
        }
    }

    /// With no longer window than the engine was trained for.
    fn as_trained(self, trained: Option<u32>) -> Self {
        Self { window: self.window.map(|window| trained.map_or(window, |most| window.min(most))), ..self }
    }

    /// Only the part the engine has to start again for.
    fn engine_part(self) -> Self {
        Self {
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            repeat_penalty: None,
            presence_penalty: None,
            seed: None,
            ..self
        }
    }

    /// This engine part with the answering part of `other`.
    fn answering_like(self, other: Self) -> Self {
        Self {
            temperature: other.temperature,
            top_k: other.top_k,
            top_p: other.top_p,
            min_p: other.min_p,
            repeat_penalty: other.repeat_penalty,
            presence_penalty: other.presence_penalty,
            seed: other.seed,
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct Entry {
    #[serde(flatten)]
    tuning: Tuning,
    /// GreenCube closed while starting with these: kept, not used.
    #[serde(default)]
    paused: bool,
}

type Saved = BTreeMap<String, Entry>;

/// What the engine really runs with, as its last conversation was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Running {
    pub window: u32,
    pub cache: &'static str,
}

#[derive(Default)]
struct State {
    /// None until read from disk.
    saved: Option<Saved>,
    /// The engine file in use and the settings it was started with.
    file: String,
    active: Tuning,
    /// The window there turned out to be room for.
    window_made: Option<u32>,
    running: Option<Running>,
    /// The settings in use have written an answer.
    proven: bool,
}

fn state() -> MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(Mutex::default).lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Where the settings live. None in tests: they never read the person's own.
fn folder() -> Option<PathBuf> {
    if cfg!(test) { None } else { crate::inference::app_data_base() }
}

fn read_saved(dir: &Path) -> Saved {
    let mut saved: Saved = std::fs::read_to_string(dir.join(SETTINGS_FILE))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default();
    let trial = dir.join(TRIAL_FILE);
    if let Ok(file) = std::fs::read_to_string(&trial) {
        if let Some(entry) = saved.get_mut(file.trim()) {
            log::warn!("GreenCube closed while starting {} with settings made by hand: back to automatic", file.trim());
            entry.paused = true;
            if let Err(error) = write_saved(dir, &saved) {
                log::warn!("Engine settings not saved: {error}");
            }
        }
        let _ = std::fs::remove_file(&trial);
    }
    saved
}

fn write_saved(dir: &Path, saved: &Saved) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let text = serde_json::to_string_pretty(saved)?;
    let new = dir.join(format!("{SETTINGS_FILE}.new"));
    std::fs::write(&new, text)?;
    std::fs::rename(&new, dir.join(SETTINGS_FILE))
}

fn saved_in(state: &mut State) -> &mut Saved {
    state.saved.get_or_insert_with(|| folder().map(|dir| read_saved(&dir)).unwrap_or_default())
}

/// What the engine at `path` can really be given of `tuning`.
fn for_engine(path: &str, tuning: Tuning) -> Tuning {
    let tuning = tuning.checked();
    if tuning.window.is_none() {
        return tuning;
    }
    tuning.as_trained(crate::runtime::engine_file_facts(path).and_then(|(_, _, trained)| trained))
}

fn file_of(path: &str) -> String {
    Path::new(path).file_name().and_then(|name| name.to_str()).unwrap_or(path).to_string()
}

/// The engine at `path` is about to load as the one that answers: its settings from here on.
pub(crate) fn use_for(path: &str) {
    let file = file_of(path);
    let mut state = state();
    let entry = saved_in(&mut state).get(&file).copied().unwrap_or_default();
    state.active = if entry.paused { Tuning::default() } else { for_engine(path, entry.tuning) };
    state.file = file;
    state.window_made = None;
    state.running = None;
    state.proven = false;
    if state.active != Tuning::default() {
        log::info!("Settings made by hand for {}: {:?}", state.file, state.active);
    }
}

pub struct Saving {
    /// The engine in use has to start again for them.
    pub restart: bool,
}

pub(crate) fn save(path: &str, tuning: Tuning) -> std::io::Result<Saving> {
    let file = file_of(path);
    let tuning = for_engine(path, tuning);
    let mut state = state();
    let saved = saved_in(&mut state);
    let mut next = saved.clone();
    if tuning == Tuning::default() {
        next.remove(&file);
    } else {
        next.insert(file.clone(), Entry { tuning, paused: false });
    }
    if let Some(dir) = folder() {
        write_saved(&dir, &next)?;
    }
    *saved = next;
    if state.file != file {
        return Ok(Saving { restart: false });
    }
    state.active = state.active.answering_like(tuning);
    Ok(Saving { restart: state.active.engine_part() != tuning.engine_part() })
}

/// What Settings shows of one engine's own part here.
pub struct Look {
    pub tuning: Tuning,
    pub paused: bool,
    /// This engine is the one loaded.
    pub in_use: bool,
    /// Saved, and used once the engine starts again.
    pub waiting: bool,
    pub running: Option<Running>,
}

pub(crate) fn look(path: &str) -> Look {
    let file = file_of(path);
    let mut state = state();
    let entry = saved_in(&mut state).get(&file).copied().unwrap_or_default();
    let wanted = if entry.paused { Tuning::default() } else { for_engine(path, entry.tuning) };
    let in_use = state.file == file;
    Look {
        tuning: entry.tuning,
        paused: entry.paused,
        in_use,
        waiting: in_use && wanted.engine_part() != state.active.engine_part(),
        running: state.running.filter(|_| in_use),
    }
}

thread_local! {
    static PLAIN: Cell<bool> = const { Cell::new(false) };
}

/// While held, this thread sees no settings made by hand: the speed test measures the
/// computer, and what it finds is kept for when they are gone.
pub(crate) struct Plain(bool);

pub(crate) fn plain() -> Plain {
    Plain(PLAIN.with(|on| on.replace(true)))
}

impl Drop for Plain {
    fn drop(&mut self) {
        PLAIN.with(|on| on.set(self.0));
    }
}

/// The settings of the engine that answers.
pub(crate) fn active() -> Tuning {
    if PLAIN.with(Cell::get) || crate::inference::is_force_processor_only() {
        return Tuning::default();
    }
    state().active
}

/// The note that stands while settings made by hand run for the first time.
pub(crate) struct Trial(PathBuf);

/// None when there is nothing to try: all automatic, or it already wrote with them.
pub(crate) fn trial() -> Option<Trial> {
    if active().engine_part() == Tuning::default() {
        return None;
    }
    let (file, proven) = {
        let state = state();
        (state.file.clone(), state.proven)
    };
    if proven {
        return None;
    }
    let note = folder()?.join(TRIAL_FILE);
    std::fs::write(&note, file).ok()?;
    Some(Trial(note))
}

impl Trial {
    /// The engine wrote: these settings work here.
    pub(crate) fn passed(self) {
        state().proven = true;
    }
}

impl Drop for Trial {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(crate) fn note_running(window: u32, cache: &'static str) {
    if !PLAIN.with(Cell::get) {
        state().running = Some(Running { window, cache });
    }
}

/// The window that could really be made for the one asked for.
pub(crate) fn note_window_made(window: u32) {
    state().window_made = Some(window);
}

// ---- Each setting, as the engine asks for it: the test switch, then the person's ----

fn switch(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|value| value.trim().to_string())
}

fn number_switch<T: std::str::FromStr>(name: &str) -> Option<T> {
    switch(name)?.parse().ok()
}

fn is_on(value: &str) -> bool {
    matches!(value, "1" | "on" | "true")
}

fn is_off(value: &str) -> bool {
    matches!(value, "0" | "off" | "false")
}

pub(crate) fn window() -> Option<u32> {
    let asked = active().window?;
    Some(state().window_made.map_or(asked, |made| asked.min(made)))
}

/// `window`, when `file` is the engine it was set for.
pub(crate) fn window_for(file: &str) -> Option<u32> {
    window().filter(|_| state().file == file)
}

pub(crate) fn cache() -> Option<Cache> {
    if let Some(cache) = switch("GREENCUBE_KV").and_then(|name| Cache::from_name(&name)) {
        return Some(cache);
    }
    let tuning = active();
    // A shrunk cache needs flash attention, so turning it off asks for the 16-bit one.
    tuning.cache.or_else(|| (tuning.flash_attention == Some(false)).then_some(Cache::F16))
}

pub(crate) fn cache_in_memory() -> bool {
    switch("GREENCUBE_KV_IN_RAM").map_or_else(|| active().cache_in_memory == Some(true), |value| value == "1")
}

pub(crate) fn flash_attention() -> Option<bool> {
    active().flash_attention
}

pub(crate) fn full_sliding_window() -> bool {
    switch("GREENCUBE_SWA_FULL").map_or_else(|| active().full_sliding_window == Some(true), |value| is_on(&value))
}

pub(crate) fn threads() -> Option<i32> {
    number_switch("GREENCUBE_DECODE_THREADS")
        .or_else(|| number_switch("GREENCUBE_THREADS"))
        .filter(|n| *n > 0)
        .or_else(|| active().threads.map(|n| n as i32))
}

pub(crate) fn reading_threads() -> Option<i32> {
    number_switch("GREENCUBE_THREADS").filter(|n| *n > 0).or_else(|| active().reading_threads.map(|n| n as i32))
}

pub(crate) fn read_step() -> Option<u32> {
    number_switch("GREENCUBE_UBATCH").or_else(|| active().read_step)
}

pub(crate) fn helper_off() -> bool {
    switch("GREENCUBE_MTP").map_or_else(|| active().helper == Some(false), |value| is_off(&value))
}

pub(crate) fn helper_depth() -> Option<i32> {
    number_switch("GREENCUBE_MTP_N_MAX").or_else(|| active().helper_depth.map(|n| n as i32))
}

pub(crate) fn copying() -> Option<bool> {
    switch("GREENCUBE_PROMPT_LOOKUP").map_or_else(|| active().copying, |value| is_off(&value).then_some(false))
}

/// What changes how much of an engine fits on the card: a fit found with other settings
/// says nothing about these.
pub(crate) fn fit_key() -> String {
    let mut key = cache().map_or(String::new(), |cache| cache.name().to_string());
    if let Some(window) = active().window {
        key.push_str(&format!("|window={window}"));
    }
    if cache_in_memory() {
        key.push_str("|in memory");
    }
    key
}

/// What makes a saved conversation unreadable for an engine running with other settings.
/// Empty on automatic, so the ones already on disk still count.
pub(crate) fn saved_chats_tag() -> String {
    let mut tag = String::new();
    if full_sliding_window() {
        tag.push_str("|swa=full");
    }
    if let Some(on) = flash_attention() {
        tag.push_str(if on { "|fa=on" } else { "|fa=off" });
    }
    tag
}

/// How the engine in use runs was set by hand, so a speed measured now says nothing
/// about what GreenCube would choose.
pub(crate) fn runs_by_hand() -> bool {
    active().engine_part() != Tuning::default()
}

// ---- Settings > Engine > Tune ----

/// What the screen needs to show one engine's settings truthfully.
#[derive(Serialize)]
pub struct TuningView {
    tuning: Tuning,
    paused: bool,
    in_use: bool,
    waiting: bool,
    /// None until this engine has held a conversation.
    running: Option<Running>,
    automatic: crate::inference::AutomaticSampling,
    /// (writing, reading) threads now, for the engine in use.
    threads: Option<(i32, i32)>,
    /// (on the graphics card, all), for the engine in use.
    layers: Option<(u32, u32)>,
    limits: Limits,
}

#[derive(Serialize)]
struct Limits {
    /// The longest window the engine was made for.
    window: u32,
    layers: Option<u32>,
    threads: u64,
    graphics: bool,
    /// Whether a shrunk cache is known to be safe for this engine where it runs.
    shrunk_cache: bool,
    helper: bool,
    /// Bytes each token of window takes and the bytes free now, when measured.
    window_cost: Option<(u64, u64)>,
}

fn view(path: &str) -> TuningView {
    let look = look(path);
    let (architecture, file_layers, trained) = crate::runtime::engine_file_facts(path).unwrap_or_default();
    let layers = crate::runtime::gpu_layers_in_use().filter(|_| look.in_use);
    let graphics = crate::hardware::gpu_adapter_present();
    let on_graphics = layers.map_or(graphics, |(on_card, _)| on_card > 0);
    let catalogued = crate::models::lookup_by_filename(&file_of(path)).map(|model| model.context_size);
    TuningView {
        tuning: look.tuning,
        paused: look.paused,
        in_use: look.in_use,
        waiting: look.waiting,
        running: look.running,
        automatic: crate::inference::automatic_sampling(&architecture),
        threads: look.in_use.then(crate::inference::threads_now),
        layers,
        limits: Limits {
            window: trained.or(catalogued).unwrap_or(131_072),
            layers: layers.map(|(_, all)| all).or(file_layers),
            threads: crate::hardware::detect().cpu_threads,
            graphics,
            shrunk_cache: crate::inference::architecture_supports_quantized_kv(&architecture, on_graphics),
            helper: crate::inference::mtp_companion_path(path).is_some(),
            window_cost: crate::runtime::window_cost_for(path),
        },
    }
}

#[tauri::command(async)]
pub fn get_engine_tuning(path: String) -> TuningView {
    view(&path)
}

/// Saves at once. How it answers counts from the next message; how it runs, once the
/// engine starts again, which the next message does by itself.
#[tauri::command(async)]
pub fn set_engine_tuning(path: String, tuning: Tuning) -> Result<TuningView, String> {
    if save(&path, tuning).map_err(|error| error.to_string())?.restart {
        crate::runtime::restart_before_next_answer();
    }
    Ok(view(&path))
}

/// Start the engine again now instead of with the next message. Waits for an answer that
/// is being written.
#[tauri::command(async)]
pub fn restart_tuned_engine(path: String, state: tauri::State<'_, crate::commands::AppState>) -> Result<TuningView, String> {
    if look(&path).waiting {
        crate::runtime::restart_before_next_answer();
        crate::commands::ensure_model_loaded(&state.loaded, &path)?;
    }
    Ok(view(&path))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("gc-tuning-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn set_by_hand() -> Tuning {
        Tuning { temperature: Some(0.3), window: Some(16_384), cache: Some(Cache::Q8Q4), ..Tuning::default() }
    }

    #[test]
    fn settings_come_back_from_disk_and_leave_automatic_out() {
        let dir = scratch("disk");
        let saved = Saved::from([("a.gguf".to_string(), Entry { tuning: set_by_hand(), paused: false })]);
        write_saved(&dir, &saved).unwrap();
        assert_eq!(read_saved(&dir), saved);
        let text = std::fs::read_to_string(dir.join(SETTINGS_FILE)).unwrap();
        assert!(text.contains("\"q8_q4\"") && !text.contains("top_k"), "{text}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_start_that_never_finished_pauses_that_engine_only() {
        let dir = scratch("trial");
        let entry = Entry { tuning: set_by_hand(), paused: false };
        write_saved(&dir, &Saved::from([("a.gguf".into(), entry), ("b.gguf".into(), entry)])).unwrap();
        std::fs::write(dir.join(TRIAL_FILE), "a.gguf").unwrap();
        let saved = read_saved(&dir);
        assert!(saved["a.gguf"].paused && !saved["b.gguf"].paused);
        assert_eq!(saved["a.gguf"].tuning, set_by_hand(), "paused, not lost");
        // It stays paused, and the note counts once.
        assert!(!dir.join(TRIAL_FILE).exists());
        assert!(read_saved(&dir)["a.gguf"].paused);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_file_that_cannot_be_read_is_automatic() {
        let dir = scratch("broken");
        assert!(read_saved(&dir).is_empty());
        std::fs::write(dir.join(SETTINGS_FILE), "{ not json").unwrap();
        assert!(read_saved(&dir).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn numbers_are_held_to_what_the_engine_takes() {
        let wild = Tuning {
            temperature: Some(9.0),
            top_p: Some(f32::NAN),
            window: Some(100),
            threads: Some(0),
            gpu_layers: Some(u32::MAX),
            read_step: Some(1),
            ..Tuning::default()
        }
        .checked();
        assert_eq!(wild.temperature, Some(2.0));
        assert_eq!(wild.top_p, None);
        assert_eq!(wild.window, Some(crate::runtime::MIN_FIT_CONTEXT));
        assert_eq!(wild.threads, Some(1));
        assert_eq!(wild.gpu_layers, Some(ALL_LAYERS));
        assert_eq!(wild.read_step, Some(32));
        assert_eq!(Tuning::default().checked(), Tuning::default());
    }

    #[test]
    fn no_window_goes_past_what_the_engine_was_trained_for() {
        let long = Tuning { window: Some(131_072), ..Tuning::default() };
        assert_eq!(long.as_trained(Some(32_768)).window, Some(32_768));
        assert_eq!(long.as_trained(Some(262_144)), long);
        assert_eq!(long.as_trained(None), long, "a file that does not say");
        assert_eq!(Tuning::default().as_trained(Some(32_768)), Tuning::default());
    }

    #[test]
    fn a_shrunk_cache_keeps_flash_attention() {
        let both = Tuning { cache: Some(Cache::Q8), flash_attention: Some(false), ..Tuning::default() };
        assert_eq!(both.checked().flash_attention, None);
        let plain = Tuning { cache: Some(Cache::F16), ..both };
        assert_eq!(plain.checked().flash_attention, Some(false));
    }

    #[test]
    fn only_how_it_runs_needs_a_new_start() {
        let warmer = Tuning { temperature: Some(1.2), seed: Some(7), ..set_by_hand() };
        assert_eq!(warmer.engine_part(), set_by_hand().engine_part());
        assert_eq!(set_by_hand().answering_like(warmer), warmer);
        let longer = Tuning { window: Some(32_768), ..set_by_hand() };
        assert_ne!(longer.engine_part(), set_by_hand().engine_part());
    }
}
