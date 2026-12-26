//! Coding agents on GreenCube's model: pick one, and it starts in the terminal.
//!
//! The agent is the person's own choice; GreenCube is the model under it (see
//! `model_server`). Setting one up adds GreenCube to that agent's own settings
//! as one more provider, merged into what is there: the person's other
//! providers, keys and choices stay as they were. An agent that takes its model
//! from the environment gets it only in this terminal, and no file of theirs is
//! written. Then the terminal runs the agent's install when it is missing, and
//! the agent on GreenCube's model.
//!
//! Each agent's settings format comes from its own documentation (December
//! 2026). An agent that changes its format again breaks only its own setup
//! here; the rest, and the server, do not depend on it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Manager};

use crate::commands::AppState;
use crate::model_server::{self, ServerInfo, MODEL_ID};
use crate::models;

/// GreenCube's name inside each agent's provider list.
const PROVIDER_ID: &str = "greencube";
const PROVIDER_NAME: &str = "GreenCube";
/// Agents' servers want a key; GreenCube's own needs none, any word will do.
const API_KEY: &str = "greencube";
/// What one reply may write, told to agents that ask (the server caps the same).
const MAX_OUTPUT: u32 = 8_192;

struct Agent {
    id: &'static str,
    name: &'static str,
    blurb: &'static str,
    exe: &'static str,
    install: &'static [&'static str],
    launch: &'static str,
    /// Adds GreenCube to the agent, with the window this PC gives the model and the
    /// model's name.
    setup: fn(&ServerInfo, u32, &str) -> Result<Ready, String>,
    /// The window its first question needs, with room for the answer. Measured on
    /// 17 Dec with Cube 4B: OpenCode sends about 10,300 tokens before the first word
    /// (12 tools), Pi about 1,500 (4 tools). Under this the agent cannot start, and
    /// OpenCode only says that its compaction cannot shrink the request.
    needs_window: u32,
}

/// What an agent needs beside its settings file.
#[derive(Default)]
struct Ready {
    /// Said to the person when they have to do something by hand.
    note: Option<String>,
    /// Set in the agent's terminal and nowhere else.
    env: Vec<(&'static str, String)>,
}

const AGENTS: &[Agent] = &[
    Agent {
        id: "opencode",
        name: "OpenCode",
        blurb: "Open source coding agent for the terminal",
        exe: "opencode",
        install: &["npm install -g @opencode/cli"],
        // OpenCode's screen takes no model flag: its default model is set in its settings.
        launch: "opencode",
        setup: setup_opencode,
        needs_window: 12_288,
    },
    Agent {
        id: "pi",
        name: "Pi",
        blurb: "A small agent you make your own",
        exe: "pi",
        install: &["npm install -g @earendil-works/pi-coding-agent"],
        launch: "pi --model greencube/greencube",
        setup: setup_pi,
        needs_window: 4_096,
    },
    Agent {
        id: "claude-code",
        name: "Claude Code",
        blurb: "Anthropic's agent, on your own model",
        exe: "claude",
        install: &["npm install -g @anthropic-ai/claude-code"],
        launch: "claude",
        setup: setup_claude_code,
        needs_window: 24_576,
    },
    Agent {
        id: "crush",
        name: "Crush",
        blurb: "A colourful agent for the terminal",
        exe: "crush",
        install: &["npm install -g @charmland/crush"],
        launch: "crush",
        setup: setup_crush,
        needs_window: 12_288,
    },
];

#[derive(Serialize)]
pub struct AgentInfo {
    id: &'static str,
    name: &'static str,
    blurb: &'static str,
    installed: bool,
    /// False when Node.js, which installs it, is missing too.
    can_install: bool,
    needs: &'static str,
}

#[derive(Serialize)]
pub struct CodingAgents {
    agents: Vec<AgentInfo>,
    /// The model agents get, by its name, when one is there.
    model: Option<String>,
    /// The chat's own model, by its name: agents may run another one.
    chat_model: Option<String>,
    /// The catalog's model for coding agents, when it applies here (`coding_pick`).
    pick: Option<CodingPick>,
}

/// The model GreenCube recommends for coding agents on this PC.
#[derive(Serialize)]
pub struct CodingPick {
    id: &'static str,
    name: &'static str,
    installed: bool,
    size_bytes: u64,
    /// Agents run on it already.
    in_use: bool,
}

/// The app setting for the model chosen for coding agents: a catalog id. None
/// means the chat's own model.
const CODING_MODEL_KEY: &str = "coding_model";

/// The model agents get, with its name: the one chosen for coding while it is still
/// installed, else the chat's own. The server lends it for every agent request, so
/// the chat keeps its model (and its voice) and the two take turns.
pub(crate) fn coding_model(state: &AppState) -> Option<(String, String)> {
    chosen_coding_model(state).or_else(|| crate::commands::active_chat_model(state))
}

fn chosen_coding_model(state: &AppState) -> Option<(String, String)> {
    let id = state.db.lock().ok()?.get_app_setting_value(CODING_MODEL_KEY).ok().flatten()?;
    let entry = models::MODELS.iter().find(|model| model.id == id)?;
    let path = models::installed_path(entry)?;
    Some((path.to_string_lossy().into_owned(), entry.display_name.to_string()))
}

/// The catalog's model for coding agents when agents run the one it was measured
/// against (`ModelEntry::agent_coding_over`), or when they run it already. Any other
/// model, from the catalog or brought, gets no suggestion: nothing was measured there.
fn coding_pick(state: &AppState) -> Option<CodingPick> {
    let (path, _) = coding_model(state)?;
    let file = Path::new(&path).file_name()?.to_str()?;
    let current = models::lookup_by_filename(file)?;
    let pick = if current.agent_coding_over.is_some() {
        current
    } else {
        models::MODELS.iter().find(|model| model.agent_coding_over == Some(current.id))?
    };
    let in_use = pick.id == current.id;
    Some(CodingPick {
        id: pick.id,
        name: pick.display_name,
        installed: models::installed_path(pick).is_some(),
        size_bytes: pick.size_bytes,
        in_use,
    })
}

/// Choose the model for coding agents (a catalog id, installed), or none to give
/// them the chat's own model again.
#[tauri::command]
pub fn coding_model_choose(app: AppHandle, id: Option<String>) -> Result<(), String> {
    let state = app.state::<AppState>();
    if let Some(id) = id.as_deref() {
        let entry = models::MODELS.iter().find(|model| model.id == id).ok_or("That model is not in the catalog.")?;
        models::installed_path(entry).ok_or_else(|| format!("{} is not downloaded yet.", entry.display_name))?;
    }
    let db = state.db.lock().map_err(|_| "The settings are busy. Try again.".to_string())?;
    db.set_app_setting_value(CODING_MODEL_KEY, id.as_deref()).map_err(|error| error.to_string())?;
    log::info!("Model for coding agents: {}", id.as_deref().unwrap_or("the chat's own"));
    Ok(())
}

#[derive(Serialize)]
pub struct AgentSetup {
    /// Lines for the terminal, in order: the install when missing, then the agent.
    lines: Vec<String>,
    env: BTreeMap<String, String>,
    note: Option<String>,
    server: ServerInfo,
    window: u32,
    model: Option<String>,
}

/// Where npm and the agents' own installers put agents for one person. Not always on
/// the PATH GreenCube started with (Node.js installed after it, say).
fn install_folders() -> Vec<PathBuf> {
    let npm = std::env::var_os("APPDATA").map(|app_data| PathBuf::from(app_data).join("npm"));
    npm.into_iter().chain([home().join(".local").join("bin")]).collect()
}

/// The PATH folders, then the install folders the PATH lacks.
fn search_folders() -> Vec<PathBuf> {
    let mut folders: Vec<PathBuf> = std::env::var_os("PATH").map(|path| std::env::split_paths(&path).collect()).unwrap_or_default();
    for folder in install_folders() {
        if !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    folders
}

/// The PATH the agent's terminal gets: the install folders are on it, so an
/// agent installed a moment ago starts by its name.
fn agent_path() -> Option<String> {
    std::env::join_paths(search_folders()).ok().map(|path| path.to_string_lossy().into_owned())
}

fn on_path(exe: &str) -> bool {
    let names: Vec<String> = if cfg!(windows) {
        ["exe", "cmd", "bat", "ps1"].iter().map(|ext| format!("{exe}.{ext}")).collect()
    } else {
        vec![exe.to_string()]
    };
    search_folders().iter().any(|folder| names.iter().any(|name| folder.join(name).is_file()))
}

/// The agents install with npm, which comes with Node.js.
const NEEDS: &str = "Node.js";

fn node_ready() -> bool {
    on_path("npm")
}

#[tauri::command]
pub fn coding_agents_list(app: AppHandle) -> CodingAgents {
    let agents = AGENTS
        .iter()
        .map(|agent| AgentInfo {
            id: agent.id,
            name: agent.name,
            blurb: agent.blurb,
            installed: on_path(agent.exe),
            can_install: node_ready(),
            needs: NEEDS,
        })
        .collect();
    let state = app.state::<AppState>();
    CodingAgents {
        agents,
        model: model_name(&app),
        chat_model: crate::commands::active_chat_model(&state).map(|(_, name)| name),
        pick: coding_pick(&state),
    }
}

/// The agents' model's name as people see it in GreenCube (a catalog name, or
/// the file name of a model they brought).
fn model_name(app: &AppHandle) -> Option<String> {
    let state = app.state::<AppState>();
    coding_model(&state).map(|(_, name)| name)
}

/// The window the running model really has, so agents plan their context to it.
fn served_window(app: &AppHandle) -> u32 {
    let state = app.state::<AppState>();
    let loaded = state.loaded.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    loaded
        .as_ref()
        .map(|ls| crate::inference::window_now(ls.model(), ls.context_size()))
        .unwrap_or(8_192)
}

/// Start the server, load the model, add GreenCube to the agent, and return
/// what the terminal runs. Loading takes seconds, so it runs off the UI thread.
#[tauri::command]
pub async fn coding_agent_setup(app: AppHandle, id: String) -> Result<AgentSetup, String> {
    tauri::async_runtime::spawn_blocking(move || setup(app, &id))
        .await
        .map_err(|error| format!("The setup stopped: {error}"))?
}

fn setup(app: AppHandle, id: &str) -> Result<AgentSetup, String> {
    let agent = AGENTS.iter().find(|agent| agent.id == id).ok_or("That coding agent is not in the list.")?;
    let server = model_server::model_server_start(app.clone())?;
    // Loaded now, the agent's first question does not wait for it, and the
    // window told to the agent is the one this PC really gives the model.
    let path = {
        let state = app.state::<AppState>();
        let (path, _) = coding_model(&state).ok_or("No model is installed yet. Download one in Settings first.")?;
        crate::commands::ensure_model_loaded(&state.loaded, &path)?;
        path
    };
    let window = room_for(&app, agent, &path)?;
    let shown = model_name(&app).unwrap_or_else(|| "Local model".to_string());
    let ready = (agent.setup)(&server, window, &shown)?;
    let mut lines = Vec::new();
    if !on_path(agent.exe) {
        if !node_ready() {
            return Err(format!("{} installs with {NEEDS}. Install {NEEDS} from nodejs.org, then pick {} again.", agent.name, agent.name));
        }
        lines.extend(agent.install.iter().map(|line| line.to_string()));
    }
    lines.push(agent.launch.to_string());
    let mut env: BTreeMap<String, String> = ready.env.into_iter().map(|(name, value)| (name.to_string(), value)).collect();
    if let Some(path) = agent_path() {
        env.insert("PATH".to_string(), path);
    }
    log::info!("Coding agent set up: {} on {}", agent.name, server.base_url);
    Ok(AgentSetup { lines, env, note: ready.note, server, window, model: Some(shown) })
}

/// The window for this agent, or why it cannot start. The window is fixed when the
/// model comes in, against the memory free then: apps closed since leave room that a
/// fresh fit can use, so a window too small for the agent gets one more fit first.
fn room_for(app: &AppHandle, agent: &Agent, path: &str) -> Result<u32, String> {
    let window = served_window(app);
    if window >= agent.needs_window {
        return Ok(window);
    }
    let trained = model_trained_window(app);
    if trained.is_some_and(|trained| trained < agent.needs_window) {
        return Err(format!(
            "{} needs room for about {} tokens, and this model can only hold {}. Pick a model with a longer memory in Settings, then pick {} again.",
            agent.name,
            thousands(agent.needs_window),
            thousands(trained.unwrap_or(window)),
            agent.name
        ));
    }
    log::info!("{} needs a {}-token window and has {window}: fitting the model again", agent.name, agent.needs_window);
    {
        let state = app.state::<AppState>();
        let mut loaded = state.loaded.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        *loaded = None;
    }
    crate::commands::ensure_model_loaded(&app.state::<AppState>().loaded, path)?;
    let window = served_window(app);
    if window >= agent.needs_window {
        return Ok(window);
    }
    Err(format!(
        "{} needs room for about {} tokens, and this PC can give the model {} right now. Close a few apps (a browser with many tabs takes a lot), then pick {} again.",
        agent.name,
        thousands(agent.needs_window),
        thousands(window),
        agent.name
    ))
}

/// The longest window the loaded model was trained for.
fn model_trained_window(app: &AppHandle) -> Option<u32> {
    let state = app.state::<AppState>();
    let loaded = state.loaded.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    loaded.as_ref().map(|ls| ls.model().n_ctx_train())
}

/// 12288 -> "12,288".
fn thousands(n: u32) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

// ---- Each agent's settings ---------------------------------------------------

impl Ready {
    fn told(note: String) -> Self {
        Self { note: Some(note), ..Self::default() }
    }
}

fn home() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// `~/.config`, or where XDG_CONFIG_HOME says (OpenCode follows it).
fn config_home() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| home().join(".config"))
}

/// Reads a JSON settings file (missing = empty), lets `change` add to it, and
/// writes it back, keeping a copy of the old file beside it the first time.
fn merge_json(path: &Path, change: impl FnOnce(&mut Value)) -> Result<(), String> {
    let mut settings = match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str::<Value>(&text).map_err(|_| {
            format!("{} is not plain JSON, so GreenCube left it alone.", path.display())
        })?,
        Err(_) => json!({}),
    };
    if !settings.is_object() {
        return Err(format!("{} is not a settings object, so GreenCube left it alone.", path.display()));
    }
    if path.exists() {
        let backup = path.with_extension("json.before-greencube");
        if !backup.exists() {
            let _ = std::fs::copy(path, &backup);
        }
    }
    change(&mut settings);
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).map_err(|error| format!("Could not create {}: {error}", folder.display()))?;
    }
    let text = serde_json::to_string_pretty(&settings).map_err(|error| error.to_string())?;
    std::fs::write(path, text + "\n").map_err(|error| format!("Could not save {}: {error}", path.display()))
}

/// The object at `key`, made one if it is missing or not an object.
fn object_at<'a>(value: &'a mut Value, key: &str) -> &'a mut serde_json::Map<String, Value> {
    if !value.get(key).is_some_and(Value::is_object) {
        value[key] = json!({});
    }
    value[key].as_object_mut().expect("just made an object")
}

fn setup_opencode(server: &ServerInfo, window: u32, shown: &str) -> Result<Ready, String> {
    let folder = config_home().join("opencode");
    let plain = folder.join("opencode.json");
    if !plain.exists() && folder.join("opencode.jsonc").exists() {
        return Ok(Ready::told(format!(
            "Your OpenCode settings have comments (opencode.jsonc), so GreenCube did not edit them. Add a provider \"greencube\" with the package @opencode/ai/providers/openai-compatible and baseURL {}.",
            server.base_url
        )));
    }
    let mut kept_default = None;
    merge_json(&plain, |settings| {
        if settings.get("$schema").is_none() {
            settings["$schema"] = json!("https://opencode.ai/config.json");
        }
        // GreenCube becomes the default only where none was chosen: a person
        // who picked another model keeps it, and switches with /models.
        let ours = format!("{PROVIDER_ID}/{MODEL_ID}");
        match settings.get("model").and_then(Value::as_str) {
            Some(theirs) if !theirs.is_empty() && theirs != ours => kept_default = Some(theirs.to_string()),
            _ => settings["model"] = json!(ours),
        }
        object_at(settings, "providers").insert(
            PROVIDER_ID.to_string(),
            json!({
                "name": PROVIDER_NAME,
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": { "baseURL": server.base_url, "apiKey": API_KEY },
                "models": { MODEL_ID: { "name": shown, "limit": { "context": window, "output": MAX_OUTPUT } } }
            }),
        );
    })?;
    let note = kept_default.map(|theirs| format!("OpenCode still opens on your default model ({theirs}). Type /models and pick {shown} under {PROVIDER_NAME}."));
    Ok(Ready { note, ..Ready::default() })
}

fn setup_pi(server: &ServerInfo, window: u32, shown: &str) -> Result<Ready, String> {
    let folder = std::env::var_os("PI_CODING_AGENT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".pi").join("agent"));
    merge_json(&folder.join("models.json"), |settings| {
        object_at(settings, "providers").insert(
            PROVIDER_ID.to_string(),
            json!({
                "baseUrl": server.base_url,
                "api": "openai-completions",
                "apiKey": API_KEY,
                "models": [{ "id": MODEL_ID, "name": shown, "contextWindow": window, "maxTokens": MAX_OUTPUT }]
            }),
        );
    })?;
    Ok(Ready::default())
}

/// It takes its model from the environment (code.claude.com/docs/en/env-vars), so
/// nothing of the person's is written: in any other terminal it is as it was, signed
/// in to their own account.
fn setup_claude_code(server: &ServerInfo, window: u32, _shown: &str) -> Result<Ready, String> {
    let folder = std::env::var_os("CLAUDE_CONFIG_DIR").map(PathBuf::from).unwrap_or_else(|| home().join(".claude"));
    let settings = folder.join("settings.json");
    // An address in their settings wins over the terminal's.
    let theirs = std::fs::read_to_string(&settings).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok()).and_then(|settings| {
        settings["env"]["ANTHROPIC_BASE_URL"].as_str().map(str::to_string)
    });
    let note = theirs.map(|theirs| format!("Your own settings send this agent to {theirs}. To use {PROVIDER_NAME}, take ANTHROPIC_BASE_URL out of {}.", settings.display()));
    Ok(Ready { note, env: claude_code_env(&server.base_url, window) })
}

fn claude_code_env(base_url: &str, window: u32) -> Vec<(&'static str, String)> {
    let mut env = vec![
        // It adds /v1/messages itself.
        ("ANTHROPIC_BASE_URL", base_url.trim_end_matches('/').trim_end_matches("/v1").to_string()),
        ("ANTHROPIC_AUTH_TOKEN", API_KEY.to_string()),
        ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", window.to_string()),
        ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", MAX_OUTPUT.min(window / 3).to_string()),
        // Its first line changes with every message otherwise, and the model reads the whole prompt again.
        ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0".to_string()),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".to_string()),
    ];
    // Every name it asks for a model by is the one model here.
    let names = ["ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"];
    env.extend(names.map(|name| (name, MODEL_ID.to_string())));
    env
}

fn setup_crush(server: &ServerInfo, window: u32, shown: &str) -> Result<Ready, String> {
    let folder = std::env::var_os("CRUSH_GLOBAL_CONFIG").map(PathBuf::from).unwrap_or_else(|| config_home().join("crush"));
    let mut kept_default = None;
    merge_json(&folder.join("crush.json"), |settings| kept_default = add_to_crush(settings, &server.base_url, window, shown))?;
    let note = kept_default.map(|theirs| format!("Crush still opens on your own model ({theirs}). Press Ctrl+L and pick {shown} under {PROVIDER_NAME}."));
    Ok(Ready { note, ..Ready::default() })
}

/// GreenCube as one more provider. Returns the model they chose before, which stays.
fn add_to_crush(settings: &mut Value, base_url: &str, window: u32, shown: &str) -> Option<String> {
    object_at(settings, "providers").insert(
        PROVIDER_ID.to_string(),
        json!({
            "name": PROVIDER_NAME,
            "type": "openai-compat",
            "base_url": base_url,
            "api_key": API_KEY,
            "models": [{ "id": MODEL_ID, "name": shown, "context_window": window, "default_max_tokens": MAX_OUTPUT.min(window / 3) }]
        }),
    );
    // It works with two, one for small jobs like a chat's title.
    let models = object_at(settings, "models");
    let mut theirs = None;
    for size in ["large", "small"] {
        let chosen = models.get(size).filter(|model| model["provider"] != PROVIDER_ID).and_then(|model| model["model"].as_str());
        match chosen {
            Some(model) if size == "large" => theirs = Some(model.to_string()),
            Some(_) => {}
            None => {
                models.insert(size.to_string(), json!({ "model": MODEL_ID, "provider": PROVIDER_ID }));
            }
        }
    }
    theirs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_numbers_read_like_the_screen() {
        assert_eq!(thousands(7_936), "7,936");
        assert_eq!(thousands(12_288), "12,288");
        assert_eq!(thousands(131_072), "131,072");
        assert_eq!(thousands(512), "512");
    }

    #[test]
    fn every_agent_says_the_room_it_needs() {
        // Below its first question's size an agent cannot start; the setup must know it.
        for agent in AGENTS {
            assert!(agent.needs_window >= 4_096, "{} has no window floor", agent.name);
        }
        let opencode = AGENTS.iter().find(|agent| agent.id == "opencode").unwrap();
        assert!(opencode.needs_window > 10_300, "OpenCode's first question is about 10,300 tokens");
    }

    #[test]
    fn an_agent_run_by_the_environment_asks_for_one_model_only() {
        let env: BTreeMap<_, _> = claude_code_env("http://127.0.0.1:8765/v1", 24_576).into_iter().collect();
        assert_eq!(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8765");
        assert_eq!(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "24576");
        assert!(env.iter().filter(|(name, _)| name.ends_with("_MODEL")).all(|(_, model)| model == MODEL_ID));
    }

    #[test]
    fn crush_keeps_the_model_they_chose() {
        let add = |settings: &mut Value| add_to_crush(settings, "http://127.0.0.1:8765/v1", 16_384, "Cube 4B");
        let mut new = json!({});
        assert_eq!(add(&mut new), None);
        assert_eq!(new["models"]["large"]["provider"], PROVIDER_ID);
        assert_eq!(new["models"]["small"]["model"], MODEL_ID);
        assert_eq!(add(&mut new), None, "ours from the last time is not theirs");
        let mut chosen = json!({ "models": { "large": { "model": "big", "provider": "own" } }, "providers": { "own": { "api_key": "k" } } });
        assert_eq!(add(&mut chosen).as_deref(), Some("big"));
        assert_eq!(chosen["models"]["large"]["model"], "big");
        assert_eq!(chosen["providers"]["own"]["api_key"], "k");
        assert_eq!(chosen["providers"][PROVIDER_ID]["models"][0]["context_window"], 16_384);
    }

    #[test]
    fn json_settings_keep_what_was_there() {
        let folder = std::env::temp_dir().join(format!("gc-agents-{}", uuid::Uuid::new_v4().simple()));
        let path = folder.join("models.json");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(&path, r#"{"providers":{"ollama":{"baseUrl":"http://localhost:11434/v1"}},"other":1}"#).unwrap();
        merge_json(&path, |settings| {
            object_at(settings, "providers").insert("greencube".into(), json!({ "baseUrl": "x" }));
        })
        .unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved["providers"]["ollama"]["baseUrl"], "http://localhost:11434/v1");
        assert_eq!(saved["providers"]["greencube"]["baseUrl"], "x");
        assert_eq!(saved["other"], 1);
        assert!(path.with_extension("json.before-greencube").exists(), "the old file is kept beside it");
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn settings_with_comments_are_left_alone() {
        let folder = std::env::temp_dir().join(format!("gc-agents-{}", uuid::Uuid::new_v4().simple()));
        let path = folder.join("opencode.json");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(&path, "{ // mine\n \"a\": 1 }").unwrap();
        assert!(merge_json(&path, |_| {}).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ // mine\n \"a\": 1 }");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
