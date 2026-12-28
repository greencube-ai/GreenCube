//! Coding agents on GreenCube's model: pick one, and it starts in the terminal.
//!
//! The agent is the person's own choice; GreenCube is the model under it (see
//! `model_server`). An agent that can be told by its terminal alone is told
//! there, so outside GreenCube it stays exactly as the person had it. The rest
//! get GreenCube as one more provider in their own settings, merged into what is
//! there: the person's other providers, keys and choices stay as they were. Then
//! the terminal runs the agent's install when it is missing, and the agent on
//! GreenCube's model.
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

/// What an agent is told about the model it gets.
struct Given<'a> {
    base_url: &'a str,
    /// The window this PC gives the model.
    window: u32,
    /// The model's name as people see it.
    shown: &'a str,
    /// A folder of GreenCube's own, for settings that are not the person's.
    own: PathBuf,
}

impl Given<'_> {
    /// The server's address without `/v1`, for agents that add it themselves.
    fn origin(&self) -> &str {
        self.base_url.trim_end_matches("/v1")
    }

    /// The room for one reply: a small window keeps most of itself for the code.
    fn output(&self) -> u32 {
        MAX_OUTPUT.min(self.window / 4)
    }
}

/// How an agent was told.
#[derive(Default)]
struct Told {
    /// Set in its terminal, nowhere else.
    env: Vec<(&'static str, String)>,
    /// Something the person has to do by hand.
    note: Option<String>,
}

impl Told {
    fn in_terminal(env: Vec<(&'static str, String)>) -> Self {
        Self { env, note: None }
    }

    fn by_hand(note: String) -> Self {
        Self { env: Vec::new(), note: Some(note) }
    }
}

struct Agent {
    id: &'static str,
    name: &'static str,
    exe: &'static str,
    install: &'static [&'static str],
    /// What the install needs on the PC first; empty when Windows or Linux has it all.
    needs: &'static str,
    launch: &'static str,
    /// Tells the agent about GreenCube's model.
    setup: fn(&Given) -> Result<Told, String>,
    /// The window its first question needs, with room for the answer. Measured on
    /// 17 Dec with Cube 4B: OpenCode sends about 10,300 tokens before the first word
    /// (12 tools), Pi about 1,500 (4 tools), and Pi keeps 4,096 more free for itself: with
    /// less than both it asks for one-word answers. Under this the agent cannot start, and
    /// OpenCode only says that its compaction cannot shrink the request.
    needs_window: u32,
}

const AGENTS: &[Agent] = &[
    Agent {
        id: "opencode",
        name: "OpenCode",
        exe: "opencode",
        install: &["npm install -g @opencode/cli"],
        needs: NODE,
        // OpenCode's screen takes no model flag: its default model is set in its settings.
        launch: "opencode",
        setup: setup_opencode,
        needs_window: 12_288,
    },
    Agent {
        id: "pi",
        name: "Pi",
        exe: "pi",
        install: &["npm install -g @earendil-works/pi-coding-agent"],
        needs: NODE,
        launch: "pi --model greencube/greencube",
        setup: setup_pi,
        needs_window: 12_288,
    },
    Agent {
        id: "claude",
        name: "Claude Code",
        exe: "claude",
        install: &["npm install -g @anthropic-ai/claude-code"],
        needs: NODE,
        // Its auto mode has each command checked by its makers' server, which is not there: the first command stops at
        // a long question (2.1.358, 27 Dec). This mode asks the person, and Shift+Tab changes it.
        launch: "claude --model greencube --permission-mode default",
        setup: setup_claude,
        needs_window: 40_960,
    },
    Agent {
        id: "codex",
        name: "Codex",
        exe: "codex",
        install: &["npm install -g @openai/codex"],
        needs: NODE,
        launch: "codex --profile greencube",
        setup: setup_codex,
        needs_window: 16_384,
    },
    Agent {
        id: "crush",
        name: "Crush",
        exe: "crush",
        install: &["npm install -g @charmland/crush"],
        needs: NODE,
        launch: "crush",
        setup: setup_crush,
        needs_window: 12_288,
    },
    Agent {
        id: "goose",
        name: "Goose",
        exe: "goose",
        install: GOOSE_INSTALL,
        needs: "",
        launch: "goose session",
        setup: setup_goose,
        needs_window: 16_384,
    },
    Agent {
        id: "qwen",
        name: "Qwen Code",
        exe: "qwen",
        install: &["npm install -g @qwen-code/qwen-code"],
        needs: NODE,
        // Its auto mode lets the model judge its own commands: a second question each time, and no judge for a small one.
        launch: "qwen --auth-type openai --approval-mode default",
        setup: setup_qwen,
        needs_window: 16_384,
    },
    Agent {
        id: "kilo",
        name: "Kilo Code",
        exe: "kilo",
        install: &["npm install -g @kilocode/cli"],
        needs: NODE,
        launch: "kilo --model greencube/greencube",
        setup: setup_kilo,
        needs_window: 24_576,
    },
];

/// Goose is a program of its own, not an npm package: its makers' install script, without the questions it ends with. It
/// downloads into the folder it runs in, which here is the person's project, so it runs in the temporary one. On Windows
/// it closes its window when it fails, so it gets a window of its own.
const GOOSE_INSTALL: &[&str] = if cfg!(windows) {
    &[
        "$env:CONFIGURE='false'",
        "powershell -NoProfile -Command 'cd $env:TEMP; $ProgressPreference=0; irm https://raw.githubusercontent.com/aaif-goose/goose/main/download_cli.ps1 | iex'",
    ]
} else {
    &["(cd /tmp && curl -fsSL https://github.com/aaif-goose/goose/releases/download/stable/download_cli.sh | CONFIGURE=false bash)"]
};

#[derive(Serialize)]
pub struct AgentInfo {
    id: &'static str,
    name: &'static str,
    installed: bool,
    /// False when what installs it (`needs`) is missing too.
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

/// Where npm, and install scripts, put agents for one person. Not always on the PATH
/// GreenCube started with (Node.js installed after it, say).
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

/// Most agents install with npm, which comes with Node.js.
const NODE: &str = "Node.js";

/// Whether what the agent's install needs is here.
fn can_install(agent: &Agent) -> bool {
    agent.needs.is_empty() || on_path("npm")
}

#[tauri::command]
pub fn coding_agents_list(app: AppHandle) -> CodingAgents {
    let agents = AGENTS
        .iter()
        .map(|agent| AgentInfo {
            id: agent.id,
            name: agent.name,
            installed: on_path(agent.exe),
            can_install: can_install(agent),
            needs: agent.needs,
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
    let own = app.path().app_data_dir().map(crate::data_dir_override).map_err(|error| error.to_string())?.join("agents").join(agent.id);
    let told = (agent.setup)(&Given { base_url: &server.base_url, window, shown: &shown, own })?;
    let mut lines = Vec::new();
    if !on_path(agent.exe) {
        if !can_install(agent) {
            return Err(format!("{} installs with {NODE}. Install {NODE} from nodejs.org, then pick {} again.", agent.name, agent.name));
        }
        lines.extend(agent.install.iter().map(|line| line.to_string()));
    }
    lines.push(agent.launch.to_string());
    let mut env: BTreeMap<String, String> = told.env.into_iter().map(|(name, value)| (name.to_string(), value)).collect();
    if let Some(path) = agent_path() {
        env.insert("PATH".to_string(), path);
    }
    log::info!("Coding agent set up: {} on {}", agent.name, server.base_url);
    Ok(AgentSetup { lines, env, note: told.note, server, window, model: Some(shown) })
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
    let text = serde_json::to_string_pretty(&settings).map_err(|error| error.to_string())?;
    save(path, &(text + "\n"))
}

fn save(path: &Path, text: &str) -> Result<(), String> {
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).map_err(|error| format!("Could not create {}: {error}", folder.display()))?;
    }
    std::fs::write(path, text).map_err(|error| format!("Could not save {}: {error}", path.display()))
}

/// The object at `key`, made one if it is missing or not an object.
fn object_at<'a>(value: &'a mut Value, key: &str) -> &'a mut serde_json::Map<String, Value> {
    if !value.get(key).is_some_and(Value::is_object) {
        value[key] = json!({});
    }
    value[key].as_object_mut().expect("just made an object")
}

fn setup_opencode(given: &Given) -> Result<Told, String> {
    let (window, shown) = (given.window, given.shown);
    let folder = config_home().join("opencode");
    let plain = folder.join("opencode.json");
    if !plain.exists() && folder.join("opencode.jsonc").exists() {
        return Ok(Told::by_hand(format!(
            "Your OpenCode settings have comments (opencode.jsonc), so GreenCube did not edit them. Add a provider \"greencube\" with the package @opencode/ai/providers/openai-compatible and baseURL {}.",
            given.base_url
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
                "settings": { "baseURL": given.base_url, "apiKey": API_KEY },
                "models": { MODEL_ID: { "name": shown, "limit": { "context": window, "output": MAX_OUTPUT } } }
            }),
        );
    })?;
    let note = kept_default.map(|theirs| {
        format!("OpenCode still opens on your default model ({theirs}). Type /models and pick {shown} under {PROVIDER_NAME}.")
    });
    Ok(Told { note, ..Told::default() })
}

fn setup_pi(given: &Given) -> Result<Told, String> {
    let folder = std::env::var_os("PI_CODING_AGENT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".pi").join("agent"));
    merge_json(&folder.join("models.json"), |settings| {
        object_at(settings, "providers").insert(
            PROVIDER_ID.to_string(),
            json!({
                "baseUrl": given.base_url,
                "api": "openai-completions",
                "apiKey": API_KEY,
                "models": [{ "id": MODEL_ID, "name": given.shown, "contextWindow": given.window, "maxTokens": MAX_OUTPUT }]
            }),
        );
    })?;
    Ok(Told::default())
}

/// All in its terminal: the address, a word for a key, this model for every job it gives a model, and the real window,
/// which it cannot know for a model that is not its maker's. It sends nothing but the questions, and those come here.
fn setup_claude(given: &Given) -> Result<Told, String> {
    let ours = || MODEL_ID.to_string();
    let folder = std::env::var_os("CLAUDE_CONFIG_DIR").map(PathBuf::from).unwrap_or_else(|| home().join(".claude"));
    let mut told = Told::in_terminal(vec![
        ("ANTHROPIC_BASE_URL", given.origin().to_string()),
        ("ANTHROPIC_AUTH_TOKEN", API_KEY.to_string()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", ours()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", ours()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", ours()),
        ("CLAUDE_CODE_SUBAGENT_MODEL", ours()),
        ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", given.window.to_string()),
        ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", given.output().to_string()),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".to_string()),
        // Its first line changes with every version: without it the prompt already read is found again.
        ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0".to_string()),
    ]);
    told.note = their_address(&folder.join("settings.json"));
    Ok(told)
}

/// An address in the person's own settings is stronger than the terminal's: their questions would go there, not here.
fn their_address(settings: &Path) -> Option<String> {
    let text = std::fs::read_to_string(settings).ok()?;
    let theirs = serde_json::from_str::<Value>(&text).ok()?;
    let address = theirs["env"]["ANTHROPIC_BASE_URL"].as_str()?;
    Some(format!("Your own settings send this agent to {address}, not to {PROVIDER_NAME}. To use {PROVIDER_NAME}, take ANTHROPIC_BASE_URL out of {}.", settings.display()))
}

/// A profile of its own beside the person's settings, used only when asked for by name. It asks before a command it is
/// not sure of: left to itself, a Codex never set up before refuses those without a word (0.180, 26 Dec).
fn setup_codex(given: &Given) -> Result<Told, String> {
    let folder = std::env::var_os("CODEX_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".codex"));
    let models = folder.join(format!("{PROVIDER_ID}-models.json"));
    let list = serde_json::to_string_pretty(&codex_models(given)).map_err(|error| error.to_string())?;
    save(&models, &(list + "\n"))?;
    save(&folder.join(format!("{PROVIDER_ID}.config.toml")), &codex_profile(given, &models))?;
    // Without a key it asks the person to sign in first.
    let mut env = vec![(CODEX_KEY, API_KEY.to_string())];
    // On Windows it cannot learn the terminal's background and would paint for a dark one. With sixteen colours it
    // uses the terminal's own, which are right on paper and in the dark, and follow a change of look.
    if cfg!(windows) {
        env.push(("TERM", "xterm-16color".to_string()));
    }
    Ok(Told::in_terminal(env))
}

/// The name Codex reads the key by.
const CODEX_KEY: &str = "GREENCUBE_API_KEY";

/// Without a list of its own, `/model` offers OpenAI's models. A pick there still reaches ours, but Codex then changes
/// its instructions and tools for the other model, and everything is read again from the start.
fn codex_models(given: &Given) -> Value {
    json!({ "models": [{
        "slug": MODEL_ID,
        "display_name": given.shown,
        "description": "Runs on this computer with GreenCube",
        "base_instructions": codex_instructions(),
        "context_window": given.window,
        "max_context_window": given.window,
        // Its own editing tool. For a model it does not know Codex leaves it out, and files get rewritten through the shell.
        "apply_patch_tool_type": "freeform",
        "shell_type": "unified_exec",
        "input_modalities": ["text"],
        "truncation_policy": { "mode": "bytes", "limit": 10_000 },
        "visibility": "list",
        "supported_in_api": true,
        "priority": 0,
        "supported_reasoning_levels": [],
        "supports_parallel_tool_calls": true,
        "support_verbosity": false,
        "include_apps_usage_instructions": false,
        "experimental_supported_tools": []
    }] })
}

/// Read before every first answer, so it holds only what changes the work. Codex's own text is 2,750 words.
fn codex_instructions() -> String {
    let shell = if cfg!(windows) {
        "\n- Commands run in PowerShell: join them with `;`, not `&&`. It has no bash heredocs; put a longer script in a file."
    } else {
        ""
    };
    format!(
        "You are a coding agent in the person's project folder, on their computer. Do the task yourself: read the files that \
         matter, make the change, check it, then say in a few plain sentences what you did. A greeting or a question only \
         needs an answer.\n\n\
         - Create and edit files with apply_patch, and only the lines that change. Do not write files through the shell.\n\
         - Fix the cause, keep to the project's style and leave other code alone. Do not commit unless asked.\n\
         - After a change, run the tests or the program if there is a way to. When something fails, read the error first.\n\
         - AGENTS.md files hold rules for their folder and the folders inside it. The person's own words come first.{shell}"
    )
}

fn codex_profile(given: &Given, models: &Path) -> String {
    format!(
        "# Written by GreenCube, for Codex inside GreenCube.\n\
         model = \"{MODEL_ID}\"\n\
         model_provider = \"{PROVIDER_ID}\"\n\
         model_context_window = {}\n\
         model_catalog_json = {}\n\
         approval_policy = \"on-request\"\n\
         sandbox_mode = \"workspace-write\"\n\
         web_search = \"disabled\"\n\n\
         [model_providers.{PROVIDER_ID}]\n\
         name = \"{PROVIDER_NAME}\"\n\
         base_url = \"{}\"\n\
         wire_api = \"responses\"\n\
         env_key = \"{CODEX_KEY}\"\n\n\
         {CODEX_WITHOUT}",
        given.window,
        json!(models.to_string_lossy()),
        given.base_url
    )
}

/// What one model on one computer cannot use: helpers working beside it, side conversations, pictures, OpenAI's own
/// skills, and a recap whenever the window loses focus. Each is read before the first answer or holds the model up.
const CODEX_WITHOUT: &str = r#"[agents]
enabled = false

[features]
worktrees = false
goals = false
view_image = false

[skills.bundled]
enabled = false

[tui]
auto_recap = false

[mcp_servers.codex_tui]
url = "http://127.0.0.1"
enabled = false
"#;

/// Crush remembers the last model picked and has no flag for one, so inside GreenCube it reads the person's settings
/// with GreenCube added, from a folder of GreenCube's.
fn setup_crush(given: &Given) -> Result<Told, String> {
    let theirs = std::env::var_os("CRUSH_GLOBAL_CONFIG").map(PathBuf::from).unwrap_or_else(|| config_home().join("crush"));
    let settings = std::fs::read_to_string(theirs.join("crush.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    let text = serde_json::to_string_pretty(&crush_settings(settings, given)).map_err(|error| error.to_string())?;
    save(&given.own.join("crush.json"), &(text + "\n"))?;
    Ok(Told::in_terminal(vec![
        ("CRUSH_GLOBAL_CONFIG", given.own.to_string_lossy().into_owned()),
        ("CRUSH_GLOBAL_DATA", given.own.join("data").to_string_lossy().into_owned()),
        ("CRUSH_DISABLE_METRICS", "1".to_string()),
    ]))
}

fn crush_settings(mut settings: Value, given: &Given) -> Value {
    object_at(&mut settings, "providers").insert(
        PROVIDER_ID.to_string(),
        json!({
            "name": PROVIDER_NAME,
            "type": "openai-compat",
            "base_url": given.base_url,
            "api_key": API_KEY,
            "models": [{ "id": MODEL_ID, "name": given.shown, "context_window": given.window, "default_max_tokens": given.output() }]
        }),
    );
    let ours = json!({ "model": MODEL_ID, "provider": PROVIDER_ID });
    settings["models"] = json!({ "large": ours, "small": ours });
    // It has dark looks only and fills the terminal with one; without its background it sits on the app's own.
    object_at(&mut settings, "options");
    object_at(&mut settings["options"], "tui").entry("transparent").or_insert(json!(true));
    settings
}

fn setup_goose(given: &Given) -> Result<Told, String> {
    Ok(Told::in_terminal(vec![
        ("GOOSE_PROVIDER", "openai".to_string()),
        ("GOOSE_MODEL", MODEL_ID.to_string()),
        ("GOOSE_CONTEXT_LIMIT", given.window.to_string()),
        ("GOOSE_TELEMETRY_ENABLED", "false".to_string()),
        ("OPENAI_HOST", given.origin().to_string()),
        ("OPENAI_API_KEY", API_KEY.to_string()),
    ]))
}

/// It asks the server for the window itself.
fn setup_qwen(given: &Given) -> Result<Told, String> {
    Ok(Told::in_terminal(vec![
        ("OPENAI_BASE_URL", given.base_url.to_string()),
        ("OPENAI_API_KEY", API_KEY.to_string()),
        ("OPENAI_MODEL", MODEL_ID.to_string()),
    ]))
}

fn setup_kilo(given: &Given) -> Result<Told, String> {
    let folder = config_home().join("kilo");
    let plain = folder.join("kilo.json");
    if !plain.exists() && folder.join("kilo.jsonc").exists() {
        return Ok(Told::by_hand(format!(
            "Your Kilo Code settings have comments (kilo.jsonc), so GreenCube did not edit them. Add a provider \"greencube\" with the package @ai-sdk/openai-compatible and baseURL {}.",
            given.base_url
        )));
    }
    merge_json(&plain, |settings| {
        object_at(settings, "provider").insert(
            PROVIDER_ID.to_string(),
            json!({
                "npm": "@ai-sdk/openai-compatible",
                "name": PROVIDER_NAME,
                "options": { "baseURL": given.base_url, "apiKey": API_KEY },
                "models": { MODEL_ID: { "name": given.shown, "limit": { "context": given.window, "output": given.output() } } }
            }),
        );
    })?;
    Ok(Told::default())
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
        let pi = AGENTS.iter().find(|agent| agent.id == "pi").expect("Pi");
        assert!(pi.needs_window > 1_500 + 4_096 + 4_096, "Pi keeps 4,096 tokens free: its question, that and an answer have to fit");
    }

    fn given(window: u32) -> Given<'static> {
        Given { base_url: "http://127.0.0.1:8484/v1", window, shown: "Cube 4B", own: PathBuf::new() }
    }

    #[test]
    fn agents_told_in_the_terminal_get_the_address_they_expect() {
        let value = |told: &Told, name: &str| told.env.iter().find(|(key, _)| *key == name).map(|(_, value)| value.clone());
        // These two add /v1 to the address themselves; the third wants it there.
        let claude = setup_claude(&given(65_536)).unwrap();
        assert_eq!(value(&claude, "ANTHROPIC_BASE_URL").as_deref(), Some("http://127.0.0.1:8484"));
        assert_eq!(value(&claude, "CLAUDE_CODE_MAX_CONTEXT_TOKENS").as_deref(), Some("65536"));
        let goose = setup_goose(&given(65_536)).unwrap();
        assert_eq!(value(&goose, "OPENAI_HOST").as_deref(), Some("http://127.0.0.1:8484"));
        let qwen = setup_qwen(&given(65_536)).unwrap();
        assert_eq!(value(&qwen, "OPENAI_BASE_URL").as_deref(), Some("http://127.0.0.1:8484/v1"));
    }

    #[test]
    fn an_address_in_their_own_settings_is_said() {
        let folder = std::env::temp_dir().join(format!("gc-agents-{}", uuid::Uuid::new_v4().simple()));
        let path = folder.join("settings.json");
        save(&path, r#"{"env":{"ANTHROPIC_BASE_URL":"https://gateway.example"}}"#).unwrap();
        assert!(their_address(&path).unwrap().contains("https://gateway.example"));
        save(&path, r#"{"model":"theirs"}"#).unwrap();
        assert_eq!(their_address(&path), None);
        let _ = std::fs::remove_dir_all(&folder);
        assert_eq!(their_address(&path), None);
    }

    #[test]
    fn a_small_window_keeps_room_for_the_code() {
        assert_eq!(given(131_072).output(), MAX_OUTPUT);
        assert_eq!(given(16_384).output(), 4_096);
    }

    #[test]
    fn the_codex_profile_is_one_it_can_read() {
        // What belongs to the provider comes after its heading, what belongs to the session before it.
        let profile = codex_profile(&given(32_768), Path::new(r"C:\Users\An Na\.codex\greencube-models.json"));
        let (session, provider) = profile.split_once("[model_providers.greencube]\n").unwrap();
        assert!(session.lines().any(|line| line == "model_provider = \"greencube\""));
        assert!(session.lines().any(|line| line == "model_context_window = 32768"));
        assert!(session.lines().any(|line| line == "approval_policy = \"on-request\""));
        assert!(session.lines().any(|line| line == r#"model_catalog_json = "C:\\Users\\An Na\\.codex\\greencube-models.json""#));
        assert!(provider.lines().any(|line| line == "base_url = \"http://127.0.0.1:8484/v1\""));
        assert!(provider.lines().any(|line| line == "wire_api = \"responses\""));
    }

    #[test]
    fn codex_is_offered_one_model_with_its_editing_tool() {
        let list = codex_models(&given(32_768));
        let models = list["models"].as_array().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!((&models[0]["slug"], &models[0]["display_name"]), (&json!(MODEL_ID), &json!("Cube 4B")));
        assert_eq!(models[0]["context_window"], 32_768);
        assert_eq!(models[0]["apply_patch_tool_type"], "freeform");
        // Codex refuses to start on a list without instructions.
        assert!(!models[0]["base_instructions"].as_str().unwrap().is_empty());
    }

    #[test]
    fn crush_keeps_their_settings_and_sits_on_our_background() {
        let settings = crush_settings(json!({ "options": { "debug": true }, "providers": { "theirs": {} } }), &given(32_768));
        assert_eq!(settings["options"], json!({ "debug": true, "tui": { "transparent": true } }));
        assert!(settings["providers"]["theirs"].is_object());
        assert_eq!(settings["models"]["large"]["model"], MODEL_ID);
        let settings = crush_settings(json!({ "options": { "tui": { "transparent": false } } }), &given(32_768));
        assert_eq!(settings["options"]["tui"]["transparent"], false);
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
