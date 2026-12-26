//! `reqall setup`: puts the memory into each agent harness on this machine, and takes it out
//! again with `--remove`. Every change is shown first. A file is backed up before its first
//! change, and only reqall's own entry in it is touched.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use serde_json::{Value, json};

use crate::cli::EXIT_REFUSED;
use crate::config;
use crate::hook::{HookHarness, command_line, this_exe};
use crate::own_hive;
use crate::settings_text::{
    HookSite, backup_once, behind_link, install_hook, install_member, is_read_only, read_settings,
    runs_our_hook, uninstall_commented, uninstall_hook, uninstall_member, without_comments,
};

const SERVER: &str = "reqall";

#[derive(clap::Args, Debug, Clone)]
pub struct Options {
    /// Only these harnesses, found or not. Give it once for each.
    #[arg(long = "harness", value_enum, value_name = "NAME")]
    harnesses: Vec<Name>,
    /// Only the memory tools, with no hook for the automatic brief.
    #[arg(long)]
    no_hooks: bool,
    /// Show what would change, and change nothing.
    #[arg(long, conflicts_with = "yes")]
    dry_run: bool,
    /// Do not ask first.
    #[arg(long, short)]
    yes: bool,
    /// Take reqall out of every harness again. The memories stay.
    #[arg(long, conflicts_with = "no_hooks")]
    remove: bool,
}

#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum Name {
    Claude,
    Codex,
    Gemini,
    Antigravity,
    Cursor,
    Opencode,
    Omp,
    Pi,
}

impl Name {
    const ALL: [Name; 8] = [
        Name::Claude,
        Name::Codex,
        Name::Gemini,
        Name::Antigravity,
        Name::Cursor,
        Name::Opencode,
        Name::Omp,
        Name::Pi,
    ];

    fn title(self) -> &'static str {
        match self {
            Name::Claude => "Claude Code",
            Name::Codex => "Codex",
            Name::Gemini => "Gemini CLI",
            Name::Antigravity => "Antigravity",
            Name::Cursor => "Cursor",
            Name::Opencode => "OpenCode",
            Name::Omp => "OMP",
            Name::Pi => "Pi",
        }
    }

    /// What the user still has to know or do.
    fn note(self, hooks: bool) -> Option<&'static str> {
        match self {
            Name::Codex if hooks => Some(
                "open /hooks in Codex once and trust the reqall hook: Codex skips it until then",
            ),
            Name::Cursor | Name::Opencode | Name::Omp => {
                Some("no automatic brief here: agents are told to call `brief` themselves")
            }
            Name::Pi => Some(
                "Pi has no MCP: its sessions are searchable, and an agent can run `reqall recall` itself",
            ),
            _ => None,
        }
    }
}

/// Where the harnesses keep their settings.
struct Places {
    home: PathBuf,
    claude: PathBuf,
    /// Claude Code's own state file, where its user-level MCP servers are.
    claude_state: PathBuf,
    codex: PathBuf,
    opencode: PathBuf,
    path: Vec<PathBuf>,
}

impl Places {
    fn from_env() -> Result<Places, String> {
        let set = |key: &str| std::env::var_os(key).filter(|v| !v.is_empty());
        let home = PathBuf::from(set("HOME").ok_or("HOME is not set")?);
        let own = set("CLAUDE_CONFIG_DIR").map(PathBuf::from);
        Ok(Places {
            claude_state: own.as_ref().unwrap_or(&home).join(".claude.json"),
            claude: own.unwrap_or_else(|| home.join(".claude")),
            codex: set("CODEX_HOME").map_or_else(|| home.join(".codex"), PathBuf::from),
            opencode: set("XDG_CONFIG_HOME")
                .map_or_else(|| home.join(".config"), PathBuf::from)
                .join("opencode"),
            path: set("PATH")
                .map(|path| std::env::split_paths(&path).collect())
                .unwrap_or_default(),
            home,
        })
    }

    fn has_program(&self, name: &str) -> bool {
        self.path.iter().any(|dir| dir.join(name).is_file())
    }

    fn found(&self, name: Name) -> bool {
        let home = |rest: &str| self.home.join(rest).exists();
        match name {
            Name::Claude => self.has_program("claude") || self.claude.exists(),
            Name::Codex => self.has_program("codex") || self.codex.exists(),
            // `~/.gemini` alone may be Antigravity's.
            Name::Gemini => self.has_program("gemini") || home(".gemini/settings.json"),
            Name::Antigravity => {
                self.has_program("agy")
                    || self.has_program("antigravity")
                    || home(".gemini/antigravity")
                    || home(".gemini/antigravity-cli")
            }
            Name::Cursor => {
                self.has_program("cursor") || self.has_program("cursor-agent") || home(".cursor")
            }
            Name::Opencode => self.has_program("opencode") || self.opencode.exists(),
            Name::Omp => self.has_program("omp") || home(".omp/agent"),
            Name::Pi => self.has_program("pi") || home(".pi/agent"),
        }
    }

    fn steps(&self, name: Name) -> Vec<Step> {
        let exe = this_exe().display().to_string();
        let server = json!({"command": exe, "args": ["mcp"]});
        let member = |path: PathBuf, value: Value| Step::Member {
            path,
            keys: vec!["mcpServers", SERVER],
            value,
        };
        let hook = |path: PathBuf, event, harness: HookHarness, timeout| Step::Hook {
            path,
            site: HookSite {
                event,
                command: command_line(&["hook", "prompt", "--harness", harness.name()]),
                timeout,
            },
        };
        let words = |words: &[&str]| words.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        match name {
            Name::Claude => vec![
                Step::Program {
                    file: self.claude_state.clone(),
                    add: words(&[
                        "claude", "mcp", "add", "--scope", "user", SERVER, "--", &exe, "mcp",
                    ]),
                    remove: Some(words(&[
                        "claude", "mcp", "remove", "--scope", "user", SERVER,
                    ])),
                },
                hook(
                    self.claude.join("settings.json"),
                    "UserPromptSubmit",
                    HookHarness::Claude,
                    5,
                ),
            ],
            Name::Codex => vec![
                Step::Program {
                    file: self.codex.join("config.toml"),
                    add: words(&["codex", "mcp", "add", SERVER, "--", &exe, "mcp"]),
                    remove: Some(words(&["codex", "mcp", "remove", SERVER])),
                },
                hook(
                    self.codex.join("hooks.json"),
                    "UserPromptSubmit",
                    HookHarness::Codex,
                    5,
                ),
            ],
            Name::Gemini => {
                let settings = self.home.join(".gemini/settings.json");
                vec![
                    member(settings.clone(), server),
                    // Gemini CLI counts in milliseconds.
                    hook(settings, "BeforeAgent", HookHarness::Gemini, 5_000),
                ]
            }
            Name::Antigravity => vec![
                member(self.home.join(".gemini/config/mcp_config.json"), server),
                Step::Member {
                    path: self.home.join(".gemini/config/hooks.json"),
                    keys: vec![SERVER],
                    value: json!({"PreInvocation": [{
                        "type": "command",
                        "command": command_line(
                            &["hook", "prompt", "--harness", HookHarness::Antigravity.name()],
                        ),
                        "timeout": 5,
                    }]}),
                },
            ],
            Name::Cursor => vec![member(self.home.join(".cursor/mcp.json"), server)],
            Name::Opencode => {
                let files = ["opencode.jsonc", "opencode.json"].map(|f| self.opencode.join(f));
                let holds = |file: &&PathBuf| server_state(file, &exe) != State::Absent;
                let file = files.iter().find(holds);
                let mut add = words(&["opencode", "mcp", "add", SERVER, "--", &exe, "mcp"]);
                if opencode_asks_where() {
                    add.insert(4, "--global".to_owned());
                }
                vec![Step::Program {
                    file: file
                        .or_else(|| files.iter().find(|file| file.exists()))
                        .unwrap_or(&files[0])
                        .clone(),
                    add,
                    remove: None,
                }]
            }
            Name::Omp => vec![member(
                self.home.join(".omp/agent/mcp.json"),
                json!({"type": "stdio", "command": exe, "args": ["mcp"]}),
            )],
            Name::Pi => Vec::new(),
        }
    }
}

/// One change to one harness.
#[derive(Debug, Clone, PartialEq)]
enum Step {
    /// The harness's own command, which knows its own file.
    Program {
        file: PathBuf,
        add: Vec<String>,
        /// None: it has no command for that, and the entry is cut out of its file.
        remove: Option<Vec<String>>,
    },
    Member {
        path: PathBuf,
        keys: Vec<&'static str>,
        value: Value,
    },
    Hook {
        path: PathBuf,
        site: HookSite,
    },
}

/// What a step found in the harness's settings.
#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Absent,
    /// As this binary would write it.
    Present,
    /// The same, and turned off in the harness.
    Off,
    /// Another copy of reqall, as setup would have written it for that one. How it is run.
    Another(String),
    /// A server of the same name that is something else, and what.
    Other(String),
    /// The file cannot be read, so nobody knows. Why.
    Unknown(String),
}

impl Step {
    fn is_hook(&self) -> bool {
        match self {
            Step::Program { .. } => false,
            Step::Member { keys, .. } => keys.len() == 1,
            Step::Hook { .. } => true,
        }
    }

    fn state(&self) -> State {
        match self {
            Step::Program { file, add, .. } => server_state(file, &add[add.len() - 2]),
            Step::Member { path, keys, value } => {
                let held = match settings(path) {
                    Ok(held) => held,
                    Err(e) => return State::Unknown(e),
                };
                let mut held = Some(&held);
                for key in keys {
                    held = held.and_then(|v| v.get(key));
                }
                match (held, value.get("command").and_then(Value::as_str)) {
                    (None, _) => State::Absent,
                    (Some(entry), Some(exe)) => entry_state(entry, exe),
                    (Some(held), None) if held == value => State::Present,
                    (Some(held), None) => match only_hook(held) {
                        Some(command) => State::Another(format!("`{command}`")),
                        None => State::Other("something else".to_owned()),
                    },
                }
            }
            Step::Hook { path, site } => {
                let held = match settings(path) {
                    Ok(held) => held,
                    Err(e) => return State::Unknown(e),
                };
                let commands = held
                    .pointer(&format!("/hooks/{}", site.event))
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|entry| entry.get("hooks")?.as_array())
                    .flatten()
                    .filter_map(|hook| hook.get("command")?.as_str());
                let mut other = None;
                for command in commands {
                    if command == site.command {
                        return State::Present;
                    }
                    if runs_our_hook(command) {
                        other = Some(format!("`{command}`"));
                    }
                }
                other.map_or(State::Absent, State::Another)
            }
        }
    }

    fn file(&self) -> &Path {
        let (Step::Program { file: path, .. }
        | Step::Member { path, .. }
        | Step::Hook { path, .. }) = self;
        path
    }

    /// Whether its file, which is not readable as settings, may have reqall in it.
    fn may_mention_reqall(&self) -> bool {
        std::fs::read(self.file())
            .map_or(true, |text| String::from_utf8_lossy(&text).contains(SERVER))
    }

    fn describe(&self, remove: bool) -> String {
        match (self, remove) {
            (Step::Program { add, .. }, false) => format!("run   {}", add.join(" ")),
            (
                Step::Program {
                    remove: Some(words),
                    ..
                },
                true,
            ) => {
                format!("run   {}", words.join(" "))
            }
            (Step::Program { file, .. }, true) => {
                format!("edit  {}: remove the {SERVER} server", file.display())
            }
            (Step::Member { path, keys, value }, false) => {
                format!("edit  {}: {} = {value}", path.display(), keys.join("."))
            }
            (Step::Member { path, keys, .. }, true) => {
                format!("edit  {}: remove {}", path.display(), keys.join("."))
            }
            (Step::Hook { path, site }, false) => format!(
                "edit  {}: hooks.{} runs `{}`",
                path.display(),
                site.event,
                site.command
            ),
            (Step::Hook { path, .. }, true) => {
                format!("edit  {}: remove the reqall hook", path.display())
            }
        }
    }

    fn apply(&self, remove: bool) -> Result<(), String> {
        match (self, remove) {
            (Step::Program { file, add, .. }, false) => run_program(file, add),
            (
                Step::Program {
                    file,
                    remove: Some(words),
                    ..
                },
                true,
            ) => run_program(file, words),
            (Step::Program { file, .. }, true) => {
                for keys in [&["mcp", "servers", SERVER][..], &["mcp", SERVER]] {
                    let cut = uninstall_commented(file, keys);
                    if cut.map_err(|e| format!("{e}. Delete its {SERVER} server by hand"))? {
                        break;
                    }
                }
                Ok(())
            }
            (Step::Member { path, keys, value }, false) => {
                install_member(path, keys, value).map(|_| ())
            }
            (Step::Member { path, keys, .. }, true) => uninstall_member(path, keys).map(|_| ()),
            (Step::Hook { path, site }, false) => install_hook(path, site).map(|_| ()),
            (Step::Hook { path, site }, true) => uninstall_hook(path, site.event).map(|_| ()),
        }
    }
}

/// Whether this OpenCode wants to be told that a server is for every project. Older ones take it
/// so, and refuse the word.
fn opencode_asks_where() -> bool {
    Command::new("opencode")
        .args(["mcp", "add", "--help"])
        .stdin(Stdio::null())
        .output()
        .is_ok_and(|out| {
            let help = [out.stdout, out.stderr].concat();
            String::from_utf8_lossy(&help).contains("--global")
        })
}

/// The settings at `path`, or an empty object where there is no file.
fn settings(path: &Path) -> Result<Value, String> {
    let (text, _) = read_settings(&behind_link(path))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: is not JSON: {e}", path.display()))
}

/// What the `reqall` server is in a harness's own settings file: TOML for Codex, JSON for
/// Claude Code and OpenCode. `exe` is this binary.
fn server_state(file: &Path, exe: &str) -> State {
    let text = match read_settings(&behind_link(file)) {
        Ok((_, false)) => return State::Absent,
        Ok((text, true)) => text,
        Err(e) => return State::Unknown(e),
    };
    if file.extension().is_some_and(|ext| ext == "toml") {
        // An empty file is read as an empty JSON object.
        let text = if text == "{}" { "" } else { &text };
        let table: Value = match toml::from_str(text) {
            Ok(table) => table,
            Err(e) => {
                let why = e.message();
                return State::Unknown(format!("{}: is not TOML: {why}", file.display()));
            }
        };
        return table
            .pointer("/mcp_servers/reqall")
            .map_or(State::Absent, |entry| entry_state(entry, exe));
    }
    // OpenCode's may have comments.
    let value: Value = match serde_json::from_str(&without_comments(&text)) {
        Ok(value) => value,
        Err(e) => return State::Unknown(format!("{}: is not JSON: {e}", file.display())),
    };
    ["/mcpServers/reqall", "/mcp/servers/reqall", "/mcp/reqall"]
        .iter()
        .find_map(|at| value.pointer(at))
        .map_or(State::Absent, |entry| entry_state(entry, exe))
}

/// Whether a server's entry runs `exe mcp`. A harness may add settings of its own to it.
fn entry_state(entry: &Value, exe: &str) -> State {
    let command = entry.get("command");
    let words = |value: Option<&Value>| -> Vec<String> {
        let words = value.and_then(Value::as_array).into_iter().flatten();
        words
            .map(|w| w.as_str().unwrap_or_default().to_owned())
            .collect()
    };
    // OpenCode has the program and its arguments in one list.
    let line = match command.and_then(Value::as_str) {
        Some(program) => [vec![program.to_owned()], words(entry.get("args"))].concat(),
        None => words(command),
    };
    let flag = |key: &str| entry.get(key).and_then(Value::as_bool);
    if line == [exe, "mcp"] {
        let off = flag("enabled") == Some(false) || flag("disabled") == Some(true);
        return if off { State::Off } else { State::Present };
    }
    if let [program, word] = &line[..]
        && word == "mcp"
        && Path::new(program)
            .file_name()
            .is_some_and(|name| name == SERVER)
    {
        return State::Another(format!("`{program}`"));
    }
    // The arguments and the address may hold a key, and stay out of the terminal.
    State::Other(match line.first() {
        Some(program) if program == exe => format!("`{program}` with other arguments"),
        Some(program) => format!("`{program}`"),
        None if entry.get("url").is_some() => "a server at another address".to_owned(),
        None => "something else".to_owned(),
    })
}

/// The command of a hook of Antigravity's that runs reqall and nothing else.
fn only_hook(held: &Value) -> Option<&str> {
    let events = held.as_object().filter(|events| events.len() == 1)?;
    let hooks = events.get("PreInvocation")?.as_array()?;
    let [hook] = &hooks[..] else {
        return None;
    };
    hook.get("command")?
        .as_str()
        .filter(|command| runs_our_hook(command))
}

fn run_program(file: &Path, words: &[String]) -> Result<(), String> {
    let file = behind_link(file);
    // The harness may well rename a new file over it.
    if is_read_only(&file) {
        return Err(format!("{} is read-only", file.display()));
    }
    // Codex wants the folder that CODEX_HOME names to be there.
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    backup_once(&file, file.exists())?;
    let shown = words.join(" ");
    let out = Command::new(&words[0])
        .args(&words[1..])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("`{shown}`: {e}"))?;
    if out.status.success() {
        return Ok(());
    }
    let said = String::from_utf8_lossy(&out.stderr);
    Err(format!("`{shown}` failed: {}", said.trim()))
}

/// Runs `reqall setup`.
pub fn run(opts: &Options) -> ExitCode {
    match setup(opts) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("reqall setup: {e}");
            ExitCode::FAILURE
        }
    }
}

fn setup(opts: &Options) -> Result<ExitCode, String> {
    let places = Places::from_env()?;
    let exe = this_exe().display().to_string();
    // A hook is run by a shell in one harness and without one in another, and no way of writing
    // these is right for both.
    if !opts.remove && exe.contains(|c: char| c.is_control() || "\"'`$\\".contains(c)) {
        return Err(format!(
            "{exe:?} holds a quote, a backslash or a `$`, and a hook cannot name it safely: \
             move reqall to another folder"
        ));
    }
    let chosen: Vec<Name> = if opts.harnesses.is_empty() {
        let found = |name: &Name| opts.remove || places.found(*name);
        Name::ALL.into_iter().filter(found).collect()
    } else {
        opts.harnesses.clone()
    };
    if chosen.is_empty() {
        println!("No agent harness was found on this machine. Name one with --harness.");
        return Ok(ExitCode::from(EXIT_REFUSED));
    }

    let mut plan: Vec<(Name, Step)> = Vec::new();
    let mut failed = false;
    for name in &chosen {
        let steps = places.steps(*name);
        let mut lines = Vec::new();
        for step in steps {
            if opts.no_hooks && step.is_hook() {
                continue;
            }
            match (step.state(), opts.remove) {
                (State::Present, false) => lines.push("already set up".to_owned()),
                (State::Off, false) => {
                    lines.push("already set up, but turned off in its settings".to_owned());
                }
                (State::Absent, true) => continue,
                (State::Unknown(_), true) if !step.may_mention_reqall() => continue,
                (State::Another(what), false) => lines.push(format!(
                    "left alone: its reqall is {what} (`--remove` takes it out)"
                )),
                (State::Other(what), remove) => {
                    let rest = if remove {
                        ""
                    } else {
                        ". For this one, take that out by hand"
                    };
                    lines.push(format!(
                        "left alone: its reqall is {what}, which setup did not put there{rest}"
                    ));
                }
                (State::Unknown(why), remove) => {
                    failed = true;
                    let rest = if remove {
                        ". If reqall is in it, take it out by hand"
                    } else {
                        ""
                    };
                    lines.push(format!("left alone: {why}{rest}"));
                }
                _ => {
                    let mut line = step.describe(opts.remove);
                    let file = behind_link(step.file());
                    if step.file().is_symlink() {
                        line.push_str(&format!(" (a link to {})", file.display()));
                    }
                    lines.push(line);
                    plan.push((*name, step));
                }
            }
        }
        lines.dedup();
        if lines.is_empty() && opts.remove {
            continue;
        }
        println!("{}", name.title());
        for line in lines {
            println!("  {line}");
        }
        if !opts.remove
            && let Some(note) = name.note(!opts.no_hooks)
        {
            println!("  note: {note}");
        }
    }
    let done = |failed| {
        if failed {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        }
    };
    if opts.dry_run {
        if plan.is_empty() {
            println!("Nothing to change.");
        }
        return Ok(done(failed));
    }
    // A hive that an older version left running is started again as this one, by the next agent
    // that calls.
    let refresh = || {
        if !opts.remove
            && let Err(e) = config::follow_this_config()
        {
            eprintln!("reqall setup: {e}");
        }
        if let Some(socket) = config::own_socket()
            && let Err(e) = own_hive::stop_outdated(&socket)
        {
            eprintln!("reqall setup: {e}");
        }
    };
    if plan.is_empty() {
        refresh();
        println!("Nothing to change.");
        return Ok(done(failed));
    }
    if !opts.yes && !agreed()? {
        println!("Nothing was changed.");
        return Ok(done(failed));
    }

    for (name, step) in &plan {
        if let Err(e) = step.apply(opts.remove) {
            failed = true;
            eprintln!("{}: {e}", name.title());
        }
    }
    refresh();
    if failed {
        return Ok(ExitCode::FAILURE);
    }
    if opts.remove {
        let state = config::state_dir().unwrap_or_default();
        println!("Done. The memories are still in {}.", state.display());
    } else {
        println!("Done. Sessions you start from now on share one memory.");
    }
    Ok(ExitCode::SUCCESS)
}

/// Asks on the terminal. Where there is none, nothing is changed without `--yes`.
fn agreed() -> Result<bool, String> {
    if !std::io::stdin().is_terminal() {
        println!("Not a terminal: run it again with --yes to make these changes.");
        return Ok(false);
    }
    print!("Make these changes? [y/N] ");
    std::io::stdout().flush().map_err(|e| e.to_string())?;
    let mut answer = String::new();
    std::io::stdin()
        .lock()
        .read_line(&mut answer)
        .map_err(|e| e.to_string())?;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes"))
}
