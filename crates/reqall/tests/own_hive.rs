//! The hive that reqall looks after itself, in a home directory where nothing was set up.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

/// An empty home directory. Its hive is stopped with it.
struct Home(tempfile::TempDir);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = self.command(&["hive", "stop"]).output();
    }
}

struct Served(std::process::Child);

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Home {
    fn new() -> Home {
        Home(tempfile::tempdir().unwrap())
    }

    fn state(&self) -> PathBuf {
        self.0.path().join(".local/state/reqall")
    }

    fn config(&self, name: &str) -> PathBuf {
        self.0.path().join(".config/reqall").join(name)
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_reqall"));
        command
            .args(args)
            .env_clear()
            .env("HOME", self.0.path())
            .env("PATH", "/usr/bin:/bin")
            .env("T3CODE_STATE_DB", self.0.path().join("no-such.sqlite"));
        // Tests have no terminal, where these would be the owner's.
        if !matches!(args.first(), Some(&"mcp" | &"hook")) {
            command.env("REQALL_PRINCIPAL", "owner");
        }
        command
    }

    /// A hive that is run by hand, once it listens on `socket`.
    fn serve(&self, socket: &Path) -> Served {
        let hive = Served(self.command(&["hive", "serve"]).spawn().unwrap());
        let started = std::time::Instant::now();
        while !socket.exists() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        hive
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let out = self.run(args);
        assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
        text(&out.stdout)
    }

    fn with_stdin(&self, args: &[&str], stdin: &str) -> String {
        let mut child = self
            .command(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(stdin.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
        text(&out.stdout)
    }

    /// One tool call of an MCP session in `client`, as a harness makes it.
    fn mcp(&self, client: &str, tool: &str, arguments: Value) -> String {
        self.mcp_with(client, json!({"name": tool, "arguments": arguments}))
    }

    fn mcp_with(&self, client: &str, call: Value) -> String {
        let lines = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": client, "version": "1"}}}),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": call}),
        ];
        let input: String = lines.iter().map(|line| format!("{line}\n")).collect();
        let out = self.with_stdin(&["mcp"], &input);
        let reply: Value = serde_json::from_str(out.lines().last().unwrap()).unwrap();
        assert_ne!(reply["result"]["isError"], json!(true), "{reply}");
        reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("{reply}"))
            .to_owned()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn mode(path: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn what_one_harness_saves_another_finds_with_nothing_set_up() {
    let home = Home::new();
    let note = json!({"text": "The parser of harbor reads its input twice", "kind": "fact",
        "scope": "harbor", "source": "conversation"});
    home.mcp("claude-code", "remember", note);
    let found = home.mcp(
        "codex-mcp-client",
        "recall",
        json!({"query": "harbor parser"}),
    );
    assert!(found.contains("reads its input twice"), "{found}");
    assert!(
        home.ok(&["recall", "parser"])
            .contains("reads its input twice")
    );

    // Each has a token of its own, and nobody else can read any of it.
    let tokens = home.ok(&["token", "list"]);
    for who in ["owner", "claude", "codex"] {
        assert!(tokens.contains(who), "{who}: {tokens}");
    }
    assert_eq!(mode(&home.state().join("tokens.toml")), 0o600);
    assert_eq!(mode(&home.state().join("hive.sock")), 0o600);
    assert_eq!(mode(&home.state().join("hive.db")), 0o600);
    assert_eq!(mode(&home.state().join("hive.log")), 0o600);
}

#[test]
fn a_stopped_hive_starts_again_with_what_it_held() {
    let home = Home::new();
    assert_eq!(home.run(&["hive", "status"]).status.code(), Some(1));
    let save = [
        "remember",
        "The queue is drained at noon",
        "--kind",
        "fact",
        "--source",
        "conversation",
    ];
    home.ok(&save);
    assert!(home.ok(&["hive", "status"]).starts_with("running"));
    assert_eq!(home.ok(&["hive", "stop"]).trim(), "stopped");
    assert_eq!(home.run(&["hive", "status"]).status.code(), Some(1));
    assert!(home.ok(&["hive", "stop"]).contains("not running"));
    assert!(home.ok(&["recall", "queue"]).contains("drained at noon"));
}

#[test]
fn many_that_need_the_hive_at_once_start_one() {
    let home = Home::new();
    let children: Vec<_> = (0..8)
        .map(|n| {
            let fact = format!("Worker number {n} keeps its own ledger of parcels");
            home.command(&[
                "remember",
                &fact,
                "--kind",
                "fact",
                "--source",
                "conversation",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
        })
        .collect();
    for child in children {
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
    }
    assert_eq!(home.ok(&["list"]).matches("ledger of parcels").count(), 8);
}

/// Naming a hive says that its owner starts it and hands out its tokens.
#[test]
fn a_hive_that_the_config_names_is_neither_started_nor_given_tokens() {
    let home = Home::new();
    let socket = home.0.path().join("elsewhere.sock");
    std::fs::create_dir_all(home.config("")).unwrap();
    std::fs::write(
        home.config("config.toml"),
        format!("hive = \"unix:{}\"\n", socket.display()),
    )
    .unwrap();
    let out = home.run(&["recall", "anything"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(!home.config("tokens.toml").exists() && !home.state().join("tokens.toml").exists());
    assert!(!home.state().join("hive.db").exists() && !socket.exists());
}

#[test]
fn a_leaked_secret_is_purged_although_the_hive_runs() {
    let home = Home::new();
    let save = [
        "remember",
        "The door opens to swordfish",
        "--kind",
        "fact",
        "--source",
        "conversation",
    ];
    home.ok(&save);
    assert!(home.ok(&["list"]).contains("swordfish"));
    let out = home.ok(&["hive", "purge", "1"]);
    assert!(!out.contains("swordfish"), "{out}");
    assert!(!home.ok(&["list"]).contains("swordfish"));
    let db = std::fs::read(home.state().join("hive.db")).unwrap();
    assert!(!db.windows(9).any(|bytes| bytes == b"swordfish"));
}

const SESSION: &str = "00000000-0000-4000-8000-00000000c0de";

impl Home {
    fn configure(&self, text: &str) {
        std::fs::create_dir_all(self.config("")).unwrap();
        std::fs::write(self.config("config.toml"), text).unwrap();
    }

    fn remember(&self, text: &str) {
        let args = [
            "remember",
            text,
            "--kind",
            "fact",
            "--source",
            "conversation",
        ];
        self.ok(&args);
    }

    /// A Claude Code transcript of one message.
    fn session(&self, id: &str, says: &str) {
        let folder = self.0.path().join(".claude/projects/-w-harbor");
        std::fs::create_dir_all(&folder).unwrap();
        let turn = json!({"type": "user", "sessionId": id, "cwd": "/w/harbor",
            "timestamp": "2026-01-02T03:04:05Z",
            "message": {"role": "user", "content": says}});
        std::fs::write(folder.join(format!("{id}.jsonl")), format!("{turn}\n")).unwrap();
    }

    /// How many transcripts the vault holds.
    fn kept(&self) -> usize {
        let out = self.ok(&["hive", "vault", "verify"]);
        let verified = out.split("verified ").nth(1).unwrap();
        verified.split(',').next().unwrap().parse().unwrap()
    }
}

/// Which folder an agent's environment names for its config must not decide whether it gets in.
#[test]
fn agents_with_config_folders_of_their_own_share_the_hive() {
    let home = Home::new();
    home.remember("The queue is drained at noon");
    let out = home
        .command(&["recall", "queue"])
        .env("XDG_CONFIG_HOME", home.0.path().join("other"))
        .env("CODEX_THREAD_ID", SESSION)
        .output()
        .unwrap();
    assert!(text(&out.stdout).contains("drained at noon"), "{out:?}");
}

#[test]
fn a_command_in_a_codex_session_is_codexs_and_can_hand_off() {
    let home = Home::new();
    let run = |args: &[&str]| {
        let out = home
            .command(args)
            .env_remove("REQALL_PRINCIPAL")
            .env("CODEX_THREAD_ID", SESSION)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
        text(&out.stdout)
    };
    let fact = "The queue is drained at noon";
    run(&[
        "remember",
        fact,
        "--kind",
        "fact",
        "--source",
        "conversation",
    ]);
    let shown = run(&["show", "1"]);
    assert!(shown.contains("author=codex@"), "{shown}");
    run(&["handoff", "--scope", "harbor", "--worked-on", "the queue"]);
}

/// Only Codex means its session by that. Two clients that call every thread "main" would write
/// over each other's handoffs.
#[test]
fn a_thread_id_from_another_client_is_not_its_session() {
    let home = Home::new();
    let handoff = |client: &str, work: &str| {
        let call = json!({"name": "handoff", "_meta": {"threadId": "main"},
            "arguments": {"scope": "harbor", "worked_on": work}});
        home.mcp_with(client, call)
    };
    handoff("claude-code", "the parser");
    let second = handoff("claude-code", "the queue");
    assert!(!second.contains("in place of"), "{second}");
    // Nor does a client that only has it in its name.
    handoff("editor-with-codex-support", "the winch");
    let second = handoff("editor-with-codex-support", "the rope");
    assert!(!second.contains("in place of"), "{second}");
    handoff("codex-mcp-client", "the crane");
    let again = handoff("codex-mcp-client", "the crane, again");
    assert!(again.contains("in place of"), "{again}");
}

/// Codex names its session with each MCP call, and its transcript `rollout-<time>-<session>`.
#[test]
fn words_quoted_in_a_codex_session_are_found_in_its_transcript() {
    let home = Home::new();
    home.configure("keep_transcripts = true\n");
    let wanted = json!({"text": "The user wants tabs", "kind": "preference",
        "scope": "harbor", "source": "conversation", "quote": "always use tabs, please"});
    let call = json!({"name": "remember", "arguments": wanted, "_meta": {"threadId": SESSION}});
    home.mcp_with("codex-mcp-client", call);
    assert!(!home.ok(&["brief", "harbor"]).contains("always use tabs"));
    let folder = home.0.path().join(".codex/sessions/2026/01/02");
    std::fs::create_dir_all(&folder).unwrap();
    let line = |kind: &str, payload: Value| {
        json!({"timestamp": "2026-01-02T03:04:05Z", "type": kind, "payload": payload}).to_string()
    };
    let says = "Fix the parser and always use tabs, please";
    let lines = [
        line("session_meta", json!({"id": SESSION, "cwd": "/w/harbor"})),
        line(
            "response_item",
            json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": says}]}),
        ),
        line(
            "event_msg",
            json!({"type": "user_message", "message": says}),
        ),
    ];
    let name = format!("rollout-2026-01-02T03-04-05-{SESSION}.jsonl");
    std::fs::write(folder.join(name), lines.join("\n") + "\n").unwrap();
    home.ok(&["vault", "push"]);
    let brief = home.ok(&["brief", "harbor"]);
    assert!(
        brief.contains("always use tabs") && !brief.contains("not checked"),
        "{brief}"
    );
}

/// Pi, for one, says nothing in the environment of the commands it runs.
#[test]
fn a_command_without_a_terminal_is_not_the_owners() {
    let home = Home::new();
    let fact = "The queue is drained at noon";
    let args = [
        "remember",
        fact,
        "--kind",
        "fact",
        "--source",
        "conversation",
    ];
    let out = home
        .command(&args)
        .env_remove("REQALL_PRINCIPAL")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out.stderr));
    let shown = home.ok(&["show", "1"]);
    assert!(
        shown.contains("trust=agent") && shown.contains("author=agent@"),
        "{shown}"
    );
}

#[test]
fn nobody_else_can_look_into_what_reqall_writes() {
    let home = Home::new();
    home.session("s1", "Why does the conveyor belt stutter at noon?");
    home.ok(&["index"]);
    let asks = json!({"session_id": "s1", "prompt": "fix the bug", "cwd": home.0.path()});
    home.with_stdin(&["hook", "prompt"], &asks.to_string());
    let mut folders = vec![home.state()];
    while let Some(folder) = folders.pop() {
        assert_eq!(mode(&folder), 0o700, "{}", folder.display());
        for entry in std::fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else {
                assert_eq!(mode(&path) & 0o077, 0, "{}", path.display());
            }
        }
    }
}

/// A harness may give what it starts a config directory of its own.
#[test]
fn the_hive_goes_by_the_owners_config_whoever_starts_it() {
    let home = Home::new();
    home.configure("index_sessions = false\n");
    home.session("s1", "Why does the conveyor belt stutter at noon?");
    let theirs = home.0.path().join("harness-config");
    let says = "index_sessions = true\nkeep_transcripts = true\n";
    std::fs::create_dir_all(theirs.join("reqall")).unwrap();
    std::fs::write(theirs.join("reqall/config.toml"), says).unwrap();
    let with_theirs = |args: &[&str]| {
        let out = home.command(args).env("XDG_CONFIG_HOME", &theirs).output();
        let out = out.unwrap();
        assert!(out.status.success(), "{}", text(&out.stderr));
    };
    let goes_by = || {
        let status = home.ok(&["hive", "status"]);
        let line = status.lines().find_map(|l| l.strip_prefix("config:"));
        PathBuf::from(line.unwrap().trim())
    };
    with_theirs(&["recall", "conveyor"]);
    assert_eq!(goes_by(), home.config("config.toml"));
    let found = home.ok(&["session-search", "conveyor"]);
    assert!(!found.contains("stutter"), "{found}");
    assert!(!home.state().join("vault").exists());

    // An owner whose own place that is says so by running setup there.
    with_theirs(&["setup", "--harness", "pi", "--yes"]);
    assert_eq!(goes_by(), theirs.join("reqall/config.toml"));

    // The place counts without a file in it too, which means the defaults.
    std::fs::remove_dir_all(home.config("")).unwrap();
    home.ok(&["setup", "--harness", "pi", "--yes"]);
    let out = home
        .command(&["hive", "status"])
        .env("XDG_CONFIG_HOME", &theirs)
        .output()
        .unwrap();
    let line = format!("config:   {}\n", home.config("config.toml").display());
    assert!(text(&out.stdout).contains(&line), "{out:?}");
}

/// Where the owner's config names another hive, or cannot be read, no harness's own config lets
/// one start here, with what that config would have it keep.
#[test]
fn no_hive_starts_that_the_owners_config_does_not_ask_for() {
    let home = Home::new();
    home.session("s1", "Why does the conveyor belt stutter at noon?");
    let theirs = home.0.path().join("harness-config");
    std::fs::create_dir_all(theirs.join("reqall")).unwrap();
    std::fs::write(
        theirs.join("reqall/config.toml"),
        "keep_transcripts = true\n",
    )
    .unwrap();
    for noted in [false, true] {
        if noted {
            std::fs::remove_dir_all(home.config("")).unwrap();
            home.ok(&["setup", "--harness", "pi", "--yes"]);
        }
        for (config, why) in [
            ("hive = \"unix:/nowhere/my.sock\"\n", "names another one"),
            ("keep_transcripts =\n", "cannot be read"),
        ] {
            home.configure(config);
            let out = home
                .command(&["recall", "conveyor"])
                .env("XDG_CONFIG_HOME", &theirs)
                .output()
                .unwrap();
            assert!(!out.status.success());
            assert!(text(&out.stderr).contains(why), "{out:?}");
            assert!(!home.state().join("hive.sock").exists());
            assert!(!home.state().join("vault").exists());
        }
        let out = home.run(&["hive", "serve"]);
        assert!(!out.status.success(), "{out:?}");
    }
}

/// The name of a hive of one's own goes into the config while reqall's still runs.
#[test]
fn a_hive_that_is_named_later_takes_the_database_over() {
    for name in ["my.sock", ".local/state/reqall/hive.sock"] {
        named_later(name);
    }
}

fn named_later(name: &str) {
    let home = Home::new();
    home.ok(&[
        "remember",
        "The queue is drained at noon",
        "--kind",
        "fact",
        "--source",
        "conversation",
    ]);
    let socket = home.0.path().join(name);
    home.configure(&format!("hive = \"unix:{}\"\n", socket.display()));
    home.ok(&["token", "add", "owner"]);
    let hive = home.serve(&socket);
    let serves = format!("running, process {}\n", hive.0.id());
    let started = std::time::Instant::now();
    while !text(&home.run(&["hive", "status"]).stdout).contains(&serves) {
        assert!(started.elapsed().as_secs() < 30, "{name}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    let out = home.run(&["recall", "queue"]);
    drop(hive);
    assert!(text(&out.stdout).contains("drained at noon"), "{out:?}");
}

/// The hive that a config names is started by its owner, with the tokens made for it.
#[test]
fn a_named_hive_on_this_machine_and_its_clients_have_the_same_tokens() {
    let home = Home::new();
    let socket = home.0.path().join("my.sock");
    home.configure(&format!("hive = \"unix:{}\"\n", socket.display()));
    home.ok(&["token", "add", "owner"]);
    let hive = home.serve(&socket);
    let out = home.run(&["list"]);
    drop(hive);
    assert!(out.status.success(), "{}", text(&out.stderr));

    // Another machine is given the file that counts here, wherever that is.
    let kept = std::fs::read_to_string(home.config("tokens.toml")).unwrap();
    assert_eq!(home.ok(&["token", "export"]), kept);
}

/// The process at the other end is ended: it has to be a hive.
#[test]
fn only_a_hive_is_stopped() {
    let home = Home::new();
    std::fs::create_dir_all(home.state()).unwrap();
    let other = home.0.path().join("bus");
    let _bus = std::os::unix::net::UnixListener::bind(&other).unwrap();
    let socket = home.state().join("hive.sock");
    std::os::unix::fs::symlink(&other, &socket).unwrap();
    let out = home.run(&["hive", "stop"]);
    assert!(text(&out.stderr).contains("is a link"), "{out:?}");
    std::fs::remove_file(&socket).unwrap();
    let _bus = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    let out = home.run(&["hive", "stop"]);
    assert!(text(&out.stderr).contains("not a hive"), "{out:?}");
}

/// A link among the transcripts could lead to a key, and the vault keeps files as they are.
#[test]
fn a_link_among_the_transcripts_is_not_followed() {
    let home = Home::new();
    home.configure("keep_transcripts = true\n");
    home.session("s1", "Why does the conveyor belt stutter at noon?");
    let key = home.0.path().join("id_key");
    std::fs::write(&key, "a private key\n").unwrap();
    let project = home.0.path().join(".claude/projects/-w-harbor");
    std::os::unix::fs::symlink(&key, project.join("stolen.jsonl")).unwrap();
    let days = home.0.path().join(".codex/sessions");
    std::fs::create_dir_all(&days).unwrap();
    std::os::unix::fs::symlink(".", days.join("loop")).unwrap();
    // Nor one on the way to them.
    let elsewhere = home.0.path().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    for name in ["agent-1.jsonl", "transcript.jsonl"] {
        std::fs::write(elsewhere.join(name), "a private log\n").unwrap();
    }
    let brain = home.0.path().join(".gemini/antigravity/brain");
    for folder in [
        project.join("s1/subagents"),
        project.join("s2/subagents/workflow"),
        brain.join("c1/.system_generated/logs"),
        brain.join("c2/.system_generated"),
    ] {
        std::fs::create_dir_all(folder.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&elsewhere, folder).unwrap();
    }
    std::fs::create_dir_all(elsewhere.join("logs")).unwrap();
    std::fs::write(elsewhere.join("logs/transcript.jsonl"), "another\n").unwrap();
    home.ok(&["vault", "push"]);
    assert_eq!(home.kept(), 1);
}

#[test]
fn transcripts_can_be_kept_without_being_searchable() {
    let home = Home::new();
    home.configure("index_sessions = false\nkeep_transcripts = true\n");
    home.session("s1", "Why does the conveyor belt stutter at noon?");
    home.ok(&["vault", "push"]);
    assert_eq!(home.kept(), 1);
    let query = json!({"query": "conveyor stutter"});
    let found = home.mcp("codex-mcp-client", "session_search", query);
    assert!(!found.contains("conveyor belt"), "{found}");
}

/// Another database has nothing to do with the vault beside the hive's own.
#[test]
fn purging_from_another_database_leaves_the_vault_alone() {
    let home = Home::new();
    home.configure("keep_transcripts = true\n");
    home.session("s1", "Why does the conveyor belt stutter at noon?");
    home.ok(&["vault", "push"]);
    home.ok(&["hive", "stop"]);
    let copy = home.0.path().join("copy.db");
    let copy = copy.to_str().unwrap();
    home.ok(&["hive", "backup", "--to", copy]);
    let socket = home.0.path().join("copy.sock");
    let args = ["hive", "purge-session", "--db", copy, "--socket"];
    let out = home.run(&[&args[..], &[socket.to_str().unwrap(), "s1"]].concat());
    assert!(!out.status.success());
    assert!(text(&out.stderr).contains("--vault"), "{out:?}");
    assert_eq!(home.kept(), 1);
    home.ok(&["hive", "purge-session", "s1"]);
    assert_eq!(home.kept(), 0);
}

#[test]
fn what_a_restore_took_away_is_indexed_again() {
    let home = Home::new();
    home.remember("The queue is drained at noon");
    let backup = home.0.path().join("backup.db");
    let backup = backup.to_str().unwrap();
    home.ok(&["hive", "stop"]);
    home.ok(&["hive", "backup", "--to", backup]);
    home.session("s1", "Why does the conveyor belt stutter at noon?");
    let found = || {
        home.ok(&["index"]);
        let query = json!({"query": "conveyor stutter"});
        home.mcp("codex-mcp-client", "session_search", query)
    };
    assert!(found().contains("conveyor belt stutter"));
    home.ok(&["hive", "restore", "--from", backup]);
    assert!(found().contains("conveyor belt stutter"));
}

#[test]
fn setup_ends_the_hive_of_the_version_it_replaced() {
    let home = Home::new();
    let program = home.0.path().join("reqall");
    std::fs::copy(env!("CARGO_BIN_EXE_reqall"), &program).unwrap();
    let run = |args: &[&str]| {
        let env = home.command(&[]);
        let mut command = Command::new(&program);
        command.args(args).env_clear();
        for (key, value) in env.get_envs() {
            command.env(key, value.unwrap());
        }
        let out = command.output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", text(&out.stderr));
        text(&out.stdout)
    };
    run(&["list"]);
    let setup = ["setup", "--harness", "pi", "--yes"];
    run(&setup);
    let first = run(&["hive", "status"]);
    assert!(first.starts_with("running"), "{first}");

    let newer = home.0.path().join("newer");
    std::fs::copy(env!("CARGO_BIN_EXE_reqall"), &newer).unwrap();
    std::fs::rename(&newer, &program).unwrap();
    assert!(run(&setup).contains("Nothing to change"));
    assert_eq!(home.run(&["hive", "status"]).status.code(), Some(1));
    assert!(run(&["recall", "x"]).is_empty() || home.run(&["hive", "status"]).status.success());
}

/// Two start it at once, and the log of a start that failed says why.
#[test]
fn a_hive_that_cannot_start_says_why() {
    let home = Home::new();
    std::fs::create_dir_all(home.state()).unwrap();
    std::fs::write(home.state().join("hive.log"), "an older line\n").unwrap();
    std::fs::write(
        home.state().join("hive.db"),
        "this is no database at all, not one bit",
    )
    .unwrap();
    let out = home.run(&["recall", "x"]);
    assert_eq!(out.status.code(), Some(2));
    let said = text(&out.stderr);
    assert!(
        said.contains("hive did not start") && said.contains("hive.db"),
        "{said}"
    );
    let log = std::fs::read_to_string(home.state().join("hive.log")).unwrap();
    assert!(log.starts_with("an older line\n"), "{log}");
}

#[test]
fn past_sessions_can_be_searched_from_another_harness() {
    let home = Home::new();
    let folder = home.0.path().join(".claude/projects/-w-harbor");
    std::fs::create_dir_all(&folder).unwrap();
    let turn = json!({"type": "user", "sessionId": "s1", "cwd": "/w/harbor",
        "timestamp": "2026-01-02T03:04:05Z",
        "message": {"role": "user", "content": "Why does the conveyor belt stutter at noon?"}});
    std::fs::write(folder.join("s1.jsonl"), format!("{turn}\n")).unwrap();
    home.ok(&["index", "--all"]);
    let found = home.mcp(
        "codex-mcp-client",
        "session_search",
        json!({"query": "conveyor stutter"}),
    );
    assert!(found.contains("conveyor belt stutter"), "{found}");
}

#[test]
fn the_first_message_of_a_session_gets_the_brief_of_the_project_it_works_in() {
    let home = Home::new();
    let project = home.0.path().join("harbor");
    std::fs::create_dir_all(project.join(".git")).unwrap();
    let note = json!({"text": "The parser of harbor reads its input twice", "kind": "fact",
        "scope": "harbor", "source": "conversation"});
    home.mcp("claude-code", "remember", note);
    let notes = home.ok(&["brief", "harbor"]);
    assert!(notes.contains("but notes are"), "{notes}");
    let left = json!({"scope": "harbor", "worked_on": "the parser of harbor"});
    let wanted = json!({"text": "The user wants tabs", "kind": "preference",
        "source": "conversation", "quote": "always use tabs, please"});
    home.mcp("claude-code", "remember", wanted);
    // One of an unknown harness too: nothing says that another agent opened its session.
    for client in ["claude-code", "some-new-harness"] {
        home.mcp(client, "handoff", left.clone());
    }
    for (harness, asks) in [
        (
            "codex",
            json!({"session_id": "s1", "prompt": "fix the bug", "cwd": project}),
        ),
        (
            "gemini",
            json!({"session_id": "s2", "prompt": "fix the bug", "cwd": project}),
        ),
        (
            "antigravity",
            json!({"conversationId": "s3", "rootConversationId": "s3",
            "lastUserInput": "fix the bug", "workspacePaths": [project]}),
        ),
    ] {
        let args = ["hook", "prompt", "--harness", harness];
        let first = home.with_stdin(&args, &asks.to_string());
        assert!(first.contains("the parser of harbor"), "{harness}: {first}");
        assert!(
            first.contains("always use tabs, please"),
            "{harness}: {first}"
        );
        let again = home.with_stdin(&args, &asks.to_string());
        assert!(
            !again.contains("the parser of harbor"),
            "{harness}: {again}"
        );
    }
}
