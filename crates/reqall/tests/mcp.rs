//! `reqall mcp`, end to end: the real binary speaking MCP over its stdin and stdout, against
//! an in-process hive on a temp socket, with `REQALL_CONFIG_DIR` pointing at a temp config.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::thread::JoinHandle;
use std::time::Duration;

use reqall::client::Client;
use reqall::config;
use reqall_core::render::HEADER;
use reqall_core::sessions::SESSION_HEADER;
use reqall_core::wire::Request;
use reqall_core::{Memory, NewMemory, Principal, Store, Tokens};
use reqall_hive::principals::Principals;
use reqall_hive::server::{Server, listen};
use serde_json::{Value, json};

const TOKENS: &str = "[tokens]\nowner = \"o-tok-123\"\nclaude = \"c-tok-123\"\nllama = \"d-tok-123\"\ngemma = \"gemma-tok-123\"\ngemini-4-neon = \"gem-tok-123\"\n\"gpt-6.2-sol\" = \"gpt-tok-123\"\n";
/// How long to wait for the server to answer before calling it hung.
const ANSWER_WITHIN: Duration = Duration::from_secs(30);

fn write(path: &Path, mode: u32, text: &str) {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)
        .unwrap();
    f.write_all(text.as_bytes()).unwrap();
}

/// A client config directory on machine `testbox` that names a hive socket, and the hive's
/// database; the hive itself is started with [`Rig::start_hive`].
struct Rig {
    dir: tempfile::TempDir,
}

impl Rig {
    fn new() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("client");
        std::fs::create_dir(&config).unwrap();
        write(&config.join(config::TOKENS_FILE), 0o600, TOKENS);
        write(
            &config.join(config::CONFIG_FILE),
            0o644,
            &format!(
                "machine = \"testbox\"\nhive = \"unix:{}\"\n",
                dir.path().join("hive.sock").display()
            ),
        );
        Rig { dir }
    }

    fn config_dir(&self) -> PathBuf {
        self.dir.path().join("client")
    }

    /// Starts the hive on the socket the config names (what its machine coming back up does).
    fn start_hive(&self) {
        let tokens = Tokens::load(&self.config_dir().join(config::TOKENS_FILE)).unwrap();
        let store = Store::open(&self.dir.path().join("hive.db")).unwrap();
        let server = Arc::new(Server::new(store, Principals::from_tokens(tokens)));
        let listener = listen(&self.dir.path().join("hive.sock")).unwrap();
        std::thread::spawn(move || server.serve(listener));
    }

    /// Another principal's connection to the same hive.
    fn client(&self, principal: Principal) -> Client {
        let (cfg, tokens) = config::load_from(&self.config_dir()).unwrap();
        Client::connect(&cfg, &tokens, principal).unwrap()
    }

    fn show(&self, id: i64) -> Memory {
        let value = self
            .client(Principal::owner())
            .call(Request::Show { id })
            .unwrap();
        serde_json::from_value(value).unwrap()
    }
}

/// A running `reqall mcp`, driven one message at a time.
struct Mcp {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    stderr: JoinHandle<String>,
    /// Everything the server printed, to check afterwards that no token was in it.
    seen: Vec<String>,
    next_id: i64,
}

impl Mcp {
    fn spawn(config_dir: &Path, session: Option<&str>) -> Mcp {
        Mcp::spawn_with(config_dir, session, &[], &[])
    }

    fn spawn_with(
        config_dir: &Path,
        session: Option<&str>,
        extra_args: &[&str],
        extra_env: &[(&str, &str)],
    ) -> Mcp {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_reqall"));
        cmd.arg("mcp")
            .args(extra_args)
            .env_clear()
            .env("REQALL_CONFIG_DIR", config_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(session) = session {
            cmd.env("REQALL_SESSION", session);
        }
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { return };
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        let stderr = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        Mcp {
            child,
            stdin,
            lines,
            stderr,
            seen: Vec::new(),
            next_id: 1,
        }
    }

    fn send(&mut self, message: &Value) {
        writeln!(self.stdin, "{message}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// The next line the server prints, which must be one JSON-RPC message.
    fn recv(&mut self) -> Value {
        let line = self
            .lines
            .recv_timeout(ANSWER_WITHIN)
            .expect("the server did not answer");
        self.seen.push(line.clone());
        let message: Value = serde_json::from_str(&line)
            .unwrap_or_else(|e| panic!("stdout holds something but JSON-RPC: {line:?}: {e}"));
        assert_eq!(message["jsonrpc"], "2.0", "{line}");
        message
    }

    fn notify(&mut self, method: &str) {
        self.send(&json!({"jsonrpc": "2.0", "method": method}));
    }

    /// Sends a request and returns its answer, which must carry the request's id.
    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let answer = self.recv();
        assert_eq!(answer["id"], id, "{answer}");
        answer
    }

    /// A tool call: whether it failed, and its text.
    fn call(&mut self, tool: &str, arguments: Value) -> (bool, String) {
        let answer = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert!(answer.get("error").is_none(), "{answer}");
        let content = answer["result"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 1, "{answer}");
        assert_eq!(content[0]["type"], "text");
        (
            answer["result"]["isError"].as_bool().unwrap(),
            content[0]["text"].as_str().unwrap().to_string(),
        )
    }

    fn ok(&mut self, tool: &str, arguments: Value) -> String {
        let (failed, text) = self.call(tool, arguments);
        assert!(!failed, "{tool} failed: {text}");
        text
    }

    /// Closes stdin, as Claude Code does at the end of a session, and checks that the server
    /// exits cleanly, printed nothing else and said nothing on stderr.
    fn finish(mut self) {
        drop(self.stdin);
        let status = self.child.wait().unwrap();
        assert!(status.success(), "{status}");
        assert_eq!(self.lines.recv_timeout(ANSWER_WITHIN).ok(), None);
        let stderr = self.stderr.join().unwrap();
        assert_eq!(stderr, "", "reqall mcp wrote to stderr");
        for text in self.seen.iter().chain([&stderr]) {
            assert!(!text.contains("c-tok-123"), "a token leaked: {text}");
        }
    }
}

/// The id in `saved #12 as web`.
fn saved_id(text: &str) -> i64 {
    let rest = text.strip_prefix("saved #").expect(text);
    rest.split(' ').next().unwrap().parse().expect(text)
}

#[test]
fn claude_works_the_hive_through_the_real_binary() {
    let rig = Rig::new();
    rig.start_hive();
    let mut mcp = Mcp::spawn(&rig.config_dir(), Some("t3-thread-42"));

    let hello = mcp.request(
        "initialize",
        json!({"protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "claude-code", "version": "1"}}),
    );
    assert_eq!(hello["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(hello["result"]["serverInfo"]["name"], "reqall");
    // A notification gets no answer: the next line is the next request's.
    mcp.notify("notifications/initialized");
    let listed = mcp.request("tools/list", json!({}));
    let names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "recall",
            "remember",
            "forget",
            "restore",
            "show",
            "list",
            "session_search",
            "session_turn",
            "alias",
            "handoff",
            "brief",
            "file_history"
        ]
    );

    // What came from a web page is stored as web, whatever Claude's own level is.
    let saved = mcp.ok(
        "remember",
        json!({
            "text": "16 GB DDR4-3200 was $189.50 at one shop",
            "kind": "source-note",
            "tags": ["ram"],
            "scope": "desktop-hw",
            "source": "https://example.com/ram",
        }),
    );
    assert!(saved.ends_with(" as web"), "{saved}");
    let id = saved_id(&saved);

    // The hive recorded who wrote it, from the server's own identity and environment.
    let stored = rig.show(id);
    assert_eq!(stored.author.principal, Principal::claude());
    assert_eq!(stored.author.machine, "testbox");
    assert_eq!(stored.author.session.as_deref(), Some("t3-thread-42"));
    assert_eq!(stored.trust, reqall_core::Trust::Web);
    assert_eq!(stored.scope.as_deref(), Some("desktop-hw"));

    let found = mcp.ok(
        "recall",
        json!({"query": "DDR4 price", "scope": "desktop-hw"}),
    );
    assert!(found.starts_with(HEADER), "{found}");
    assert!(
        found.contains(&format!("memory id={id} trust=web")),
        "{found}"
    );
    assert!(found.contains("author=claude@testbox"), "{found}");
    assert!(found.contains("source=https://example.com/ram"), "{found}");
    assert!(found.contains("16 GB DDR4-3200 was $189.50"), "{found}");
    // The info line says what a replacement has to match: the kind and the scope.
    assert!(
        found.contains(&format!(
            "```memory id={id} trust=web kind=source-note scope=desktop-hw author=claude@testbox source=https://example.com/ram created="
        )),
        "{found}"
    );

    // Looking before superseding: what the scope holds, then the note itself.
    let listed = mcp.ok("list", json!({"scope": "desktop-hw"}));
    let lines: Vec<&str> = listed.lines().collect();
    assert_eq!(lines.len(), 2, "the data header, then one memory: {listed}");
    assert_eq!(lines[0], HEADER, "{listed}");
    assert!(lines[1].starts_with(&format!("#{id} ")), "{listed}");
    assert!(
        lines[1].contains("web") && lines[1].contains("16 GB DDR4-3200 was $189.50"),
        "{listed}"
    );
    assert_eq!(
        mcp.ok("list", json!({"scope": "elsewhere"})),
        format!("{HEADER}\n\nNo memories.")
    );
    let shown = mcp.ok("show", json!({"id": id}));
    assert!(shown.starts_with(HEADER), "{shown}");
    assert!(
        shown.contains(&format!(
            "```memory id={id} trust=web kind=source-note scope=desktop-hw "
        )),
        "{shown}"
    );
    assert!(!shown.contains("replaced by"), "{shown}");

    // A correction replaces the note. The old one can still be shown, and says it is dead.
    let newer = saved_id(&mcp.ok(
        "remember",
        json!({
            "text": "16 GB DDR4-3200 was $249.99 at one shop a week later",
            "kind": "source-note",
            "scope": "desktop-hw",
            "source": "https://example.com/ram",
            "supersedes": id,
        }),
    ));
    let shown = mcp.ok("show", json!({"id": id}));
    let notice = shown
        .find(&format!("#{id} was replaced by #{newer}"))
        .unwrap_or_else(|| panic!("no notice in: {shown}"));
    assert!(notice < shown.find("```memory").unwrap(), "{shown}");
    assert!(shown.contains("16 GB DDR4-3200 was $189.50"), "{shown}");
    assert!(!mcp.ok("show", json!({"id": newer})).contains("replaced by"));
    // A listing holds live notes only: the correction, not what it replaced.
    let listed = mcp.ok("list", json!({"scope": "desktop-hw", "limit": 50}));
    assert!(listed.contains(&format!("#{newer} ")), "{listed}");
    assert!(!listed.contains(&format!("#{id} ")), "{listed}");
    // Forgetting the correction takes the first note with it; bringing that note back is an
    // explicit restore, which the agent that forgot both may do, for the checks below.
    assert_eq!(
        mcp.ok("forget", json!({"id": newer})),
        format!("forgotten #{newer} and the replaced #{id} behind it")
    );
    let (failed, why) = mcp.call("show", json!({"id": id}));
    assert!(failed && why.starts_with("not found"), "{why}");
    assert_eq!(
        mcp.ok("restore", json!({"id": id})),
        format!("restored #{id}")
    );
    assert!(!mcp.ok("show", json!({"id": id})).contains("replaced by"));

    let again = mcp.ok(
        "remember",
        json!({
            "text": "16 GB DDR4-3200 was $189.50 at one shop",
            "kind": "source-note",
            "scope": "desktop-hw",
            "source": "https://example.com/ram",
        }),
    );
    assert_eq!(again, format!("already stored as #{id}"));

    // The hive refuses a secret, and that is a tool result, not an end to the session.
    let (failed, why) = mcp.call(
        "remember",
        json!({"text": "my key is sk-ant-api03-AAAAbbbbCCCCddddEEEEffffGGGG",
            "kind": "fact", "source": "conversation"}),
    );
    assert!(failed);
    assert!(why.contains("secret"), "{why}");
    assert!(
        !why.contains("sk-ant-api03"),
        "the refusal echoes the secret: {why}"
    );

    // The hive refuses characters that hide text, and says which kind, in plain words.
    let (failed, why) = mcp.call(
        "remember",
        json!({"text": "all fine\u{E0049}\u{E0067}", "kind": "fact", "source": "conversation"}),
    );
    assert!(failed);
    assert!(why.contains("Unicode tag characters"), "{why}");
    assert!(why.is_ascii(), "{why}");
    // A zero-width space is allowed in a note, but the model sees it as an escape.
    let spaced = mcp.ok(
        "remember",
        json!({"text": "zero\u{200B}width marker note", "kind": "fact", "source": "conversation"}),
    );
    assert!(rig.show(saved_id(&spaced)).text.contains('\u{200B}'));
    let found = mcp.ok("recall", json!({"query": "zero width marker"}));
    assert!(found.contains("zero\\u{200B}width marker note"), "{found}");
    assert!(!found.contains('\u{200B}'), "{found:?}");

    // Claude may not forget what the owner wrote.
    let owners = rig
        .client(Principal::owner())
        .call(Request::Remember {
            memory: NewMemory {
                text: "The owner prefers Wayland".into(),
                kind: reqall_core::Kind::Preference,
                tags: vec![],
                scope: None,
                source: "conversation".into(),
                supersedes: None,
                private: false,
            },
            tainted: false,
        })
        .unwrap()["id"]
        .as_i64()
        .unwrap();
    let (failed, why) = mcp.call("forget", json!({"id": owners}));
    assert!(failed, "{why}");
    assert!(!why.is_empty());
    assert!(!rig.show(owners).deleted);
    let (failed, _) = mcp.call("forget", json!({"id": 9999}));
    assert!(failed);
    // Restore is an agent's tool for its own forgets and a local model's, refused for
    // another agent's. First its own: the correction it forgot above comes back.
    assert_eq!(
        mcp.ok("restore", json!({"id": newer})),
        format!("restored #{newer}")
    );
    // A note a local model forgot, restored by the agent.
    let local_forgot = rig
        .client(Principal::gemma())
        .call(Request::Remember {
            memory: NewMemory {
                text: "Gemma noted the bench box is called ryzen".into(),
                kind: reqall_core::Kind::Fact,
                tags: vec![],
                scope: None,
                source: "conversation".into(),
                supersedes: None,
                private: false,
            },
            tainted: false,
        })
        .unwrap()["id"]
        .as_i64()
        .unwrap();
    rig.client(Principal::gemma())
        .call(Request::Forget {
            id: local_forgot,
            tainted: false,
        })
        .unwrap();
    assert_eq!(
        mcp.ok("restore", json!({"id": local_forgot})),
        format!("restored #{local_forgot}")
    );
    // A note another agent forgot stays forgotten: the refusal says who may restore.
    let gemini = Principal::parse("gemini-4-neon").unwrap();
    let neon_forgot = rig
        .client(gemini.clone())
        .call(Request::Remember {
            memory: NewMemory {
                text: "Gemini noted the bench box answers on a LAN address".into(),
                kind: reqall_core::Kind::Fact,
                tags: vec![],
                scope: None,
                source: "conversation".into(),
                supersedes: None,
                private: false,
            },
            tainted: false,
        })
        .unwrap()["id"]
        .as_i64()
        .unwrap();
    rig.client(gemini)
        .call(Request::Forget {
            id: neon_forgot,
            tainted: false,
        })
        .unwrap();
    let (failed, why) = mcp.call("restore", json!({"id": neon_forgot}));
    assert!(failed, "{why}");
    assert!(
        why.contains("you can restore what you forgot yourself"),
        "{why}"
    );
    // Back to the state the checks below expect: the correction forgotten (with the first
    // note behind it), and the first note restored on its own.
    assert_eq!(
        mcp.ok("forget", json!({"id": newer})),
        format!("forgotten #{newer} and the replaced #{id} behind it")
    );
    assert_eq!(
        mcp.ok("restore", json!({"id": id})),
        format!("restored #{id}")
    );
    // And another agent's private note is shown to nobody but its writer and the owner.
    let private = rig
        .client(Principal::llama())
        .call(Request::Remember {
            memory: NewMemory {
                text: "llama keeps this one to itself".into(),
                kind: reqall_core::Kind::Fact,
                tags: vec![],
                scope: None,
                source: "conversation".into(),
                supersedes: None,
                private: true,
            },
            tainted: false,
        })
        .unwrap()["id"]
        .as_i64()
        .unwrap();
    let (failed, why) = mcp.call("show", json!({"id": private}));
    assert!(failed && why.starts_with("not found"), "{why}");
    assert!(!mcp.ok("list", json!({})).contains("keeps this one"));

    assert_eq!(
        mcp.ok("forget", json!({"id": id})),
        format!("forgotten #{id}")
    );
    let gone = mcp.ok("recall", json!({"query": "DDR4 price"}));
    assert!(gone.contains("No matching notes"), "{gone}");

    mcp.finish();
}

#[test]
fn a_hive_that_is_down_is_a_tool_error_and_the_next_call_finds_it_back() {
    let rig = Rig::new();
    // No hive yet, and no session in the environment.
    let mut mcp = Mcp::spawn(&rig.config_dir(), None);
    mcp.request("initialize", json!({"protocolVersion": "2025-06-18"}));
    mcp.notify("notifications/initialized");

    let (failed, why) = mcp.call("recall", json!({"query": "anything"}));
    assert!(failed);
    assert!(why.starts_with("hive unreachable:"), "{why}");
    assert!(why.contains("hive.sock"), "{why}");
    // Still there.
    assert_eq!(mcp.request("ping", json!({}))["result"], json!({}));

    // It comes back; no restart of the session is needed.
    rig.start_hive();
    let saved = mcp.ok(
        "remember",
        json!({"text": "The hive runs on the Acer Notebook", "kind": "fact",
            "source": "conversation"}),
    );
    assert!(saved.ends_with(" as agent"), "{saved}");
    // The harness named no session, so the server named one.
    let session = rig.show(saved_id(&saved)).author.session.unwrap();
    assert!(session.starts_with("mcp-"), "{session}");
    let found = mcp.ok("recall", json!({"query": "Acer Notebook"}));
    assert!(
        found.contains("The hive runs on the Acer Notebook"),
        "{found}"
    );

    mcp.finish();
}

/// A delegated T3 thread's id is a few characters over the 128 the hive takes for a session.
/// Sent whole, the hive refuses every call the session makes.
#[test]
fn a_delegated_threads_long_id_does_not_lock_the_session_out_of_the_hive() {
    let rig = Rig::new();
    rig.start_hive();
    let thread = "thread:delegated-task:command%3Amcp%3Adba41ecc-cc3f-4c16-826e-53a13043b026%3Adelegate-task%3Ac48bbf33-feff-4924-83a8-f506b40928b5";
    assert_eq!(thread.len(), 129);
    let mut mcp = Mcp::spawn_with(
        &rig.config_dir(),
        None,
        &[],
        &[("T3CODE_THREAD_ID", thread)],
    );
    mcp.request("initialize", json!({"clientInfo": {"name": "claude-code"}}));
    let saved = mcp.ok(
        "remember",
        json!({"text": "A delegated child reached the hive", "kind": "fact",
            "source": "conversation"}),
    );
    // The session recorded with the write is the end of the id, where the child's own id is.
    let session = rig.show(saved_id(&saved)).author.session.unwrap();
    assert_eq!(session.len(), 128);
    assert!(thread.ends_with(&session), "{session}");
    assert!(session.ends_with("delegate-task%3Ac48bbf33-feff-4924-83a8-f506b40928b5"));
    let found = mcp.ok("recall", json!({"query": "delegated child"}));
    assert!(
        found.contains("A delegated child reached the hive"),
        "{found}"
    );
    mcp.finish();
}

#[test]
fn a_missing_config_is_a_tool_error_not_an_exit() {
    let empty = tempfile::tempdir().unwrap();
    let mut mcp = Mcp::spawn(empty.path(), None);
    mcp.request("initialize", json!({}));
    let (failed, why) = mcp.call("recall", json!({"query": "anything"}));
    assert!(failed);
    assert!(why.starts_with("reqall config:"), "{why}");
    assert_eq!(mcp.request("ping", json!({}))["result"], json!({}));
    mcp.finish();
}

#[test]
fn garbage_on_stdin_is_a_parse_error_and_the_server_keeps_going() {
    let rig = Rig::new();
    rig.start_hive();
    let mut mcp = Mcp::spawn(&rig.config_dir(), None);
    mcp.send(&json!("placeholder"));
    let answer = mcp.recv();
    assert_eq!(answer["error"]["code"], -32600);
    mcp.stdin.write_all(b"{this is not json\n").unwrap();
    mcp.stdin.flush().unwrap();
    let answer = mcp.recv();
    assert_eq!(answer["error"]["code"], -32700);
    assert_eq!(answer["id"], Value::Null);
    assert_eq!(mcp.request("ping", json!({}))["result"], json!({}));
    mcp.finish();
}

#[test]
fn t3_thread_model_uses_individual_token_and_follows_mid_thread_switch() {
    let rig = Rig::new();
    rig.start_hive();

    // Create a minimal T3 statev2.sqlite with one thread starting on gemini-4-neon.
    let db_path = rig.dir.path().join("statev2.sqlite");
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE orchestration_v2_projection_threads (
             thread_id TEXT PRIMARY KEY,
             payload_json TEXT NOT NULL
         );
         CREATE TABLE orchestration_v2_projection_runs (
             run_id TEXT PRIMARY KEY,
             thread_id TEXT NOT NULL,
             ordinal INTEGER NOT NULL,
             payload_json TEXT NOT NULL
         );",
    )
    .unwrap();
    conn.execute(
        "INSERT INTO orchestration_v2_projection_threads (thread_id, payload_json) VALUES (?1, ?2)",
        [
            "thread-abc",
            r#"{"modelSelection":{"instanceId":"antigravity","model":"gemini-4-neon"}}"#,
        ],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO orchestration_v2_projection_runs (run_id, thread_id, ordinal, payload_json) VALUES (?1, ?2, 1, ?3)",
        [
            "run-1",
            "thread-abc",
            r#"{"modelSelection":{"instanceId":"antigravity","model":"gemini-4-neon"}}"#,
        ],
    )
    .unwrap();

    let db_str = db_path.to_string_lossy().to_string();
    let mut mcp = Mcp::spawn_with(
        &rig.config_dir(),
        None,
        &[],
        &[
            ("T3CODE_THREAD_ID", "thread-abc"),
            ("T3CODE_STATE_DB", &db_str),
        ],
    );
    mcp.request("initialize", json!({"clientInfo": {"name": "antigravity"}}));

    let first = mcp.ok(
        "remember",
        json!({
            "text": "Gemini wrote this memory under its own token",
            "kind": "fact",
            "source": "conversation",
        }),
    );
    assert!(first.ends_with(" as agent"), "{first}");
    let id1 = saved_id(&first);
    let m1 = rig.show(id1);
    assert_eq!(m1.author.principal.name(), "gemini-4-neon");
    assert_eq!(m1.author.session.as_deref(), Some("thread-abc"));
    assert_eq!(m1.trust, reqall_core::Trust::Agent);

    // Mid-thread model switch to gpt-6.2-sol on ordinal 2: next tool call authenticates as gpt-6.2-sol.
    conn.execute(
        "INSERT INTO orchestration_v2_projection_runs (run_id, thread_id, ordinal, payload_json) VALUES (?1, ?2, 2, ?3)",
        [
            "run-2",
            "thread-abc",
            r#"{"modelSelection":{"instanceId":"codex","model":"gpt-6.2-sol"}}"#,
        ],
    )
    .unwrap();
    let second = mcp.ok(
        "remember",
        json!({
            "text": "GPT 6.2 Sol wrote this memory after switching mid-thread",
            "kind": "fact",
            "source": "conversation",
        }),
    );
    let id2 = saved_id(&second);
    let m2 = rig.show(id2);
    assert_eq!(m2.author.principal.name(), "gpt-6.2-sol");
    assert_eq!(m2.trust, reqall_core::Trust::Agent);

    // Switching to a model with no token in tokens.toml fails loudly instead of falling back to claude.
    conn.execute(
        "INSERT INTO orchestration_v2_projection_runs (run_id, thread_id, ordinal, payload_json) VALUES (?1, ?2, 3, ?3)",
        [
            "run-3",
            "thread-abc",
            r#"{"modelSelection":{"instanceId":"antigravity","model":"unminted-model-9"}}"#,
        ],
    )
    .unwrap();
    let (failed, why) = mcp.call(
        "remember",
        json!({
            "text": "This must not silently fall back to claude",
            "kind": "fact",
            "source": "conversation",
        }),
    );
    assert!(failed, "{why}");
    assert!(why.contains("unminted-model-9"), "{why}");
    assert!(why.contains("reqall token add"), "{why}");

    // A new model of a family that has a token works at once, as the family: `claude` is in
    // the tokens file, `claude-fable-9-9` is not.
    let switch_to = |ordinal: i64, instance: &str, model: &str| {
        conn.execute(
            "INSERT INTO orchestration_v2_projection_runs (run_id, thread_id, ordinal, payload_json) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                format!("run-{ordinal}"),
                "thread-abc",
                ordinal,
                json!({"modelSelection": {"instanceId": instance, "model": model}}).to_string(),
            ],
        )
        .unwrap();
    };
    switch_to(4, "claudeAgent", "claude-fable-9-9");
    let third = mcp.ok(
        "remember",
        json!({
            "text": "A Claude model too new to have a token wrote this as its family",
            "kind": "fact",
            "source": "conversation",
            "private": true,
        }),
    );
    assert!(third.ends_with(" as agent"), "{third}");
    let m3 = rig.show(saved_id(&third));
    assert_eq!(m3.author.principal, Principal::claude());
    assert_eq!(m3.trust, reqall_core::Trust::Agent);
    // Its private note is the family's: the model reads it back, a sibling model with a
    // token of its own does not (the tool's `private` description says so).
    let own = mcp.ok("recall", json!({"query": "too new to have a token"}));
    assert!(own.contains(&format!("memory id={} ", m3.id)), "{own}");
    switch_to(5, "antigravity", "gemini-4-neon");
    let other = mcp.ok("recall", json!({"query": "too new to have a token"}));
    assert!(!other.contains(&format!("memory id={} ", m3.id)), "{other}");
    assert!(!other.contains("wrote this as its family"), "{other}");

    // A family with no token either: the error names the model, the family, and the command.
    switch_to(6, "codex", "gpt-7-nova");
    let (failed, why) = mcp.call("recall", json!({"query": "anything"}));
    assert!(failed, "{why}");
    assert_eq!(
        why,
        "reqall config: no token for gpt-7-nova or its family codex in the tokens file: mint one with `reqall token add gpt-7-nova`"
    );

    // A local model under a vendor's name is not the vendor's: it never borrows `claude`.
    switch_to(7, "lab", "lab/claude-distill-7b");
    let (failed, why) = mcp.call(
        "remember",
        json!({
            "text": "A local model must not write with an agent's token",
            "kind": "fact",
            "source": "conversation",
        }),
    );
    assert!(failed, "{why}");
    assert!(why.contains("no token for claude-distill-7b in"), "{why}");

    mcp.finish();
}

#[test]
fn session_turn_renders_one_fenced_turn() {
    let rig = Rig::new();
    rig.start_hive();
    let turn = reqall_core::NewSessionTurn {
        harness: "claude".into(),
        session_id: "s-77".into(),
        machine: "testbox".into(),
        turn_index: 0,
        role: "USER".into(),
        text: "the harbor image boots from slot b".into(),
        ts: 1_796_000_000,
        dated: true,
    };
    let indexed = rig
        .client(Principal::owner())
        .call(Request::IndexSessionTurns {
            turns: vec![turn],
            replaces: None,
        })
        .unwrap();
    assert_eq!(indexed["indexed"], 1, "{indexed}");

    let mut mcp = Mcp::spawn(&rig.config_dir(), None);
    mcp.request("initialize", json!({"clientInfo": {"name": "claude-code"}}));
    let shown = mcp.ok(
        "session_turn",
        json!({"harness": "claude", "session_id": "s-77", "turn": 0}),
    );
    assert!(shown.starts_with(SESSION_HEADER), "{shown}");
    assert!(
        shown.contains("session harness=claude session=s-77@testbox turn=0 role=USER"),
        "{shown}"
    );
    assert!(
        shown.contains("the harbor image boots from slot b"),
        "{shown}"
    );
    // One turn, in one fenced block.
    assert_eq!(shown.matches("```session ").count(), 1, "{shown}");

    let short = mcp.ok(
        "session_turn",
        json!({"harness": "claude", "session_id": "s-77", "turn": 0,
            "machine": "testbox", "max_chars": 10}),
    );
    assert!(short.contains("the harbor…"), "{short}");
    let (failed, why) = mcp.call(
        "session_turn",
        json!({"harness": "claude", "session_id": "s-77", "turn": 1}),
    );
    assert!(failed, "{why}");
    assert_eq!(why, "no such turn");
    mcp.finish();
}

/// The words of `reqall <command> --help`.
fn help_words(command: &str) -> Vec<String> {
    let out = Command::new(env!("CARGO_BIN_EXE_reqall"))
        .args([command, "--help"])
        .output()
        .unwrap();
    String::from_utf8(out.stdout)
        .unwrap()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(str::to_lowercase)
        .collect()
}

#[test]
fn the_help_names_every_tool_and_every_harness() {
    let rig = Rig::new();
    let mut mcp = Mcp::spawn(&rig.config_dir(), None);
    let listed = mcp.request("tools/list", json!({}));
    let help = help_words("mcp");
    for tool in listed["result"]["tools"].as_array().unwrap() {
        let name = tool["name"].as_str().unwrap();
        assert!(help.iter().any(|w| w == name), "no {name} in {help:?}");
    }
    mcp.finish();

    let help = help_words("index");
    for harness in reqall_core::transcript::Harness::ALL {
        let name = harness.name();
        assert!(help.iter().any(|w| w == name), "no {name} in {help:?}");
    }
}

const UUID: &str = "11111111-1111-4111-8111-111111111111";

#[test]
fn the_handoff_tool_saves_and_replaces() {
    let rig = Rig::new();
    rig.start_hive();
    let mut mcp = Mcp::spawn(&rig.config_dir(), Some(UUID));
    mcp.request(
        "initialize",
        json!({"protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "claude-code", "version": "1"}}),
    );
    mcp.notify("notifications/initialized");
    let listed = mcp.request("tools/list", json!({}));
    let names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"handoff"), "{names:?}");

    let first = mcp.ok(
        "handoff",
        json!({"scope": "reqall", "worked_on": "the read log","read_first":["docs/example.md"]}),
    );
    let id = saved_id_from(&first);
    let second = mcp.ok(
        "handoff",
        json!({"scope": "reqall", "worked_on": "the read log, continued"}),
    );
    assert!(second.ends_with(&format!("in place of #{id}")), "{second}");
    let historical = mcp.ok(
        "file_history",
        json!({"scope":"reqall","path":"docs/example.md"}),
    );
    assert!(
        historical.contains("Historical handoff") && historical.contains(&format!("id={id}")),
        "{historical}"
    );
    mcp.finish();
}

/// The id in `handoff #12 saved for scope reqall`.
fn saved_id_from(text: &str) -> i64 {
    let hash = text.find('#').unwrap_or_else(|| panic!("{text}"));
    text[hash + 1..]
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .unwrap()
        .parse()
        .unwrap_or_else(|_| panic!("{text}"))
}

#[test]
fn a_blind_seats_tools_all_refuse() {
    let rig = Rig::new();
    rig.start_hive();
    let mut mcp = Mcp::spawn_with(
        &rig.config_dir(),
        Some("t3-thread-42"),
        &[],
        &[("REQALL_BLIND", "1")],
    );
    let listed = mcp.request("tools/list", json!({}));
    assert_eq!(
        listed["result"]["tools"].as_array().unwrap().len(),
        12,
        "tools/list still answers"
    );
    for (tool, arguments) in [
        ("recall", json!({"query": "Tor"})),
        (
            "file_history",
            json!({"scope": "reqall", "path": "README.md"}),
        ),
        (
            "remember",
            json!({"text": "Tor is off by default", "kind": "fact", "source": "conversation"}),
        ),
    ] {
        let (failed, text) = mcp.call(tool, arguments);
        assert!(failed, "{tool}: {text}");
        assert!(text.contains(reqall::hook::BLIND), "{tool}: {text}");
    }
    mcp.finish();
    let notes: Vec<Memory> = serde_json::from_value(
        rig.client(Principal::owner())
            .call(Request::List {
                scope: None,
                limit: 10,
                before: None,
            })
            .unwrap(),
    )
    .unwrap();
    assert!(
        notes
            .iter()
            .all(|n| !n.text.contains("Tor is off by default")),
        "the hive holds no new note: {notes:?}"
    );
}

/// The hive restarts while a session keeps its connection. The next call must reach the new
/// one even when it is a write, which cannot be sent twice.
#[test]
fn a_write_after_the_hive_restarted_is_saved_and_one_cut_off_is_not_sent_twice() {
    let rig = Rig::new();
    let front = listen(&rig.dir.path().join("hive.sock")).unwrap();
    let tokens = Tokens::load(&rig.config_dir().join(config::TOKENS_FILE)).unwrap();
    let store = Store::open(&rig.dir.path().join("hive.db")).unwrap();
    let server = Arc::new(Server::new(store, Principals::from_tokens(tokens)));
    let real = rig.dir.path().join("real.sock");
    let listener = listen(&real).unwrap();
    std::thread::spawn(move || server.serve(listener));
    // Every connection answers one request. The first then closes; the others take one more
    // request and close without an answer.
    std::thread::spawn(move || {
        for (n, stream) in front.incoming().enumerate() {
            let mut stream = stream.unwrap();
            let mut requests = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            requests.read_line(&mut line).unwrap();
            let mut hive = std::os::unix::net::UnixStream::connect(&real).unwrap();
            hive.write_all(line.as_bytes()).unwrap();
            let mut answer = String::new();
            BufReader::new(hive).read_line(&mut answer).unwrap();
            stream.write_all(answer.as_bytes()).unwrap();
            if n > 0 {
                requests.read_line(&mut line).unwrap();
            }
        }
    });

    let mut mcp = Mcp::spawn(&rig.config_dir(), None);
    mcp.request("initialize", json!({}));
    let note = |text: &str| json!({"text": text, "kind": "fact", "source": "conversation"});
    mcp.ok("remember", note("The kettle is on the left shelf"));
    // The connection it used is closed by now.
    std::thread::sleep(Duration::from_millis(200));
    let saved = mcp.ok("remember", note("Spare fuses live in the green tin"));
    assert!(saved.starts_with("saved #"), "{saved}");
    // A read that was cut off is asked again; a write may have been done, so it is not.
    let found = mcp.ok("recall", json!({"query": "spare fuses"}));
    assert!(found.contains("green tin"), "{found}");
    let (failed, why) = mcp.call("remember", note("The ladder is in the hall"));
    assert!(failed && why.starts_with("hive unreachable:"), "{why}");
    mcp.finish();
}

#[test]
fn pooled_mcp_reloads_config_checks_token_mode_and_retries_read_after_drop() {
    use std::os::unix::fs::PermissionsExt;

    let rig = Rig::new();
    let sock_path = rig.dir.path().join("hive.sock");
    let backend_sock = rig.dir.path().join("backend.sock");
    let tokens = Tokens::load(&rig.config_dir().join(config::TOKENS_FILE)).unwrap();
    let store = Store::open(&rig.dir.path().join("hive.db")).unwrap();
    let server = Arc::new(Server::new(store, Principals::from_tokens(tokens)));
    let backend_listener = listen(&backend_sock).unwrap();
    let srv_bg = Arc::clone(&server);
    std::thread::spawn(move || srv_bg.serve(backend_listener));

    // Serve exactly one request on the first accepted connection by forwarding one line to the
    // real hive, then drop that connection to simulate a hive restart between MCP calls before
    // handing the listener to `Server::serve`.
    let listener = listen(&sock_path).unwrap();
    let srv = Arc::clone(&server);
    let backend_for_one = backend_sock.clone();
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) > 0 {
                let mut back = std::os::unix::net::UnixStream::connect(&backend_for_one).unwrap();
                back.write_all(line.as_bytes()).unwrap();
                back.flush().unwrap();
                let mut back_reader = BufReader::new(back);
                let mut resp = String::new();
                back_reader.read_line(&mut resp).unwrap();
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
            // Drop `stream` (EOF) so the client's pooled connection is now dead.
        }
        let _ = srv.serve(listener);
    });

    let mut mcp = Mcp::spawn(&rig.config_dir(), Some("pool-test"));
    mcp.request("initialize", json!({"clientInfo": {"name": "claude-code"}}));

    // Call 1 (write) runs on connection #1, which the server closes immediately afterward.
    let saved = mcp.ok(
        "remember",
        json!({"text": "Pooled connection note survives restart", "kind": "fact", "source": "conversation"}),
    );
    assert!(saved.starts_with("saved #"), "{saved}");

    // Call 2 (idempotent read) hits EOF on the pooled connection and transparently reconnects.
    let found = mcp.ok("recall", json!({"query": "survives restart"}));
    assert!(
        found.contains("Pooled connection note survives restart"),
        "{found}"
    );

    // Loosening tokens.toml permissions must be caught on the next call (not hidden by cache).
    let tok_path = rig.config_dir().join(config::TOKENS_FILE);
    std::fs::set_permissions(&tok_path, std::fs::Permissions::from_mode(0o644)).unwrap();
    let (failed, why) = mcp.call("recall", json!({"query": "survives restart"}));
    assert!(failed, "expected config permission refusal");
    assert!(why.contains("mode") || why.contains("config"), "{why}");

    // Fixing permissions restores access immediately.
    std::fs::set_permissions(&tok_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    let found_again = mcp.ok("recall", json!({"query": "survives restart"}));
    assert!(
        found_again.contains("Pooled connection note survives restart"),
        "{found_again}"
    );

    // Pointing config.toml at a second hive switches away from the cached connection.
    let sock2 = rig.dir.path().join("hive2.sock");
    let tokens2 = Tokens::load(&tok_path).unwrap();
    let store2 = Store::open(&rig.dir.path().join("hive2.db")).unwrap();
    let server2 = Arc::new(Server::new(store2, Principals::from_tokens(tokens2)));
    let listener2 = listen(&sock2).unwrap();
    std::thread::spawn(move || server2.serve(listener2));
    std::fs::write(
        rig.config_dir().join(config::CONFIG_FILE),
        format!(
            "machine = \"testbox\"\nhive = \"unix:{}\"\n",
            sock2.display()
        ),
    )
    .unwrap();
    let from_hive2 = mcp.ok("recall", json!({"query": "survives restart"}));
    assert!(
        !from_hive2.contains("Pooled connection note survives restart"),
        "should have switched to empty hive2: {from_hive2}"
    );

    mcp.finish();
}
