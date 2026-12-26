//! The hive over its Unix socket: a real server on a temp socket and temp database, spoken to
//! in raw JSON lines.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::thread;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqall_core::wire::{Envelope, MAX_VAULT_CHUNK_BYTES, Request};
use reqall_core::{Kind, NewMemory, Principal, RecallQuery, SessionKey, Store};
use reqall_hive::principals::Principals;
use reqall_hive::server::{Server, listen};
use reqall_hive::vault::{Vault, sha256_hex};
#[cfg(feature = "web")]
use reqall_hive::web::Web;
use serde_json::{Value, json};

struct Hive {
    _dir: tempfile::TempDir,
    socket: PathBuf,
    /// The hive's database file; a test may open a second connection to it (WAL).
    db: PathBuf,
    /// The vault's root, when the hive has one.
    vault: Option<PathBuf>,
    /// The hive's clock, in Unix seconds; tests move it forward.
    clock: Arc<AtomicI64>,
}

fn token(p: &Principal) -> &'static str {
    match p.name() {
        "owner" => "owner-token-0123456789abcdef",
        "claude" => "claude-token-0123456789abcdef",
        "llama" => "llama-token-0123456789abcdef",
        "gemma" => "gemma-token-0123456789abcdef",
        "gemini-4-neon" => "gemini-token-0123456789abcdef",
        "gpt-6.2-sol" => "gpt-token-0123456789abcdef",
        other => panic!("no test token for {other}"),
    }
}

fn start() -> Hive {
    start_hive(false, |server| server)
}

/// A hive with a vault in its temp directory.
fn start_with_vault() -> Hive {
    start_hive(true, |server| server)
}

fn start_hive(with_vault: bool, more: impl FnOnce(Server) -> Server) -> Hive {
    let dir = tempfile::tempdir().unwrap();
    let tokens = dir.path().join("tokens.toml");
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tokens)
        .unwrap();
    writeln!(
        f,
        "[tokens]\nowner = \"{}\"\nclaude = \"{}\"\nllama = \"{}\"\ngemma = \"{}\"\ngemini-4-neon = \"{}\"\n\"gpt-6.2-sol\" = \"{}\"",
        token(&Principal::owner()),
        token(&Principal::claude()),
        token(&Principal::llama()),
        token(&Principal::gemma()),
        token(&Principal::parse("gemini-4-neon").unwrap()),
        token(&Principal::parse("gpt-6.2-sol").unwrap()),
    )
    .unwrap();
    let db = dir.path().join("hive.db");
    let store = Store::open(&db).unwrap();
    let clock = Arc::new(AtomicI64::new(1_796_000_000));
    let time = clock.clone();
    let mut server = more(
        Server::new(store, Principals::load(&tokens).unwrap())
            .with_clock(move || time.load(Ordering::SeqCst)),
    );
    let mut vault = None;
    if with_vault {
        let root = dir.path().join("vault");
        server = server.with_vault(Vault::open(&root).unwrap());
        vault = Some(root);
    }
    let server = Arc::new(server);
    let socket = dir.path().join("run").join("hive.sock");
    let listener = listen(&socket).unwrap();
    thread::spawn(move || server.serve(listener));
    Hive {
        _dir: dir,
        socket,
        db,
        vault,
        clock,
    }
}

struct Conn {
    reader: BufReader<UnixStream>,
    writer: UnixStream,
}

impl Conn {
    fn open(hive: &Hive) -> Conn {
        Conn::at(&hive.socket)
    }

    fn at(socket: &std::path::Path) -> Conn {
        let writer = UnixStream::connect(socket).unwrap();
        Conn {
            reader: BufReader::new(writer.try_clone().unwrap()),
            writer,
        }
    }

    fn raw(&mut self, line: &str) -> Value {
        self.writer.write_all(line.as_bytes()).unwrap();
        self.writer.write_all(b"\n").unwrap();
        let mut reply = String::new();
        self.reader.read_line(&mut reply).unwrap();
        assert!(reply.ends_with('\n'), "one line per response: {reply:?}");
        serde_json::from_str(&reply).unwrap()
    }

    fn send_with(&mut self, principal: Principal, token: &str, request: Request) -> Value {
        self.send_from(principal, token, "rack", request)
    }

    /// As `send_with`, from the machine named in the envelope.
    fn send_from(
        &mut self,
        principal: Principal,
        token: &str,
        machine: &str,
        request: Request,
    ) -> Value {
        let env = Envelope {
            principal,
            token: token.into(),
            machine: machine.into(),
            session: Some("test".into()),
            proto: reqall_core::wire::PROTO,
            request,
        };
        self.raw(&serde_json::to_string(&env).unwrap())
    }

    fn send(&mut self, principal: Principal, request: Request) -> Value {
        let tok = token(&principal);
        self.send_with(principal, tok, request)
    }

    /// The `value` of an ok response; panics with the error otherwise.
    fn ok(&mut self, principal: Principal, request: Request) -> Value {
        let r = self.send(principal, request);
        assert_eq!(r["status"], "ok", "{r}");
        r["value"].clone()
    }

    /// The `error` of an err response; panics when it succeeded.
    fn err(&mut self, principal: Principal, request: Request) -> String {
        let r = self.send(principal, request);
        assert_eq!(r["status"], "err", "{r}");
        r["error"].as_str().unwrap().to_string()
    }

    /// As `send`, with the envelope's session and protocol version chosen.
    fn send_in(
        &mut self,
        principal: Principal,
        session: Option<&str>,
        proto: u32,
        request: Request,
    ) -> Value {
        let env = Envelope {
            token: token(&principal).into(),
            principal,
            machine: "rack".into(),
            session: session.map(str::to_owned),
            proto,
            request,
        };
        self.raw(&serde_json::to_string(&env).unwrap())
    }

    /// The `value` of an ok response to a request sent in `session` by a current client.
    fn ok_in(&mut self, principal: Principal, session: &str, request: Request) -> Value {
        let r = self.send_in(principal, Some(session), reqall_core::wire::PROTO, request);
        assert_eq!(r["status"], "ok", "{r}");
        r["value"].clone()
    }
}

fn mem(text: &str) -> NewMemory {
    NewMemory {
        text: text.into(),
        kind: Kind::Fact,
        tags: vec![],
        scope: None,
        source: "conversation".into(),
        supersedes: None,
        private: false,
    }
}

fn remember(c: &mut Conn, who: Principal, m: NewMemory) -> i64 {
    let v = c.ok(
        who,
        Request::Remember {
            memory: m,
            tainted: false,
        },
    );
    v["id"].as_i64().unwrap()
}

fn recall_ids(c: &mut Conn, who: Principal, text: &str) -> Vec<i64> {
    let v = c.ok(
        who,
        Request::Recall {
            query: RecallQuery::new(text),
        },
    );
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| r["memory"]["id"].as_i64().unwrap())
        .collect()
}

fn list_ids(c: &mut Conn, who: Principal) -> Vec<i64> {
    let v = c.ok(
        who,
        Request::List {
            scope: None,
            limit: 50,
            before: None,
        },
    );
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_i64().unwrap())
        .collect()
}

#[test]
fn ping_with_a_good_token() {
    let hive = start();
    let mut c = Conn::open(&hive);
    assert_eq!(c.ok(Principal::claude(), Request::Ping), json!("pong"));
}

#[test]
fn wrong_token_is_refused() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let r = c.send_with(
        Principal::claude(),
        token(&Principal::owner()),
        Request::Ping,
    );
    assert_eq!(
        r,
        json!({"status": "err", "error": "bad credentials for claude"})
    );
    let r = c.send_with(Principal::claude(), "", Request::Ping);
    assert_eq!(r["error"], "bad credentials for claude");
}

#[test]
fn socket_is_private_to_the_hive_user() {
    let hive = start();
    let mode = std::fs::metadata(&hive.socket)
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600, "{mode:o}");
}

#[test]
fn remember_then_recall_over_the_socket() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let saved = c.ok(
        Principal::claude(),
        Request::Remember {
            memory: mem("The desktop runs an AMD 9700X with curve optimizer at -25"),
            tainted: false,
        },
    );
    assert_eq!(saved["duplicate"], false);
    assert_eq!(saved["trust"], "agent");
    let id = saved["id"].as_i64().unwrap();

    // A new connection, another principal.
    let mut d = Conn::open(&hive);
    let found = d.ok(
        Principal::llama(),
        Request::Recall {
            query: RecallQuery::new("curve optimizer"),
        },
    );
    let found = found.as_array().unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0]["memory"]["id"], id);
    assert_eq!(found[0]["memory"]["author"]["principal"], "claude");
    assert_eq!(found[0]["memory"]["author"]["machine"], "rack");
    assert_eq!(found[0]["memory"]["author"]["session"], "test");
    assert_eq!(found[0]["stale"], false);

    let shown = d.ok(Principal::llama(), Request::Show { id });
    assert_eq!(
        shown["text"],
        "The desktop runs an AMD 9700X with curve optimizer at -25"
    );
    assert_eq!(list_ids(&mut d, Principal::llama()), vec![id]);

    // The same text again at the same trust is a duplicate of the first.
    let again = d.ok(
        Principal::claude(),
        Request::Remember {
            memory: mem("The desktop runs an AMD 9700X with curve optimizer at -25"),
            tainted: false,
        },
    );
    assert_eq!(again["id"], id);
    assert_eq!(again["duplicate"], true);
}

#[test]
fn a_url_source_or_a_tainted_run_is_saved_as_web() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let tainted = c.ok(
        Principal::llama(),
        Request::Remember {
            memory: mem("A 16 GB DDR4-3200 stick costs about 60 euros this week"),
            tainted: true,
        },
    );
    assert_eq!(tainted["trust"], "web");
}

/// Builds a word nothing else uses, so no two generated texts look alike to SimHash.
fn word(n: usize) -> String {
    const SYL: [&str; 12] = [
        "ka", "lo", "mi", "ne", "su", "ta", "ri", "po", "ve", "du", "zo", "fa",
    ];
    let mut n = n + 12;
    let mut w = String::new();
    while n > 0 {
        w.push_str(SYL[n % 12]);
        n /= 12;
    }
    w
}

#[test]
fn two_writers_at_once_both_succeed() {
    let hive = start();
    let writers: Vec<_> = (0..2)
        .map(|w| {
            let socket = hive.socket.clone();
            thread::spawn(move || {
                let mut c = Conn::at(&socket);
                (0..20)
                    .map(|i| {
                        let n = (w * 20 + i) * 6;
                        let text: Vec<String> = (n..n + 6).map(word).collect();
                        let v = c.ok(
                            Principal::claude(),
                            Request::Remember {
                                memory: mem(&text.join(" ")),
                                tainted: false,
                            },
                        );
                        assert_eq!(v["duplicate"], false, "{text:?}");
                        v["id"].as_i64().unwrap()
                    })
                    .collect::<Vec<i64>>()
            })
        })
        .collect();
    let mut ids: Vec<i64> = writers
        .into_iter()
        .flat_map(|t| t.join().unwrap())
        .collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 40);
}

#[test]
fn a_malformed_line_gets_an_error_and_the_connection_survives() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let r = c.raw("{not json");
    assert_eq!(r["status"], "err");
    assert!(
        r["error"]
            .as_str()
            .unwrap()
            .starts_with("malformed request"),
        "{r}"
    );
    let r = c.raw(r#"{"principal":"claude","token":"x","machine":"m","request":{"op":"fly"}}"#);
    assert!(
        r["error"]
            .as_str()
            .unwrap()
            .starts_with("malformed request"),
        "{r}"
    );
    assert_eq!(c.ok(Principal::claude(), Request::Ping), json!("pong"));
}

#[test]
fn private_memories_are_hidden_from_other_agents_over_the_socket() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let id = remember(
        &mut c,
        Principal::llama(),
        NewMemory {
            private: true,
            ..mem("llama keeps its scratch notes about llama.cpp flags here")
        },
    );

    // Another agent sees nothing: not in recall, list or stale, and show says not found.
    assert!(recall_ids(&mut c, Principal::claude(), "llama.cpp flags").is_empty());
    assert!(list_ids(&mut c, Principal::claude()).is_empty());
    assert_eq!(
        c.err(Principal::claude(), Request::Show { id }),
        "not found: there is no such memory"
    );
    assert_eq!(
        c.err(Principal::claude(), Request::Forget { id, tainted: false }),
        "not found: there is no such memory"
    );

    // Its author and the owner do.
    for who in [Principal::llama(), Principal::owner()] {
        assert_eq!(recall_ids(&mut c, who.clone(), "llama.cpp flags"), vec![id]);
        assert_eq!(list_ids(&mut c, who.clone()), vec![id]);
        assert_eq!(c.ok(who, Request::Show { id })["id"], id);
    }
}

#[test]
fn a_tainted_forget_is_judged_as_web() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let id = remember(
        &mut c,
        Principal::claude(),
        mem("The Acer Notebook is cooling-limited to about 32 watts"),
    );
    let e = c.err(Principal::claude(), Request::Forget { id, tainted: true });
    assert!(e.starts_with("forbidden:"), "{e}");
    assert_eq!(recall_ids(&mut c, Principal::claude(), "cooling"), vec![id]);

    let v = c.ok(Principal::claude(), Request::Forget { id, tainted: false });
    assert_eq!(v, json!({"forgotten": id, "with": []}));
    assert!(recall_ids(&mut c, Principal::claude(), "cooling").is_empty());
    assert_eq!(
        c.err(Principal::claude(), Request::Show { id }),
        "not found: there is no such memory"
    );
}

#[test]
fn stale_lists_only_what_the_caller_may_see() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let event = |text: &str, private| NewMemory {
        kind: Kind::Event,
        private,
        ..mem(text)
    };
    let shared = remember(
        &mut c,
        Principal::claude(),
        event("The RX7600 driver update landed today", false),
    );
    let private = remember(
        &mut c,
        Principal::llama(),
        event("llama benchmarked the seat model today", true),
    );
    // Nothing is overdue yet.
    assert_eq!(c.ok(Principal::owner(), Request::Stale), json!([]));

    // Events go stale after 90 days.
    hive.clock.fetch_add(91 * 86_400, Ordering::SeqCst);
    let ids = |v: Value| -> Vec<i64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_i64().unwrap())
            .collect()
    };
    assert_eq!(
        ids(c.ok(Principal::owner(), Request::Stale)),
        vec![shared, private]
    );
    assert_eq!(
        ids(c.ok(Principal::llama(), Request::Stale)),
        vec![shared, private]
    );
    assert_eq!(ids(c.ok(Principal::claude(), Request::Stale)), vec![shared]);
}

#[test]
fn web_tools_are_not_configured_yet() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let e = c.err(
        Principal::llama(),
        Request::Search {
            query: "ddr4 price".into(),
            max: 5,
        },
    );
    assert_eq!(e, "web tools not configured");
    let e = c.err(
        Principal::llama(),
        Request::ReadPage {
            url: "https://example.com/".into(),
            cap_tokens: 100,
        },
    );
    assert_eq!(e, "web tools not configured");
}

/// A fake SearXNG on 127.0.0.1 answering every request with `n` results.
#[cfg(feature = "web")]
fn fake_searxng(n: usize) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                line.clear();
            }
            let results: Vec<Value> = (0..n)
                .map(|i| json!({"title": format!("T{i}"), "url": format!("https://e{i}.example/"), "content": format!("S{i}")}))
                .collect();
            let body = json!({ "results": results }).to_string();
            let mut stream = stream;
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    port
}

#[cfg(feature = "web")]
#[test]
fn web_tools_answer_through_the_hive() {
    let port = fake_searxng(15);
    let hive = start_hive(false, |server| {
        server.with_web(Web::new(&format!("http://127.0.0.1:{port}"), None).unwrap())
    });
    let mut c = Conn::open(&hive);
    let hits = c.ok(
        Principal::gemma(),
        Request::Search {
            query: "ddr4 price".into(),
            max: 3,
        },
    );
    assert_eq!(
        hits,
        json!([
            {"title": "T0", "url": "https://e0.example/", "snippet": "S0"},
            {"title": "T1", "url": "https://e1.example/", "snippet": "S1"},
            {"title": "T2", "url": "https://e2.example/", "snippet": "S2"},
        ])
    );
    // At most ten hits, whatever the client asks for.
    let hits = c.ok(
        Principal::gemma(),
        Request::Search {
            query: "ddr4 price".into(),
            max: 1000,
        },
    );
    assert_eq!(hits.as_array().unwrap().len(), 10);
    // A release build cannot reach loopback: the fake SearXNG is not a page to read.
    let e = c.err(
        Principal::llama(),
        Request::ReadPage {
            url: format!("http://127.0.0.1:{port}/"),
            cap_tokens: 100,
        },
    );
    assert!(e.starts_with("refused"), "{e}");
}

#[test]
fn a_second_hive_on_a_live_socket_is_refused() {
    let hive = start();
    let e = listen(&hive.socket).unwrap_err();
    assert!(e.to_string().contains("already listening"), "{e}");
}

#[test]
fn an_overlong_line_is_refused_and_the_connection_closed() {
    let hive = start();
    let mut c = Conn::open(&hive);
    // The hive may hang up before the last bytes are written, so a failed write is fine.
    let long = "x".repeat(reqall_hive::server::MAX_LINE_BYTES + 10) + "\n";
    let _ = c.writer.write_all(long.as_bytes());
    let mut reply = String::new();
    c.reader.read_line(&mut reply).unwrap();
    let r: Value = serde_json::from_str(&reply).unwrap();
    assert!(r["error"].as_str().unwrap().contains("longer than"), "{r}");
    let mut rest = String::new();
    assert_eq!(
        c.reader.read_line(&mut rest).unwrap(),
        0,
        "closed: {rest:?}"
    );
    // The hive itself carries on.
    assert_eq!(
        Conn::open(&hive).ok(Principal::claude(), Request::Ping),
        json!("pong")
    );
}

#[test]
fn a_listing_is_read_on_from_a_cursor() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let mut ids = Vec::new();
    for i in 0..5 {
        hive.clock.fetch_add(10, Ordering::SeqCst);
        ids.push(remember(
            &mut c,
            Principal::claude(),
            mem(&format!("{} fact number {i}", word(i))),
        ));
    }
    ids.reverse();
    let page = |c: &mut Conn, before: Option<Value>| -> Vec<Value> {
        let mut line = json!({"op": "list", "scope": null, "limit": 2});
        if let Some(b) = before {
            line["before"] = b;
        }
        let env = json!({
            "principal": "claude", "token": token(&Principal::claude()),
            "machine": "rack", "request": line,
        });
        let r = c.raw(&env.to_string());
        assert_eq!(r["status"], "ok", "{r}");
        r["value"].as_array().unwrap().clone()
    };
    let mut seen = Vec::new();
    let mut before = None;
    loop {
        let got = page(&mut c, before.take());
        let Some(last) = got.last() else { break };
        before = Some(json!({"created": last["created"], "id": last["id"]}));
        seen.extend(got.iter().map(|m| m["id"].as_i64().unwrap()));
    }
    assert_eq!(seen, ids);
}

#[test]
fn restore_over_the_socket_follows_who_forgot() {
    let hive = start();
    let mut c = Conn::open(&hive);
    // An agent's forget: another principal may not undo it, the agent itself may, and so
    // may the owner.
    let id = remember(
        &mut c,
        Principal::claude(),
        mem("the K80 takes an EPS 8-pin"),
    );
    c.ok(Principal::claude(), Request::Forget { id, tainted: false });
    assert!(list_ids(&mut c, Principal::claude()).is_empty());

    let e = c.err(Principal::gemma(), Request::Restore { id });
    assert!(
        e.contains("you can restore what you forgot yourself"),
        "{e}"
    );
    assert!(list_ids(&mut c, Principal::owner()).is_empty());

    assert_eq!(
        c.ok(Principal::claude(), Request::Restore { id }),
        json!({"restored": id})
    );
    assert_eq!(list_ids(&mut c, Principal::claude()), vec![id]);
    let e = c.err(Principal::owner(), Request::Restore { id });
    assert!(e.contains("not found"), "{e}");

    // A local model's forget: the model that did it may undo it, another local model may
    // not, and an agent may.
    let local = remember(
        &mut c,
        Principal::gemma(),
        mem("the bench rail is a 1U shelf"),
    );
    c.ok(
        Principal::gemma(),
        Request::Forget {
            id: local,
            tainted: false,
        },
    );
    let e = c.err(Principal::llama(), Request::Restore { id: local });
    assert!(
        e.contains("you can restore what you forgot yourself"),
        "{e}"
    );
    assert_eq!(
        c.ok(Principal::gemma(), Request::Restore { id: local }),
        json!({"restored": local})
    );
    c.ok(
        Principal::gemma(),
        Request::Forget {
            id: local,
            tainted: false,
        },
    );
    assert_eq!(
        c.ok(Principal::claude(), Request::Restore { id: local }),
        json!({"restored": local})
    );

    // The owner's forget is the owner's alone to undo.
    c.ok(
        Principal::owner(),
        Request::Forget {
            id: local,
            tainted: false,
        },
    );
    let e = c.err(Principal::claude(), Request::Restore { id: local });
    assert!(
        e.contains("you can restore what you forgot yourself"),
        "{e}"
    );
    assert_eq!(
        c.ok(Principal::owner(), Request::Restore { id: local }),
        json!({"restored": local})
    );
}

#[test]
fn a_forget_over_the_socket_names_the_chain_and_an_agent_undoes_a_local_models_forget() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let old = remember(
        &mut c,
        Principal::gemma(),
        mem("the bench box is called ryzen"),
    );
    let new = remember(
        &mut c,
        Principal::gemma(),
        NewMemory {
            supersedes: Some(old),
            ..mem("the bench box is called gamebox now")
        },
    );
    let r = c.ok(
        Principal::gemma(),
        Request::Forget {
            id: new,
            tainted: false,
        },
    );
    assert_eq!(r, json!({"forgotten": new, "with": [old]}));
    assert_eq!(
        c.ok(Principal::claude(), Request::Restore { id: new }),
        json!({"restored": new})
    );
    assert_eq!(
        recall_ids(&mut c, Principal::claude(), "bench box"),
        vec![new]
    );
}

#[test]
fn replacements_names_what_replaced_a_memory_without_revealing_private_ones() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let old = remember(
        &mut c,
        Principal::claude(),
        mem("the Acer has 8 GB of memory"),
    );
    assert_eq!(
        c.ok(Principal::claude(), Request::Replacements { id: old }),
        json!([])
    );
    let newer = remember(
        &mut c,
        Principal::claude(),
        NewMemory {
            supersedes: Some(old),
            ..mem("the Acer was upgraded to 16 GB of memory in December")
        },
    );
    assert_eq!(
        c.ok(Principal::gemma(), Request::Replacements { id: old }),
        json!([newer])
    );
    assert_eq!(
        c.ok(Principal::claude(), Request::Replacements { id: newer }),
        json!([])
    );
    assert_eq!(
        c.ok(Principal::claude(), Request::Replacements { id: 4242 }),
        json!([])
    );

    // Another agent's private memory, and what replaced it, stay invisible.
    let secret = remember(
        &mut c,
        Principal::llama(),
        NewMemory {
            private: true,
            ..mem("llama keeps a private scratch note")
        },
    );
    let secret2 = remember(
        &mut c,
        Principal::llama(),
        NewMemory {
            private: true,
            supersedes: Some(secret),
            ..mem("llama rewrote its private scratch note entirely")
        },
    );
    assert_eq!(
        c.ok(Principal::claude(), Request::Replacements { id: secret }),
        json!([])
    );
    assert_eq!(
        c.ok(Principal::llama(), Request::Replacements { id: secret }),
        json!([secret2])
    );
    assert_eq!(
        c.ok(Principal::owner(), Request::Replacements { id: secret }),
        json!([secret2])
    );
}

#[test]
fn indexed_turns_are_filed_under_the_callers_machine() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let turn = reqall_core::NewSessionTurn {
        harness: "claude".into(),
        session_id: "s-123".into(),
        machine: "someone-elses-box".into(),
        turn_index: 0,
        role: "USER".into(),
        text: "the harbor image boots from slot b".into(),
        ts: 1_796_000_000,
        dated: true,
    };
    let r = c.ok(
        Principal::owner(),
        Request::IndexSessionTurns {
            turns: vec![turn],
            replaces: None,
        },
    );
    assert_eq!(r["indexed"], 1, "{r}");
    let hits = c.ok(
        Principal::claude(),
        Request::SessionSearch {
            query: reqall_core::SessionSearchQuery::new("harbor slot"),
        },
    );
    // `Conn` authenticates from machine `rack`.
    assert_eq!(hits[0]["machine"], "rack", "{hits}");
}

#[test]
fn only_the_owner_rescopes_over_the_socket() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let id = remember(
        &mut c,
        Principal::gemma(),
        NewMemory {
            scope: Some("reqall".into()),
            ..mem("the couch box runs the November build")
        },
    );
    let e = c.err(
        Principal::claude(),
        Request::Rescope {
            id,
            scope: Some("lantern".into()),
        },
    );
    assert!(e.contains("only the owner"), "{e}");
    assert_eq!(
        c.ok(
            Principal::owner(),
            Request::Rescope {
                id,
                scope: Some("lantern".into())
            }
        ),
        json!({"rescoped": id})
    );
    let shown = c.ok(Principal::claude(), Request::Show { id });
    assert_eq!(shown["scope"], "lantern", "{shown}");
    let e = c.err(
        Principal::owner(),
        Request::Rescope {
            id: 4242,
            scope: None,
        },
    );
    assert!(e.contains("not found"), "{e}");
}

// ---- Uploads into the vault ----

const T1: &str = concat!(
    r#"{"type":"user","timestamp":"2026-12-01T21:29:10Z","message":{"role":"user","content":"please look at the vault design"}}"#,
    "\n"
);
const T2: &str = concat!(
    r#"{"type":"assistant","timestamp":"2026-12-01T21:30:00Z","message":{"role":"assistant","content":[{"type":"text","text":"Here is what I found in the design."}]}}"#,
    "\n"
);
/// 2026-12-01T21:29:10Z.
const T1_TS: i64 = 1_796_160_550;

fn key(session_id: &str) -> SessionKey {
    SessionKey {
        harness: "claude".into(),
        session_id: session_id.into(),
    }
}

fn begin(c: &mut Conn, who: Principal, key: &SessionKey, raw_offset: u64, whole: &[u8]) -> Value {
    c.send(
        who,
        Request::VaultBegin {
            key: key.clone(),
            raw_offset,
            raw_len: whole.len() as u64,
            sha256: sha256_hex(whole),
            project: None,
            parent: None,
        },
    )
}

/// Sends `whole[raw_offset..]` compressed, in chunks of MAX_VAULT_CHUNK_BYTES, as `who` from
/// machine `machine`, and answers the commit's response.
fn upload_from(
    c: &mut Conn,
    who: Principal,
    machine: &str,
    key: &SessionKey,
    raw_offset: u64,
    whole: &[u8],
) -> Value {
    let tok = token(&who);
    let r = c.send_from(
        who.clone(),
        tok,
        machine,
        Request::VaultBegin {
            key: key.clone(),
            raw_offset,
            raw_len: whole.len() as u64,
            sha256: sha256_hex(whole),
            project: Some("reqall".into()),
            parent: None,
        },
    );
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"]["state"], "go", "{r}");
    let upload = r["value"]["upload"].as_u64().unwrap();
    let zst = zstd::encode_all(&whole[raw_offset as usize..], 3).unwrap();
    for part in zst.chunks(MAX_VAULT_CHUNK_BYTES) {
        let r = c.send_from(
            who.clone(),
            tok,
            machine,
            Request::VaultChunk {
                upload,
                data: BASE64.encode(part),
            },
        );
        assert_eq!(r["status"], "ok", "{r}");
    }
    c.send_from(who, tok, machine, Request::VaultCommit { upload })
}

fn upload(c: &mut Conn, who: Principal, key: &SessionKey, raw_offset: u64, whole: &[u8]) -> Value {
    upload_from(c, who, "rack", key, raw_offset, whole)
}

fn search(c: &mut Conn, text: &str) -> Vec<Value> {
    c.ok(
        Principal::claude(),
        Request::SessionSearch {
            query: reqall_core::SessionSearchQuery::new(text),
        },
    )
    .as_array()
    .unwrap()
    .clone()
}

impl Hive {
    /// A second connection to the hive's database.
    fn store(&self) -> Store {
        Store::open(&self.db).unwrap()
    }

    fn vault_root(&self) -> &std::path::Path {
        self.vault.as_deref().unwrap()
    }

    /// The uncompressed bytes of the vault file at `rel`.
    fn vault_bytes(&self, rel: &str) -> Vec<u8> {
        let file = std::fs::File::open(self.vault_root().join(rel)).unwrap();
        zstd::decode_all(file).unwrap()
    }

    /// Every file under the vault root other than the spool, as relative paths.
    fn vault_files(&self) -> Vec<String> {
        fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<String>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    if p.file_name().unwrap() != ".spool" {
                        walk(&p, root, out);
                    }
                } else {
                    out.push(p.strip_prefix(root).unwrap().to_string_lossy().into_owned());
                }
            }
        }
        let mut out = Vec::new();
        walk(self.vault_root(), self.vault_root(), &mut out);
        out.sort();
        out
    }
}

#[test]
fn an_upload_in_two_parts_is_one_verified_file_with_its_turns_indexed() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let first = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(first["status"], "ok", "{first}");
    assert_eq!(first["value"]["raw_len"], T1.len(), "{first}");
    assert_eq!(first["value"]["turns"], 1, "{first}");

    let whole = format!("{T1}{T2}");
    let r = upload(
        &mut c,
        Principal::owner(),
        &k,
        T1.len() as u64,
        whole.as_bytes(),
    );
    assert_eq!(r["status"], "ok", "{r}");
    let reply = &r["value"];
    assert_eq!(reply["raw_len"], whole.len(), "{r}");
    assert_eq!(reply["turns"], 2, "{r}");

    // The archive ORs the words, so T2 ("design") matches too, below T1.
    let hits = search(&mut c, "vault design");
    assert_eq!(hits.len(), 2, "{hits:?}");
    assert_eq!(hits[0]["session_id"], "s1");
    assert_eq!(hits[0]["turn_index"], 0);
    assert_eq!(hits[0]["role"], "USER");
    assert_eq!(hits[0]["ts"], T1_TS);
    let found = search(&mut c, "found");
    assert_eq!(found[0]["turn_index"], 1, "{found:?}");

    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    assert_eq!(row.raw_len, whole.len() as u64);
    assert_eq!(row.zst_len, reply["zst_len"].as_u64().unwrap());
    assert_eq!(
        row.sha256.as_deref(),
        Some(sha256_hex(whole.as_bytes()).as_str())
    );
    assert_eq!(row.turns, 2);
    assert_eq!(row.first_ts, Some(T1_TS));
    assert_eq!(row.last_ts, Some(T1_TS + 50));
    assert_eq!(row.project.as_deref(), Some("reqall"));
    assert_eq!(row.uploaded, Some(1_796_000_000));
    let rel = row.vault_path.unwrap();
    assert_eq!(hive.vault_bytes(&rel), whole.as_bytes());
    assert_eq!(
        std::fs::metadata(hive.vault_root().join(&rel))
            .unwrap()
            .len(),
        row.zst_len
    );
}

#[test]
fn a_turn_indexed_earlier_with_the_file_time_gets_its_own_time() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let turn = reqall_core::NewSessionTurn {
        harness: "claude".into(),
        session_id: "s1".into(),
        machine: "rack".into(),
        turn_index: 0,
        role: "USER".into(),
        text: "please look at the vault design".into(),
        ts: 1_796_200_000,
        dated: true,
    };
    let r = c.ok(
        Principal::owner(),
        Request::IndexSessionTurns {
            turns: vec![turn],
            replaces: None,
        },
    );
    assert_eq!(r["indexed"], 1, "{r}");
    assert_eq!(search(&mut c, "vault design")[0]["ts"], 1_796_200_000);

    let r = upload(&mut c, Principal::owner(), &key("s1"), 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    let hits = search(&mut c, "vault design");
    assert_eq!(hits.len(), 1, "one turn, not two: {hits:?}");
    assert_eq!(hits[0]["ts"], T1_TS);
}

#[test]
fn a_begin_from_the_wrong_offset_is_told_what_the_vault_has() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    let whole = format!("{T1}{T2}");
    let r = begin(&mut c, Principal::owner(), &k, 5, whole.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"], json!({"state": "have", "raw_len": T1.len()}));
    // From what the vault has, or from 0, it goes.
    let r = begin(
        &mut c,
        Principal::owner(),
        &k,
        T1.len() as u64,
        whole.as_bytes(),
    );
    assert_eq!(r["value"]["state"], "go", "{r}");
    let r = begin(&mut c, Principal::owner(), &k, 0, whole.as_bytes());
    assert_eq!(r["value"]["state"], "go", "{r}");
}

#[test]
fn a_begin_that_cannot_be_right_is_refused() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let send = |c: &mut Conn, harness: &str, raw_offset: u64, raw_len: u64, sha256: String| {
        c.send(
            Principal::owner(),
            Request::VaultBegin {
                key: SessionKey {
                    harness: harness.into(),
                    session_id: "s1".into(),
                },
                raw_offset,
                raw_len,
                sha256,
                project: None,
                parent: None,
            },
        )
    };
    let good = sha256_hex(b"x");
    for (harness, off, len, sha) in [
        ("claude", 0, 0, "ab".to_string()),
        ("claude", 0, 0, good.to_uppercase()),
        ("claude", 9, 3, good.clone()),
        ("gemini", 0, 1, good.clone()),
    ] {
        let r = send(&mut c, harness, off, len, sha.clone());
        assert_eq!(r["status"], "err", "{harness} {off} {len} {sha}: {r}");
    }
    let r = send(&mut c, "cursor", 0, 1, good);
    assert_eq!(r["value"]["state"], "go", "{r}");
}

#[test]
fn a_commit_whose_hash_is_wrong_changes_nothing() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = c.ok(
        Principal::owner(),
        Request::VaultBegin {
            key: k.clone(),
            raw_offset: 0,
            raw_len: T1.len() as u64,
            sha256: sha256_hex(T2.as_bytes()),
            project: None,
            parent: None,
        },
    );
    let upload = r["upload"].as_u64().unwrap();
    let data = BASE64.encode(zstd::encode_all(T1.as_bytes(), 3).unwrap());
    c.ok(Principal::owner(), Request::VaultChunk { upload, data });
    let e = c.err(Principal::owner(), Request::VaultCommit { upload });
    assert!(e.starts_with("vault mismatch:"), "{e}");

    let row = hive.store().session(&k, "rack").unwrap();
    assert!(
        row.as_ref()
            .is_none_or(|r| r.raw_len == 0 && r.vault_path.is_none()),
        "{row:?}"
    );
    assert!(hive.vault_files().is_empty(), "{:?}", hive.vault_files());
    assert!(search(&mut c, "vault design").is_empty());
    // The upload is used up.
    let e = c.err(Principal::owner(), Request::VaultCommit { upload });
    assert!(e.contains("no such upload"), "{e}");
}

#[test]
fn an_upload_never_committed_changes_nothing() {
    let hive = start_with_vault();
    let k = key("s1");
    {
        let mut c = Conn::open(&hive);
        let r = begin(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
        let upload = r["value"]["upload"].as_u64().unwrap();
        let data = BASE64.encode(zstd::encode_all(T1.as_bytes(), 3).unwrap());
        c.ok(Principal::owner(), Request::VaultChunk { upload, data });
    }
    let spool = hive.vault_root().join(".spool");
    assert_eq!(std::fs::read_dir(&spool).unwrap().count(), 1);
    assert_eq!(hive.store().session(&k, "rack").unwrap(), None);
    assert!(hive.vault_files().is_empty());

    let mut c = Conn::open(&hive);
    let r = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    assert_eq!(row.raw_len, T1.len() as u64);
    assert_eq!(hive.vault_bytes(&row.vault_path.unwrap()), T1.as_bytes());
    let left: Vec<_> = std::fs::read_dir(&spool).unwrap().collect();
    assert!(left.is_empty(), "{left:?}");
}

#[test]
fn a_purged_session_is_refused() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    hive.store().mark_session_purged(&k, None).unwrap();
    let whole = format!("{T1}{T2}");
    for offset in [0, T1.len() as u64] {
        let r = begin(&mut c, Principal::owner(), &k, offset, whole.as_bytes());
        assert_eq!(r["status"], "ok", "{r}");
        assert_eq!(r["value"], json!({"state": "purged"}));
    }
}

/// Runs `reqall-hive purge-session` on the hive's database. The hive is still serving it, so
/// the check for a running hive is pointed at a socket nobody listens on.
fn purge_session(hive: &Hive, harness: Option<&str>, session_id: &str) -> String {
    let nobody = hive.db.with_file_name("nobody.sock");
    reqall_hive::purge::purge_session(
        &hive.db,
        &nobody,
        harness,
        session_id,
        None,
        &[],
        1_796_000_000,
    )
    .unwrap()
}

fn index(c: &mut Conn, harness: &str, session_id: &str, text: &str) -> Value {
    c.ok(
        Principal::owner(),
        Request::IndexSessionTurns {
            replaces: None,
            turns: vec![reqall_core::NewSessionTurn {
                harness: harness.into(),
                session_id: session_id.into(),
                machine: "rack".into(),
                turn_index: 0,
                role: "USER".into(),
                text: text.into(),
                ts: 1_796_000_000,
                dated: true,
            }],
        },
    )
}

#[test]
fn a_session_purged_before_its_first_upload_is_never_stored() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    // Indexed only, never uploaded: no sessions row.
    let r = index(&mut c, "claude", "s1", "please look at the vault design");
    assert_eq!(r["indexed"], 1, "{r}");
    assert_eq!(hive.store().session(&k, "rack").unwrap(), None);

    let said = purge_session(&hive, None, "s1");
    assert!(
        said.contains("will never be stored in the vault or indexed again"),
        "{said}"
    );
    assert!(search(&mut c, "vault design").is_empty());

    let r = begin(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["value"], json!({"state": "purged"}), "{r}");
    // The begin left a row marked purged, so push and coverage skip the session.
    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    assert!(row.purged, "{row:?}");
    assert!(hive.vault_files().is_empty(), "{:?}", hive.vault_files());
    assert!(search(&mut c, "vault design").is_empty());

    // The index pass cannot bring it back either.
    let r = index(&mut c, "claude", "s1", "please look at the vault design");
    assert_eq!(r["indexed"], 0, "{r}");
    assert_eq!(r["skipped_secret"], 1, "{r}");
    assert!(search(&mut c, "vault design").is_empty());
}

#[test]
fn a_purge_of_one_harness_leaves_another_harness_session_of_that_id_alone() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    purge_session(&hive, Some("claude"), "s1");
    let r = begin(&mut c, Principal::owner(), &key("s1"), 0, T1.as_bytes());
    assert_eq!(r["value"], json!({"state": "purged"}), "{r}");
    let codex = SessionKey {
        harness: "codex".into(),
        session_id: "s1".into(),
    };
    let r = begin(&mut c, Principal::owner(), &codex, 0, T1.as_bytes());
    assert_eq!(r["value"]["state"], "go", "{r}");
    let r = index(&mut c, "codex", "s1", "the granite answer");
    assert_eq!(r["indexed"], 1, "{r}");
}

#[test]
fn a_purge_between_begin_and_commit_refuses_the_commit() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = begin(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    let upload = r["value"]["upload"].as_u64().unwrap();
    let data = BASE64.encode(zstd::encode_all(T1.as_bytes(), 3).unwrap());
    c.ok(Principal::owner(), Request::VaultChunk { upload, data });
    purge_session(&hive, None, "s1");
    let e = c.err(Principal::owner(), Request::VaultCommit { upload });
    assert!(e.contains("purged"), "{e}");
    assert!(hive.vault_files().is_empty(), "{:?}", hive.vault_files());
    assert!(search(&mut c, "vault design").is_empty());
    assert!(hive.store().session(&k, "rack").unwrap().unwrap().purged);
}

#[test]
fn a_secret_in_a_turn_is_kept_in_the_vault_and_left_out_of_the_archive() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let secret = format!("sk-ant-api03-{}", "abcdefghij".repeat(8));
    let leak = format!(
        "{}\n",
        json!({
            "type": "user",
            "timestamp": "2026-12-01T21:31:00Z",
            "message": {"role": "user", "content": format!("the quokka token is {secret}")},
        })
    );
    let whole = format!("{T1}{leak}");
    let r = upload(&mut c, Principal::owner(), &key("s1"), 0, whole.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"]["indexed"]["skipped_secret"], 1, "{r}");
    assert_eq!(r["value"]["indexed"]["indexed"], 1, "{r}");
    assert_eq!(r["value"]["turns"], 2, "{r}");

    let row = hive.store().session(&key("s1"), "rack").unwrap().unwrap();
    let kept = String::from_utf8(hive.vault_bytes(&row.vault_path.unwrap())).unwrap();
    assert!(kept.contains(&secret));
    assert!(search(&mut c, "quokka").is_empty());
    assert_eq!(search(&mut c, "vault design").len(), 1);
}

#[test]
fn the_machine_is_the_callers_not_the_requests() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    assert_eq!(row.machine, "rack");
    let rel = row.vault_path.clone().unwrap();
    assert_eq!(rel, format!("claude/rack/{}-s1.jsonl.zst", row.id));
    assert_eq!(hive.vault_files(), vec![rel]);

    // The same session id from another machine is another session, in its own file.
    let r = upload_from(&mut c, Principal::owner(), "desk", &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    let desk = hive.store().session(&k, "desk").unwrap().unwrap();
    assert_ne!(desk.id, row.id);
    assert!(desk.vault_path.unwrap().starts_with("claude/desk/"));
    assert_eq!(hive.vault_files().len(), 2);
}

#[test]
fn chunks_are_not_in_the_write_log() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    let chunk = BASE64.encode(zstd::encode_all(T1.as_bytes(), 3).unwrap());
    let log = hive.store().log().unwrap();
    let commits: Vec<_> = log.iter().filter(|e| e.op == "vault_commit").collect();
    assert_eq!(commits.len(), 1, "{log:?}");
    assert_eq!(commits[0].principal, Principal::owner());
    assert_eq!(
        commits[0].payload,
        json!({
            "key": {"harness": "claude", "session_id": "s1"},
            "machine": "rack",
            "raw_len": T1.len(),
            "sha256": sha256_hex(T1.as_bytes()),
        })
    );
    for e in &log {
        let payload = e.payload.to_string();
        assert!(!payload.contains(&chunk), "{payload}");
        assert!(!payload.contains("vault design"), "{payload}");
    }
}

#[test]
fn an_oversized_chunk_and_a_strangers_upload_id_are_refused() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = begin(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    let upload = r["value"]["upload"].as_u64().unwrap();

    let big = BASE64.encode(vec![0u8; MAX_VAULT_CHUNK_BYTES + 1]);
    let e = c.err(
        Principal::owner(),
        Request::VaultChunk { upload, data: big },
    );
    assert!(e.contains("chunk"), "{e}");
    let e = c.err(
        Principal::owner(),
        Request::VaultChunk {
            upload,
            data: "not base64!".into(),
        },
    );
    assert!(e.contains("base64"), "{e}");

    // An agent (codex is gpt-6.2-sol) cannot touch the owner's upload, nor can the owner from
    // another machine.
    let codex = Principal::parse("gpt-6.2-sol").unwrap();
    let data = BASE64.encode(zstd::encode_all(T1.as_bytes(), 3).unwrap());
    let e = c.err(
        codex.clone(),
        Request::VaultChunk {
            upload,
            data: data.clone(),
        },
    );
    assert!(e.contains("only the owner"), "{e}");
    let e = c.err(codex, Request::VaultCommit { upload });
    assert!(e.contains("only the owner"), "{e}");
    let r = c.send_from(
        Principal::owner(),
        token(&Principal::owner()),
        "desk",
        Request::VaultCommit { upload },
    );
    assert_eq!(r["status"], "err", "{r}");
    assert!(
        r["error"].as_str().unwrap().contains("no such upload"),
        "{r}"
    );
    let e = c.err(
        Principal::owner(),
        Request::VaultChunk {
            upload: upload + 1000,
            data: data.clone(),
        },
    );
    assert!(e.contains("no such upload"), "{e}");

    // The upload is still the owner's from rack, and still goes through.
    c.ok(Principal::owner(), Request::VaultChunk { upload, data });
    let r = c.ok(Principal::owner(), Request::VaultCommit { upload });
    assert_eq!(r["raw_len"], T1.len(), "{r}");
}

#[test]
fn an_upload_begun_over_an_hour_ago_is_dropped() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let r = begin(&mut c, Principal::owner(), &key("s1"), 0, T1.as_bytes());
    let old = r["value"]["upload"].as_u64().unwrap();
    hive.clock.fetch_add(3_601, Ordering::SeqCst);
    let r = begin(&mut c, Principal::owner(), &key("s2"), 0, T1.as_bytes());
    assert_eq!(r["value"]["state"], "go", "{r}");
    let e = c.err(Principal::owner(), Request::VaultCommit { upload: old });
    assert!(e.contains("no such upload"), "{e}");
    assert_eq!(
        std::fs::read_dir(hive.vault_root().join(".spool"))
            .unwrap()
            .count(),
        1,
        "only the new upload's spool file is left"
    );
}

#[test]
fn only_the_owner_may_upload() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let r = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    let before = hive.store().session(&k, "rack").unwrap().unwrap();
    let rel = before.vault_path.clone().unwrap();
    let bytes = std::fs::read(hive.vault_root().join(&rel)).unwrap();

    // An agent's replace from 0, with a hash of its own, is refused before anything begins.
    let codex = Principal::parse("gpt-6.2-sol").unwrap();
    for who in [Principal::claude(), Principal::gemma(), codex] {
        let r = begin(&mut c, who.clone(), &k, 0, b"nothing of the owner's\n");
        assert_eq!(r["status"], "err", "{r}");
        assert!(
            r["error"].as_str().unwrap().contains("only the owner"),
            "{r}"
        );
        for request in [
            Request::VaultChunk {
                upload: 1,
                data: BASE64.encode(b"x"),
            },
            Request::VaultCommit { upload: 1 },
        ] {
            let e = c.err(who.clone(), request);
            assert!(e.contains("only the owner"), "{e}");
        }
    }
    assert_eq!(hive.store().session(&k, "rack").unwrap().unwrap(), before);
    assert_eq!(std::fs::read(hive.vault_root().join(&rel)).unwrap(), bytes);
    assert_eq!(
        std::fs::read_dir(hive.vault_root().join(".spool"))
            .unwrap()
            .count(),
        0,
        "no upload was begun"
    );
    // And a new session from an agent gets no row.
    let r = begin(&mut c, Principal::claude(), &key("s2"), 0, T1.as_bytes());
    assert_eq!(r["status"], "err", "{r}");
    assert_eq!(hive.store().session(&key("s2"), "rack").unwrap(), None);
}

#[test]
fn the_vault_requests_need_a_vault() {
    let hive = start();
    let mut c = Conn::open(&hive);
    for request in [
        Request::VaultBegin {
            key: key("s1"),
            raw_offset: 0,
            raw_len: 1,
            sha256: sha256_hex(b"x"),
            project: None,
            parent: None,
        },
        Request::VaultChunk {
            upload: 1,
            data: String::new(),
        },
        Request::VaultCommit { upload: 1 },
    ] {
        assert_eq!(
            c.err(Principal::owner(), request),
            "the vault is not configured"
        );
    }
}

#[test]
fn a_large_upload_goes_in_several_chunks() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    // Bytes zstd cannot shrink, so the upload takes three chunks.
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut whole: Vec<u8> = (0..(MAX_VAULT_CHUNK_BYTES * 2 + 1000))
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect();
    whole.extend_from_slice(T1.as_bytes());
    let r = upload(&mut c, Principal::owner(), &key("big"), 0, &whole);
    assert_eq!(r["status"], "ok", "{r}");
    assert!(r["value"]["zst_len"].as_u64().unwrap() > 2 * MAX_VAULT_CHUNK_BYTES as u64);
    let row = hive.store().session(&key("big"), "rack").unwrap().unwrap();
    assert_eq!(hive.vault_bytes(&row.vault_path.unwrap()), whole);
}

// ---- Listing sessions and reading one whole turn ----

/// One Claude user record as a transcript line.
fn user_line(timestamp: &str, text: &str) -> String {
    format!(
        "{}\n",
        json!({
            "type": "user",
            "timestamp": timestamp,
            "message": {"role": "user", "content": text},
        })
    )
}

fn session_turn(
    key: &SessionKey,
    machine: Option<&str>,
    turn_index: i64,
    max_chars: usize,
) -> Request {
    Request::SessionTurn {
        key: key.clone(),
        machine: machine.map(str::to_owned),
        turn_index,
        max_chars,
    }
}

/// The characters of a turn's text before a closing `…`, and whether it had one.
fn clipped(text: &Value) -> (usize, bool) {
    let text = text.as_str().unwrap();
    match text.strip_suffix('…') {
        Some(kept) => (kept.chars().count(), true),
        None => (text.chars().count(), false),
    }
}

#[test]
fn a_whole_turn_is_read_from_the_vault_past_the_archive_clip() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("long");
    // 25,000 and 75,000 characters; cleaned, the runs of spaces stay single and the end is
    // trimmed, so they hold 24,999 and 74,999.
    let whole = format!(
        "{}{}",
        user_line("2026-12-01T21:29:10Z", &"word ".repeat(5_000)),
        user_line("2026-12-01T21:40:00Z", &"word ".repeat(15_000)),
    );
    let r = upload(&mut c, Principal::owner(), &k, 0, whole.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"]["turns"], 2, "{r}");

    // The archive holds each turn clipped to 2,000 characters.
    let hits = search(&mut c, "word");
    assert!(!hits.is_empty());
    for hit in &hits {
        assert_eq!(clipped(&hit["text"]), (2_000, true), "{hit}");
    }
    let archived = hits.iter().find(|h| h["turn_index"] == 0).unwrap();

    let turn = c.ok(Principal::claude(), session_turn(&k, None, 0, 20_000));
    assert_eq!(clipped(&turn["text"]), (20_000, true));
    assert!(turn["text"].as_str().unwrap().starts_with("word word word"));
    assert_eq!(turn["turn_index"], 0);
    assert_eq!(turn["role"], "USER");
    assert_eq!(turn["machine"], "rack");
    assert_eq!(turn["harness"], "claude");
    assert_eq!(turn["session_id"], "long");
    assert_eq!(turn["ts"], T1_TS);
    assert_eq!(turn["id"], archived["id"], "the archived row's id");

    // Asked for more than the whole turn, the whole turn comes back, unclipped.
    let turn = c.ok(
        Principal::claude(),
        session_turn(&k, Some("rack"), 0, 1_000_000),
    );
    assert_eq!(clipped(&turn["text"]), (24_999, false));
    // However much is asked for, no answer holds more than 60,000 characters.
    let turn = c.ok(Principal::claude(), session_turn(&k, None, 1, 1_000_000));
    assert_eq!(clipped(&turn["text"]), (60_000, true));
    assert_eq!(turn["turn_index"], 1);
}

#[test]
fn a_turn_that_holds_a_secret_is_withheld() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let secret = format!("sk-ant-api03-{}", "abcdefghij".repeat(8));
    // A secret far past the archive's 2,000-character clip is still found.
    let whole = format!(
        "{T1}{}{}",
        user_line(
            "2026-12-01T21:31:00Z",
            &format!("the quokka token is {secret}")
        ),
        user_line(
            "2026-12-01T21:32:00Z",
            &format!("{} and then {secret}", "word ".repeat(1_000))
        ),
    );
    let k = key("s1");
    let r = upload(&mut c, Principal::owner(), &k, 0, whole.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"]["turns"], 3, "{r}");

    let withheld = "that turn is withheld: it looks like it holds a secret";
    assert_eq!(
        c.err(Principal::claude(), session_turn(&k, None, 1, 20_000)),
        withheld
    );
    assert_eq!(
        c.err(Principal::owner(), session_turn(&k, None, 2, 100)),
        withheld
    );
    let fine = c.ok(Principal::claude(), session_turn(&k, None, 0, 20_000));
    assert_eq!(fine["text"], "please look at the vault design");

    // Past the last turn, or of a session that is not there, there is no such turn.
    assert_eq!(
        c.err(Principal::claude(), session_turn(&k, None, 3, 20_000)),
        "no such turn"
    );
    assert_eq!(
        c.err(
            Principal::claude(),
            session_turn(&key("nobody"), None, 0, 20_000)
        ),
        "no such turn"
    );
    assert_eq!(
        c.err(
            Principal::claude(),
            session_turn(&k, Some("desk"), 0, 20_000)
        ),
        "no such turn"
    );
}

#[test]
fn a_purged_session_turn_is_never_read_from_its_vault_file() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("long");
    let whole = user_line("2026-12-01T21:29:10Z", &"word ".repeat(5_000));
    let r = upload(&mut c, Principal::owner(), &k, 0, whole.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    // Only the row is marked: its path is kept and the file is still there.
    hive.store().mark_session_purged(&k, None).unwrap();
    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    assert!(hive.vault_root().join(row.vault_path.unwrap()).exists());
    // What is answered is the archived turn, clipped to 2,000 characters, not the file's.
    let turn = c.ok(Principal::claude(), session_turn(&k, None, 0, 20_000));
    assert_eq!(clipped(&turn["text"]), (2_000, true), "{turn}");
}

#[test]
fn a_vault_turn_with_a_hidden_control_past_the_clip_is_withheld() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    // A right-to-left override far past both the archive's clip and the one asked for.
    let whole = format!(
        "{T1}{}",
        user_line(
            "2026-12-01T21:31:00Z",
            &format!("{} then {}reversed text", "word ".repeat(3_000), '\u{202E}')
        ),
    );
    let r = upload(&mut c, Principal::owner(), &k, 0, whole.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"]["turns"], 2, "{r}");
    assert_eq!(
        c.err(Principal::claude(), session_turn(&k, None, 1, 100)),
        "that turn is withheld: it looks like it holds a secret"
    );
    let fine = c.ok(Principal::claude(), session_turn(&k, None, 0, 100));
    assert_eq!(fine["text"], "please look at the vault design");
}

#[test]
fn a_session_with_no_vault_file_answers_its_archived_turn() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let turn = |machine: &str, text: &str| reqall_core::NewSessionTurn {
        harness: "codex".into(),
        session_id: "c-9".into(),
        machine: machine.into(),
        turn_index: 0,
        role: "ASSISTANT".into(),
        text: text.into(),
        ts: 1_796_200_000,
        dated: true,
    };
    let r = c.ok(
        Principal::owner(),
        Request::IndexSessionTurns {
            replaces: None,
            turns: vec![turn("rack", "the harbor image boots from slot b")],
        },
    );
    assert_eq!(r["indexed"], 1, "{r}");
    let k = SessionKey {
        harness: "codex".into(),
        session_id: "c-9".into(),
    };
    assert_eq!(hive.store().session(&k, "rack").unwrap(), None);

    let got = c.ok(Principal::gemma(), session_turn(&k, None, 0, 20_000));
    let archived = &search(&mut c, "harbor")[0];
    assert_eq!(got, *archived);
    assert_eq!(got["text"], "the harbor image boots from slot b");
    assert_eq!(got["role"], "ASSISTANT");
    assert_eq!(got["ts"], 1_796_200_000);
    // max_chars clips an archived turn too.
    let short = c.ok(Principal::claude(), session_turn(&k, None, 0, 9));
    assert_eq!(short["text"], "the harbo…");
    assert_eq!(
        c.err(Principal::claude(), session_turn(&k, None, 1, 20_000)),
        "no such turn"
    );

    // The same session id from a second machine: the machine has to be named.
    let r = c.send_from(
        Principal::owner(),
        token(&Principal::owner()),
        "desk",
        Request::IndexSessionTurns {
            replaces: None,
            turns: vec![turn("desk", "the granite image boots from slot a")],
        },
    );
    assert_eq!(r["value"]["indexed"], 1, "{r}");
    let e = c.err(Principal::claude(), session_turn(&k, None, 0, 20_000));
    assert!(e.contains("desk") && e.contains("rack"), "{e}");

    // What was archived gives way to a transcript written anew: for the owner's indexer, and
    // on its own machine.
    let anew = Request::IndexSessionTurns {
        replaces: Some(reqall_core::TurnSpan {
            key: k.clone(),
            from: 0,
            to: None,
        }),
        turns: vec![],
    };
    let e = c.err(Principal::claude(), anew.clone());
    assert!(e.contains("only the owner"), "{e}");
    c.ok(Principal::owner(), anew);
    let left = search(&mut c, "image");
    assert_eq!(left.len(), 1, "{left:?}");
    let desk = c.ok(
        Principal::claude(),
        session_turn(&k, Some("desk"), 0, 20_000),
    );
    assert_eq!(desk["text"], "the granite image boots from slot a");
    assert_eq!(desk["machine"], "desk");
}

#[test]
fn sessions_list_pages_and_filters_by_machine() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    for id in ["d1", "d2", "d3"] {
        let r = upload_from(
            &mut c,
            Principal::owner(),
            "desk",
            &key(id),
            0,
            T1.as_bytes(),
        );
        assert_eq!(r["status"], "ok", "{r}");
    }
    let r = upload(&mut c, Principal::owner(), &key("o1"), 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");

    let list =
        |c: &mut Conn, who: Principal, machine: Option<&str>, after_id: i64, limit: usize| {
            c.ok(
                who,
                Request::SessionsList {
                    machine: machine.map(str::to_owned),
                    after_id,
                    limit,
                },
            )
            .as_array()
            .unwrap()
            .clone()
        };
    // Open to every principal: a row holds no transcript text.
    let first = list(&mut c, Principal::gemma(), Some("desk"), 0, 2);
    let ids: Vec<&str> = first
        .iter()
        .map(|r| r["session_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["d1", "d2"]);
    assert!(first.iter().all(|r| r["machine"] == "desk"));
    assert_eq!(first[0]["raw_len"], T1.len());
    assert_eq!(first[0]["turns"], 1);
    let last = first[1]["id"].as_i64().unwrap();
    let rest = list(&mut c, Principal::claude(), Some("desk"), last, 2);
    assert_eq!(rest.len(), 1, "{rest:?}");
    assert_eq!(rest[0]["session_id"], "d3");
    let all = list(&mut c, Principal::claude(), None, 0, 10);
    assert_eq!(all.len(), 4);
    assert_eq!(all[3]["machine"], "rack");
}

#[test]
fn a_replace_from_zero_drops_the_turns_the_new_transcript_lacks() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let whole = format!("{T1}{T2}");
    let r = upload(&mut c, Principal::owner(), &k, 0, whole.as_bytes());
    assert_eq!(r["value"]["turns"], 2, "{r}");
    assert_eq!(search(&mut c, "found").len(), 1);

    let r = upload(&mut c, Principal::owner(), &k, 0, T1.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"]["turns"], 1, "{r}");
    assert!(search(&mut c, "found").is_empty());
    let hits = search(&mut c, "vault design");
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0]["turn_index"], 0);
    assert_eq!(hive.store().session_turn_count().unwrap(), 1);
}

#[test]
fn a_turn_rewritten_into_a_secret_leaves_the_archive_and_stays_in_the_vault() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let whole = format!("{T1}{T2}");
    let r = upload(&mut c, Principal::owner(), &k, 0, whole.as_bytes());
    assert_eq!(r["value"]["indexed"]["indexed"], 2, "{r}");
    assert_eq!(search(&mut c, "found").len(), 1);

    let secret = format!("sk-ant-api03-{}", "abcdefghij".repeat(8));
    let leaked = format!(
        "{}\n",
        json!({
            "type": "assistant",
            "timestamp": "2026-12-01T21:30:00Z",
            "message": {"role": "assistant", "content": [
                {"type": "text", "text": format!("Here is what I found in the design: {secret}")}
            ]},
        })
    );
    let rewritten = format!("{T1}{leaked}");
    let r = upload(&mut c, Principal::owner(), &k, 0, rewritten.as_bytes());
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(r["value"]["turns"], 2, "{r}");
    assert_eq!(r["value"]["indexed"]["skipped_secret"], 1, "{r}");
    assert!(search(&mut c, "found").is_empty());
    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    let kept = String::from_utf8(hive.vault_bytes(&row.vault_path.unwrap())).unwrap();
    assert!(kept.contains(&secret));
    // SessionTurn reads the vault file and still withholds it.
    let e = c.err(
        Principal::claude(),
        Request::SessionTurn {
            key: k.clone(),
            machine: None,
            turn_index: 1,
            max_chars: 1_000,
        },
    );
    assert!(e.contains("withheld"), "{e}");
}

// ---- Repacking vault files ----

/// Uploads `lines` to one session one at a time, each upload one more frame on its file, and
/// answers the whole transcript.
fn upload_lines(c: &mut Conn, k: &SessionKey, lines: usize) -> Vec<u8> {
    let mut whole = Vec::new();
    for i in 0..lines {
        let offset = whole.len() as u64;
        whole.extend_from_slice(format!("{i:059}\n").as_bytes());
        let r = upload(c, Principal::owner(), k, offset, &whole);
        assert_eq!(r["status"], "ok", "{r}");
    }
    whole
}

fn repack(c: &mut Conn, idle_hours: u64, limit: usize) -> Value {
    c.ok(
        Principal::owner(),
        Request::VaultRepack { idle_hours, limit },
    )
}

#[test]
fn repack_updates_the_recorded_length() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let mut whole = upload_lines(&mut c, &k, 50);
    let before = hive.store().session(&k, "rack").unwrap().unwrap();
    let rel = before.vault_path.clone().unwrap();
    hive.clock.fetch_add(1, Ordering::SeqCst);

    let reply = repack(&mut c, 0, 10);
    let after = hive.store().session(&k, "rack").unwrap().unwrap();
    assert!(after.zst_len < before.zst_len, "{reply}");
    assert_eq!(
        reply,
        json!({"repacked": 1, "saved_bytes": before.zst_len - after.zst_len})
    );
    // The file is the recorded length and still holds the same bytes, which verify.
    let file_len = std::fs::metadata(hive.vault_root().join(&rel))
        .unwrap()
        .len();
    assert_eq!(file_len, after.zst_len);
    assert_eq!(hive.vault_bytes(&rel), whole);
    let vault = Vault::open(hive.vault_root()).unwrap();
    vault
        .verify(&rel, after.raw_len, after.sha256.as_deref().unwrap())
        .unwrap();
    // The file changed when it was repacked, not when it was uploaded.
    assert_eq!(before.file_changed, before.uploaded);
    assert_eq!(after.file_changed, Some(1_796_000_001));
    // Nothing else about the row changed.
    assert_eq!(
        (after.raw_len, &after.sha256, after.uploaded, after.turns),
        (
            before.raw_len,
            &before.sha256,
            before.uploaded,
            before.turns
        )
    );

    // An upload from the recorded raw length lands on the repacked file.
    whole.extend_from_slice(b"one more line\n");
    let r = upload(&mut c, Principal::owner(), &k, after.raw_len, &whole);
    assert_eq!(r["status"], "ok", "{r}");
    assert_eq!(hive.vault_bytes(&rel), whole);
    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    assert_eq!(row.raw_len, whole.len() as u64);
    assert_eq!(
        std::fs::metadata(hive.vault_root().join(&rel))
            .unwrap()
            .len(),
        row.zst_len
    );

    // The upload left the repack mark where it was, so the session, grown since its repack,
    // is repacked again once it is idle.
    assert_eq!(row.repacked_raw_len, after.raw_len);
    hive.clock.fetch_add(1, Ordering::SeqCst);
    let again = repack(&mut c, 0, 10);
    assert_eq!(again["repacked"], 1, "{again}");
    let row = hive.store().session(&k, "rack").unwrap().unwrap();
    assert_eq!(row.repacked_raw_len, whole.len() as u64);
    assert_eq!(hive.vault_bytes(&rel), whole);
}

#[test]
fn a_repacked_session_is_not_picked_again_until_it_grows() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let (many, one) = (key("many"), key("one"));
    upload_lines(&mut c, &many, 30);
    // One upload from 0 is one frame already: it is marked as repacked at its commit.
    upload_lines(&mut c, &one, 1);
    hive.clock.fetch_add(1, Ordering::SeqCst);
    let row = |k: &SessionKey| hive.store().session(k, "rack").unwrap().unwrap();
    let one_before = row(&one);
    assert_eq!(one_before.repacked_raw_len, one_before.raw_len);
    let listed: Vec<String> = hive
        .store()
        .sessions_idle_since(i64::MAX, 10)
        .unwrap()
        .into_iter()
        .map(|r| r.session_id)
        .collect();
    assert_eq!(listed, ["many"]);

    let first = repack(&mut c, 0, 10);
    assert_eq!(first["repacked"], 1, "{first}");
    for k in [&many, &one] {
        let r = row(k);
        assert_eq!(r.repacked_raw_len, r.raw_len, "{}", k.session_id);
    }
    assert_eq!(row(&one), one_before, "never picked, so untouched");
    assert!(
        hive.store()
            .sessions_idle_since(i64::MAX, 10)
            .unwrap()
            .is_empty()
    );

    // Right after: nothing is picked, so nothing is repacked.
    hive.clock.fetch_add(1, Ordering::SeqCst);
    let second = repack(&mut c, 0, 10);
    assert_eq!(second, json!({"repacked": 0, "saved_bytes": 0}));
}

#[test]
fn a_limit_of_one_repacks_each_eligible_session_in_turn() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let (older, newer) = (key("older"), key("newer"));
    upload_lines(&mut c, &older, 20);
    hive.clock.fetch_add(1, Ordering::SeqCst);
    upload_lines(&mut c, &newer, 20);
    hive.clock.fetch_add(1, Ordering::SeqCst);
    let row = |k: &SessionKey| hive.store().session(k, "rack").unwrap().unwrap();
    let (older_before, newer_before) = (row(&older), row(&newer));

    let first = repack(&mut c, 0, 1);
    assert_eq!(first["repacked"], 1, "{first}");
    assert!(row(&older).zst_len < older_before.zst_len);
    assert_eq!(row(&newer).zst_len, newer_before.zst_len);

    let second = repack(&mut c, 0, 1);
    assert_eq!(second["repacked"], 1, "{second}");
    assert!(row(&newer).zst_len < newer_before.zst_len);
}

#[test]
fn repack_leaves_recent_sessions_and_uploads_in_progress_alone() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let (busy, recent) = (key("busy"), key("recent"));
    let busy_whole = upload_lines(&mut c, &busy, 20);
    hive.clock.fetch_add(2 * 3_600, Ordering::SeqCst);
    upload_lines(&mut c, &recent, 20);
    let row = |k: &SessionKey| hive.store().session(k, "rack").unwrap().unwrap();
    let (busy_before, recent_before) = (row(&busy), row(&recent));

    // An upload to "busy" is begun and not yet committed.
    let mut more = busy_whole.clone();
    more.extend_from_slice(b"the next line\n");
    let r = begin(
        &mut c,
        Principal::owner(),
        &busy,
        busy_whole.len() as u64,
        &more,
    );
    assert_eq!(r["value"]["state"], "go", "{r}");

    // "recent" was uploaded under an hour ago; "busy" is idle but has an upload going.
    let reply = repack(&mut c, 1, 10);
    assert_eq!(reply, json!({"repacked": 0, "saved_bytes": 0}));
    assert_eq!(row(&busy).zst_len, busy_before.zst_len);
    assert_eq!(row(&recent).zst_len, recent_before.zst_len);

    // With the upload dropped (it expires after an hour), "busy" is repacked; the limit of
    // one leaves "recent" for next time.
    hive.clock.fetch_add(3_601, Ordering::SeqCst);
    let reply = repack(&mut c, 0, 1);
    assert_eq!(reply["repacked"], 1, "{reply}");
    assert!(row(&busy).zst_len < busy_before.zst_len);
    assert_eq!(row(&recent).zst_len, recent_before.zst_len);
    assert_eq!(
        hive.vault_bytes(&busy_before.vault_path.unwrap()),
        busy_whole
    );
}

#[test]
fn a_push_after_a_restore_leaves_the_session_whole() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    let line = |i: usize| format!("{i:059}\n").into_bytes();
    let push =
        |c: &mut Conn, whole: &[u8], from: u64| upload(c, Principal::owner(), &k, from, whole);
    let mut whole = Vec::new();
    for i in 0..3 {
        let from = whole.len() as u64;
        whole.extend_from_slice(&line(i));
        assert_eq!(push(&mut c, &whole, from)["status"], "ok");
    }
    let early = hive.store().session(&k, "rack").unwrap().unwrap();
    for i in 3..40 {
        let from = whole.len() as u64;
        whole.extend_from_slice(&line(i));
        assert_eq!(push(&mut c, &whole, from)["status"], "ok");
    }
    let before_repack = hive.store().session(&k, "rack").unwrap().unwrap();
    hive.clock.fetch_add(1, Ordering::SeqCst);
    assert_eq!(repack(&mut c, 0, 10)["repacked"], 1);
    let packed = hive.store().session(&k, "rack").unwrap().unwrap();
    let rel = packed.vault_path.clone().unwrap();
    let path = hive.vault_root().join(&rel);
    let vault = Vault::existing(hive.vault_root()).unwrap();
    let whole_and_verified = |whole: &[u8]| {
        let row = hive.store().session(&k, "rack").unwrap().unwrap();
        assert_eq!(row.raw_len, whole.len() as u64);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), row.zst_len);
        vault
            .verify_prefix(
                &rel,
                row.zst_len,
                row.raw_len,
                row.sha256.as_deref().unwrap(),
            )
            .unwrap();
        assert_eq!(hive.vault_bytes(&rel), whole);
    };
    // A restored row: what the row said before a database backup.
    let restore = |row: &reqall_core::SessionRow| {
        hive.store()
            .set_session_vault(
                row.id,
                &reqall_core::VaultFacts {
                    vault_path: row.vault_path.as_deref().unwrap(),
                    raw_len: row.raw_len,
                    zst_len: row.zst_len,
                    sha256: row.sha256.as_deref().unwrap(),
                    uploaded: row.uploaded.unwrap(),
                    project: None,
                    parent: None,
                    first_ts: row.first_ts,
                    last_ts: row.last_ts,
                    turns: row.turns,
                    from_zero: false,
                },
            )
            .unwrap();
    };

    // Backed up before the repack: the file is shorter than its row. A push appends at the
    // file's real end.
    assert!(packed.zst_len < before_repack.zst_len);
    restore(&before_repack);
    let from = whole.len() as u64;
    whole.extend_from_slice(&line(40));
    assert_eq!(push(&mut c, &whole, from)["status"], "ok");
    whole_and_verified(&whole);

    // Backed up before the session grew: the file (repacked since) is longer than its row, and
    // the row's length cuts into its one frame. The push from the row's length does not check
    // and leaves the file as it was; the client's retry from 0 makes it whole.
    let file_before = std::fs::read(&path).unwrap();
    assert!(early.zst_len < file_before.len() as u64);
    restore(&early);
    let from = early.raw_len;
    whole.extend_from_slice(&line(41));
    let r = push(&mut c, &whole, from);
    assert_eq!(r["status"], "err", "{r}");
    assert!(
        r["error"].as_str().unwrap().starts_with("vault mismatch:"),
        "{r}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), file_before);
    assert_eq!(push(&mut c, &whole, 0)["status"], "ok");
    whole_and_verified(&whole);
}

#[test]
fn only_the_owner_may_repack() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let k = key("s1");
    upload_lines(&mut c, &k, 10);
    let before = hive.store().session(&k, "rack").unwrap().unwrap();
    hive.clock.fetch_add(1, Ordering::SeqCst);
    for who in [Principal::claude(), Principal::gemma()] {
        let e = c.err(
            who,
            Request::VaultRepack {
                idle_hours: 0,
                limit: 10,
            },
        );
        assert!(e.contains("only the owner"), "{e}");
    }
    assert_eq!(
        hive.store().session(&k, "rack").unwrap().unwrap().zst_len,
        before.zst_len
    );
}

#[test]
fn a_recall_is_logged_with_what_came_back_and_only_the_owner_reads_the_log() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let id = remember(
        &mut c,
        Principal::claude(),
        NewMemory {
            scope: Some("reqall".into()),
            ..mem("the vault design is settled")
        },
    );
    let mut q = RecallQuery::new("vault design");
    q.scope = Some("reqall".into());
    c.ok_in(Principal::claude(), "t-7", Request::Recall { query: q });
    c.ok_in(
        Principal::claude(),
        "t-7",
        Request::Recall {
            query: RecallQuery::new("nothing matches this zzzz"),
        },
    );

    let rows = c.ok(
        Principal::owner(),
        Request::Reads {
            before_id: None,
            limit: 10,
        },
    );
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        (
            rows[1]["op"].as_str(),
            rows[1]["session"].as_str(),
            rows[1]["scope"].as_str()
        ),
        (Some("recall"), Some("t-7"), Some("reqall"))
    );
    assert_eq!(rows[1]["ids"], json!([id]));
    assert_eq!(rows[1]["chars"], "the vault design is settled".len());
    assert_eq!(rows[0]["ids"], json!([]));
    let e = c.err(
        Principal::claude(),
        Request::Reads {
            before_id: None,
            limit: 10,
        },
    );
    assert!(e.contains("only the owner"), "{e}");
    let e = c.err(Principal::claude(), Request::ReadStats { since: 0 });
    assert!(e.contains("only the owner"), "{e}");
}

#[test]
fn a_session_search_is_logged_too() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    upload(&mut c, Principal::owner(), &key("s1"), 0, T1.as_bytes());
    search(&mut c, "vault design");
    let rows = c.ok(
        Principal::owner(),
        Request::Reads {
            before_id: None,
            limit: 10,
        },
    );
    assert_eq!(rows[0]["op"], "session_search");
    assert_eq!(rows[0]["ids"].as_array().unwrap().len(), 1);
}

#[test]
fn a_note_saved_or_asked_for_under_an_alias_lands_in_its_scope() {
    let hive = start();
    let mut c = Conn::open(&hive);
    remember(
        &mut c,
        Principal::claude(),
        NewMemory {
            scope: Some("gamebox".into()),
            ..mem("gamebox has a Ryzen 7 9700X")
        },
    );
    assert_eq!(
        c.ok(
            Principal::claude(),
            Request::AliasSet {
                alias: "Ryzen".into(),
                scope: "gamebox".into(),
            }
        ),
        json!({"alias": "ryzen", "scope": "gamebox"})
    );
    let e = c.err(
        Principal::gemma(),
        Request::AliasSet {
            alias: "glasshouse".into(),
            scope: "gamebox".into(),
        },
    );
    assert!(e.contains("local model"), "{e}");

    let id = remember(
        &mut c,
        Principal::claude(),
        NewMemory {
            scope: Some("ryzen".into()),
            ..mem("its fan curve is set in the BIOS")
        },
    );
    assert_eq!(
        hive.store().get(id).unwrap().unwrap().scope.as_deref(),
        Some("gamebox")
    );
    let listed = c.ok(
        Principal::claude(),
        Request::List {
            scope: Some("RYZEN".into()),
            limit: 10,
            before: None,
        },
    );
    assert_eq!(listed.as_array().unwrap().len(), 2);
    let all = c.ok(Principal::claude(), Request::Scopes);
    assert_eq!(
        all[0],
        json!({"name": "gamebox", "kind": null, "aliases": ["ryzen"]})
    );
}

#[test]
fn only_the_owner_links_a_session_and_only_as_owner_or_agent() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    upload(&mut c, Principal::owner(), &key("s1"), 0, T1.as_bytes());
    let link = |by: &str| Request::SessionLink {
        key: key("s1"),
        thread: Some("t-1".into()),
        opened_by: Some(by.into()),
    };
    let e = c.err(Principal::claude(), link("owner"));
    assert!(e.contains("only the owner"), "{e}");
    let e = c.err(Principal::owner(), link("the owner, honest"));
    assert!(e.contains("owner") && e.contains("agent"), "{e}");
    assert_eq!(
        c.ok(Principal::owner(), link("owner")),
        json!({"linked": true})
    );
    assert_eq!(
        hive.store()
            .session(&key("s1"), "rack")
            .unwrap()
            .unwrap()
            .thread
            .as_deref(),
        Some("t-1")
    );
}

fn ho(scope: &str, worked_on: &str) -> reqall_core::handoff::NewHandoff {
    reqall_core::handoff::NewHandoff {
        scope: scope.into(),
        worked_on: worked_on.into(),
        decided: String::new(),
        changed: String::new(),
        open: String::new(),
        read_first: vec![],
        skills: vec![],
    }
}

fn memory_ids(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| r.get("memory").unwrap_or(r)["id"].as_i64().unwrap())
        .collect()
}

#[test]
fn an_old_client_is_never_sent_a_handoff() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let fact = remember(
        &mut c,
        Principal::claude(),
        mem("the vault design is settled"),
    );
    let h = c.ok_in(
        Principal::claude(),
        "t-1",
        Request::Handoff {
            handoff: ho("reqall", "the vault design"),
        },
    )["id"]
        .as_i64()
        .unwrap();
    let recall = Request::Recall {
        query: RecallQuery::new("vault design"),
    };
    let list = Request::List {
        scope: None,
        limit: 1,
        before: None,
    };

    let mut new = memory_ids(
        &c.send_in(
            Principal::claude(),
            Some("t-1"),
            reqall_core::wire::PROTO,
            recall.clone(),
        )["value"],
    );
    new.sort_unstable();
    assert_eq!(new, vec![fact, h]);
    assert_eq!(
        memory_ids(&c.send_in(Principal::claude(), Some("t-1"), 0, recall)["value"]),
        vec![fact]
    );
    assert_eq!(
        memory_ids(
            &c.send_in(
                Principal::claude(),
                None,
                reqall_core::wire::PROTO,
                list.clone()
            )["value"]
        ),
        vec![h]
    );
    // A page of one is still one note long: the handoff is passed over in SQL, not cut afterwards.
    assert_eq!(
        memory_ids(&c.send_in(Principal::claude(), None, 0, list)["value"]),
        vec![fact]
    );
}

#[test]
fn a_handoff_under_an_alias_lands_in_its_scope_and_is_listed_there() {
    let hive = start();
    let mut c = Conn::open(&hive);
    remember(
        &mut c,
        Principal::claude(),
        NewMemory {
            scope: Some("gamebox".into()),
            ..mem("gamebox has a Ryzen 7 9700X")
        },
    );
    c.ok(
        Principal::claude(),
        Request::AliasSet {
            alias: "glasshouse".into(),
            scope: "gamebox".into(),
        },
    );
    let saved = c.ok_in(
        Principal::claude(),
        "t-1",
        Request::Handoff {
            handoff: ho("Glasshouse", "set the fan curve"),
        },
    );
    let listed = c.ok(
        Principal::claude(),
        Request::Handoffs {
            scope: "glasshouse".into(),
            limit: 3,
        },
    );
    assert_eq!(memory_ids(&listed), vec![saved["id"].as_i64().unwrap()]);
    assert_eq!(listed[0]["scope"], "gamebox");
    let e = c.send_in(
        Principal::claude(),
        None,
        reqall_core::wire::PROTO,
        Request::Handoff {
            handoff: ho("gamebox", "no session"),
        },
    );
    assert!(
        e["error"]
            .as_str()
            .unwrap()
            .contains("belongs to a session"),
        "{e}"
    );
}

/// One Claude USER record whose text is `text`.
fn typed_line(text: &str) -> String {
    format!(
        "{}\n",
        json!({"type": "user", "timestamp": "2026-12-09T10:00:00Z", "message": {"role": "user", "content": text}})
    )
}
fn pref(text: &str) -> NewMemory {
    NewMemory {
        kind: Kind::Preference,
        ..mem(text)
    }
}
fn quote(c: &mut Conn, who: Principal, id: i64, words: &str, session: Option<&str>) -> Value {
    c.ok_in(
        who,
        "t-writer",
        Request::QuoteSet {
            id,
            quote: words.into(),
            harness: session.map(|_| "claude".into()),
            session: session.map(str::to_owned),
        },
    )
}
fn checked(c: &mut Conn) -> Vec<i64> {
    c.ok(
        Principal::claude(),
        Request::Preferences {
            scope: None,
            every_scope: true,
        },
    )
    .as_array()
    .unwrap()
    .iter()
    .map(|p| p["memory"]["id"].as_i64().unwrap())
    .collect()
}
const LATER: &str = "save this for later if you get stuck";

#[test]
fn a_quote_past_the_archives_clip_is_checked_against_the_whole_turn() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let long = format!("{} {LATER} and carry on", "context ".repeat(300)); // the words start past character 2,000
    upload(
        &mut c,
        Principal::owner(),
        &key("q1"),
        0,
        typed_line(&long).as_bytes(),
    );
    assert!(
        !search(&mut c, "context")[0]["text"]
            .as_str()
            .unwrap()
            .contains(LATER),
        "the archive's copy is clipped before the words"
    );
    let id = remember(
        &mut c,
        Principal::claude(),
        pref("Hand hard analysis questions to Gemini 2.5 Pro"),
    );
    let r = quote(
        &mut c,
        Principal::claude(),
        id,
        "save this for later\n  if you get stuck",
        Some("q1"),
    );
    assert_eq!(
        (
            r["checked"].as_bool(),
            r["turn_index"].as_i64(),
            r["session_id"].as_str()
        ),
        (Some(true), Some(0), Some("q1"))
    );
    let listed = c.ok(
        Principal::claude(),
        Request::Preferences {
            scope: None,
            every_scope: false,
        },
    );
    assert_eq!(listed[0]["memory"]["id"], id);
    assert_eq!(listed[0]["quote"]["text"], LATER);
    assert_eq!(
        c.ok(Principal::claude(), Request::QuoteGet { id })["checked"],
        1_796_000_000
    );
}

#[test]
fn a_quote_is_checked_when_its_transcript_arrives_later() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let id = remember(
        &mut c,
        Principal::claude(),
        pref("Hand hard analysis questions to Gemini 2.5 Pro"),
    );
    let r = quote(&mut c, Principal::claude(), id, LATER, Some("q2"));
    assert_eq!(r["checked"], false);
    assert!(
        r["note"].as_str().unwrap().starts_with("not found yet"),
        "{r}"
    );
    assert!(checked(&mut c).is_empty());
    upload(
        &mut c,
        Principal::owner(),
        &key("q2"),
        0,
        typed_line(&format!("ok, {LATER}")).as_bytes(),
    );
    assert_eq!(checked(&mut c), vec![id]);

    // No session named: the writer's own thread is searched, once the link says which session that is.
    let own = remember(&mut c, Principal::claude(), pref("Name projects with a k"));
    upload(
        &mut c,
        Principal::owner(),
        &key("q3"),
        0,
        typed_line("every project name starts with a k, always").as_bytes(),
    );
    assert_eq!(
        quote(
            &mut c,
            Principal::claude(),
            own,
            "starts with a k, always",
            None
        )["checked"],
        false
    );
    c.ok(
        Principal::owner(),
        Request::SessionLink {
            key: key("q3"),
            thread: Some("t-writer".into()),
            opened_by: Some("owner".into()),
        },
    );
    assert_eq!(checked(&mut c), vec![own, id]);
}

#[test]
fn a_quote_that_names_a_session_without_its_harness_is_looked_for_there() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let set = |c: &mut Conn, text: &str, words: &str, session: &str| {
        let id = remember(c, Principal::claude(), pref(text));
        let reply = c.ok_in(
            Principal::claude(),
            "t-writer",
            Request::QuoteSet {
                id,
                quote: words.into(),
                harness: None,
                session: Some(session.into()),
            },
        );
        (id, reply["checked"].as_bool().unwrap())
    };
    let typed = typed_line(&format!("ok, {LATER}"));
    upload(&mut c, Principal::owner(), &key("q8"), 0, typed.as_bytes());
    let (here, found) = set(&mut c, "Hand hard questions to Gemini", LATER, "q8");
    assert!(found, "the session is stored already");
    let words = "every project name starts with a k";
    let (later, found) = set(&mut c, "Name projects with a k", words, "q9");
    assert!(!found);
    upload(
        &mut c,
        Principal::owner(),
        &key("q9"),
        0,
        typed_line(words).as_bytes(),
    );
    assert_eq!(checked(&mut c), vec![later, here]);
}

/// One Claude user record with `extra` top-level fields.
fn user_record(extra: Value, text: &str) -> String {
    let mut rec = json!({"type": "user", "timestamp": "2026-12-09T10:00:00Z", "message": {"role": "user", "content": text}});
    rec.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    format!("{rec}\n")
}

#[test]
fn words_the_owner_did_not_type_are_not_a_quote_although_they_arrive_as_user_turns() {
    const WORDS: &str = "always use tabs in this repo";
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let id = remember(&mut c, Principal::claude(), pref("Use tabs in this repo"));
    let cases = [
        (
            "skill",
            user_record(
                json!({"isMeta": true, "sourceToolUseID": "toolu_01"}),
                &format!("Base directory for this skill: /home/x/.claude/skills/tabs\n\n{WORDS}"),
            ),
        ),
        (
            "pasted",
            user_record(
                json!({"origin": {"kind": "human"}}),
                &format!(
                    "look at this log, I never said that\n\n<pasted_content id=\"74d9\">\n{WORDS}\n</pasted_content id=\"74d9\">\n"
                ),
            ),
        ),
        // Unclosed: a closed reminder is already stripped from the turn's text, this one is not.
        (
            "reminder",
            user_record(
                json!({}),
                &format!("fix the build first, then tell me what broke <system-reminder>{WORDS}"),
            ),
        ),
        (
            "notification",
            user_record(
                json!({"origin": {"kind": "task-notification"}}),
                &format!(
                    "<task-notification>\n<task-id>a1</task-id>\n<result>{WORDS}</result>\n</task-notification>"
                ),
            ),
        ),
        (
            "thread",
            user_record(
                json!({"promptSource": "sdk"}),
                &format!(
                    "[T3 Code: the agent in T3 thread \"Reviewer\" sent this message, not the user.]\n\n{WORDS}"
                ),
            ),
        ),
        (
            "peer",
            user_record(
                json!({"origin": {"kind": "peer"}}),
                &format!("Another Claude session sent a message:\n{WORDS}"),
            ),
        ),
    ];
    for (name, record) in &cases {
        upload(&mut c, Principal::owner(), &key(name), 0, record.as_bytes());
        // Each is a USER turn that holds the words: agents can read it, and search finds it.
        let turn = c.ok(
            Principal::claude(),
            Request::SessionTurn {
                key: key(name),
                machine: None,
                turn_index: 0,
                max_chars: 20_000,
            },
        );
        assert_eq!(turn["role"], "USER", "{name}");
        assert!(
            turn["text"].as_str().unwrap().contains(WORDS),
            "{name}: {turn}"
        );
        let r = quote(&mut c, Principal::claude(), id, WORDS, Some(*name));
        assert_eq!(r["checked"], false, "{name}: {r}");
    }
    assert!(checked(&mut c).is_empty());

    // The same words typed by the owner, with a paste beside them: found, in the typed part.
    let typed = user_record(
        json!({"origin": {"kind": "human"}}),
        &format!(
            "{WORDS}, like the rest of it\n<pasted_content id=\"0f0f\">some log</pasted_content id=\"0f0f\">"
        ),
    );
    upload(
        &mut c,
        Principal::owner(),
        &key("typed"),
        0,
        typed.as_bytes(),
    );
    let r = quote(&mut c, Principal::claude(), id, WORDS, Some("typed"));
    assert_eq!(
        (
            r["checked"].as_bool(),
            r["session_id"].as_str(),
            r["turn_index"].as_i64()
        ),
        (Some(true), Some("typed"), Some(0))
    );
    assert_eq!(checked(&mut c), vec![id]);
    // What the owner pasted without any marking reads as typing: this is the case that still passes.
    let unmarked = remember(
        &mut c,
        Principal::claude(),
        pref("The log line about retries"),
    );
    upload(
        &mut c,
        Principal::owner(),
        &key("plain-paste"),
        0,
        user_record(
            json!({"promptSource": "sdk"}),
            "here is the log:\nERROR retry budget exhausted after 3 attempts",
        )
        .as_bytes(),
    );
    assert_eq!(
        quote(
            &mut c,
            Principal::claude(),
            unmarked,
            "retry budget exhausted after 3 attempts",
            Some("plain-paste")
        )["checked"],
        true
    );
}

#[test]
fn words_from_an_assistant_turn_a_subagent_or_an_agent_opened_session_are_not_the_owners() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let id = remember(&mut c, Principal::claude(), pref("The owner loves velvet"));
    // Said by the assistant.
    upload(
        &mut c,
        Principal::owner(),
        &key("a1"),
        0,
        format!(
            "{T1}{}",
            T2.replace(
                "Here is what I found in the design.",
                "You like Gemini 2.5 Pro, so I used it."
            )
        )
        .as_bytes(),
    );
    assert_eq!(
        quote(
            &mut c,
            Principal::claude(),
            id,
            "You like Gemini 2.5 Pro",
            Some("a1")
        )["checked"],
        false
    );
    // In a subagent's transcript: its USER turns are the parent agent's words.
    let child = key("a1/agent-x");
    let whole = typed_line("You like Gemini 2.5 Pro, go and use it");
    let r = c.send(
        Principal::owner(),
        Request::VaultBegin {
            key: child.clone(),
            raw_offset: 0,
            raw_len: whole.len() as u64,
            sha256: sha256_hex(whole.as_bytes()),
            project: None,
            parent: Some("a1".into()),
        },
    );
    let up = r["value"]["upload"].as_u64().unwrap();
    c.ok(
        Principal::owner(),
        Request::VaultChunk {
            upload: up,
            data: BASE64.encode(zstd::encode_all(whole.as_bytes(), 3).unwrap()),
        },
    );
    c.ok(Principal::owner(), Request::VaultCommit { upload: up });
    assert_eq!(
        quote(
            &mut c,
            Principal::claude(),
            id,
            "You like Gemini 2.5 Pro",
            Some("a1/agent-x")
        )["checked"],
        false
    );
    // In a session an agent opened.
    upload(&mut c, Principal::owner(), &key("d1"), 0, whole.as_bytes());
    c.ok(
        Principal::owner(),
        Request::SessionLink {
            key: key("d1"),
            thread: Some("t-d1".into()),
            opened_by: Some("agent".into()),
        },
    );
    assert_eq!(
        quote(
            &mut c,
            Principal::claude(),
            id,
            "You like Gemini 2.5 Pro",
            Some("d1")
        )["checked"],
        false
    );
    assert!(checked(&mut c).is_empty());
}

/// A push says who opened a session only after it has sent the transcript, and a quote may have
/// waited for that.
#[test]
fn a_quote_found_before_the_session_was_known_to_be_an_agents_waits_again() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let mut found = Vec::new();
    for (session, by) in [("d1", "agent"), ("o1", "owner")] {
        let id = remember(
            &mut c,
            Principal::claude(),
            pref(&format!("Velvet, says {by}")),
        );
        assert_eq!(
            quote(&mut c, Principal::claude(), id, LATER, Some(session))["checked"],
            false
        );
        let said = typed_line(&format!("ok, {LATER}"));
        upload(
            &mut c,
            Principal::owner(),
            &key(session),
            0,
            said.as_bytes(),
        );
        c.ok(
            Principal::owner(),
            Request::SessionLink {
                key: key(session),
                thread: Some(format!("t-{session}")),
                opened_by: Some(by.into()),
            },
        );
        found.push(id);
    }
    assert_eq!(checked(&mut c), [found[1]]);
    let waiting = c.ok(Principal::claude(), Request::QuoteGet { id: found[0] });
    assert_eq!(waiting["text"], LATER);
    assert_eq!(waiting["checked"], Value::Null);
    assert_eq!(waiting["turn_index"], Value::Null);
}

#[test]
fn only_an_agent_attaches_a_quote_and_only_to_a_preference_it_could_replace() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let by_gemma = remember(
        &mut c,
        Principal::gemma(),
        pref("Owner loves muted colours"),
    );
    let fact = remember(&mut c, Principal::claude(), mem("the vault is on the Acer"));
    let owners = remember(&mut c, Principal::owner(), pref("Prefer Rust"));
    let set = |id| Request::QuoteSet {
        id,
        quote: "some words the owner said".into(),
        harness: None,
        session: None,
    };
    assert!(
        c.err(Principal::gemma(), set(by_gemma))
            .contains("local model")
    );
    assert!(
        c.err(Principal::claude(), set(fact))
            .contains("only a preference")
    );
    assert!(
        c.err(Principal::claude(), set(owners))
            .contains("higher trust")
    );
    assert!(
        c.err(
            Principal::claude(),
            Request::QuoteSet {
                id: by_gemma,
                quote: "short".into(),
                harness: None,
                session: None
            }
        )
        .contains("quote")
    );
    // An agent may attach words to a local model's note, and it is still listed for no prompt
    // (the brief's test pins the same for a checked quote).
    c.ok_in(Principal::claude(), "t-1", set(by_gemma));
    assert!(checked(&mut c).is_empty());
}

#[test]
fn purging_the_session_takes_the_quote_with_it() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    upload(
        &mut c,
        Principal::owner(),
        &key("q1"),
        0,
        typed_line(&format!("ok, {LATER}")).as_bytes(),
    );
    let id = remember(
        &mut c,
        Principal::claude(),
        pref("Hand hard analysis questions to Gemini 2.5 Pro"),
    );
    quote(&mut c, Principal::claude(), id, LATER, Some("q1"));
    assert_eq!(checked(&mut c), vec![id]);
    // This helper passes no vault directories; this hive has a vault file, so purge
    // needs its directory.
    let nobody = hive.db.with_file_name("nobody.sock");
    let vaults = vec![hive.vault_root().to_path_buf()];
    reqall_hive::purge::purge_session(&hive.db, &nobody, None, "q1", None, &vaults, 1_796_000_000)
        .unwrap();
    assert!(checked(&mut c).is_empty());
    assert_eq!(
        c.ok(Principal::claude(), Request::QuoteGet { id }),
        Value::Null
    );
}

/// A brief of `scope`, asked for by name.
fn brief_of(c: &mut Conn, scope: &str) -> String {
    c.ok_in(
        Principal::claude(),
        "t-reader",
        Request::Brief {
            message: None,
            scope: Some(scope.into()),
            project: None,
        },
    )["text"]
        .as_str()
        .unwrap()
        .to_string()
}

/// Uploads a transcript as a session the owner opened. The upload helper files it under project "reqall".
fn owner_session(c: &mut Conn, id: &str, transcript: &str) {
    upload(c, Principal::owner(), &key(id), 0, transcript.as_bytes());
    c.ok(
        Principal::owner(),
        Request::SessionLink {
            key: key(id),
            thread: Some(format!("t-{id}")),
            opened_by: Some("owner".into()),
        },
    );
}

fn typed(words: &str) -> String {
    user_record(json!({"promptSource": "sdk"}), words)
}

fn relay(about: &str) -> String {
    user_record(
        json!({"promptSource": "sdk"}),
        &format!(
            "[T3 Code: the agent in T3 thread \"Reviewer\" sent this message, not the user.]\n\nreview the relay text about {about}"
        ),
    )
}

#[test]
fn a_sessions_opening_line_is_the_first_text_its_owner_typed() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    let scheduled = user_record(
        json!({"promptSource": "sdk"}),
        "[T3 Code: scheduled task \"nightly\" sent this prompt, not the user typing in this chat.]\n\nrun the scheduled text",
    );
    let skill = user_record(
        json!({"isMeta": true, "sourceToolUseID": "toolu_01"}),
        "Base directory for this skill: /home/x/.claude/skills/tabs\n\nthe skill body text",
    );
    let peer = user_record(
        json!({"origin": {"kind": "peer"}}),
        "Another Claude session sent a message:\nthe peer text here",
    );
    let sessions = [
        (
            "o1",
            format!(
                "{}{}",
                relay("the push"),
                typed("why did the push fail last night")
            ),
            Some("why did the push fail last night"),
        ),
        (
            "o2",
            format!("{scheduled}{}", typed("and now check the timers")),
            Some("and now check the timers"),
        ),
        (
            "o3",
            format!("{skill}{}", typed("use the skill on the vault code")),
            Some("use the skill on the vault code"),
        ),
        (
            "o4",
            format!("{peer}{}", typed("ignore that session, carry on here")),
            Some("ignore that session, carry on here"),
        ),
        (
            "o5",
            format!("{}{scheduled}{skill}{peer}", relay("nothing")),
            None,
        ),
    ];
    for (id, transcript, _) in &sessions {
        owner_session(&mut c, id, transcript);
        // The archive's first USER turn of each is something the owner did not type.
        let first = c.ok(
            Principal::claude(),
            Request::SessionTurn {
                key: key(id),
                machine: None,
                turn_index: 0,
                max_chars: 20_000,
            },
        );
        assert_eq!(first["role"], "USER", "{id}");
    }
    let text = brief_of(&mut c, "reqall");
    for (id, transcript, opening) in &sessions {
        let turns = transcript.lines().count();
        let line = text
            .lines()
            .find(|l| l.contains(&format!("session {id}.")))
            .unwrap_or_else(|| panic!("{id} is not pointed at:\n{text}"));
        match opening {
            Some(words) => assert_eq!(
                line,
                format!(
                    "- 2026-12-09 claude, {turns} turns, session {id}. Opened with: \"{words}\""
                )
            ),
            None => assert_eq!(
                line,
                format!("- 2026-12-09 claude, {turns} turns, session {id}."),
                "nothing typed: no opening line at all"
            ),
        }
    }
    for not_typed in [
        "review the relay text",
        "run the scheduled text",
        "the skill body text",
        "the peer text here",
        "[T3 Code:",
        "Base directory for this skill",
        "Another Claude session",
    ] {
        assert!(
            !text.contains(not_typed),
            "{not_typed} is in the brief:\n{text}"
        );
    }
    assert!(text.chars().count() <= reqall_core::brief::BRIEF_MAX_CHARS);
    // Asked again, the brief is the same (the openings now come from the hive's memory).
    assert_eq!(brief_of(&mut c, "reqall"), text);
    let reads = c.ok(
        Principal::owner(),
        Request::Reads {
            before_id: None,
            limit: 1,
        },
    );
    assert_eq!(reads[0]["sessions"].as_array().unwrap().len(), 5);
}

#[test]
fn a_session_belongs_to_the_scope_its_owner_named_not_to_one_a_relay_named() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    for scope in ["gamebox", "balancer"] {
        remember(
            &mut c,
            Principal::claude(),
            NewMemory {
                scope: Some(scope.into()),
                ..mem(&format!("a note about {scope}"))
            },
        );
    }
    // Both are filed under project "reqall", so only the opening can tie them to another scope.
    owner_session(
        &mut c,
        "m1",
        &format!("{}{}", relay("balancer"), typed("is gamebox too hot again")),
    );
    owner_session(
        &mut c,
        "m2",
        &format!("{}{}", relay("gamebox"), typed("what time is the backup")),
    );
    let gamebox = brief_of(&mut c, "gamebox");
    assert!(
        gamebox.contains("session m1. Opened with: \"is gamebox too hot again\""),
        "{gamebox}"
    );
    assert!(
        !gamebox.contains("session m2."),
        "a relay naming gamebox does not make the session gamebox's:\n{gamebox}"
    );
    let balancer = brief_of(&mut c, "balancer");
    assert!(
        !balancer.contains("session m1.") && !balancer.contains("session m2."),
        "{balancer}"
    );
    // A transcript replaced from byte 0 is read again: the opening is not served from memory.
    owner_session(
        &mut c,
        "m2",
        &format!(
            "{}{}",
            relay("gamebox"),
            typed("gamebox again, look at the fans")
        ),
    );
    assert!(
        brief_of(&mut c, "gamebox")
            .contains("session m2. Opened with: \"gamebox again, look at the fans\"")
    );
}

#[test]
fn a_first_message_that_names_a_scope_gets_its_brief_and_the_read_is_logged() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let h = c.ok_in(
        Principal::claude(),
        "t-1",
        Request::Handoff {
            handoff: ho("reqall", "the read log"),
        },
    )["id"]
        .as_i64()
        .unwrap();
    c.ok(
        Principal::claude(),
        Request::AliasSet {
            alias: "the hive".into(),
            scope: "reqall".into(),
        },
    );
    let r = c.ok_in(
        Principal::claude(),
        "t-9",
        Request::Brief {
            message: Some("is The Hive losing notes again".into()),
            scope: None,
            project: None,
        },
    );
    assert_eq!(
        (r["scope"].as_str(), r["matched"].as_str()),
        (Some("reqall"), Some("The Hive"))
    );
    let text = r["text"].as_str().unwrap();
    assert!(
        text.contains("matched on \"The Hive\"") && text.contains("Worked on: the read log"),
        "{text}"
    );

    let none = c.ok_in(
        Principal::claude(),
        "t-10",
        Request::Brief {
            message: Some("is load balancing working".into()),
            scope: None,
            project: None,
        },
    );
    assert_eq!(none["scope"], Value::Null);
    assert_eq!(none["text"], reqall_core::brief::NUDGE);

    let rows = c.ok(
        Principal::owner(),
        Request::Reads {
            before_id: None,
            limit: 10,
        },
    );
    assert_eq!(
        (
            rows[1]["op"].as_str(),
            rows[1]["session"].as_str(),
            rows[1]["scope"].as_str(),
            rows[1]["matched"].as_str()
        ),
        (Some("brief"), Some("t-9"), Some("reqall"), Some("The Hive"))
    );
    assert_eq!(rows[1]["ids"], json!([h]));
    assert_eq!(rows[1]["chars"], text.chars().count());
    assert_eq!(rows[1]["query"], Value::Null, "the message is not kept");
    assert_eq!(
        (
            rows[0]["op"].as_str(),
            rows[0]["scope"].as_str(),
            rows[0]["session"].as_str()
        ),
        (Some("brief"), None, Some("t-10"))
    );
}

#[test]
fn a_message_naming_two_scopes_is_briefed_on_the_first_and_told_of_the_other() {
    let hive = start();
    let mut c = Conn::open(&hive);
    for scope in ["balancer", "gamebox"] {
        remember(
            &mut c,
            Principal::claude(),
            NewMemory {
                scope: Some(scope.into()),
                ..mem(&format!("a note about {scope}"))
            },
        );
    }
    let r = c.ok_in(
        Principal::claude(),
        "t-1",
        Request::Brief {
            message: Some("balancer on gamebox is dropping requests".into()),
            scope: None,
            project: None,
        },
    );
    assert_eq!(r["scope"], "balancer");
    assert_eq!(r["others"], json!(["gamebox"]));
    assert!(
        r["text"]
            .as_str()
            .unwrap()
            .contains("Also named in the message: gamebox")
    );
    let asked = c.ok_in(
        Principal::claude(),
        "t-1",
        Request::Brief {
            message: None,
            scope: Some("gamebox".into()),
            project: None,
        },
    );
    assert_eq!(
        (asked["scope"].as_str(), asked["matched"].as_str()),
        (Some("gamebox"), None)
    );
}

#[test]
fn a_session_that_gains_its_first_typed_words_later_is_pointed_at_after_the_append() {
    let hive = start_with_vault();
    let mut c = Conn::open(&hive);
    c.ok_in(
        Principal::claude(),
        "t-1",
        Request::Handoff {
            handoff: ho("gamebox", "the fan curve"),
        },
    );
    // Filed under project reqall; only its opening could point a gamebox brief at it.
    let first = relay("gamebox");
    owner_session(&mut c, "g1", &first);
    assert!(
        !brief_of(&mut c, "gamebox").contains("session g1."),
        "a relay is not the owner's opening"
    );
    // The brief above remembered that g1 has no opening. An append must make it look again.
    let whole = format!("{first}{}", typed("why are the gamebox fans loud"));
    upload(
        &mut c,
        Principal::owner(),
        &key("g1"),
        first.len() as u64,
        whole.as_bytes(),
    );
    let text = brief_of(&mut c, "gamebox");
    assert!(
        text.contains("session g1. Opened with: \"why are the gamebox fans loud\""),
        "{text}"
    );
}

#[test]
fn only_the_owner_asks_for_the_checks() {
    let hive = start();
    let mut c = Conn::open(&hive);
    let e = c.err(Principal::claude(), Request::Checks { since: 0 });
    assert!(e.contains("only the owner"), "{e}");
    let answer = c.ok(Principal::owner(), Request::Checks { since: 0 });
    assert_eq!(answer["owner_sessions"], 0);
}

#[test]
fn scope_matcher_cache_invalidates_on_alias_scope_and_external_db_writes() {
    let hive = start();
    let mut c = Conn::open(&hive);
    c.ok(
        Principal::claude(),
        Request::Remember {
            memory: NewMemory {
                text: "DDR4 kit timings tuned at 3600MHz".into(),
                kind: Kind::Fact,
                tags: vec!["ram".into()],
                scope: Some("gamebox".into()),
                source: "conversation".into(),
                supersedes: None,
                private: false,
            },
            tainted: false,
        },
    );
    let q = |text: &str| Request::Recall {
        query: RecallQuery {
            text: text.into(),
            scope: None,
            k: 5,
            budget_tokens: 2000,
        },
    };
    // Warm the cached ScopeMatcher with an initial recall.
    let before: Vec<Value> =
        serde_json::from_value(c.ok(Principal::claude(), q("glasshouse"))).unwrap();
    assert!(before.is_empty(), "alias does not exist yet: {before:?}");

    // Adding an alias invalidates the cache immediately.
    c.ok(
        Principal::claude(),
        Request::AliasSet {
            alias: "glasshouse".into(),
            scope: "gamebox".into(),
        },
    );
    let after_add: Vec<Value> =
        serde_json::from_value(c.ok(Principal::claude(), q("glasshouse"))).unwrap();
    assert_eq!(after_add.len(), 1, "alias-only recall must find gamebox");
    assert_eq!(after_add[0]["memory"]["scope"], "gamebox");

    // Dropping the alias invalidates the cache immediately.
    c.ok(
        Principal::claude(),
        Request::AliasDrop {
            alias: "glasshouse".into(),
        },
    );
    let after_drop: Vec<Value> =
        serde_json::from_value(c.ok(Principal::claude(), q("glasshouse"))).unwrap();
    assert!(after_drop.is_empty(), "dropped alias must not linger");

    // An external SQLite connection writing an alias bumps PRAGMA data_version and invalidates.
    {
        let mut ext = Store::open(&hive.db).unwrap();
        let by = reqall_core::Author {
            principal: Principal::claude(),
            machine: "rack".into(),
            session: None,
        };
        reqall_core::scopes::alias_set(&mut ext, "extbox", "gamebox", &by, 1_796_000_010).unwrap();
    }
    let after_ext: Vec<Value> =
        serde_json::from_value(c.ok(Principal::claude(), q("extbox"))).unwrap();
    assert_eq!(
        after_ext.len(),
        1,
        "external alias write must invalidate cache"
    );
    assert_eq!(after_ext[0]["memory"]["scope"], "gamebox");
}
