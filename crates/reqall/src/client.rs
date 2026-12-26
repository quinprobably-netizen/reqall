//! Talking to the hive: over its Unix socket on the hive's own machine, or over
//! `ssh <host> reqall proxy` from anywhere else. One JSON line out, one JSON line back.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqall_core::wire::{Envelope, Request, Response};
use reqall_core::{Memory, Principal, Tokens};
use rustix::io::Errno;
use rustix::net::{RecvFlags, recv};
use serde_json::Value;

use crate::config::{self, Config};
use crate::own_hive;

/// How long to wait for an answer, on the socket and over ssh alike, and for the socket to
/// take a request. Generous: a page read follows redirects.
const READ_TIMEOUT: Duration = Duration::from_secs(120);
/// The longest answer accepted (a full `list` is well under this).
const MAX_REPLY_BYTES: u64 = 16 << 20;
/// How much of ssh's stderr is kept for an error message.
const MAX_STDERR_BYTES: usize = 4096;

/// Where the hive is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transport {
    /// `unix:<path>`: the hive's socket on this machine.
    Unix(PathBuf),
    /// `ssh:<host>`: `ssh <host> reqall proxy`, through the user's ssh config.
    Ssh { host: String },
}

impl Transport {
    pub fn parse(s: &str) -> Result<Transport, String> {
        if let Some(path) = s.strip_prefix("unix:") {
            if path.is_empty() {
                return Err("unix: needs a socket path".into());
            }
            return Ok(Transport::Unix(PathBuf::from(path)));
        }
        if let Some(host) = s.strip_prefix("ssh:") {
            // A host starting with '-' would be read by ssh as an option.
            let plausible = !host.is_empty()
                && !host.starts_with('-')
                && host
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._-@:[]".contains(c));
            if !plausible {
                return Err(format!("{host:?} is not an ssh host name"));
            }
            return Ok(Transport::Ssh {
                host: host.to_string(),
            });
        }
        Err(format!(
            "{s:?} is not a hive address: use unix:<socket path> or ssh:<host>"
        ))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// The hive could not be reached or stopped answering.
    #[error("hive unreachable: {0}")]
    Unreachable(String),
    /// The hive answered with a refusal; the text is for the model or person who asked.
    #[error("{0}")]
    Hive(String),
    /// This machine's reqall config cannot make the call (no token for the principal).
    #[error("reqall config: {0}")]
    Config(String),
}

impl ClientError {
    /// Whether the hive refused what it was asked, so that asking again later is no use. An
    /// answer can also say that the hive was not able to: its disk was full, or the database
    /// locked.
    pub fn is_refusal(&self) -> bool {
        matches!(self, ClientError::Hive(why) if !why.starts_with("store error"))
    }
}

/// Something that answers hive requests: a [`Client`], or a scripted fake in tests.
pub trait Hive {
    fn call(&mut self, req: Request) -> Result<Value, ClientError>;
}

/// Every live memory this connection may see (in `scope`, when given), newest first. The hive
/// answers at most 1000 memories at a time, so this reads page after page until the end.
pub fn list_all(hive: &mut dyn Hive, scope: Option<&str>) -> Result<Vec<Memory>, ClientError> {
    reqall_core::list_all(scope, |request| {
        let value = hive.call(request)?;
        serde_json::from_value(value)
            .map_err(|e| ClientError::Unreachable(format!("unexpected answer to list: {e}")))
    })
}

/// What to say when the tokens file has no token for `principal` (nor for `family`, the
/// principal it could have used instead): which command mints one. `reqall token add` mints
/// on the hive and brings this machine's tokens file up to date, wherever it is run.
pub fn no_token(principal: &Principal, family: Option<&Principal>) -> String {
    let name = principal.name();
    let or_family = match family {
        Some(family) => format!(" or its family {}", family.name()),
        None => String::new(),
    };
    format!(
        "no token for {name}{or_family} in the tokens file: mint one with `reqall token add {name}`"
    )
}

/// A connection to the hive as one principal.
pub struct Client {
    reader: Box<dyn BufRead + Send>,
    writer: Box<dyn Write + Send>,
    /// The ssh process, for the ssh transport.
    child: Option<Child>,
    /// The hive's socket, for the socket transport.
    socket: Option<UnixStream>,
    /// What ssh has said on stderr so far.
    stderr: Arc<Mutex<String>>,
    /// The socket path or `ssh <host>`, for error messages.
    peer: String,
    /// How long one read may wait before the hive counts as hung.
    read_timeout: Duration,
    principal: Principal,
    token: String,
    machine: String,
    session: Option<String>,
    broken: bool,
}

impl Client {
    /// Connects to the hive `cfg` names, as `principal` with its token from `tokens`.
    pub fn connect(
        cfg: &Config,
        tokens: &Tokens,
        principal: Principal,
    ) -> Result<Client, ClientError> {
        let token = match tokens.get(&principal) {
            Some(token) => token.to_string(),
            None if cfg.managed => config::mint(&principal)
                .map_err(|e| ClientError::Config(e.to_string()))?
                .get(&principal)
                .ok_or_else(|| ClientError::Config(no_token(&principal, None)))?
                .to_string(),
            None => return Err(ClientError::Config(no_token(&principal, None))),
        };
        let mut client = match Transport::parse(&cfg.hive).map_err(ClientError::Config)? {
            Transport::Unix(path) => {
                if cfg.managed {
                    own_hive::ensure_running(&path).map_err(ClientError::Unreachable)?;
                }
                Client::over_socket(&path, READ_TIMEOUT)?
            }
            Transport::Ssh { host } => {
                Client::over_command(ssh_command(&host), format!("ssh {host}"), READ_TIMEOUT)?
            }
        };
        client.principal = principal;
        client.token = token;
        client.machine = cfg.machine.clone();
        Ok(client)
    }

    /// Records `session` as the session of every write.
    pub fn with_session(mut self, session: Option<String>) -> Client {
        self.session = session;
        self
    }

    /// Updates the per-request envelope identity on an open connection (the hive authenticates
    /// each request envelope independently, so a mid-thread model switch can reuse the tunnel).
    pub fn set_identity(
        &mut self,
        principal: Principal,
        token: String,
        machine: String,
        session: Option<String>,
    ) {
        self.principal = principal;
        self.token = token;
        self.machine = machine;
        self.session = session;
    }

    /// Whether this connection can take another call: it has not failed, the hive has not
    /// closed it (as one that restarted has), and for ssh the child is still running.
    pub fn is_alive(&mut self) -> bool {
        if self.broken {
            return false;
        }
        if let Some(socket) = &self.socket {
            // Nothing to read is the one good answer: the end, or bytes nobody asked for, is not.
            let flags = RecvFlags::PEEK | RecvFlags::DONTWAIT;
            return matches!(recv(socket, &mut [0u8; 1], flags), Err(Errno::AGAIN));
        }
        if let Some(child) = &mut self.child {
            return matches!(child.try_wait(), Ok(None));
        }
        true
    }

    fn over_socket(path: &Path, read_timeout: Duration) -> Result<Client, ClientError> {
        let unreachable =
            |e: std::io::Error| ClientError::Unreachable(format!("{}: {e}", path.display()));
        let stream = UnixStream::connect(path).map_err(unreachable)?;
        check_peer(&stream, path).map_err(ClientError::Unreachable)?;
        stream
            .set_read_timeout(Some(read_timeout))
            .and_then(|()| stream.set_write_timeout(Some(read_timeout)))
            .map_err(unreachable)?;
        let socket = stream.try_clone().map_err(unreachable)?;
        let reader = BufReader::new(stream.try_clone().map_err(unreachable)?);
        let mut client = Client::new(
            Box::new(reader),
            Box::new(stream),
            None,
            path.display().to_string(),
        );
        client.socket = Some(socket);
        client.read_timeout = read_timeout;
        Ok(client)
    }

    /// Talks to the hive through a command's stdin and stdout (ssh's, outside tests). A pipe has
    /// no read timeout, so a thread reads it and a read gives up after `read_timeout`.
    fn over_command(
        mut cmd: Command,
        peer: String,
        read_timeout: Duration,
    ) -> Result<Client, ClientError> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| ClientError::Unreachable(format!("{peer}: {e}")))?;
        let (Some(stdin), Some(stdout), Some(mut err)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            unreachable!("all three are piped");
        };
        let mut client = Client::new(
            Box::new(BufReader::new(DeadlineReader::spawn(stdout, read_timeout))),
            Box::new(stdin),
            Some(child),
            peer,
        );
        client.read_timeout = read_timeout;
        let said = Arc::clone(&client.stderr);
        std::thread::spawn(move || {
            let mut chunk = [0u8; 512];
            while let Ok(n @ 1..) = err.read(&mut chunk) {
                let mut said = said.lock().unwrap_or_else(|p| p.into_inner());
                if said.len() < MAX_STDERR_BYTES {
                    said.push_str(&String::from_utf8_lossy(&chunk[..n]));
                }
            }
        });
        Ok(client)
    }

    fn new(
        reader: Box<dyn BufRead + Send>,
        writer: Box<dyn Write + Send>,
        child: Option<Child>,
        peer: String,
    ) -> Client {
        Client {
            reader,
            writer,
            child,
            stderr: Arc::new(Mutex::new(String::new())),
            peer,
            socket: None,
            read_timeout: READ_TIMEOUT,
            principal: Principal::owner(),
            token: String::new(),
            machine: String::new(),
            session: None,
            broken: false,
        }
    }

    /// Sends one request and returns the hive's `value`, or its refusal as `ClientError::Hive`.
    /// After an `Unreachable` error the connection is dead; connect again.
    pub fn call(&mut self, request: Request) -> Result<Value, ClientError> {
        if self.broken {
            return Err(ClientError::Unreachable(format!(
                "{}: the connection was lost earlier",
                self.peer
            )));
        }
        let env = Envelope {
            principal: self.principal.clone(),
            token: self.token.clone(),
            machine: self.machine.clone(),
            session: self.session.clone(),
            proto: reqall_core::wire::PROTO,
            request,
        };
        let mut line = serde_json::to_string(&env)
            .map_err(|e| ClientError::Config(format!("cannot encode the request: {e}")))?;
        line.push('\n');
        if let Err(e) = self
            .writer
            .write_all(line.as_bytes())
            .and_then(|()| self.writer.flush())
        {
            return Err(self.failed(&e));
        }
        let mut reply = Vec::new();
        match (&mut self.reader)
            .take(MAX_REPLY_BYTES)
            .read_until(b'\n', &mut reply)
        {
            Ok(0) => return Err(self.lost("the hive closed the connection")),
            Ok(_) if !reply.ends_with(b"\n") => return Err(self.lost("the reply was cut off")),
            Ok(_) => {}
            Err(e) => return Err(self.failed(&e)),
        }
        match serde_json::from_slice::<Response>(&reply) {
            Ok(Response::Ok { value }) => Ok(value),
            Ok(Response::Err { error }) => Err(ClientError::Hive(error)),
            Err(e) => Err(self.lost(&format!("unreadable reply ({e})"))),
        }
    }

    /// Marks the connection dead after a read or a write failed with `e`.
    fn failed(&mut self, e: &io::Error) -> ClientError {
        if !matches!(
            e.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
        ) {
            return self.lost(&e.to_string());
        }
        // A hung hive (or a dead link ssh has not noticed): stop the child so that
        // nothing waits for it, then report it like any other lost connection.
        if let Some(child) = &mut self.child {
            let _ = child.kill();
        }
        self.lost(&format!(
            "no answer from the hive within {:?}",
            self.read_timeout
        ))
    }

    /// Marks the connection dead and describes why, with what ssh said if it said anything.
    fn lost(&mut self, what: &str) -> ClientError {
        self.broken = true;
        if let Some(child) = &mut self.child {
            // Give ssh a moment to exit and finish its error message.
            let deadline = Instant::now() + Duration::from_secs(2);
            while matches!(child.try_wait(), Ok(None)) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let said = self.stderr.lock().unwrap_or_else(|p| p.into_inner());
        let said = said.trim();
        if said.is_empty() {
            ClientError::Unreachable(format!("{}: {what}", self.peer))
        } else {
            ClientError::Unreachable(format!("{}: {what}: {said}", self.peer))
        }
    }
}

impl Hive for Client {
    fn call(&mut self, req: Request) -> Result<Value, ClientError> {
        Client::call(self, req)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// A reader fed by a thread, so that a read from a pipe can give up after a deadline (ssh's
/// stdout has no read timeout). The thread ends when the pipe does.
struct DeadlineReader {
    chunks: Receiver<io::Result<Vec<u8>>>,
    chunk: Vec<u8>,
    taken: usize,
    deadline: Duration,
}

impl DeadlineReader {
    fn spawn(mut pipe: impl Read + Send + 'static, deadline: Duration) -> DeadlineReader {
        // A few chunks of slack, so a runaway writer waits for the reader instead of filling memory.
        let (tx, chunks) = sync_channel(4);
        std::thread::spawn(move || {
            let mut buf = vec![0u8; 64 << 10];
            loop {
                let sent = match pipe.read(&mut buf) {
                    Ok(0) => return,
                    Ok(n) => tx.send(Ok(buf[..n].to_vec())),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                if sent.is_err() {
                    return;
                }
            }
        });
        DeadlineReader {
            chunks,
            chunk: Vec::new(),
            taken: 0,
            deadline,
        }
    }
}

impl Read for DeadlineReader {
    /// Ends (`Ok(0)`) when the pipe does; `TimedOut` when nothing arrives within the deadline.
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.taken == self.chunk.len() {
            match self.chunks.recv_timeout(self.deadline) {
                Ok(Ok(chunk)) => {
                    self.chunk = chunk;
                    self.taken = 0;
                }
                Ok(Err(e)) => return Err(e),
                Err(RecvTimeoutError::Timeout) => return Err(io::ErrorKind::TimedOut.into()),
                Err(RecvTimeoutError::Disconnected) => return Ok(0),
            }
        }
        let n = out.len().min(self.chunk.len() - self.taken);
        out[..n].copy_from_slice(&self.chunk[self.taken..self.taken + n]);
        self.taken += n;
        Ok(n)
    }
}

/// `ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o
/// ServerAliveCountMax=3 <host> reqall proxy`: no tty, no password prompt to hang on, a host
/// that is off fails in seconds, and a link that dies mid-session ends ssh in about 30 s.
pub fn ssh_command(host: &str) -> Command {
    ssh_run(host, &["reqall", "proxy"])
}

/// `ssh`, with the options of [`ssh_command`], running `remote` on `host`. ssh joins the
/// words with spaces and the far shell reads the line, so every word must be plain: a fixed
/// word, or a name already checked (a principal is `[a-z0-9._-]` only).
pub fn ssh_run(host: &str, remote: &[&str]) -> Command {
    let mut cmd = Command::new("ssh");
    cmd.args([
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        host,
    ]);
    cmd.args(remote);
    cmd
}

/// Refuses a socket served by another user: whoever answers would receive our token.
pub(crate) fn check_peer(stream: &UnixStream, path: &Path) -> Result<(), String> {
    let cred = rustix::net::sockopt::socket_peercred(stream)
        .map_err(|e| format!("{}: cannot check who serves it: {e}", path.display()))?;
    let me = rustix::process::getuid();
    if cred.uid != me {
        return Err(format!(
            "{}: served by uid {}, not by this user (uid {})",
            path.display(),
            cred.uid.as_raw(),
            me.as_raw()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqall_core::{Kind, NewMemory, RecallQuery, Store};
    use reqall_hive::principals::Principals;
    use reqall_hive::server::{Server, listen};
    use std::os::unix::fs::OpenOptionsExt;

    fn config(hive: &str) -> Config {
        Config {
            machine: "rack".into(),
            hive: hive.into(),
            managed: false,
            project_roots: Vec::new(),
            index_sessions: false,
            keep_transcripts: false,
        }
    }

    /// A tokens file with every principal, and the hive's view of it.
    fn tokens(dir: &Path) -> Tokens {
        let path = dir.join("tokens.toml");
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .unwrap();
        f.write_all(b"[tokens]\nowner = \"o-tok-123\"\nclaude = \"c-tok-123\"\nllama = \"d-tok-123\"\ngemma = \"gemma-tok-123\"\n")
            .unwrap();
        Tokens::load(&path).unwrap()
    }

    /// An in-process hive on a temp socket; returns the dir (keep it alive) and the socket.
    fn hive() -> (tempfile::TempDir, Tokens, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let tokens = tokens(dir.path());
        let store = Store::open(&dir.path().join("hive.db")).unwrap();
        let server = Arc::new(Server::new(store, Principals::from_tokens(tokens.clone())));
        let socket = dir.path().join("hive.sock");
        let listener = listen(&socket).unwrap();
        std::thread::spawn(move || server.serve(listener));
        (dir, tokens, socket)
    }

    #[test]
    fn unreachable_socket_is_a_clear_error() {
        let dir = tempfile::tempdir().unwrap();
        let tokens = tokens(dir.path());
        let missing = dir.path().join("nobody-home.sock");
        let cfg = config(&format!("unix:{}", missing.display()));
        let Err(e) = Client::connect(&cfg, &tokens, Principal::claude()) else {
            panic!("connected to a missing socket");
        };
        assert!(matches!(e, ClientError::Unreachable(_)), "{e:?}");
        let shown = e.to_string();
        assert!(shown.starts_with("hive unreachable:"), "{shown}");
        assert!(shown.contains(&missing.display().to_string()), "{shown}");
    }

    #[test]
    fn parses_transports() {
        assert_eq!(
            Transport::parse("unix:/run/x.sock"),
            Ok(Transport::Unix("/run/x.sock".into()))
        );
        assert_eq!(
            Transport::parse("ssh:notebook"),
            Ok(Transport::Ssh {
                host: "notebook".into()
            })
        );
        assert_eq!(
            Transport::parse("ssh:kim@notebook.lan"),
            Ok(Transport::Ssh {
                host: "kim@notebook.lan".into()
            })
        );
        for garbage in [
            "",
            "notebook",
            "tcp:1.2.3.4:80",
            "unix:",
            "ssh:",
            "ssh:-oProxyCommand=sh",
            "ssh:-v",
            "ssh:host;rm -rf ~",
            "ssh:two words",
        ] {
            assert!(Transport::parse(garbage).is_err(), "{garbage:?}");
        }
    }

    #[test]
    fn ssh_runs_the_proxy_in_batch_mode_without_a_tty() {
        let cmd = ssh_command("notebook");
        assert_eq!(cmd.get_program(), "ssh");
        let args: Vec<_> = cmd.get_args().collect();
        assert_eq!(
            args,
            [
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=10",
                "-o",
                "ServerAliveCountMax=3",
                "notebook",
                "reqall",
                "proxy"
            ]
        );
    }

    #[test]
    fn a_failed_ssh_is_unreachable_and_says_why() {
        let mut cmd = Command::new("sh");
        cmd.args([
            "-c",
            "echo 'ssh: connect to host notebook port 22: No route to host' >&2; exit 255",
        ]);
        let mut client = Client::over_command(cmd, "ssh notebook".into(), READ_TIMEOUT).unwrap();
        let e = client.call(Request::Ping).unwrap_err();
        assert!(matches!(e, ClientError::Unreachable(_)), "{e:?}");
        let shown = e.to_string();
        assert!(
            shown.starts_with("hive unreachable: ssh notebook:"),
            "{shown}"
        );
        assert!(shown.contains("No route to host"), "{shown}");
        // The connection stays dead.
        assert!(matches!(
            client.call(Request::Ping),
            Err(ClientError::Unreachable(_))
        ));
    }

    #[test]
    fn a_child_that_never_replies_is_unreachable_after_the_deadline() {
        // `exec` so that killing the child kills the sleep, which holds ssh's stdout.
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "exec sleep 30"]);
        let deadline = Duration::from_millis(300);
        let mut client = Client::over_command(cmd, "ssh notebook".into(), deadline).unwrap();
        let started = Instant::now();
        let e = client.call(Request::Ping).unwrap_err();
        let took = started.elapsed();
        assert!(matches!(e, ClientError::Unreachable(_)), "{e:?}");
        let shown = e.to_string();
        assert!(
            shown.starts_with("hive unreachable: ssh notebook:"),
            "{shown}"
        );
        assert!(shown.contains("no answer from the hive within"), "{shown}");
        assert!(took >= deadline, "gave up early: {took:?}");
        assert!(took < Duration::from_secs(5), "did not give up: {took:?}");
        // The hung child is gone and the connection stays dead.
        assert!(matches!(
            client.call(Request::Ping),
            Err(ClientError::Unreachable(_))
        ));
    }

    #[test]
    fn a_hive_that_stops_reading_is_unreachable_after_the_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("hive.sock");
        // Connects, but nothing ever reads: a hive that hangs. The request is far larger than
        // what the socket holds.
        let _hung = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let (tx, rx) = sync_channel(1);
        std::thread::spawn(move || {
            let deadline = Duration::from_millis(300);
            let mut client = Client::over_socket(&socket, deadline).unwrap();
            let query = RecallQuery::new("x".repeat(4 << 20));
            let _ = tx.send(client.call(Request::Recall { query }));
        });
        let answer = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the call never gave up");
        let shown = answer.unwrap_err().to_string();
        assert!(shown.starts_with("hive unreachable:"), "{shown}");
        assert!(shown.contains("no answer from the hive within"), "{shown}");
    }

    #[test]
    fn a_slow_but_answering_child_is_not_cut_off() {
        // Answers after 0.2 s, inside a 3 s deadline; the reply arrives in two pieces.
        let mut cmd = Command::new("sh");
        cmd.args([
            "-c",
            "read line; sleep 0.2; printf '{\"status\":\"ok\",'; sleep 0.2; printf '\"value\":\"pong\"}\\n'",
        ]);
        let mut client =
            Client::over_command(cmd, "ssh notebook".into(), Duration::from_secs(3)).unwrap();
        assert_eq!(client.call(Request::Ping).unwrap(), Value::from("pong"));
    }

    #[test]
    fn a_missing_token_is_a_config_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.toml");
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .unwrap();
        f.write_all(b"[tokens]\nowner = \"o\"\n").unwrap();
        let only_owner = Tokens::load(&path).unwrap();
        let Err(e) = Client::connect(
            &config("unix:/nonexistent.sock"),
            &only_owner,
            Principal::gemma(),
        ) else {
            panic!("connected without a token");
        };
        assert!(matches!(e, ClientError::Config(_)), "{e:?}");
        // It says who has no token and the exact command that mints one.
        assert_eq!(
            e.to_string(),
            "reqall config: no token for gemma in the tokens file: mint one with `reqall token add gemma`"
        );
    }

    #[test]
    fn every_ssh_hop_runs_in_batch_mode_whatever_it_runs_there() {
        let cmd = ssh_run("notebook", &["reqall", "token", "add", "gpt-6.2-luna"]);
        assert_eq!(cmd.get_program(), "ssh");
        let args: Vec<_> = cmd.get_args().collect();
        assert_eq!(
            args,
            [
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=10",
                "-o",
                "ServerAliveCountMax=3",
                "notebook",
                "reqall",
                "token",
                "add",
                "gpt-6.2-luna"
            ]
        );
    }

    #[test]
    fn calls_a_real_hive_over_its_socket() {
        let (_dir, tokens, socket) = hive();
        let cfg = config(&format!("unix:{}", socket.display()));
        let mut client = Client::connect(&cfg, &tokens, Principal::claude())
            .unwrap()
            .with_session(Some("s-1".into()));
        assert_eq!(client.call(Request::Ping).unwrap(), Value::from("pong"));

        let memory = NewMemory {
            text: "The hive runs on the harbor conveyor".into(),
            kind: Kind::Fact,
            tags: vec![],
            scope: None,
            source: "conversation".into(),
            supersedes: None,
            private: false,
        };
        let saved = client
            .call(Request::Remember {
                memory: memory.clone(),
                tainted: false,
            })
            .unwrap();
        let id = saved["id"].as_i64().unwrap();

        // Through the trait, as the harness and the MCP server use it.
        let hive: &mut dyn Hive = &mut client;
        let found = hive
            .call(Request::Recall {
                query: RecallQuery::new("harbor conveyor"),
            })
            .unwrap();
        assert_eq!(found[0]["memory"]["id"], id);
        assert_eq!(found[0]["memory"]["author"]["machine"], "rack");
        assert_eq!(found[0]["memory"]["author"]["session"], "s-1");

        // A refusal is a Hive error, and the connection carries on.
        let secret = NewMemory {
            text: "the key is sk-ant-api03-AAAAbbbbCCCCddddEEEEffffGGGG".into(),
            ..memory
        };
        let e = client
            .call(Request::Remember {
                memory: secret,
                tainted: false,
            })
            .unwrap_err();
        assert!(
            matches!(e, ClientError::Hive(ref m) if m.contains("secret")),
            "{e:?}"
        );
        assert_eq!(client.call(Request::Ping).unwrap(), Value::from("pong"));
    }
}
