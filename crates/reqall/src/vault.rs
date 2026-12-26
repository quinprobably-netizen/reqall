//! `reqall vault push`: sends each agent transcript's new bytes to the hive's vault. Also
//! `reqall vault cat` (one transcript back out, from the hive's machine) and `reqall vault
//! repack`.
//!
//! A transcript only grows while its agent runs, so a push sends what the hive does not hold
//! yet: the bytes past the length on the hive's row, as one zstd frame cut into chunks, with
//! the SHA-256 of the whole file for the hive to check. A file that shrank, was rewritten at
//! the same length, or whose start no longer matches the vault's copy, is sent again from byte
//! 0 and replaces that copy.

use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqall_core::wire::{
    MAX_VAULT_CHUNK_BYTES, Request, VaultBeginReply, VaultCommitReply, VaultRepackReply,
    sessions_all,
};
use reqall_core::{Principal, SessionKey, SessionRow};
use sha2::{Digest, Sha256};

use crate::cli::{self, EXIT_REFUSED, EXIT_UNREACHABLE};
use crate::client::{self, Client, ClientError, Hive, Transport};
use crate::config;
use crate::project::Projects;
use crate::transcripts::{TranscriptFile, discover_transcripts, project_hint};

/// The zstd level of an upload: the hive's own (`reqall_hive::vault::ZSTD_LEVEL`), so that a
/// file the hive never repacks is as small as one it does.
pub(crate) const ZSTD_LEVEL: i32 = 19;
/// The default of `--max-mib`.
pub const DEFAULT_MAX_MIB: u64 = 256;
/// What the hive's refusal of a commit starts with when the file it would make does not match
/// the hash: the vault's copy is not a prefix of this file any more.
const MISMATCH: &str = "vault mismatch:";

pub struct PushOptions {
    /// No cap on the bytes sent in one run.
    pub all: bool,
    /// Stop starting new files once this many uncompressed MiB were sent (default 256).
    pub max_mib: u64,
}

/// `reqall vault push`. Exit 0: done; 1: at least one file failed; 2: the hive is unreachable.
pub fn push(opts: PushOptions) -> ExitCode {
    let (home, machine, mut client) = match open("reqall vault push") {
        Ok(opened) => opened,
        Err(code) => return ExitCode::from(code),
    };
    let _alone = match alone() {
        Ok(held) => held,
        Err(e) => {
            cli::put_stderr(&format!("reqall vault push: {e}\n"));
            return ExitCode::from(EXIT_UNREACHABLE);
        }
    };
    let (code, tally) = push_with(&mut client, &projects(&home), &machine, &opts);
    cli::put_stdout(&format!("{}\n", tally.line()));
    ExitCode::from(code)
}

/// Waits until no other push of this machine runs. Two at once would end each other's uploads:
/// a session has one at a time.
fn alone() -> Result<std::fs::File, String> {
    let state = config::state_dir().ok_or("HOME is not set")?;
    crate::index::lock_state_file(&state.join("vault_push"))
}

/// A push from reqall's own hive, which says only what went wrong.
pub(crate) fn push_quietly() {
    let opts = PushOptions {
        all: false,
        max_mib: DEFAULT_MAX_MIB,
    };
    if let Ok((home, machine, mut client)) = open("reqall vault push")
        && let Ok(_alone) = alone()
    {
        push_with(&mut client, &projects(&home), &machine, &opts);
    }
}

fn projects(home: &Path) -> Projects {
    match config::load() {
        Ok((cfg, _)) => cfg.projects(home),
        Err(_) => Projects::new(home, &[]),
    }
}

/// What a vault command starts from: the home directory, the name this machine authenticates
/// as, and a connection to the hive as the owner. On failure says why on stderr, after `what`,
/// and answers the exit status (2).
pub(crate) fn open(what: &str) -> Result<(PathBuf, String, Client), u8> {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        cli::put_stderr(&format!("{what}: HOME is not set\n"));
        return Err(EXIT_UNREACHABLE);
    };
    let (cfg, tokens) = match config::load() {
        Ok(pair) => pair,
        Err(e) => {
            cli::put_stderr(&format!("reqall config: {e}\n"));
            return Err(EXIT_UNREACHABLE);
        }
    };
    match Client::connect(&cfg, &tokens, Principal::owner()) {
        Ok(client) => Ok((home, cfg.machine, client)),
        Err(e) => {
            cli::put_stderr(&format!("{what}: {e}\n"));
            Err(EXIT_UNREACHABLE)
        }
    }
}

/// Every session row the hive holds, of one machine or (with `None`) of all of them.
pub(crate) fn session_rows(
    hive: &mut dyn Hive,
    machine: Option<&str>,
) -> Result<Vec<SessionRow>, ClientError> {
    sessions_all(machine, |req| cli::decode("sessions_list", hive.call(req)?))
}

/// What one run did.
#[derive(Debug, Default)]
struct Tally {
    sent_files: u64,
    sent_bytes: u64,
    whole: u64,
    failed: u64,
}

impl Tally {
    fn line(&self) -> String {
        format!(
            "vault: sent {} files, {:.1} MiB; {} already whole; {} failed",
            self.sent_files,
            self.sent_bytes as f64 / (1u64 << 20) as f64,
            self.whole,
            self.failed
        )
    }
}

/// One push run against `hive`, for the transcripts under `home`, filed under `machine` (the
/// name this machine authenticates as). Answers the exit status and what was done; a file that
/// failed is reported on stderr as it fails.
fn push_with(
    hive: &mut dyn Hive,
    projects: &Projects,
    machine: &str,
    opts: &PushOptions,
) -> (u8, Tally) {
    let home = projects.home();
    let mut tally = Tally::default();
    let rows = match session_rows(hive, Some(machine)) {
        Ok(rows) => rows,
        Err(e) => {
            cli::put_stderr(&format!("reqall vault push: {e}\n"));
            return (cli::exit_code(&e), tally);
        }
    };
    let rows: HashMap<(String, String), SessionRow> = rows
        .into_iter()
        .map(|r| ((r.harness.clone(), r.session_id.clone()), r))
        .collect();
    // What T3 knows of each harness session it drives, loaded once for the run: an empty
    // map (no T3 here) links nothing.
    let t3_sessions = crate::opener::t3_sessions(&home.join(".t3/userdata/statev2.sqlite"));

    let mut files = discover_transcripts(home);
    files.sort_by(|a, b| {
        b.mtime_secs
            .cmp(&a.mtime_secs)
            .then_with(|| b.size.cmp(&a.size))
            .then_with(|| a.path.cmp(&b.path))
    });
    let cap = (!opts.all).then(|| opts.max_mib.saturating_mul(1 << 20));
    // Each session's transcript: the file written last, when a project folder that was copied
    // left it several.
    let mut newest: HashMap<(String, String), &TranscriptFile> = HashMap::new();
    for tf in &files {
        let key = (tf.harness.name().to_string(), tf.session_id.clone());
        let row = rows.get(&key);
        let newest = *newest.entry(key).or_insert(tf);
        let mut step = step(tf.size, row);
        if step == Step::Skip
            && let Some(row) = row
        {
            match rewritten(tf, row, opts.all) {
                Ok(true) => step = Step::Send { raw_offset: 0 },
                Ok(false) => {}
                Err(e) => {
                    tally.failed += 1;
                    cli::put_stderr(&format!("reqall vault push: {}: {e}\n", tf.path.display()));
                    continue;
                }
            }
        }
        let Step::Send { raw_offset } = step else {
            tally.whole += 1;
            link_session(hive, tf, row, &t3_sessions);
            continue;
        };
        if newest.path != tf.path {
            // The same file by way of a link needs no word.
            if (newest.mtime_secs, newest.size) != (tf.mtime_secs, tf.size) {
                cli::put_stderr(&format!(
                    "reqall vault push: {}: not sent: {} is a newer transcript of the same session\n",
                    tf.path.display(),
                    newest.path.display()
                ));
            }
            continue;
        }
        if cap.is_some_and(|cap| tally.sent_bytes >= cap) {
            // Left for the next run.
            continue;
        }
        let project = project_hint(tf, projects);
        match send(hive, tf, raw_offset, project.as_deref()) {
            Ok(0) => {
                tally.whole += 1;
                link_session(hive, tf, row, &t3_sessions);
            }
            Ok(n) => {
                tally.sent_files += 1;
                tally.sent_bytes += n;
                link_session(hive, tf, row, &t3_sessions);
            }
            Err(PushError::File(why)) => {
                tally.failed += 1;
                cli::put_stderr(&format!(
                    "reqall vault push: {}: {why}\n",
                    tf.path.display()
                ));
            }
            Err(PushError::Hive(e)) => {
                cli::put_stderr(&format!("reqall vault push: {e}\n"));
                return (EXIT_UNREACHABLE, tally);
            }
        }
    }
    let code = if tally.failed > 0 { EXIT_REFUSED } else { 0 };
    (code, tally)
}

/// The id at the end of a Codex transcript's name.
fn codex_id(tf: &TranscriptFile) -> Option<&str> {
    let name = tf.session_id.strip_prefix("rollout-")?;
    let id = name.get(name.len().checked_sub(36)?..)?;
    let is_uuid = id.bytes().enumerate().all(|(at, b)| match at {
        8 | 13 | 18 | 23 => b == b'-',
        _ => b.is_ascii_hexdigit(),
    });
    (tf.harness == reqall_core::transcript::Harness::Codex && is_uuid).then_some(id)
}

/// Tells the hive which T3 thread drives this transcript and who opened it, when T3 knows
/// and the row from the run's listing is missing or lacks `thread` or `opened_by`. For a Codex
/// session outside T3, the thread is Codex's own id: that is what its commands go by, while the
/// transcript is named `rollout-<time>-<id>`. The thread id is cut as the hive's session strings
/// are. A refusal is printed and does not fail the run.
fn link_session(
    hive: &mut dyn Hive,
    tf: &TranscriptFile,
    row: Option<&SessionRow>,
    t3_sessions: &HashMap<String, crate::opener::ThreadFacts>,
) {
    let (thread, opened_by) = match crate::opener::t3_facts_for(t3_sessions, &tf.session_id) {
        Some(facts) => (facts.thread_id.as_str(), crate::opener::opened_by(facts)),
        None => match codex_id(tf) {
            Some(id) => (id, None),
            None => return,
        },
    };
    let known =
        |r: &SessionRow| r.thread.is_some() && (r.opened_by.is_some() || opened_by.is_none());
    if row.is_some_and(known) {
        return;
    }
    let request = Request::SessionLink {
        key: SessionKey {
            harness: tf.harness.name().to_string(),
            session_id: tf.session_id.clone(),
        },
        thread: Some(reqall_core::sessions::fit_session(thread)),
        opened_by: opened_by.map(str::to_owned),
    };
    if let Err(e) = hive.call(request) {
        cli::put_stderr(&format!("reqall vault push: {}: {e}\n", tf.path.display()));
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Skip,
    Send { raw_offset: u64 },
}

/// What to do with one local transcript given the hive's row for it.
pub(crate) fn step(local_size: u64, row: Option<&SessionRow>) -> Step {
    match row {
        None => Step::Send { raw_offset: 0 },
        Some(row) if row.purged => Step::Skip,
        Some(row) if row.raw_len == 0 => Step::Send { raw_offset: 0 },
        Some(row) if local_size == row.raw_len => Step::Skip,
        Some(row) if local_size > row.raw_len => Step::Send {
            raw_offset: row.raw_len,
        },
        Some(_) => Step::Send { raw_offset: 0 },
    }
}

/// Whether a transcript as long as the vault's copy is another text: a secret masked in place,
/// say. Unless `all` are to be read, only one written since its upload is.
fn rewritten(tf: &TranscriptFile, row: &SessionRow, all: bool) -> io::Result<bool> {
    let changed = row
        .uploaded
        .is_some_and(|uploaded| i64::try_from(tf.mtime_secs).is_ok_and(|at| at >= uploaded));
    match &row.sha256 {
        Some(held) if !row.purged && (all || changed) => Ok(sha256_at(&tf.path, tf.size)? != *held),
        _ => Ok(false),
    }
}

#[derive(Debug)]
pub(crate) enum PushError {
    /// The hive could not be reached or dropped the connection: the run stops (exit 2).
    Hive(ClientError),
    /// This file could not be read or was refused: the run goes on (exit 1 at the end).
    File(String),
}

impl From<ClientError> for PushError {
    /// A refusal is about this file; anything else is about the hive.
    fn from(e: ClientError) -> PushError {
        match e {
            ClientError::Hive(why) => PushError::File(why),
            other => PushError::Hive(other),
        }
    }
}

/// Sends one transcript. Answers the uncompressed bytes sent.
///
/// The file's length `L` is taken once, when it is opened: the upload holds bytes `[0, L)`
/// whatever the agent appends meanwhile, and the next run sends the rest. That run cannot tell
/// that a file still `L` long was rewritten meanwhile, since the hive dates its copy at the
/// commit (see [`rewritten`]): such a file is sent again here.
pub(crate) fn send(
    hive: &mut dyn Hive,
    tf: &TranscriptFile,
    raw_offset: u64,
    project: Option<&str>,
) -> Result<u64, PushError> {
    let read_error = |e: io::Error| PushError::File(format!("cannot read it: {e}"));
    let mut file = File::open(&tf.path).map_err(read_error)?;
    let opened = file.metadata().map_err(read_error)?;
    let len = opened.len();
    let sha256 = sha256_prefix(&mut file, len).map_err(read_error)?;
    let key = SessionKey {
        harness: tf.harness.name().to_string(),
        session_id: tf.session_id.clone(),
    };
    let parent = tf.session_id.split_once('/').map(|(p, _)| p.to_string());

    // A file shorter than the offset was rewritten: it replaces the vault's copy.
    let mut offset = if raw_offset > len { 0 } else { raw_offset };
    let (mut corrected, mut replaced) = (false, false);
    loop {
        if offset == len {
            // Nothing past what the hive holds (or an empty file, which is not kept).
            return Ok(0);
        }
        let begin = Request::VaultBegin {
            key: key.clone(),
            raw_offset: offset,
            raw_len: len,
            sha256: sha256.clone(),
            project: project.map(str::to_string),
            parent: parent.clone(),
        };
        let upload = match cli::decode("vault_begin", hive.call(begin)?)? {
            VaultBeginReply::Go { upload } => upload,
            VaultBeginReply::Purged => return Ok(0),
            VaultBeginReply::Have { raw_len } if !corrected => {
                corrected = true;
                offset = if raw_len <= len { raw_len } else { 0 };
                continue;
            }
            VaultBeginReply::Have { raw_len } => {
                return Err(PushError::File(format!(
                    "the hive keeps answering that it holds {raw_len} bytes"
                )));
            }
        };
        let from = offset;
        send_chunks(hive, upload, &mut file, from, len)?;
        match hive.call(Request::VaultCommit { upload }) {
            Ok(reply) => {
                cli::decode::<VaultCommitReply>("vault_commit", reply)?;
                let version = |m: &Metadata| (m.len(), m.ino(), m.ctime(), m.ctime_nsec());
                let touched = std::fs::metadata(&tf.path)
                    .is_ok_and(|now| now.len() == len && version(&now) != version(&opened));
                let sent = len - from;
                if touched && sha256_at(&tf.path, len).is_ok_and(|now| now != sha256) {
                    return Ok(sent + send(hive, tf, 0, project)?);
                }
                return Ok(sent);
            }
            Err(ClientError::Hive(why)) if why.starts_with(MISMATCH) && !replaced => {
                replaced = true;
                offset = 0;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// The SHA-256 of the first `len` bytes of the file at `path`, as it is now.
fn sha256_at(path: &Path, len: u64) -> io::Result<String> {
    sha256_prefix(&mut File::open(path)?, len)
}

/// The SHA-256 of the first `len` bytes of `file`, as lowercase hex, read in pieces.
fn sha256_prefix(file: &mut File, len: u64) -> io::Result<String> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 << 10];
    let mut left = len;
    while left > 0 {
        let want = buf.len().min(usize::try_from(left).unwrap_or(usize::MAX));
        let n = file.read(&mut buf[..want])?;
        if n == 0 {
            return Err(shrank(len));
        }
        hasher.update(&buf[..n]);
        left -= n as u64;
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn shrank(len: u64) -> io::Error {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        format!("it got shorter than {len} bytes while being read"),
    )
}

/// Compresses bytes `[from, len)` of `file` as one zstd frame and sends it as chunks of at
/// most `MAX_VAULT_CHUNK_BYTES`. Never holds more than one chunk.
fn send_chunks(
    hive: &mut dyn Hive,
    upload: u64,
    file: &mut File,
    from: u64,
    len: u64,
) -> Result<(), PushError> {
    use std::io::{Seek, SeekFrom};
    let read_error = |e: io::Error| PushError::File(format!("cannot read it: {e}"));
    file.seek(SeekFrom::Start(from)).map_err(read_error)?;
    let mut raw = Counted {
        inner: file.by_ref().take(len - from),
        read: 0,
    };
    let mut zst = zstd::stream::read::Encoder::new(&mut raw, ZSTD_LEVEL).map_err(read_error)?;
    let mut chunk = vec![0u8; MAX_VAULT_CHUNK_BYTES];
    loop {
        let filled = fill(&mut zst, &mut chunk).map_err(read_error)?;
        if filled == 0 {
            break;
        }
        let data = BASE64.encode(&chunk[..filled]);
        hive.call(Request::VaultChunk { upload, data })?;
        if filled < chunk.len() {
            break;
        }
    }
    drop(zst);
    if raw.read != len - from {
        return Err(read_error(shrank(len)));
    }
    Ok(())
}

/// Reads into `buf` until it is full or the reader ends; answers how much was read.
fn fill(reader: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// A reader that counts the bytes read through it.
struct Counted<R> {
    inner: R,
    read: u64,
}

impl<R: Read> Read for Counted<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read += n as u64;
        Ok(n)
    }
}

/// What `reqall vault cat` says inside an agent's session.
pub(crate) const CAT_REFUSED: &str =
    "the vault holds unfiltered transcripts: reqall vault cat is for the owner";
/// Where the hive keeps its database and vault, under its user's home directory (ssh starts
/// there) or, for a hive on this machine, `reqall/hive.db` under this user's state directory.
pub(crate) const HIVE_DB: &str = ".local/state/reqall/hive.db";
pub(crate) const HIVE_VAULT: &str = ".local/state/reqall/vault";

/// `reqall vault cat`: runs `reqall hive vault cat` on the hive's machine, its stdout this
/// process's stdout, so the transcript streams through and is never held here. Exit 0: the
/// whole transcript was written and matched its record; 1: refused, unknown, or not matching;
/// 2: the hive's machine could not be reached.
pub fn cat(machine: Option<&str>, harness: &str, session: &str) -> ExitCode {
    let env = |key: &str| std::env::var(key).ok();
    let what = "reqall vault cat";
    let (mut cmd, peer) = match cat_command_here(&env, machine, harness, session) {
        Ok(found) => found,
        Err((code, why)) => {
            cli::put_stderr(&format!("{what}: {why}\n"));
            return ExitCode::from(code);
        }
    };
    match cmd.stdin(std::process::Stdio::null()).status() {
        Ok(status) if status.success() => ExitCode::SUCCESS,
        // ssh itself exits 255 when it cannot connect; anything else is reqall hive's status,
        // and reqall hive has said why on stderr.
        Ok(status) if peer.is_some() && status.code() == Some(255) => {
            ExitCode::from(EXIT_UNREACHABLE)
        }
        Ok(status) if status.code().is_some() => ExitCode::from(EXIT_REFUSED),
        Ok(status) => {
            cli::put_stderr(&format!("{what}: reqall hive ended with {status}\n"));
            ExitCode::from(EXIT_UNREACHABLE)
        }
        Err(e) => {
            let on = peer.map_or_else(|| "reqall hive".to_string(), |host| format!("ssh {host}"));
            cli::put_stderr(&format!("{what}: cannot run {on}: {e}\n"));
            ExitCode::from(EXIT_UNREACHABLE)
        }
    }
}

/// One session's whole transcript, unfiltered, as `reqall vault cat` would print it.
/// Refused inside an agent's session. The bytes are held here only for the caller (the
/// owner's viewer, on this machine); nothing is sent anywhere.
pub fn read_whole(machine: Option<&str>, harness: &str, session: &str) -> Result<Vec<u8>, String> {
    let env = |key: &str| std::env::var(key).ok();
    let (mut cmd, peer) =
        cat_command_here(&env, machine, harness, session).map_err(|(_, why)| why)?;
    let output = cmd
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| {
            let on = peer.map_or_else(|| "reqall hive".to_string(), |host| format!("ssh {host}"));
            format!("cannot run {on}: {e}")
        })?;
    if output.status.success() {
        return Ok(output.stdout);
    }
    let why = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if why.is_empty() {
        Err(format!("reading the transcript failed ({})", output.status))
    } else {
        Err(why)
    }
}

/// The command `cat` runs, and the ssh host it runs on (None for this machine). Refused inside
/// an agent's session before anything else is looked at.
fn cat_command_here(
    env: &dyn Fn(&str) -> Option<String>,
    machine: Option<&str>,
    harness: &str,
    session: &str,
) -> Result<(Command, Option<String>), (u8, String)> {
    if cli::in_agent_session(env) {
        return Err((EXIT_REFUSED, CAT_REFUSED.to_string()));
    }
    let cfg = config::config_dir()
        .and_then(|dir| config::load_config_from(&dir))
        .map_err(|e| (EXIT_UNREACHABLE, format!("reqall config: {e}")))?;
    let transport = Transport::parse(&cfg.hive).map_err(|e| (EXIT_UNREACHABLE, e))?;
    let local = match &transport {
        Transport::Unix(_) => Some(LocalHive {
            bin: local_hive_bin(),
            state: state_dir(env).ok_or((EXIT_UNREACHABLE, "HOME is not set".to_string()))?,
        }),
        Transport::Ssh { .. } => None,
    };
    let host = match &transport {
        Transport::Ssh { host } => Some(host.clone()),
        Transport::Unix(_) => None,
    };
    let cmd = cat_command(&transport, local.as_ref(), machine, harness, session)
        .map_err(|e| (EXIT_REFUSED, e))?;
    Ok((cmd, host))
}

/// This binary and the state directory of a hive on this machine.
pub(crate) struct LocalHive {
    pub bin: PathBuf,
    /// `$XDG_STATE_HOME/reqall` or `~/.local/state/reqall`.
    pub state: PathBuf,
}

/// This binary, else `reqall` from PATH.
fn local_hive_bin() -> PathBuf {
    std::env::current_exe().unwrap_or_else(|_| PathBuf::from("reqall"))
}

/// This user's reqall state directory.
fn state_dir(env: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(state) = env("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(state).join("reqall"));
    }
    Some(PathBuf::from(env("HOME").filter(|v| !v.is_empty())?).join(".local/state/reqall"))
}

/// A word the far shell reads as itself: `ssh_run` joins words with spaces for a shell.
fn plain_word(word: &str) -> bool {
    !word.is_empty()
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._-:@+=,/".contains(c))
}

/// `reqall hive vault cat --db <db> --vault <vault> [--machine=M] -- <harness> <session>`: on
/// the hive's machine over ssh, with paths under its home; or `local`'s binary and paths. Over
/// ssh every word must be plain (see `plain_word`), or it is refused.
pub(crate) fn cat_command(
    transport: &Transport,
    local: Option<&LocalHive>,
    machine: Option<&str>,
    harness: &str,
    session: &str,
) -> Result<Command, String> {
    let machine_arg = machine.map(|m| format!("--machine={m}"));
    match transport {
        Transport::Ssh { host } => {
            let mut words = vec![
                "reqall", "hive", "vault", "cat", "--db", HIVE_DB, "--vault", HIVE_VAULT,
            ];
            words.extend(machine_arg.as_deref());
            words.extend(["--", harness, session]);
            if let Some(odd) = words.iter().find(|w| !plain_word(w)) {
                return Err(format!(
                    "{odd:?} cannot be passed safely over ssh (only letters, digits and ._-:@+=,/): run reqall hive vault cat on {host} itself"
                ));
            }
            Ok(client::ssh_run(host, &words))
        }
        Transport::Unix(_) => {
            let local = local.ok_or("no hive on this machine")?;
            let mut cmd = Command::new(&local.bin);
            cmd.args(["hive", "vault", "cat", "--db"])
                .arg(local.state.join("hive.db"))
                .arg("--vault")
                .arg(local.state.join("vault"));
            cmd.args(machine_arg);
            cmd.args(["--", harness, session]);
            Ok(cmd)
        }
    }
}

/// `reqall vault repack`: asks the hive, as the owner, to repack idle sessions' vault files.
pub fn repack(idle_hours: u64, limit: usize) -> ExitCode {
    let (_home, _machine, mut client) = match open("reqall vault repack") {
        Ok(opened) => opened,
        Err(code) => return ExitCode::from(code),
    };
    match repack_with(&mut client, idle_hours, limit) {
        Ok(line) => {
            cli::put_stdout(&format!("{line}\n"));
            ExitCode::SUCCESS
        }
        Err(e) => {
            cli::put_stderr(&format!("reqall vault repack: {e}\n"));
            ExitCode::from(cli::exit_code(&e))
        }
    }
}

/// Sends one `VaultRepack` and says what it did: `repacked N files, saved M MiB`.
fn repack_with(hive: &mut dyn Hive, idle_hours: u64, limit: usize) -> Result<String, ClientError> {
    let reply: VaultRepackReply = cli::decode(
        "vault_repack",
        hive.call(Request::VaultRepack { idle_hours, limit })?,
    )?;
    Ok(format!(
        "repacked {} files, saved {:.1} MiB",
        reply.repacked,
        reply.saved_bytes as f64 / (1u64 << 20) as f64
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use std::io::Write as _;
    use std::os::unix::fs::PermissionsExt as _;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use reqall_core::transcript::Harness;
    use reqall_core::wire::{Envelope, Request, Response};
    use reqall_core::{Principal, SessionRow, Store, Tokens};
    use reqall_hive::principals::Principals;
    use reqall_hive::server::Server;
    use reqall_hive::vault::{Vault, sha256_hex};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use crate::client::{ClientError, Hive};
    use crate::transcripts::TranscriptFile;

    const TOKENS: &str = "[tokens]\nowner = \"o-tok-123\"\n";
    const MACHINE: &str = "desk";

    /// One Claude record per line.
    fn record(role: &str, text: &str) -> String {
        format!(
            "{}\n",
            json!({"type": role, "message": {"role": role, "content": text}})
        )
    }

    fn t1() -> Vec<u8> {
        (record("user", "how do I keep the fan below sixty percent?")
            + &record("assistant", "set the curve in the BIOS"))
            .into_bytes()
    }

    fn t2() -> Vec<u8> {
        (record("user", "and on the Acer?") + &record("assistant", "the same, under Thermal"))
            .into_bytes()
    }

    fn cat(a: &[u8], b: &[u8]) -> Vec<u8> {
        [a, b].concat()
    }

    fn row(raw_len: u64, purged: bool) -> SessionRow {
        SessionRow {
            id: 1,
            harness: "claude".into(),
            session_id: "s1".into(),
            machine: MACHINE.into(),
            project: None,
            parent: None,
            first_ts: None,
            last_ts: None,
            turns: 0,
            vault_path: None,
            raw_len,
            zst_len: 0,
            sha256: None,
            uploaded: None,
            purged,
            handoff: None,
            repacked_raw_len: 0,
            file_changed: None,
            thread: None,
            opened_by: None,
        }
    }

    /// An in-process hive with a vault, and a directory for transcripts.
    struct Rig {
        dir: TempDir,
        server: Arc<Server>,
    }

    fn rig() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(&dir.path().join("hive.db")).unwrap();
        let principals = Principals::from_tokens(Tokens::parse(TOKENS).unwrap());
        let vault = Vault::open(&dir.path().join("vault")).unwrap();
        let server = Server::new(store, principals).with_vault(vault);
        Rig {
            dir,
            server: Arc::new(server),
        }
    }

    impl Rig {
        fn home(&self) -> PathBuf {
            self.dir.path().join("home")
        }

        fn hive(&self) -> Recording {
            Recording {
                server: Arc::clone(&self.server),
                log: Vec::new(),
                before: Box::new(|_| {}),
                dead: false,
            }
        }

        /// Writes `bytes` as a Claude transcript with this session id.
        fn transcript(&self, session_id: &str, bytes: &[u8]) -> TranscriptFile {
            let path = self
                .dir
                .path()
                .join("t")
                .join(format!("{}.jsonl", session_id.replace('/', "_")));
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, bytes).unwrap();
            TranscriptFile {
                harness: Harness::Claude,
                path,
                session_id: session_id.into(),
                size: bytes.len() as u64,
                mtime_secs: 0,
                mtime_nanos: 0,
                inode: 0,
                subagent: false,
            }
        }

        /// The hive's row for this transcript.
        fn row(&self, tf: &TranscriptFile) -> Option<SessionRow> {
            let mut hive = self.hive();
            let rows: Vec<SessionRow> = serde_json::from_value(
                hive.call(Request::SessionsList {
                    machine: Some(MACHINE.into()),
                    after_id: 0,
                    limit: 100,
                })
                .unwrap(),
            )
            .unwrap();
            rows.into_iter()
                .find(|r| r.harness == tf.harness.name() && r.session_id == tf.session_id)
        }

        /// What the vault holds for this transcript, decompressed.
        fn stored(&self, tf: &TranscriptFile) -> Vec<u8> {
            let rel = self.row(tf).unwrap().vault_path.unwrap();
            let file = fs::File::open(self.dir.path().join("vault").join(rel)).unwrap();
            zstd::decode_all(file).unwrap()
        }
    }

    fn append(path: &Path, bytes: &[u8]) {
        let mut f = fs::OpenOptions::new().append(true).open(path).unwrap();
        f.write_all(bytes).unwrap();
    }

    /// A connection to the in-process hive as the owner that keeps every request and answer.
    struct Recording {
        server: Arc<Server>,
        log: Vec<(Request, Result<Value, String>)>,
        /// Called with every request before the hive sees it.
        before: Box<dyn FnMut(&Request)>,
        dead: bool,
    }

    impl Hive for Recording {
        fn call(&mut self, req: Request) -> Result<Value, ClientError> {
            if self.dead {
                return Err(ClientError::Unreachable("the connection was lost".into()));
            }
            (self.before)(&req);
            let env = Envelope {
                principal: Principal::owner(),
                token: "o-tok-123".into(),
                machine: MACHINE.into(),
                session: None,
                proto: reqall_core::wire::PROTO,
                request: req.clone(),
            };
            let answer = match self
                .server
                .handle_line(&serde_json::to_string(&env).unwrap())
            {
                Response::Ok { value } => Ok(value),
                Response::Err { error } => Err(error),
            };
            self.log.push((req, answer.clone()));
            answer.map_err(ClientError::Hive)
        }
    }

    /// One VaultBegin as sent.
    #[derive(Debug)]
    struct Begin {
        raw_offset: u64,
        raw_len: u64,
        sha256: String,
        parent: Option<String>,
    }

    impl Recording {
        fn begins(&self) -> Vec<Begin> {
            self.log
                .iter()
                .filter_map(|(req, _)| match req {
                    Request::VaultBegin {
                        raw_offset,
                        raw_len,
                        sha256,
                        parent,
                        ..
                    } => Some(Begin {
                        raw_offset: *raw_offset,
                        raw_len: *raw_len,
                        sha256: sha256.clone(),
                        parent: parent.clone(),
                    }),
                    _ => None,
                })
                .collect()
        }

        /// The uncompressed bytes of each upload, in the order the uploads were begun.
        fn uploads(&self) -> Vec<Vec<u8>> {
            let mut order = Vec::new();
            let mut zst: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
            for (req, _) in &self.log {
                if let Request::VaultChunk { upload, data } = req {
                    if !zst.contains_key(upload) {
                        order.push(*upload);
                    }
                    let bytes = BASE64.decode(data).unwrap();
                    assert!(bytes.len() <= MAX_VAULT_CHUNK_BYTES);
                    zst.entry(*upload).or_default().extend(bytes);
                }
            }
            order
                .iter()
                .map(|u| zstd::decode_all(&zst[u][..]).unwrap())
                .collect()
        }

        /// What each VaultCommit answered: Ok, or the hive's refusal.
        fn commits(&self) -> Vec<Result<Value, String>> {
            self.log
                .iter()
                .filter(|(req, _)| matches!(req, Request::VaultCommit { .. }))
                .map(|(_, answer)| answer.clone())
                .collect()
        }
    }

    #[test]
    fn the_clients_zstd_level_is_the_hives() {
        assert_eq!(ZSTD_LEVEL, reqall_hive::vault::ZSTD_LEVEL);
    }

    #[test]
    fn step_decides_by_size() {
        assert_eq!(step(10, None), Step::Send { raw_offset: 0 });
        assert_eq!(step(10, Some(&row(0, false))), Step::Send { raw_offset: 0 });
        assert_eq!(step(10, Some(&row(10, false))), Step::Skip);
        assert_eq!(
            step(15, Some(&row(10, false))),
            Step::Send { raw_offset: 10 }
        );
        assert_eq!(step(4, Some(&row(10, false))), Step::Send { raw_offset: 0 });
        assert_eq!(step(15, Some(&row(10, true))), Step::Skip);
    }

    #[test]
    fn a_new_file_is_sent_whole_and_a_grown_file_sends_only_what_is_new() {
        let rig = rig();
        let mut hive = rig.hive();
        let (t1, t2) = (t1(), t2());
        let tf = rig.transcript("s1", &t1);
        assert_eq!(
            send(&mut hive, &tf, 0, Some("reqall")).unwrap(),
            t1.len() as u64
        );
        assert_eq!(rig.stored(&tf), t1);

        append(&tf.path, &t2);
        let whole = cat(&t1, &t2);
        assert_eq!(
            send(&mut hive, &tf, t1.len() as u64, Some("reqall")).unwrap(),
            t2.len() as u64
        );
        let begins = hive.begins();
        assert_eq!(begins.len(), 2, "{begins:?}");
        assert_eq!(
            (begins[0].raw_offset, begins[0].raw_len),
            (0, t1.len() as u64)
        );
        assert_eq!(begins[0].sha256, sha256_hex(&t1));
        assert_eq!(begins[0].parent, None);
        assert_eq!(
            (begins[1].raw_offset, begins[1].raw_len),
            (t1.len() as u64, whole.len() as u64)
        );
        assert_eq!(begins[1].sha256, sha256_hex(&whole));
        assert_eq!(hive.uploads(), [t1, t2]);
        assert_eq!(rig.stored(&tf), whole);
        let row = rig.row(&tf).unwrap();
        assert_eq!(row.raw_len, whole.len() as u64);
        assert_eq!(row.project.as_deref(), Some("reqall"));
    }

    #[test]
    fn a_rewritten_file_replaces_the_vault_copy() {
        let rig = rig();
        let mut hive = rig.hive();
        let old = cat(&t1(), &t2());
        let tf = rig.transcript("s1", &old);
        send(&mut hive, &tf, 0, None).unwrap();

        // Longer, with a different first byte: the old copy is not its prefix.
        let new = cat(b"X", &old);
        fs::write(&tf.path, &new).unwrap();
        assert_eq!(
            send(&mut hive, &tf, old.len() as u64, None).unwrap(),
            new.len() as u64
        );
        let commits = hive.commits();
        assert_eq!(commits.len(), 3, "{commits:?}");
        assert!(commits[0].is_ok());
        let refused = commits[1].as_ref().unwrap_err();
        assert!(refused.starts_with("vault mismatch:"), "{refused}");
        assert!(commits[2].is_ok(), "{commits:?}");
        let offsets: Vec<u64> = hive.begins().iter().map(|b| b.raw_offset).collect();
        assert_eq!(offsets, [0, old.len() as u64, 0]);
        assert_eq!(rig.stored(&tf), new);
    }

    #[test]
    fn a_file_that_grows_during_the_push_is_sent_up_to_the_snapshot() {
        let rig = rig();
        let mut hive = rig.hive();
        let (t1, t2) = (t1(), t2());
        let tf = rig.transcript("s1", &t1);
        let (path, more) = (tf.path.clone(), t2.clone());
        let mut grown = false;
        hive.before = Box::new(move |req| {
            if matches!(req, Request::VaultBegin { .. }) && !grown {
                append(&path, &more);
                grown = true;
            }
        });
        assert_eq!(send(&mut hive, &tf, 0, None).unwrap(), t1.len() as u64);
        let commits = hive.commits();
        assert_eq!(commits.len(), 1);
        assert_eq!(commits[0].as_ref().unwrap()["raw_len"], t1.len() as u64);
        assert_eq!(rig.stored(&tf), t1);

        assert_eq!(
            send(&mut hive, &tf, t1.len() as u64, None).unwrap(),
            t2.len() as u64
        );
        assert_eq!(rig.stored(&tf), cat(&t1, &t2));
    }

    #[test]
    fn a_stale_offset_is_corrected_from_the_hives_answer() {
        let rig = rig();
        let mut hive = rig.hive();
        let (t1, t2) = (t1(), t2());
        let tf = rig.transcript("s1", &t1);
        send(&mut hive, &tf, 0, None).unwrap();
        append(&tf.path, &t2);

        assert_eq!(send(&mut hive, &tf, 5, None).unwrap(), t2.len() as u64);
        let begins = hive.begins();
        let offsets: Vec<u64> = begins.iter().map(|b| b.raw_offset).collect();
        assert_eq!(offsets, [0, 5, t1.len() as u64]);
        // The hive answered the stale offset with what it holds.
        let have = &hive
            .log
            .iter()
            .filter(|(req, _)| matches!(req, Request::VaultBegin { .. }))
            .nth(1)
            .unwrap()
            .1;
        assert_eq!(
            have.as_ref().unwrap(),
            &json!({"state": "have", "raw_len": t1.len()})
        );
        assert_eq!(rig.stored(&tf), cat(&t1, &t2));
    }

    #[test]
    fn a_subagent_names_its_parent() {
        let rig = rig();
        let mut hive = rig.hive();
        let tf = rig.transcript("p1/agent-a", &t1());
        send(&mut hive, &tf, 0, None).unwrap();
        let begins = hive.begins();
        assert_eq!(begins.len(), 1);
        assert_eq!(begins[0].parent.as_deref(), Some("p1"));
        assert_eq!(rig.row(&tf).unwrap().parent.as_deref(), Some("p1"));
    }

    #[test]
    fn a_session_t3_knows_is_linked_once() {
        let rig = rig();
        let mut hive = rig.hive();
        let home = rig.home();
        let tf = rig.transcript("c1", &t1());
        // `rig.transcript` writes outside the rig's home, where push discovers nothing:
        // the same transcript under home is what the run sends.
        claude_file(&home, "c1", &t1(), 100);
        // T3's state file under the rig's home: the two tables of opener.rs's `t3_db`, thread
        // DELEGATED created by "agent", driving native id "c1".
        let t3 = home.join(".t3/userdata");
        fs::create_dir_all(&t3).unwrap();
        crate::opener::tests::t3_db(
            &t3,
            &[(crate::opener::tests::DELEGATED, "agent")],
            &[(crate::opener::tests::DELEGATED, "c1")],
        );
        let opts = PushOptions {
            all: true,
            max_mib: DEFAULT_MAX_MIB,
        };

        assert_eq!(
            push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts).0,
            0
        );
        let links = |hive: &Recording| {
            hive.log
                .iter()
                .filter(|(req, _)| matches!(req, Request::SessionLink { .. }))
                .count()
        };
        assert_eq!(links(&hive), 1);
        let row = rig.row(&tf).unwrap();
        let thread = row.thread.unwrap();
        assert_eq!(
            thread.chars().count(),
            128,
            "cut as the hive's session strings are"
        );
        assert!(crate::opener::tests::DELEGATED.ends_with(thread.as_str()));
        assert_eq!(row.opened_by.as_deref(), Some("agent"));
        // The row holds the link now: the next run sends none.
        assert_eq!(
            push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts).0,
            0
        );
        assert_eq!(links(&hive), 1);
    }

    #[test]
    fn a_purged_session_is_never_sent_again() {
        let rig = rig();
        let mut hive = rig.hive();
        let tf = rig.transcript("s1", &t1());
        send(&mut hive, &tf, 0, None).unwrap();
        let rel = rig.row(&tf).unwrap().vault_path.unwrap();
        rusqlite::Connection::open(rig.dir.path().join("hive.db"))
            .unwrap()
            .execute("UPDATE sessions SET purged = 1", [])
            .unwrap();
        append(&tf.path, &t2());
        assert_eq!(send(&mut hive, &tf, 0, None).unwrap(), 0);
        assert!(hive.uploads().len() == 1, "nothing more was uploaded");
        assert!(rig.dir.path().join("vault").join(rel).exists());
    }

    /// Writes a Claude transcript under `home` with this modification time.
    fn claude_file(home: &Path, session: &str, bytes: &[u8], mtime_secs: u64) -> PathBuf {
        let path = home
            .join(".claude/projects/-p")
            .join(format!("{session}.jsonl"));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        let f = fs::File::options().write(true).open(&path).unwrap();
        f.set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(mtime_secs))
            .unwrap();
        path
    }

    /// The hive dates its copy at the commit, so to the next run the file would look older.
    #[test]
    fn a_file_rewritten_at_the_same_length_while_it_is_sent_is_sent_again() {
        let rig = rig();
        let mut hive = rig.hive();
        let old = t1();
        let new = String::from_utf8(old.clone())
            .unwrap()
            .replace("sixty", "*****")
            .into_bytes();
        assert_eq!(new.len(), old.len());
        let tf = rig.transcript("s1", &old);
        let (path, masked) = (tf.path.clone(), new.clone());
        let mut rewrites = 1;
        hive.before = Box::new(move |req| {
            if matches!(req, Request::VaultCommit { .. }) && rewrites > 0 {
                rewrites -= 1;
                fs::write(&path, &masked).unwrap();
            }
        });
        let sent = send(&mut hive, &tf, 0, None).unwrap();
        assert_eq!(rig.stored(&tf), new);
        assert_eq!(sent, 2 * old.len() as u64);
        assert_eq!(hive.commits().len(), 2);
    }

    #[test]
    fn a_file_rewritten_at_the_same_length_replaces_the_vault_copy() {
        let rig = rig();
        let home = rig.home();
        let mut hive = rig.hive();
        let opts = PushOptions {
            all: true,
            max_mib: DEFAULT_MAX_MIB,
        };
        let leaked = record("user", "the door code is 4711, keep it");
        let masked = leaked.replace("4711", "XXXX");
        claude_file(&home, "s1", leaked.as_bytes(), 100);
        push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
        let tf = rig.transcript("s1", b"");
        assert_eq!(rig.stored(&tf), leaked.as_bytes());

        // Masked in place after the upload.
        let later = rig.row(&tf).unwrap().uploaded.unwrap() as u64 + 60;
        claude_file(&home, "s1", masked.as_bytes(), later);
        let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
        assert_eq!((code, tally.sent_files), (0, 1));
        assert_eq!(rig.stored(&tf), masked.as_bytes());
        // Newer than its upload, but the same: not sent again.
        let (_, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
        assert_eq!((tally.sent_files, tally.whole), (0, 1));

        // An older file took its place, which only a run that reads everything sees.
        claude_file(&home, "s1", leaked.as_bytes(), 100);
        for (all, sent) in [(false, 0), (true, 1)] {
            let opts = PushOptions { all, ..opts };
            let (_, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
            assert_eq!(tally.sent_files, sent);
        }
        assert_eq!(rig.stored(&tf), leaked.as_bytes());

        // One that cannot be read is not said to be whole.
        let path = claude_file(&home, "s1", masked.as_bytes(), 100);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
        let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
        assert_eq!((code, tally.whole, tally.failed), (EXIT_REFUSED, 0, 1));
    }

    /// A project folder that was copied leaves two files with one session's id.
    #[test]
    fn an_older_copy_of_a_transcript_does_not_take_the_newer_ones_place() {
        let rig = rig();
        let home = rig.home();
        let mut hive = rig.hive();
        let copy = home.join(".claude/projects/-copy/s1.jsonl");
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::rename(claude_file(&home, "s1", &t1(), 100), &copy).unwrap();
        let whole = cat(&t1(), &t2());
        claude_file(&home, "s1", &whole, 200);

        let opts = PushOptions {
            all: true,
            max_mib: DEFAULT_MAX_MIB,
        };
        let tf = rig.transcript("s1", b"");
        for sent in [1, 0, 0] {
            let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
            assert_eq!(rig.stored(&tf), whole);
            assert_eq!((code, tally.sent_files), (0, sent));
        }
        // One file that two folders reach is sent once.
        std::os::unix::fs::symlink("-p", home.join(".claude/projects/-link")).unwrap();
        claude_file(&home, "s2", &t2(), 300);
        let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
        assert_eq!((code, tally.sent_files), (0, 1));
    }

    /// T3 Code has Codex archive the thread of a delegated task two minutes after its answer was
    /// read, long before the next push, and Codex moves the file when it does.
    #[test]
    fn a_session_that_codex_archived_between_two_pushes_is_sent_to_its_end() {
        let rig = rig();
        let home = rig.home();
        let mut hive = rig.hive();
        let said = |text: &str| {
            let content = json!([{"type": "input_text", "text": text}]);
            let payload = json!({"type": "message", "role": "user", "content": content});
            format!("{}\n", json!({"type": "response_item", "payload": payload})).into_bytes()
        };
        let (first, rest) = (said("write the parser"), said("and now its tests"));
        let (day, archive) = (
            home.join(".codex/sessions/2026/12/09"),
            home.join(".codex/archived_sessions"),
        );
        fs::create_dir_all(&day).unwrap();
        fs::create_dir_all(&archive).unwrap();
        fs::write(day.join("rollout-a.jsonl"), &first).unwrap();
        let opts = PushOptions {
            all: true,
            max_mib: DEFAULT_MAX_MIB,
        };
        assert_eq!(
            push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts)
                .1
                .sent_files,
            1
        );

        // One goes on and is archived; the other begins and ends between the two pushes.
        append(&day.join("rollout-a.jsonl"), &rest);
        fs::rename(day.join("rollout-a.jsonl"), archive.join("rollout-a.jsonl")).unwrap();
        fs::write(archive.join("rollout-b.jsonl"), &rest).unwrap();
        for sent in [2, 0] {
            let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
            assert_eq!((code, tally.sent_files), (0, sent));
        }
        let stored = |id: &str| {
            rig.stored(&TranscriptFile {
                harness: Harness::Codex,
                ..rig.transcript(id, b"")
            })
        };
        assert_eq!(stored("rollout-a"), cat(&first, &rest));
        assert_eq!(stored("rollout-b"), rest);
    }

    #[test]
    fn push_sends_newest_first_skips_whole_files_and_stops_at_the_cap() {
        let rig = rig();
        let home = rig.home();
        let mut hive = rig.hive();
        // Over 1 MiB, so that it alone reaches a 1 MiB cap.
        let big: Vec<u8> = (0..20_000)
            .flat_map(|i| record("user", &format!("line {i} of a long session")).into_bytes())
            .collect();
        assert!(big.len() > 1 << 20);
        claude_file(&home, "old", &t1(), 100);
        claude_file(&home, "mid", &t2(), 200);
        claude_file(&home, "new", &big, 300);
        // "old" is in the vault already.
        let old = rig.transcript("old", &t1());
        send(&mut hive, &old, 0, None).unwrap();
        hive.log.clear();

        let capped = PushOptions {
            all: false,
            max_mib: 1,
        };
        let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &capped);
        assert_eq!(code, 0);
        let mib = big.len() as f64 / (1 << 20) as f64;
        assert_eq!(
            tally.line(),
            format!("vault: sent 1 files, {mib:.1} MiB; 1 already whole; 0 failed")
        );
        // Only the newest was begun: the cap was reached before "mid".
        let begun: Vec<u64> = hive.begins().iter().map(|b| b.raw_len).collect();
        assert_eq!(begun, [big.len() as u64]);

        hive.log.clear();
        let (code, tally) = push_with(
            &mut hive,
            &Projects::new(&home, &[]),
            MACHINE,
            &PushOptions {
                all: true,
                max_mib: 1,
            },
        );
        assert_eq!(code, 0);
        let mib = t2().len() as f64 / (1 << 20) as f64;
        assert_eq!(
            tally.line(),
            format!("vault: sent 1 files, {mib:.1} MiB; 2 already whole; 0 failed")
        );
        assert_eq!(hive.uploads(), [t2()]);
    }

    #[test]
    fn a_refused_file_fails_the_run_and_the_others_are_still_sent() {
        let rig = rig();
        let home = rig.home();
        let mut hive = rig.hive();
        // A session id with a leading space is refused by the hive.
        claude_file(&home, " bad", &t1(), 300);
        claude_file(&home, "good", &t2(), 200);
        let opts = PushOptions {
            all: true,
            max_mib: 256,
        };
        let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
        assert_eq!(code, 1);
        let mib = t2().len() as f64 / (1 << 20) as f64;
        assert_eq!(
            tally.line(),
            format!("vault: sent 1 files, {mib:.1} MiB; 0 already whole; 1 failed")
        );
        assert_eq!(hive.uploads(), [t2()]);
    }

    #[test]
    fn an_unreachable_hive_stops_the_run_with_exit_2() {
        let rig = rig();
        let home = rig.home();
        claude_file(&home, "s1", &t1(), 100);
        let opts = PushOptions {
            all: true,
            max_mib: 256,
        };
        // Down from the start: the session list cannot be read.
        let mut hive = rig.hive();
        hive.dead = true;
        assert_eq!(
            push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts).0,
            2
        );

        // Lost in the middle of an upload: the run stops there.
        let mut hive = Dying {
            inner: rig.hive(),
            dies_at: |req| matches!(req, Request::VaultChunk { .. }),
        };
        let (code, tally) = push_with(&mut hive, &Projects::new(&home, &[]), MACHINE, &opts);
        assert_eq!(code, 2);
        assert_eq!(
            tally.line(),
            "vault: sent 0 files, 0.0 MiB; 0 already whole; 0 failed"
        );
    }

    fn words(cmd: &Command) -> Vec<String> {
        std::iter::once(cmd.get_program())
            .chain(cmd.get_args())
            .map(|w| w.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn cat_runs_reqall_hive_on_the_hives_machine() {
        let ssh = Transport::Ssh {
            host: "notebook".into(),
        };
        let cmd = cat_command(&ssh, None, Some("desk"), "claude", "p1/agent-a").unwrap();
        let w = words(&cmd);
        assert_eq!(w[0], "ssh");
        let host = w.iter().position(|x| x == "notebook").unwrap();
        assert_eq!(
            w[host + 1..],
            [
                "reqall",
                "hive",
                "vault",
                "cat",
                "--db",
                ".local/state/reqall/hive.db",
                "--vault",
                ".local/state/reqall/vault",
                "--machine=desk",
                "--",
                "claude",
                "p1/agent-a",
            ]
        );
        // The far shell would read these as more than one word, or as something else.
        for odd in ["two words", "a;rm -rf ~", "$(id)", "it's", ""] {
            let e = cat_command(&ssh, None, None, "claude", odd).unwrap_err();
            assert!(e.contains("cannot be passed safely over ssh"), "{e}");
        }
        assert!(cat_command(&ssh, None, Some("a b"), "claude", "s1").is_err());

        // A hive on this machine: its own binary, with this user's state directory.
        let local = LocalHive {
            bin: PathBuf::from("/opt/bin/reqall"),
            state: PathBuf::from("/home/me/.local/state/reqall"),
        };
        let unix = Transport::Unix(PathBuf::from("/run/user/1000/reqall/hive.sock"));
        let cmd = cat_command(&unix, Some(&local), None, "codex", "-odd id").unwrap();
        assert_eq!(
            words(&cmd),
            [
                "/opt/bin/reqall",
                "hive",
                "vault",
                "cat",
                "--db",
                "/home/me/.local/state/reqall/hive.db",
                "--vault",
                "/home/me/.local/state/reqall/vault",
                "--",
                "codex",
                "-odd id",
            ]
        );
    }

    #[test]
    fn the_state_directory_follows_xdg() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                pairs
                    .iter()
                    .find(|(key, _)| *key == k)
                    .map(|(_, v)| v.to_string())
            }
        };
        assert_eq!(
            state_dir(&env(&[("HOME", "/h"), ("XDG_STATE_HOME", "/s")])),
            Some(PathBuf::from("/s/reqall"))
        );
        assert_eq!(
            state_dir(&env(&[("HOME", "/h"), ("XDG_STATE_HOME", "")])),
            Some(PathBuf::from("/h/.local/state/reqall"))
        );
        assert_eq!(state_dir(&env(&[])), None);
    }

    #[test]
    fn cat_is_refused_inside_an_agent_session() {
        for var in ["CLAUDECODE", "CODEX_THREAD_ID", "T3CODE_THREAD_ID"] {
            let env = move |k: &str| (k == var).then(|| "1".to_string());
            let Err((code, why)) = cat_command_here(&env, None, "claude", "s1") else {
                panic!("{var} set, and cat was not refused");
            };
            assert_eq!(code, EXIT_REFUSED);
            assert_eq!(why, CAT_REFUSED);
        }
        // Even when the agent says it acts as the owner.
        let env = |k: &str| match k {
            "CLAUDECODE" => Some("1".to_string()),
            "REQALL_PRINCIPAL" => Some("owner".to_string()),
            _ => None,
        };
        assert!(matches!(
            cat_command_here(&env, None, "claude", "s1"),
            Err((EXIT_REFUSED, ref why)) if why == CAT_REFUSED
        ));
        // A variable set but blank is no agent session, as for the other commands.
        assert!(!cli::in_agent_session(&|k: &str| {
            (k == "CLAUDECODE").then(|| "  ".to_string())
        }));
    }

    #[test]
    fn repack_says_how_much_it_saved() {
        // A hive whose clock the test moves, so "idle" can be reached without waiting.
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(&dir.path().join("hive.db")).unwrap();
        let principals = Principals::from_tokens(Tokens::parse(TOKENS).unwrap());
        let vault = Vault::open(&dir.path().join("vault")).unwrap();
        let clock = Arc::new(std::sync::atomic::AtomicI64::new(1_796_000_000));
        let time = Arc::clone(&clock);
        let server = Server::new(store, principals)
            .with_vault(vault)
            .with_clock(move || time.load(std::sync::atomic::Ordering::SeqCst));
        let rig = Rig {
            dir,
            server: Arc::new(server),
        };
        let mut hive = rig.hive();
        let mut whole = Vec::new();
        let tf = rig.transcript("s1", b"");
        for i in 0..40 {
            let offset = whole.len() as u64;
            whole.extend_from_slice(record("user", &format!("line {i} of a session")).as_bytes());
            fs::write(&tf.path, &whole).unwrap();
            send(&mut hive, &tf, offset, None).unwrap();
        }
        let before = rig.row(&tf).unwrap().zst_len;

        assert_eq!(
            repack_with(&mut hive, 24, 10).unwrap(),
            "repacked 0 files, saved 0.0 MiB"
        );
        clock.fetch_add(25 * 3_600, std::sync::atomic::Ordering::SeqCst);
        let said = repack_with(&mut hive, 24, 10).unwrap();
        let after = rig.row(&tf).unwrap().zst_len;
        assert!(after < before);
        let mib = (before - after) as f64 / (1 << 20) as f64;
        assert_eq!(said, format!("repacked 1 files, saved {mib:.1} MiB"));
        assert_eq!(rig.stored(&tf), whole);
    }

    /// A hive connection that is lost at the first request `dies_at` matches.
    struct Dying {
        inner: Recording,
        dies_at: fn(&Request) -> bool,
    }

    impl Hive for Dying {
        fn call(&mut self, req: Request) -> Result<Value, ClientError> {
            if self.inner.dead || (self.dies_at)(&req) {
                self.inner.dead = true;
                return Err(ClientError::Unreachable("the connection was lost".into()));
            }
            self.inner.call(req)
        }
    }
}
