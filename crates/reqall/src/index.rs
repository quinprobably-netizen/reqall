//! `reqall index`: files the turns of recent agent transcripts in the hive's session archive,
//! where `session_search` finds them. The hive that reqall starts itself does this every few
//! minutes. Nothing leaves the machine, and turns that look like secrets are not sent.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqall_core::Principal;
use reqall_core::sessions::{IndexReply, MAX_INDEX_BATCH, NewSessionTurn, SessionKey, TurnSpan};
use reqall_core::transcript::turns_in_piece;
use reqall_core::wire::Request;
use rustix::fs::OFlags;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cli::{EXIT_REFUSED, EXIT_UNREACHABLE, decode};
use crate::client::{Client, ClientError, Hive};
use crate::config;
use crate::transcripts::{TranscriptFile, discover_transcripts};

/// How far back a run looks unless told otherwise.
pub const DEFAULT_SINCE_HOURS: u64 = 48;
/// The state of a transcript that is gone is dropped after this long.
const STATE_PRUNE_AFTER_SECS: u64 = 7 * 86_400;
/// How often a long run notes how far it is.
const SAVE_EVERY: Duration = Duration::from_secs(2);

#[derive(clap::Args, Debug, Clone)]
pub struct Options {
    /// Only transcripts changed in the last N hours.
    #[arg(long, value_name = "N", default_value_t = DEFAULT_SINCE_HOURS)]
    pub since_hours: u64,
    /// Every transcript on this machine, however old, from its start: of claude, codex,
    /// antigravity, cursor, pi and omp. What a session no longer says goes from the archive.
    #[arg(long, conflicts_with = "since_hours")]
    pub all: bool,
    /// Say what would be read, and send nothing.
    #[arg(long)]
    pub dry_run: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            since_hours: DEFAULT_SINCE_HOURS,
            all: false,
            dry_run: false,
        }
    }
}

/// How far each transcript has been read. The default is one to read from its start, whatever
/// was read of it before.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct IndexState {
    /// The copy of the hive's database that was sent what `files` says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    copy: Option<String>,
    /// By `<harness>/<session>`, as the archive is. A session has one file at a time, and
    /// whatever file that is, `hash` tells whether it goes on from what was read.
    #[serde(default)]
    files: BTreeMap<String, FileWatermark>,
}

fn state_key(tf: &TranscriptFile) -> String {
    format!("{}/{}", tf.harness.name(), tf.session_id)
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct FileWatermark {
    /// Turns up to this byte are in the archive.
    byte_offset: u64,
    /// The number of the next turn.
    next_turn_index: i64,
    /// The hash of everything before `byte_offset`: other bytes there mean that the transcript
    /// was written anew.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hash: Option<String>,
    /// The file as it was then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seen: Option<Stamp>,
    /// When the transcript was first found gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    missing_since_secs: Option<u64>,
}

/// What changes about a file when it is written to.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
struct Stamp {
    size: u64,
    mtime_nanos: u64,
    inode: u64,
}

impl Stamp {
    fn of(tf: &TranscriptFile) -> Stamp {
        Stamp {
            size: tf.size,
            mtime_nanos: tf.mtime_nanos,
            inode: tf.inode,
        }
    }
}

/// What one run did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Tally {
    pub files: usize,
    pub turns: usize,
    pub withheld: usize,
    pub errors: Vec<String>,
}

impl Tally {
    fn add(&mut self, piece: &Piece, turns: usize) {
        self.files += 1;
        self.withheld += piece.withheld;
        self.turns += turns;
    }
}

/// Runs `reqall index`. Exit 0: done. 1: some transcripts failed. 2: the hive is unreachable.
pub fn run(opts: &Options) -> ExitCode {
    match run_once(opts) {
        Ok(tally) => {
            let verb = if opts.dry_run { "would send" } else { "filed" };
            let which = if opts.dry_run { "" } else { "new or changed " };
            println!(
                "{verb} {} {which}turns from {} transcripts ({} withheld as possible secrets)",
                tally.turns, tally.files, tally.withheld
            );
            for error in &tally.errors {
                eprintln!("reqall index: {error}");
            }
            if tally.errors.is_empty() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(EXIT_REFUSED)
            }
        }
        Err(e) => {
            eprintln!("reqall index: {e}");
            ExitCode::from(EXIT_UNREACHABLE)
        }
    }
}

/// One pass over this machine's transcripts.
pub fn run_once(opts: &Options) -> Result<Tally, String> {
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .ok_or("HOME is not set")?;
    let state_path = config::state_dir()
        .ok_or("HOME is not set")?
        .join("index_state.json");
    let (cfg, tokens) = config::load().map_err(|e| e.to_string())?;
    let mut client;
    let hive: Option<&mut dyn Hive> = if opts.dry_run {
        None
    } else {
        client = Client::connect(&cfg, &tokens, Principal::owner()).map_err(|e| e.to_string())?;
        Some(&mut client)
    };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    index_with(hive, &home, &state_path, &cfg.machine, opts, now)
}

/// One pass, against `hive` (None: a dry run). Fails when the state cannot be used or the hive
/// goes away; what was filed before that is recorded.
fn index_with(
    mut hive: Option<&mut dyn Hive>,
    home: &Path,
    state_path: &Path,
    machine: &str,
    opts: &Options,
    now_secs: u64,
) -> Result<Tally, String> {
    let _held = lock_state_file(state_path)?;
    let mut state: IndexState = config::load_state(state_path, "index")?;
    let mut transcripts = discover_transcripts(home);
    if hive.is_some() {
        let seen: BTreeSet<String> = transcripts.iter().map(state_key).collect();
        if prune_missing(&mut state, &seen, now_secs).changed {
            save(state_path, &state)?;
        }
    }
    if let Some(hive) = hive.as_deref_mut() {
        // A hive from before this request has no answer, and is taken for the same one.
        let copy: Option<String> = match hive.call(Request::CopyId) {
            Ok(id) => Some(decode("copy_id", id).map_err(|e| e.to_string())?),
            Err(ClientError::Hive(_)) => None,
            Err(e) => return Err(e.to_string()),
        };
        if copy.is_some() && copy != state.copy {
            if state.copy.is_some() {
                // Restored from a backup, or begun again. What it was sent since may be gone,
                // and what was taken back may be there again, so all of it is sent again.
                state
                    .files
                    .values_mut()
                    .for_each(|mark| *mark = FileWatermark::default());
            }
            state.copy = copy;
            save(state_path, &state)?;
        }
    }
    if !opts.all {
        let cutoff = now_secs.saturating_sub(opts.since_hours.saturating_mul(3600));
        // One that was read before is looked at again whatever its date says.
        let differs = |tf: &TranscriptFile| {
            let mark = state.files.get(&state_key(tf));
            mark.is_some_and(|mark| mark.seen != Some(Stamp::of(tf)))
        };
        transcripts.retain(|tf| tf.mtime_secs >= cutoff || differs(tf));
    }
    transcripts.sort_by_key(|tf| (tf.subagent, tf.mtime_secs));

    // What is to be read, with how far it was read before.
    let work: Vec<(&TranscriptFile, Option<FileWatermark>)> = transcripts
        .iter()
        .map(|tf| (tf, state.files.get(&state_key(tf)).cloned()))
        .filter(|(tf, mark)| {
            let seen = mark.as_ref().and_then(|mark| mark.seen);
            opts.all || seen != Some(Stamp::of(tf))
        })
        .collect();
    let Some(hive) = hive else {
        let mut tally = Tally::default();
        for (tf, mark) in work {
            match read_on(tf, mark.as_ref(), opts.all, machine) {
                Ok(read) if read.matters(mark.is_some(), opts.all) => {
                    tally.add(&read.piece, read.piece.turns.len())
                }
                Ok(_) => {}
                Err(e) => tally.errors.push(format!("{}: {e}", tf.path.display())),
            }
        }
        return Ok(tally);
    };
    if work.is_empty() {
        return Ok(Tally::default());
    }
    // Noted before anything is sent: whatever ends this run halfway, the next one reads these
    // from their start.
    for (tf, _) in &work {
        state.files.insert(state_key(tf), FileWatermark::default());
    }
    save(state_path, &state)?;
    let done = file(hive, &work, &mut state, state_path, machine, opts.all);
    save(state_path, &state)?;
    done
}

/// Sends what is new in `work`, and notes in `state` how far each transcript is read.
fn file(
    hive: &mut dyn Hive,
    work: &[(&TranscriptFile, Option<FileWatermark>)],
    state: &mut IndexState,
    state_path: &Path,
    machine: &str,
    all: bool,
) -> Result<Tally, String> {
    let mut tally = Tally::default();
    let mut saved = Instant::now();
    for (tf, mark) in work {
        let id = state_key(tf);
        let read = match read_on(tf, mark.as_ref(), all, machine) {
            Ok(read) => read,
            Err(e) => {
                tally.errors.push(format!("{}: {e}", tf.path.display()));
                // Nothing of it was sent.
                match mark {
                    Some(mark) => state.files.insert(id, mark.clone()),
                    None => state.files.remove(&id),
                };
                continue;
            }
        };
        if read.matters(mark.is_some(), all) {
            let key = SessionKey {
                harness: tf.harness.name().to_string(),
                session_id: tf.session_id.clone(),
            };
            let mut indexed = 0;
            for (turns, span) in index_batches(&read.piece.turns, &key, read.first) {
                let request = Request::IndexSessionTurns {
                    turns: turns.to_vec(),
                    replaces: Some(span),
                };
                let reply: IndexReply = hive
                    .call(request)
                    .and_then(|value| decode("index_session_turns", value))
                    .map_err(|e| e.to_string())?;
                indexed += reply.indexed;
                tally.withheld += reply.skipped_secret;
            }
            tally.add(&read.piece, indexed);
        }
        let mark = FileWatermark {
            byte_offset: read.piece.byte_offset,
            next_turn_index: read.piece.next_turn_index,
            hash: Some(read.piece.hash),
            seen: Some(Stamp::of(tf)),
            missing_since_secs: None,
        };
        state.files.insert(id, mark);
        // The rest is noted as still to do, so it need not be after each.
        if saved.elapsed() > SAVE_EVERY {
            save(state_path, state)?;
            saved = Instant::now();
        }
    }
    Ok(tally)
}

/// What one look at a transcript found.
struct Look {
    /// It was read from its start, and takes the place of what is archived.
    whole: bool,
    /// Where the reading began, and the number of the first turn from there.
    from: u64,
    first: i64,
    piece: Piece,
}

impl Look {
    /// Whether it has a record that was not read before.
    fn is_new(&self) -> bool {
        self.piece.byte_offset > self.from
    }

    /// Whether there is something to send. A transcript without a record, or whose first is still
    /// being written, only matters where it may take the place of something.
    fn matters(&self, known: bool, all: bool) -> bool {
        self.is_new() || self.whole && (known || all)
    }
}

/// Reads on from `mark` when the transcript still begins with what was read up to there, and
/// otherwise, or with `all`, from its start.
fn read_on(
    tf: &TranscriptFile,
    mark: Option<&FileWatermark>,
    all: bool,
    machine: &str,
) -> Result<Look, String> {
    // One file from here to the end, whatever takes its place meanwhile.
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(OFlags::NOFOLLOW.bits() as i32)
        .open(&tf.path)
        .map_err(|e| e.to_string())?;
    let before = match mark {
        Some(FileWatermark {
            byte_offset,
            next_turn_index,
            hash: Some(hash),
            ..
        }) if !all => {
            let mut before = Hashed::new(&mut file, Sha256::new());
            std::io::copy(&mut (&mut before).take(*byte_offset), &mut std::io::sink())
                .map_err(|e| e.to_string())?;
            (before.read == *byte_offset && hex(before.hash.clone()) == *hash).then_some((
                *byte_offset,
                *next_turn_index,
                before.hash,
            ))
        }
        _ => None,
    };
    let whole = before.is_none();
    let (from, first, before) = before.unwrap_or_default();
    let piece = read_turns(tf, &mut file, before, from, first, machine)?;
    Ok(Look {
        whole,
        from,
        first,
        piece,
    })
}

fn save(path: &Path, state: &IndexState) -> Result<(), String> {
    let text = serde_json::to_string(state).map_err(|e| e.to_string())?;
    config::save_state(path, &text)
}

/// A reader that hashes what is read through it, so that the hash is that of the very bytes the
/// turns came from.
struct Hashed<R> {
    inner: R,
    hash: Sha256,
    read: u64,
    /// The hash up to the last line feed, and how many bytes that is.
    lines: (Sha256, u64),
}

impl<R: Read> Hashed<R> {
    fn new(inner: R, hash: Sha256) -> Hashed<R> {
        Hashed {
            inner,
            lines: (hash.clone(), 0),
            hash,
            read: 0,
        }
    }
}

impl<R: Read> Read for Hashed<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        let mut rest = &buf[..n];
        if let Some(at) = rest.iter().rposition(|&b| b == b'\n') {
            self.hash.update(&rest[..=at]);
            self.lines = (self.hash.clone(), self.read + at as u64 + 1);
            rest = &rest[at + 1..];
        }
        self.hash.update(rest);
        self.read += n as u64;
        Ok(n)
    }
}

fn hex(hash: Sha256) -> String {
    let hash = hash.finalize();
    hash.iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// What was read of a transcript.
struct Piece {
    turns: Vec<NewSessionTurn>,
    /// Turns that are not sent, as they may hold a secret.
    withheld: usize,
    /// Where the next piece begins, and the number of its first turn.
    byte_offset: u64,
    next_turn_index: i64,
    /// Of everything before `byte_offset`.
    hash: String,
}

/// Read complete JSONL dialogue turns of `file`, which is `tf`'s, from `offset..tf.size` for FTS5 indexing, numbered from
/// `first` as the hive numbers them. Client-side secret filtering ensures turns holding secrets
/// never cross the wire.
fn read_turns(
    tf: &TranscriptFile,
    file: &mut File,
    before: Sha256,
    offset: u64,
    first: i64,
    machine: &str,
) -> Result<Piece, String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    let piece = file.take(tf.size.saturating_sub(offset));
    let mut piece = BufReader::with_capacity(64 << 10, Hashed::new(piece, before));
    let (turns, read) = turns_in_piece(tf.harness, &mut piece, first).map_err(|e| e.to_string())?;
    let (hash, hashed) = piece.into_inner().lines;
    if hashed != read {
        return Err(format!("read {read} bytes of whole records, not {hashed}"));
    }
    let read_turns = turns.len();
    // For a record that carries no time of its own.
    let file_ts = tf.mtime_secs as i64;
    let turns: Vec<NewSessionTurn> = turns
        .into_iter()
        .filter(|t| {
            !reqall_core::validate::has_secret(&t.text)
                && !reqall_core::validate::has_invisible_control(&t.text)
        })
        .map(|t| NewSessionTurn {
            harness: tf.harness.name().to_string(),
            session_id: tf.session_id.clone(),
            machine: machine.to_string(),
            turn_index: t.index,
            role: t.role,
            text: clip_chars(&t.text, reqall_core::sessions::MAX_TURN_CHARS),
            // When the turn was said, so session search can order and date turns. The file's
            // mtime would stamp a whole day's turns with the time of the last one.
            ts: t.ts.unwrap_or(file_ts),
            dated: t.ts.is_some(),
        })
        .collect();
    Ok(Piece {
        withheld: read_turns - turns.len(),
        turns,
        byte_offset: offset + read,
        next_turn_index: first + read_turns as i64,
        hash: hex(hash),
    })
}

/// The most bytes of turns sent to the hive in one request. The hive refuses a request line
/// over 1 MiB and closes the connection; 200 long turns of non-ASCII or heavily escaped text
/// pass that, and the same batch would then be refused on every run.
const MAX_INDEX_BATCH_BYTES: usize = 512 << 10;

/// `turns`, all there are of the session from turn `first` on, cut into requests the hive will
/// take: at most `MAX_INDEX_BATCH` turns and `MAX_INDEX_BATCH_BYTES` of JSON each. A single turn
/// is always sent, whatever its size. Each comes with the stretch of the session it replaces, and
/// together they leave nothing out, so there is one even when there are no turns.
fn index_batches<'a>(
    turns: &'a [NewSessionTurn],
    key: &SessionKey,
    first: i64,
) -> Vec<(&'a [NewSessionTurn], TurnSpan)> {
    let mut cuts = vec![0];
    let mut bytes = 0usize;
    for (i, turn) in turns.iter().enumerate() {
        let start = cuts[cuts.len() - 1];
        let size = serde_json::to_string(turn).map_or(0, |s| s.len() + 1);
        let full = i - start >= MAX_INDEX_BATCH || bytes + size > MAX_INDEX_BATCH_BYTES;
        if i > start && full {
            cuts.push(i);
            bytes = 0;
        }
        bytes += size;
    }
    let batch = |(n, &start): (usize, &usize)| {
        let end = cuts.get(n + 1).copied();
        let span = TurnSpan {
            key: key.clone(),
            from: if n == 0 {
                first
            } else {
                turns[start].turn_index
            },
            to: end.map(|end| turns[end].turn_index),
        };
        (&turns[start..end.unwrap_or(turns.len())], span)
    };
    cuts.iter().enumerate().map(batch).collect()
}

/// Acquire an exclusive flock on a stable sibling `.lock` file so concurrent runs of a job
/// serialize cleanly even as its state file is atomically replaced via rename.
pub(crate) fn lock_state_file(state_path: &Path) -> Result<File, String> {
    if let Some(parent) = state_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create state dir: {e}"))?;
    }
    let lock_name = format!(
        "{}.lock",
        state_path.file_name().unwrap_or_default().to_string_lossy()
    );
    let lock_path = state_path.with_file_name(lock_name);
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("open {}: {e}", lock_path.display()))?;
    file.lock()
        .map_err(|e| format!("lock {}: {e}", lock_path.display()))?;
    Ok(file)
}

fn clip_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((idx, _)) => format!("{}…", &s[..idx]),
        None => s.to_string(),
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Pruned {
    /// Whether the state changed and needs saving.
    changed: bool,
    dropped: usize,
}

/// Drop state entries whose transcript has been gone for over a week. The week is counted
/// from the run that first missed the file, so a home directory that is briefly unmounted or
/// restored from a backup loses no watermarks.
fn prune_missing(state: &mut IndexState, seen: &BTreeSet<String>, now_secs: u64) -> Pruned {
    let mut pruned = Pruned::default();
    state.files.retain(|key, wm| {
        let gone = !seen.contains(key);
        if !gone {
            if wm.missing_since_secs.take().is_some() {
                pruned.changed = true;
            }
            return true;
        }
        match wm.missing_since_secs {
            None => {
                wm.missing_since_secs = Some(now_secs);
                pruned.changed = true;
                true
            }
            Some(since) if now_secs.saturating_sub(since) > STATE_PRUNE_AFTER_SECS => {
                pruned.changed = true;
                pruned.dropped += 1;
                false
            }
            Some(_) => true,
        }
    });
    pruned
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use reqall_core::transcript::Harness;
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::transcripts::make_transcript;
    use crate::transcripts::tests::{turn, write_transcript};

    const NOW: u64 = 1_796_800_000;

    fn read_turns_for_index(
        tf: &TranscriptFile,
        offset: u64,
        first: i64,
        machine: &str,
    ) -> Result<Piece, String> {
        let mut file = File::open(&tf.path).unwrap();
        read_turns(tf, &mut file, Sha256::new(), offset, first, machine)
    }

    /// Files every turn it is sent, until told to be gone.
    #[derive(Default)]
    struct Archive {
        turns: Vec<NewSessionTurn>,
        gone: bool,
        copy: u32,
        /// How many more requests it takes before it is gone.
        left: Option<u32>,
    }

    impl Hive for Archive {
        fn call(&mut self, req: Request) -> Result<Value, ClientError> {
            if self.gone {
                return Err(ClientError::Unreachable("gone".into()));
            }
            let (turns, replaces) = match req {
                Request::IndexSessionTurns { turns, replaces } => (turns, replaces),
                Request::CopyId => return Ok(json!(self.copy.to_string())),
                other => panic!("only turns are sent: {other:?}"),
            };
            if let Some(left) = &mut self.left {
                if *left == 0 {
                    return Err(ClientError::Unreachable("gone".into()));
                }
                *left -= 1;
            }
            let span = replaces.expect("a pass says what its turns replace");
            let had = std::mem::take(&mut self.turns);
            let (old, mut kept): (Vec<_>, Vec<_>) = had.into_iter().partition(|t| {
                t.session_id == span.key.session_id
                    && t.turn_index >= span.from
                    && span.to.is_none_or(|to| t.turn_index < to)
            });
            let sent = turns.len();
            let as_it_was = |t: &&NewSessionTurn| {
                let same = |o: &NewSessionTurn| (o.turn_index, &o.text) == (t.turn_index, &t.text);
                old.iter().any(same)
            };
            let indexed = sent - turns.iter().filter(as_it_was).count();
            kept.extend(turns);
            self.turns = kept;
            Ok(json!({"indexed": indexed, "skipped_dup": sent - indexed, "skipped_secret": 0}))
        }
    }

    #[test]
    fn a_pass_reads_only_what_is_new_and_goes_on_after_the_hive_was_gone() {
        let dir = TempDir::new().unwrap();
        let home = dir.path().join("home");
        let state = dir.path().join("state/index.json");
        let session = home.join(".claude/projects/-p/s1.jsonl");
        let old = home.join(".claude/projects/-p/s0.jsonl");
        write_transcript(&session, &[turn("the first question")], NOW - 60);
        write_transcript(&old, &[turn("an old question")], NOW - 400 * 3600);
        let opts = Options::default();
        let pass = |hive: &mut Archive, opts: &Options| {
            index_with(Some(hive), &home, &state, "desk", opts, NOW)
        };

        let mut hive = Archive {
            gone: true,
            ..Archive::default()
        };
        assert!(pass(&mut hive, &opts).is_err());
        hive.gone = false;
        assert_eq!(pass(&mut hive, &opts).unwrap().turns, 1);
        assert_eq!(pass(&mut hive, &opts).unwrap(), Tally::default());

        let both = [turn("the first question"), turn("the second question")];
        write_transcript(&session, &both, NOW - 30);
        assert_eq!(pass(&mut hive, &opts).unwrap().turns, 1);
        assert_eq!(hive.turns[1].turn_index, 1);

        let all = Options { all: true, ..opts };
        assert_eq!(pass(&mut hive, &all).unwrap().turns, 1);
        assert!(hive.turns.iter().any(|t| t.session_id == "s0"));
    }

    /// A pass of the hive's own over one home.
    struct Pass {
        dir: TempDir,
        hive: Archive,
    }

    impl Pass {
        fn new() -> Pass {
            Pass {
                dir: TempDir::new().unwrap(),
                hive: Archive::default(),
            }
        }

        fn write(&self, name: &str, says: &[&str], at: u64) {
            let path = self.dir.path().join(".claude/projects/-p").join(name);
            let turns: Vec<_> = says.iter().map(|text| turn(text)).collect();
            write_transcript(&path, &turns, at);
        }

        fn run(&mut self, all: bool) -> Tally {
            self.try_run(all).unwrap()
        }

        /// A run that loses the hive after one request. Whether it failed.
        fn cut_off(&mut self, all: bool) -> bool {
            self.hive.left = Some(1);
            let failed = self.try_run(all).is_err();
            self.hive.left = None;
            failed
        }

        fn try_run(&mut self, all: bool) -> Result<Tally, String> {
            let opts = Options {
                all,
                ..Options::default()
            };
            let state = self.dir.path().join("state/index.json");
            let home = self.dir.path();
            index_with(Some(&mut self.hive), home, &state, "desk", &opts, NOW)
        }

        fn texts(&self) -> Vec<&str> {
            let mut turns: Vec<_> = self.hive.turns.iter().collect();
            turns.sort_by_key(|t| (&t.session_id, t.turn_index));
            let topic = |t: &'_ NewSessionTurn| t.text.find(':').unwrap();
            let topics = turns.iter().map(|t| &t.text["About ".len()..topic(t)]);
            topics.collect()
        }
    }

    #[test]
    fn a_hive_restored_from_a_backup_is_sent_what_it_lost() {
        let mut pass = Pass::new();
        pass.write("s1.jsonl", &["one", "two"], NOW - 60);
        pass.write("s0.jsonl", &["an old one"], NOW - 400 * 3600);
        pass.write("s9.jsonl", &["old and never sent"], NOW - 400 * 3600);
        std::fs::remove_file(pass.dir.path().join(".claude/projects/-p/s9.jsonl")).unwrap();
        assert_eq!(pass.run(true).turns, 3);
        pass.write("s9.jsonl", &["old and never sent"], NOW - 400 * 3600);

        // The backup had the first turn only.
        pass.hive.turns.truncate(1);
        assert_eq!(
            pass.run(false),
            Tally::default(),
            "the same copy is trusted"
        );
        pass.hive.copy = 7;
        assert_eq!(pass.run(false).turns, 2);
        assert_eq!(pass.texts(), ["an old one", "one", "two"]);
        assert_eq!(pass.run(false), Tally::default());

        // A backup from before a session was written anew has its old turns.
        pass.write("s1.jsonl", &["three"], NOW - 50);
        assert_eq!(pass.run(false).turns, 1);
        let mut old = pass.hive.turns[0].clone();
        (old.session_id, old.turn_index) = ("s1".into(), 1);
        old.text = "About two: taken back".into();
        pass.hive.turns.push(old);
        assert_eq!(pass.texts(), ["an old one", "three", "two"]);
        pass.hive.copy = 8;
        pass.run(false);
        assert_eq!(pass.texts(), ["an old one", "three"]);

        // Asked for everything, it does not go by what it noted.
        pass.hive.turns.clear();
        assert_eq!(pass.run(true).turns, 3);
    }

    /// The edit is far from where the reading stopped, and the file is no longer than before.
    #[test]
    fn a_word_changed_early_in_a_long_transcript_is_seen() {
        let mut pass = Pass::new();
        let mut says = vec!["the amber key"];
        says.extend(["filler"; 60]);
        pass.write("s1.jsonl", &says, NOW - 60);
        assert_eq!(pass.run(false).turns, 61);
        says[0] = "the cedar key";
        // By then the session is too old for a pass that goes by dates.
        pass.write("s1.jsonl", &says, NOW - 400 * 3600);
        assert_eq!(pass.run(false).turns, 1);
        assert_eq!(pass.texts()[0], "the cedar key");
        assert_eq!(pass.hive.turns.len(), 61);

        // Another file took its name, as long and written at the same time.
        says[0] = "the maple key";
        pass.write("s1.new", &says, NOW - 400 * 3600);
        let folder = pass.dir.path().join(".claude/projects/-p");
        fs::rename(folder.join("s1.new"), folder.join("s1.jsonl")).unwrap();
        assert_eq!(pass.run(false).turns, 1);
        assert_eq!(pass.texts()[0], "the maple key");
    }

    #[test]
    fn a_transcript_that_was_emptied_leaves_nothing() {
        let mut pass = Pass::new();
        pass.write("s1.jsonl", &["one", "two"], NOW - 60);
        pass.write("s2.jsonl", &[], NOW - 60);
        assert_eq!(pass.run(false).files, 1);
        pass.write("s1.jsonl", &[], NOW - 50);
        pass.run(false);
        assert!(pass.hive.turns.is_empty());
        assert_eq!(pass.run(false), Tally::default());
    }

    /// Whatever became of the file since: put back as it was, or grown too old to be looked at.
    #[test]
    fn a_replacement_that_was_cut_off_is_done_over() {
        let long = |word| vec![word; MAX_INDEX_BATCH + 50];
        let mut pass = Pass::new();
        pass.write("s1.jsonl", &long("old"), NOW - 400 * 3600);
        assert_eq!(pass.run(true).turns, MAX_INDEX_BATCH + 50);
        pass.write("s1.jsonl", &long("new"), NOW - 400 * 3600 + 1);
        assert!(pass.cut_off(false));
        // Nothing is missing in the meantime.
        assert_eq!(pass.hive.turns.len(), MAX_INDEX_BATCH + 50);

        pass.write("s1.jsonl", &long("old"), NOW - 400 * 3600);
        assert_eq!(pass.run(false).turns, MAX_INDEX_BATCH);
        assert!(pass.texts().iter().all(|&text| text == "old"));
    }

    #[test]
    fn a_transcript_written_anew_takes_the_place_of_the_old_one() {
        let mut pass = Pass::new();
        pass.write("s0.jsonl", &["another session"], NOW - 60);
        pass.write(
            "s1.jsonl",
            &["the first question", "the second question"],
            NOW - 60,
        );
        pass.run(false);
        pass.write("s1.jsonl", &["shorter"], NOW - 50);
        assert_eq!(pass.run(false).turns, 1);
        assert_eq!(pass.texts(), ["another session", "shorter"]);
        // Longer than before, and as long as before.
        for (at, says) in [
            (NOW - 40, ["another start", "and more of it"]),
            (NOW - 39, ["another stare", "and more of us"]),
        ] {
            pass.write("s1.jsonl", &says, at);
            assert_eq!(pass.run(false).turns, 2);
            assert_eq!(pass.texts(), ["another session", says[0], says[1]]);
        }
        assert_eq!(pass.run(false), Tally::default());
    }

    /// An append is cut off after its first batch, and the file put back as it was.
    #[test]
    fn an_addition_that_was_cut_off_is_taken_back_with_the_file() {
        let mut pass = Pass::new();
        pass.write("s1.jsonl", &["one"], NOW - 60);
        pass.run(false);
        pass.write("s1.jsonl", &vec!["one"; MAX_INDEX_BATCH + 50], NOW - 50);
        assert!(pass.cut_off(false));
        assert!(pass.hive.turns.len() > 1);
        pass.write("s1.jsonl", &["one"], NOW - 60);
        pass.run(false);
        assert_eq!(pass.texts(), ["one"]);

        // A first import, of a session that a pass by dates would not look at.
        pass.write(
            "s2.jsonl",
            &vec!["old"; MAX_INDEX_BATCH + 50],
            NOW - 400 * 3600,
        );
        assert!(pass.cut_off(true));
        pass.run(false);
        assert_eq!(pass.hive.turns.len(), MAX_INDEX_BATCH + 51);
        assert_eq!(pass.run(false), Tally::default());
    }

    /// A session has one archive, whichever of its files is read: the one written last.
    #[test]
    fn two_files_of_one_session_are_not_mixed() {
        let mut pass = Pass::new();
        pass.write("../-p/s1.jsonl", &["one", "two"], NOW - 60);
        pass.run(false);
        pass.write("../-q/s1.jsonl", &["one"], NOW - 90);
        for all in [false, true] {
            pass.run(all);
            assert_eq!(pass.texts(), ["one", "two"], "the older one adds nothing");
        }
        pass.write("../-q/s1.jsonl", &["other", "words", "here"], NOW - 50);
        pass.run(false);
        assert_eq!(pass.texts(), ["other", "words", "here"]);
        pass.write("../-p/s1.jsonl", &["one", "two", "three", "four"], NOW - 40);
        pass.run(false);
        assert_eq!(pass.texts(), ["one", "two", "three", "four"]);
    }

    /// The file is replaced after it was found and while it is read.
    #[test]
    fn the_mark_is_that_of_the_bytes_the_turns_came_from() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("s1.jsonl");
        write_transcript(&path, &[turn("amber"), turn("birch")], NOW);
        let tf = make_transcript(Harness::Claude, path.clone(), None).unwrap();
        let mut file = File::open(&path).unwrap();
        write_transcript(
            &dir.path().join("new"),
            &[turn("cedar"), turn("birch")],
            NOW,
        );
        fs::rename(dir.path().join("new"), &path).unwrap();
        let read = read_turns(&tf, &mut file, Sha256::new(), 0, 0, "desk").unwrap();
        assert!(read.turns[0].text.contains("amber"));
        let mark = FileWatermark {
            byte_offset: read.byte_offset,
            next_turn_index: 2,
            hash: Some(read.hash),
            ..FileWatermark::default()
        };
        let next = read_on(&tf, Some(&mark), false, "desk").unwrap();
        assert!(next.whole && next.piece.turns[0].text.contains("cedar"));
        // With the mark of what is there now, there is nothing to read.
        let mark = FileWatermark {
            hash: Some(next.piece.hash),
            ..mark
        };
        let last = read_on(&tf, Some(&mark), false, "desk").unwrap();
        assert!(!last.whole && !last.is_new());
        assert_eq!(Some(last.piece.hash), mark.hash);
    }

    #[test]
    fn what_is_kept_back_here_is_counted() {
        let mut pass = Pass::new();
        let secret = format!("password: {}", "hunter2-Xk93jd82kLm");
        pass.write("s1.jsonl", &["one", &secret], NOW - 60);
        let tally = pass.run(false);
        assert_eq!((tally.turns, tally.withheld), (1, 1));
    }

    #[test]
    fn a_dry_run_leaves_everything_to_be_read() {
        let dir = TempDir::new().unwrap();
        let session = dir.path().join(".claude/projects/-p/s1.jsonl");
        write_transcript(&session, &[turn("a question")], NOW - 60);
        let state = dir.path().join("index.json");
        let opts = Options::default();
        let tally = index_with(None, dir.path(), &state, "desk", &opts, NOW).unwrap();
        assert_eq!((tally.files, tally.turns), (1, 1));
        assert!(!state.exists());
    }

    #[test]
    fn index_requests_stay_under_the_hives_line_limit() {
        let turn = |i: i64, text: String| NewSessionTurn {
            harness: "claude".into(),
            session_id: "s1".into(),
            machine: "desk".into(),
            turn_index: i,
            role: "ASSISTANT".into(),
            text,
            ts: 1,
            dated: true,
        };
        let key = SessionKey {
            harness: "claude".into(),
            session_id: "s1".into(),
        };
        // 200 turns of 2,000 three-byte characters: 1.2 MB of text in one count-sized batch.
        let heavy: Vec<NewSessionTurn> = (0..200)
            .map(|i| turn(i, "\u{2502}".repeat(2_000)))
            .collect();
        let batches = index_batches(&heavy, &key, 0);
        assert!(batches.len() >= 3, "{}", batches.len());
        let mut seen = 0;
        for (b, span) in &batches {
            let line = serde_json::to_string(&Request::IndexSessionTurns {
                turns: b.to_vec(),
                replaces: Some(span.clone()),
            })
            .unwrap();
            assert_eq!(span.from, seen);
            assert!(line.len() < 1 << 20, "{}", line.len());
            assert!(!b.is_empty() && b.len() <= MAX_INDEX_BATCH);
            assert_eq!(
                b[0].turn_index, seen,
                "batches are in order with nothing skipped"
            );
            seen += b.len() as i64;
            assert_eq!(span.to, (seen < 200).then_some(seen));
        }
        assert_eq!(seen, 200);

        // Small turns are cut by count alone.
        let light: Vec<NewSessionTurn> = (0..450).map(|i| turn(i, "ok".into())).collect();
        let sizes: Vec<usize> = index_batches(&light, &key, 0)
            .iter()
            .map(|(b, _)| b.len())
            .collect();
        assert_eq!(sizes, vec![200, 200, 50]);
        // The end of a session of which nothing is left.
        let [(none, span)] = &index_batches(&[], &key, 3)[..] else {
            panic!("one request");
        };
        assert!(none.is_empty() && (span.from, span.to) == (3, None));
    }

    #[test]
    fn indexed_turns_carry_the_records_own_time_and_fall_back_to_the_files() {
        let dir = TempDir::new().unwrap();
        let said = "a turn that is long enough to be indexed";
        let index = |harness, lines: &[String]| {
            let path = write_transcript(&dir.path().join("t.jsonl"), lines, 4242);
            let tf = make_transcript(harness, path, Some("s1".into())).unwrap();
            let Piece { turns, .. } = read_turns_for_index(&tf, 0, 0, "testbox").unwrap();
            turns.iter().map(|t| t.ts).collect::<Vec<i64>>()
        };

        let claude = |timestamp: Option<&str>| {
            let mut record = json!({"type": "user", "message": {"content": said}});
            if let Some(ts) = timestamp {
                record["timestamp"] = json!(ts);
            }
            record.to_string()
        };
        assert_eq!(
            index(
                Harness::Claude,
                &[
                    claude(Some("2026-12-09T03:27:49.809Z")),
                    claude(None),
                    claude(Some("not a time")),
                ]
            ),
            [1_796_786_869, 4242, 4242]
        );

        let codex = json!({
            "timestamp": "2026-12-07T23:14:24.170Z",
            "type": "response_item",
            "payload": {"type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": said}]}
        });
        assert_eq!(index(Harness::Codex, &[codex.to_string()]), [1_796_685_264]);

        let antigravity = json!({
            "type": "USER_INPUT", "content": said, "created_at": "2026-12-07T23:14:24Z"
        });
        assert_eq!(
            index(Harness::Antigravity, &[antigravity.to_string()]),
            [1_796_685_264]
        );
    }

    #[test]
    fn state_entries_for_transcripts_gone_over_a_week_are_dropped() {
        let (present, gone) = ("claude/here".to_owned(), "claude/gone".to_owned());

        let mut state = IndexState::default();
        for key in [&present, &gone] {
            state.files.insert(key.clone(), FileWatermark::default());
        }
        let seen = BTreeSet::from([present.clone()]);

        // First run that misses the file: remembered, not dropped.
        let first = prune_missing(&mut state, &seen, NOW);
        assert_eq!(
            first,
            Pruned {
                changed: true,
                dropped: 0
            }
        );
        assert_eq!(state.files[&gone].missing_since_secs, Some(NOW));
        assert_eq!(state.files[&present].missing_since_secs, None);

        // A week on it is still kept; a second later it goes.
        let week = STATE_PRUNE_AFTER_SECS;
        assert_eq!(
            prune_missing(&mut state, &seen, NOW + week),
            Pruned::default()
        );
        assert!(state.files.contains_key(&gone));
        let last = prune_missing(&mut state, &seen, NOW + week + 1);
        assert_eq!(
            last,
            Pruned {
                changed: true,
                dropped: 1
            }
        );
        assert_eq!(state.files.keys().collect::<Vec<_>>(), [&present]);

        // A file that comes back within the week loses the mark.
        state.files.insert(gone.clone(), FileWatermark::default());
        prune_missing(&mut state, &seen, NOW);
        let seen = BTreeSet::from([present.clone(), gone.clone()]);
        assert!(prune_missing(&mut state, &seen, NOW + 60).changed);
        assert_eq!(state.files[&gone].missing_since_secs, None);
    }

    #[test]
    fn indexing_reads_whole_records_keeps_secrets_out_and_resumes_where_it_stopped() {
        let secret = "the admin password: hunter2hunter2 was pasted into the chat by mistake";
        assert!(reqall_core::validate::has_secret(secret));
        let user = |text: &str| json!({"type": "user", "message": {"content": text}}).to_string();
        let assistant = json!({
            "type": "assistant",
            "message": {"content": [{"type": "text", "text": "The fan curve is fixed now."},
                                    {"type": "tool_use", "name": "Bash"}]}
        })
        .to_string();
        let lines = [
            user("Please fix the fan curve on the box."),
            user(secret),
            "this line is not JSON".to_string(),
            json!({"type": "attachment"}).to_string(),
            user("ok"),
            assistant,
        ];
        let dir = TempDir::new().unwrap();
        let path = write_transcript(&dir.path().join("s.jsonl"), &lines, 4242);
        let whole = fs::metadata(&path).unwrap().len();
        // A record still being written: no newline yet.
        let unfinished = user("A turn that the harness has not finished writing yet.");
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        write!(f, "{}", &unfinished[..unfinished.len() - 10]).unwrap();
        let tf = make_transcript(Harness::Claude, path.clone(), Some("s1".into())).unwrap();

        let Piece {
            turns,
            byte_offset: next_off,
            next_turn_index: next_idx,
            ..
        } = read_turns_for_index(&tf, 0, 0, "testbox").unwrap();
        let got: Vec<(i64, &str, &str)> = turns
            .iter()
            .map(|t| (t.turn_index, t.role.as_str(), t.text.as_str()))
            .collect();
        // The secret turn is left out but keeps its number, so numbering stays the same
        // whether or not it is sent.
        assert_eq!(
            got,
            [
                (0, "USER", "Please fix the fan curve on the box."),
                (2, "ASSISTANT", "The fan curve is fixed now."),
            ]
        );
        assert!(
            turns
                .iter()
                .all(|t| t.harness == "claude" && t.session_id == "s1" && t.machine == "testbox")
        );
        assert_eq!(
            (next_off, next_idx),
            (whole, 3),
            "stops before the unfinished record"
        );

        // The record is finished later: the next read starts there and numbers on.
        writeln!(f, "{}", &unfinished[unfinished.len() - 10..]).unwrap();
        let tf = make_transcript(Harness::Claude, path, Some("s1".into())).unwrap();
        let Piece {
            turns,
            byte_offset: end,
            next_turn_index: next_idx,
            ..
        } = read_turns_for_index(&tf, next_off, next_idx, "testbox").unwrap();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].turn_index, 3);
        assert!(turns[0].text.starts_with("A turn that the harness"));
        assert_eq!((end, next_idx), (tf.size, 4));

        // Nothing new: nothing read.
        assert!(
            read_turns_for_index(&tf, end, next_idx, "testbox")
                .unwrap()
                .turns
                .is_empty()
        );

        // A long turn is clipped to what the hive stores.
        let long = write_transcript(
            &dir.path().join("long.jsonl"),
            &[user(&"word ".repeat(2000))],
            4242,
        );
        let tf = make_transcript(Harness::Claude, long, None).unwrap();
        let Piece { turns, .. } = read_turns_for_index(&tf, 0, 0, "testbox").unwrap();
        assert!(turns[0].text.chars().count() <= reqall_core::sessions::MAX_TURN_CHARS + 1);
    }

    #[test]
    fn a_record_torn_inside_a_character_does_not_stop_the_transcript() {
        // The harness was killed in the middle of writing a two-byte letter; resumed, it
        // appended its next record to the torn one.
        let user = |text: &str| json!({"type": "user", "message": {"content": text}}).to_string();
        let mut bytes = format!("{}\n", user("The first turn, before the crash.")).into_bytes();
        let torn = user("A caf\u{e9} by the river, and more words.");
        let cut = torn.find('\u{e9}').unwrap() + 1;
        bytes.extend(&torn.as_bytes()[..cut]);
        bytes.extend(format!("{}\n", user("Appended straight after it.")).bytes());
        bytes.extend(format!("{}\n", user("The last turn, after the crash.")).bytes());
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("torn.jsonl");
        fs::write(&path, &bytes).unwrap();
        let tf = make_transcript(Harness::Claude, path, Some("s1".into())).unwrap();

        let Piece {
            turns,
            byte_offset: next,
            ..
        } = read_turns_for_index(&tf, 0, 0, "desk").unwrap();
        let got: Vec<(i64, &str)> = turns.iter().map(|t| (t.turn_index, &*t.text)).collect();
        let want = [
            (0, "The first turn, before the crash."),
            (1, "The last turn, after the crash."),
        ];
        assert_eq!(got, want);
        assert_eq!(next, tf.size);
        let core = reqall_core::transcript::turns(Harness::Claude, bytes.as_slice());
        let core: Vec<(i64, &str)> = core.iter().map(|t| (t.index, &*t.text)).collect();
        assert_eq!(core, want, "numbered as the hive numbers them");
    }

    #[test]
    fn the_index_pass_and_core_number_turns_alike() {
        // The four-line transcript from core's test: a counted user turn, a line that is not
        // JSON, a turn under 12 characters, a counted assistant turn.
        let lines = [
            r#"{"type":"user","timestamp":"2026-12-01T21:29:10.225Z","message":{"role":"user","content":"please look at the vault design"}}"#,
            "not json",
            r#"{"type":"user","message":{"role":"user","content":"ok"}}"#,
            r#"{"type":"assistant","timestamp":"2026-12-01T21:30:00Z","message":{"role":"assistant","content":[{"type":"text","text":"Here is what I found in the design."}]}}"#,
        ]
        .map(String::from);
        let dir = TempDir::new().unwrap();
        let path = write_transcript(&dir.path().join("t.jsonl"), &lines, 4242);
        let tf = make_transcript(Harness::Claude, path, Some("s1".into())).unwrap();
        let Piece {
            turns: turns_indexed,
            ..
        } = read_turns_for_index(&tf, 0, 0, "desk").unwrap();
        let core = reqall_core::transcript::turns(
            Harness::Claude,
            std::fs::read(&tf.path).unwrap().as_slice(),
        );
        assert_eq!(
            turns_indexed
                .iter()
                .map(|t| t.turn_index)
                .collect::<Vec<_>>(),
            core.iter().map(|t| t.index).collect::<Vec<_>>()
        );
        assert_eq!(core.len(), 2);
    }

    /// Text that JavaScript cut inside an emoji is written with half of a surrogate pair. The
    /// hive passes over it in the parts of a record that hold no turn.
    #[test]
    fn a_turn_beside_text_cut_inside_an_emoji_keeps_its_number() {
        let lines = [
            r#"{"type":"user","message":{"content":[{"type":"tool_result","content":"Done \ud83d"},{"type":"text","text":"Now look at the second log too."}]}}"#,
            r#"{"type":"user","message":{"content":"And then restart the hive."}}"#,
        ]
        .map(String::from);
        let dir = TempDir::new().unwrap();
        let path = write_transcript(&dir.path().join("t.jsonl"), &lines, 4242);
        let core = reqall_core::transcript::turns(
            Harness::Claude,
            std::fs::read(&path).unwrap().as_slice(),
        );
        let core: Vec<(i64, &str)> = core.iter().map(|t| (t.index, &*t.text)).collect();
        assert_eq!(core[1], (1, "And then restart the hive."));

        let tf = make_transcript(Harness::Claude, path, Some("s1".into())).unwrap();
        let Piece {
            turns,
            next_turn_index: next,
            ..
        } = read_turns_for_index(&tf, 0, 0, "desk").unwrap();
        let indexed: Vec<(i64, &str)> = turns.iter().map(|t| (t.turn_index, &*t.text)).collect();
        assert_eq!(indexed, core);
        assert_eq!(next, 2);
    }
}
