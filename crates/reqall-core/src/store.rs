//! The SQLite store: memories, a full-text index over them, and the write log.

use std::path::Path;
use std::time::Duration;

use rusqlite::types::{FromSql, FromSqlError, FromSqlResult, ToSqlOutput, ValueRef};
use rusqlite::{Connection, OptionalExtension, Row, ToSql, backup, params};

use crate::sessions::{MAX_SESSIONS_PAGE, SessionKey, SessionRow, VaultFacts};
use crate::validate::{content_hash, simhash};
use crate::{Author, Error, Kind, Memory, NewMemory, Principal, Result, Trust};

/// Stamped into a new database as `PRAGMA user_version`. Bump it with any schema change
/// and add a migration; a file with another nonzero version is refused, not guessed at.
/// Version 3 added `sessions`; files at 1 and 2 gain it on open. Version 4 added the read log,
/// scopes, aliases, quotes and two `sessions` columns; an older file is copied first. Version 5
/// switches the FTS5 indexes to `porter unicode61` and rebuilds them on open.
const SCHEMA_VERSION: i64 = 5;

/// The copy `Store::open` makes of a file at version 1..=4 before changing it: the file's own
/// name with this added, in the same directory, mode 0600.
pub const BEFORE_V5_SUFFIX: &str = ".before-v5";

/// The longest chain of replaced notes a forget follows.
pub const MAX_CHAIN: usize = 64;

/// Created on open. Tags are one space-joined string. `memories_fts` is an
/// external-content index over `text` and `tags`, kept in step by triggers.
/// `deleted` is a soft delete, so it does not touch the index: readers filter on it.
/// `memories_supersedes` serves recall's "is this memory replaced?" check, which runs per row.
/// `content_hash` and `simhash` come from `validate` and are filled by `Store::insert`;
/// `simhash` is the u64 reinterpreted bit-for-bit as SQLite's signed INTEGER.
const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS memories (
    id           INTEGER PRIMARY KEY,
    text         TEXT    NOT NULL,
    kind         TEXT    NOT NULL,
    tags         TEXT    NOT NULL,
    scope        TEXT,
    principal    TEXT    NOT NULL,
    machine      TEXT    NOT NULL,
    session      TEXT,
    source       TEXT    NOT NULL,
    trust        TEXT    NOT NULL,
    created      INTEGER NOT NULL,
    updated      INTEGER NOT NULL,
    supersedes   INTEGER REFERENCES memories(id),
    review_by    INTEGER,
    deleted      INTEGER NOT NULL DEFAULT 0,
    private      INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT    NOT NULL,
    simhash      INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS memories_content_hash ON memories(content_hash);
CREATE INDEX IF NOT EXISTS memories_supersedes ON memories(supersedes);
CREATE INDEX IF NOT EXISTS memories_live_supersedes
    ON memories(supersedes) WHERE supersedes IS NOT NULL AND deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_created
    ON memories(created DESC, id DESC) WHERE deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_scope_created
    ON memories(scope, created DESC, id DESC) WHERE deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_kind_scope_created
    ON memories(kind, scope, created DESC, id DESC) WHERE deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_review_by
    ON memories(review_by, id) WHERE deleted = 0 AND review_by IS NOT NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    text, tags, content='memories', content_rowid='id', tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text, tags) VALUES (new.id, new.text, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text, tags)
    VALUES ('delete', old.id, old.text, old.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text, tags ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text, tags)
    VALUES ('delete', old.id, old.text, old.tags);
    INSERT INTO memories_fts(rowid, text, tags) VALUES (new.id, new.text, new.tags);
END;

CREATE TABLE IF NOT EXISTS write_log (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        INTEGER NOT NULL,
    principal TEXT    NOT NULL,
    op        TEXT    NOT NULL,
    payload   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS session_turns (
    id         INTEGER PRIMARY KEY,
    harness    TEXT    NOT NULL,
    session_id TEXT    NOT NULL,
    machine    TEXT    NOT NULL,
    turn_index INTEGER NOT NULL,
    role       TEXT    NOT NULL,
    text       TEXT    NOT NULL,
    ts         INTEGER NOT NULL,
    UNIQUE(harness, session_id, machine, turn_index)
);

CREATE INDEX IF NOT EXISTS session_turns_lookup ON session_turns(harness, session_id);
CREATE INDEX IF NOT EXISTS session_turns_ts ON session_turns(ts DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS session_turns_fts USING fts5(
    text, content='session_turns', content_rowid='id', tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS session_turns_ai AFTER INSERT ON session_turns BEGIN
    INSERT INTO session_turns_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS session_turns_ad AFTER DELETE ON session_turns BEGIN
    INSERT INTO session_turns_fts(session_turns_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS session_turns_au AFTER UPDATE OF text ON session_turns BEGIN
    INSERT INTO session_turns_fts(session_turns_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
    INSERT INTO session_turns_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS sessions (
    id         INTEGER PRIMARY KEY,
    harness    TEXT    NOT NULL,
    session_id TEXT    NOT NULL,
    machine    TEXT    NOT NULL,
    project    TEXT,
    parent     TEXT,
    first_ts   INTEGER,
    last_ts    INTEGER,
    turns      INTEGER NOT NULL DEFAULT 0,
    vault_path TEXT,
    raw_len    INTEGER NOT NULL DEFAULT 0,
    zst_len    INTEGER NOT NULL DEFAULT 0,
    sha256     TEXT,
    uploaded   INTEGER,
    purged     INTEGER NOT NULL DEFAULT 0,
    handoff    INTEGER REFERENCES memories(id),
    -- raw_len when the file was last repacked: a repack is due again only once it differs.
    repacked_raw_len INTEGER NOT NULL DEFAULT 0,
    -- When the vault file last changed (a commit, or a repack that rewrote it), Unix seconds.
    file_changed INTEGER,
    -- The session string this session's hive calls carry (a T3 thread id, cut to 128
    -- characters), once known.
    thread     TEXT,
    -- 'owner' | 'agent'; NULL: not known.
    opened_by  TEXT,
    UNIQUE(harness, session_id, machine)
);

CREATE INDEX IF NOT EXISTS sessions_thread ON sessions(thread);
CREATE INDEX IF NOT EXISTS sessions_session_id ON sessions(session_id);
CREATE INDEX IF NOT EXISTS sessions_brief_candidates
    ON sessions(coalesce(last_ts, uploaded) DESC, id DESC)
    WHERE parent IS NULL AND opened_by = 'owner' AND purged = 0;
CREATE INDEX IF NOT EXISTS memories_session ON memories(session);
CREATE INDEX IF NOT EXISTS memories_kind_scope ON memories(kind, scope);

-- Every read of the hive an agent made: what was asked and what came back.
CREATE TABLE IF NOT EXISTS read_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        INTEGER NOT NULL,
    principal TEXT    NOT NULL,
    machine   TEXT    NOT NULL,
    session   TEXT,
    op        TEXT    NOT NULL,   -- 'recall' | 'session_search' | 'brief'
    query     TEXT,               -- what was asked; NULL for a brief
    scope     TEXT,               -- the scope asked for, or the one a brief was built for
    matched   TEXT,               -- brief: the name or alias found in the first message
    ids       TEXT    NOT NULL,   -- JSON array: memory ids (recall, brief) or session_turns ids (session_search)
    sessions  TEXT    NOT NULL,   -- JSON array of harness/session_id@machine keys a brief pointed at
    chars     INTEGER NOT NULL    -- characters handed over
);
CREATE INDEX IF NOT EXISTS read_log_ts ON read_log(ts);

CREATE TABLE IF NOT EXISTS scopes (
    name    TEXT PRIMARY KEY,
    kind    TEXT,                 -- 'project' | 'machine'; nothing writes it yet
    created INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS aliases (
    alias     TEXT PRIMARY KEY,   -- lower case, single spaces
    scope     TEXT    NOT NULL REFERENCES scopes(name),
    principal TEXT    NOT NULL,
    created   INTEGER NOT NULL
);
-- A preference's quote: the owner's words, and where the hive found them.
CREATE TABLE IF NOT EXISTS quotes (
    memory_id  INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    text       TEXT    NOT NULL,  -- the owner's words, whitespace collapsed
    harness    TEXT,              -- where they were found, or where the writer said to look
    session_id TEXT,
    machine    TEXT,
    turn_index INTEGER,
    thread     TEXT,              -- the writer's own session string, searched when no session was named
    checked    INTEGER            -- Unix seconds when the hive found the words; NULL: not found yet
);
CREATE INDEX IF NOT EXISTS quotes_session ON quotes(harness, session_id);

-- The record of a purge: the hive never stores or indexes this session again, whether or not
-- it has a row in `sessions`, and on every machine.
CREATE TABLE IF NOT EXISTS purged_sessions (
    harness    TEXT    NOT NULL,
    session_id TEXT    NOT NULL,
    at         INTEGER NOT NULL,
    PRIMARY KEY (harness, session_id)
);

-- One row: which copy of the database this is. A restored one gets a new id, so that whoever
-- keeps track of what it was sent can tell that some of it may be gone.
CREATE TABLE IF NOT EXISTS copy (id TEXT NOT NULL);
";

/// The `sessions` columns in the order `session_from_row` reads them.
pub(crate) const SESSION_COLUMNS: &str = "id, harness, session_id, machine, project, parent, first_ts, \
     last_ts, turns, vault_path, raw_len, zst_len, sha256, uploaded, purged, handoff, \
     repacked_raw_len, file_changed, thread, opened_by";

/// Reads a row selected with `SESSION_COLUMNS`. The lengths are u64 stored bit-for-bit as
/// SQLite's signed INTEGER, as `simhash` is.
pub(crate) fn session_from_row(row: &Row<'_>) -> rusqlite::Result<SessionRow> {
    Ok(SessionRow {
        id: row.get(0)?,
        harness: row.get(1)?,
        session_id: row.get(2)?,
        machine: row.get(3)?,
        project: row.get(4)?,
        parent: row.get(5)?,
        first_ts: row.get(6)?,
        last_ts: row.get(7)?,
        turns: row.get(8)?,
        vault_path: row.get(9)?,
        raw_len: row.get::<_, i64>(10)? as u64,
        zst_len: row.get::<_, i64>(11)? as u64,
        sha256: row.get(12)?,
        uploaded: row.get(13)?,
        purged: row.get(14)?,
        handoff: row.get(15)?,
        repacked_raw_len: row.get::<_, i64>(16)? as u64,
        file_changed: row.get(17)?,
        thread: row.get(18)?,
        opened_by: row.get(19)?,
    })
}

/// The `memories` columns in the order `memory_from_row` reads them.
pub(crate) const MEMORY_COLUMNS: &str = "id, text, kind, tags, scope, principal, machine, session, \
     source, trust, created, updated, supersedes, review_by, deleted, private";

/// Stores the enums as their serde names (`source-note`, `local-model`, `llama`), so the
/// database and the wire format share one spelling.
macro_rules! sql_as_serde_string {
    ($($t:ty),+) => {$(
        impl ToSql for $t {
            fn to_sql(&self) -> rusqlite::Result<ToSqlOutput<'_>> {
                match serde_json::to_value(self) {
                    Ok(serde_json::Value::String(s)) => Ok(s.into()),
                    Ok(other) => Err(rusqlite::Error::ToSqlConversionFailure(
                        format!("expected a string, got {other}").into(),
                    )),
                    Err(e) => Err(rusqlite::Error::ToSqlConversionFailure(Box::new(e))),
                }
            }
        }

        impl FromSql for $t {
            fn column_result(value: ValueRef<'_>) -> FromSqlResult<Self> {
                let name = value.as_str()?.to_owned();
                serde_json::from_value(serde_json::Value::String(name))
                    .map_err(|e| FromSqlError::Other(Box::new(e)))
            }
        }
    )+};
}

sql_as_serde_string!(Kind, Trust, Principal);

/// Reads a row selected with `MEMORY_COLUMNS`.
pub(crate) fn memory_from_row(row: &Row<'_>) -> rusqlite::Result<Memory> {
    let tags: String = row.get(3)?;
    Ok(Memory {
        id: row.get(0)?,
        text: row.get(1)?,
        kind: row.get(2)?,
        tags: tags.split_whitespace().map(str::to_owned).collect(),
        scope: row.get(4)?,
        author: Author {
            principal: row.get(5)?,
            machine: row.get(6)?,
            session: row.get(7)?,
        },
        source: row.get(8)?,
        trust: row.get(9)?,
        created: row.get(10)?,
        updated: row.get(11)?,
        supersedes: row.get(12)?,
        review_by: row.get(13)?,
        deleted: row.get(14)?,
        private: row.get(15)?,
    })
}

/// One appended row of the write log: what a replica would replay.
#[derive(Debug, Clone, PartialEq)]
pub struct LogEntry {
    pub seq: i64,
    pub ts: i64,
    pub principal: Principal,
    pub op: String,
    pub payload: serde_json::Value,
}

pub struct Store {
    conn: Connection,
}

/// Moves everything in `path`'s WAL into the file itself and empties the WAL, without opening
/// it as a hive database: no schema is created or checked, so this also works on a file from
/// a newer build. `Ok(false)` when another connection held the WAL and it could not be fully
/// folded; an error when the file cannot be opened as SQLite at all (it is damaged).
pub fn fold_wal(path: &Path) -> Result<bool> {
    let conn = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    conn.busy_timeout(Duration::from_millis(5000))?;
    let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))?;
    Ok(busy == 0)
}

/// What [`inspect_file`] found in a database file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileReport {
    /// `PRAGMA user_version`: the schema the file was written with.
    pub schema_version: i64,
    /// `Ok` when SQLite's integrity check passes, otherwise what it reported.
    pub integrity: std::result::Result<(), String>,
    /// Memory rows, forgotten ones included.
    pub memories: i64,
    /// Archived session turns (0 in a file from before the archive existed).
    pub session_turns: i64,
}

impl FileReport {
    /// Whether this build can open the file as a hive database.
    pub fn readable_by_this_build(&self) -> bool {
        (1..=SCHEMA_VERSION).contains(&self.schema_version)
    }
}

/// Whether the database is neither a store nor still empty.
fn is_another_programs(conn: &Connection) -> rusqlite::Result<bool> {
    // Every version of a store has these two tables.
    conn.query_row(
        "SELECT count(*) > 0 AND sum(name IN ('memories', 'write_log')) < 2 \
         FROM sqlite_schema WHERE type = 'table' AND name NOT GLOB 'sqlite_*'",
        [],
        |r| r.get(0),
    )
}

/// Checks a database file without changing it or leaving anything beside it: a backup, or a
/// file about to be restored. The file is opened read-only and immutable, so no WAL or shared
/// memory file is created, and it must not be in use by a hive.
pub fn inspect_file(path: &Path) -> Result<FileReport> {
    let conn = Connection::open_with_flags(
        immutable_uri(path),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_URI,
    )?;
    let schema_version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
    let found: Vec<String> = conn
        .prepare("PRAGMA integrity_check")?
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<_>>()?;
    let integrity = if found.len() == 1 && found[0].eq_ignore_ascii_case("ok") {
        Ok(())
    } else {
        Err(found.join("; "))
    };
    if integrity.is_ok() && is_another_programs(&conn)? {
        return Err(Error::NotAStore);
    }
    let count = |table: &str| -> Result<i64> {
        let exists: bool = conn.query_row(
            "SELECT count(*) > 0 FROM sqlite_master WHERE type = 'table' AND name = ?1",
            [table],
            |r| r.get(0),
        )?;
        if !exists {
            return Ok(0);
        }
        Ok(conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))?)
    };
    Ok(FileReport {
        schema_version,
        integrity,
        memories: count("memories")?,
        session_turns: count("session_turns")?,
    })
}

/// Lists `scope` in `scopes`, if it is not there yet.
pub(crate) fn add_scope(conn: &Connection, scope: &str, now: i64) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO scopes (name, created) VALUES (?1, ?2)",
        params![scope, now],
    )?;
    Ok(())
}

/// `path` as an SQLite URI that opens it read-only and immutable: nothing is created beside it.
fn immutable_uri(path: &Path) -> String {
    let mut uri = String::from("file:");
    for ch in path.to_string_lossy().chars() {
        match ch {
            '%' => uri.push_str("%25"),
            '?' => uri.push_str("%3f"),
            '#' => uri.push_str("%23"),
            other => uri.push(other),
        }
    }
    uri.push_str("?immutable=1");
    uri
}

/// Checks that `path` is a valid SQLite database and reads its `user_version` without changing it.
fn version_of_copy(path: &Path) -> std::result::Result<i64, String> {
    let conn = Connection::open_with_flags(
        immutable_uri(path),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_URI,
    )
    .map_err(|e| e.to_string())?;
    // Reading the schema proves the file is a database, not just a file SQLite would accept.
    conn.query_row("SELECT count(*) FROM sqlite_master", [], |r| {
        r.get::<_, i64>(0)
    })
    .map_err(|e| e.to_string())?;
    conn.pragma_query_value(None, "user_version", |r| r.get(0))
        .map_err(|e| e.to_string())
}

/// Whether `a` and `b` have byte-for-byte identical contents.
fn files_identical(a: &Path, b: &Path) -> std::io::Result<bool> {
    use std::io::Read;
    let ma = std::fs::metadata(a)?;
    let mb = std::fs::metadata(b)?;
    if ma.len() != mb.len() {
        return Ok(false);
    }
    let mut fa = std::fs::File::open(a)?;
    let mut fb = std::fs::File::open(b)?;
    let mut ba = [0u8; 8192];
    let mut bb = [0u8; 8192];
    loop {
        let na = fa.read(&mut ba)?;
        if na == 0 {
            return Ok(true);
        }
        fb.read_exact(&mut bb[..na])?;
        if ba[..na] != bb[..na] {
            return Ok(false);
        }
    }
}

/// Whether a non-empty WAL sits beside `path` or its canonical symlink target, meaning the
/// main database file's bytes alone do not hold the whole committed state.
fn has_nonempty_wal(path: &Path) -> bool {
    let wal_nonempty = |p: &Path| {
        let mut wal = p.as_os_str().to_owned();
        wal.push("-wal");
        std::fs::metadata(std::path::PathBuf::from(wal)).is_ok_and(|m| m.len() > 0)
    };
    if wal_nonempty(path) {
        return true;
    }
    if let Ok(canon) = std::fs::canonicalize(path)
        && canon != path
        && wal_nonempty(&canon)
    {
        return true;
    }
    false
}

/// How long the copy waits on a source another process holds locked before it gives up.
const COPY_BUSY_LIMIT: Duration = Duration::from_secs(10);

/// Copies the file `conn` has open, at schema version `found`, to `<path>.before-v5` with
/// SQLite's online backup, mode 0600, and checks the copy reads back at the same version.
///
/// The copy is written to `<target>.partial` and renamed into place once it reads back, so a
/// file at the final name is always whole; a `.partial` left by a run that was killed is
/// removed and made again. An existing `<path>.before-v5` is reused ONLY when it is a regular
/// file of its own (not a link to the database), no non-empty WAL sits beside `path`, and its
/// bytes are identical to `path`. When `<path>.before-v5` holds another valid SQLite database
/// (e.g. from an earlier migration or a different database), it is preserved untouched and a
/// fresh verified copy is written to the first free `<path>.before-v5.<n>` sibling. Anything
/// else there (a directory, link to `path`, or non-database file) refuses the migration.
fn copy_before_migration(conn: &Connection, path: &Path, found: i64) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let fail = |why: String| Error::PreMigrationCopy(why);
    let beside = |suffix: &str| {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        std::path::PathBuf::from(name)
    };
    let mut copy = beside(BEFORE_V5_SUFFIX);
    if let Ok(there) = std::fs::symlink_metadata(&copy) {
        if !there.file_type().is_file() {
            return Err(fail(format!(
                "{} is there already and is not a regular file",
                copy.display()
            )));
        }
        let source = std::fs::metadata(path).map_err(|e| fail(e.to_string()))?;
        if (there.dev(), there.ino()) == (source.dev(), source.ino()) {
            return Err(fail(format!(
                "{} is the database itself under another name",
                copy.display()
            )));
        }
        match version_of_copy(&copy) {
            Ok(v) => {
                if v == found
                    && !has_nonempty_wal(path)
                    && !has_nonempty_wal(&copy)
                    && files_identical(path, &copy).unwrap_or(false)
                {
                    return Ok(());
                }
                // Preserve the existing recovery database untouched and allocate a fresh
                // collision-free sibling name for this migration's verified backup.
                let mut chosen = None;
                for n in 1..=10_000u32 {
                    let cand = beside(&format!("{BEFORE_V5_SUFFIX}.{n}"));
                    if std::fs::symlink_metadata(&cand).is_err() {
                        chosen = Some(cand);
                        break;
                    }
                }
                copy = chosen.ok_or_else(|| {
                    fail(format!(
                        "too many existing {} copies beside {}",
                        BEFORE_V5_SUFFIX,
                        path.display()
                    ))
                })?;
            }
            Err(e) => {
                return Err(fail(format!(
                    "{} is there already and is not a database: {e}",
                    copy.display()
                )));
            }
        }
    }
    let partial = {
        let mut name = copy.as_os_str().to_owned();
        name.push(".partial");
        std::path::PathBuf::from(name)
    };
    match std::fs::symlink_metadata(&partial) {
        Ok(left) if left.file_type().is_file() => {
            std::fs::remove_file(&partial).map_err(|e| {
                fail(format!(
                    "cannot remove the unfinished {}: {e}",
                    partial.display()
                ))
            })?;
        }
        Ok(_) => {
            return Err(fail(format!(
                "{} is there and is not a regular file",
                partial.display()
            )));
        }
        Err(_) => {}
    }
    let made = (|| -> std::result::Result<(), String> {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&partial)
            .map_err(|e| e.to_string())?;
        let mut dest = Connection::open(&partial).map_err(|e| e.to_string())?;
        {
            let b = backup::Backup::new(conn, &mut dest).map_err(|e| e.to_string())?;
            let started = std::time::Instant::now();
            loop {
                match b.step(256).map_err(|e| e.to_string())? {
                    backup::StepResult::Done => break,
                    backup::StepResult::More => {}
                    backup::StepResult::Busy | backup::StepResult::Locked => {
                        if started.elapsed() > COPY_BUSY_LIMIT {
                            return Err("the database stayed locked by another process".into());
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    other => return Err(format!("the copy stopped: {other:?}")),
                }
            }
        }
        drop(dest);
        match version_of_copy(&partial)? {
            v if v == found => {}
            v => return Err(format!("the copy reads as version {v}, not {found}")),
        }
        std::fs::rename(&partial, &copy).map_err(|e| e.to_string())
    })();
    if let Err(why) = made {
        let _ = std::fs::remove_file(&partial);
        return Err(fail(format!("{}: {why}", copy.display())));
    }
    Ok(())
}

/// What `Store::purge` did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Purged {
    /// The ids removed, in the order asked.
    pub removed: Vec<i64>,
    /// The ids asked for that did not exist.
    pub missing: Vec<i64>,
}

/// What the read log says in place of a scope that is gone.
const GONE_SCOPE: &str = "(gone)";

/// Takes away the names of scopes that nothing is in, and out of the read log everything that was
/// asked. Any of it may hold what is being purged, and which of it does cannot always be told: a
/// query may have found nothing, a turn may have been indexed anew since, a note may have been in
/// another scope before. The counts stay.
fn forget_what_was_asked(conn: &Connection) -> Result<()> {
    conn.execute(
        "DELETE FROM scopes \
         WHERE NOT EXISTS (SELECT 1 FROM memories WHERE scope = scopes.name) \
           AND NOT EXISTS (SELECT 1 FROM sessions WHERE project = scopes.name) \
           AND NOT EXISTS (SELECT 1 FROM aliases WHERE scope = scopes.name)",
        [],
    )?;
    conn.execute(
        "UPDATE read_log SET query = NULL, matched = NULL, \
           scope = CASE WHEN scope IS NULL OR scope IN (SELECT name FROM scopes) \
                        THEN scope ELSE ?1 END",
        [GONE_SCOPE],
    )?;
    Ok(())
}

impl Store {
    /// Opens (creating if needed) the database at `path` in WAL mode.
    /// A file at an older schema version is first copied beside itself (`BEFORE_V5_SUFFIX`);
    /// when that copy cannot be made, nothing is changed. Nor is another program's database.
    pub fn open(path: &Path) -> Result<Store> {
        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_millis(5000))?;
        if is_another_programs(&conn)? {
            return Err(Error::NotAStore);
        }
        let found: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if (1..SCHEMA_VERSION).contains(&found) {
            copy_before_migration(&conn, path, found)?;
        }
        let mode: String =
            conn.pragma_update_and_check(None, "journal_mode", "WAL", |r| r.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(Error::NotWal(mode));
        }
        Store::init(conn)
    }

    /// Opens an existing database read-only, beside a hive that may be writing it: nothing is
    /// created, migrated or written, and a read waits (up to the busy timeout) rather than fail
    /// while the hive checkpoints. Refused unless the file is at this build's schema version.
    pub fn open_read_only(path: &Path) -> Result<Store> {
        let conn = Connection::open_with_flags(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(Duration::from_millis(5000))?;
        let found: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if found != SCHEMA_VERSION {
            return Err(Error::SchemaVersion {
                found,
                expected: SCHEMA_VERSION,
            });
        }
        Ok(Store { conn })
    }

    /// A private, empty database (for tests). Not WAL: SQLite keeps memory databases in `memory` mode.
    pub fn open_in_memory() -> Result<Store> {
        Store::init(Connection::open_in_memory()?)
    }

    fn init(mut conn: Connection) -> Result<Store> {
        conn.busy_timeout(Duration::from_millis(5000))?;
        // Every transaction here writes. One that began with a read would not wait out another
        // process's write (the hive's, a backup's, a prune's) but fail at once.
        conn.set_transaction_behavior(rusqlite::TransactionBehavior::Immediate);
        conn.pragma_update(None, "foreign_keys", true)?;
        let found: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if !(0..=SCHEMA_VERSION).contains(&found) {
            return Err(Error::SchemaVersion {
                found,
                expected: SCHEMA_VERSION,
            });
        }
        // One transaction: a migration that fails part way leaves the file as it was.
        let tx = conn.transaction()?;
        // A `sessions` table from version 3 lacks the version 4 columns, and `SCHEMA` indexes
        // one of them. A file at 1 or 2 has no such table and gets the columns from `SCHEMA`.
        let has_sessions: bool = tx.query_row(
            "SELECT count(*) > 0 FROM pragma_table_info('sessions')",
            [],
            |r| r.get(0),
        )?;
        if has_sessions {
            for column in ["thread", "opened_by"] {
                let present: bool = tx.query_row(
                    "SELECT count(*) > 0 FROM pragma_table_info('sessions') WHERE name = ?1",
                    [column],
                    |r| r.get(0),
                )?;
                if !present {
                    tx.execute_batch(&format!("ALTER TABLE sessions ADD COLUMN {column} TEXT"))?;
                }
            }
        }
        // Older schema versions used the default unicode61 FTS5 tokenizer; `CREATE VIRTUAL TABLE
        // IF NOT EXISTS` would preserve the old tokenizer, so recreate and rebuild both indexes
        // inside the migration transaction. Triggers on the content tables survive the drop.
        let rebuild_fts = (1..SCHEMA_VERSION).contains(&found);
        if rebuild_fts {
            tx.execute_batch(
                "DROP TABLE IF EXISTS memories_fts; DROP TABLE IF EXISTS session_turns_fts;",
            )?;
        }
        tx.execute_batch(SCHEMA)?;
        if rebuild_fts {
            tx.execute_batch(
                "INSERT INTO memories_fts(memories_fts) VALUES('rebuild'); \
                 INSERT INTO session_turns_fts(session_turns_fts) VALUES('rebuild');",
            )?;
        }
        if found < SCHEMA_VERSION {
            // Every scope a live shared note or a session's project names, dated by its earliest
            // note. Private-only scopes are left out so another agent's private notes never expose
            // a scope name through the shared matcher.
            tx.execute(
                "INSERT OR IGNORE INTO scopes (name, created) \
                 SELECT scope, min(created) FROM memories \
                 WHERE scope IS NOT NULL AND deleted = 0 AND private = 0 GROUP BY scope",
                [],
            )?;
            tx.execute(
                "INSERT OR IGNORE INTO scopes (name, created) \
                 SELECT project, coalesce(min(first_ts), CAST(strftime('%s', 'now') AS INTEGER)) \
                 FROM sessions WHERE project IS NOT NULL GROUP BY project",
                [],
            )?;
            // Reconcile legacy scope rows from v4 that belonged exclusively to private notes
            // (preserving any scope backed by live shared notes, session projects, or aliases).
            tx.execute(
                "DELETE FROM scopes \
                 WHERE NOT EXISTS ( \
                     SELECT 1 FROM memories \
                     WHERE scope = scopes.name AND deleted = 0 AND private = 0 \
                 ) \
                 AND NOT EXISTS (SELECT 1 FROM sessions WHERE project = scopes.name) \
                 AND NOT EXISTS (SELECT 1 FROM aliases WHERE scope = scopes.name)",
                [],
            )?;
            tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        }
        tx.execute(
            "INSERT INTO copy SELECT lower(hex(randomblob(16))) \
             WHERE NOT EXISTS (SELECT 1 FROM copy)",
            [],
        )?;
        // Migrate legacy `trust = 'claude'` rows to the generalized `agent` trust tier.
        tx.execute(
            "UPDATE memories SET trust = 'agent' WHERE trust = 'claude'",
            [],
        )?;
        // One live handoff per session used to hide an earlier scope when a later scope
        // replaced it, and a restore could leave two live in one scope. Give each scope its
        // own chain.
        crate::handoff::relink_handoffs(&tx, None)?;
        tx.commit()?;
        Ok(Store { conn })
    }

    /// Which copy of the database this is: the same until it is restored from a backup.
    pub fn copy_id(&self) -> Result<String> {
        Ok(self
            .conn
            .query_row("SELECT id FROM copy", [], |r| r.get(0))?)
    }

    /// Makes this another copy, once a backup was put in its place.
    pub fn renew_copy_id(&mut self) -> Result<()> {
        self.conn
            .execute("UPDATE copy SET id = lower(hex(randomblob(16)))", [])?;
        Ok(())
    }

    /// The connection, shared with the crate's read paths (recall's FTS queries).
    pub(crate) fn conn(&self) -> &Connection {
        &self.conn
    }

    pub(crate) fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    /// SQLite's `PRAGMA data_version`: increments whenever another connection commits to the
    /// database file. Used by long-lived readers to detect external updates cheaply.
    pub fn data_version(&self) -> Result<i64> {
        Ok(self
            .conn
            .pragma_query_value(None, "data_version", |r| r.get(0))?)
    }

    /// Stores `m` as written by `author` with the given trust, and logs it. Returns the new id.
    /// The content hash and SimHash are computed here from the text, so they cannot disagree with it.
    pub fn insert(
        &mut self,
        m: &NewMemory,
        author: &Author,
        trust: Trust,
        review_by: Option<i64>,
        now: i64,
    ) -> Result<i64> {
        let tx = self.conn.transaction()?;
        tx.execute(
            // The id is NULL, so SQLite's next one, unless the newest note was purged.
            "INSERT INTO memories (id, text, kind, tags, scope, principal, machine, session, \
                                   source, trust, created, updated, supersedes, review_by, \
                                   private, content_hash, simhash) \
             VALUES ((SELECT seq + 1 FROM sqlite_sequence WHERE name = 'memories' \
                        AND seq >= (SELECT coalesce(max(id), 0) FROM memories)), \
                     ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                m.text,
                m.kind,
                m.tags.join(" "),
                m.scope,
                author.principal,
                author.machine,
                author.session,
                m.source,
                trust,
                now,
                m.supersedes,
                review_by,
                m.private,
                content_hash(&m.text),
                simhash(&m.text) as i64,
            ],
        )?;
        let id = tx.last_insert_rowid();
        if !m.private
            && let Some(scope) = &m.scope
        {
            add_scope(&tx, scope, now)?;
        }
        let stored = Memory {
            id,
            text: m.text.clone(),
            kind: m.kind,
            tags: m.tags.clone(),
            scope: m.scope.clone(),
            author: author.clone(),
            source: m.source.clone(),
            trust,
            created: now,
            updated: now,
            supersedes: m.supersedes,
            review_by,
            deleted: false,
            private: m.private,
        };
        append_log(
            &tx,
            now,
            &author.principal,
            "insert",
            &serde_json::to_value(&stored)?,
        )?;
        tx.commit()?;
        Ok(id)
    }

    /// Whether `viewer` can see at least one live (non-deleted, non-superseded) memory filed
    /// directly under `scope`. Uses `memories_live_scope_created` and preserves visibility rules
    /// so an author's private-only scope is never redirected by fuzzy scope resolution.
    pub(crate) fn viewer_has_live_scope(&self, scope: &str, viewer: &Principal) -> Result<bool> {
        let sql = format!(
            "SELECT EXISTS(SELECT 1 FROM memories \
             WHERE {} AND scope = ?3 LIMIT 1)",
            crate::recall::VISIBLE_AND_LIVE
        );
        let mut stmt = self.conn().prepare_cached(&sql)?;
        Ok(stmt.query_row(params![viewer, viewer.is_owner(), scope], |r| r.get(0))?)
    }

    /// The memory with this id, deleted or not.
    pub fn get(&self, id: i64) -> Result<Option<Memory>> {
        let sql = format!("SELECT {MEMORY_COLUMNS} FROM memories WHERE id = ?1");
        Ok(self
            .conn()
            .query_row(&sql, [id], memory_from_row)
            .optional()?)
    }

    /// Marks a memory deleted (history is kept) and logs it. Returns `false`, writing
    /// nothing, when there is no such memory or it is already deleted.
    pub fn soft_delete(&mut self, id: i64, by: &Author, now: i64) -> Result<bool> {
        self.set_deleted(id, true, by, now)
    }

    fn set_deleted(&mut self, id: i64, deleted: bool, by: &Author, now: i64) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let changed = tx.execute(
            "UPDATE memories SET deleted = ?3, updated = ?2 WHERE id = ?1 AND deleted != ?3",
            params![id, now, deleted],
        )?;
        if changed == 0 {
            return Ok(false);
        }
        // Restoring a forgotten shared note re-registers its scope if migration or cleanup had
        // removed a scope that previously held only deleted notes.
        if !deleted {
            let row: Option<(Option<String>, bool)> = tx
                .query_row(
                    "SELECT scope, private FROM memories WHERE id = ?1",
                    [id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            if let Some((Some(scope), false)) = row {
                add_scope(&tx, &scope, now)?;
            }
        }
        append_log(
            &tx,
            now,
            &by.principal,
            if deleted { "delete" } else { "restore" },
            &serde_json::json!({ "id": id, "by": by }),
        )?;
        tx.commit()?;
        Ok(true)
    }

    /// Who last forgot memory `id`: the principal of its newest `delete` entry in the write log.
    /// None when there is none (never forgotten, or the entry was purged).
    pub fn forgotten_by(&self, id: i64) -> Result<Option<Principal>> {
        Ok(self
            .conn()
            .query_row(
                "SELECT principal FROM write_log WHERE op = 'delete' \
                 AND json_extract(payload, '$.id') = ?1 ORDER BY seq DESC LIMIT 1",
                [id],
                |r| r.get(0),
            )
            .optional()?)
    }

    /// Marks `id` deleted, and with it the notes hidden behind it in its supersede chain, in one
    /// transaction. Answers the older ids it deleted, oldest first; None, writing nothing, when
    /// `id` does not exist or is already deleted. Each older note's log entry is
    /// `{"id": <older>, "by": <by>, "with": <id>}`.
    ///
    /// The walk stops at a note with no `supersedes`, at a missing one (a purged note a
    /// replacement still points at), and at a deleted one: that hides nothing, so a note behind
    /// it that is not deleted was restored and is live. Past `MAX_CHAIN` older notes, or on a
    /// loop, it answers an error having written nothing. A handoff's cross-scope replacement
    /// links are cleared first, in this same transaction, so forgetting one scope does not
    /// delete another's.
    pub fn soft_delete_chain(
        &mut self,
        id: i64,
        by: &Author,
        now: i64,
    ) -> Result<Option<Vec<i64>>> {
        use std::collections::HashSet;
        let tx = self.conn.transaction()?;
        let head: Option<(bool, Option<i64>)> = tx
            .query_row(
                "SELECT deleted, supersedes FROM memories WHERE id = ?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((head_deleted, mut next)) = head else {
            return Ok(None);
        };
        if head_deleted {
            return Ok(None);
        }
        let session: Option<Option<String>> = tx
            .query_row(
                "SELECT session FROM memories WHERE id = ?1 AND kind = ?2",
                params![id, Kind::Handoff],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(Some(session)) = session
            && !session.is_empty()
        {
            crate::handoff::relink_handoffs(&tx, Some(&session))?;
            next = tx.query_row("SELECT supersedes FROM memories WHERE id = ?1", [id], |r| {
                r.get(0)
            })?;
        }
        // The chain behind `id`, newest older first.
        let mut chain: Vec<i64> = Vec::new();
        let mut seen: HashSet<i64> = HashSet::from([id]);
        while let Some(older) = next {
            if !seen.insert(older) {
                return Err(Error::SupersedeChain(format!(
                    "the supersede chain behind #{id} loops back to #{older}"
                )));
            }
            let row: Option<Option<i64>> = tx
                .query_row(
                    "SELECT supersedes FROM memories WHERE id = ?1 AND deleted = 0",
                    [older],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(supersedes) = row else {
                break;
            };
            chain.push(older);
            if chain.len() > MAX_CHAIN {
                return Err(Error::SupersedeChain(format!(
                    "memory #{id} stands in for more than {MAX_CHAIN} older memories"
                )));
            }
            next = supersedes;
        }
        chain.reverse();
        for &older_id in &chain {
            tx.execute(
                "UPDATE memories SET deleted = 1, updated = ?2 WHERE id = ?1 AND deleted = 0",
                params![older_id, now],
            )?;
            append_log(
                &tx,
                now,
                &by.principal,
                "delete",
                &serde_json::json!({ "id": older_id, "by": by, "with": id }),
            )?;
        }
        tx.execute(
            "UPDATE memories SET deleted = 1, updated = ?2 WHERE id = ?1 AND deleted = 0",
            params![id, now],
        )?;
        append_log(
            &tx,
            now,
            &by.principal,
            "delete",
            &serde_json::json!({ "id": id, "by": by }),
        )?;
        tx.commit()?;
        Ok(Some(chain))
    }

    /// Clears a soft delete and logs it. Returns `false`, writing nothing, when there is no
    /// such memory or it is not deleted.
    pub fn undelete(&mut self, id: i64, by: &Author, now: i64) -> Result<bool> {
        self.set_deleted(id, false, by, now)
    }

    /// Changes a live memory's scope and logs the move with where it came from. Returns
    /// `false`, writing nothing, when there is no such memory or it is deleted. The scope is
    /// not part of the full-text index, so nothing there has to follow.
    ///
    /// A handoff takes its session's older passes in that scope along, or they would be left
    /// there with nothing in front of them. Each one's log entry adds `"with": id`.
    pub fn set_scope(
        &mut self,
        id: i64,
        scope: Option<&str>,
        by: &Author,
        now: i64,
    ) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let row: Option<(Kind, Option<String>, Option<String>, bool)> = tx
            .query_row(
                "SELECT kind, session, scope, private FROM memories WHERE id = ?1 AND deleted = 0",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        let Some((kind, session, from, private)) = row else {
            return Ok(false);
        };
        let session = session.filter(|s| kind == Kind::Handoff && !s.is_empty());
        let older: Vec<i64> = tx
            .prepare(
                "WITH RECURSIVE passes(id, older) AS ( \
                     SELECT id, supersedes FROM memories WHERE id = ?1 \
                     UNION \
                     SELECT m.id, m.supersedes FROM passes p JOIN memories m ON m.id = p.older \
                     WHERE m.kind = ?2 AND m.session = ?3 AND m.scope IS ?4) \
                 SELECT id FROM passes WHERE id != ?1",
            )?
            .query_map(params![id, Kind::Handoff, session, from], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        if !private && let Some(scope) = scope {
            add_scope(&tx, scope, now)?;
        }
        for moved in std::iter::once(id).chain(older) {
            tx.execute(
                "UPDATE memories SET scope = ?2, updated = ?3 WHERE id = ?1",
                params![moved, scope, now],
            )?;
            let mut entry = serde_json::json!({ "id": moved, "from": from, "to": scope, "by": by });
            if moved != id {
                entry["with"] = id.into();
            }
            append_log(&tx, now, &by.principal, "rescope", &entry)?;
        }
        if let Some(session) = session {
            crate::handoff::relink_handoffs(&tx, Some(&session))?;
            crate::handoff::link_session(&tx, &session)?;
        }
        tx.commit()?;
        Ok(true)
    }

    /// Sets when a live memory is next to be reviewed, and logs it.
    pub(crate) fn set_review_by(
        &mut self,
        id: i64,
        review_by: Option<i64>,
        by: &Author,
        now: i64,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE memories SET review_by = ?2, updated = ?3 WHERE id = ?1 AND deleted = 0",
            params![id, review_by, now],
        )?;
        append_log(
            &tx,
            now,
            &by.principal,
            "review",
            &serde_json::json!({ "id": id, "review_by": review_by, "by": by }),
        )?;
        tx.commit()?;
        Ok(())
    }

    /// The live memories that replace `id`, oldest first.
    pub fn replacements_of(&self, id: i64) -> Result<Vec<Memory>> {
        let sql = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories WHERE supersedes = ?1 AND deleted = 0 ORDER BY id"
        );
        let mut stmt = self.conn().prepare(&sql)?;
        let rows = stmt.query_map([id], memory_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Every write so far, oldest first.
    pub fn log(&self) -> Result<Vec<LogEntry>> {
        let mut stmt = self
            .conn()
            .prepare("SELECT seq, ts, principal, op, payload FROM write_log ORDER BY seq")?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.into_iter()
            .map(|(seq, ts, principal, op, payload)| {
                Ok(LogEntry {
                    seq,
                    ts,
                    principal,
                    op,
                    payload: serde_json::from_str(&payload)?,
                })
            })
            .collect()
    }

    /// Removes memories for good, for a secret that should never have been stored: each row,
    /// its full-text index entries, and the payload of every write-log entry about it (replaced
    /// with `{"purged": true}`; the entry itself stays, so the log's sequence is whole). A memory
    /// that replaced a purged one now replaces what the purged one had replaced, if anything, so
    /// an older note it kept hidden stays hidden. Then the index is rebuilt, the file is vacuumed
    /// and the WAL truncated, so the text is gone from every file of the database. Backups made
    /// before are untouched. No later note gets the ids: an agent that still holds one would
    /// replace or forget another's note with it.
    ///
    /// The file is cleaned also when no id exists: a purge that failed after the delete, or was
    /// killed, leaves the text in the file's free pages, and is then run again.
    ///
    /// Runs in an exclusive transaction: it waits (up to the busy timeout) for other writers and
    /// keeps them out until done. Ids that do not exist are reported, not an error.
    pub fn purge(&mut self, ids: &[i64]) -> Result<Purged> {
        self.conn.pragma_update(None, "secure_delete", true)?;
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Exclusive)?;
        let mut purged = Purged::default();
        let mut relink = std::collections::BTreeSet::<String>::new();
        for &id in ids {
            if purged.removed.contains(&id) || purged.missing.contains(&id) {
                continue;
            }
            let exists = tx
                .query_row("SELECT 1 FROM memories WHERE id = ?1", [id], |_| Ok(()))
                .optional()?
                .is_some();
            if exists {
                purged.removed.push(id);
                // Of the note itself, and of the one it replaced, which may come back.
                let mut sessions = tx.prepare_cached(
                    "SELECT session FROM memories WHERE kind = ?2 AND session != '' \
                       AND id IN (?1, (SELECT supersedes FROM memories WHERE id = ?1))",
                )?;
                for session in sessions.query_map(params![id, Kind::Handoff], |r| r.get(0))? {
                    relink.insert(session?);
                }
            } else {
                purged.missing.push(id);
            }
        }
        if !purged.removed.is_empty() {
            // `memories` was made without AUTOINCREMENT, so its highest id is written down here,
            // in the table SQLite has for that, and `insert` reads it.
            let newest: i64 = tx.query_row("SELECT max(id) FROM memories", [], |r| r.get(0))?;
            let kept = tx.execute(
                "UPDATE sqlite_sequence SET seq = max(seq, ?1) WHERE name = 'memories'",
                [newest],
            )?;
            if kept == 0 {
                tx.execute(
                    "INSERT INTO sqlite_sequence (name, seq) VALUES ('memories', ?1)",
                    [newest],
                )?;
            }
        }
        for &id in &purged.removed {
            // Before the row goes: a session pointing at it would fail the delete, foreign
            // keys being on, and would keep a pointer at a note that no longer exists.
            tx.execute(
                "UPDATE sessions SET handoff = NULL WHERE handoff = ?1",
                [id],
            )?;
            // A link through a forgotten note hides nothing, so it is not passed on.
            tx.execute(
                "UPDATE memories SET supersedes = \
                     (SELECT p.supersedes FROM memories p WHERE p.id = ?1 AND p.deleted = 0) \
                 WHERE supersedes = ?1",
                [id],
            )?;
            tx.execute(
                "UPDATE write_log SET payload = '{\"purged\":true}' \
                 WHERE json_valid(payload) AND json_extract(payload, '$.id') = ?1",
                [id],
            )?;
            tx.execute("DELETE FROM memories WHERE id = ?1", [id])?;
        }
        forget_what_was_asked(&tx)?;
        if !purged.removed.is_empty() {
            tx.execute(
                "INSERT INTO memories_fts(memories_fts) VALUES ('rebuild')",
                [],
            )?;
        }
        // The pointer was cleared above so the delete could proceed. The same session may
        // still have a live handoff, or have one again.
        for session in &relink {
            crate::handoff::relink_handoffs(&tx, Some(session))?;
            crate::handoff::link_session(&tx, session)?;
        }
        tx.commit()?;
        self.clean_file()?;
        Ok(purged)
    }

    /// Rewrites the file without its free pages and empties the WAL, so that neither holds a
    /// deleted text. Fails while another process reads the file, since both keep what it reads.
    fn clean_file(&self) -> Result<()> {
        let busy = self.conn.execute_batch("VACUUM").and_then(|()| {
            // In memory there is no WAL: the pragma then reports busy = 0 and does nothing.
            self.conn
                .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))
        });
        match busy {
            Ok(0) => Ok(()),
            Ok(_) => Err(Error::NotCleaned("another process is reading it".into())),
            Err(e) => Err(Error::NotCleaned(e.to_string())),
        }
    }

    /// Removes archived session turns for good, for a secret that reached a transcript: every
    /// turn of `session_id` (in `harness`, when given), or only turn `turn_index` of it. Then,
    /// as [`Store::purge`] does, the index is rebuilt, the file vacuumed and the WAL truncated:
    /// also when no turn matched, since the text of one pruned or indexed again before is still
    /// in the file's free pages. Returns how many turns were removed.
    pub fn purge_session_turns(
        &mut self,
        harness: Option<&str>,
        session_id: &str,
        turn_index: Option<i64>,
    ) -> Result<usize> {
        self.conn.pragma_update(None, "secure_delete", true)?;
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Exclusive)?;
        let removed = tx.execute(
            "DELETE FROM session_turns WHERE session_id = ?1 \
             AND (?2 IS NULL OR harness = ?2) AND (?3 IS NULL OR turn_index = ?3)",
            params![session_id, harness, turn_index],
        )?;
        forget_what_was_asked(&tx)?;
        tx.execute(
            "INSERT INTO session_turns_fts(session_turns_fts) VALUES ('rebuild')",
            [],
        )?;
        tx.commit()?;
        self.clean_file()?;
        Ok(removed)
    }

    /// Drops archived session turns older than `cutoff` (Unix seconds), so the transcript
    /// archive holds a bounded span of history. Safe while the hive serves. Returns how many
    /// turns were dropped.
    pub fn prune_session_turns(&mut self, cutoff: i64) -> Result<usize> {
        Ok(self
            .conn
            .execute("DELETE FROM session_turns WHERE ts < ?1", [cutoff])?)
    }

    /// How many session turns are archived.
    pub fn session_turn_count(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM session_turns", [], |r| r.get(0))?)
    }

    /// The row for this session on this machine, if there is one.
    pub fn session(&self, key: &SessionKey, machine: &str) -> Result<Option<SessionRow>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE harness = ?1 AND session_id = ?2 AND machine = ?3"
        );
        Ok(self
            .conn
            .query_row(
                &sql,
                params![key.harness, key.session_id, machine],
                session_from_row,
            )
            .optional()?)
    }

    /// The row for this session on this machine, created empty if it is not there yet.
    pub fn session_or_new(&mut self, key: &SessionKey, machine: &str) -> Result<SessionRow> {
        let tx = self.conn.transaction()?;
        let made = tx.execute(
            "INSERT OR IGNORE INTO sessions (harness, session_id, machine) VALUES (?1, ?2, ?3)",
            params![key.harness, key.session_id, machine],
        )?;
        if made > 0 {
            // It may have handed off before its first upload.
            crate::handoff::link_session(&tx, &key.session_id)?;
        }
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE harness = ?1 AND session_id = ?2 AND machine = ?3"
        );
        let row = tx.query_row(
            &sql,
            params![key.harness, key.session_id, machine],
            session_from_row,
        )?;
        tx.commit()?;
        Ok(row)
    }

    /// Records what is known of the session's thread and opener. A None leaves that column
    /// as it is. Answers false, writing nothing, when the session has no row on `machine`.
    pub fn set_session_link(
        &mut self,
        key: &SessionKey,
        machine: &str,
        thread: Option<&str>,
        opened_by: Option<&str>,
    ) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE sessions \
             SET thread = coalesce(?4, thread), opened_by = coalesce(?5, opened_by) \
             WHERE harness = ?1 AND session_id = ?2 AND machine = ?3",
            params![key.harness, key.session_id, machine, thread, opened_by],
        )?;
        if changed == 0 {
            return Ok(false);
        }
        // The row's handoff is a live one of its thread or of its own id: its project's, when
        // that scope has one. A handoff written before this link lands on the row here.
        if let Some(row) = self.session(key, machine)? {
            let name = row
                .thread
                .filter(|thread| !thread.is_empty())
                .unwrap_or(row.session_id);
            self.link_handoffs(&name)?;
        }
        Ok(true)
    }

    /// The rows a hive session string names: those whose `thread` or `session_id` is
    /// `session`. Purged rows are left out; lowest id first.
    pub fn sessions_for(&self, session: &str) -> Result<Vec<SessionRow>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE (thread = ?1 OR session_id = ?1) AND purged = 0 ORDER BY id"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params![session], session_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Records a committed upload, which changed the file at `uploaded`. `project` and
    /// `parent` overwrite only when Some. An upload from 0 also marks the session repacked at
    /// its new raw length: the file is one frame already.
    pub fn set_session_vault(&mut self, id: i64, v: &VaultFacts) -> Result<()> {
        self.conn.execute(
            "UPDATE sessions SET vault_path = ?2, raw_len = ?3, zst_len = ?4, sha256 = ?5, \
                 uploaded = ?6, project = coalesce(?7, project), parent = coalesce(?8, parent), \
                 first_ts = ?9, last_ts = ?10, turns = ?11, file_changed = ?6, \
                 repacked_raw_len = CASE WHEN ?12 THEN ?3 ELSE repacked_raw_len END \
             WHERE id = ?1",
            params![
                id,
                v.vault_path,
                v.raw_len as i64,
                v.zst_len as i64,
                v.sha256,
                v.uploaded,
                v.project,
                v.parent,
                v.first_ts,
                v.last_ts,
                v.turns,
                v.from_zero,
            ],
        )?;
        Ok(())
    }

    /// Logs a committed vault upload: op `vault_commit`, with the session's key, its machine,
    /// and the uncompressed length and SHA-256 the vault file now holds. No transcript bytes.
    /// The payload has no `id`, so `purge` (which blanks entries by memory id) leaves it be.
    pub fn log_vault_commit(
        &mut self,
        now: i64,
        by: &Principal,
        key: &SessionKey,
        machine: &str,
        raw_len: u64,
        sha256: &str,
    ) -> Result<()> {
        append_log(
            &self.conn,
            now,
            by,
            "vault_commit",
            &serde_json::json!({
                "key": key,
                "machine": machine,
                "raw_len": raw_len,
                "sha256": sha256,
            }),
        )
    }

    /// Rows with id > after_id, ascending, at most `limit` (clamped to MAX_SESSIONS_PAGE);
    /// `machine` keeps one machine's.
    pub fn sessions_page(
        &self,
        machine: Option<&str>,
        after_id: i64,
        limit: usize,
    ) -> Result<Vec<SessionRow>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE id > ?1 AND (?2 IS NULL OR machine = ?2) ORDER BY id LIMIT ?3"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(
            params![after_id, machine, limit.min(MAX_SESSIONS_PAGE) as i64],
            session_from_row,
        )?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Sessions with a vault file last uploaded before `cutoff`, oldest upload first, that have
    /// grown since they were last repacked (or were never repacked).
    pub fn sessions_idle_since(&self, cutoff: i64, limit: usize) -> Result<Vec<SessionRow>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE vault_path IS NOT NULL AND purged = 0 AND uploaded < ?1 \
               AND raw_len != repacked_raw_len \
             ORDER BY uploaded, id LIMIT ?2"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let rows = stmt.query_map(params![cutoff, limit], session_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Records the outcome of a repack that completed, smaller or not: the session's
    /// compressed length, and its current raw_len as the length it was repacked at, so it is
    /// not picked again until it grows. When the length differs from the recorded one, the
    /// file changed, at `now`. Nothing else changes.
    pub fn set_session_zst_len(&mut self, id: i64, zst_len: u64, now: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE sessions SET zst_len = ?2, repacked_raw_len = raw_len, \
                 file_changed = CASE WHEN zst_len != ?2 THEN ?3 ELSE file_changed END \
             WHERE id = ?1",
            params![id, zst_len as i64, now],
        )?;
        Ok(())
    }

    /// Clears raw_len, zst_len and sha256 and sets purged, on this session's row on `machine`,
    /// or on every machine's when None. vault_path is kept, so that a copy of the vault still
    /// holding the file can be found. Answers the vault_path of each row it newly marked that
    /// had one.
    pub fn mark_session_purged(
        &mut self,
        key: &SessionKey,
        machine: Option<&str>,
    ) -> Result<Vec<String>> {
        let tx = self.conn.transaction()?;
        let old = {
            let mut stmt = tx.prepare(
                "SELECT vault_path FROM sessions \
                 WHERE harness = ?1 AND session_id = ?2 AND (?3 IS NULL OR machine = ?3) \
                   AND vault_path IS NOT NULL AND purged = 0 ORDER BY id",
            )?;
            stmt.query_map(params![key.harness, key.session_id, machine], |r| r.get(0))?
                .collect::<rusqlite::Result<Vec<String>>>()?
        };
        tx.execute(
            "UPDATE sessions SET raw_len = 0, zst_len = 0, sha256 = NULL, purged = 1 \
             WHERE harness = ?1 AND session_id = ?2 AND (?3 IS NULL OR machine = ?3)",
            params![key.harness, key.session_id, machine],
        )?;
        tx.commit()?;
        Ok(old)
    }

    /// Records that this session was purged, at `at` (Unix seconds), so that it is never
    /// stored in the vault or indexed again, on any machine. A session recorded already keeps
    /// the time it was first recorded at.
    pub fn record_session_purge(&mut self, key: &SessionKey, at: i64) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO purged_sessions (harness, session_id, at) VALUES (?1, ?2, ?3)",
            params![key.harness, key.session_id, at],
        )?;
        Ok(())
    }

    /// Whether this session was purged (see [`Store::record_session_purge`]).
    pub fn is_session_purged(&self, key: &SessionKey) -> Result<bool> {
        Ok(self
            .conn
            .query_row(
                "SELECT 1 FROM purged_sessions WHERE harness = ?1 AND session_id = ?2",
                params![key.harness, key.session_id],
                |_| Ok(()),
            )
            .optional()?
            .is_some())
    }

    /// How many memory rows the file holds, forgotten ones included.
    pub fn memory_count(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM memories", [], |r| r.get(0))?)
    }

    /// Copies the whole database to `dest` with SQLite's online backup, while it stays in use.
    pub fn backup_to(&self, dest: &Path) -> Result<()> {
        let mut dest = Connection::open(dest)?;
        let backup = backup::Backup::new(self.conn(), &mut dest)?;
        backup.run_to_completion(256, Duration::from_millis(50), None)?;
        Ok(())
    }
}

pub(crate) fn append_log(
    conn: &Connection,
    ts: i64,
    principal: &Principal,
    op: &str,
    payload: &serde_json::Value,
) -> Result<()> {
    conn.execute(
        "INSERT INTO write_log (ts, principal, op, payload) VALUES (?1, ?2, ?3, ?4)",
        params![ts, principal, op, payload.to_string()],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::sessions::MAX_SESSIONS_PAGE;
    use crate::{Author, Error, Kind, NewMemory, Principal, SessionKey, Store, Trust, VaultFacts};

    const NOW: i64 = 1_796_000_000;

    /// The schema as version 3 left it, for migration tests.
    const SCHEMA_V3: &str = "
CREATE TABLE IF NOT EXISTS memories (
    id           INTEGER PRIMARY KEY,
    text         TEXT    NOT NULL,
    kind         TEXT    NOT NULL,
    tags         TEXT    NOT NULL,
    scope        TEXT,
    principal    TEXT    NOT NULL,
    machine      TEXT    NOT NULL,
    session      TEXT,
    source       TEXT    NOT NULL,
    trust        TEXT    NOT NULL,
    created      INTEGER NOT NULL,
    updated      INTEGER NOT NULL,
    supersedes   INTEGER REFERENCES memories(id),
    review_by    INTEGER,
    deleted      INTEGER NOT NULL DEFAULT 0,
    private      INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT    NOT NULL,
    simhash      INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS memories_content_hash ON memories(content_hash);
CREATE INDEX IF NOT EXISTS memories_supersedes ON memories(supersedes);
CREATE INDEX IF NOT EXISTS memories_live_supersedes
    ON memories(supersedes) WHERE supersedes IS NOT NULL AND deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_created
    ON memories(created DESC, id DESC) WHERE deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_scope_created
    ON memories(scope, created DESC, id DESC) WHERE deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_kind_scope_created
    ON memories(kind, scope, created DESC, id DESC) WHERE deleted = 0;
CREATE INDEX IF NOT EXISTS memories_live_review_by
    ON memories(review_by, id) WHERE deleted = 0 AND review_by IS NOT NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    text, tags, content='memories', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text, tags) VALUES (new.id, new.text, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text, tags)
    VALUES ('delete', old.id, old.text, old.tags);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text, tags ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text, tags)
    VALUES ('delete', old.id, old.text, old.tags);
    INSERT INTO memories_fts(rowid, text, tags) VALUES (new.id, new.text, new.tags);
END;

CREATE TABLE IF NOT EXISTS write_log (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        INTEGER NOT NULL,
    principal TEXT    NOT NULL,
    op        TEXT    NOT NULL,
    payload   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS session_turns (
    id         INTEGER PRIMARY KEY,
    harness    TEXT    NOT NULL,
    session_id TEXT    NOT NULL,
    machine    TEXT    NOT NULL,
    turn_index INTEGER NOT NULL,
    role       TEXT    NOT NULL,
    text       TEXT    NOT NULL,
    ts         INTEGER NOT NULL,
    UNIQUE(harness, session_id, machine, turn_index)
);

CREATE INDEX IF NOT EXISTS session_turns_lookup ON session_turns(harness, session_id);
CREATE INDEX IF NOT EXISTS session_turns_ts ON session_turns(ts DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS session_turns_fts USING fts5(
    text, content='session_turns', content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS session_turns_ai AFTER INSERT ON session_turns BEGIN
    INSERT INTO session_turns_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS session_turns_ad AFTER DELETE ON session_turns BEGIN
    INSERT INTO session_turns_fts(session_turns_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS session_turns_au AFTER UPDATE OF text ON session_turns BEGIN
    INSERT INTO session_turns_fts(session_turns_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
    INSERT INTO session_turns_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS sessions (
    id         INTEGER PRIMARY KEY,
    harness    TEXT    NOT NULL,
    session_id TEXT    NOT NULL,
    machine    TEXT    NOT NULL,
    project    TEXT,
    parent     TEXT,
    first_ts   INTEGER,
    last_ts    INTEGER,
    turns      INTEGER NOT NULL DEFAULT 0,
    vault_path TEXT,
    raw_len    INTEGER NOT NULL DEFAULT 0,
    zst_len    INTEGER NOT NULL DEFAULT 0,
    sha256     TEXT,
    uploaded   INTEGER,
    purged     INTEGER NOT NULL DEFAULT 0,
    handoff    INTEGER REFERENCES memories(id),
    -- raw_len when the file was last repacked: a repack is due again only once it differs.
    repacked_raw_len INTEGER NOT NULL DEFAULT 0,
    -- When the vault file last changed (a commit, or a repack that rewrote it), Unix seconds.
    file_changed INTEGER,
    UNIQUE(harness, session_id, machine)
);

-- The record of a purge: the hive never stores or indexes this session again, whether or not
-- it has a row in `sessions`, and on every machine.
CREATE TABLE IF NOT EXISTS purged_sessions (
    harness    TEXT    NOT NULL,
    session_id TEXT    NOT NULL,
    at         INTEGER NOT NULL,
    PRIMARY KEY (harness, session_id)
);
";

    fn mem(text: &str) -> NewMemory {
        NewMemory {
            scope: None,
            ..new_memory(text)
        }
    }

    /// A file as the installed build left it: schema 3, two notes, one session.
    fn v3_file(dir: &std::path::Path) -> std::path::PathBuf {
        let path = dir.join("hive.db");
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch(SCHEMA_V3).unwrap();
        conn.execute_batch(
            "INSERT INTO memories (id, text, kind, tags, scope, principal, machine, session, source, trust, \
                                   created, updated, content_hash, simhash) VALUES \
             (7, 'Gemma runs on gamebox', 'fact', 'fleet', 'gamebox', 'gemma', 'station', NULL, 'harvest:claude/a', 'local-model', 100, 100, 'h7', 7), \
             (9, 'Prefer Rust', 'preference', '', NULL, 'claude-opus-5-5', 'rack', 't-1', 'conversation', 'agent', 200, 250, 'h9', 9); \
             INSERT INTO sessions (harness, session_id, machine, project, turns) VALUES ('claude', 'c1', 'station', 'reqall', 4); \
             PRAGMA user_version = 3;",
        )
        .unwrap();
        path
    }

    #[test]
    fn a_version_3_file_is_copied_then_changed_and_its_notes_are_as_they_were() {
        let dir = tempfile::tempdir().unwrap();
        let path = v3_file(dir.path());
        let store = Store::open(&path).unwrap();
        assert_eq!(user_version(&path), 5);
        let copy = dir.path().join("hive.db.before-v5");
        assert_eq!(user_version(&copy), 3);
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&copy).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let m = store.get(9).unwrap().unwrap();
        assert_eq!(
            (m.text.as_str(), m.trust, m.created, m.updated),
            ("Prefer Rust", Trust::Agent, 200, 250)
        );
        assert_eq!(
            (
                m.author.principal.name(),
                m.author.machine.as_str(),
                m.author.session.as_deref()
            ),
            ("claude-opus-5-5", "rack", Some("t-1"))
        );
        let row = store
            .session(&key("claude", "c1"), "station")
            .unwrap()
            .unwrap();
        assert_eq!((row.turns, row.thread, row.opened_by), (4, None, None));
        let scopes: Vec<String> = store
            .conn()
            .prepare("SELECT name FROM scopes ORDER BY name")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(scopes, ["gamebox", "reqall"]);
        for table in ["read_log", "aliases", "quotes"] {
            let n: i64 = store
                .conn()
                .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
                .unwrap();
            assert_eq!(n, 0, "{table}");
        }
    }

    #[test]
    fn a_copy_that_is_already_there_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = v3_file(dir.path());
        let copy = dir.path().join("hive.db.before-v5");
        std::fs::copy(&path, &copy).unwrap();
        let before = std::fs::read(&copy).unwrap();
        drop(Store::open(&path).unwrap());
        assert_eq!(std::fs::read(&copy).unwrap(), before);
        assert_eq!(user_version(&path), 5);
    }

    #[test]
    fn a_non_identical_existing_copy_is_preserved_and_a_fresh_backup_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = v3_file(dir.path());
        let copy = dir.path().join("hive.db.before-v5");
        // Another database at version 3 with identical row count/ids but different note text:
        // must be preserved untouched while a fresh verified backup is created beside it.
        std::fs::copy(&path, &copy).unwrap();
        rusqlite::Connection::open(&copy)
            .unwrap()
            .execute(
                "UPDATE memories SET text = 'different historical text' WHERE id = 7",
                [],
            )
            .unwrap();
        let existing_bytes = std::fs::read(&copy).unwrap();

        let store = Store::open(&path).unwrap();
        assert_eq!(user_version(&path), 5);
        assert_eq!(
            std::fs::read(&copy).unwrap(),
            existing_bytes,
            "existing recovery copy must be preserved untouched"
        );
        let fresh = dir.path().join("hive.db.before-v5.1");
        assert!(
            fresh.is_file(),
            "fresh collision-free backup must be written"
        );
        assert_eq!(user_version(&fresh), 3);
        let fresh_text: String = rusqlite::Connection::open(&fresh)
            .unwrap()
            .query_row("SELECT text FROM memories WHERE id = 7", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fresh_text, "Gemma runs on gamebox");
        drop(store);
    }

    #[test]
    fn v4_migration_reconciles_legacy_private_only_scopes_while_preserving_shared_and_aliased() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy-v4.db");
        {
            let mut s = Store::open(&path).unwrap();
            s.insert(
                &NewMemory {
                    scope: Some("harbor".into()),
                    ..mem("shared harbor note")
                },
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();
            s.insert(
                &NewMemory {
                    scope: Some("harobr".into()),
                    private: true,
                    ..mem("private gemma note")
                },
                &author(Principal::gemma()),
                Trust::LocalModel,
                None,
                NOW,
            )
            .unwrap();
            // Simulate legacy v4 schema having registered the private-only scope in `scopes`.
            s.conn()
                .execute(
                    "INSERT OR IGNORE INTO scopes (name, created) VALUES ('harobr', ?1)",
                    [NOW],
                )
                .unwrap();
            s.conn().pragma_update(None, "user_version", 4).unwrap();
        }

        let store = Store::open(&path).unwrap();
        assert_eq!(user_version(&path), 5);
        let listed: Vec<String> = crate::scopes::scopes(&store)
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(listed, vec!["harbor"]);
    }

    #[test]
    fn undeleting_a_shared_note_after_migration_reregisters_its_scope() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("forgotten-v4.db");
        let forgotten_id;
        {
            let mut s = Store::open(&path).unwrap();
            forgotten_id = s
                .insert(
                    &NewMemory {
                        scope: Some("lantern".into()),
                        ..mem("shared lantern note")
                    },
                    &author(Principal::claude()),
                    Trust::Agent,
                    None,
                    NOW,
                )
                .unwrap();
            s.soft_delete(forgotten_id, &author(Principal::claude()), NOW + 1)
                .unwrap();
            s.conn().pragma_update(None, "user_version", 4).unwrap();
        }
        let mut store = Store::open(&path).unwrap();
        assert!(
            crate::scopes::scopes(&store)
                .unwrap()
                .iter()
                .all(|s| s.name != "lantern")
        );
        assert!(
            store
                .undelete(forgotten_id, &author(Principal::claude()), NOW + 2)
                .unwrap()
        );
        assert!(
            crate::scopes::scopes(&store)
                .unwrap()
                .iter()
                .any(|s| s.name == "lantern")
        );
    }

    #[test]
    fn existing_copy_with_nonempty_wal_or_symlinked_source_wal_triggers_fresh_backup() {
        let dir = tempfile::tempdir().unwrap();
        let real = v3_file(dir.path());
        let link = dir.path().join("link.db");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let copy = dir.path().join("link.db.before-v5");
        std::fs::copy(&real, &copy).unwrap();
        // Put a non-empty WAL beside the symlink target (`real`) so `link`'s main file bytes
        // match `copy` even though uncommitted WAL state sits beside `real`.
        std::fs::write(dir.path().join("hive.db-wal"), b"nonempty-wal-bytes").unwrap();
        assert!(super::has_nonempty_wal(&link));
        std::fs::remove_file(dir.path().join("hive.db-wal")).unwrap();
        // Also verify a non-empty WAL beside `copy` itself forces a fresh `.before-v5.1` copy.
        std::fs::write(dir.path().join("link.db.before-v5-wal"), b"copy-wal").unwrap();
        let _store = Store::open(&link).unwrap();
        assert!(dir.path().join("link.db.before-v5.1").is_file());
    }

    #[test]
    fn fold_wal_reports_false_when_a_reader_blocks_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("busy.db");
        let mut s = Store::open(&path).unwrap();
        s.insert(
            &mem("initial"),
            &author(Principal::claude()),
            Trust::Agent,
            None,
            NOW,
        )
        .unwrap();
        // Hold a read transaction on the earlier WAL snapshot, then append a new write.
        let reader = rusqlite::Connection::open(&path).unwrap();
        reader
            .execute_batch("BEGIN; SELECT count(*) FROM memories;")
            .unwrap();
        s.insert(
            &mem("later"),
            &author(Principal::claude()),
            Trust::Agent,
            None,
            NOW + 1,
        )
        .unwrap();
        drop(s);
        assert!(!super::fold_wal(&path).unwrap());
        reader.execute_batch("COMMIT;").unwrap();
        assert!(super::fold_wal(&path).unwrap());
    }

    #[test]
    fn a_file_that_cannot_be_copied_is_not_changed() {
        let dir = tempfile::tempdir().unwrap();
        let path = v3_file(dir.path());
        // A directory where the copy would go: the backup cannot be written.
        std::fs::create_dir(dir.path().join("hive.db.before-v5")).unwrap();
        assert!(matches!(
            Store::open(&path),
            Err(Error::PreMigrationCopy(_))
        ));
        assert_eq!(user_version(&path), 3);
    }

    #[test]
    fn a_link_where_the_copy_would_go_is_refused_and_the_file_is_not_changed() {
        let dir = tempfile::tempdir().unwrap();
        let path = v3_file(dir.path());
        let copy = dir.path().join("hive.db.before-v5");
        // A symlink to the database itself: "keeping" it would leave no copy at all.
        std::os::unix::fs::symlink(&path, &copy).unwrap();
        assert!(matches!(
            Store::open(&path),
            Err(Error::PreMigrationCopy(_))
        ));
        assert_eq!(user_version(&path), 3);
        std::fs::remove_file(&copy).unwrap();
        // A hard link to it: the same file under another name.
        std::fs::hard_link(&path, &copy).unwrap();
        assert!(matches!(
            Store::open(&path),
            Err(Error::PreMigrationCopy(_))
        ));
        assert_eq!(user_version(&path), 3);
    }

    #[test]
    fn a_copy_cut_short_by_a_kill_is_made_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = v3_file(dir.path());
        // What a run killed in the middle of the copy leaves.
        let partial = dir.path().join("hive.db.before-v5.partial");
        std::fs::write(&partial, b"SQLite format 3\0 cut short").unwrap();
        drop(Store::open(&path).unwrap());
        assert_eq!(user_version(&dir.path().join("hive.db.before-v5")), 3);
        assert!(!partial.exists());
        assert_eq!(user_version(&path), 5);
    }

    /// `--db` takes any path. Another program's database would get this store's tables and lose
    /// its own version number, all while `purge` says that there is no such memory. As a backup
    /// to restore, it would put an empty store in the place of the hive's.
    #[test]
    fn another_programs_database_is_refused_and_stays_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        for version in [0, 3, 4, 5] {
            let path = dir.path().join(format!("app-{version}.db"));
            let app = rusqlite::Connection::open(&path).unwrap();
            app.execute_batch(&format!(
                "CREATE TABLE bookmarks (url TEXT); INSERT INTO bookmarks VALUES ('a'); \
                 PRAGMA user_version = {version};"
            ))
            .unwrap();
            drop(app);
            let before = std::fs::read(&path).unwrap();
            assert!(matches!(Store::open(&path), Err(Error::NotAStore)));
            assert!(matches!(super::inspect_file(&path), Err(Error::NotAStore)));
            assert!(std::fs::read(&path).unwrap() == before, "{version}");
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 4);
        // An empty file is as good as none.
        let empty = dir.path().join("empty.db");
        std::fs::write(&empty, "").unwrap();
        drop(Store::open(&empty).unwrap());
        assert_eq!(user_version(&empty), 5);
    }

    #[test]
    fn a_new_file_and_a_file_at_version_5_make_no_copy() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("new.db");
        drop(Store::open(&path).unwrap());
        drop(Store::open(&path).unwrap());
        assert!(!dir.path().join("new.db.before-v5").exists());
    }

    #[test]
    fn a_version_4_file_rebuilds_fts_with_porter_and_keeps_triggers_in_sync() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v4.db");
        // Build a v4 database with the legacy unicode61 FTS5 tables.
        {
            let mut s = Store::open(&path).unwrap();
            s.insert(
                &new_memory("The daemon runs configured jobs cleanly"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();
            crate::sessions::index_turns(
                &mut s,
                &[crate::sessions::NewSessionTurn {
                    harness: "claude".into(),
                    session_id: "s1".into(),
                    machine: "rack".into(),
                    turn_index: 0,
                    role: "ASSISTANT".into(),
                    text: "Verified running systemd timers cleanly".into(),
                    ts: NOW,
                    dated: true,
                }],
                "rack",
            )
            .unwrap();
        }
        {
            let conn = rusqlite::Connection::open(&path).unwrap();
            conn.execute_batch(
                "DROP TABLE memories_fts; \
                 DROP TABLE session_turns_fts; \
                 CREATE VIRTUAL TABLE memories_fts USING fts5(text, tags, content='memories', content_rowid='id'); \
                 CREATE VIRTUAL TABLE session_turns_fts USING fts5(text, content='session_turns', content_rowid='id'); \
                 INSERT INTO memories_fts(memories_fts) VALUES('rebuild'); \
                 INSERT INTO session_turns_fts(session_turns_fts) VALUES('rebuild'); \
                 PRAGMA user_version = 4;",
            )
            .unwrap();
            // Confirm unicode61 does NOT stem before migration.
            let pre: i64 = conn
                .query_row(
                    "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH '\"running\"'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(pre, 0);
        }

        // Opening migrates v4 -> v5 with a .before-v5 backup and Porter FTS5.
        let mut store = Store::open(&path).unwrap();
        assert_eq!(user_version(&path), 5);
        assert_eq!(user_version(&dir.path().join("v4.db.before-v5")), 4);
        assert_eq!(fts_ids(&store, "\"running\"").len(), 1);
        assert_eq!(fts_ids(&store, "\"configuring\"").len(), 1);
        let turn_matches: i64 = store
            .conn()
            .query_row(
                "SELECT count(*) FROM session_turns_fts WHERE session_turns_fts MATCH '\"runs\"'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(turn_matches, 1);

        // Triggers remain active after migration and FTS5 integrity checks pass.
        let new_id = store
            .insert(
                &new_memory("Streaming packets reliably"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW + 1,
            )
            .unwrap();
        assert_eq!(fts_ids(&store, "\"stream\""), vec![new_id]);
        store
            .conn()
            .execute(
                "UPDATE memories SET text = 'Bridging sockets' WHERE id = ?1",
                [new_id],
            )
            .unwrap();
        assert!(fts_ids(&store, "\"stream\"").is_empty());
        assert_eq!(fts_ids(&store, "\"bridge\""), vec![new_id]);
        store
            .conn()
            .execute_batch(
                "INSERT INTO memories_fts(memories_fts) VALUES('integrity-check'); \
                 INSERT INTO session_turns_fts(session_turns_fts) VALUES('integrity-check');",
            )
            .unwrap();
    }

    #[test]
    fn a_scope_is_listed_as_soon_as_a_note_uses_it() {
        let mut s = Store::open_in_memory().unwrap();
        s.insert(
            &NewMemory {
                scope: Some("harbour".into()),
                ..mem("Tor routing lives in harbour")
            },
            &author(Principal::claude()),
            Trust::Agent,
            None,
            NOW,
        )
        .unwrap();
        let n: i64 = s
            .conn()
            .query_row(
                "SELECT count(*) FROM scopes WHERE name = 'harbour'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 1);
    }

    fn author(principal: Principal) -> Author {
        Author {
            principal,
            machine: "rack".into(),
            session: Some("t1".into()),
        }
    }

    fn new_memory(text: &str) -> NewMemory {
        NewMemory {
            text: text.into(),
            kind: Kind::Fact,
            tags: vec!["ddr4".into(), "price".into()],
            scope: None,
            source: "https://www.amazon.com/dp/B0EXAMPLE7".into(),
            supersedes: None,
            private: false,
        }
    }

    #[test]
    fn insert_then_get_round_trips() {
        let mut s = Store::open_in_memory().unwrap();
        let m = new_memory("16 GB DDR4-3200 was $189.50");
        let a = author(Principal::gemma());
        let id = s
            .insert(&m, &a, Trust::Web, Some(NOW + 30 * 86_400), NOW)
            .unwrap();

        let got = s.get(id).unwrap().unwrap();
        assert_eq!(got.id, id);
        assert_eq!(got.text, m.text);
        assert_eq!(got.kind, Kind::Fact);
        assert_eq!(got.tags, vec!["ddr4", "price"]);
        assert_eq!(got.scope, None);
        assert_eq!(got.author, a);
        assert_eq!(got.source, m.source);
        assert_eq!(got.trust, Trust::Web);
        assert_eq!((got.created, got.updated), (NOW, NOW));
        assert_eq!(got.supersedes, None);
        assert_eq!(got.review_by, Some(NOW + 30 * 86_400));
        assert!(!got.deleted);
        assert_eq!(s.get(id + 1).unwrap(), None);
    }

    #[test]
    fn replacements_of_lists_the_live_memories_that_supersede_one() {
        let mut s = Store::open_in_memory().unwrap();
        let by = author(Principal::claude());
        let mut put = |text: &str, supersedes: Option<i64>| {
            let m = NewMemory {
                supersedes,
                ..new_memory(text)
            };
            s.insert(&m, &by, Trust::Agent, None, NOW).unwrap()
        };
        let a = put("a", None);
        let b = put("b", Some(a));
        let c = put("c", Some(a));
        let d = put("d", Some(b));
        assert_eq!(ids(&s, a), vec![b, c]);
        assert_eq!(ids(&s, b), vec![d]);
        assert_eq!(ids(&s, d), Vec::<i64>::new());

        s.soft_delete(c, &by, NOW + 1).unwrap();
        assert_eq!(ids(&s, a), vec![b], "a deleted replacement does not count");
    }

    /// Whether any file of the database (the main file, its WAL and shared memory) holds `needle`.
    fn on_disk(db: &std::path::Path, needle: &str) -> bool {
        ["", "-wal", "-shm"].iter().any(|suffix| {
            let mut path = db.as_os_str().to_owned();
            path.push(suffix);
            std::fs::read(&path)
                .is_ok_and(|bytes| bytes.windows(needle.len()).any(|w| w == needle.as_bytes()))
        })
    }

    #[test]
    fn the_number_of_a_purged_note_is_not_given_to_another() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let by = author(Principal::claude());
        let put = |s: &mut Store| {
            s.insert(&new_memory("a note"), &by, Trust::Agent, None, NOW)
                .unwrap()
        };
        let mut s = Store::open(&db).unwrap();
        assert_eq!([put(&mut s), put(&mut s), put(&mut s)], [1, 2, 3]);
        s.purge(&[3]).unwrap();
        s.purge(&[2]).unwrap();
        drop(s);
        // An agent told "saved #3" may still replace or forget #3.
        let mut s = Store::open(&db).unwrap();
        assert_eq!(put(&mut s), 4);
        s.purge(&[1, 4]).unwrap();
        assert_eq!([put(&mut s), put(&mut s)], [5, 6]);
    }

    #[test]
    fn purge_removes_the_row_its_index_entries_and_its_log_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let mut s = Store::open(&db).unwrap();
        let by = author(Principal::claude());
        let leak = "the router admin login is xyzzyplugh42";
        let leaked = s
            .insert(&new_memory(leak), &by, Trust::Agent, None, NOW)
            .unwrap();
        let replacement = s
            .insert(
                &NewMemory {
                    supersedes: Some(leaked),
                    ..new_memory("the router admin login is in the owner's keyring")
                },
                &by,
                Trust::Agent,
                None,
                NOW + 1,
            )
            .unwrap();
        let kept = s
            .insert(
                &new_memory("Tor is off by default"),
                &by,
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();
        s.soft_delete(leaked, &by, NOW + 2).unwrap();
        assert!(
            on_disk(&db, "xyzzyplugh42"),
            "the test needs the text on disk first"
        );

        let purged = s.purge(&[leaked, 999]).unwrap();
        assert_eq!(purged.removed, vec![leaked]);
        assert_eq!(purged.missing, vec![999]);

        assert_eq!(s.get(leaked).unwrap(), None);
        assert_eq!(s.get(replacement).unwrap().unwrap().supersedes, None);
        assert!(s.get(kept).unwrap().is_some());
        assert!(fts_ids(&s, "xyzzyplugh42").is_empty());
        assert_eq!(
            fts_ids(&s, "keyring"),
            vec![replacement],
            "the index still works"
        );
        let log = s.log().unwrap();
        assert_eq!(log.len(), 4, "entries are kept, payloads blanked");
        for entry in &log {
            assert!(
                !entry.payload.to_string().contains("xyzzyplugh42"),
                "{entry:?}"
            );
        }
        let blanked: Vec<_> = log
            .iter()
            .filter(|e| e.payload == serde_json::json!({"purged": true}))
            .map(|e| e.op.as_str())
            .collect();
        assert_eq!(blanked, vec!["insert", "delete"]);
        drop(s);
        assert!(
            !on_disk(&db, "xyzzyplugh42"),
            "the text is still in the files"
        );
    }

    /// Whatever it found: a query may hold the text, and so may the name of a scope.
    #[test]
    fn a_purge_takes_what_was_asked_out_of_the_read_log() {
        for of_a_turn in [false, true] {
            let mut s = Store::open_in_memory().unwrap();
            let by = author(Principal::claude());
            let mut put = |scope: &str| {
                let note = NewMemory {
                    scope: Some(scope.into()),
                    ..new_memory("a note")
                };
                s.insert(&note, &by, Trust::Agent, None, NOW).unwrap()
            };
            let (leaked, _) = (put("xyzzyplugh42"), put("harbor"));
            let moved = put("before");
            s.set_scope(moved, Some("harbor"), &by, NOW).unwrap();
            let before = crate::NewRead {
                op: "brief",
                scope: Some("before"),
                ..crate::NewRead::default()
            };
            s.log_read(&by, &before, NOW).unwrap();
            for (op, scope, ids) in [
                ("recall", "xyzzyplugh42", &[leaked][..]),
                ("brief", "harbor", &[]),
                ("session_search", "harbor", &[77]),
            ] {
                let read = crate::NewRead {
                    op,
                    query: Some("what I asked"),
                    scope: Some(scope),
                    matched: Some("XyzzyPlugh42"),
                    ids,
                    ..crate::NewRead::default()
                };
                s.log_read(&by, &read, NOW).unwrap();
            }
            let stats = s.read_stats(0).unwrap();
            if of_a_turn {
                s.purge_session_turns(None, "s1", None).unwrap();
            } else {
                s.purge(&[leaked, moved]).unwrap();
            }
            let reads = s.reads_page(None, 10).unwrap();
            assert_eq!(reads.len(), 4);
            assert!(
                reads
                    .iter()
                    .all(|r| r.query.is_none() && r.matched.is_none())
            );
            let scopes: Vec<_> = reads.iter().map(|r| r.scope.as_deref()).collect();
            let first = if of_a_turn {
                "xyzzyplugh42"
            } else {
                super::GONE_SCOPE
            };
            assert_eq!(
                scopes,
                ["harbor", "harbor", first, super::GONE_SCOPE].map(Some)
            );
            // It is a scoped brief all the same.
            let now = s.read_stats(0).unwrap();
            assert_eq!((now.briefs, now.nudges), (stats.briefs, stats.nudges));
            let kept = crate::scopes::scopes(&s).unwrap();
            assert!(kept.iter().all(|scope| scope.name != "before"));
        }
    }

    /// Something that reads the file keeps its old pages, and so can a full disk or a kill.
    #[test]
    fn a_purge_that_could_not_clean_the_file_says_so_and_does_when_run_again() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let mut s = Store::open(&db).unwrap();
        s.conn
            .busy_timeout(std::time::Duration::from_millis(10))
            .unwrap();
        let leak = new_memory("the router admin login is xyzzyplugh42");
        let by = author(Principal::claude());
        let id = s.insert(&leak, &by, Trust::Agent, None, NOW).unwrap();
        let reader = rusqlite::Connection::open(&db).unwrap();
        reader
            .execute_batch("BEGIN; SELECT count(*) FROM memories")
            .unwrap();
        let said = s.purge(&[id]).unwrap_err().to_string();
        assert!(said.contains("run the same purge again"), "{said}");
        assert!(on_disk(&db, "xyzzyplugh42"));
        reader.execute_batch("COMMIT").unwrap();
        // The row is gone already, the text not yet.
        assert_eq!(s.purge(&[id]).unwrap().missing, [id]);
        assert!(!on_disk(&db, "xyzzyplugh42"));
    }

    #[test]
    fn purging_the_middle_of_a_chain_does_not_bring_the_oldest_note_back() {
        let mut s = Store::open_in_memory().unwrap();
        let by = author(Principal::claude());
        let put = |s: &mut Store, text: &str, supersedes: Option<i64>| {
            let note = NewMemory {
                supersedes,
                ..new_memory(text)
            };
            s.insert(&note, &by, Trust::Agent, None, NOW).unwrap()
        };
        let oldest = put(&mut s, "the hive listens on port 1", None);
        let middle = put(&mut s, "the hive listens on port 2, pin 1234", Some(oldest));
        let newest = put(&mut s, "the hive listens on a socket", Some(middle));

        s.purge(&[middle]).unwrap();
        assert_eq!(s.get(newest).unwrap().unwrap().supersedes, Some(oldest));
        assert_eq!(
            ids(&s, oldest),
            vec![newest],
            "the oldest is still replaced"
        );

        // A link through a forgotten note hid nothing, so purging that note must hide nothing.
        let first = put(&mut s, "the fan runs at 40 percent", None);
        let second = put(&mut s, "the fan runs at 50 percent", Some(first));
        let third = put(&mut s, "the fan runs at 60 percent", Some(second));
        s.soft_delete(second, &author(Principal::owner()), NOW)
            .unwrap();
        assert!(ids(&s, first).is_empty());
        s.purge(&[second]).unwrap();
        assert!(ids(&s, first).is_empty());
        assert_eq!(s.get(third).unwrap().unwrap().supersedes, None);
    }

    fn ids(s: &Store, id: i64) -> Vec<i64> {
        s.replacements_of(id)
            .unwrap()
            .iter()
            .map(|m| m.id)
            .collect()
    }

    #[test]
    fn soft_delete_hides_nothing_from_get_but_sets_deleted() {
        let mut s = Store::open_in_memory().unwrap();
        let id = s
            .insert(
                &new_memory("a"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();

        assert!(
            s.soft_delete(id, &author(Principal::owner()), NOW + 5)
                .unwrap()
        );
        let got = s.get(id).unwrap().unwrap();
        assert!(got.deleted);
        assert_eq!(got.updated, NOW + 5);
        assert_eq!(got.text, "a");

        assert!(
            !s.soft_delete(id + 99, &author(Principal::owner()), NOW)
                .unwrap()
        );
        // Deleting what is already deleted changes nothing, so it reports false and logs nothing.
        assert!(
            !s.soft_delete(id, &author(Principal::owner()), NOW + 9)
                .unwrap()
        );
        assert_eq!(s.get(id).unwrap().unwrap().updated, NOW + 5);
        assert_eq!(s.log().unwrap().len(), 2);
    }

    #[test]
    fn every_write_is_logged() {
        let mut s = Store::open_in_memory().unwrap();
        let id = s
            .insert(
                &new_memory("a"),
                &author(Principal::llama()),
                Trust::LocalModel,
                None,
                NOW,
            )
            .unwrap();
        s.soft_delete(id, &author(Principal::owner()), NOW + 1)
            .unwrap();

        let log = s.log().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(
            (log[0].op.as_str(), &log[0].principal, log[0].ts),
            ("insert", &Principal::llama(), NOW)
        );
        assert_eq!(
            (log[1].op.as_str(), &log[1].principal, log[1].ts),
            ("delete", &Principal::owner(), NOW + 1)
        );
        assert!(log[0].seq < log[1].seq);
        assert_eq!(log[0].payload["id"], id);
        assert_eq!(log[0].payload["text"], "a");
        assert_eq!(log[1].payload["id"], id);
    }

    #[test]
    fn supersedes_is_stored() {
        let mut s = Store::open_in_memory().unwrap();
        let a = s
            .insert(
                &new_memory("old"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();
        let mut nb = new_memory("new");
        nb.supersedes = Some(a);
        let b = s
            .insert(
                &nb,
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW + 1,
            )
            .unwrap();

        assert_eq!(s.get(b).unwrap().unwrap().supersedes, Some(a));
        assert_eq!(s.get(a).unwrap().unwrap().supersedes, None);
    }

    #[test]
    fn opens_a_file_with_wal() {
        let dir = tempfile::tempdir().unwrap();
        let s = Store::open(&dir.path().join("hive.db")).unwrap();
        let mode: String = s
            .conn()
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        let timeout: i64 = s
            .conn()
            .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
            .unwrap();
        assert_eq!(timeout, 5000);
        let fk: i64 = s
            .conn()
            .query_row("PRAGMA foreign_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fk, 1);
    }

    /// The nightly backup and a prune open the hive's database while it serves: each side meets
    /// the other in the middle of a write.
    #[test]
    fn opening_and_changing_a_store_wait_for_another_process_to_finish_writing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hive.db");
        let mut s = Store::open(&path).unwrap();
        let by = author(Principal::claude());
        let id = s
            .insert(&new_memory("forgotten"), &by, Trust::Agent, None, NOW)
            .unwrap();
        let someone_writes = || {
            let (begun, has_begun) = std::sync::mpsc::channel();
            let path = path.clone();
            let writer = std::thread::spawn(move || {
                let other = rusqlite::Connection::open(path).unwrap();
                other.execute_batch("BEGIN IMMEDIATE").unwrap();
                begun.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(300));
                other.execute_batch("COMMIT").unwrap();
            });
            has_begun.recv().unwrap();
            writer
        };

        let writer = someone_writes();
        let opened = Store::open(&path).map(drop);
        writer.join().unwrap();
        assert!(opened.is_ok(), "{opened:?}");

        let writer = someone_writes();
        let with = s.soft_delete_chain(id, &by, NOW + 1);
        writer.join().unwrap();
        assert!(matches!(with, Ok(Some(_))), "{with:?}");
    }

    #[test]
    fn reopening_a_file_keeps_its_memories() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hive.db");
        let id = Store::open(&path)
            .unwrap()
            .insert(
                &new_memory("kept"),
                &author(Principal::owner()),
                Trust::Owner,
                None,
                NOW,
            )
            .unwrap();
        assert_eq!(
            Store::open(&path).unwrap().get(id).unwrap().unwrap().text,
            "kept"
        );
    }

    #[test]
    fn a_new_database_is_stamped_with_the_schema_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hive.db");
        let version = |s: &Store| -> i64 {
            s.conn()
                .query_row("PRAGMA user_version", [], |r| r.get(0))
                .unwrap()
        };
        assert_eq!(version(&Store::open(&path).unwrap()), 5);
        assert_eq!(
            version(&Store::open(&path).unwrap()),
            5,
            "reopening is fine"
        );
        assert_eq!(version(&Store::open_in_memory().unwrap()), 5);
    }

    #[test]
    fn migrates_v1_database_to_the_current_version_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v1.db");
        drop(Store::open(&path).unwrap());
        rusqlite::Connection::open(&path)
            .unwrap()
            .pragma_update(None, "user_version", 1)
            .unwrap();
        let reopened = Store::open(&path).unwrap();
        let v: i64 = reopened
            .conn()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(v, 5);
    }

    #[test]
    fn refuses_a_database_with_another_schema_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hive.db");
        drop(Store::open(&path).unwrap());
        rusqlite::Connection::open(&path)
            .unwrap()
            .pragma_update(None, "user_version", 99)
            .unwrap();

        let Err(err) = Store::open(&path) else {
            panic!("opened a database of another schema version");
        };
        assert!(matches!(
            err,
            Error::SchemaVersion {
                found: 99,
                expected: 5
            }
        ));
        let msg = err.to_string();
        assert!(msg.contains("99") && msg.contains('5'), "{msg}");
    }

    #[test]
    fn a_backup_keeps_the_schema_version() {
        let s = Store::open_in_memory().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("copy.db");
        s.backup_to(&dest).unwrap();
        assert!(Store::open(&dest).is_ok());
    }

    fn fts_ids(s: &Store, query: &str) -> Vec<i64> {
        let mut st = s
            .conn()
            .prepare("SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?1 ORDER BY rowid")
            .unwrap();
        st.query_map([query], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    #[test]
    fn fts_index_follows_insert_update_and_delete() {
        let mut s = Store::open_in_memory().unwrap();
        let id = s
            .insert(
                &new_memory("Acer notebook runs the hive"),
                &author(Principal::owner()),
                Trust::Owner,
                None,
                NOW,
            )
            .unwrap();
        assert_eq!(fts_ids(&s, "notebook"), vec![id]);
        assert_eq!(fts_ids(&s, "ddr4"), vec![id], "tags are indexed too");

        s.conn().execute("UPDATE memories SET text = 'the hive runs on a thinkpad', tags = 'server' WHERE id = ?1", [id]).unwrap();
        assert!(fts_ids(&s, "notebook").is_empty());
        assert!(fts_ids(&s, "ddr4").is_empty());
        assert_eq!(fts_ids(&s, "thinkpad"), vec![id]);
        assert_eq!(fts_ids(&s, "server"), vec![id]);

        // A soft delete leaves the row, and so its index entry, alone: recall filters on `deleted`.
        s.soft_delete(id, &author(Principal::owner()), NOW + 1)
            .unwrap();
        assert_eq!(fts_ids(&s, "thinkpad"), vec![id]);

        s.conn()
            .execute("DELETE FROM memories WHERE id = ?1", [id])
            .unwrap();
        assert!(fts_ids(&s, "thinkpad").is_empty());
    }

    #[test]
    fn backup_to_writes_a_readable_copy() {
        let mut s = Store::open_in_memory().unwrap();
        let id = s
            .insert(
                &new_memory("backed up"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("copy.db");
        s.backup_to(&dest).unwrap();

        let copy = Store::open(&dest).unwrap();
        assert_eq!(copy.get(id).unwrap().unwrap().text, "backed up");
        assert_eq!(copy.log().unwrap().len(), 1);
    }

    fn user_version(path: &std::path::Path) -> i64 {
        rusqlite::Connection::open(path)
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap()
    }

    fn key(harness: &str, session_id: &str) -> SessionKey {
        SessionKey {
            harness: harness.into(),
            session_id: session_id.into(),
        }
    }

    fn facts<'a>(vault_path: &'a str, project: Option<&'a str>) -> VaultFacts<'a> {
        VaultFacts {
            vault_path,
            raw_len: 123_456,
            zst_len: 7_890,
            sha256: "ab12",
            uploaded: NOW,
            project,
            parent: None,
            first_ts: Some(NOW - 600),
            last_ts: Some(NOW - 60),
            turns: 42,
            from_zero: false,
        }
    }

    #[test]
    fn a_link_names_the_thread_and_the_opener_and_the_row_is_found_by_either_id() {
        let mut s = Store::open_in_memory().unwrap();
        let k = key("claude", "c1");
        s.session_or_new(&k, "desk").unwrap();
        assert!(
            s.set_session_link(&k, "desk", Some("t-1"), Some("owner"))
                .unwrap()
        );
        assert!(
            !s.set_session_link(&key("claude", "nope"), "desk", Some("t-9"), None)
                .unwrap()
        );
        assert!(
            s.session(&key("claude", "nope"), "desk").unwrap().is_none(),
            "a link makes no row"
        );
        let by_thread = s.sessions_for("t-1").unwrap();
        assert_eq!(
            (by_thread.len(), by_thread[0].opened_by.as_deref()),
            (1, Some("owner"))
        );
        assert_eq!(
            s.sessions_for("c1").unwrap()[0].thread.as_deref(),
            Some("t-1")
        );
        s.set_session_link(&k, "desk", None, None).unwrap();
        assert_eq!(
            s.sessions_for("t-1").unwrap().len(),
            1,
            "a None leaves what is there"
        );
        assert!(s.sessions_for("t-2").unwrap().is_empty());
    }

    #[test]
    fn a_vault_commit_is_one_log_line_that_a_memory_purge_leaves_alone() {
        let mut s = Store::open_in_memory().unwrap();
        let id = s
            .insert(
                &new_memory("purge me"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();
        s.log_vault_commit(
            NOW,
            &Principal::claude(),
            &key("claude", "s1"),
            "desk",
            9,
            "ab12",
        )
        .unwrap();
        s.purge(&[id]).unwrap();
        let log = s.log().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[1].op, "vault_commit");
        assert_eq!(log[1].principal, Principal::claude());
        assert_eq!(
            log[1].payload,
            serde_json::json!({
                "key": {"harness": "claude", "session_id": "s1"},
                "machine": "desk",
                "raw_len": 9,
                "sha256": "ab12",
            })
        );
    }

    #[test]
    fn a_version_2_database_opens_and_gains_the_sessions_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v2.db");
        drop(Store::open(&path).unwrap());
        // What a version 2 build left: everything but the sessions table.
        rusqlite::Connection::open(&path)
            .unwrap()
            .execute_batch("DROP TABLE IF EXISTS sessions; PRAGMA user_version = 2;")
            .unwrap();
        assert_eq!(user_version(&path), 2);

        let store = Store::open(&path).unwrap();
        assert_eq!(user_version(&path), 5);
        assert!(store.sessions_page(None, 0, 10).unwrap().is_empty());
    }

    #[test]
    fn a_version_6_database_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v6.db");
        drop(Store::open(&path).unwrap());
        rusqlite::Connection::open(&path)
            .unwrap()
            .pragma_update(None, "user_version", 6)
            .unwrap();
        assert!(matches!(
            Store::open(&path),
            Err(Error::SchemaVersion {
                found: 6,
                expected: 5
            })
        ));
        assert_eq!(user_version(&path), 6, "a refused file is not restamped");
    }

    #[test]
    fn a_session_row_is_one_per_harness_session_and_machine() {
        let mut store = Store::open_in_memory().unwrap();
        let a = store.session_or_new(&key("claude", "s1"), "desk").unwrap();
        let again = store.session_or_new(&key("claude", "s1"), "desk").unwrap();
        let other = store.session_or_new(&key("claude", "s1"), "rack").unwrap();
        let codex = store.session_or_new(&key("codex", "s1"), "desk").unwrap();
        assert_eq!(a.id, again.id);
        assert_eq!(a, again);
        assert_ne!(a.id, other.id);
        assert_ne!(a.id, codex.id);
        // A new row is empty.
        assert_eq!(
            (
                a.harness.as_str(),
                a.session_id.as_str(),
                a.machine.as_str()
            ),
            ("claude", "s1", "desk")
        );
        assert_eq!((a.turns, a.raw_len, a.zst_len), (0, 0, 0));
        assert_eq!((a.vault_path, a.sha256, a.uploaded), (None, None, None));
        assert!(!a.purged);
        assert_eq!(
            store.session(&key("claude", "s1"), "desk").unwrap(),
            Some(again)
        );
        assert_eq!(store.session(&key("claude", "s2"), "desk").unwrap(), None);
    }

    #[test]
    fn set_session_vault_keeps_the_project_when_given_none() {
        let mut store = Store::open_in_memory().unwrap();
        let k = key("claude", "s1");
        let row = store.session_or_new(&k, "desk").unwrap();

        store
            .set_session_vault(row.id, &facts("desk/claude/s1.zst", Some("harbour")))
            .unwrap();
        let first = store.session(&k, "desk").unwrap().unwrap();
        assert_eq!(first.project.as_deref(), Some("harbour"));
        assert_eq!(first.vault_path.as_deref(), Some("desk/claude/s1.zst"));
        assert_eq!((first.raw_len, first.zst_len), (123_456, 7_890));
        assert_eq!(first.sha256.as_deref(), Some("ab12"));
        assert_eq!(first.uploaded, Some(NOW));
        assert_eq!(
            (first.first_ts, first.last_ts),
            (Some(NOW - 600), Some(NOW - 60))
        );
        assert_eq!(first.turns, 42);

        let mut later = facts("desk/claude/s1.v2.zst", None);
        later.parent = Some("p0");
        later.turns = 50;
        store.set_session_vault(row.id, &later).unwrap();
        let second = store.session(&k, "desk").unwrap().unwrap();
        assert_eq!(second.project.as_deref(), Some("harbour"));
        assert_eq!(second.parent.as_deref(), Some("p0"));
        assert_eq!(second.vault_path.as_deref(), Some("desk/claude/s1.v2.zst"));
        assert_eq!(second.turns, 50);

        // The parent, once set, is kept the same way.
        store
            .set_session_vault(row.id, &facts("desk/claude/s1.v3.zst", None))
            .unwrap();
        let third = store.session(&k, "desk").unwrap().unwrap();
        assert_eq!(third.parent.as_deref(), Some("p0"));
        assert_eq!(third.project.as_deref(), Some("harbour"));
    }

    #[test]
    fn sessions_page_walks_by_id_and_filters_by_machine() {
        let mut store = Store::open_in_memory().unwrap();
        let mut desk = Vec::new();
        for (sid, machine) in [
            ("s1", "desk"),
            ("s2", "rack"),
            ("s3", "desk"),
            ("s4", "rack"),
            ("s5", "desk"),
        ] {
            let row = store.session_or_new(&key("claude", sid), machine).unwrap();
            if machine == "desk" {
                desk.push(row.id);
            }
        }

        let first = store.sessions_page(Some("desk"), 0, 2).unwrap();
        assert_eq!(first.iter().map(|r| r.id).collect::<Vec<_>>(), desk[..2]);
        assert!(first.iter().all(|r| r.machine == "desk"));
        let last = first.last().unwrap();
        let rest = store.sessions_page(Some("desk"), last.id, 2).unwrap();
        assert_eq!(rest.iter().map(|r| r.id).collect::<Vec<_>>(), desk[2..]);
        assert!(
            store
                .sessions_page(Some("desk"), desk[2], 2)
                .unwrap()
                .is_empty()
        );

        let all = store.sessions_page(None, 0, 10).unwrap();
        assert_eq!(all.len(), 5);
        assert!(all.windows(2).all(|w| w[0].id < w[1].id), "ascending by id");
        assert!(store.sessions_page(None, 0, 0).unwrap().is_empty());
    }

    #[test]
    fn idle_sessions_are_listed_oldest_upload_first_and_their_length_can_be_set() {
        let mut store = Store::open_in_memory().unwrap();
        let mut ids = Vec::new();
        // (session, uploaded): s4 has no vault file, s5 was purged.
        for (sid, uploaded) in [("s1", NOW - 50), ("s2", NOW - 90), ("s3", NOW)] {
            let id = store
                .session_or_new(&key("claude", sid), "desk")
                .unwrap()
                .id;
            let path = format!("claude/desk/{sid}.jsonl.zst");
            let f = VaultFacts {
                uploaded,
                ..facts(&path, None)
            };
            store.set_session_vault(id, &f).unwrap();
            ids.push(id);
        }
        store.session_or_new(&key("claude", "s4"), "desk").unwrap();
        let s5 = store
            .session_or_new(&key("claude", "s5"), "desk")
            .unwrap()
            .id;
        store
            .set_session_vault(s5, &facts("claude/desk/s5.jsonl.zst", None))
            .unwrap();
        store
            .mark_session_purged(&key("claude", "s5"), None)
            .unwrap();

        let idle = |s: &Store, cutoff, limit| -> Vec<i64> {
            s.sessions_idle_since(cutoff, limit)
                .unwrap()
                .iter()
                .map(|r| r.id)
                .collect()
        };
        // Strictly before the cutoff, oldest upload first.
        assert_eq!(idle(&store, NOW, 10), vec![ids[1], ids[0]]);
        assert_eq!(idle(&store, NOW + 1, 10), vec![ids[1], ids[0], ids[2]]);
        assert_eq!(idle(&store, NOW + 1, 1), vec![ids[1]]);
        assert!(idle(&store, NOW - 90, 10).is_empty());

        store.set_session_zst_len(ids[0], 99, NOW + 7).unwrap();
        let row = store
            .session(&key("claude", "s1"), "desk")
            .unwrap()
            .unwrap();
        assert_eq!((row.zst_len, row.repacked_raw_len), (99, 123_456));
        assert_eq!(
            (row.raw_len, row.sha256.as_deref(), row.uploaded),
            (123_456, Some("ab12"), Some(NOW - 50))
        );
        // Repacked at its current length: no longer listed.
        assert_eq!(idle(&store, NOW + 1, 10), vec![ids[1], ids[2]]);
        // A later commit leaves the mark alone, so once it has grown it is listed again.
        let path = "claude/desk/s1.jsonl.zst";
        let grown = VaultFacts {
            raw_len: 200_000,
            uploaded: NOW - 70,
            ..facts(path, None)
        };
        store.set_session_vault(ids[0], &grown).unwrap();
        let row = store
            .session(&key("claude", "s1"), "desk")
            .unwrap()
            .unwrap();
        assert_eq!(row.repacked_raw_len, 123_456);
        assert_eq!(idle(&store, NOW + 1, 10), vec![ids[1], ids[0], ids[2]]);
    }

    #[test]
    fn the_file_changed_time_follows_commits_and_repacks_that_change_the_file() {
        let mut store = Store::open_in_memory().unwrap();
        let k = key("claude", "s1");
        let id = store.session_or_new(&k, "desk").unwrap().id;
        assert_eq!(
            store.session(&k, "desk").unwrap().unwrap().file_changed,
            None
        );
        let path = "claude/desk/s1.jsonl.zst";
        store.set_session_vault(id, &facts(path, None)).unwrap();
        let row = store.session(&k, "desk").unwrap().unwrap();
        assert_eq!(row.file_changed, Some(NOW));
        // An append keeps the repack mark; a commit from 0 is one frame, as a repack leaves it.
        assert_eq!(row.repacked_raw_len, 0);
        let whole = VaultFacts {
            raw_len: 200_000,
            uploaded: NOW + 10,
            from_zero: true,
            ..facts(path, None)
        };
        store.set_session_vault(id, &whole).unwrap();
        let row = store.session(&k, "desk").unwrap().unwrap();
        assert_eq!(
            (row.repacked_raw_len, row.file_changed),
            (200_000, Some(NOW + 10))
        );
        assert!(store.sessions_idle_since(i64::MAX, 10).unwrap().is_empty());

        // A repack that left the length as it was did not change the file.
        store
            .set_session_zst_len(id, row.zst_len, NOW + 20)
            .unwrap();
        let row = store.session(&k, "desk").unwrap().unwrap();
        assert_eq!(row.file_changed, Some(NOW + 10));
        store
            .set_session_zst_len(id, row.zst_len - 1, NOW + 30)
            .unwrap();
        let row = store.session(&k, "desk").unwrap().unwrap();
        assert_eq!(row.file_changed, Some(NOW + 30));
    }

    #[test]
    fn a_read_only_store_reads_beside_a_writer_and_creates_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hive.db");
        assert!(Store::open_read_only(&path).is_err());
        assert!(!path.exists());
        let mut writer = Store::open(&path).unwrap();
        writer.session_or_new(&key("claude", "s1"), "desk").unwrap();
        let reader = Store::open_read_only(&path).unwrap();
        assert!(
            reader
                .session(&key("claude", "s1"), "desk")
                .unwrap()
                .is_some()
        );
        // A write the reader did not see when it opened is seen by its next read.
        writer.session_or_new(&key("claude", "s2"), "desk").unwrap();
        assert_eq!(reader.sessions_page(None, 0, 10).unwrap().len(), 2);
        // And the reader cannot write.
        assert!(reader.conn().execute("DELETE FROM sessions", []).is_err());
    }

    #[test]
    fn sessions_page_is_clamped_to_its_maximum() {
        let mut store = Store::open_in_memory().unwrap();
        for i in 0..MAX_SESSIONS_PAGE + 3 {
            store
                .session_or_new(&key("claude", &format!("s{i}")), "desk")
                .unwrap();
        }
        let page = store.sessions_page(None, 0, usize::MAX).unwrap();
        assert_eq!(page.len(), MAX_SESSIONS_PAGE);
    }

    #[test]
    fn a_purged_session_loses_its_vault_facts_but_its_path_and_stays_listed() {
        let mut store = Store::open_in_memory().unwrap();
        let k = key("claude", "s1");
        let desk = store.session_or_new(&k, "desk").unwrap();
        let rack = store.session_or_new(&k, "rack").unwrap();
        let untouched = store.session_or_new(&key("claude", "s2"), "desk").unwrap();
        store
            .set_session_vault(desk.id, &facts("desk/claude/s1.zst", Some("harbour")))
            .unwrap();
        store
            .set_session_vault(rack.id, &facts("rack/claude/s1.zst", None))
            .unwrap();
        store
            .set_session_vault(untouched.id, &facts("desk/claude/s2.zst", None))
            .unwrap();

        let old = store.mark_session_purged(&k, Some("desk")).unwrap();
        assert_eq!(old, vec!["desk/claude/s1.zst".to_string()]);
        let row = store.session(&k, "desk").unwrap().unwrap();
        assert!(row.purged);
        // The path is kept, so a copy of the vault that still holds the file can be found.
        assert_eq!(row.vault_path.as_deref(), Some("desk/claude/s1.zst"));
        assert_eq!((row.raw_len, row.zst_len), (0, 0));
        assert_eq!(row.sha256, None);
        // What is not a vault fact stays.
        assert_eq!(row.project.as_deref(), Some("harbour"));
        assert_eq!(row.turns, 42);
        // Stays listed.
        let listed = store.sessions_page(Some("desk"), 0, 10).unwrap();
        assert!(listed.iter().any(|r| r.id == desk.id && r.purged));
        // The other machine's copy and the other session are untouched.
        let other = store.session(&k, "rack").unwrap().unwrap();
        assert!(!other.purged);
        assert_eq!(other.vault_path.as_deref(), Some("rack/claude/s1.zst"));
        assert!(
            !store
                .session(&key("claude", "s2"), "desk")
                .unwrap()
                .unwrap()
                .purged
        );

        // With no machine, every machine's row of the session is purged; only the rows it
        // newly marked are answered.
        let old = store.mark_session_purged(&k, None).unwrap();
        assert_eq!(old, vec!["rack/claude/s1.zst".to_string()]);
        assert!(store.mark_session_purged(&k, None).unwrap().is_empty());
        assert!(store.session(&k, "rack").unwrap().unwrap().purged);
        assert!(
            store
                .mark_session_purged(&key("claude", "nope"), None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_purge_is_recorded_per_harness_and_session_without_a_row() {
        let mut store = Store::open_in_memory().unwrap();
        let k = key("claude", "s1");
        assert!(!store.is_session_purged(&k).unwrap());
        store.record_session_purge(&k, NOW).unwrap();
        // Recorded twice is not an error, and the first time stands.
        store.record_session_purge(&k, NOW + 5).unwrap();
        assert!(store.is_session_purged(&k).unwrap());
        let at: i64 = store
            .conn()
            .query_row("SELECT at FROM purged_sessions", [], |r| r.get(0))
            .unwrap();
        assert_eq!(at, NOW);
        // No row was made for it, and other sessions are not purged.
        assert_eq!(store.session(&k, "desk").unwrap(), None);
        assert!(!store.is_session_purged(&key("codex", "s1")).unwrap());
        assert!(!store.is_session_purged(&key("claude", "s2")).unwrap());
    }

    #[test]
    fn opening_migrates_legacy_claude_trust_to_agent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.db");
        let mut s = Store::open(&path).unwrap();
        let id = s
            .insert(
                &new_memory("legacy claude row"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();
        s.conn()
            .execute("UPDATE memories SET trust = 'claude' WHERE id = ?1", [id])
            .unwrap();
        drop(s);

        let reopened = Store::open(&path).unwrap();
        let mem = reopened.get(id).unwrap().unwrap();
        assert_eq!(mem.trust, Trust::Agent);
        let raw_trust: String = reopened
            .conn()
            .query_row("SELECT trust FROM memories WHERE id = ?1", [id], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(raw_trust, "agent");
    }
}
