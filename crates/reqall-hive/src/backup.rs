//! `reqall hive backup` and `reqall hive restore`: dated, checked copies of the database, and
//! the way back from one.
//!
//! A backup is only worth having if it is known to be good and if yesterday's is still there
//! when today's turns out to hold a bad day's writes. So every copy is checked with SQLite's
//! integrity check before it is kept, copies are named by the time they were made, and the
//! newest `keep` are retained. A dated copy is kept compressed with zstd, once decompressing
//! it again is shown to give back the checked bytes.

use std::fs::{self, DirBuilder, File, OpenOptions, TryLockError};
use std::io::{self, Read};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use reqall_core::render::utc_date;
use reqall_core::{FileReport, Store, inspect_file};
use sha2::{Digest as _, Sha256};

use crate::purge::refuse_while_running;
use crate::vault::ZSTD_LEVEL;

/// Dated backups are `hive-<UTC date>T<HHMMSS>Z.db.zst`: the checked copy, compressed.
/// Earlier builds wrote them uncompressed as `hive-<UTC date>T<HHMMSS>Z.db`; those still count.
const PREFIX: &str = "hive-";
const SUFFIX: &str = ".db.zst";
const PLAIN_SUFFIX: &str = ".db";
/// The first four bytes of a zstd frame.
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// The file name of a backup made at `now` (Unix seconds). Names sort by time.
pub fn dated_name(now: i64) -> String {
    format!("{PREFIX}{}{SUFFIX}", utc_stamp(now))
}

/// `now` as `<UTC date>T<HHMMSS>Z`, the time part of every name this module makes.
fn utc_stamp(now: i64) -> String {
    let s = now.rem_euclid(86_400);
    format!(
        "{}T{:02}{:02}{:02}Z",
        utc_date(now),
        s / 3600,
        s % 3600 / 60,
        s % 60
    )
}

/// A dated backup, compressed or from an earlier build. Those are pruned, so a copy that was put
/// beside them by hand, under a name that only begins and ends as theirs do, is none.
fn is_dated(name: &str) -> bool {
    let stamp = name.strip_prefix(PREFIX).and_then(|rest| {
        rest.strip_suffix(SUFFIX)
            .or_else(|| rest.strip_suffix(PLAIN_SUFFIX))
    });
    stamp.is_some_and(|stamp| {
        stamp
            .chars()
            .map(|c| if c.is_ascii_digit() { '0' } else { c })
            .eq("0000-00-00T000000Z".chars())
    })
}

/// Deletes what backups cut off before `before` left in `dir`: the uncompressed copy of the
/// database and half-written files, which nothing else would ever remove. Says what it did.
fn clear_cut_off(dir: &Path, before: i64) -> Result<Vec<String>, String> {
    let at = |e: io::Error| format!("{}: {e}", dir.display());
    let before = dated_name(before);
    let mut lines = Vec::new();
    for entry in fs::read_dir(dir).map_err(at)? {
        let entry = entry.map_err(at)?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        // The last is what SQLite keeps beside a copy it has not finished.
        let left_over = [
            ".checked",
            ".partial",
            ".checked.partial",
            ".checked.partial-journal",
        ]
        .iter()
        .any(|end| name.strip_suffix(end).is_some_and(|n| n.ends_with(SUFFIX)));
        if name.starts_with(PREFIX) && left_over && name < before.as_str() {
            lines.push(match fs::remove_file(entry.path()) {
                Ok(()) => format!("removed {name}, left by a backup that was cut off"),
                Err(e) => {
                    format!("could not remove {name}, left by a backup that was cut off: {e}")
                }
            });
        }
    }
    Ok(lines)
}

fn make_private_dir(dir: &Path) -> Result<(), String> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))
}

fn describe(report: &FileReport) -> String {
    format!(
        "{} memories, {} session turns, schema {}",
        report.memories, report.session_turns, report.schema_version
    )
}

/// Copies `db` to `to` with SQLite's online backup, checks the copy, and only then puts it in
/// place: a copy that cannot be made whole or fails the integrity check is deleted and nothing
/// is replaced. Neither is a database that something has open, which may be `db` itself: the
/// process would write on into a file without a name, and its log into the copy.
pub fn backup_to_file(db: &Path, to: &Path) -> Result<FileReport, String> {
    if !db.is_file() {
        return Err(format!("{}: no such database", db.display()));
    }
    if let Some(log) = log_beside(to) {
        return Err(format!(
            "{} is a database in use, or one that was not closed ({} is beside it); not replaced",
            to.display(),
            log.display()
        ));
    }
    if let Some(dir) = to.parent()
        && !dir.as_os_str().is_empty()
    {
        make_private_dir(dir)?;
    }
    let partial = with_suffix(to, ".partial");
    let _ = fs::remove_file(&partial);
    let result = (|| {
        let store = Store::open(db).map_err(|e| format!("{}: {e}", db.display()))?;
        store
            .backup_to(&partial)
            .map_err(|e| format!("backup to {}: {e}", partial.display()))?;
        drop(store);
        let report =
            inspect_file(&partial).map_err(|e| format!("the copy cannot be read back: {e}"))?;
        if let Err(found) = &report.integrity {
            return Err(format!(
                "the copy failed SQLite's integrity check ({found}); nothing was replaced"
            ));
        }
        fs::rename(&partial, to).map_err(|e| format!("{}: {e}", to.display()))?;
        Ok(report)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

/// SHA-256 of everything `reader` yields, as lowercase hex.
fn sha256_of(mut reader: impl Read) -> io::Result<String> {
    let mut hasher = Sha256::new();
    io::copy(&mut reader, &mut hasher)?;
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Compresses `src` at the vault's level into `to`, through `<to>.partial`, which is put in
/// place only once decompressing it again gives back bytes with `src`'s SHA-256. On any failure
/// nothing is left at `to` or beside it.
fn compress_checked(src: &Path, to: &Path) -> Result<(), String> {
    let partial = with_suffix(to, ".partial");
    let at = |p: &Path| {
        let p = p.to_path_buf();
        move |e: io::Error| format!("{}: {e}", p.display())
    };
    let result = (|| {
        let _ = fs::remove_file(&partial);
        let expected = sha256_of(File::open(src).map_err(at(src))?).map_err(at(src))?;
        let out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&partial)
            .map_err(at(&partial))?;
        let mut encoder =
            zstd::stream::write::Encoder::new(out, ZSTD_LEVEL).map_err(at(&partial))?;
        encoder.include_checksum(true).map_err(at(&partial))?;
        io::copy(&mut File::open(src).map_err(at(src))?, &mut encoder).map_err(at(&partial))?;
        let out = encoder.finish().map_err(at(&partial))?;
        out.sync_all().map_err(at(&partial))?;
        drop(out);
        let decoder = zstd::stream::read::Decoder::new(File::open(&partial).map_err(at(&partial))?)
            .map_err(at(&partial))?;
        let found = sha256_of(decoder).map_err(at(&partial))?;
        if found != expected {
            return Err(format!(
                "the compressed copy does not decompress to the checked one (sha256 {found}, expected {expected}); nothing was kept"
            ));
        }
        fs::rename(&partial, to).map_err(at(to))?;
        if let Some(dir) = to.parent() {
            File::open(dir)
                .and_then(|d| d.sync_all())
                .map_err(at(dir))?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

/// Makes a dated, checked backup in `dir`, compressed, then deletes all but the newest `keep`
/// dated backups there (compressed ones and plain ones from earlier builds alike). What a
/// backup cut off over a day ago left goes first: it may have filled the disk. Says what it
/// did. `keep` of 0 is refused: it would delete the backup just made.
pub fn backup_dated(db: &Path, dir: &Path, keep: usize, now: i64) -> Result<String, String> {
    if keep == 0 {
        return Err("--keep must be at least 1".into());
    }
    make_private_dir(dir)?;
    // A day, so that a backup being made at the same time keeps its files.
    let cleared = clear_cut_off(dir, now - 86_400)?;
    let to = dir.join(dated_name(now));
    // The uncompressed, checked copy, under a name never taken for a dated backup.
    let checked = with_suffix(&to, ".checked");
    let report = backup_to_file(db, &checked)?;
    let packed = compress_checked(&checked, &to);
    let removed = fs::remove_file(&checked);
    packed?;
    let mut lines = vec![format!(
        "backed up to {} ({})",
        to.display(),
        describe(&report)
    )];
    if let Err(e) = removed {
        lines.push(format!(
            "could not remove the uncompressed copy {}: {e}",
            checked.display()
        ));
    }
    lines.extend(cleared);

    let mut dated: Vec<String> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| is_dated(name))
        .collect();
    dated.sort();
    let extra = dated.len().saturating_sub(keep);
    for name in &dated[..extra] {
        match fs::remove_file(dir.join(name)) {
            Ok(()) => lines.push(format!("removed {name} (keeping the newest {keep})")),
            Err(e) => lines.push(format!("could not remove {name}: {e}")),
        }
    }
    Ok(lines.join("\n"))
}

/// Whether the file at `path` starts as a zstd frame does.
fn is_compressed(path: &Path) -> Result<bool, String> {
    let mut head = [0u8; 4];
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match file.read_exact(&mut head) {
        Ok(()) => Ok(head == ZSTD_MAGIC),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Copies the backup `from` into a new file `to`, decompressed when it is `compressed`. The new
/// file is private and writable, whatever the mode of the backup. Removes `to` on failure.
fn copy_out(from: &Path, compressed: bool, to: &Path) -> Result<(), String> {
    let result = (|| -> io::Result<()> {
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(to)?;
        let mut backup = File::open(from)?;
        if compressed {
            zstd::stream::copy_decode(backup, &mut out)?;
        } else {
            io::copy(&mut backup, &mut out)?;
        }
        out.sync_all()
    })();
    result.map_err(|e| {
        let _ = fs::remove_file(to);
        if compressed {
            let from = from.display();
            format!("{from} cannot be decompressed ({e}); not restored")
        } else {
            format!("copy to {}: {e}", to.display())
        }
    })
}

/// What `inspect_file` finds in `file`, refused unless it passes the integrity check and this
/// build can read it. Errors name `from`, the backup the owner asked for.
fn check_backup(file: &Path, from: &Path) -> Result<FileReport, String> {
    let report = inspect_file(file).map_err(|e| format!("{}: {e}", from.display()))?;
    if let Err(found) = &report.integrity {
        return Err(format!(
            "{} fails SQLite's integrity check ({found}); not restored",
            from.display()
        ));
    }
    if !report.readable_by_this_build() {
        return Err(format!(
            "{} has schema version {}, which this build cannot read; not restored",
            from.display(),
            report.schema_version
        ));
    }
    Ok(report)
}

/// Replaces the database at `db` with the backup `from`, a plain SQLite file or a compressed
/// one (`.db.zst`, told apart by its first bytes). A compressed backup is first decompressed
/// to a private temporary file beside the database, and that file is what is checked and put
/// in place.
///
/// Refused while a hive answers on `socket` (it holds the database open) or another restore
/// runs, when `from` fails the integrity check, has a write-ahead log beside it, or was written
/// by a newer build. The database being replaced is not deleted: it is moved aside, with its WAL
/// folded in, to `<db>.before-restore-<UTC time>.db`, and the answer says where.
pub fn restore(db: &Path, from: &Path, socket: &Path, now: i64) -> Result<String, String> {
    refuse_while_running(socket, "restore")?;
    if !from.is_file() {
        return Err(format!("{}: no such backup", from.display()));
    }
    // Beside a copy made by hand: `backup` folds the log in.
    if let Some(log) = log_beside(from) {
        return Err(format!(
            "{} may hold changes that are not in {}; not restored. Fold them in first (sqlite3 \
             {} 'PRAGMA wal_checkpoint(TRUNCATE)'), or move that log away to restore without it",
            log.display(),
            from.display(),
            from.display()
        ));
    }
    let _alone = keep_others_out(db)?;
    // Stage inside a brand-new private 0700 directory beside `db` (same filesystem so
    // `put_in_place` rename stays atomic). This can never collide with `from` (even if `from`
    // is a symlink or leftover `.restore-partial`) and cleanup removes only files created by
    // this restore attempt.
    let stage_dir = create_stage_dir(db, now)?;
    let partial = stage_dir.join("staged.db");
    let cleanup_stage = || {
        let _ = fs::remove_dir_all(&stage_dir);
    };

    let report = if is_compressed(from)? {
        copy_out(from, true, &partial).inspect_err(|_| cleanup_stage())?;
        check_backup(&partial, from).inspect_err(|_| cleanup_stage())?
    } else {
        let report = check_backup(from, from).inspect_err(|_| cleanup_stage())?;
        copy_out(from, false, &partial).inspect_err(|_| cleanup_stage())?;
        report
    };

    // Migrate, renew copy_id, and completely fold WAL on the staged copy BEFORE replacing the
    // live database so an older backup never collides with a prior `.before-v5` or strands the
    // hive mid-restore.
    let memories = match stage_migrate_and_fold(&partial, from) {
        Ok(n) => n,
        Err(e) => {
            cleanup_stage();
            return Err(e);
        }
    };

    match put_in_place(db, &partial, socket, now) {
        Ok(mut lines) => {
            cleanup_stage();
            // Confirm the final path opens cleanly in WAL mode as the hive will.
            Store::open(db).map_err(|e| {
                format!(
                    "{} was put in place from {}, but cannot be opened: {e}\n{}",
                    db.display(),
                    from.display(),
                    lines.join("\n")
                )
            })?;
            lines.insert(
                0,
                format!(
                    "restored {} from {} ({memories} memories, {} session turns)",
                    db.display(),
                    from.display(),
                    report.session_turns
                ),
            );
            Ok(lines.join("\n"))
        }
        Err(e) => {
            cleanup_stage();
            Err(e)
        }
    }
}

/// Creates a brand-new mode-0700 staging directory beside `db` on the same filesystem.
fn create_stage_dir(db: &Path, now: i64) -> Result<PathBuf, String> {
    let pid = std::process::id();
    for attempt in 0..1_000u32 {
        let cand = with_suffix(db, &format!(".restore-stage-{pid}-{now}-{attempt}"));
        match DirBuilder::new().mode(0o700).create(&cand) {
            Ok(()) => return Ok(cand),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", cand.display())),
        }
    }
    Err(format!(
        "could not create a staging directory beside {}",
        db.display()
    ))
}

/// Opens the staged restore file, runs any schema migration and copy-id renewal, and requires a
/// complete WAL checkpoint (`Ok(true)`) before the staged file may replace the live database.
fn stage_migrate_and_fold(partial: &Path, from: &Path) -> Result<i64, String> {
    stage_migrate_and_fold_with(partial, from, reqall_core::fold_wal)
}

fn stage_migrate_and_fold_with(
    partial: &Path,
    from: &Path,
    fold: impl FnOnce(&Path) -> reqall_core::Result<bool>,
) -> Result<i64, String> {
    let memories = Store::open(partial)
        .and_then(|mut store| {
            store.renew_copy_id()?;
            store.memory_count()
        })
        .map_err(|e| {
            format!(
                "{} could not be opened or migrated before restore (current database untouched): {e}",
                from.display()
            )
        })?;
    match fold(partial) {
        Ok(true) => Ok(memories),
        Ok(false) => Err(format!(
            "cannot fold staged WAL for {} because another connection held it busy (current database untouched)",
            from.display()
        )),
        Err(e) => Err(format!(
            "cannot fold staged WAL for {} (current database untouched): {e}",
            from.display()
        )),
    }
}

/// Keeps every other restore of `db` out until the answer is dropped: two at once would write
/// into one another's copy and give the old database the same name, one on top of the other.
/// Makes the folder of `db` when there is none.
fn keep_others_out(db: &Path) -> Result<File, String> {
    let dir = match db.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    make_private_dir(dir)?;
    let at = |e: io::Error| format!("{}: {e}", dir.display());
    let folder = File::open(dir).map_err(at)?;
    match folder.try_lock() {
        Ok(()) => Ok(folder),
        Err(TryLockError::WouldBlock) => Err(format!(
            "another restore is running in {}; not restored",
            dir.display()
        )),
        Err(TryLockError::Error(e)) => Err(at(e)),
    }
}

/// `path` with `suffix` added to its file name.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// The write-ahead log of the database at `path`, unless there is none or it is empty. SQLite
/// keeps it beside the file, wherever a link to that file is.
fn log_beside(path: &Path) -> Option<PathBuf> {
    let file = fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    let log = with_suffix(&file, "-wal");
    fs::metadata(&log).is_ok_and(|m| m.len() > 0).then_some(log)
}

/// Moves whatever is at `db` aside and puts `partial` there. Says where the old files went. When
/// that fails part way they are put back: a hive started then would begin an empty database.
///
/// Asks once more whether a hive answers on `socket`: unpacking and checking the backup took a
/// while, and one started meanwhile would go on with the database moved aside.
fn put_in_place(db: &Path, partial: &Path, socket: &Path, now: i64) -> Result<Vec<String>, String> {
    refuse_while_running(socket, "restore")?;
    // Named by the time and ending in `.db`: it is plain SQLite, whatever the backup was. By the
    // next free second when an earlier restore took this one: that file is the only copy.
    let aside = (now..)
        .map(|at| with_suffix(db, &format!(".before-restore-{}.db", utc_stamp(at))))
        .find(|name| !name.exists())
        .ok_or("no free name for the old database")?;
    swap(db, partial, &aside, now).map_err(|e| {
        for ext in ["-wal", "-shm", ""] {
            let (from, to) = (with_suffix(&aside, ext), with_suffix(db, ext));
            if !to.exists() {
                let _ = fs::rename(from, to);
            }
        }
        if aside.exists() {
            format!(
                "{e}; the database it was to replace is at {}",
                aside.display()
            )
        } else {
            e
        }
    })
}

/// The steps of [`put_in_place`].
///
/// The database being replaced may be the reason for the restore: damaged, or written by a
/// newer build. So it is never opened as a hive database here, and nothing about it can stop
/// the restore. Its WAL is folded into it when SQLite can still do that; when it cannot, the
/// `-wal` and `-shm` files are moved aside with it, so the set stays together for whoever
/// examines it. No WAL is ever left beside the restored file: SQLite would replay it into a
/// database it does not belong to.
fn swap(db: &Path, partial: &Path, aside: &Path, now: i64) -> Result<Vec<String>, String> {
    let rename = |from: &Path, to: &Path| {
        fs::rename(from, to).map_err(|e| format!("{} -> {}: {e}", from.display(), to.display()))
    };
    // A disk that cannot say so must not pass for one without the file.
    let there = |path: &Path| {
        path.try_exists()
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let sidecars = [with_suffix(db, "-wal"), with_suffix(db, "-shm")];
    let mut lines = Vec::new();

    if there(db)? && !db.is_dir() {
        let folded = matches!(reqall_core::fold_wal(db), Ok(true));
        rename(db, aside)?;
        for (side, ext) in sidecars.iter().zip(["-wal", "-shm"]) {
            if !there(side)? {
                continue;
            }
            if folded {
                // Empty after the checkpoint: everything is in the file moved aside.
                fs::remove_file(side).map_err(|e| format!("{}: {e}", side.display()))?;
            } else {
                rename(side, &with_suffix(aside, ext))?;
            }
        }
        lines.push(format!(
            "the database it replaced is kept at {}",
            aside.display()
        ));
        if !folded {
            lines.push(
                "that database could not be opened to fold its write-ahead log in: its -wal and \
                 -shm files, if it had any, are kept beside it under the same name"
                    .to_owned(),
            );
        }
    } else {
        // A WAL whose database is gone.
        for (side, ext) in sidecars.iter().zip(["-wal", "-shm"]) {
            if there(side)? {
                let orphan = with_suffix(db, &format!("{ext}.orphan-{}", utc_stamp(now)));
                rename(side, &orphan)?;
                lines.push(format!(
                    "a leftover {} with no database was moved to {}",
                    side.display(),
                    orphan.display()
                ));
            }
        }
    }
    rename(partial, db)?;
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqall_core::{Author, Kind, NewMemory, Principal, Trust};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    const NOW: i64 = 1_796_000_000;

    fn put(store: &mut Store, text: &str) -> i64 {
        let by = Author {
            principal: Principal::owner(),
            machine: "notebook".into(),
            session: None,
        };
        let m = NewMemory {
            text: text.into(),
            kind: Kind::Fact,
            tags: vec![],
            scope: None,
            source: "conversation".into(),
            supersedes: None,
            private: false,
        };
        store.insert(&m, &by, Trust::Owner, None, NOW).unwrap()
    }

    fn dated_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| is_dated(n))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn dated_names_sort_by_time_and_say_when() {
        assert_eq!(utc_stamp(86_400 + 3_661), "1970-01-02T010101Z");
        assert_eq!(dated_name(0), "hive-1970-01-01T000000Z.db.zst");
        assert_eq!(dated_name(86_400 + 3_661), "hive-1970-01-02T010101Z.db.zst");
        assert!(dated_name(NOW) < dated_name(NOW + 1));
        assert!(dated_name(NOW) < dated_name(NOW + 86_400));
    }

    #[test]
    fn a_dated_backup_is_checked_and_old_ones_are_pruned() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let mut s = Store::open(&db).unwrap();
        put(&mut s, "Tor is off by default");
        drop(s);
        let backups = dir.path().join("backup");

        for day in 0..4 {
            let said = backup_dated(&db, &backups, 3, NOW + day * 86_400).unwrap();
            assert!(said.contains("1 memories"), "{said}");
        }
        let kept = dated_in(&backups);
        assert_eq!(kept.len(), 3, "{kept:?}");
        assert_eq!(kept[0], dated_name(NOW + 86_400), "the oldest was removed");
        // Nothing but the backups is left behind: no partial, WAL or shared-memory files.
        assert_eq!(fs::read_dir(&backups).unwrap().count(), 3);
        // A file that is not a dated backup is never pruned, a copy made by hand included.
        let others = ["notes.txt", "hive-1970-01-01-before-T3.db"];
        for name in others {
            fs::write(backups.join(name), "keep me").unwrap();
        }
        backup_dated(&db, &backups, 1, NOW + 9 * 86_400).unwrap();
        assert_eq!(dated_in(&backups), vec![dated_name(NOW + 9 * 86_400)]);
        assert!(others.iter().all(|name| backups.join(name).exists()));

        assert!(
            backup_dated(&db, &backups, 0, NOW)
                .unwrap_err()
                .contains("at least 1")
        );
    }

    #[test]
    fn what_a_backup_cut_off_long_ago_left_is_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        drop(Store::open(&db).unwrap());
        let backups = dir.path().join("backup");
        fs::create_dir(&backups).unwrap();
        let left = |at: i64, suffix: &str| {
            let path = backups.join(dated_name(at) + suffix);
            fs::write(&path, "the whole database, uncompressed").unwrap();
            path
        };
        let old = [
            left(NOW - 3 * 86_400, ".checked"),
            left(NOW - 3 * 86_400, ".partial"),
            left(NOW - 2 * 86_400, ".checked.partial"),
            left(NOW - 2 * 86_400, ".checked.partial-journal"),
        ];
        let running = left(NOW - 60, ".checked");

        let said = backup_dated(&db, &backups, 3, NOW).unwrap();
        assert!(old.iter().all(|p| !p.exists()), "{old:?}");
        assert!(running.exists(), "it may be of a backup still being made");
        assert!(said.starts_with("backed up to "), "{said}");
        assert_eq!(said.matches("cut off").count(), old.len(), "{said}");
        assert_eq!(dated_in(&backups), vec![dated_name(NOW)]);

        // It may have filled the disk, so it goes before the next copy is made.
        let old = left(NOW - 3 * 86_400, ".checked");
        backup_dated(&dir.path().join("none.db"), &backups, 3, NOW).unwrap_err();
        assert!(!old.exists());
    }

    #[test]
    fn a_backup_of_a_missing_database_is_an_error_and_creates_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let e =
            backup_dated(&dir.path().join("none.db"), &dir.path().join("b"), 3, NOW).unwrap_err();
        assert!(e.contains("no such database"), "{e}");
        assert!(dated_in(&dir.path().join("b")).is_empty());
    }

    /// `--to` naming the hive's own database, or taken for a way to restore.
    #[test]
    fn a_backup_does_not_replace_a_database_that_is_open() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let older = dir.path().join("older.db");
        drop(Store::open(&older).unwrap());
        let mut hive = Store::open(&db).unwrap();
        put(&mut hive, "before the backup");
        let said = [&db, &older].map(|from| backup_to_file(from, &db));
        // Enough for SQLite to move its log into the file it has open.
        for n in 0..300 {
            put(&mut hive, &format!("note {n} after the backup"));
        }
        drop(hive);
        let found = Store::open(&db).and_then(|s| s.memory_count());
        assert_eq!(found.unwrap(), 301);
        for refused in said.map(Result::unwrap_err) {
            assert!(refused.contains("in use"), "{refused}");
        }
        // Closed, it is a file like any other.
        backup_to_file(&older, &db).unwrap();
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 0);
    }

    #[test]
    fn restore_brings_back_the_backed_up_day_and_keeps_what_it_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let socket = dir.path().join("hive.sock");
        let backups = dir.path().join("backup");

        let mut s = Store::open(&db).unwrap();
        let good = put(&mut s, "the good day");
        drop(s);
        backup_dated(&db, &backups, 5, NOW).unwrap();
        let backup = backups.join(dated_name(NOW));
        let backup_bytes = fs::read(&backup).unwrap();

        // A bad day: the good note is purged and junk is written.
        let mut s = Store::open(&db).unwrap();
        s.purge(&[good]).unwrap();
        let junk = put(&mut s, "junk from a bad run");
        drop(s);

        let said = restore(&db, &backup, &socket, NOW + 60).unwrap();
        assert!(
            said.contains("restored") && said.contains("1 memories"),
            "{said}"
        );
        assert!(said.contains("before-restore"), "{said}");

        let s = Store::open(&db).unwrap();
        assert_eq!(s.get(good).unwrap().unwrap().text, "the good day");
        assert_eq!(s.memory_count().unwrap(), 1);
        drop(s);

        // The bad day's database is still there, whole, in case it was wanted after all.
        // Named by the time, and ending in .db: it is plain SQLite, not compressed.
        let aside = PathBuf::from(format!(
            "{}.before-restore-{}.db",
            db.display(),
            utc_stamp(NOW + 60)
        ));
        let old = Store::open(&aside).unwrap();
        assert_eq!(old.get(junk).unwrap().unwrap().text, "junk from a bad run");
        // And the backup itself is untouched and can be restored again.
        assert_eq!(fs::read(&backup).unwrap(), backup_bytes);
        assert!(restore(&db, &backup, &socket, NOW + 120).is_ok());
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);
    }

    /// As when the wrong day was restored first, by a script or with the clock set back.
    #[test]
    fn a_second_restore_in_the_same_second_keeps_what_the_first_one_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let socket = dir.path().join("hive.sock");
        let backup = dir.path().join("empty.db");
        drop(Store::open(&backup).unwrap());
        put(&mut Store::open(&db).unwrap(), "in no backup");

        for _ in 0..2 {
            restore(&db, &backup, &socket, NOW).unwrap();
        }
        let kept: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.to_string_lossy().contains("before-restore"))
            .filter_map(|p| Store::open(&p).unwrap().get(1).unwrap())
            .map(|m| m.text)
            .collect();
        assert_eq!(kept, ["in no backup"]);
    }

    /// A backup may be kept read-only, or have come from a machine where others could read it.
    #[test]
    fn the_restored_database_is_the_hives_alone_whatever_the_mode_of_the_backup() {
        for mode in [0o400, 0o644] {
            let dir = tempfile::tempdir().unwrap();
            let (db, backup) = (dir.path().join("hive.db"), dir.path().join("kept.db"));
            put(&mut Store::open(&backup).unwrap(), "the good day");
            fs::set_permissions(&backup, fs::Permissions::from_mode(mode)).unwrap();
            restore(&db, &backup, &dir.path().join("hive.sock"), NOW).unwrap();
            put(&mut Store::open(&db).unwrap(), "after the restore");
            assert_eq!(
                fs::metadata(&db).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    /// Two at once chose the same name for the old database, and the second moved what the first
    /// had put in place over it.
    #[test]
    fn a_restore_is_refused_while_another_one_runs() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("hive.sock");
        let (db, backup) = (dir.path().join("hive.db"), dir.path().join("kept.db"));
        put(&mut Store::open(&backup).unwrap(), "the good day");
        put(&mut Store::open(&db).unwrap(), "in no backup");

        let other = keep_others_out(&db).unwrap();
        let said = restore(&db, &backup, &socket, NOW).unwrap_err();
        assert!(said.contains("another restore"), "{said}");
        drop(other);
        restore(&db, &backup, &socket, NOW).unwrap();
    }

    /// `cp` of the database and its log while the hive ran: the newest notes are in the log.
    #[test]
    fn a_backup_with_changes_still_in_its_log_is_not_restored_without_them() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("hive.sock");
        let live = dir.path().join("live.db");
        let copy = dir.path().join("copy.db");
        put(&mut Store::open(&live).unwrap(), "in the file already");
        let mut hive = Store::open(&live).unwrap();
        put(&mut hive, "written a moment before the copy");
        for ext in ["", "-wal"] {
            fs::copy(with_suffix(&live, ext), with_suffix(&copy, ext)).unwrap();
        }
        let db = dir.path().join("hive.db");
        put(&mut Store::open(&db).unwrap(), "what is there now");

        let link = dir.path().join("newest.db");
        std::os::unix::fs::symlink(&copy, &link).unwrap();
        for from in [&copy, &link] {
            let said = restore(&db, from, &socket, NOW).unwrap_err();
            assert!(said.contains("copy.db-wal"), "{said}");
            assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);
        }
    }

    /// The SQLite file inside a compressed backup.
    fn unpacked(backup: &Path) -> Vec<u8> {
        zstd::decode_all(fs::File::open(backup).unwrap()).unwrap()
    }

    #[test]
    fn a_dated_backup_is_compressed_and_restores() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let socket = dir.path().join("hive.sock");
        let backups = dir.path().join("backup");
        let mut s = Store::open(&db).unwrap();
        let good = put(&mut s, "the good day");
        drop(s);

        let said = backup_dated(&db, &backups, 3, NOW).unwrap();
        let name = dated_name(NOW);
        assert!(name.ends_with(".db.zst"), "{name}");
        assert!(
            said.contains(&name) && said.contains("1 memories"),
            "{said}"
        );
        let backup = backups.join(&name);
        // A zstd frame, holding a database that passes the integrity check.
        let bytes = fs::read(&backup).unwrap();
        assert_eq!(bytes[..4], ZSTD_MAGIC);
        let inside = dir.path().join("inside.db");
        fs::write(&inside, unpacked(&backup)).unwrap();
        let report = inspect_file(&inside).unwrap();
        assert!(report.integrity.is_ok());
        assert_eq!(report.memories, 1);
        // Only the compressed copy is left: no uncompressed or partial file beside it.
        let names: Vec<String> = fs::read_dir(&backups)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec![name.clone()]);

        // A bad day, then the restore from the compressed backup.
        let mut s = Store::open(&db).unwrap();
        s.purge(&[good]).unwrap();
        drop(s);
        let said = restore(&db, &backup, &socket, NOW + 60).unwrap();
        assert!(
            said.contains("restored") && said.contains("1 memories"),
            "{said}"
        );
        let s = Store::open(&db).unwrap();
        assert_eq!(s.get(good).unwrap().unwrap().text, "the good day");
        // The decompressed temporary file is gone.
        let left: Vec<String> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.contains("restore-partial"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }

    #[test]
    fn old_plain_backups_still_count_and_restore() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let socket = dir.path().join("hive.sock");
        let backups = dir.path().join("backup");
        let mut s = Store::open(&db).unwrap();
        let good = put(&mut s, "the good day");
        drop(s);

        // A backup made by an earlier build: plain SQLite, named "hive-…Z.db".
        let plain_name = dated_name(NOW).trim_end_matches(".zst").to_string();
        assert!(plain_name.ends_with("Z.db"), "{plain_name}");
        let plain = backups.join(&plain_name);
        backup_to_file(&db, &plain).unwrap();
        assert!(is_dated(&plain_name));

        // It still restores.
        let mut s = Store::open(&db).unwrap();
        s.purge(&[good]).unwrap();
        drop(s);
        let said = restore(&db, &plain, &socket, NOW + 60).unwrap();
        assert!(said.contains("restored"), "{said}");
        assert_eq!(
            Store::open(&db).unwrap().get(good).unwrap().unwrap().text,
            "the good day"
        );

        // And it counts with the compressed ones: the oldest of the three goes.
        backup_dated(&db, &backups, 5, NOW + 86_400).unwrap();
        let said = backup_dated(&db, &backups, 2, NOW + 2 * 86_400).unwrap();
        assert!(said.contains(&format!("removed {plain_name}")), "{said}");
        assert_eq!(
            dated_in(&backups),
            vec![dated_name(NOW + 86_400), dated_name(NOW + 2 * 86_400)]
        );
    }

    #[test]
    fn restore_refuses_a_running_hive_a_missing_file_and_a_corrupt_one() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let mut s = Store::open(&db).unwrap();
        let kept = put(&mut s, "what is there now");
        drop(s);
        let backups = dir.path().join("backup");
        backup_dated(&db, &backups, 5, NOW).unwrap();
        let backup = backups.join(dated_name(NOW));

        let socket = dir.path().join("hive.sock");
        let live = UnixListener::bind(&socket).unwrap();
        let e = restore(&db, &backup, &socket, NOW).unwrap_err();
        assert!(e.contains("running"), "{e}");
        drop(live);

        let e = restore(&db, &backups.join("nope.db"), &socket, NOW).unwrap_err();
        assert!(e.contains("no such backup"), "{e}");

        // Not a database at all.
        let garbage = backups.join("hive-garbage.db");
        fs::write(&garbage, vec![0x5a_u8; 8192]).unwrap();
        assert!(restore(&db, &garbage, &socket, NOW).is_err());

        // A real backup with a page header overwritten in the middle (aligned to SQLite's
        // 4 KiB page size so an odd page count does not land inside empty leaf-page slack).
        let mut bytes = unpacked(&backup);
        let mid = (bytes.len() / 2) & !4095;
        for b in &mut bytes[mid..mid + 512] {
            *b = 0xff;
        }
        let broken = backups.join("hive-broken.db");
        fs::write(&broken, &bytes).unwrap();
        assert!(restore(&db, &broken, &socket, NOW).is_err());
        // The same damaged database, compressed: refused after decompressing it.
        let broken_zst = backups.join("hive-broken.db.zst");
        fs::write(&broken_zst, zstd::encode_all(&bytes[..], 3).unwrap()).unwrap();
        assert!(restore(&db, &broken_zst, &socket, NOW).is_err());
        // A compressed backup whose zstd bytes are damaged.
        let mut zst = fs::read(&backup).unwrap();
        let mid = zst.len() / 2;
        for b in &mut zst[mid..mid + 64] {
            *b ^= 0xff;
        }
        let torn = backups.join("hive-torn.db.zst");
        fs::write(&torn, zst).unwrap();
        let e = restore(&db, &torn, &socket, NOW).unwrap_err();
        assert!(e.contains("hive-torn.db.zst"), "{e}");
        // No decompressed temporary file is left by any refusal.
        assert!(!with_suffix(&db, ".restore-partial").exists());

        // Every refusal left the current database alone.
        let s = Store::open(&db).unwrap();
        assert_eq!(s.get(kept).unwrap().unwrap().text, "what is there now");
    }

    #[test]
    fn restore_replaces_a_database_that_is_damaged_or_from_a_newer_build() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let socket = dir.path().join("hive.sock");
        let backups = dir.path().join("backup");
        let mut s = Store::open(&db).unwrap();
        let good = put(&mut s, "the good day");
        drop(s);
        backup_dated(&db, &backups, 5, NOW).unwrap();
        let backup = backups.join(dated_name(NOW));

        // Damaged beyond opening, with a WAL and shared-memory file still beside it: the
        // usual reason to restore at all.
        fs::write(&db, vec![0x5a_u8; 8192]).unwrap();
        fs::write(with_suffix(&db, "-wal"), b"stale wal").unwrap();
        fs::write(with_suffix(&db, "-shm"), b"stale shm").unwrap();
        let said = restore(&db, &backup, &socket, NOW + 60).unwrap();
        assert!(
            said.contains("restored") && said.contains("could not be opened"),
            "{said}"
        );
        let s = Store::open(&db).unwrap();
        assert_eq!(s.get(good).unwrap().unwrap().text, "the good day");
        drop(s);
        // The damaged file was moved aside, and no partial copy is left. (Its stale WAL is
        // either moved with it or already deleted by SQLite's own failed attempt to open
        // the file; what matters is that it is not beside the restored database, which the
        // successful open above shows.)
        let aside = with_suffix(&db, &format!(".before-restore-{}.db", utc_stamp(NOW + 60)));
        assert_eq!(fs::read(&aside).unwrap(), vec![0x5a_u8; 8192]);
        assert!(!with_suffix(&db, ".restore-partial").exists());

        // Written by a newer build: this build cannot open it as a hive, and restores over it.
        let mut raw = fs::read(&db).unwrap();
        raw[60..64].copy_from_slice(&9_999_u32.to_be_bytes());
        for ext in ["-wal", "-shm"] {
            let _ = fs::remove_file(with_suffix(&db, ext));
        }
        fs::write(&db, raw).unwrap();
        assert!(Store::open(&db).is_err());
        let said = restore(&db, &backup, &socket, NOW + 120).unwrap();
        assert!(said.contains("restored"), "{said}");
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);
    }

    #[test]
    fn restore_never_leaves_a_stale_wal_beside_the_restored_database() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        let socket = dir.path().join("hive.sock");
        let backups = dir.path().join("backup");
        let mut s = Store::open(&db).unwrap();
        let good = put(&mut s, "the good day");
        drop(s);
        backup_dated(&db, &backups, 5, NOW).unwrap();
        let backup = backups.join(dated_name(NOW));

        // The database was deleted but its WAL was left behind.
        fs::remove_file(&db).unwrap();
        fs::write(with_suffix(&db, "-wal"), b"orphaned wal").unwrap();
        let said = restore(&db, &backup, &socket, NOW + 60).unwrap();
        assert!(said.contains("leftover"), "{said}");
        let orphan = with_suffix(&db, &format!("-wal.orphan-{}", utc_stamp(NOW + 60)));
        assert_eq!(fs::read(orphan).unwrap(), b"orphaned wal");
        let s = Store::open(&db).unwrap();
        assert_eq!(s.get(good).unwrap().unwrap().text, "the good day");
    }

    /// A hive started after that would begin an empty database.
    #[test]
    fn a_restore_that_fails_at_its_last_step_puts_the_old_database_back() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        put(&mut Store::open(&db).unwrap(), "kept through it all");
        let never_made = dir.path().join("never-made.db");
        let socket = dir.path().join("hive.sock");
        let said = put_in_place(&db, &never_made, &socket, NOW).unwrap_err();
        assert!(said.contains("never-made.db -> "), "{said}");
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);

        // One that SQLite cannot open goes back with the log it could not fold in.
        let log = with_suffix(&db, "-wal");
        fs::write(&log, "its log").unwrap();
        fs::set_permissions(&db, fs::Permissions::from_mode(0o000)).unwrap();
        put_in_place(&db, &never_made, &socket, NOW + 1).unwrap_err();
        assert!(db.exists());
        assert_eq!(fs::read_to_string(&log).unwrap(), "its log");
        let left = fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(left, 2, "and nothing else is there");
    }

    /// It may well be there, and would be gone: only what is there is moved aside.
    #[test]
    fn a_database_that_cannot_be_looked_at_is_not_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let backup = dir.path().join("backup.db");
        put(&mut Store::open(&backup).unwrap(), "the good day");
        let db = dir.path().join("hive.db");
        // A link that leads round in a circle: an error for everyone, but no missing file.
        std::os::unix::fs::symlink(&db, &db).unwrap();
        let said = restore(&db, &backup, &dir.path().join("hive.sock"), NOW);
        assert!(said.is_err(), "{said:?}");
        assert!(db.is_symlink());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    /// It would go on writing to the database moved aside, and the next one know nothing of it.
    #[test]
    fn a_hive_started_while_the_backup_was_unpacked_keeps_its_database() {
        let dir = tempfile::tempdir().unwrap();
        let (db, unpacked) = (dir.path().join("hive.db"), dir.path().join("unpacked"));
        put(&mut Store::open(&db).unwrap(), "what the hive serves");
        drop(Store::open(&unpacked).unwrap());
        let socket = dir.path().join("hive.sock");
        let _live = UnixListener::bind(&socket).unwrap();
        let said = put_in_place(&db, &unpacked, &socket, NOW).unwrap_err();
        assert!(said.contains("running"), "{said}");
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);
    }

    /// Restoring an older schema backup beside an existing `.before-v5` file migrates the
    /// staged copy first and succeeds without stranding the hive.
    #[test]
    fn restoring_an_older_backup_beside_a_prior_migration_copy_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        put(&mut Store::open(&db).unwrap(), "what is there now");
        let older = dir.path().join("older.db");
        backup_to_file(&db, &older).unwrap();
        let mut raw = fs::read(&older).unwrap();
        raw[60..64].copy_from_slice(&3_u32.to_be_bytes());
        fs::write(&older, raw).unwrap();
        // A prior migration left a `.before-v5` file (or even an unopenable directory) beside `db`.
        fs::create_dir(with_suffix(&db, ".before-v5")).unwrap();
        let said = restore(&db, &older, &dir.path().join("hive.sock"), NOW).unwrap();
        assert!(said.contains("restored"), "{said}");
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);
    }

    /// If staged migration of an older backup fails, the live database and unrelated files
    /// beside it are left completely untouched.
    #[test]
    fn a_staged_migration_failure_leaves_the_live_database_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        put(&mut Store::open(&db).unwrap(), "what is there now");
        // An unrelated keep file beside `db` must never be deleted by restore cleanup.
        let keep = with_suffix(&db, ".restore-partial.before-v5.keep");
        fs::write(&keep, b"preserve me").unwrap();
        let older = dir.path().join("older.db");
        backup_to_file(&db, &older).unwrap();
        let mut raw = fs::read(&older).unwrap();
        raw[60..64].copy_from_slice(&3_u32.to_be_bytes());
        fs::write(&older, raw).unwrap();
        // Force staged migration failure via a directory blocking `.before-v5` inside staging.
        let stage_dir = create_stage_dir(&db, NOW).unwrap();
        let staged = stage_dir.join("staged.db");
        fs::copy(&older, &staged).unwrap();
        fs::create_dir(with_suffix(&staged, ".before-v5")).unwrap();
        let said = stage_migrate_and_fold(&staged, &older).unwrap_err();
        assert!(said.contains("current database untouched"), "{said}");
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);
        assert_eq!(fs::read(&keep).unwrap(), b"preserve me");
        fs::remove_dir_all(&stage_dir).unwrap();
    }

    #[test]
    fn restoring_directly_from_a_leftover_restore_partial_or_symlink_keeps_source_and_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        put(&mut Store::open(&db).unwrap(), "current note");
        let backup_src = dir.path().join("source.db");
        put(&mut Store::open(&backup_src).unwrap(), "recovered note");
        let partial_src = with_suffix(&db, ".restore-partial");
        let keep = with_suffix(&db, ".restore-partial.before-v5.keep");
        fs::write(&keep, b"keep").unwrap();
        let raw_backup = dir.path().join("raw.db");
        backup_to_file(&backup_src, &raw_backup).unwrap();
        std::os::unix::fs::symlink(&raw_backup, &partial_src).unwrap();

        let said = restore(&db, &partial_src, &dir.path().join("hive.sock"), NOW).unwrap();
        assert!(said.contains("restored"), "{said}");
        assert!(
            partial_src.is_symlink(),
            "source symlink must remain intact"
        );
        assert_eq!(fs::read(&keep).unwrap(), b"keep");
        assert_eq!(Store::open(&db).unwrap().memory_count().unwrap(), 1);
    }

    #[test]
    fn incomplete_staged_wal_fold_refuses_restore_before_swapping() {
        let dir = tempfile::tempdir().unwrap();
        let partial = dir.path().join("hive.db.restore-partial");
        put(&mut Store::open(&partial).unwrap(), "staged note");
        let err = stage_migrate_and_fold_with(&partial, &partial, |_| Ok(false)).unwrap_err();
        assert!(err.contains("held it busy"), "{err}");
    }

    #[test]
    fn restore_refuses_a_file_from_a_newer_build() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("hive.db");
        drop(Store::open(&db).unwrap());
        let newer = dir.path().join("newer.db");
        backup_to_file(&db, &newer).unwrap();
        // Stamp a version no build has.
        let raw = fs::read(&newer).unwrap();
        let mut stamped = raw.clone();
        // user_version is the big-endian u32 at byte 60 of the SQLite header.
        stamped[60..64].copy_from_slice(&9_999_u32.to_be_bytes());
        fs::write(&newer, stamped).unwrap();
        let e = restore(&db, &newer, &dir.path().join("hive.sock"), NOW).unwrap_err();
        assert!(e.contains("schema version 9999"), "{e}");
    }
}
