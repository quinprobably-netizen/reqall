//! `reqall hive purge`: removes memories for good, offline, for a secret that was stored by
//! mistake. `forget` only hides a memory; its text stays in the row, the write log, the
//! full-text index and the file's free pages.

use std::collections::HashSet;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};

use reqall_core::sessions::session_machines;
use reqall_core::transcript::Harness;
use reqall_core::{MAX_SESSIONS_PAGE, SessionKey, Store};

use crate::vault::{MAX_NAME_CHARS, Vault};

/// Said after every purge that removed something.
pub const BACKUP_REMINDER: &str =
    "Backups made before now still hold the text: delete or replace them.";

/// Said after a purge that removed a vault file.
pub const VAULT_REMINDER: &str = "The session's whole transcript was removed from the vault and will not be stored again. Remove it from any other copy of the vault too, and from the machine it was recorded on.";

/// Why a purge of a session with a vault file was refused without `--vault`.
const NEEDS_VAULT: &str = "this session has a vault file: pass --vault <dir> for every copy";

/// Where the hive listens by default: `$XDG_RUNTIME_DIR/reqall/hive.sock`
/// (`/run/user/<uid>/…` without it), as `reqall proxy` assumes.
pub fn default_socket() -> PathBuf {
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(format!("/run/user/{}", rustix::process::getuid().as_raw()))
        });
    runtime.join("reqall").join("hive.sock")
}

/// Refuses while a hive answers on `socket`: it holds the database open.
pub(crate) fn refuse_while_running(socket: &Path, then: &str) -> Result<(), String> {
    match UnixStream::connect(socket) {
        Ok(_) => Err(format!(
            "the hive is running (it answers on {}); stop it first, then {then}",
            socket.display()
        )),
        Err(_) => Ok(()),
    }
}

/// Purges `ids` from the database at `db` and says what it did. Refuses while a hive answers
/// on `socket` (it would hold the database open and could write in between), and when `db` is
/// not an existing file. The store's exclusive lock keeps any other writer out meanwhile.
pub fn purge(db: &Path, socket: &Path, ids: &[i64]) -> Result<String, String> {
    refuse_while_running(socket, "purge")?;
    if !db.is_file() {
        return Err(format!("{}: no such database", db.display()));
    }
    let mut store = Store::open(db).map_err(|e| format!("{}: {e}", db.display()))?;
    let done = store
        .purge(ids)
        .map_err(|e| format!("{}: {e}", db.display()))?;
    let mut lines: Vec<String> = done
        .removed
        .iter()
        .map(|id| format!("purged #{id}"))
        .collect();
    lines.extend(done.missing.iter().map(|id| format!("no memory #{id}")));
    if !done.removed.is_empty() {
        lines.push(BACKUP_REMINDER.to_owned());
    }
    Ok(lines.join("\n"))
}

/// Purges archived session turns for good: all of session `session_id` (in `harness`, when
/// given), or only its turn `turn`. For a secret that reached a transcript and was indexed.
/// The quotes that name the session go with it. Offline only, like [`purge`].
///
/// With or without `turn`, the session's whole vault file is removed from every directory in
/// `vaults` (a copy that does not hold it is not an error), with any other file made for it
/// that no row names; its rows are marked purged, and
/// the purge is recorded against (harness, session id) at `now` (in `harness`, or in every
/// harness when it is None), whether or not the hive has a row or turns for it: the hive never
/// stores it in the vault or indexes it again. When the session has a vault file and `vaults`
/// is empty, or a vault directory cannot be opened, nothing is changed.
///
/// A row purged before keeps its file's path, so purging the session again with `--vault`
/// removes a file left in a copy of the vault (the desktop's, pulled before the purge). Such
/// a row needs no `--vault`.
pub fn purge_session(
    db: &Path,
    socket: &Path,
    harness: Option<&str>,
    session_id: &str,
    turn: Option<i64>,
    vaults: &[PathBuf],
    now: i64,
) -> Result<String, String> {
    refuse_while_running(socket, "purge")?;
    if !db.is_file() {
        return Err(format!("{}: no such database", db.display()));
    }
    let failed = |e: reqall_core::Error| format!("{}: {e}", db.display());
    let mut store = Store::open(db).map_err(failed)?;

    // The rows to mark purged and their vault files, found before anything changes.
    let harnesses: Vec<&str> = match harness {
        Some(h) => vec![h],
        None => Harness::ALL.iter().map(|h| h.name()).collect(),
    };
    let mut keys = Vec::new();
    let mut files = Vec::new();
    // Files of rows purged before: removed from the given directories where still there.
    let mut leftovers = Vec::new();
    for h in &harnesses {
        let key = SessionKey {
            harness: h.to_string(),
            session_id: session_id.to_string(),
        };
        let machines = session_machines(&store, &key).map_err(failed)?;
        // Turns can be archived under a name this version does not know. Any other is misspelt,
        // and to say that the session is purged would be false.
        if machines.is_empty() && Harness::from_name(h).is_none() {
            return Err(format!(
                "{h:?} is not a harness ({}), and nothing of session {session_id} is stored \
                 under it: nothing was purged",
                Harness::names()
            ));
        }
        for machine in machines {
            if let Some(row) = store.session(&key, &machine).map_err(failed)? {
                if row.purged {
                    leftovers.extend(row.vault_path);
                } else {
                    files.extend(row.vault_path);
                }
            }
        }
        keys.push(key);
    }
    if !files.is_empty() && vaults.is_empty() {
        return Err(NEEDS_VAULT.to_string());
    }
    // Opened as they are: a copy's spool and everything else in it is left be.
    let mut copies = Vec::new();
    // This session's files that no row names: a restored database numbers a session sent again
    // anew, and a crash can leave a half-made file. They hold the text too.
    let mut strays = Vec::new();
    for dir in vaults {
        let vault = Vault::existing(dir).map_err(|e| format!("the vault: {e}"))?;
        let dir = dir.display().to_string();
        for h in &harnesses {
            let found = vault.files_of(h, session_id);
            for (rel, whole) in found.map_err(|e| format!("{dir}: {e}"))? {
                if !files.contains(&rel) && !leftovers.contains(&rel) {
                    strays.push((copies.len(), rel, whole));
                }
            }
        }
        copies.push((dir, vault));
    }
    if !strays.is_empty() {
        let others = files_of_others(&store, &harnesses, session_id).map_err(failed)?;
        strays.retain(|(_, _, whole)| !others.contains(whole));
    }

    // Before the turns: what is deleted after them is not cleaned from the file.
    for key in &keys {
        store.drop_quotes_of_session(key).map_err(failed)?;
    }
    let removed = store
        .purge_session_turns(harness, session_id, turn)
        .map_err(failed)?;
    let mut lines = Vec::new();
    if removed == 0 {
        lines.push(format!("no archived turns match session {session_id}"));
    } else {
        lines.push(format!(
            "purged {removed} archived turn(s) of session {session_id}\n{BACKUP_REMINDER}\n\
             The transcript file itself still holds the text: remove the secret from it too."
        ));
    }
    // Files first, rows after: a purge stopped in between still finds the files next time.
    let mut all_removed = true;
    for rel in &files {
        let mut held = Vec::new();
        for (dir, vault) in &copies {
            if vault.remove(rel).map_err(|e| format!("{dir}: {e}"))? {
                held.push(dir.as_str());
            } else {
                lines.push(format!("{rel}: not in {dir}"));
            }
        }
        if held.is_empty() {
            all_removed = false;
            lines.push(format!(
                "none of the given vault directories held {rel}: the session is marked purged \
                 and will not be stored again, but the file was not removed; find {rel} in \
                 every copy of the vault and remove it by hand"
            ));
        } else {
            lines.push(format!("removed {rel} from {}", held.join(", ")));
        }
    }
    for rel in &leftovers {
        let mut held = Vec::new();
        for (dir, vault) in &copies {
            if vault.remove(rel).map_err(|e| format!("{dir}: {e}"))? {
                held.push(dir.as_str());
            } else {
                lines.push(format!("{rel}: not in {dir}"));
            }
        }
        if !held.is_empty() {
            lines.push(format!(
                "removed {rel}, left from an earlier purge, from {}",
                held.join(", ")
            ));
        }
    }
    let mut found_strays = false;
    for (copy, rel, _) in &strays {
        let (dir, vault) = &copies[*copy];
        if session_id.chars().count() > MAX_NAME_CHARS {
            lines.push(format!(
                "{rel} in {dir} is named by no row and may be this session's or another's with \
                 the same first {MAX_NAME_CHARS} characters: look at it, and remove it by hand"
            ));
        } else if vault.remove(rel).map_err(|e| format!("{dir}: {e}"))? {
            found_strays = true;
            lines.push(format!("removed {rel}, named by no row, from {dir}"));
        }
    }
    for key in &keys {
        store.mark_session_purged(key, None).map_err(failed)?;
        store.record_session_purge(key, now).map_err(failed)?;
    }
    lines.push(format!(
        "session {session_id} ({}) is marked purged: it will never be stored in the vault or \
         indexed again",
        harnesses.join(", ")
    ));
    // Only once every file was found and removed in some given directory.
    if (!files.is_empty() || found_strays) && all_removed {
        lines.push(VAULT_REMINDER.to_string());
    }
    Ok(lines.join("\n"))
}

/// The vault files that the rows of every other session name.
fn files_of_others(
    store: &Store,
    harnesses: &[&str],
    session_id: &str,
) -> reqall_core::Result<HashSet<String>> {
    let mut named = HashSet::new();
    let mut after_id = 0;
    loop {
        let page = store.sessions_page(None, after_id, MAX_SESSIONS_PAGE)?;
        let Some(last) = page.last() else {
            return Ok(named);
        };
        after_id = last.id;
        named.extend(
            page.into_iter()
                .filter(|r| r.session_id != session_id || !harnesses.contains(&&*r.harness))
                .filter_map(|r| r.vault_path),
        );
    }
}

/// Drops archived session turns older than `days` days. Works while the hive serves.
pub fn prune_sessions(db: &Path, days: u32, now: i64) -> Result<String, String> {
    if !db.is_file() {
        return Err(format!("{}: no such database", db.display()));
    }
    let mut store = Store::open(db).map_err(|e| format!("{}: {e}", db.display()))?;
    let cutoff = now - i64::from(days) * 86_400;
    let removed = store
        .prune_session_turns(cutoff)
        .map_err(|e| format!("{}: {e}", db.display()))?;
    let left = store
        .session_turn_count()
        .map_err(|e| format!("{}: {e}", db.display()))?;
    Ok(format!(
        "dropped {removed} archived turn(s) older than {days} days; {left} kept"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqall_core::{Author, Kind, NewMemory, Principal, SessionRow, Trust};
    use std::os::unix::net::UnixListener;

    const NOW: i64 = 1_796_000_050;

    fn seeded(dir: &Path) -> (PathBuf, i64, i64) {
        let db = dir.join("hive.db");
        let mut s = Store::open(&db).unwrap();
        let by = Author {
            principal: Principal::owner(),
            machine: "notebook".into(),
            session: None,
        };
        let mut put = |text: &str| {
            let m = NewMemory {
                text: text.into(),
                kind: Kind::Fact,
                tags: vec![],
                scope: None,
                source: "conversation".into(),
                supersedes: None,
                private: false,
            };
            s.insert(&m, &by, Trust::Owner, None, 1_796_000_000)
                .unwrap()
        };
        (
            db.clone(),
            put("the nas login is xyzzyplugh42"),
            put("Tor is off by default"),
        )
    }

    #[test]
    fn refuses_while_the_hive_answers_on_its_socket() {
        let dir = tempfile::tempdir().unwrap();
        let (db, leaked, _) = seeded(dir.path());
        let socket = dir.path().join("hive.sock");
        let _live = UnixListener::bind(&socket).unwrap();
        let e = purge(&db, &socket, &[leaked]).unwrap_err();
        assert!(e.contains("running") && e.contains("hive.sock"), "{e}");
        assert!(Store::open(&db).unwrap().get(leaked).unwrap().is_some());
    }

    #[test]
    fn purges_offline_and_reminds_about_backups() {
        let dir = tempfile::tempdir().unwrap();
        let (db, leaked, kept) = seeded(dir.path());
        // A socket file left behind by a hive that is gone does not count as running.
        let socket = dir.path().join("hive.sock");
        drop(UnixListener::bind(&socket).unwrap());
        let said = purge(&db, &socket, &[leaked, 77]).unwrap();
        assert!(said.contains(&format!("purged #{leaked}")), "{said}");
        assert!(said.contains("no memory #77"), "{said}");
        assert!(said.contains(BACKUP_REMINDER), "{said}");
        let s = Store::open(&db).unwrap();
        assert_eq!(s.get(leaked).unwrap(), None);
        assert!(s.get(kept).unwrap().is_some());
    }

    fn turns(db: &Path) {
        let mut s = Store::open(db).unwrap();
        let turn = |session: &str, idx: i64, text: &str, ts: i64| reqall_core::NewSessionTurn {
            harness: "claude".into(),
            session_id: session.into(),
            machine: "ignored".into(),
            turn_index: idx,
            role: "USER".into(),
            text: text.into(),
            ts,
            dated: true,
        };
        let batch = vec![
            turn(
                "leaky",
                0,
                "the vault phrase is plugh-xyzzy-42",
                1_796_000_000,
            ),
            turn("leaky", 1, "noted", 1_796_000_000),
            turn("fine", 0, "ordinary old talk about harbor", 1_700_000_000),
            turn("fine", 1, "ordinary new talk about harbor", 1_796_000_000),
        ];
        reqall_core::index_turns(&mut s, &batch, "station").unwrap();
    }

    fn found(db: &Path, text: &str) -> usize {
        let s = Store::open(db).unwrap();
        reqall_core::search_sessions(
            &s,
            &reqall_core::SessionSearchQuery::new(text),
            1_796_000_100,
        )
        .unwrap()
        .len()
    }

    #[test]
    fn a_session_turn_is_purged_from_the_archive_and_its_index() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let socket = dir.path().join("hive.sock");
        assert_eq!(found(&db, "plugh"), 1);

        let live = UnixListener::bind(&socket).unwrap();
        assert!(
            purge_session(&db, &socket, None, "leaky", Some(0), &[], NOW)
                .unwrap_err()
                .contains("running")
        );
        drop(live);

        // The wrong harness matches nothing.
        let said = purge_session(&db, &socket, Some("codex"), "leaky", None, &[], NOW).unwrap();
        assert!(said.contains("no archived turns"), "{said}");

        let said = purge_session(&db, &socket, Some("claude"), "leaky", Some(0), &[], NOW).unwrap();
        assert!(said.contains("purged 1 archived turn"), "{said}");
        assert!(
            said.contains(BACKUP_REMINDER) && said.contains("transcript file"),
            "{said}"
        );
        assert_eq!(found(&db, "plugh"), 0);
        assert_eq!(found(&db, "noted"), 1, "the session's other turn is kept");
        // The text is gone from the file, not just from the index.
        let raw = std::fs::read(&db).unwrap();
        assert!(!raw.windows(11).any(|w| w == b"plugh-xyzzy"));
        // The next pass over the transcripts does not bring it back, and the answer does not say that it will.
        turns(&db);
        assert_eq!(found(&db, "plugh"), 0);
        assert!(!said.contains("will be indexed again"), "{said}");

        let said = purge_session(&db, &socket, None, "leaky", None, &[], NOW).unwrap();
        assert!(said.contains("purged 1 archived turn"), "{said}");
        assert_eq!(found(&db, "harbor"), 2, "other sessions are untouched");
    }

    fn leaky_key() -> SessionKey {
        SessionKey {
            harness: "claude".into(),
            session_id: "leaky".into(),
        }
    }

    /// Records an upload of session "leaky" from `machine` and puts a file for it in each of
    /// `vaults`. Answers its vault_path.
    fn uploaded(db: &Path, machine: &str, vaults: &[&Path]) -> String {
        uploaded_as(db, &leaky_key(), machine, vaults)
    }

    fn uploaded_as(db: &Path, key: &SessionKey, machine: &str, vaults: &[&Path]) -> String {
        let mut s = Store::open(db).unwrap();
        let row = s.session_or_new(key, machine).unwrap();
        let rel = Vault::rel_path(row.id, &key.harness, machine, &key.session_id);
        let raw = b"the vault phrase is plugh-xyzzy-42\n";
        let zst = zstd::encode_all(&raw[..], 3).unwrap();
        s.set_session_vault(
            row.id,
            &reqall_core::VaultFacts {
                vault_path: &rel,
                raw_len: raw.len() as u64,
                zst_len: zst.len() as u64,
                sha256: &crate::vault::sha256_hex(raw),
                uploaded: 1_796_000_000,
                project: None,
                parent: None,
                first_ts: None,
                last_ts: None,
                turns: 2,
                from_zero: true,
            },
        )
        .unwrap();
        for v in vaults {
            let path = v.join(&rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &zst).unwrap();
        }
        rel
    }

    fn row(db: &Path, machine: &str) -> SessionRow {
        Store::open(db)
            .unwrap()
            .session(&leaky_key(), machine)
            .unwrap()
            .unwrap()
    }

    #[test]
    fn purging_a_session_removes_its_vault_file_in_every_copy_and_marks_it() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let (main, copy) = (dir.path().join("vault"), dir.path().join("copy"));
        std::fs::create_dir(&main).unwrap();
        std::fs::create_dir(&copy).unwrap();
        // A third copy a day behind does not hold the file yet; that is not an error.
        let behind = dir.path().join("behind");
        std::fs::create_dir(&behind).unwrap();
        let rel = uploaded(&db, "station", &[&main, &copy]);
        // The copies' spools are not touched by an offline purge.
        std::fs::create_dir(main.join(".spool")).unwrap();
        std::fs::write(main.join(".spool/upload"), b"half").unwrap();
        let socket = dir.path().join("hive.sock");

        // Only turn 0 is named, but the whole file goes: it is the original bytes or nothing.
        let vaults = [main.clone(), copy.clone(), behind.clone()];
        let said = purge_session(&db, &socket, None, "leaky", Some(0), &vaults, NOW).unwrap();
        assert!(said.contains("purged 1 archived turn"), "{said}");
        assert!(said.ends_with(VAULT_REMINDER), "{said}");
        assert!(
            said.contains(&format!("removed {rel} from {}", main.display()))
                && said.contains(&copy.display().to_string())
                && said.contains(&format!("{rel}: not in {}", behind.display())),
            "{said}"
        );
        assert!(!main.join(&rel).exists());
        assert!(!copy.join(&rel).exists());
        assert!(main.join(".spool/upload").exists());
        let row = row(&db, "station");
        assert!(row.purged);
        assert_eq!(
            (row.vault_path.as_deref(), row.sha256, row.raw_len),
            (Some(rel.as_str()), None, 0)
        );
        assert_eq!(found(&db, "noted"), 1, "the other turn is kept");
    }

    /// A restored database gives a session sent again a new row number, and the file under the
    /// old one stays; a crash can leave a half-made file beside one. They hold the text too.
    #[test]
    fn purging_a_session_removes_its_files_that_no_row_names() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        let vault = dir.path().join("vault");
        std::fs::create_dir(&vault).unwrap();
        let named = uploaded(&db, "station", &[&vault]);
        // Another session whose id makes the same name, and its row says which file is its own.
        let twin = SessionKey {
            harness: "claude".into(),
            session_id: "lea/ky".into(),
        };
        let twins = uploaded_as(&db, &twin, "station", &[&vault]);
        let put = |rel: &str| {
            let path = vault.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"the vault phrase is plugh-xyzzy-42").unwrap();
        };
        let strays = [
            "claude/station/907-leaky.jsonl.zst",
            "claude/station/.907-leaky.jsonl.zst.replace",
            "claude/acer/12-leaky.jsonl.zst",
        ];
        let others = [
            "claude/station/8-not-leaky.jsonl.zst",
            "claude/station/9-leaky-2.jsonl.zst",
            "codex/station/907-leaky.jsonl.zst",
        ];
        for rel in strays.iter().chain(&others) {
            put(rel);
        }
        let socket = dir.path().join("hive.sock");
        let purge = |id: &str| {
            let vaults = std::slice::from_ref(&vault);
            purge_session(&db, &socket, Some("claude"), id, None, vaults, NOW).unwrap()
        };
        let said = purge("leaky");
        assert!(!vault.join(&named).exists());
        for rel in strays {
            assert!(!vault.join(rel).exists(), "{rel}: {said}");
            let line = format!("removed {rel}, named by no row, from {}", vault.display());
            assert!(said.contains(&line), "{said}");
        }
        for rel in others {
            assert!(vault.join(rel).exists(), "{rel}: {said}");
        }
        assert!(said.ends_with(VAULT_REMINDER), "{said}");

        purge("lea_ky");
        assert!(vault.join(&twins).exists(), "it is lea/ky's");
        // Nor does it need a row to go by.
        put("claude/station/40-gone.jsonl.zst");
        let said = purge("gone");
        assert!(!vault.join("claude/station/40-gone.jsonl.zst").exists());
        assert!(said.ends_with(VAULT_REMINDER), "{said}");
        // A name that was cut short proves nothing: that file is pointed out, not removed.
        let cut = format!("claude/station/41-{}.jsonl.zst", "x".repeat(MAX_NAME_CHARS));
        put(&cut);
        let said = purge(&"x".repeat(MAX_NAME_CHARS + 1));
        assert!(vault.join(&cut).exists());
        assert!(
            said.contains(&format!("{cut} in {} is named by no row", vault.display())),
            "{said}"
        );
    }

    /// A folder that cannot be looked at may hold the text: it is not the same as no folder.
    #[test]
    fn a_purge_that_cannot_look_for_files_says_so_and_purges_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let vault = dir.path().join("vault");
        let file = vault.join("claude/acer/12-leaky.jsonl.zst");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"the vault phrase is plugh-xyzzy-42").unwrap();
        let mode = |mode| {
            let to = std::fs::Permissions::from_mode(mode);
            std::fs::set_permissions(vault.join("claude"), to).unwrap();
        };
        let socket = dir.path().join("hive.sock");
        let purge = || {
            let vaults = std::slice::from_ref(&vault);
            purge_session(&db, &socket, Some("claude"), "leaky", None, vaults, NOW)
        };
        // Its names can be read, but not what they are.
        mode(0o600);
        let refused = purge();
        mode(0o700);
        let refused = refused.unwrap_err();
        assert!(
            refused.contains("claude/acer: Permission denied"),
            "{refused}"
        );
        assert_eq!(found(&db, "plugh"), 1, "nothing is purged yet");

        let said = purge().unwrap();
        assert!(!file.exists(), "{said}");
        assert_eq!(found(&db, "plugh"), 0, "{said}");
    }

    #[test]
    fn a_purge_where_no_vault_directory_held_the_file_says_so_and_names_it() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let (wrong, stale) = (dir.path().join("wrong"), dir.path().join("stale"));
        std::fs::create_dir(&wrong).unwrap();
        std::fs::create_dir(&stale).unwrap();
        // The file is only in a directory that was not given.
        let real = dir.path().join("vault");
        std::fs::create_dir(&real).unwrap();
        let rel = uploaded(&db, "station", &[&real]);
        let socket = dir.path().join("hive.sock");

        let said = purge_session(
            &db,
            &socket,
            None,
            "leaky",
            None,
            &[wrong.clone(), stale.clone()],
            NOW,
        )
        .unwrap();
        assert!(
            said.contains(&format!("{rel}: not in {}", wrong.display()))
                && said.contains(&format!("{rel}: not in {}", stale.display())),
            "{said}"
        );
        assert!(
            said.contains(&format!("none of the given vault directories held {rel}")),
            "{said}"
        );
        assert!(!said.contains(VAULT_REMINDER), "{said}");
        assert!(!said.contains(&format!("removed {rel} from")), "{said}");
        assert!(
            real.join(&rel).exists(),
            "only given directories are touched"
        );
        // Still marked, so an upload cannot store the session again.
        assert!(row(&db, "station").purged);
    }

    #[test]
    fn a_purge_without_the_vault_is_refused_when_there_is_a_vault_file() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let main = dir.path().join("vault");
        std::fs::create_dir(&main).unwrap();
        let rel = uploaded(&db, "station", &[&main]);
        let before = row(&db, "station");
        let socket = dir.path().join("hive.sock");

        let e = purge_session(&db, &socket, Some("claude"), "leaky", None, &[], NOW).unwrap_err();
        assert_eq!(
            e,
            "this session has a vault file: pass --vault <dir> for every copy"
        );
        assert_eq!(found(&db, "plugh"), 1, "the turns are still there");
        assert_eq!(found(&db, "noted"), 1);
        assert_eq!(row(&db, "station"), before);
        assert!(main.join(&rel).exists());

        // A vault directory that is not there fails before anything changes too.
        let gone = dir.path().join("gone");
        assert!(
            purge_session(
                &db,
                &socket,
                None,
                "leaky",
                None,
                std::slice::from_ref(&gone),
                NOW
            )
            .is_err()
        );
        assert!(!gone.exists());
        assert_eq!(found(&db, "plugh"), 1);
        assert_eq!(row(&db, "station"), before);
    }

    #[test]
    fn a_session_with_no_vault_file_purges_as_before() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let socket = dir.path().join("hive.sock");
        // Turns but no row at all: no --vault needed, no vault step.
        let said = purge_session(&db, &socket, None, "leaky", Some(0), &[], NOW).unwrap();
        assert!(said.contains("purged 1 archived turn"), "{said}");
        assert!(said.contains(BACKUP_REMINDER), "{said}");
        assert!(!said.contains(VAULT_REMINDER), "{said}");
        assert_eq!(found(&db, "plugh"), 0);

        // A row already purged: no vault step either.
        uploaded(&db, "station", &[]);
        Store::open(&db)
            .unwrap()
            .mark_session_purged(&leaky_key(), None)
            .unwrap();
        let said = purge_session(&db, &socket, Some("claude"), "leaky", None, &[], NOW).unwrap();
        assert!(said.contains("purged 1 archived turn"), "{said}");
        assert!(!said.contains(VAULT_REMINDER), "{said}");
        assert!(row(&db, "station").purged);
    }

    /// Taken as it is, a misspelt name would purge nothing and say that the session is purged.
    #[test]
    fn a_harness_name_that_is_none_is_refused_unless_the_session_is_stored_under_it() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let socket = dir.path().join("hive.sock");
        let purge =
            |harness: &str| purge_session(&db, &socket, Some(harness), "leaky", None, &[], NOW);
        let said = purge("cluade").unwrap_err();
        assert!(said.contains("\"cluade\" is not a harness"), "{said}");
        assert!(said.contains("claude, codex"), "{said}");
        assert_eq!(found(&db, "plugh"), 1);

        // Turns a client of another version archived under a name this one does not know.
        let turn = reqall_core::NewSessionTurn {
            harness: "old-cli".into(),
            session_id: "leaky".into(),
            machine: "station".into(),
            turn_index: 0,
            role: "user".into(),
            text: "the vault phrase was plugh there too".into(),
            ts: NOW,
            dated: true,
        };
        reqall_core::index_turns(&mut Store::open(&db).unwrap(), &[turn], "station").unwrap();
        assert_eq!(found(&db, "plugh"), 2);
        let said = purge("old-cli").unwrap();
        assert!(said.contains("purged 1 archived turn"), "{said}");
        assert_eq!(found(&db, "plugh"), 1);
    }

    #[test]
    fn a_row_whose_upload_never_finished_is_barred_without_the_vault() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        // An upload began (the row exists) but never committed a file.
        Store::open(&db)
            .unwrap()
            .session_or_new(&leaky_key(), "station")
            .unwrap();
        let socket = dir.path().join("hive.sock");
        let said = purge_session(&db, &socket, None, "leaky", Some(0), &[], NOW).unwrap();
        assert!(said.contains("purged 1 archived turn"), "{said}");
        assert!(
            said.contains("will never be stored in the vault or indexed again"),
            "{said}"
        );
        assert!(!said.contains(VAULT_REMINDER), "{said}");
        assert!(row(&db, "station").purged);
    }

    #[test]
    fn a_purge_again_removes_a_file_left_in_a_copy_and_needs_no_vault() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let (main, copy) = (dir.path().join("vault"), dir.path().join("copy"));
        std::fs::create_dir(&main).unwrap();
        std::fs::create_dir(&copy).unwrap();
        let rel = uploaded(&db, "station", &[&main]);
        let socket = dir.path().join("hive.sock");
        purge_session(
            &db,
            &socket,
            None,
            "leaky",
            None,
            std::slice::from_ref(&main),
            NOW,
        )
        .unwrap();
        // The desktop's nightly pull had copied the file before the purge.
        std::fs::create_dir_all(copy.join(&rel).parent().unwrap()).unwrap();
        std::fs::write(copy.join(&rel), b"the old bytes").unwrap();

        // Without --vault there is nothing to remove, and that is not refused.
        let said = purge_session(&db, &socket, None, "leaky", None, &[], NOW).unwrap();
        assert!(said.contains("is marked purged"), "{said}");
        assert!(copy.join(&rel).exists());
        // With the copy given, its leftover goes, and the output says which held it.
        let said = purge_session(
            &db,
            &socket,
            None,
            "leaky",
            None,
            &[main.clone(), copy.clone()],
            NOW,
        )
        .unwrap();
        assert!(
            said.contains(&format!(
                "removed {rel}, left from an earlier purge, from {}",
                copy.display()
            )),
            "{said}"
        );
        assert!(
            said.contains(&format!("{rel}: not in {}", main.display())),
            "{said}"
        );
        assert!(!copy.join(&rel).exists());
        let row = row(&db, "station");
        assert!(row.purged);
        assert_eq!(row.vault_path.as_deref(), Some(rel.as_str()));
    }

    #[test]
    fn a_purge_is_recorded_for_a_session_with_no_row_in_every_harness_or_the_one_given() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let socket = dir.path().join("hive.sock");
        let key = |harness: &str, id: &str| SessionKey {
            harness: harness.into(),
            session_id: id.into(),
        };
        // Turns and no row.
        let said = purge_session(&db, &socket, None, "leaky", None, &[], NOW).unwrap();
        assert!(
            said.contains(
                "session leaky (claude, codex, antigravity, cursor, pi, omp) is marked purged: it will \
                 never be stored in the vault or indexed again"
            ),
            "{said}"
        );
        let s = Store::open(&db).unwrap();
        for h in Harness::ALL {
            assert!(
                s.is_session_purged(&key(h.name(), "leaky")).unwrap(),
                "{h:?}"
            );
        }
        // Neither turns nor a row, one harness: only that one.
        let said = purge_session(&db, &socket, Some("codex"), "nothing", None, &[], NOW).unwrap();
        assert!(said.contains("no archived turns match"), "{said}");
        assert!(
            said.contains("session nothing (codex) is marked purged"),
            "{said}"
        );
        let s = Store::open(&db).unwrap();
        assert!(s.is_session_purged(&key("codex", "nothing")).unwrap());
        assert!(!s.is_session_purged(&key("claude", "nothing")).unwrap());
        assert!(!s.is_session_purged(&key("claude", "fine")).unwrap());
    }

    #[test]
    fn purging_a_session_removes_the_text_of_turns_pruned_before() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        prune_sessions(&db, 0, NOW).unwrap();
        assert_eq!(found(&db, "plugh"), 0, "retention dropped the turn");
        let socket = dir.path().join("hive.sock");
        let said = purge_session(&db, &socket, None, "leaky", None, &[], NOW).unwrap();
        assert!(said.contains("no archived turns match"), "{said}");
        let raw = std::fs::read(&db).unwrap();
        assert!(!raw.windows(11).any(|w| w == b"plugh-xyzzy"));
    }

    #[test]
    fn purging_a_session_removes_every_quote_that_names_it() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        uploaded(&db, "station", &[]);
        let mut s = Store::open(&db).unwrap();
        s.set_session_link(&leaky_key(), "station", Some("t-1"), None)
            .unwrap();
        let mut quoted = |i: i64, harness, session, by_session: &str| {
            let by = Author {
                principal: Principal::owner(),
                machine: "station".into(),
                session: Some(by_session.into()),
            };
            let m = NewMemory {
                text: format!("preference number {i}"),
                kind: Kind::Preference,
                tags: vec![],
                scope: None,
                source: "conversation".into(),
                supersedes: None,
                private: false,
            };
            let id = s.insert(&m, &by, Trust::Owner, None, NOW).unwrap();
            let words = format!("quoted words {i}");
            reqall_core::quote::set_quote(&mut s, id, &words, harness, session, &by, NOW).unwrap();
            id
        };
        let gone = [
            quoted(1, Some("claude"), Some("leaky"), "other"),
            quoted(2, None, Some("leaky"), "other"),
            quoted(3, None, None, "leaky"),
            quoted(4, None, None, "t-1"),
        ];
        let kept = [
            quoted(5, Some("codex"), Some("leaky"), "other"),
            quoted(6, None, Some("fine"), "leaky"),
            quoted(7, None, None, "other"),
        ];
        drop(s);
        let socket = dir.path().join("hive.sock");
        let vault = dir.path().join("vault");
        std::fs::create_dir(&vault).unwrap();
        // As `vault verify` holds the file for minutes: the purge's own close cleans nothing then.
        let beside = Store::open_read_only(&db).unwrap();
        purge_session(&db, &socket, Some("claude"), "leaky", None, &[vault], NOW).unwrap();
        let raw = std::fs::read(&db).unwrap();
        drop(beside);
        assert!(!raw.windows(14).any(|w| w == b"quoted words 1"));
        let s = Store::open(&db).unwrap();
        for id in gone {
            assert_eq!(s.quote_of(id).unwrap(), None, "#{id}");
        }
        for id in kept {
            assert!(s.quote_of(id).unwrap().is_some(), "#{id}");
        }
    }

    #[test]
    fn old_session_turns_are_pruned_by_age() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _, _) = seeded(dir.path());
        turns(&db);
        let said = prune_sessions(&db, 180, 1_796_000_100).unwrap();
        assert!(
            said.contains("dropped 1") && said.contains("3 kept"),
            "{said}"
        );
        assert_eq!(found(&db, "harbor"), 1);
        assert_eq!(found(&db, "old"), 0);
        // Nothing left to drop the second time.
        assert!(
            prune_sessions(&db, 180, 1_796_000_100)
                .unwrap()
                .contains("dropped 0")
        );
    }

    #[test]
    fn refuses_a_database_that_does_not_exist() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("missing.db");
        let e = purge(&db, &dir.path().join("hive.sock"), &[1]).unwrap_err();
        assert!(e.contains("no such database"), "{e}");
        assert!(!db.exists(), "purge must not create a database");
    }
}
