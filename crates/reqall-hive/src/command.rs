//! `reqall hive …`: serve the memory database on a private Unix socket, back it up and restore
//! it, or purge a memory or an archived session turn from it for good.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::Subcommand;
use reqall_core::sessions::session_machines;
use reqall_core::{MAX_SESSIONS_PAGE, SessionKey, SessionRow, Store};
use rustix::fs::Mode;

use crate::principals::Principals;
use crate::server::{Server, listen};
use crate::vault::{Vault, VaultError};
#[cfg(feature = "web")]
use crate::web::Web;
use crate::{backup, purge};

/// Where the hive's files are, for every path that is not given.
#[derive(Debug, Clone)]
pub struct Paths {
    pub db: PathBuf,
    pub socket: PathBuf,
    pub principals: PathBuf,
    pub vault: PathBuf,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Serve the database on a Unix socket (mode 0600, this user only).
    Serve {
        /// The SQLite database (created if missing).
        #[arg(long)]
        db: Option<PathBuf>,
        /// Where to listen.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// The tokens file (TOML `[tokens]`, mode 0600).
        #[arg(long)]
        principals: Option<PathBuf>,
        /// The SearXNG base URL for web search.
        #[cfg(feature = "web")]
        #[arg(long)]
        searxng: Option<String>,
        /// Tor's SOCKS port (socks5h://host:port) for page reads, and for search when SearXNG
        /// is not on loopback. Must be Tor: another SOCKS proxy would resolve names to its own
        /// loopback or LAN.
        #[cfg(feature = "web")]
        #[arg(long, requires = "searxng")]
        proxy: Option<String>,
        /// The vault directory, where whole session transcripts are kept (created mode 0700).
        /// Without it, transcript uploads are refused.
        #[arg(long)]
        vault: Option<PathBuf>,
        /// Keep the transcripts in the vault without making them searchable.
        #[arg(long)]
        no_transcript_index: bool,
    },
    /// Remove memories for good (a leaked secret): the rows, their index entries and their
    /// write-log payloads, then VACUUM. Offline only: refuses while the hive answers.
    Purge {
        /// The SQLite database.
        #[arg(long)]
        db: Option<PathBuf>,
        /// The hive's socket, to check it is not running.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// The memory ids to purge.
        #[arg(required = true)]
        ids: Vec<i64>,
    },
    /// Copy the database with SQLite's online backup and check the copy. With --dir, the copy
    /// is compressed (`hive-<time>.db.zst`), named by the time it was made, and only the newest
    /// --keep are kept; with --to, it replaces that one file, uncompressed.
    Backup {
        #[arg(long)]
        db: Option<PathBuf>,
        /// One file to write (replaced each time).
        #[arg(long, conflicts_with = "dir", required_unless_present = "dir")]
        to: Option<PathBuf>,
        /// A directory of dated backups.
        #[arg(long)]
        dir: Option<PathBuf>,
        /// With --dir: how many dated backups to keep.
        #[arg(long, default_value_t = 14)]
        keep: usize,
    },
    /// Replace the database with a backup. Offline only: refuses while the hive answers. The
    /// database it replaces is moved aside, not deleted.
    Restore {
        /// The SQLite database to replace.
        #[arg(long)]
        db: Option<PathBuf>,
        /// The backup to restore: a `.db`, or a compressed `.db.zst`.
        #[arg(long)]
        from: PathBuf,
        /// The hive's socket, to check it is not running.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Remove archived session turns for good (a secret that reached a transcript): one
    /// session's turns, or one turn of it. Either way the session's whole vault file is
    /// removed, and the hive never stores or indexes the session again, even one it has never
    /// seen. Offline only: refuses while the hive answers.
    PurgeSession {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Only this harness's session of that id (claude, codex, antigravity, cursor, pi, omp).
        #[arg(long)]
        harness: Option<String>,
        /// Only this turn of the session.
        #[arg(long)]
        turn: Option<i64>,
        /// A vault directory to remove the session's file from; give it once for every copy
        /// of the vault. Required when the session has a vault file.
        #[arg(long)]
        vault: Vec<PathBuf>,
        /// The session id, as `session-search` prints it without the `@machine` part.
        session: String,
    },
    /// Drop archived session turns older than a number of days. Safe while the hive serves.
    PruneSessions {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        older_than_days: u32,
    },
    /// Check or read the vault. Safe while the hive serves: the database is opened read-only
    /// and nothing is written.
    Vault {
        #[command(subcommand)]
        action: VaultCmd,
    },
}

#[derive(Subcommand, Debug)]
pub enum VaultCmd {
    /// Check every session's vault file against its row: the recorded compressed length must
    /// decompress to the recorded length and SHA-256, and a purged session's file must be
    /// gone. Prints one line per failure, then
    /// `orphan: <path>` for each file under the vault that no row names (the spool and names
    /// starting with '.' left out), then `verified N, failed F, orphans K`; exit 1 when any
    /// failed. Orphans do not change the exit status.
    Verify {
        /// The SQLite database.
        #[arg(long)]
        db: Option<PathBuf>,
        /// The vault directory.
        #[arg(long)]
        vault: Option<PathBuf>,
    },
    /// Write one session's transcript to stdout, byte for byte as it was uploaded. Exit 1 when
    /// the file does not match its record (the bytes written so far stand).
    Cat {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        vault: Option<PathBuf>,
        /// The machine the session ran on; needed when it ran on more than one.
        #[arg(long)]
        machine: Option<String>,
        /// The harness (claude, codex, antigravity, cursor, pi, omp).
        harness: String,
        /// The session id.
        session: String,
    },
}

/// Held while a hive serves the database, and while anything replaces it or rewrites it: a hive
/// started meanwhile, on whatever socket, must not open the same file.
fn hold(db: &Path) -> Result<fs::File, String> {
    let mut path = db.as_os_str().to_owned();
    path.push(".lock");
    let path = PathBuf::from(path);
    let named = |e: io::Error| format!("{}: {e}", path.display());
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(named)?;
    }
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(named)?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(fs::TryLockError::WouldBlock) => Err(format!("another hive is using {}", db.display())),
        Err(fs::TryLockError::Error(e)) => Err(named(e)),
    }
}

/// Waits, `limit` at most, until no other hive uses the database.
pub fn wait_for_database(db: &Path, limit: Duration) {
    let started = Instant::now();
    while let Err(e) = hold(db).map(drop) {
        if started.elapsed() > limit {
            return;
        }
        if started.elapsed() < Duration::from_millis(100) {
            eprintln!("reqall hive: {e}; waiting for it to end");
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Runs one command. `paths` stands in for every path the command does not name. `serving` is
/// called once a hive that is to serve holds its socket.
pub fn run(command: Command, paths: &Paths, serving: impl FnOnce(Arc<Server>)) -> ExitCode {
    // Everything the hive creates (database, socket, backups) is private to its user.
    rustix::process::umask(Mode::from_raw_mode(0o077));
    let db_or = |db: Option<PathBuf>| db.unwrap_or_else(|| paths.db.clone());
    let socket_or = |socket: Option<PathBuf>| socket.unwrap_or_else(|| paths.socket.clone());
    let vault_or = |vault: Option<PathBuf>| vault.unwrap_or_else(|| paths.vault.clone());
    let result = match command {
        Command::Serve {
            db,
            socket,
            principals,
            #[cfg(feature = "web")]
            searxng,
            #[cfg(feature = "web")]
            proxy,
            vault,
            no_transcript_index,
        } => {
            let principals = principals.unwrap_or_else(|| paths.principals.clone());
            serve(
                &db_or(db),
                &socket_or(socket),
                &principals,
                vault.as_deref(),
                |mut server| {
                    if no_transcript_index {
                        server = server.without_transcript_index();
                    }
                    #[cfg(feature = "web")]
                    if let Some(searxng) = &searxng {
                        // A bad proxy setting stops the hive rather than fetching around Tor.
                        let web = Web::new(searxng, proxy.as_deref()).map_err(|e| e.to_string())?;
                        if let Some(notice) = web.startup_notice() {
                            eprintln!("reqall hive: {notice}");
                        }
                        return Ok(server.with_web(web));
                    }
                    Ok(server)
                },
                serving,
            )
        }
        Command::Backup { db, to, dir, keep } => match (to, dir) {
            (_, Some(dir)) => backup::backup_dated(&db_or(db), &dir, keep, unix_now())
                .map(|said| println!("{said}")),
            (Some(to), None) => backup::backup_to_file(&db_or(db), &to).map(|_| ()),
            (None, None) => Err("backup needs --to or --dir".to_string()),
        },
        Command::Restore { db, from, socket } => {
            let db = db_or(db);
            hold(&db).and_then(|_held| {
                backup::restore(&db, &from, &socket_or(socket), unix_now())
                    .map(|said| println!("{said}"))
            })
        }
        Command::Purge { db, socket, ids } => {
            let db = db_or(db);
            hold(&db).and_then(|_held| {
                purge::purge(&db, &socket_or(socket), &ids).map(|said| println!("{said}"))
            })
        }
        Command::PurgeSession {
            db,
            socket,
            harness,
            turn,
            mut vault,
            session,
        } => {
            // The vault beside the hive's own database says nothing about another one.
            let own = db.is_none();
            let db = db_or(db);
            let own_vault = own && vault.is_empty() && paths.vault.is_dir();
            if own_vault {
                vault.push(paths.vault.clone());
            }
            hold(&db).and_then(|_held| {
                if own_vault {
                    // As a start of the hive does, this clears what a broken upload left.
                    Vault::open(&paths.vault).map_err(|e| format!("the vault: {e}"))?;
                }
                purge::purge_session(
                    &db,
                    &socket_or(socket),
                    harness.as_deref(),
                    &session,
                    turn,
                    &vault,
                    unix_now(),
                )
                .map(|said| println!("{said}"))
            })
        }
        Command::PruneSessions {
            db,
            older_than_days,
        } => purge::prune_sessions(&db_or(db), older_than_days, unix_now())
            .map(|said| println!("{said}")),
        Command::Vault { action } => match action {
            VaultCmd::Verify { db, vault } => match vault_verify(&db_or(db), &vault_or(vault)) {
                Ok(code) => return code,
                Err(e) => Err(e),
            },
            VaultCmd::Cat {
                db,
                vault,
                machine,
                harness,
                session,
            } => vault_cat(
                &db_or(db),
                &vault_or(vault),
                machine.as_deref(),
                harness,
                session,
            ),
        },
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("reqall hive: {e}");
            ExitCode::FAILURE
        }
    }
}

fn serve(
    db: &Path,
    socket: &Path,
    principals: &Path,
    vault: Option<&Path>,
    extend: impl FnOnce(Server) -> Result<Server, String>,
    serving: impl FnOnce(Arc<Server>),
) -> Result<(), String> {
    let principals = Principals::load(principals).map_err(|e| e.to_string())?;
    // Before the database and the vault are opened: opening the one brings it to this build's
    // schema and opening the other clears the spool, and a hive already running works on both.
    let _held = hold(db)?;
    let listener = listen(socket).map_err(|e| e.to_string())?;
    let store = Store::open(db).map_err(|e| format!("{}: {e}", db.display()))?;
    let mut server = extend(Server::new(store, principals))?;
    if let Some(dir) = vault {
        let vault = Vault::open(dir).map_err(|e| format!("the vault: {e}"))?;
        eprintln!("reqall hive: vault at {}", vault.root().display());
        server = server.with_vault(vault);
    }
    let server = Arc::new(server);
    eprintln!("reqall hive: listening on {}", socket.display());
    serving(Arc::clone(&server));
    server.serve(listener).map_err(|e| e.to_string())
}

/// The database and the vault, opened for reading beside a hive that may be running.
fn open_for_reading(db: &Path, root: &Path) -> Result<(Store, Vault), String> {
    let store = Store::open_read_only(db).map_err(|e| format!("{}: {e}", db.display()))?;
    let vault = Vault::existing(root).map_err(|e| format!("the vault: {e}"))?;
    Ok((store, vault))
}

/// Checks the recorded prefix of `row`'s vault file against the row.
fn check_row(vault: &Vault, row: &SessionRow) -> Result<(), String> {
    let (Some(rel), Some(sha256)) = (row.vault_path.as_deref(), row.sha256.as_deref()) else {
        return Err("the row records a vault file but no sha256".to_string());
    };
    vault
        .verify_prefix(rel, row.zst_len, row.raw_len, sha256)
        .map_err(|e| match e {
            VaultError::Mismatch { .. } => format!("mismatch: {e}"),
            other => other.to_string(),
        })
}

fn key_of(row: &SessionRow) -> SessionKey {
    SessionKey {
        harness: row.harness.clone(),
        session_id: row.session_id.clone(),
    }
}

/// `reqall hive vault verify`: every row with a vault file, page by page. A file that fails
/// is checked once more against a fresh read of its row, since the running hive may have
/// appended to it (or replaced it) between the listing and the check.
fn vault_verify(db: &Path, root: &Path) -> Result<ExitCode, String> {
    let (store, vault) = open_for_reading(db, root)?;
    let read = |e: reqall_core::Error| format!("{}: {e}", db.display());
    let (mut verified, mut failed) = (0u64, 0u64);
    let mut named = HashSet::new();
    let mut out = io::stdout().lock();
    let mut after_id = 0;
    loop {
        let page = store
            .sessions_page(None, after_id, MAX_SESSIONS_PAGE)
            .map_err(read)?;
        let Some(last) = page.last() else { break };
        after_id = last.id;
        named.extend(page.iter().filter_map(|r| r.vault_path.clone()));
        for row in page.iter().filter(|r| r.vault_path.is_some()) {
            // A purged row keeps its path; its file must be gone, and is not checked.
            if row.purged {
                let rel = row.vault_path.as_deref().unwrap_or_default();
                match vault.exists(rel) {
                    Ok(false) => {}
                    Ok(true) => {
                        failed += 1;
                        let _ = writeln!(
                            out,
                            "{} {}@{} ({rel}): purged, but its file is still in the vault: \
                             run purge-session again with --vault",
                            row.harness, row.session_id, row.machine
                        );
                    }
                    Err(e) => {
                        failed += 1;
                        let _ = writeln!(
                            out,
                            "{} {}@{} ({rel}): purged: {e}",
                            row.harness, row.session_id, row.machine
                        );
                    }
                }
                continue;
            }
            if check_row(&vault, row).is_ok() {
                verified += 1;
                continue;
            }
            let fresh = store
                .session(&key_of(row), &row.machine)
                .map_err(read)?
                .filter(|r| r.vault_path.is_some() && !r.purged);
            // Purged meanwhile: there is nothing left to check.
            let Some(fresh) = fresh else { continue };
            match check_row(&vault, &fresh) {
                Ok(()) => verified += 1,
                Err(why) => {
                    failed += 1;
                    let rel = fresh.vault_path.as_deref().unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "{} {}@{} ({rel}): {why}",
                        fresh.harness, fresh.session_id, fresh.machine
                    );
                }
            }
        }
    }
    // Listed after the rows. A first upload the running hive commits while this runs can
    // show here as an orphan; one that is really an orphan is listed again by the next run.
    let mut found = Vec::new();
    files_under(vault.root(), vault.root(), &mut found).map_err(|e| format!("the vault: {e}"))?;
    found.retain(|rel| !named.contains(rel));
    found.sort();
    for rel in &found {
        let _ = writeln!(out, "orphan: {rel}");
    }
    let _ = writeln!(
        out,
        "verified {verified}, failed {failed}, orphans {}",
        found.len()
    );
    Ok(if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

/// Every file below `dir` (symlinks included, never followed), as paths relative to `root`,
/// leaving out every entry whose name starts with '.': the spool, and temporary files a crash
/// left.
fn files_under(dir: &Path, root: &Path, out: &mut Vec<String>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_name().as_encoded_bytes().starts_with(b".") {
            continue;
        }
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            files_under(&path, root, out)?;
        } else if let Ok(rel) = path.strip_prefix(root) {
            out.push(rel.to_string_lossy().into_owned());
        }
    }
    Ok(())
}

/// `reqall hive vault cat`: the one session's vault file, decompressed to stdout as a stream
/// and checked against its row as it goes.
fn vault_cat(
    db: &Path,
    root: &Path,
    machine: Option<&str>,
    harness: String,
    session: String,
) -> Result<(), String> {
    let (store, vault) = open_for_reading(db, root)?;
    let read = |e: reqall_core::Error| format!("{}: {e}", db.display());
    let key = SessionKey {
        harness,
        session_id: session,
    };
    let machines = match machine {
        Some(m) => vec![m.to_string()],
        None => session_machines(&store, &key).map_err(read)?,
    };
    let mut rows = Vec::new();
    for m in &machines {
        if let Some(row) = store.session(&key, m).map_err(read)?
            && row.vault_path.is_some()
            && !row.purged
        {
            rows.push(row);
        }
    }
    let row = match rows.len() {
        0 => {
            return Err(format!(
                "{} {}: no vault file (never uploaded, or purged)",
                key.harness, key.session_id
            ));
        }
        1 => rows.remove(0),
        _ => {
            let names: Vec<&str> = rows.iter().map(|r| r.machine.as_str()).collect();
            return Err(format!(
                "that session has vault files from several machines ({}): say which with --machine",
                names.join(", ")
            ));
        }
    };
    let (Some(rel), Some(sha256)) = (row.vault_path.as_deref(), row.sha256.as_deref()) else {
        return Err("the row records a vault file but no sha256".to_string());
    };
    let mut out = io::stdout().lock();
    vault
        .copy_checked(rel, row.zst_len, row.raw_len, sha256, &mut out)
        .map_err(|e| format!("{rel}: {e}"))?;
    out.flush().map_err(|e| format!("writing it out: {e}"))
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
