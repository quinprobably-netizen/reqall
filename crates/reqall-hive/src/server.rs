//! The hive server: one `Store` behind a mutex, served on a Unix socket that only the hive's
//! own user may use. Each connection gets a thread and speaks one JSON object per line each
//! way (`reqall_core::wire`).

use std::collections::HashMap;
use std::fs::{self, DirBuilder, Permissions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, TryLockError};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqall_core::brief::{self, SessionOpening};
use reqall_core::quote::{
    QUOTE_NOT_CHECKED_NOTE, QUOTE_NOT_FOUND_NOTE, Quote, QuoteReply, find_in_turns, set_quote,
};
use reqall_core::scopes::{self, ScopeMatcher, alias_drop, alias_set};
use reqall_core::sessions::{
    IndexReply, MAX_SESSION_ID_CHARS, NO_SUCH_TURN, TURN_WITHHELD, archived_turn, full_turn_text,
    replace_turns, session_machines, source_turn,
};
use reqall_core::transcript::{self, Harness};
use reqall_core::wire::{
    BriefReply, Envelope, RememberReply, Request, Response, VaultBeginReply, VaultCommitReply,
    VaultRepackReply,
};
use reqall_core::{
    Author, Denied, Kind, NewRead, OpError, Principal, Saved, SessionHit, SessionKey, SessionRow,
    Store, VaultFacts, index_turns, list_page_for, ops, recall_with_matcher, search_sessions,
    stale, upsert_turns, validate, visible,
};
use rustix::net::sockopt::socket_peercred;
use serde_json::{Value, json};

use crate::uploads::{NewUpload, SessionLocks, Upload, Uploads};
use crate::vault::{Vault, VaultError};
#[cfg(feature = "web")]
use crate::web::Web;

/// A request line longer than this is refused and the connection closed.
pub const MAX_LINE_BYTES: usize = 1 << 20;

/// Why a commit of a purged session is refused.
const PURGED: &str = "this session was purged and is never stored again";

type Clock = Box<dyn Fn() -> i64 + Send + Sync>;

/// How long a client may take to read on.
const WRITE_TIMEOUT: Duration = Duration::from_secs(20);

pub struct Server {
    /// Held for the whole of each request: `remember` checks, then writes.
    store: Mutex<Store>,
    principals: crate::principals::Principals,
    /// Only processes of this user may connect.
    uid: u32,
    /// Unix seconds; a seam so tests can move time.
    now: Clock,
    #[cfg(feature = "web")]
    /// The web tools; without them `search` and `read_page` answer "not configured".
    web: Option<Web>,
    /// Where whole transcripts are kept; without it the vault requests answer "not
    /// configured".
    vault: Option<Vault>,
    /// Whether the turns of an uploaded transcript go into the archive that is searched.
    index_transcripts: bool,
    /// Uploads into the vault that are begun and not yet committed.
    uploads: Uploads,
    /// One operation at a time on each session's vault file.
    session_locks: SessionLocks,
    /// The first owner-typed text of a session, by its row id; None when none was found. A
    /// commit from byte 0 drops the entry, because the transcript's opening may have changed,
    /// and any commit drops a None.
    openings: Mutex<HashMap<i64, Option<String>>>,
    /// Bumped whenever this server writes to `scopes` or `aliases`.
    scopes_gen: AtomicU64,
    /// Cached `ScopeMatcher`, keyed by `(sqlite data_version, scopes_gen)` so both local
    /// writes and external DB edits invalidate it automatically.
    scope_cache: Mutex<Option<(i64, u64, Arc<ScopeMatcher>)>>,
    /// Read while a request is answered.
    answering: RwLock<()>,
}

impl Server {
    pub fn new(store: Store, principals: crate::principals::Principals) -> Server {
        Server {
            store: Mutex::new(store),
            principals,
            uid: rustix::process::getuid().as_raw(),
            now: Box::new(unix_now),
            #[cfg(feature = "web")]
            web: None,
            vault: None,
            index_transcripts: true,
            uploads: Uploads::default(),
            session_locks: SessionLocks::default(),
            openings: Mutex::new(HashMap::new()),
            scopes_gen: AtomicU64::new(0),
            scope_cache: Mutex::new(None),
            answering: RwLock::new(()),
        }
    }

    fn invalidate_scopes(&self) {
        self.scopes_gen.fetch_add(1, Ordering::Release);
    }

    fn scope_matcher(&self, store: &Store) -> Result<Arc<ScopeMatcher>, String> {
        let dv = store.data_version().map_err(store_error)?;
        let epoch = self.scopes_gen.load(Ordering::Acquire);
        {
            let guard = self
                .scope_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some((cached_dv, cached_epoch, ref matcher)) = *guard
                && cached_dv == dv
                && cached_epoch == epoch
            {
                return Ok(Arc::clone(matcher));
            }
        }
        let fresh = Arc::new(ScopeMatcher::load(store).map_err(store_error)?);
        let mut guard = self
            .scope_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some((dv, epoch, Arc::clone(&fresh)));
        Ok(fresh)
    }

    /// The scope a request named, resolved through aliases. A blank scope is left as it was:
    /// recall and rescope already read that as "no scope".
    fn use_scope(&self, store: &Store, scope: Option<String>) -> Result<Option<String>, String> {
        Ok(match scope {
            Some(name) if !name.trim().is_empty() => {
                Some(self.scope_matcher(store)?.resolve(&name))
            }
            other => other,
        })
    }

    /// Replaces the real clock (Unix seconds).
    pub fn with_clock(mut self, now: impl Fn() -> i64 + Send + Sync + 'static) -> Server {
        self.now = Box::new(now);
        self
    }

    #[cfg(feature = "web")]
    pub fn with_web(mut self, web: Web) -> Server {
        self.web = Some(web);
        self
    }

    pub fn with_vault(mut self, vault: Vault) -> Server {
        self.vault = Some(vault);
        self
    }

    /// Keeps the turns of uploaded transcripts out of the archive that is searched.
    pub fn without_transcript_index(mut self) -> Server {
        self.index_transcripts = false;
        self
    }

    /// Runs `f` holding the lock on this session's vault file on `machine`: anything that
    /// writes or replaces the file (a commit, a repack) does its file work inside, so no two
    /// such operations on one file ever overlap.
    pub fn with_session_lock<T>(
        &self,
        key: &SessionKey,
        machine: &str,
        f: impl FnOnce() -> T,
    ) -> T {
        self.session_locks.with(key, machine, f)
    }

    /// Ends the process as soon as no request is being answered.
    pub fn exit_when_idle(&self) -> ! {
        loop {
            // Held while the process ends, so that no request gets in.
            let idle = self.answering.try_write();
            if !matches!(idle, Err(TryLockError::WouldBlock)) {
                std::process::exit(0);
            }
            drop(idle);
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// Accepts connections forever, each on its own thread.
    pub fn serve(self: Arc<Self>, listener: UnixListener) -> io::Result<()> {
        for stream in listener.incoming() {
            let server = Arc::clone(&self);
            // Where there are no more threads, `thread::spawn` would panic and end the hive.
            let started = stream
                .and_then(|stream| thread::Builder::new().spawn(move || server.connection(stream)));
            if let Err(e) = started {
                eprintln!("reqall hive: accept failed: {e}");
                // Out of descriptors, for example: don't spin.
                thread::sleep(Duration::from_millis(100));
            }
        }
        Ok(())
    }

    /// Serves one connection until the client closes it.
    fn connection(&self, stream: UnixStream) {
        match socket_peercred(&stream) {
            Ok(cred) if cred.uid.as_raw() == self.uid => {}
            Ok(cred) => {
                eprintln!(
                    "reqall hive: refused a connection from uid {}",
                    cred.uid.as_raw()
                );
                return;
            }
            Err(e) => {
                eprintln!("reqall hive: cannot read the peer's credentials: {e}");
                return;
            }
        }
        if let Err(e) = self.converse(&stream) {
            // A client that hangs up mid-answer is not the hive's problem.
            if e.kind() != io::ErrorKind::BrokenPipe {
                eprintln!("reqall hive: connection ended: {e}");
            }
        }
    }

    fn converse(&self, stream: &UnixStream) -> io::Result<()> {
        // A client that stopped reading would hold the hive up when it is to end.
        stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
        let mut reader = BufReader::new(stream);
        let mut writer = stream;
        let mut line = Vec::new();
        loop {
            line.clear();
            let read = reader
                .by_ref()
                .take(MAX_LINE_BYTES as u64 + 1)
                .read_until(b'\n', &mut line)?;
            if read == 0 {
                return Ok(());
            }
            if line.len() > MAX_LINE_BYTES {
                let refusal = Response::err(format!(
                    "malformed request: longer than {MAX_LINE_BYTES} bytes"
                ));
                return send(&mut writer, &refusal);
            }
            let _answering = self
                .answering
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            let response = match std::str::from_utf8(&line) {
                Ok(text) => self.handle_line(text),
                Err(_) => Response::err("malformed request: not UTF-8"),
            };
            send(&mut writer, &response)?;
        }
    }

    /// The answer to one request line. Never panics on bad input: a line that is not an
    /// envelope gets a `malformed request` error.
    pub fn handle_line(&self, line: &str) -> Response {
        let env: Envelope = match serde_json::from_str(line) {
            Ok(env) => env,
            Err(e) => return Response::err(format!("malformed request: {e}")),
        };
        let author = match self.principals.authenticate(&env) {
            Ok(author) => author,
            Err(e) => return Response::err(e),
        };
        match self.handle(&author, env.proto, env.request) {
            Ok(value) => Response::Ok { value },
            Err(error) => Response::Err { error },
        }
    }

    fn handle(&self, author: &Author, proto: u32, request: Request) -> Result<Value, String> {
        let viewer = &author.principal;
        let now = (self.now)();
        // An upload can replace the only whole copy of a transcript: the owner's alone.
        if matches!(
            request,
            Request::VaultBegin { .. } | Request::VaultChunk { .. } | Request::VaultCommit { .. }
        ) && !viewer.is_owner()
        {
            return Err(op_error(&OpError::Forbidden(Denied::UploadNotOwner)));
        }
        match request {
            Request::Ping => Ok(json!("pong")),
            Request::Recall { mut query } => {
                let mut store = self.store();
                let matcher = self.scope_matcher(&store)?;
                query.scope = self.use_scope(&store, query.scope)?;
                let mut found = recall_with_matcher(&store, &matcher, &query, viewer, now)
                    .map_err(store_error)?;
                // A client from before kind `handoff` cannot decode one: drop them from the
                // answer. A page of `list` leaves them out in SQL instead, so it stays full.
                if proto < reqall_core::wire::PROTO {
                    found.retain(|hit| hit.memory.kind != Kind::Handoff);
                }
                let ids: Vec<i64> = found.iter().map(|r| r.memory.id).collect();
                let chars = found.iter().map(|r| r.memory.text.chars().count()).sum();
                let read = NewRead {
                    op: "recall",
                    query: Some(&query.text),
                    scope: query.scope.as_deref().filter(|s| !s.trim().is_empty()),
                    ids: &ids,
                    chars,
                    ..NewRead::default()
                };
                log_read(&mut store, author, &read, now);
                to_value(found)
            }
            Request::Remember {
                mut memory,
                tainted,
            } => {
                let mut store = self.store();
                memory.scope = self.use_scope(&store, memory.scope)?;
                let had_scope = memory
                    .scope
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty());
                let (id, duplicate) = match ops::remember(&mut store, memory, author, tainted, now)
                    .map_err(|e| op_error(&e))?
                {
                    Saved::New(id) => (id, false),
                    Saved::Duplicate(id) => (id, true),
                };
                if !duplicate && had_scope {
                    self.invalidate_scopes();
                }
                let kept = store
                    .get(id)
                    .map_err(store_error)?
                    .ok_or_else(|| store_error(format!("memory #{id} vanished after saving")))?;
                to_value(RememberReply {
                    id,
                    duplicate,
                    trust: kept.trust,
                })
            }
            Request::Forget { id, tainted } => {
                let with = ops::forget_chain(&mut self.store(), id, author, tainted, now)
                    .map_err(|e| op_error(&e))?;
                Ok(json!({ "forgotten": id, "with": with }))
            }
            Request::Show { id } => {
                match self.store().get(id).map_err(store_error)? {
                    Some(m) if !m.deleted && visible(&m, viewer) => to_value(m),
                    // Someone else's private memory is answered exactly like a missing one.
                    _ => Err(OpError::NotFound.to_string()),
                }
            }
            Request::List {
                scope,
                limit,
                before,
            } => {
                let store = self.store();
                let scope = self.use_scope(&store, scope)?;
                to_value(
                    list_page_for(
                        &store,
                        scope.as_deref(),
                        limit,
                        before,
                        viewer,
                        proto >= reqall_core::wire::PROTO,
                    )
                    .map_err(store_error)?,
                )
            }
            Request::Restore { id } => {
                ops::restore(&mut self.store(), id, author, now).map_err(|e| op_error(&e))?;
                Ok(json!({ "restored": id }))
            }
            Request::Rescope { id, scope } => {
                let mut store = self.store();
                let scope = self.use_scope(&store, scope)?;
                let had_scope = scope.as_deref().is_some_and(|s| !s.trim().is_empty());
                ops::rescope(&mut store, id, scope, author, now).map_err(|e| op_error(&e))?;
                if had_scope {
                    self.invalidate_scopes();
                }
                Ok(json!({ "rescoped": id }))
            }
            Request::Replacements { id } => {
                let store = self.store();
                // A memory the caller cannot see is answered like one nothing replaced.
                let shown = store
                    .get(id)
                    .map_err(store_error)?
                    .is_some_and(|m| visible(&m, viewer));
                let ids: Vec<i64> = if shown {
                    store
                        .replacements_of(id)
                        .map_err(store_error)?
                        .iter()
                        .filter(|m| visible(m, viewer))
                        .map(|m| m.id)
                        .collect()
                } else {
                    Vec::new()
                };
                to_value(ids)
            }
            Request::Stale => to_value(stale(&self.store(), viewer, now).map_err(store_error)?),
            #[cfg(not(feature = "web"))]
            Request::Search { .. } | Request::ReadPage { .. } => {
                Err("web tools not configured".to_string())
            }
            // The store is not held while the web answers (up to 15 s).
            #[cfg(feature = "web")]
            Request::Search { query, max } => {
                to_value(self.web()?.search(&query, max).map_err(|e| e.to_string())?)
            }
            #[cfg(feature = "web")]
            Request::ReadPage { url, cap_tokens } => to_value(
                self.web()?
                    .read_page(&url, cap_tokens)
                    .map_err(|e| e.to_string())?,
            ),
            Request::IndexSessionTurns { turns, replaces } => {
                // A turn says who spoke, and is shown to every agent as what was said.
                if !viewer.is_owner() {
                    return Err(op_error(&OpError::Forbidden(Denied::IndexNotOwner)));
                }
                // Filed under the machine the caller authenticated from, whatever the turns say.
                let mut store = self.store();
                let filed = match replaces {
                    Some(span) => replace_turns(&mut store, &span, &author.machine, &turns),
                    None => index_turns(&mut store, &turns, &author.machine),
                };
                to_value(filed.map_err(store_error)?)
            }
            Request::CopyId => to_value(self.store().copy_id().map_err(store_error)?),
            Request::SessionSearch { query } => {
                let mut store = self.store();
                let hits = search_sessions(&store, &query, now).map_err(store_error)?;
                let ids: Vec<i64> = hits.iter().map(|h| h.id).collect();
                let chars = hits.iter().map(|h| h.text.chars().count()).sum();
                let read = NewRead {
                    op: "session_search",
                    query: Some(&query.text),
                    ids: &ids,
                    chars,
                    ..NewRead::default()
                };
                log_read(&mut store, author, &read, now);
                to_value(hits)
            }
            Request::VaultBegin {
                key,
                raw_offset,
                raw_len,
                sha256,
                project,
                parent,
            } => to_value(self.vault_begin(
                NewUpload {
                    principal: author.principal.clone(),
                    machine: author.machine.clone(),
                    key,
                    raw_offset,
                    raw_len,
                    sha256,
                    project,
                    parent,
                },
                now,
            )?),
            Request::VaultChunk { upload, data } => {
                self.vault()?;
                let bytes = BASE64
                    .decode(data.as_bytes())
                    .map_err(|e| format!("a vault chunk must be standard, padded base64: {e}"))?;
                let received =
                    self.uploads
                        .chunk(upload, &author.principal, &author.machine, &bytes)?;
                Ok(json!({ "received": received }))
            }
            Request::VaultCommit { upload } => {
                let vault = self.vault()?;
                let upload = self
                    .uploads
                    .take(upload, &author.principal, &author.machine)?;
                let meta = &upload.meta;
                to_value(self.with_session_lock(&meta.key, &meta.machine, || {
                    self.vault_commit(vault, &upload, now)
                })?)
            }
            Request::SessionsList {
                machine,
                after_id,
                limit,
            } => to_value(
                self.store()
                    .sessions_page(machine.as_deref(), after_id, limit)
                    .map_err(store_error)?,
            ),
            Request::SessionTurn {
                key,
                machine,
                turn_index,
                max_chars,
            } => to_value(self.session_turn(&key, machine, turn_index, max_chars)?),
            Request::Reads { before_id, limit } => {
                if !viewer.is_owner() {
                    return Err(op_error(&OpError::Forbidden(Denied::ReadsNotOwner)));
                }
                to_value(
                    self.store()
                        .reads_page(before_id, limit)
                        .map_err(store_error)?,
                )
            }
            Request::ReadStats { since } => {
                if !viewer.is_owner() {
                    return Err(op_error(&OpError::Forbidden(Denied::ReadsNotOwner)));
                }
                to_value(self.store().read_stats(since).map_err(store_error)?)
            }
            Request::Checks { since } => {
                if !viewer.is_owner() {
                    return Err(op_error(&OpError::Forbidden(Denied::ReadsNotOwner)));
                }
                to_value(self.store().checks(since).map_err(store_error)?)
            }
            Request::AliasSet { alias, scope } => {
                let mut store = self.store();
                alias_set(&mut store, &alias, &scope, author, now).map_err(|e| op_error(&e))?;
                self.invalidate_scopes();
                let matcher = self.scope_matcher(&store)?;
                let scope = matcher.resolve(&scope);
                Ok(json!({ "alias": scopes::normalise_alias(&alias), "scope": scope }))
            }
            Request::AliasDrop { alias } => {
                alias_drop(&mut self.store(), &alias, author, now).map_err(|e| op_error(&e))?;
                self.invalidate_scopes();
                Ok(json!({ "dropped": scopes::normalise_alias(&alias) }))
            }
            Request::Scopes => to_value(scopes::scopes(&self.store()).map_err(store_error)?),
            Request::SessionLink {
                key,
                thread,
                opened_by,
            } => {
                if !viewer.is_owner() {
                    return Err(op_error(&OpError::Forbidden(Denied::LinkNotOwner)));
                }
                if let Some(opened_by) = opened_by.as_deref()
                    && opened_by != "owner"
                    && opened_by != "agent"
                {
                    return Err(
                        "opened_by must say who opened it: \"owner\" or \"agent\"".to_string()
                    );
                }
                let linked = {
                    let mut store = self.store();
                    // The transcript came before its link, so a quote may have been found in it
                    // already. This goes first: until the link is stored, every push sends it.
                    if opened_by.as_deref() == Some("agent") {
                        store
                            .uncheck_quotes_of_session(&key, &author.machine, now)
                            .map_err(store_error)?;
                    }
                    store
                        .set_session_link(
                            &key,
                            &author.machine,
                            thread.as_deref(),
                            opened_by.as_deref(),
                        )
                        .map_err(store_error)?
                };
                // The link may be what a pending quote was waiting for: check them now.
                if linked {
                    self.check_pending_at_link(&key, &author.machine, now)?;
                }
                Ok(json!({ "linked": linked }))
            }
            Request::Handoff { mut handoff } => {
                let mut store = self.store();
                let matcher = self.scope_matcher(&store)?;
                handoff.scope = matcher.resolve(&handoff.scope);
                let saved = reqall_core::handoff::handoff(&mut store, &handoff, author, now)
                    .map_err(|e| op_error(&e))?;
                self.invalidate_scopes();
                to_value(saved)
            }
            Request::FileHistory { scope, path, home } => {
                let mut store = self.store();
                let hits =
                    reqall_core::history::file_history(&store, &scope, &path, home.as_deref())
                        .map_err(store_error)?;
                let ids: Vec<_> = hits.iter().map(|h| h.memory.id).collect();
                // Avoid persisting the path itself.
                let read = NewRead {
                    op: "file_history",
                    ids: &ids,
                    chars: hits.iter().map(|h| h.memory.text.chars().count()).sum(),
                    ..NewRead::default()
                };
                log_read(&mut store, author, &read, now);
                to_value(hits)
            }
            Request::Evaluate { days, home } => {
                if !viewer.is_owner() {
                    return Err(op_error(&OpError::Forbidden(Denied::ReadsNotOwner)));
                }
                let since = now.saturating_sub(i64::from(days) * 86400);
                to_value(
                    reqall_core::evaluate::evaluate(&self.store(), since, home.as_deref())
                        .map_err(store_error)?,
                )
            }
            Request::Handoffs { scope, limit } => {
                let store = self.store();
                let matcher = self.scope_matcher(&store)?;
                let scope = matcher.resolve(&scope);
                let limit = limit.min(reqall_core::handoff::MAX_HANDOFFS);
                to_value(
                    store
                        .handoffs_in(&scope, limit, viewer)
                        .map_err(store_error)?,
                )
            }
            Request::QuoteSet {
                id,
                quote,
                harness,
                session,
            } => {
                let stored = {
                    let mut store = self.store();
                    set_quote(
                        &mut store,
                        id,
                        &quote,
                        harness.as_deref(),
                        session.as_deref(),
                        author,
                        now,
                    )
                    .map_err(|e| op_error(&e))?
                };
                to_value(self.check_quote(&stored, author.session.as_deref(), now)?)
            }
            Request::QuoteGet { id } => {
                let store = self.store();
                let shown = store
                    .get(id)
                    .map_err(store_error)?
                    .is_some_and(|m| !m.deleted && visible(&m, viewer));
                let found = if shown {
                    store.quote_of(id).map_err(store_error)?
                } else {
                    None
                };
                to_value(found)
            }
            Request::SourceTurn { id } => {
                let store = self.store();
                // A note the caller may not see is answered exactly like one with no turn.
                let found = match store.get(id).map_err(store_error)? {
                    Some(m) if !m.deleted && visible(&m, viewer) => {
                        source_turn(&store, &m).map_err(store_error)?
                    }
                    _ => None,
                };
                to_value(found)
            }
            Request::Preferences { scope, every_scope } => {
                let store = self.store();
                let scope = self.use_scope(&store, scope)?;
                to_value(
                    store
                        .checked_preferences(scope.as_deref(), every_scope, viewer)
                        .map_err(store_error)?,
                )
            }
            Request::Brief {
                message,
                scope,
                project,
            } => self.brief(author, viewer, message, scope, project, now),
            Request::VaultRepack { idle_hours, limit } => {
                if !viewer.is_owner() {
                    return Err(op_error(&OpError::Forbidden(Denied::RepackNotOwner)));
                }
                to_value(self.vault_repack(self.vault()?, idle_hours, limit, now)?)
            }
        }
    }

    /// Repacks the vault files of up to `limit` sessions last uploaded more than `idle_hours`
    /// before `now` and grown since their last repack, oldest upload first, and records each
    /// new compressed length with the raw length it was repacked at. Each file is repacked
    /// under its session's lock, so never across a commit or a turn read of it; a session with
    /// an upload begun and not yet committed is left for next time. A file that fails to
    /// repack (it no longer matches its record) is left as it was, logged, passed over, and
    /// not marked, so it is tried again next time.
    fn vault_repack(
        &self,
        vault: &Vault,
        idle_hours: u64,
        limit: usize,
        now: i64,
    ) -> Result<VaultRepackReply, String> {
        let idle_secs = i64::try_from(idle_hours.saturating_mul(3_600)).unwrap_or(i64::MAX);
        let cutoff = now.saturating_sub(idle_secs);
        // An upload abandoned long ago does not hold its session back.
        self.uploads.expire(now);
        let rows = self
            .store()
            .sessions_idle_since(cutoff, limit)
            .map_err(store_error)?;
        let mut reply = VaultRepackReply {
            repacked: 0,
            saved_bytes: 0,
        };
        for listed in rows {
            let key = SessionKey {
                harness: listed.harness.clone(),
                session_id: listed.session_id.clone(),
            };
            let machine = listed.machine.as_str();
            if self.uploads.in_progress(&key, machine) {
                continue;
            }
            let saved = self.with_session_lock(&key, machine, || -> Result<u64, String> {
                // Read again under the lock: a commit may have landed since the listing.
                let row = self.store().session(&key, machine).map_err(store_error)?;
                let Some(row) = row.filter(|r| !r.purged) else {
                    return Ok(0);
                };
                let (Some(rel), Some(sha256)) = (row.vault_path.as_deref(), row.sha256.as_deref())
                else {
                    return Ok(0);
                };
                let new_len = match vault.repack(rel, row.zst_len, row.raw_len, sha256) {
                    Ok(len) => len,
                    Err(e) => {
                        eprintln!("reqall hive: repack of {rel} left it as it was: {e}");
                        return Ok(0);
                    }
                };
                // Recorded even when it was not smaller, so the session is not picked again
                // until it grows.
                self.store()
                    .set_session_zst_len(row.id, new_len, now)
                    .map_err(store_error)?;
                Ok(row.zst_len.saturating_sub(new_len))
            })?;
            if saved > 0 {
                reply.repacked += 1;
                reply.saved_bytes += saved;
            }
        }
        Ok(reply)
    }

    /// One turn of a session: from its vault file when it has one (and the hive has a vault),
    /// else as archived. With no machine given, the session must be known on one machine only.
    fn session_turn(
        &self,
        key: &SessionKey,
        machine: Option<String>,
        turn_index: i64,
        max_chars: usize,
    ) -> Result<SessionHit, String> {
        let machine = match machine {
            Some(machine) => machine,
            None => {
                let mut machines = session_machines(&self.store(), key).map_err(store_error)?;
                match machines.len() {
                    0 => return Err(NO_SUCH_TURN.to_string()),
                    1 => machines.remove(0),
                    _ => {
                        return Err(format!(
                            "that session ran on several machines ({}): say which with machine",
                            machines.join(", ")
                        ));
                    }
                }
            }
        };
        let harness = Harness::from_name(&key.harness);
        let from_vault = match (self.vault.as_ref(), harness) {
            (Some(vault), Some(harness)) => self.with_session_lock(key, &machine, || {
                self.vault_turn(vault, harness, key, &machine, turn_index)
            })?,
            _ => None,
        };
        let archived =
            archived_turn(&self.store(), key, &machine, turn_index).map_err(store_error)?;
        let hit = match (from_vault, archived) {
            (Some(VaultTurn::Missing), _) | (None, None) => {
                return Err(NO_SUCH_TURN.to_string());
            }
            (Some(VaultTurn::Found(turn)), archived) => SessionHit {
                id: archived.as_ref().map_or(0, |a| a.id),
                harness: key.harness.clone(),
                session_id: key.session_id.clone(),
                machine,
                turn_index: turn.index,
                role: turn.role,
                ts: turn.ts.or(archived.map(|a| a.ts)).unwrap_or(0),
                text: turn.text,
            },
            (None, Some(archived)) => archived,
        };
        let text = full_turn_text(&hit.text, max_chars).ok_or(TURN_WITHHELD)?;
        Ok(SessionHit { text, ..hit })
    }

    /// Turn `turn_index` of the session's vault file, or None when the session has no file
    /// (no row, purged, or never uploaded). Runs under the session's lock, so the file is never
    /// read in the middle of an append; the store is held only to read the row.
    fn vault_turn(
        &self,
        vault: &Vault,
        harness: Harness,
        key: &SessionKey,
        machine: &str,
        turn_index: i64,
    ) -> Result<Option<VaultTurn>, String> {
        let row = self.store().session(key, machine).map_err(store_error)?;
        let Some(rel) = row.filter(|r| !r.purged).and_then(|r| r.vault_path) else {
            return Ok(None);
        };
        let raw = vault.read_raw(&rel).map_err(|e| vault_error(&e))?;
        let turn = transcript::turn_at(harness, BufReader::new(raw), turn_index);
        Ok(Some(turn.map_or(VaultTurn::Missing, VaultTurn::Found)))
    }

    /// Checks an upload's claims and registers it, unless the vault already says otherwise.
    /// A purged session is answered `Purged`; when the purge was recorded for a session with
    /// no purged row from this machine yet, that row is made and marked purged first, so that
    /// it is listed as purged. Otherwise reads the session's row and writes nothing.
    fn vault_begin(&self, new: NewUpload, now: i64) -> Result<VaultBeginReply, String> {
        let vault = self.vault()?;
        let key = &new.key;
        if Harness::from_name(&key.harness).is_none() {
            return Err(format!(
                "{:?} is not a harness the vault keeps ({})",
                key.harness,
                Harness::names()
            ));
        }
        let id = &key.session_id;
        if id.is_empty()
            || id.trim() != id
            || id.chars().count() > MAX_SESSION_ID_CHARS
            || validate::has_invisible_control(id)
        {
            return Err(format!(
                "the session id must be 1 to {MAX_SESSION_ID_CHARS} characters, with no surrounding spaces and nothing hidden"
            ));
        }
        if !is_sha256_hex(&new.sha256) {
            return Err("sha256 must be 64 lowercase hex characters".to_string());
        }
        if new.raw_len < new.raw_offset {
            return Err(format!(
                "raw_len ({}) is less than raw_offset ({}): an upload cannot shorten a transcript; begin from 0 to replace it",
                new.raw_len, new.raw_offset
            ));
        }
        let have = {
            let mut store = self.store();
            let row = store.session(key, &new.machine).map_err(store_error)?;
            if row.as_ref().is_some_and(|r| r.purged) {
                return Ok(VaultBeginReply::Purged);
            }
            if store.is_session_purged(key).map_err(store_error)? {
                store
                    .session_or_new(key, &new.machine)
                    .map_err(store_error)?;
                store
                    .mark_session_purged(key, Some(&new.machine))
                    .map_err(store_error)?;
                return Ok(VaultBeginReply::Purged);
            }
            row.map_or(0, |r| r.raw_len)
        };
        if new.raw_offset != 0 && new.raw_offset != have {
            return Ok(VaultBeginReply::Have { raw_len: have });
        }
        let spool = vault.spool().map_err(|e| vault_error(&e))?;
        let upload = self.uploads.begin(new, spool, now);
        Ok(VaultBeginReply::Go { upload })
    }

    /// Appends a finished upload to its session's vault file, checks the whole file, and
    /// records the session and its turns as derived from the file. Runs under the session's
    /// lock. The store is held only to read the row and, at the end, to write: never while
    /// the file is written or decompressed.
    fn vault_commit(
        &self,
        vault: &Vault,
        upload: &Upload,
        now: i64,
    ) -> Result<VaultCommitReply, String> {
        let meta = &upload.meta;
        let (key, machine) = (&meta.key, meta.machine.as_str());
        let row = {
            let mut store = self.store();
            let row = store.session_or_new(key, machine).map_err(store_error)?;
            // Purged since the upload began: the row is marked too, as a begin would have.
            if !row.purged && store.is_session_purged(key).map_err(store_error)? {
                store
                    .mark_session_purged(key, Some(machine))
                    .map_err(store_error)?;
                return Err(PURGED.to_string());
            }
            row
        };
        if row.purged {
            return Err(PURGED.to_string());
        }
        // Another commit may have landed since this upload began.
        if meta.raw_offset != 0 && meta.raw_offset != row.raw_len {
            return Err(format!(
                "the vault now holds {} bytes of this session, not {}: begin again from there",
                row.raw_len, meta.raw_offset
            ));
        }
        let keep = if meta.raw_offset > 0 { row.zst_len } else { 0 };
        let rel = row
            .vault_path
            .clone()
            .unwrap_or_else(|| Vault::rel_path(row.id, &key.harness, machine, &key.session_id));
        let zst_len = vault
            .append_checked(&rel, keep, upload.spool(), meta.raw_len, &meta.sha256)
            .map_err(|e| vault_error(&e))?;
        // A file replaced from its start may open differently; one that had no owner-typed
        // text may have gained it at the end. This runs under the session lock, the same lock
        // a brief holds while it reads.
        self.forget_opening(row.id, meta.raw_offset == 0);

        // The file was just checked whole, and nothing else touches it while the lock is
        // held. Should the disk fail now, the commit does too: the turns read so far would
        // replace all that are archived.
        let harness = Harness::from_name(&key.harness)
            .ok_or_else(|| format!("{:?} is not a harness the vault keeps", key.harness))?;
        let raw = vault.read_raw(&rel).map_err(|e| vault_error(&e))?;
        let (typed_turns, opening) = transcript::turns_with_typed_and_opening(
            harness,
            BufReader::new(raw),
            brief::BRIEF_OPENING_BYTES,
        )
        .map_err(|e| vault_error(&VaultError::Io(format!("{rel}: {e}"))))?;
        // Pre-warm the opening cache from the pass we just ran, under the session lock, so
        // the next brief avoids reopening and decompressing this transcript.
        self.openings_map().insert(row.id, opening);
        let turns: Vec<transcript::Turn> = typed_turns.iter().map(|t| t.turn.clone()).collect();
        let first_ts = turns.iter().filter_map(|t| t.ts).min();
        let last_ts = turns.iter().filter_map(|t| t.ts).max();

        let mut store = self.store();
        let indexed = if self.index_transcripts {
            upsert_turns(&mut store, key, machine, &turns, now).map_err(store_error)?
        } else {
            IndexReply::default()
        };
        store
            .set_session_vault(
                row.id,
                &VaultFacts {
                    vault_path: &rel,
                    raw_len: meta.raw_len,
                    zst_len,
                    sha256: &meta.sha256,
                    uploaded: now,
                    project: meta.project.as_deref(),
                    parent: meta.parent.as_deref(),
                    first_ts,
                    last_ts,
                    turns: turns.len() as i64,
                    from_zero: meta.raw_offset == 0,
                },
            )
            .map_err(store_error)?;
        store
            .log_vault_commit(
                now,
                &meta.principal,
                key,
                machine,
                meta.raw_len,
                &meta.sha256,
            )
            .map_err(store_error)?;
        // Quotes waiting on this session are checked against the typed text just read:
        // the transcript arriving may be what they were waiting for. A subagent's or an
        // agent-opened session's turns are never searched.
        {
            let fresh = store.session(key, machine).map_err(store_error)?;
            let eligible = fresh.as_ref().is_some_and(|r| {
                !r.purged && r.parent.is_none() && r.opened_by.as_deref() != Some("agent")
            });
            if eligible {
                let thread = fresh.expect("eligible means present").thread;
                let pending = store
                    .pending_quotes(key, thread.as_deref())
                    .map_err(store_error)?;
                for pending_quote in pending {
                    if let Some(found) = find_in_turns(&typed_turns, &pending_quote.text) {
                        store
                            .mark_quote_checked(&pending_quote, key, machine, found, now)
                            .map_err(store_error)?;
                    }
                }
            }
        }
        Ok(VaultCommitReply {
            raw_len: meta.raw_len,
            zst_len,
            turns: turns.len() as i64,
            indexed,
        })
    }

    /// Searches for `quote`'s words where the request said to look (the session it
    /// names, on every machine) or, naming none, in the writer's own session, and marks
    /// the first hit. A row is searched only when it is not purged, is no subagent's
    /// transcript and was not opened by an agent, and only through its vault file: the
    /// archive keeps cleaned text and no record of who sent a turn, so without the file
    /// the quote waits for the upload.
    fn check_quote(
        &self,
        quote: &Quote,
        writer_session: Option<&str>,
        now: i64,
    ) -> Result<QuoteReply, String> {
        let rows: Vec<SessionRow> = {
            let store = self.store();
            match quote.session_id.as_deref() {
                Some(session_id) => store
                    .sessions_for(session_id)
                    .map_err(store_error)?
                    .into_iter()
                    .filter(|r| r.session_id == session_id)
                    .filter(|r| quote.harness.as_ref().is_none_or(|h| *h == r.harness))
                    .collect(),
                None => match writer_session.map(str::trim).filter(|s| !s.is_empty()) {
                    Some(session) => store.sessions_for(session).map_err(store_error)?,
                    None => Vec::new(),
                },
            }
        };
        Ok(match self.check_quote_in_rows(quote, &rows, now)? {
            Some((harness, session_id, _, turn)) => QuoteReply {
                checked: true,
                harness: Some(harness.clone()),
                session_id: Some(session_id.clone()),
                turn_index: Some(turn),
                note: format!("found in {harness}/{session_id} turn {turn}"),
            },
            None => QuoteReply {
                checked: false,
                harness: quote.harness.clone(),
                session_id: quote.session_id.clone(),
                turn_index: None,
                note: match self.vault {
                    Some(_) => QUOTE_NOT_FOUND_NOTE.to_owned(),
                    None => QUOTE_NOT_CHECKED_NOTE.to_owned(),
                },
            },
        })
    }

    /// Checks this session's pending quotes against its vault file, at a `SessionLink`:
    /// the link may name the thread the quotes were written under.
    fn check_pending_at_link(
        &self,
        key: &SessionKey,
        machine: &str,
        now: i64,
    ) -> Result<(), String> {
        let (row, pending) = {
            let store = self.store();
            let row = store.session(key, machine).map_err(store_error)?;
            let pending = match &row {
                Some(r)
                    if !r.purged
                        && r.parent.is_none()
                        && r.opened_by.as_deref() != Some("agent") =>
                {
                    store
                        .pending_quotes(key, r.thread.as_deref())
                        .map_err(store_error)?
                }
                _ => Vec::new(),
            };
            (row, pending)
        };
        let Some(row) = row else {
            return Ok(());
        };
        for pending_quote in &pending {
            self.check_quote_in_rows(pending_quote, std::slice::from_ref(&row), now)?;
        }
        Ok(())
    }

    /// Searches `rows` for `quote`'s words in what the owner typed, marking the first
    /// hit. Answers (harness, session id, machine, turn) of the hit, or None when the
    /// quote was given other words meanwhile.
    fn check_quote_in_rows(
        &self,
        quote: &Quote,
        rows: &[SessionRow],
        now: i64,
    ) -> Result<Option<(String, String, String, i64)>, String> {
        let Some(vault) = self.vault.as_ref() else {
            return Ok(None);
        };
        for row in rows {
            if row.purged || row.parent.is_some() || row.opened_by.as_deref() == Some("agent") {
                continue;
            }
            let (Some(harness_enum), Some(rel)) =
                (Harness::from_name(&row.harness), row.vault_path.as_deref())
            else {
                continue;
            };
            let key = SessionKey {
                harness: row.harness.clone(),
                session_id: row.session_id.clone(),
            };
            let found = self.with_session_lock(&key, &row.machine, || match vault.read_raw(rel) {
                Ok(raw) => {
                    let turns = transcript::turns_with_typed(harness_enum, BufReader::new(raw));
                    find_in_turns(&turns, &quote.text)
                }
                Err(e) => {
                    eprintln!("reqall hive: a quote check could not read {rel}: {e}");
                    None
                }
            });
            if let Some(turn) = found {
                let marked = self
                    .store()
                    .mark_quote_checked(quote, &key, &row.machine, turn, now)
                    .map_err(store_error)?;
                return Ok(marked.then(|| {
                    (
                        row.harness.clone(),
                        row.session_id.clone(),
                        row.machine.clone(),
                        turn,
                    )
                }));
            }
        }
        Ok(None)
    }

    fn vault(&self) -> Result<&Vault, String> {
        self.vault
            .as_ref()
            .ok_or_else(|| "the vault is not configured".to_string())
    }

    #[cfg(feature = "web")]
    fn web(&self) -> Result<&Web, String> {
        self.web
            .as_ref()
            .ok_or_else(|| "web tools not configured".to_string())
    }

    /// Answers a brief. The store is not held while a transcript is read: resolve and list
    /// candidates under one lock, read openings unlocked, then build and log under one lock.
    fn brief(
        &self,
        author: &Author,
        viewer: &Principal,
        message: Option<String>,
        scope: Option<String>,
        project: Option<String>,
        now: i64,
    ) -> Result<Value, String> {
        let project = project.filter(|s| !s.trim().is_empty());
        let named = scope.filter(|s| !s.trim().is_empty());
        let message = message.filter(|s| !s.trim().is_empty());
        if named.is_none() && message.is_none() && project.is_none() {
            return Err("a brief needs a scope or a message".to_string());
        }
        let (scope, matched, others, rows, matcher) = {
            let mut store = self.store();
            let matcher = self.scope_matcher(&store)?;
            let (scope, matched, others) = match named {
                Some(scope) => (Some(matcher.resolve(&scope)), None, Vec::new()),
                None => {
                    let found = matcher.find(message.as_deref().unwrap_or(""));
                    match found.as_slice() {
                        // A project the hive has nothing about gets the nudge, not an empty brief.
                        [] => {
                            let known = project
                                .map(|name| matcher.resolve(&name))
                                .filter(|scope| matcher.knows(scope));
                            (known, None, Vec::new())
                        }
                        [first, rest @ ..] => (
                            Some(first.scope.clone()),
                            Some(first.word.clone()),
                            rest.iter().map(|hit| hit.scope.clone()).collect(),
                        ),
                    }
                }
            };
            let Some(scope) = scope else {
                let (text, ids) =
                    brief::nudge(&store, self.vault.is_none(), viewer).map_err(store_error)?;
                let reply = BriefReply {
                    scope: None,
                    matched: None,
                    others: Vec::new(),
                    text,
                };
                log_read(
                    &mut store,
                    author,
                    &NewRead {
                        op: "brief",
                        query: None,
                        scope: None,
                        matched: None,
                        ids: &ids,
                        sessions: &[],
                        chars: reply.text.chars().count(),
                    },
                    now,
                );
                return to_value(reply);
            };
            let rows = brief::candidates_for(&store, now, Some(&scope)).map_err(store_error)?;
            (scope, matched, others, rows, matcher)
        };
        // The store lock ended with the block above. Openings read vault files, and only
        // until the brief has its sessions.
        let sessions = self.openings(rows, &matcher, &scope);
        let mut store = self.store();
        let built = brief::build_with_matcher(
            &store,
            &matcher,
            &scope,
            matched.as_deref(),
            &others,
            &sessions,
            self.vault.is_none(),
            viewer,
            now,
        )
        .map_err(store_error)?;
        let mut ids = built.handoff_ids.clone();
        ids.extend(&built.preference_ids);
        let reply = BriefReply {
            scope: Some(scope),
            matched,
            others,
            text: built.text,
        };
        log_read(
            &mut store,
            author,
            &NewRead {
                op: "brief",
                query: None,
                scope: reply.scope.as_deref(),
                matched: reply.matched.as_deref(),
                ids: &ids,
                sessions: &built.sessions,
                chars: reply.text.chars().count(),
            },
            now,
        );
        to_value(reply)
    }

    /// Each candidate's opening, read from its vault file under that session's lock and not
    /// while the store is held. An opening already found is remembered by row id.
    /// The first [`brief::BRIEF_SESSIONS`] of `rows`, in order, that a brief for `scope`
    /// points at, each with its opening. At most [`brief::BRIEF_COLD_OPENINGS`] transcripts
    /// are opened; one already remembered does not count. After that, a row is used only
    /// when its opening is remembered or its project is the scope (with no opening line).
    fn openings(
        &self,
        rows: Vec<SessionRow>,
        matcher: &ScopeMatcher,
        scope: &str,
    ) -> Vec<SessionOpening> {
        let mut out = Vec::new();
        let mut cold_left = brief::BRIEF_COLD_OPENINGS;
        for row in rows {
            if out.len() >= brief::BRIEF_SESSIONS {
                break;
            }
            let project_match = row.project.as_deref() == Some(scope);
            let opening = match self.cached_opening(row.id) {
                Some(opening) => opening,
                None if cold_left > 0 => {
                    cold_left -= 1;
                    self.opening_of(&row)
                }
                None if project_match => None,
                None => continue,
            };
            if brief::points_at(matcher, scope, &row, opening.as_deref()) {
                out.push(SessionOpening { row, opening });
            }
        }
        out
    }

    /// The opening remembered for session row `id`, if this hive has looked before.
    fn cached_opening(&self, id: i64) -> Option<Option<String>> {
        self.openings_map().get(&id).cloned()
    }

    fn opening_of(&self, row: &SessionRow) -> Option<String> {
        let key = SessionKey {
            harness: row.harness.clone(),
            session_id: row.session_id.clone(),
        };
        self.with_session_lock(&key, &row.machine, || {
            if let Some(cached) = self.openings_map().get(&row.id).cloned() {
                return cached;
            }
            let text = self.read_opening(row);
            self.openings_map().insert(row.id, text.clone());
            text
        })
    }

    /// The first owner-typed text in the first [`brief::BRIEF_OPENING_BYTES`] of the vault
    /// file. None when there is no file, it cannot be read, the harness is unknown, or
    /// nothing in that prefix was typed by the owner.
    fn read_opening(&self, row: &SessionRow) -> Option<String> {
        let harness = Harness::from_name(&row.harness)?;
        let rel = row.vault_path.as_deref()?;
        if row.purged {
            return None;
        }
        let vault = self.vault.as_ref()?;
        let raw = vault.read_raw(rel).ok()?;
        transcript::first_typed(
            harness,
            BufReader::new(raw.take(brief::BRIEF_OPENING_BYTES)),
        )
        .map(|(_, text)| text)
    }

    /// Drops the memo of session `id`'s opening: always when `rewritten`, else only a memo
    /// that found no opening.
    fn forget_opening(&self, id: i64, rewritten: bool) {
        let mut map = self.openings_map();
        if rewritten || matches!(map.get(&id), Some(None)) {
            map.remove(&id);
        }
    }

    fn openings_map(&self) -> MutexGuard<'_, HashMap<i64, Option<String>>> {
        self.openings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The store, even after a thread panicked holding it: SQLite rolled back whatever that
    /// thread's transaction left undone.
    fn store(&self) -> MutexGuard<'_, Store> {
        self.store
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// What a session's vault file holds at one turn index.
enum VaultTurn {
    Found(transcript::Turn),
    /// The file has fewer turns.
    Missing,
}

/// Binds the hive's socket at `path`, mode 0600. A missing parent directory is created
/// mode 0700. A stale socket left by a hive that died is replaced; a live one (another hive
/// answering) or a file that is not a socket is an error.
pub fn listen(path: &Path) -> io::Result<UnixListener> {
    let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
        && !dir.exists()
    {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(named)?;
    }
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.file_type().is_socket() => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} exists and is not a socket", path.display()),
            ));
        }
        Ok(_) if UnixStream::connect(path).is_ok() => {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                format!("another hive is already listening on {}", path.display()),
            ));
        }
        Ok(_) => fs::remove_file(path).map_err(named)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(named(e)),
    }
    let listener = UnixListener::bind(path).map_err(named)?;
    fs::set_permissions(path, Permissions::from_mode(0o600)).map_err(named)?;
    Ok(listener)
}

/// Writes `response` as one line.
fn send(writer: &mut impl Write, response: &Response) -> io::Result<()> {
    let mut line = serde_json::to_string(response).map_err(io::Error::other)?;
    line.push('\n');
    writer.write_all(line.as_bytes())
}

fn to_value(v: impl serde::Serialize) -> Result<Value, String> {
    serde_json::to_value(v).map_err(store_error)
}

fn op_error(e: &OpError) -> String {
    if let OpError::Store(detail) = e {
        eprintln!("reqall hive: store error: {detail}");
    }
    e.to_string()
}

/// A mismatch is the client's to fix and starts `vault mismatch:`; anything else is logged
/// here too.
fn vault_error(e: &VaultError) -> String {
    match e {
        VaultError::Mismatch { .. } => format!("vault mismatch: {e}"),
        other => {
            eprintln!("reqall hive: vault error: {other}");
            format!("vault error: {other}")
        }
    }
}

/// 64 lowercase hex characters.
fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Logged here; the caller is told the same.
fn store_error(e: impl std::fmt::Display) -> String {
    eprintln!("reqall hive: store error: {e}");
    format!("store error: {e}")
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Logs one read. A log write that fails is printed and the read is answered all the same.
fn log_read(store: &mut Store, by: &Author, read: &NewRead<'_>, now: i64) {
    if let Err(e) = store.log_read(by, read, now) {
        eprintln!("reqall hive: could not log a {}: {e}", read.op);
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::{Path, PathBuf};

    use reqall_core::scopes::ScopeMatcher;
    use reqall_core::{SessionRow, Store, Tokens};

    use super::Server;
    use crate::principals::Principals;
    use crate::vault::Vault;

    fn server(dir: &Path) -> (Server, PathBuf) {
        let tokens_path = dir.join("tokens.toml");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tokens_path)
            .unwrap();
        writeln!(
            file,
            "[tokens]\nowner = \"o-tok-123\"\nclaude = \"c-tok-123\""
        )
        .unwrap();
        let tokens = Tokens::load(&tokens_path).unwrap();
        let root = dir.join("vault");
        let server = Server::new(
            Store::open_in_memory().unwrap(),
            Principals::from_tokens(tokens),
        )
        .with_vault(Vault::open(&root).unwrap());
        (server, root)
    }

    fn row(id: i64, project: Option<&str>, vault_path: Option<&str>) -> SessionRow {
        SessionRow {
            id,
            harness: "claude".into(),
            session_id: format!("s{id}"),
            machine: "rack".into(),
            project: project.map(str::to_owned),
            parent: None,
            first_ts: None,
            last_ts: None,
            turns: 1,
            vault_path: vault_path.map(str::to_owned),
            raw_len: 1,
            zst_len: 1,
            sha256: None,
            uploaded: None,
            purged: false,
            handoff: None,
            repacked_raw_len: 0,
            file_changed: None,
            thread: None,
            opened_by: Some("owner".into()),
        }
    }

    fn write_transcript(root: &Path, rel: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let line = format!(
            "{}\n",
            serde_json::json!({
                "type": "user",
                "timestamp": "2026-12-09T10:00:00Z",
                "promptSource": "sdk",
                "message": {"role": "user", "content": "hello from the owner"}
            })
        );
        std::fs::write(path, zstd::encode_all(line.as_bytes(), 3).unwrap()).unwrap();
    }

    #[test]
    fn cold_opening_reads_stop_at_the_bound_and_a_project_match_is_still_pointed_at() {
        let dir = tempfile::tempdir().unwrap();
        let (server, root) = server(dir.path());
        let early = "claude/rack/1-early.jsonl.zst";
        let late = "claude/rack/2-late.jsonl.zst";
        write_transcript(&root, early);
        write_transcript(&root, late);
        let matcher = ScopeMatcher::load(&server.store()).unwrap();

        let found = server.openings(
            vec![row(1, Some("reqall"), Some(early))],
            &matcher,
            "reqall",
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].opening.as_deref(), Some("hello from the owner"));

        let mut rows: Vec<SessionRow> = (0..reqall_core::brief::BRIEF_COLD_OPENINGS)
            .map(|n| row(100 + i64::try_from(n).unwrap(), None, None))
            .collect();
        rows.push(row(2, Some("reqall"), Some(late)));
        let found = server.openings(rows, &matcher, "reqall");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].row.session_id, "s2");
        assert_eq!(
            found[0].opening, None,
            "past the cold-read bound the project match is kept without opening the file"
        );
    }
}
