//! The hive's wire protocol: one JSON object per line each way. A client sends an
//! [`Envelope`] (who it is, its token, and one [`Request`]); the hive answers with one
//! [`Response`].

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::handoff::NewHandoff;
use crate::recall::MAX_LIST;
use crate::sessions::{
    DEFAULT_FULL_TURN_CHARS, IndexReply, MAX_SESSIONS_PAGE, NewSessionTurn, SessionKey, SessionRow,
    SessionSearchQuery, TurnSpan,
};
use crate::{Memory, NewMemory, Principal, RecallQuery, Trust};

/// What this build speaks. 2: knows notes of kind `handoff`.
pub const PROTO: u32 = 2;

/// The most decoded bytes in one VaultChunk.
pub const MAX_VAULT_CHUNK_BYTES: usize = 512 << 10;
/// The most compressed bytes in one upload.
pub const MAX_UPLOAD_BYTES: u64 = 1 << 30;

/// One operation on the hive. On the wire it is an object tagged by `op`, for example
/// `{"op":"show","id":3}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    /// Answers `"pong"`: the hive is up and the credentials are good.
    Ping,
    /// The memories that best answer the query, as `[Recalled]`.
    Recall { query: RecallQuery },
    /// Saves a memory; answers a [`RememberReply`]. `tainted` says the writer read web
    /// content in this run, which makes the write web trust.
    Remember { memory: NewMemory, tainted: bool },
    /// Hides a memory and the older notes it replaced behind it; answers
    /// `{"forgotten": id, "with": [older ids]}`. `tainted` as for `Remember`.
    Forget { id: i64, tainted: bool },
    /// One memory by id, as a `Memory`; a forgotten one, or one the caller may not see, is
    /// not found.
    Show { id: i64 },
    /// Live memories newest first, as `[Memory]`; `scope` keeps only that scope. One answer
    /// holds at most `MAX_LIST` memories: to read on, ask again with `before` set to the last
    /// memory of the page (see [`list_all`]).
    List {
        scope: Option<String>,
        limit: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        before: Option<ListCursor>,
    },
    /// Memories past their review date, the longest overdue first, as `[Memory]` (at most
    /// `MAX_LIST`).
    Stale,
    /// Brings a forgotten memory back; answers `{"restored": id}`. The owner always may;
    /// any principal may restore what it forgot itself, and an agent may restore what a
    /// local model forgot.
    Restore { id: i64 },
    /// Files a live memory under another scope (`None` makes it global); answers
    /// `{"rescoped": id}`. Owner only. Nothing else about the memory changes. A handoff takes
    /// the older passes behind it along.
    Rescope { id: i64, scope: Option<String> },
    /// The ids of the live memories that replaced memory `id` and that the caller may see,
    /// as `[i64]` (empty when it was not replaced).
    Replacements { id: i64 },
    /// A web search through the hive's search engine.
    Search { query: String, max: usize },
    /// A web page reduced to text and capped.
    ReadPage { url: String, cap_tokens: usize },
    /// Index raw transcript turns into the session FTS5 archive; answers `IndexReply`. With
    /// `replaces`, the turns archived in that stretch of the session on the caller's machine
    /// become these ones. Without it, only turns that are not archived yet are filed. Owner only.
    IndexSessionTurns {
        turns: Vec<NewSessionTurn>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        replaces: Option<TurnSpan>,
    },
    /// Which copy of the database answers, as a string: another one after a restore.
    CopyId,
    /// Full-text search over archived session turns; answers `[SessionHit]`.
    SessionSearch { query: SessionSearchQuery },
    /// Starts an upload of a session's transcript into the vault, filed under the machine the
    /// caller authenticated from; answers a [`VaultBeginReply`]. Owner only, as are
    /// `VaultChunk` and `VaultCommit`.
    VaultBegin {
        key: SessionKey,
        /// Uncompressed bytes the vault is expected to hold already; 0 replaces the file.
        raw_offset: u64,
        /// The uncompressed length once this upload is committed, and the SHA-256 of all of it.
        raw_len: u64,
        sha256: String,
        #[serde(default)]
        project: Option<String>,
        #[serde(default)]
        parent: Option<String>,
    },
    /// Adds compressed bytes to an upload: `data` is standard, padded base64 of zstd bytes,
    /// at most `MAX_VAULT_CHUNK_BYTES` once decoded. Answers `{"received": <total compressed
    /// bytes>}`.
    VaultChunk { upload: u64, data: String },
    /// Appends the upload to the session's vault file, checks the whole file and re-derives
    /// the session's turns from it; answers a [`VaultCommitReply`].
    VaultCommit { upload: u64 },
    /// Session rows with an id above `after_id`, lowest id first, at most `limit` (and at most
    /// `MAX_SESSIONS_PAGE`), as `[SessionRow]`; `machine` keeps one machine's. A row holds no
    /// transcript text, so every principal may list them. To read on, ask again with
    /// `after_id` set to the last row's id (see [`sessions_all`]).
    SessionsList {
        #[serde(default)]
        machine: Option<String>,
        #[serde(default)]
        after_id: i64,
        limit: usize,
    },
    /// One turn of a session, whole: read from its vault file when it has one, else the
    /// archived (clipped) turn. The text is clipped to `max_chars`, itself at most
    /// `MAX_FULL_TURN_CHARS`. `machine` may be left out when the session ran on one machine
    /// only. Answers a `SessionHit`.
    SessionTurn {
        key: SessionKey,
        #[serde(default)]
        machine: Option<String>,
        turn_index: i64,
        #[serde(default = "default_turn_chars")]
        max_chars: usize,
    },
    /// Rewrites the vault files of sessions last uploaded more than `idle_hours` ago as one
    /// frame each, oldest upload first, at most `limit` of them; a session with an upload in
    /// progress is left for next time. Owner only. Answers a [`VaultRepackReply`].
    VaultRepack { idle_hours: u64, limit: usize },
    /// A page of the read log, newest first, as `[ReadEntry]`. Owner only.
    Reads {
        #[serde(default)]
        before_id: Option<i64>,
        limit: usize,
    },
    /// Counts over the read log since `since` (Unix seconds), as a `ReadStats`. Owner only.
    ReadStats { since: i64 },
    /// The four numbers since `since` (Unix seconds), as a [`crate::ChecksReply`]. Owner only.
    Checks { since: i64 },
    /// Where note `id` came from, as an `Option<TurnRef>`; a note the caller may not see
    /// is answered None, exactly like one with no turn behind it.
    SourceTurn { id: i64 },
    /// Points `alias` at `scope` (a scope's own name, or an alias of one). Answers
    /// `{"alias": <stored form>, "scope": <scope>}`. An agent or the owner; a local model cannot.
    AliasSet { alias: String, scope: String },
    /// Removes an alias. Answers `{"dropped": <stored form>}`. An agent or the owner.
    AliasDrop { alias: String },
    /// Every scope with its aliases, by name, as `[ScopeInfo]`.
    Scopes,
    /// Says which thread drives a session of the caller's machine and who opened it
    /// ("owner" or "agent"). Owner only. Answers `{"linked": bool}`.
    SessionLink {
        key: SessionKey,
        #[serde(default)]
        thread: Option<String>,
        #[serde(default)]
        opened_by: Option<String>,
    },
    /// Saves this session's handoff, in place of its earlier one. Answers a [`crate::HandoffSaved`].
    Handoff { handoff: NewHandoff },
    /// Live handoffs of a scope, newest first, as `[Memory]`. At most 20, whatever `limit` says.
    Handoffs { scope: String, limit: usize },
    /// Up to five current or historical exact matches in a single scope.
    FileHistory {
        scope: String,
        path: String,
        home: Option<String>,
    },
    /// Owner-only aggregate replay over recent owner threads.
    Evaluate { days: u32, home: Option<String> },
    /// Attaches the owner's exact words to a preference and checks them against the transcript.
    /// Without `harness` and `session`, the caller's own session is searched. Answers a
    /// [`crate::QuoteReply`].
    QuoteSet {
        id: i64,
        quote: String,
        #[serde(default)]
        harness: Option<String>,
        #[serde(default)]
        session: Option<String>,
    },
    /// The quote attached to a memory, as an `Option<Quote>`; none when there is none, or
    /// the caller may not see the memory.
    QuoteGet { id: i64 },
    /// Live quote-checked preferences the caller may see, newest first, as
    /// `[QuotedPreference]`. `scope` None and `every_scope` false: those with no scope.
    Preferences {
        #[serde(default)]
        scope: Option<String>,
        #[serde(default)]
        every_scope: bool,
    },
    /// A scope's brief. With `scope`, that scope's (through its aliases). With only `message`
    /// (a session's first message), the brief of the first scope it names, else of `project`
    /// (the one the session works in), or the nudge.
    /// Answers a [`BriefReply`].
    Brief {
        #[serde(default)]
        message: Option<String>,
        #[serde(default)]
        scope: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        project: Option<String>,
    },
}

/// What [`Request::Brief`] answers. `scope` is None when the message named nothing the hive
/// knows, and `text` is then the one-line nudge. `matched` is the word that named the scope;
/// None when the scope was asked for by name. `others` are the other scopes the message named.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BriefReply {
    pub scope: Option<String>,
    pub matched: Option<String>,
    pub others: Vec<String>,
    pub text: String,
}

fn default_turn_chars() -> usize {
    DEFAULT_FULL_TURN_CHARS
}

/// What `VaultBegin` answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum VaultBeginReply {
    /// Send chunks, then commit.
    Go { upload: u64 },
    /// The vault holds this many uncompressed bytes: begin again from there (or from 0).
    Have { raw_len: u64 },
    /// The session was purged and is never stored again.
    Purged,
}

/// What `VaultCommit` answers: the session's new uncompressed and compressed lengths, how
/// many turns its whole transcript holds, and what indexing them did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultCommitReply {
    pub raw_len: u64,
    pub zst_len: u64,
    pub turns: i64,
    pub indexed: IndexReply,
}

/// What `VaultRepack` answers: how many files were made smaller, and by how many compressed
/// bytes in all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultRepackReply {
    pub repacked: usize,
    pub saved_bytes: u64,
}

/// A place in a listing: the `created` time and `id` of the last memory already read. The
/// next page holds the memories after it in listing order (older, or same time and lower id).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListCursor {
    pub created: i64,
    pub id: i64,
}

impl ListCursor {
    pub fn after(m: &Memory) -> ListCursor {
        ListCursor {
            created: m.created,
            id: m.id,
        }
    }
}

/// The most pages [`list_all`] reads: a hive that keeps answering full pages is stopped here.
const MAX_PAGES: usize = 500;

/// Every live memory the caller may see (in `scope`, when given), newest first, read page by
/// page. `call` sends one `List` request and decodes its answer.
///
/// A hive from before paging ignores `before` and answers the first page again; that is
/// noticed (the page does not come after the cursor) and the listing ends with what it has.
pub fn list_all<E>(
    scope: Option<&str>,
    mut call: impl FnMut(Request) -> Result<Vec<Memory>, E>,
) -> Result<Vec<Memory>, E> {
    let mut all: Vec<Memory> = Vec::new();
    let mut before: Option<ListCursor> = None;
    for _ in 0..MAX_PAGES {
        let page = call(Request::List {
            scope: scope.map(str::to_owned),
            limit: MAX_LIST,
            before,
        })?;
        let full = page.len() >= MAX_LIST;
        if let (Some(cursor), Some(first)) = (before, page.first())
            && (first.created, first.id) >= (cursor.created, cursor.id)
        {
            break;
        }
        all.extend(page);
        match all.last() {
            Some(last) if full => before = Some(ListCursor::after(last)),
            _ => break,
        }
    }
    Ok(all)
}

/// Every session row the caller asked for (one machine's, when `machine` is given), lowest id
/// first, read page by page as [`list_all`] reads memories. `call` sends one `SessionsList`
/// request and decodes its answer. A page that does not come after the last one ends the
/// listing with what it has.
pub fn sessions_all<E>(
    machine: Option<&str>,
    mut call: impl FnMut(Request) -> Result<Vec<SessionRow>, E>,
) -> Result<Vec<SessionRow>, E> {
    let mut all: Vec<SessionRow> = Vec::new();
    let mut after_id = 0;
    for _ in 0..MAX_PAGES {
        let page = call(Request::SessionsList {
            machine: machine.map(str::to_owned),
            after_id,
            limit: MAX_SESSIONS_PAGE,
        })?;
        let full = page.len() >= MAX_SESSIONS_PAGE;
        if page.first().is_some_and(|first| first.id <= after_id) {
            break;
        }
        all.extend(page);
        match all.last() {
            Some(last) if full => after_id = last.id,
            _ => break,
        }
    }
    Ok(all)
}

/// A request with the caller's credentials. The hive takes the author of a write from it.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub principal: Principal,
    pub token: String,
    pub machine: String,
    #[serde(default)]
    pub session: Option<String>,
    /// The protocol the client speaks (`PROTO`); a client from before the field sends none: 0.
    #[serde(default)]
    pub proto: u32,
    pub request: Request,
}

/// Never prints the token, so an envelope can be logged or put in an error safely.
impl fmt::Debug for Envelope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Envelope")
            .field("principal", &self.principal)
            .field("token", &"<redacted>")
            .field("machine", &self.machine)
            .field("session", &self.session)
            .field("proto", &self.proto)
            .field("request", &self.request)
            .finish()
    }
}

/// The hive's answer: `{"status":"ok","value":…}` or `{"status":"err","error":"…"}`. The
/// error text is written for the model or person that made the request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Response {
    Ok { value: serde_json::Value },
    Err { error: String },
}

impl Response {
    pub fn err(error: impl Into<String>) -> Response {
        Response::Err {
            error: error.into(),
        }
    }
}

/// What `Remember` answers: the id the memory lives under, whether it was already there,
/// and the trust it is held at (the existing memory's when it was a duplicate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RememberReply {
    pub id: i64,
    pub duplicate: bool,
    pub trust: Trust,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn an_envelope_without_a_version_is_version_0() {
        let env: Envelope = serde_json::from_value(
            json!({"principal": "claude", "token": "t", "machine": "m", "request": {"op": "ping"}}),
        )
        .unwrap();
        assert_eq!(env.proto, 0);
    }

    #[test]
    fn requests_are_tagged_by_op_in_snake_case() {
        assert_eq!(
            serde_json::to_value(Request::Ping).unwrap(),
            json!({"op": "ping"})
        );
        assert_eq!(
            serde_json::to_value(Request::ReadPage {
                url: "https://example.com/".into(),
                cap_tokens: 50
            })
            .unwrap(),
            json!({"op": "read_page", "url": "https://example.com/", "cap_tokens": 50})
        );
        assert_eq!(
            serde_json::to_value(Request::Forget {
                id: 3,
                tainted: true
            })
            .unwrap(),
            json!({"op": "forget", "id": 3, "tainted": true})
        );
    }

    #[test]
    fn a_recall_query_may_leave_out_everything_but_the_text() {
        let r: Request =
            serde_json::from_value(json!({"op": "recall", "query": {"text": "ddr4"}})).unwrap();
        assert_eq!(
            r,
            Request::Recall {
                query: RecallQuery::new("ddr4")
            }
        );
    }

    #[test]
    fn responses_carry_a_status() {
        let ok = Response::Ok { value: json!(1) };
        assert_eq!(
            serde_json::to_value(&ok).unwrap(),
            json!({"status": "ok", "value": 1})
        );
        assert_eq!(
            serde_json::to_value(Response::err("no")).unwrap(),
            json!({"status": "err", "error": "no"})
        );
        let back: Response = serde_json::from_str(r#"{"status":"ok","value":"pong"}"#).unwrap();
        assert_eq!(
            back,
            Response::Ok {
                value: json!("pong")
            }
        );
    }

    #[test]
    fn vault_begin_reply_is_tagged_by_state() {
        assert_eq!(
            serde_json::to_value(VaultBeginReply::Have { raw_len: 9 }).unwrap(),
            json!({"state": "have", "raw_len": 9})
        );
        assert_eq!(
            serde_json::to_value(VaultBeginReply::Go { upload: 4 }).unwrap(),
            json!({"state": "go", "upload": 4})
        );
        assert_eq!(
            serde_json::to_value(VaultBeginReply::Purged).unwrap(),
            json!({"state": "purged"})
        );
        let begin: Request = serde_json::from_value(json!({
            "op": "vault_begin",
            "key": {"harness": "claude", "session_id": "s1"},
            "raw_offset": 0, "raw_len": 3, "sha256": "ab",
        }))
        .unwrap();
        assert!(
            matches!(
                begin,
                Request::VaultBegin {
                    project: None,
                    parent: None,
                    ..
                }
            ),
            "{begin:?}"
        );
    }

    #[test]
    fn a_session_turn_and_a_sessions_list_may_leave_out_their_defaults() {
        let turn: Request = serde_json::from_value(json!({
            "op": "session_turn",
            "key": {"harness": "claude", "session_id": "s1"},
            "turn_index": 4,
        }))
        .unwrap();
        assert_eq!(
            turn,
            Request::SessionTurn {
                key: SessionKey {
                    harness: "claude".into(),
                    session_id: "s1".into(),
                },
                machine: None,
                turn_index: 4,
                max_chars: DEFAULT_FULL_TURN_CHARS,
            }
        );
        let list: Request =
            serde_json::from_value(json!({"op": "sessions_list", "limit": 9})).unwrap();
        assert_eq!(
            list,
            Request::SessionsList {
                machine: None,
                after_id: 0,
                limit: 9,
            }
        );
    }

    fn row(id: i64) -> SessionRow {
        SessionRow {
            id,
            harness: "claude".into(),
            session_id: format!("s{id}"),
            machine: "desk".into(),
            project: None,
            parent: None,
            first_ts: None,
            last_ts: None,
            turns: 0,
            vault_path: None,
            raw_len: 0,
            zst_len: 0,
            sha256: None,
            uploaded: None,
            purged: false,
            handoff: None,
            repacked_raw_len: 0,
            file_changed: None,
            thread: None,
            opened_by: None,
        }
    }

    #[test]
    fn sessions_all_reads_page_after_page() {
        let rows: Vec<SessionRow> = (1..=MAX_SESSIONS_PAGE as i64 * 2 + 3).map(row).collect();
        let mut asked = Vec::new();
        let all = sessions_all(Some("desk"), |req| {
            let Request::SessionsList {
                machine,
                after_id,
                limit,
            } = req
            else {
                panic!("{req:?}")
            };
            assert_eq!(machine.as_deref(), Some("desk"));
            asked.push(after_id);
            Ok::<_, ()>(
                rows.iter()
                    .filter(|r| r.id > after_id)
                    .take(limit)
                    .cloned()
                    .collect(),
            )
        })
        .unwrap();
        assert_eq!(all, rows);
        let page = MAX_SESSIONS_PAGE as i64;
        assert_eq!(asked, [0, page, page * 2]);
    }

    #[test]
    fn sessions_all_stops_when_a_page_does_not_advance() {
        // A hive that ignores after_id answers the first page again and again.
        let first: Vec<SessionRow> = (1..=MAX_SESSIONS_PAGE as i64).map(row).collect();
        let mut calls = 0;
        let all = sessions_all(None, |_| {
            calls += 1;
            Ok::<_, ()>(first.clone())
        })
        .unwrap();
        assert_eq!(all, first);
        assert_eq!(calls, 2);
        // An error is passed on.
        assert_eq!(
            sessions_all(None, |_| Err::<Vec<SessionRow>, _>("down")),
            Err("down")
        );
    }

    #[test]
    fn an_envelope_never_debug_prints_its_token() {
        let env = Envelope {
            principal: Principal::claude(),
            token: "hunter2-very-secret".into(),
            machine: "rack".into(),
            session: None,
            proto: PROTO,
            request: Request::Ping,
        };
        let shown = format!("{env:?}");
        assert!(!shown.contains("hunter2"), "{shown}");
        assert!(shown.contains("redacted"));
    }
}
