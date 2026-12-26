//! Who opened this session: T3 Code's record (`createdBy`), the thread id's shape, or the
//! environment outside T3. Brief and handoff apply only to sessions the owner opens, so a
//! subagent, a delegated child and a blind seat must never read as the owner here.

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, OptionalExtension};

use crate::cli;

/// Who opened the session this process runs in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opener {
    Owner,
    Agent,
    Unknown,
}

/// What T3 Code records of one thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadFacts {
    pub thread_id: String,
    /// "user", "agent" or "system", as T3 records it.
    pub created_by: Option<String>,
}

impl ThreadFacts {
    /// Whether T3's own server made the thread. It does so for a terminal session it imports,
    /// for a thread of its first version and for the step of a workflow.
    fn made_by_t3(&self) -> bool {
        self.created_by.as_deref() == Some("system")
    }
}

/// Opens T3's state file read-only. None (which every caller reads as "no record") when it is
/// not there or cannot be opened.
pub(crate) fn open_t3(db: &Path) -> Option<Connection> {
    if !db.is_file() {
        return None;
    }
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .ok()?;
    let _ = conn.busy_timeout(Duration::from_millis(200));
    Some(conn)
}

fn non_blank(value: Option<String>) -> Option<String> {
    value.map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

/// T3's record of one thread. None when the database or the row is not there.
pub fn t3_thread(db: &Path, thread_id: &str) -> Option<ThreadFacts> {
    let conn = open_t3(db)?;
    let created_by: Option<Option<String>> = conn
        .query_row(
            "SELECT json_extract(payload_json, '$.createdBy') \
             FROM orchestration_v2_projection_threads WHERE thread_id = ?1",
            [thread_id],
            |r| r.get(0),
        )
        .optional()
        .ok()?;
    created_by.map(|created_by| ThreadFacts {
        thread_id: thread_id.to_string(),
        created_by: non_blank(created_by),
    })
}

/// Every harness session T3 drives, by the harness's own id
/// (`nativeThreadRef.nativeId`).
pub fn t3_sessions(db: &Path) -> HashMap<String, ThreadFacts> {
    let mut out = HashMap::new();
    let Some(conn) = open_t3(db) else {
        return out;
    };
    let mut stmt = match conn.prepare(
        "SELECT p.thread_id, \
                json_extract(p.payload_json, '$.nativeThreadRef.nativeId'), \
                json_extract(t.payload_json, '$.createdBy') \
         FROM orchestration_v2_projection_provider_threads p \
         JOIN orchestration_v2_projection_threads t ON t.thread_id = p.thread_id",
    ) {
        Ok(stmt) => stmt,
        Err(_) => return out,
    };
    let rows = match stmt.query_map([], |r| {
        Ok((
            r.get::<_, Option<String>>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, Option<String>>(2)?,
        ))
    }) {
        Ok(rows) => rows,
        Err(_) => return out,
    };
    for row in rows.flatten() {
        let (Some(thread_id), Some(native)) = (row.0, row.1) else {
            continue;
        };
        let (thread_id, native) = (thread_id.trim().to_owned(), native.trim().to_owned());
        if thread_id.is_empty() || native.is_empty() {
            continue;
        }
        out.insert(
            native,
            ThreadFacts {
                thread_id,
                created_by: non_blank(row.2),
            },
        );
    }
    out
}

/// The entry of `sessions` for one transcript: by its id as it is, as `agent-<id>`
/// (Cursor), or by its last 36 characters (Codex names its file `rollout-…-<uuid>`, and the
/// next one of a thread taken back to an earlier turn `rollout-…-<uuid>_<another>`).
pub fn t3_facts_for<'a>(
    sessions: &'a HashMap<String, ThreadFacts>,
    session_id: &str,
) -> Option<&'a ThreadFacts> {
    if let Some(facts) = sessions.get(session_id) {
        return Some(facts);
    }
    if let Some(facts) = sessions.get(&format!("agent-{session_id}")) {
        return Some(facts);
    }
    let name = session_id
        .split_once('_')
        .map_or(session_id, |(name, _)| name);
    let count = name.chars().count();
    if count >= 36 {
        let tail: String = name.chars().skip(count - 36).collect();
        if let Some(facts) = sessions.get(&tail) {
            return Some(facts);
        }
    }
    None
}

/// "owner" for T3's "user", "agent" for "agent" and for the step of a workflow, whose prompt
/// nobody typed. None where the record does not say who opened it.
pub fn opened_by(facts: &ThreadFacts) -> Option<&'static str> {
    match facts.created_by.as_deref() {
        Some("user") => Some("owner"),
        Some("agent") => Some("agent"),
        Some("system") if facts.thread_id.starts_with("workflow:") => Some("agent"),
        _ => None,
    }
}

/// Whether `id` is a bare UUID: 36 characters with hyphens at 8, 13, 18 and 23. That is the
/// shape of a thread the owner opened; T3's agent-made threads are longer (over MCP) or
/// 32 characters with no hyphens (by a provider).
fn owner_shaped(id: &str) -> bool {
    let chars: Vec<char> = id.chars().collect();
    chars.len() == 36 && [8usize, 13, 18, 23].iter().all(|&at| chars[at] == '-')
}

/// Who opened the session this process runs in. First rule that applies:
///
/// 1. `REQALL_BLIND` set and not blank: a blind seat is never the owner.
/// 2. `T3CODE_THREAD_ID` set: T3's own record decides; where it does not say, the id's shape. A
///    session that T3 imported is then not known.
/// 3. No thread id: `CLAUDE_CODE_ENTRYPOINT` is `cli`, or not inside an agent's session at
///    all (the owner's terminal), is the owner; anything else is not known.
///
/// There is no `CLAUDE_CODE_CHILD_SESSION` rule: T3 Code's main sessions have it as well as
/// subagents, so it carries no signal.
pub fn opener(env: &dyn Fn(&str) -> Option<String>, t3_db: Option<&Path>) -> Opener {
    let set = |key: &str| non_blank(env(key));

    if set("REQALL_BLIND").is_some() {
        return Opener::Agent;
    }
    if let Some(thread_id) = set("T3CODE_THREAD_ID") {
        let facts = t3_db.and_then(|db| t3_thread(db, &thread_id));
        return match facts.as_ref().and_then(opened_by) {
            Some("owner") => Opener::Owner,
            None if owner_shaped(&thread_id) => Opener::Owner,
            None if facts.is_some_and(|facts| facts.made_by_t3()) => Opener::Unknown,
            _ => Opener::Agent,
        };
    }
    if set("CLAUDE_CODE_ENTRYPOINT").as_deref() == Some("cli") || !cli::in_agent_session(env) {
        return Opener::Owner;
    }
    Opener::Unknown
}

/// What a subagent or a delegated thread is told instead of writing a handoff.
pub const REPORT_TO_PARENT: &str = "handoffs are written by the session the owner opened: report to your parent, whose handoff covers your work";

/// What a subagent or a delegated thread is told instead of a brief.
pub const BRIEF_FOR_OWNER: &str =
    "briefs are for sessions the owner opened: your task brief carries what you need";

/// Cursor sends its native agent-… id to the Claude-compatible hook. That prefix is
/// present in both owner and child sessions. Never infer ownership from its shape
/// or from a parent process's environment. A missing or ambiguous link can be
/// retried on the next prompt because the hook has not claimed its marker yet.
/// None also for a session that T3 only took over: its record says nothing of who opened it.
fn native_opener(db: &Path, id: &str) -> Option<Opener> {
    let conn = open_t3(db)?;
    let mut stmt = conn
        .prepare(
            "SELECT DISTINCT p.thread_id, json_extract(t.payload_json, '$.createdBy')
         FROM orchestration_v2_projection_provider_threads p
         LEFT JOIN orchestration_v2_projection_threads t USING(thread_id)
         WHERE json_extract(p.payload_json, '$.nativeThreadRef.nativeId') IN (?1, ?2)
         LIMIT 2",
        )
        .ok()?;
    let alternate = id
        .strip_prefix("agent-")
        .map(str::to_owned)
        .unwrap_or_else(|| format!("agent-{id}"));
    let mut rows = stmt.query([id, &alternate]).ok()?;
    let row = rows.next().ok()??;
    let facts = ThreadFacts {
        thread_id: row.get::<_, Option<String>>(0).ok()?.unwrap_or_default(),
        created_by: row.get(1).ok()?,
    };
    let ambiguous = rows.next().ok()?.is_some();
    match opened_by(&facts) {
        _ if ambiguous => Some(Opener::Unknown),
        Some("owner") => Some(Opener::Owner),
        Some(_) => Some(Opener::Agent),
        None if facts.made_by_t3() => None,
        None => Some(Opener::Unknown),
    }
}

pub fn current() -> Opener {
    for_hook(None)
}

/// Hook input can carry the only identity available to the subprocess.
pub(crate) fn for_hook(session_id: Option<&str>) -> Opener {
    let env = |key: &str| {
        std::env::var(key)
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    let db = match env("T3CODE_STATE_DB") {
        Some(path) => Some(std::path::PathBuf::from(path)),
        None => env("HOME")
            .map(|home| std::path::PathBuf::from(home).join(".t3/userdata/statev2.sqlite")),
    };
    let process = opener(&env, db.as_deref());
    if process == Opener::Agent {
        return process;
    }
    let session = env("REQALL_SESSION");
    let claude = env("CLAUDE_CODE_SESSION_ID");
    let codex = env("CODEX_THREAD_ID");
    let mut result = process;
    for id in [
        session_id,
        session.as_deref(),
        claude.as_deref(),
        codex.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .filter(|s| !s.is_empty())
    {
        match db.as_deref().and_then(|db| native_opener(db, id)) {
            Some(Opener::Owner) => result = Opener::Owner,
            // An ambiguous native id must not inherit the parent process's identity.
            Some(Opener::Agent | Opener::Unknown) => return Opener::Agent,
            None if id.starts_with("agent-") => return Opener::Agent,
            None => {} // Ordinary terminal sessions need no T3 record.
        }
    }
    result
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    pub(crate) const UUID: &str = "11111111-1111-4111-8111-111111111111";
    pub(crate) const DELEGATED: &str = "thread:delegated-task:command%3Amcp%3A11111111-1111-4111-8111-111111111111%3Adelegate-task%3A22222222-2222-4222-8222-222222222222";

    fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |key| {
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.to_string())
        }
    }
    /// A T3 state file with the two tables this module reads.
    pub(crate) fn t3_db(dir: &Path, threads: &[(&str, &str)], natives: &[(&str, &str)]) -> PathBuf {
        let path = dir.join("statev2.sqlite");
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE orchestration_v2_projection_threads (thread_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL);
                            CREATE TABLE orchestration_v2_projection_provider_threads (provider_thread_id TEXT PRIMARY KEY, thread_id TEXT, payload_json TEXT NOT NULL);").unwrap();
        for (id, by) in threads {
            conn.execute(
                "INSERT INTO orchestration_v2_projection_threads VALUES (?1, ?2)",
                (id, serde_json::json!({"createdBy": by}).to_string()),
            )
            .unwrap();
        }
        for (i, (thread, native)) in natives.iter().enumerate() {
            conn.execute(
                "INSERT INTO orchestration_v2_projection_provider_threads VALUES (?1, ?2, ?3)",
                (
                    format!("p{i}"),
                    thread,
                    serde_json::json!({"nativeThreadRef": {"nativeId": native}}).to_string(),
                ),
            )
            .unwrap();
        }
        path
    }

    #[test]
    fn a_delegated_id_has_the_parent_and_the_child_in_it() {
        assert_eq!(DELEGATED.chars().count(), 129);
    }

    #[test]
    fn t3s_own_record_decides() {
        let dir = tempfile::tempdir().unwrap();
        // Recorded against their shape on purpose: the record wins.
        let db = t3_db(dir.path(), &[(UUID, "agent"), (DELEGATED, "user")], &[]);
        assert_eq!(
            opener(&env_of(&[("T3CODE_THREAD_ID", UUID)]), Some(&db)),
            Opener::Agent
        );
        assert_eq!(
            opener(&env_of(&[("T3CODE_THREAD_ID", DELEGATED)]), Some(&db)),
            Opener::Owner
        );
    }

    /// T3's own server is its third creator. It imports terminal sessions, holds the threads of
    /// its first version, and starts the steps of a workflow.
    #[test]
    fn what_t3_made_itself_is_an_agents_only_when_a_workflow_started_it() {
        let dir = tempfile::tempdir().unwrap();
        const IMPORTED: &str = "import:claudeAgent:a4c123b1-612d-4d27-82d1-371c17149d43";
        const STEP: &str = "workflow:5e9c";
        let made = [UUID, IMPORTED, STEP];
        let db = t3_db(
            dir.path(),
            &made.map(|id| (id, "system")),
            &[(UUID, "first"), (IMPORTED, "mine"), (STEP, "step")],
        );
        let inside = |thread: &str| {
            let env = |key: &str| (key == "T3CODE_THREAD_ID").then(|| thread.to_owned());
            opener(&env, Some(&db))
        };
        let expected = [Opener::Owner, Opener::Unknown, Opener::Agent];
        assert_eq!(made.map(inside), expected);
        // Where only the session's own id finds the thread. One that has none is not cleared.
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            r#"INSERT INTO orchestration_v2_projection_provider_threads
               VALUES ('p9', NULL, '{"nativeThreadRef": {"nativeId": "no thread"}}')"#,
        )
        .unwrap();
        let found = ["first", "mine", "step", "no thread"].map(|id| native_opener(&db, id));
        let (agent, unknown) = (Some(Opener::Agent), Some(Opener::Unknown));
        assert_eq!(found, [None, None, agent, unknown]);
        // What a push tells the hive.
        let sessions = t3_sessions(&db);
        let told = ["first", "mine", "step"].map(|id| opened_by(&sessions[id]));
        assert_eq!(told, [None, None, Some("agent")]);
    }

    #[test]
    fn without_the_record_the_ids_shape_decides() {
        assert_eq!(
            opener(&env_of(&[("T3CODE_THREAD_ID", UUID)]), None),
            Opener::Owner
        );
        assert_eq!(
            opener(&env_of(&[("T3CODE_THREAD_ID", DELEGATED)]), None),
            Opener::Agent
        );
        assert_eq!(
            opener(
                &env_of(&[("T3CODE_THREAD_ID", "0123456789abcdef0123456789abcdef")]),
                None
            ),
            Opener::Agent
        );
        let missing = Path::new("/nonexistent/statev2.sqlite");
        assert_eq!(
            opener(&env_of(&[("T3CODE_THREAD_ID", UUID)]), Some(missing)),
            Opener::Owner
        );
    }

    #[test]
    fn a_blind_seat_is_never_the_owner() {
        assert_eq!(
            opener(
                &env_of(&[("T3CODE_THREAD_ID", UUID), ("REQALL_BLIND", "1")]),
                None
            ),
            Opener::Agent
        );
    }

    #[test]
    fn outside_t3_a_terminal_is_the_owners_and_the_rest_is_not_known() {
        assert_eq!(
            opener(
                &env_of(&[("CLAUDECODE", "1"), ("CLAUDE_CODE_ENTRYPOINT", "cli")]),
                None
            ),
            Opener::Owner
        );
        assert_eq!(
            opener(
                &env_of(&[("CLAUDECODE", "1"), ("CLAUDE_CODE_ENTRYPOINT", "sdk-cli")]),
                None
            ),
            Opener::Unknown
        );
        assert_eq!(
            opener(&env_of(&[("CODEX_THREAD_ID", "x")]), None),
            Opener::Unknown
        );
        assert_eq!(opener(&env_of(&[]), None), Opener::Owner);
    }

    #[test]
    fn a_transcript_finds_its_thread_under_each_harnesss_spelling() {
        let dir = tempfile::tempdir().unwrap();
        let db = t3_db(
            dir.path(),
            &[(UUID, "user"), ("t-cursor", "agent"), ("t-codex", "user")],
            &[
                (UUID, "a4c123b1-612d-4d27-82d1-371c17149d43"),
                ("t-cursor", "agent-9536b321-6fda-4eeb-8975-729fae923d5a"),
                ("t-codex", "4fd12aab-fe22-78f2-819e-9cb0eb53f169"),
            ],
        );
        let map = t3_sessions(&db);
        let claude = t3_facts_for(&map, "a4c123b1-612d-4d27-82d1-371c17149d43").unwrap();
        assert_eq!(
            (claude.thread_id.as_str(), opened_by(claude)),
            (UUID, Some("owner"))
        );
        assert_eq!(
            t3_facts_for(&map, "9536b321-6fda-4eeb-8975-729fae923d5a")
                .unwrap()
                .thread_id,
            "t-cursor"
        );
        assert_eq!(
            t3_facts_for(
                &map,
                "rollout-2026-12-09T10-00-00-4fd12aab-fe22-78f2-819e-9cb0eb53f169"
            )
            .unwrap()
            .thread_id,
            "t-codex"
        );
        // Codex goes on in a second file once a thread was taken back to an earlier turn, and
        // puts another id behind the thread's.
        let reverted = "rollout-2026-12-09T11-00-00-4fd12aab-fe22-78f2-819e-9cb0eb53f169_47ccf25e-c84d-78db-8c74-254770f58904";
        assert_eq!(t3_facts_for(&map, reverted).unwrap().thread_id, "t-codex");
        assert!(t3_facts_for(&map, "unknown").is_none());
    }
}
