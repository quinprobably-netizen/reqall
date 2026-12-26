//! The read log: every read an agent made of the hive (a recall, a session search, file history, a brief),
//! with what was asked and what came back. A table in `hive.db`, so it travels with the
//! nightly backup.

use rusqlite::{Row, params};
use serde::{Deserialize, Serialize};

use crate::validate::{has_invisible_control, has_secret};
use crate::{Author, Principal, Result, Store};

/// The most rows one page of the log holds.
pub const MAX_READS_PAGE: usize = 500;
/// A query is stored cut to this many characters.
pub const MAX_QUERY_CHARS: usize = 300;
/// Stored in place of a query that looks like a secret or holds hidden characters.
pub const QUERY_WITHHELD: &str = "[withheld]";

/// One row of the log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadEntry {
    pub id: i64,
    pub ts: i64,
    pub principal: Principal,
    pub machine: String,
    pub session: Option<String>,
    /// `recall`, `session_search`, `file_history` or `brief`.
    pub op: String,
    pub query: Option<String>,
    pub scope: Option<String>,
    /// For a brief: the name or alias found in the first message.
    pub matched: Option<String>,
    /// Memory ids (recall, brief, file history) or `session_turns` ids (session search).
    pub ids: Vec<i64>,
    /// `harness/session_id@machine` of each session a brief pointed at.
    pub sessions: Vec<String>,
    /// Characters handed over.
    pub chars: i64,
}

/// A read to log.
#[derive(Debug, Clone, Copy, Default)]
pub struct NewRead<'a> {
    pub op: &'a str,
    pub query: Option<&'a str>,
    pub scope: Option<&'a str>,
    pub matched: Option<&'a str>,
    pub ids: &'a [i64],
    pub sessions: &'a [String],
    pub chars: usize,
}

/// Counts over the log since a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadStats {
    pub recalls: i64,
    /// Recalls that returned nothing.
    pub empty_recalls: i64,
    /// Briefs built for a scope.
    pub briefs: i64,
    /// Briefs that named no scope: the one line telling the agent to run `reqall brief`.
    pub nudges: i64,
    /// Live notes that nothing replaces.
    pub live_notes: i64,
    /// Of those, the ones no recall or brief returned in the window.
    pub never_returned: i64,
}

/// The four numbers of a window, from `since` (Unix seconds).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChecksReply {
    /// Main sessions the owner opened since `since` (parent NULL, opened_by 'owner', not purged).
    pub owner_sessions: i64,
    /// Of those, the ones for which a brief with a scope was logged (by thread or by session id).
    pub briefed: i64,
    /// The owner's sessions with six or more turns.
    pub owner_sessions_6: i64,
    /// Of those, the ones with a live handoff.
    pub with_handoff: i64,
    /// Briefs with a scope logged since `since`, and the nudges (no scope).
    pub briefs: i64,
    pub nudges: i64,
    /// Ids handed over in a brief since `since` whose note is below agent trust. Must be empty.
    pub low_trust_in_briefs: Vec<i64>,
    /// Main sessions since `since` whose opener is not known: left out of the two rates.
    pub unknown_opener: i64,
}

/// What is stored of a query: nothing that looks like a secret or hides characters, and at
/// most `MAX_QUERY_CHARS` characters.
fn stored_query(q: &str) -> String {
    if has_secret(q) || has_invisible_control(q) {
        return QUERY_WITHHELD.to_owned();
    }
    q.chars().take(MAX_QUERY_CHARS).collect()
}

const READ_COLUMNS: &str =
    "id, ts, principal, machine, session, op, query, scope, matched, ids, sessions, chars";

fn read_from_row(row: &Row<'_>) -> rusqlite::Result<ReadEntry> {
    let json_list = |i: usize| -> rusqlite::Result<String> { row.get(i) };
    let bad = |i: usize, e: serde_json::Error| {
        rusqlite::Error::FromSqlConversionFailure(i, rusqlite::types::Type::Text, Box::new(e))
    };
    let ids: Vec<i64> = serde_json::from_str(&json_list(9)?).map_err(|e| bad(9, e))?;
    let sessions: Vec<String> = serde_json::from_str(&json_list(10)?).map_err(|e| bad(10, e))?;
    Ok(ReadEntry {
        id: row.get(0)?,
        ts: row.get(1)?,
        principal: row.get(2)?,
        machine: row.get(3)?,
        session: row.get(4)?,
        op: row.get(5)?,
        query: row.get(6)?,
        scope: row.get(7)?,
        matched: row.get(8)?,
        ids,
        sessions,
        chars: row.get(11)?,
    })
}

impl Store {
    /// Appends one read, by `by`, at `now`. Answers the row's id.
    pub fn log_read(&mut self, by: &Author, read: &NewRead<'_>, now: i64) -> Result<i64> {
        self.conn().execute(
            "INSERT INTO read_log (ts, principal, machine, session, op, query, scope, matched, \
                                   ids, sessions, chars) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                now,
                by.principal,
                by.machine,
                by.session,
                read.op,
                read.query.map(stored_query),
                read.scope.map(stored_query),
                read.matched.map(stored_query),
                serde_json::to_string(read.ids)?,
                serde_json::to_string(read.sessions)?,
                i64::try_from(read.chars).unwrap_or(i64::MAX),
            ],
        )?;
        Ok(self.conn().last_insert_rowid())
    }

    /// Rows with an id below `before_id` (None: from the newest), newest first, at most
    /// `limit` (clamped to `MAX_READS_PAGE`).
    pub fn reads_page(&self, before_id: Option<i64>, limit: usize) -> Result<Vec<ReadEntry>> {
        let limit = limit.min(MAX_READS_PAGE) as i64;
        let sql =
            format!("SELECT {READ_COLUMNS} FROM read_log WHERE id < ?1 ORDER BY id DESC LIMIT ?2");
        let mut stmt = self.conn().prepare(&sql)?;
        let rows = stmt.query_map(params![before_id.unwrap_or(i64::MAX), limit], read_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Counts over rows with `ts >= since`. `never_returned`: live, unreplaced notes whose id
    /// is in no recall, file history or brief row since then.
    pub fn read_stats(&self, since: i64) -> Result<ReadStats> {
        let count =
            |sql: &str| -> Result<i64> { Ok(self.conn().query_row(sql, [since], |r| r.get(0))?) };
        const LIVE: &str = "FROM memories m WHERE m.deleted = 0 AND NOT EXISTS \
             (SELECT 1 FROM memories r WHERE r.supersedes = m.id AND r.deleted = 0)";
        Ok(ReadStats {
            recalls: count("SELECT count(*) FROM read_log WHERE ts >= ?1 AND op = 'recall'")?,
            empty_recalls: count(
                "SELECT count(*) FROM read_log WHERE ts >= ?1 AND op = 'recall' \
                 AND json_array_length(ids) = 0",
            )?,
            briefs: count(
                "SELECT count(*) FROM read_log WHERE ts >= ?1 AND op = 'brief' \
                 AND scope IS NOT NULL",
            )?,
            nudges: count(
                "SELECT count(*) FROM read_log WHERE ts >= ?1 AND op = 'brief' AND scope IS NULL",
            )?,
            live_notes: count(&format!("SELECT count(*) {LIVE} AND ?1 = ?1"))?,
            never_returned: count(&format!(
                "SELECT count(*) {LIVE} AND m.id NOT IN \
                 (SELECT j.value FROM read_log l, json_each(l.ids) j \
                  WHERE l.ts >= ?1 AND l.op IN ('recall', 'brief', 'file_history'))"
            ))?,
        })
    }

    /// The four numbers since `since`. A session's time is `coalesce(first_ts, uploaded)`.
    /// A brief counts for a session when the log's session string is that session's thread or
    /// its own id on the same machine (Cursor hooks add agent- to the archive id).
    /// Ids below agent trust are the note ids a brief handed over, each once,
    /// lowest id first.
    pub fn checks(&self, since: i64) -> Result<ChecksReply> {
        let count =
            |sql: &str| -> Result<i64> { Ok(self.conn().query_row(sql, [since], |r| r.get(0))?) };
        const MAIN: &str = "parent IS NULL AND purged = 0 AND coalesce(first_ts, uploaded) >= ?1";
        let owner_sessions = count(&format!(
            "SELECT count(*) FROM sessions WHERE {MAIN} AND opened_by = 'owner'"
        ))?;
        // The log is gone through once, not again for each session.
        let briefed = count(
            "WITH briefed AS MATERIALIZED ( \
               SELECT DISTINCT machine, session FROM read_log \
               WHERE ts >= ?1 AND op = 'brief' AND scope IS NOT NULL AND session IS NOT NULL) \
             SELECT count(*) FROM sessions s \
             WHERE s.parent IS NULL AND s.purged = 0 AND s.opened_by = 'owner' \
               AND coalesce(s.first_ts, s.uploaded) >= ?1 \
               AND ((s.machine, s.thread) IN briefed OR (s.machine, s.session_id) IN briefed \
                    OR (s.harness = 'cursor' \
                        AND (s.machine, 'agent-' || s.session_id) IN briefed))",
        )?;
        let owner_sessions_6 = count(&format!(
            "SELECT count(*) FROM sessions WHERE {MAIN} AND opened_by = 'owner' AND turns >= 6"
        ))?;
        let with_handoff = count(&format!(
            "SELECT count(*) FROM sessions WHERE {MAIN} AND opened_by = 'owner' \
             AND turns >= 6 AND handoff IS NOT NULL"
        ))?;
        let unknown_opener = count(&format!(
            "SELECT count(*) FROM sessions WHERE {MAIN} AND opened_by IS NULL"
        ))?;
        let stats = self.read_stats(since)?;
        // The same here: joined, the log was gone through again for each note of low trust.
        let mut stmt = self.conn().prepare(
            "SELECT id FROM memories WHERE trust IN ('web', 'local-model') AND id IN \
               (SELECT j.value FROM read_log l, json_each(l.ids) j \
                WHERE l.ts >= ?1 AND l.op = 'brief') \
             ORDER BY id",
        )?;
        let rows = stmt.query_map([since], |r| r.get(0))?;
        let low_trust_in_briefs = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(ChecksReply {
            owner_sessions,
            briefed,
            owner_sessions_6,
            with_handoff,
            briefs: stats.briefs,
            nudges: stats.nudges,
            low_trust_in_briefs,
            unknown_opener,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Kind, NewMemory, Trust};

    /// Each of the owner's sessions, and each note below agent trust, went through every read
    /// since then, while the hive kept everybody waiting: twice the use took four times as long.
    #[test]
    fn the_checks_of_a_busy_month_are_counted_at_once() {
        let s = Store::open_in_memory().unwrap();
        s.conn()
            .execute_batch(
                "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 2000) \
                 INSERT INTO memories (text, kind, tags, principal, machine, source, trust, \
                                       created, updated, content_hash, simhash) \
                 SELECT 'a note', 'fact', '', 'gemma', 'station', 'conversation', 'local-model', \
                        1000, 1000, '', 0 FROM n; \
                 WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 20000) \
                 INSERT INTO read_log \
                 (ts, principal, machine, session, op, scope, ids, sessions, chars) \
                 SELECT 1000, 'claude', 'station', 's' || i, 'brief', 'reqall', '[7,3]', '[]', 0 FROM n; \
                 WITH RECURSIVE n(i) AS (SELECT 19001 UNION ALL SELECT i + 1 FROM n WHERE i < 21000) \
                 INSERT INTO sessions (harness, session_id, machine, first_ts, opened_by) \
                 SELECT 'claude', 's' || i, 'station', 1000, 'owner' FROM n;",
            )
            .unwrap();
        let started = std::time::Instant::now();
        let checks = s.checks(0).unwrap();
        assert_eq!((checks.owner_sessions, checks.briefed), (2000, 1000));
        assert_eq!(checks.low_trust_in_briefs, [3, 7]);
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
    }

    #[test]
    fn a_read_is_stored_whole_and_paged_newest_first() {
        let mut s = Store::open_in_memory().unwrap();
        let by = Author {
            principal: Principal::claude(),
            machine: "station".into(),
            session: Some("t-1".into()),
        };
        let first = s
            .log_read(
                &by,
                &NewRead {
                    op: "recall",
                    query: Some("vault design"),
                    scope: Some("reqall"),
                    ids: &[4, 9],
                    chars: 310,
                    ..NewRead::default()
                },
                100,
            )
            .unwrap();
        let second = s
            .log_read(
                &by,
                &NewRead {
                    op: "brief",
                    scope: Some("reqall"),
                    matched: Some("the hive"),
                    ids: &[12],
                    sessions: &["claude/c5@station".to_string()],
                    chars: 1_200,
                    ..NewRead::default()
                },
                200,
            )
            .unwrap();
        let page = s.reads_page(None, 10).unwrap();
        assert_eq!(
            page.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![second, first]
        );
        assert_eq!(
            (
                page[1].query.as_deref(),
                page[1].scope.as_deref(),
                &page[1].ids,
                page[1].chars
            ),
            (Some("vault design"), Some("reqall"), &vec![4, 9], 310)
        );
        assert_eq!(
            (
                page[0].matched.as_deref(),
                &page[0].sessions,
                page[0].session.as_deref()
            ),
            (
                Some("the hive"),
                &vec!["claude/c5@station".to_string()],
                Some("t-1")
            )
        );
        assert_eq!(
            s.reads_page(Some(second), 10)
                .unwrap()
                .iter()
                .map(|r| r.id)
                .collect::<Vec<_>>(),
            vec![first]
        );
    }

    #[test]
    fn a_query_that_looks_like_a_secret_is_not_kept_and_a_long_one_is_cut() {
        let mut s = Store::open_in_memory().unwrap();
        let by = Author {
            principal: Principal::claude(),
            machine: "m".into(),
            session: None,
        };
        s.log_read(
            &by,
            &NewRead {
                op: "recall",
                query: Some("sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"),
                ids: &[],
                ..NewRead::default()
            },
            1,
        )
        .unwrap();
        let long = "word ".repeat(100);
        s.log_read(
            &by,
            &NewRead {
                op: "recall",
                query: Some(&long),
                ids: &[],
                ..NewRead::default()
            },
            2,
        )
        .unwrap();
        let page = s.reads_page(None, 10).unwrap();
        assert_eq!(page[1].query.as_deref(), Some(QUERY_WITHHELD));
        assert_eq!(
            page[0].query.as_ref().unwrap().chars().count(),
            MAX_QUERY_CHARS
        );
    }

    #[test]
    fn stats_count_empty_recalls_and_notes_never_returned() {
        let mut s = Store::open_in_memory().unwrap();
        let by = Author {
            principal: Principal::claude(),
            machine: "m".into(),
            session: None,
        };
        let mk = |s: &mut Store, text: &str| {
            s.insert(
                &NewMemory {
                    text: text.into(),
                    kind: Kind::Fact,
                    tags: vec![],
                    scope: None,
                    source: "conversation".into(),
                    supersedes: None,
                    private: false,
                },
                &by,
                Trust::Agent,
                None,
                50,
            )
            .unwrap()
        };
        let (a, b) = (mk(&mut s, "note a"), mk(&mut s, "note b"));
        let read = |op, query, ids| NewRead {
            op,
            query,
            ids,
            ..NewRead::default()
        };
        let (only_a, only_b) = ([a], [b]);
        s.log_read(&by, &read("recall", Some("a"), &only_a), 100)
            .unwrap();
        s.log_read(&by, &read("recall", Some("zzz"), &[]), 100)
            .unwrap();
        s.log_read(&by, &read("brief", None, &[]), 100).unwrap();
        // Before the window.
        s.log_read(&by, &read("recall", Some("b"), &only_b), 10)
            .unwrap();
        assert_eq!(
            s.read_stats(60).unwrap(),
            ReadStats {
                recalls: 2,
                empty_recalls: 1,
                briefs: 0,
                nudges: 1,
                live_notes: 2,
                never_returned: 1
            }
        );
        s.log_read(&by, &read("file_history", None, &only_b), 101)
            .unwrap();
        assert_eq!(s.read_stats(60).unwrap().never_returned, 0);
    }

    #[test]
    fn cursor_coverage_requires_the_same_machine_and_harness() {
        use crate::brief::fixtures::*;
        let mut s = Store::open_in_memory().unwrap();
        for id in ["a", "b", "c", "d"] {
            session(
                &mut s,
                id,
                Some("reqall"),
                Some(if id == "d" { "agent" } else { "owner" }),
                "what happened in reqall",
                7,
                NOW,
            );
            let mut by = who(Principal::claude(), &format!("agent-{id}"));
            if id == "b" {
                by.machine = "another".into();
            }
            s.log_read(
                &by,
                &NewRead {
                    op: "brief",
                    scope: Some("reqall"),
                    ..NewRead::default()
                },
                NOW,
            )
            .unwrap();
        }
        s.conn()
            .execute(
                "UPDATE sessions SET harness='cursor' WHERE session_id!='c'",
                [],
            )
            .unwrap();
        let checks = s.checks(NOW - DAY).unwrap();
        assert_eq!((checks.owner_sessions, checks.briefed), (3, 1));
    }

    #[test]
    fn the_rates_count_only_sessions_the_owner_opened() {
        use crate::brief::fixtures::*;
        let mut s = Store::open_in_memory().unwrap();
        session(
            &mut s,
            "c1",
            Some("reqall"),
            Some("owner"),
            "look at reqall",
            9,
            NOW,
        ); // briefed, handoff
        session(&mut s, "c2", None, Some("owner"), "is it working", 7, NOW); // nudged only, no handoff
        session(
            &mut s,
            "c3",
            Some("reqall"),
            Some("owner"),
            "quick question on reqall",
            2,
            NOW,
        ); // briefed, short
        session(
            &mut s,
            "c4",
            Some("reqall"),
            Some("agent"),
            "a task brief",
            40,
            NOW,
        );
        session(&mut s, "c5", None, None, "opener not known", 8, NOW);
        session(
            &mut s,
            "c6",
            Some("reqall"),
            Some("owner"),
            "long ago",
            9,
            NOW - 30 * DAY,
        );
        let h = ho(&mut s, "reqall", "t-c1", "the work of c1", NOW);
        let low = note(
            &mut s,
            Principal::gemma(),
            Kind::Fact,
            Some("reqall"),
            "a local model's fact",
            NOW,
        );
        let brief = |s: &mut Store, session: &str, scope: Option<&str>, ids: &[i64]| {
            s.log_read(
                &who(Principal::claude(), session),
                &NewRead {
                    op: "brief",
                    scope,
                    ids,
                    ..NewRead::default()
                },
                NOW,
            )
            .unwrap();
        };
        brief(&mut s, "t-c1", Some("reqall"), &[h]);
        brief(&mut s, "t-c2", None, &[]);
        brief(&mut s, "c3", Some("reqall"), &[h, low]); // logged under the session's own id
        brief(&mut s, "t-c4", Some("reqall"), &[h]);
        assert_eq!(
            s.checks(NOW - 14 * DAY).unwrap(),
            ChecksReply {
                owner_sessions: 3,
                briefed: 2,
                owner_sessions_6: 2,
                with_handoff: 1,
                briefs: 3,
                nudges: 1,
                low_trust_in_briefs: vec![low],
                unknown_opener: 1,
            }
        );
    }

    #[test]
    fn a_subagent_and_a_purged_session_are_left_out_of_the_rates() {
        use crate::brief::fixtures::*;
        let mut s = Store::open_in_memory().unwrap();
        session(
            &mut s,
            "c1",
            Some("reqall"),
            Some("owner"),
            "look at reqall",
            9,
            NOW,
        );
        session(
            &mut s,
            "child",
            Some("reqall"),
            Some("owner"),
            "a subagent",
            9,
            NOW,
        );
        session(
            &mut s,
            "gone",
            Some("reqall"),
            Some("owner"),
            "purged",
            9,
            NOW,
        );
        s.conn()
            .execute(
                "UPDATE sessions SET parent = 'c1' WHERE session_id = 'child'",
                [],
            )
            .unwrap();
        s.conn()
            .execute(
                "UPDATE sessions SET purged = 1 WHERE session_id = 'gone'",
                [],
            )
            .unwrap();
        assert_eq!(s.checks(NOW - 14 * DAY).unwrap().owner_sessions, 1);
    }
}
