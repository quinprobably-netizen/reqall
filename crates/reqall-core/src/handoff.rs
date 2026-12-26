//! A session's handoffs: one live note per scope, replaced as the work in that scope goes on.
//!
//! The agent writes one when a piece of work is done and replaces it as the session goes on
//! in that scope, so the latest there stands. A handoff for another scope is a second note,
//! not a replacement. No model writes one. A subagent does not either: that check lives with
//! the CLI and the MCP tool, which see who opened the session.

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::ops::OpError;
use crate::recall::VISIBLE_AND_LIVE;
use crate::store::{MEMORY_COLUMNS, memory_from_row};
use crate::{
    Author, Denied, Kind, Memory, NewMemory, Principal, Rejection, Result, Store, Trust, validate,
};

/// The most handoffs one `Handoffs` answer holds.
pub const MAX_HANDOFFS: usize = 20;

/// What the handoff tool is given. Blank parts are left out of the note.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewHandoff {
    pub scope: String,
    pub worked_on: String,
    #[serde(default)]
    pub decided: String,
    #[serde(default)]
    pub changed: String,
    #[serde(default)]
    pub open: String,
    /// Paths, commits and URLs the next session should read: pointers, not copies.
    #[serde(default)]
    pub read_first: Vec<String>,
    #[serde(default)]
    pub skills: Vec<String>,
}

/// What saving a handoff did: the new note, and the one it replaced when there was one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffSaved {
    pub id: i64,
    pub replaced: Option<i64>,
}

/// The note's text: one line per part that is not blank, each part's whitespace collapsed.
pub fn render_handoff(h: &NewHandoff) -> String {
    let mut lines = Vec::new();
    let mut push = |label: &str, value: &str| {
        let value = collapse(value);
        if !value.is_empty() {
            lines.push(format!("{label}: {value}"));
        }
    };
    push("Worked on", &h.worked_on);
    push("Decided", &h.decided);
    push("Changed", &h.changed);
    push("Left open", &h.open);
    let read_first = join_parts(&h.read_first, "; ");
    if !read_first.is_empty() {
        lines.push(format!("Read first: {read_first}"));
    }
    let skills = join_parts(&h.skills, ", ");
    if !skills.is_empty() {
        lines.push(format!("Skills: {skills}"));
    }
    lines.join("\n")
}

/// Every run of whitespace becomes one space, and the ends are dropped.
fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The parts that are not blank, collapsed, joined by `sep`.
fn join_parts(parts: &[String], sep: &str) -> String {
    parts
        .iter()
        .map(|part| collapse(part))
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(sep)
}

/// Saves the session's handoff for its scope, in place of that scope's earlier one when there
/// is one.
///
/// Refuses a call with no session, a writer below agent trust, a blank "worked on", a rendered
/// note over 1,500 characters, and everything [`validate::check`] refuses. The note is stored
/// with kind `handoff`, source `handoff`, tag `handoff`, at the writer's trust, never private.
/// It does not go through `remember`: a handoff is not folded into a duplicate, and `remember`
/// refuses the kind. A live handoff of another scope is left as it is.
pub fn handoff(
    store: &mut Store,
    h: &NewHandoff,
    author: &Author,
    now: i64,
) -> Result<HandoffSaved, OpError> {
    let session = author
        .session
        .as_deref()
        .map(str::trim)
        .filter(|session| !session.is_empty())
        .ok_or(OpError::Rejected(Rejection::NoSession))?
        .to_owned();
    if author.principal.trust() < Trust::Agent {
        return Err(OpError::Forbidden(Denied::HandoffNotAgent));
    }
    if collapse(&h.worked_on).is_empty() {
        return Err(Rejection::Empty.into());
    }
    let scope = h.scope.trim().to_owned();
    if scope.is_empty() {
        return Err(Rejection::BadScope.into());
    }
    let memory = NewMemory {
        text: render_handoff(h),
        kind: Kind::Handoff,
        tags: vec!["handoff".into()],
        scope: Some(scope.clone()),
        source: "handoff".into(),
        supersedes: None,
        private: false,
    };
    validate::check(&memory)?;

    // A note this session already replaced across scopes has to be live again before the
    // lookup, or the new handoff would not stand in for it and the old one would stay hidden.
    store.link_handoffs(&session)?;
    let trust = author.principal.trust();
    let live = live_passes(store, &session, &scope)?;
    // The same rule `remember` uses: a write may not replace a note of higher trust.
    if live.first().is_some_and(|newest| trust < newest.trust) {
        return Err(OpError::Forbidden(Denied::ReplaceHigherTrust));
    }
    // One of each trust may be live: `relink_handoffs` puts the same one behind this.
    let previous = live
        .iter()
        .filter(|m| m.trust <= trust)
        .max_by_key(|m| m.trust);
    if previous.is_some_and(|m| m.private) {
        return Err(OpError::Forbidden(Denied::SharedReplacesPrivate));
    }
    let replaced = previous.map(|m| m.id);
    let memory = NewMemory {
        supersedes: replaced,
        ..memory
    };
    let stored = Author {
        session: Some(session.clone()),
        ..author.clone()
    };
    // A handoff has no review date, so `stale` never returns one.
    let id = store.insert(&memory, &stored, trust, None, now)?;
    // The links were put right above; just refresh the session pointer.
    link_session(store.conn(), &session)?;
    Ok(HandoffSaved { id, replaced })
}

/// The session's live handoffs in `scope`, newest first: kind `handoff`, not deleted, not
/// replaced.
fn live_passes(store: &Store, session: &str, scope: &str) -> Result<Vec<Memory>> {
    let mut stmt = store.conn().prepare(&format!(
        "SELECT {MEMORY_COLUMNS} FROM memories \
         WHERE session = ?1 AND kind = ?2 AND deleted = 0 AND trim(scope) = ?3 \
           AND NOT EXISTS (SELECT 1 FROM memories newer \
                           WHERE newer.supersedes = memories.id AND newer.deleted = 0) \
         ORDER BY created DESC, id DESC"
    ))?;
    let rows = stmt.query_map(params![session, Kind::Handoff, scope], memory_from_row)?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Keeps a session's handoffs of one scope in one chain, so only the newest is live: every
/// session's, or `session`'s. Answers how many links it changed.
///
/// A chain breaks when a note is restored or moved beside one written meanwhile. Stores from
/// before one handoff per scope also hold links across scopes. The notes of such a scope are
/// linked again in the order they were written, by id, and a link into another scope goes. A
/// note is never put in place of one of higher trust: the newest of each trust then stays live.
pub(crate) fn relink_handoffs(conn: &rusqlite::Connection, session: Option<&str>) -> Result<usize> {
    struct Pass {
        id: i64,
        session: String,
        scope: String,
        trust: Trust,
        supersedes: Option<i64>,
        live: bool,
        crosses: bool,
    }
    let passes: Vec<Pass> = {
        // A note behind a pass of another scope counts as live: that link is about to go.
        let mut stmt = conn.prepare(
            "SELECT m.id, m.session, trim(m.scope), m.trust, m.supersedes, \
                    NOT EXISTS (SELECT 1 FROM memories newer \
                                WHERE newer.supersedes = m.id AND newer.deleted = 0 \
                                  AND NOT (newer.kind = ?1 AND newer.session IS m.session \
                                           AND coalesce(trim(newer.scope), '') \
                                               NOT IN ('', trim(m.scope)))), \
                    EXISTS (SELECT 1 FROM memories o \
                            WHERE o.id = m.supersedes AND o.kind = ?1 AND o.deleted = 0 \
                              AND o.session = m.session AND trim(o.scope) != '' \
                              AND trim(o.scope) != trim(m.scope)) \
             FROM memories m \
             WHERE m.kind = ?1 AND m.deleted = 0 AND m.session != '' AND trim(m.scope) != '' \
               AND (?2 IS NULL OR m.session = ?2) \
             ORDER BY m.session, trim(m.scope), m.id",
        )?;
        let rows = stmt.query_map(params![Kind::Handoff, session], |row| {
            Ok(Pass {
                id: row.get(0)?,
                session: row.get(1)?,
                scope: row.get(2)?,
                trust: row.get(3)?,
                supersedes: row.get(4)?,
                live: row.get(5)?,
                crosses: row.get(6)?,
            })
        })?;
        rows.collect::<rusqlite::Result<_>>()?
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or(0);
    let principal = Principal::parse("reqall").expect("valid migration principal");
    let mut changed = 0;
    let mut affected = std::collections::BTreeSet::new();
    for chain in passes.chunk_by(|a, b| a.session == b.session && a.scope == b.scope) {
        if chain.iter().filter(|p| p.live).count() < 2 && !chain.iter().any(|p| p.crosses) {
            continue;
        }
        let mut newest = std::collections::BTreeMap::new();
        for pass in chain {
            let trust = newest.range(..=pass.trust).next_back().map(|(&t, _)| t);
            let target = match trust.and_then(|t| newest.remove(&t)) {
                Some(older) => Some(older),
                None if pass.crosses => None,
                None => pass.supersedes,
            };
            newest.insert(pass.trust, pass.id);
            if target == pass.supersedes {
                continue;
            }
            conn.execute(
                "UPDATE memories SET supersedes = ?2 WHERE id = ?1",
                params![pass.id, target],
            )?;
            crate::store::append_log(
                conn,
                now,
                &principal,
                "handoff-recover",
                &serde_json::json!({
                    "id": pass.id,
                    "cleared_supersedes": pass.supersedes,
                    "supersedes": target,
                }),
            )?;
            changed += 1;
            affected.insert(pass.session.as_str());
        }
    }
    for name in affected {
        link_session(conn, name)?;
    }
    Ok(changed)
}

impl Store {
    /// Live handoffs of `scope` the viewer may see, written at agent trust or above, newest first.
    pub fn handoffs_in(
        &self,
        scope: &str,
        limit: usize,
        viewer: &Principal,
    ) -> Result<Vec<Memory>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE {VISIBLE_AND_LIVE} AND kind = ?5 AND scope = ?3 \
               AND trust IN (?6, ?7) \
             ORDER BY created DESC, id DESC LIMIT ?4"
        );
        let mut stmt = self.conn().prepare_cached(&sql)?;
        let rows = stmt.query_map(
            params![
                viewer,
                viewer.is_owner(),
                scope,
                i64::try_from(limit).unwrap_or(i64::MAX),
                Kind::Handoff,
                Trust::Agent,
                Trust::Owner,
            ],
            memory_from_row,
        )?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Sets `sessions.handoff`, for every row `session` names, to a live handoff of that row
    /// (NULL when it has none), written under its thread or under its own id. Answers how many
    /// rows it set. Purged rows are left out.
    ///
    /// A row whose `project` is a scope with a live handoff points at that one. Otherwise it
    /// points at the newest live handoff of any scope, so a session that has handed off still
    /// counts as having one. One column cannot name every scope.
    pub fn link_handoffs(&mut self, session: &str) -> Result<usize> {
        let tx = self.conn_mut().transaction()?;
        relink_handoffs(&tx, Some(session))?;
        let changed = link_session(&tx, session)?;
        tx.commit()?;
        Ok(changed)
    }
}

pub(crate) fn link_session(conn: &rusqlite::Connection, session: &str) -> Result<usize> {
    Ok(conn.execute(
        "UPDATE sessions SET handoff = ( \
                 SELECT m.id FROM memories m \
                 WHERE m.session IN (sessions.thread, sessions.session_id) AND m.session != '' \
                   AND m.kind = ?2 AND m.deleted = 0 \
                   AND NOT EXISTS (SELECT 1 FROM memories newer \
                                   WHERE newer.supersedes = m.id AND newer.deleted = 0) \
                 ORDER BY CASE \
                     WHEN sessions.project IS NOT NULL AND m.scope IS NOT NULL \
                          AND trim(m.scope) = trim(sessions.project) THEN 0 \
                     ELSE 1 END, \
                     m.created DESC, m.id DESC \
                 LIMIT 1) \
             WHERE (sessions.thread = ?1 OR sessions.session_id = ?1) AND sessions.purged = 0",
        params![session, Kind::Handoff],
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Author, Denied, Kind, Memory, NewMemory, OpError, Principal, Rejection, Saved, SessionKey,
        Store, Trust, forget, remember, rescope, restore,
    };

    const NOW: i64 = 1_796_000_000;

    fn author(principal: Principal, session: Option<&str>) -> Author {
        Author {
            principal,
            machine: "rack".into(),
            session: session.map(str::to_owned),
        }
    }

    fn ho(scope: &str, worked_on: &str) -> NewHandoff {
        NewHandoff {
            scope: scope.into(),
            worked_on: worked_on.into(),
            decided: "Keep the vault on the Acer".into(),
            changed: "crates/reqall-hive/src/vault.rs".into(),
            open: "The NAS move".into(),
            read_first: vec![
                "docs/plans/2026-12-10-first-draft-of-the-read.md".into(),
                "commit 1a2b3c4".into(),
            ],
            skills: vec!["writing-release-notes".into()],
        }
    }

    fn key(session_id: &str) -> SessionKey {
        SessionKey {
            harness: "claude".into(),
            session_id: session_id.into(),
        }
    }

    fn ids(notes: &[Memory]) -> Vec<i64> {
        notes.iter().map(|m| m.id).collect()
    }

    #[test]
    fn a_handoff_has_the_fixed_layout() {
        assert_eq!(
            render_handoff(&ho("reqall", "Built the read log")),
            "Worked on: Built the read log\nDecided: Keep the vault on the Acer\nChanged: crates/reqall-hive/src/vault.rs\nLeft open: The NAS move\nRead first: docs/plans/2026-12-10-first-draft-of-the-read.md; commit 1a2b3c4\nSkills: writing-release-notes"
        );
        let bare = NewHandoff {
            decided: String::new(),
            changed: " ".into(),
            open: String::new(),
            read_first: vec![],
            skills: vec![],
            ..ho("reqall", "Looked at   the\nlogs")
        };
        assert_eq!(render_handoff(&bare), "Worked on: Looked at the logs");
    }

    #[test]
    fn the_latest_handoff_of_a_session_stands() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let first = handoff(&mut s, &ho("reqall", "first pass"), &a, NOW).unwrap();
        let second = handoff(&mut s, &ho("reqall", "second pass"), &a, NOW + 60).unwrap();
        assert_eq!((first.replaced, second.replaced), (None, Some(first.id)));
        let m = s.get(second.id).unwrap().unwrap();
        assert_eq!(
            (
                m.kind,
                m.trust,
                m.supersedes,
                m.author.session.as_deref(),
                m.scope.as_deref(),
                m.source.as_str()
            ),
            (
                Kind::Handoff,
                Trust::Agent,
                Some(first.id),
                Some("t-1"),
                Some("reqall"),
                "handoff"
            )
        );
        let other = handoff(
            &mut s,
            &ho("reqall", "another session"),
            &author(Principal::claude(), Some("t-2")),
            NOW + 120,
        )
        .unwrap();
        let elsewhere = handoff(
            &mut s,
            &ho("gamebox", "a third session"),
            &author(Principal::claude(), Some("t-3")),
            NOW + 180,
        )
        .unwrap();
        assert_eq!(
            ids(&s.handoffs_in("reqall", 3, &Principal::claude()).unwrap()),
            vec![other.id, second.id]
        );
        assert_eq!(
            ids(&s.handoffs_in("gamebox", 3, &Principal::claude()).unwrap()),
            vec![elsewhere.id]
        );
    }

    #[test]
    fn a_handoff_needs_a_session_an_agent_and_fits_1500_characters() {
        let mut s = Store::open_in_memory().unwrap();
        let agent = author(Principal::claude(), Some("t-1"));
        assert_eq!(
            handoff(
                &mut s,
                &ho("reqall", "x"),
                &author(Principal::claude(), None),
                NOW
            ),
            Err(OpError::Rejected(Rejection::NoSession))
        );
        assert_eq!(
            handoff(
                &mut s,
                &ho("reqall", "x"),
                &author(Principal::gemma(), Some("t-1")),
                NOW
            ),
            Err(OpError::Forbidden(Denied::HandoffNotAgent))
        );
        assert_eq!(
            handoff(&mut s, &ho("reqall", &"x".repeat(1_500)), &agent, NOW),
            Err(OpError::Rejected(Rejection::TooLong {
                field: "handoff",
                max: 1_500
            }))
        );
        assert_eq!(
            handoff(&mut s, &ho("reqall", "  "), &agent, NOW),
            Err(OpError::Rejected(Rejection::Empty))
        );
        let leaky = NewHandoff {
            changed: "set the key sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789".into(),
            ..ho("reqall", "rotated a key")
        };
        assert_eq!(
            handoff(&mut s, &leaky, &agent, NOW),
            Err(OpError::Rejected(Rejection::LooksLikeSecret))
        );
        let as_note = NewMemory {
            text: "Worked on: sneaking in".into(),
            kind: Kind::Handoff,
            tags: vec![],
            scope: Some("reqall".into()),
            source: "conversation".into(),
            supersedes: None,
            private: false,
        };
        assert_eq!(
            remember(&mut s, as_note, &agent, false, NOW),
            Err(OpError::Rejected(Rejection::HandoffKind))
        );
        assert!(s.log().unwrap().is_empty(), "nothing was written");
    }

    #[test]
    fn the_session_row_points_at_its_handoff_whichever_arrives_first() {
        let mut s = Store::open_in_memory().unwrap();
        // The row and its link first, then the handoff.
        s.session_or_new(&key("c1"), "rack").unwrap();
        s.set_session_link(&key("c1"), "rack", Some("t-1"), Some("owner"))
            .unwrap();
        let h = handoff(
            &mut s,
            &ho("reqall", "row first"),
            &author(Principal::claude(), Some("t-1")),
            NOW,
        )
        .unwrap();
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            Some(h.id)
        );
        // The handoff first, then the row and its link.
        let late = handoff(
            &mut s,
            &ho("reqall", "handoff first"),
            &author(Principal::claude(), Some("t-3")),
            NOW,
        )
        .unwrap();
        s.session_or_new(&key("c3"), "rack").unwrap();
        s.set_session_link(&key("c3"), "rack", Some("t-3"), None)
            .unwrap();
        assert_eq!(
            s.session(&key("c3"), "rack").unwrap().unwrap().handoff,
            Some(late.id)
        );
        // A session with no thread: its own id is its session string.
        s.session_or_new(&key("c4"), "rack").unwrap();
        let plain = handoff(
            &mut s,
            &ho("reqall", "outside T3"),
            &author(Principal::claude(), Some("c4")),
            NOW,
        )
        .unwrap();
        assert_eq!(
            s.session(&key("c4"), "rack").unwrap().unwrap().handoff,
            Some(plain.id)
        );
        // It can be over before its transcript is first uploaded.
        let short = handoff(
            &mut s,
            &ho("reqall", "outside T3, handoff first"),
            &author(Principal::claude(), Some("c5")),
            NOW,
        )
        .unwrap();
        assert_eq!(
            s.session_or_new(&key("c5"), "rack").unwrap().handoff,
            Some(short.id)
        );
        // Forgetting a handoff clears the pointer; restoring it sets it again.
        forget(
            &mut s,
            h.id,
            &author(Principal::claude(), Some("t-1")),
            false,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            None
        );
        restore(&mut s, h.id, &author(Principal::owner(), None), NOW + 2).unwrap();
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            Some(h.id)
        );
    }

    #[test]
    fn purging_a_handoff_clears_the_pointer_to_it() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c1"), "rack").unwrap();
        let h = handoff(
            &mut s,
            &ho("reqall", "to be purged"),
            &author(Principal::claude(), Some("c1")),
            NOW,
        )
        .unwrap();
        assert_eq!(s.purge(&[h.id]).unwrap().removed, vec![h.id]);
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            None
        );
    }

    #[test]
    fn one_live_handoff_per_scope_and_a_later_pass_replaces_only_that_scope() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let reqall = handoff(&mut s, &ho("reqall", "reqall pass"), &a, NOW).unwrap();
        let skills = handoff(&mut s, &ho("skills", "skills pass"), &a, NOW + 60).unwrap();
        let again = handoff(&mut s, &ho("reqall", "reqall again"), &a, NOW + 120).unwrap();
        assert_eq!(
            (reqall.replaced, skills.replaced, again.replaced),
            (None, None, Some(reqall.id))
        );
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![again.id]
        );
        assert_eq!(
            ids(&s.handoffs_in("skills", 5, &Principal::claude()).unwrap()),
            vec![skills.id]
        );
        assert_eq!(s.get(skills.id).unwrap().unwrap().supersedes, None);
        assert_eq!(
            s.get(again.id).unwrap().unwrap().supersedes,
            Some(reqall.id)
        );
    }

    #[test]
    fn a_session_row_points_at_its_projects_handoff_when_several_are_live() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c-reqall"), "rack").unwrap();
        s.session_or_new(&key("c-skills"), "rack").unwrap();
        s.conn()
            .execute(
                "UPDATE sessions SET project = 'reqall' WHERE session_id = 'c-reqall'",
                [],
            )
            .unwrap();
        s.conn()
            .execute(
                "UPDATE sessions SET project = 'skills' WHERE session_id = 'c-skills'",
                [],
            )
            .unwrap();
        s.set_session_link(&key("c-reqall"), "rack", Some("t-9"), Some("owner"))
            .unwrap();
        s.set_session_link(&key("c-skills"), "rack", Some("t-9"), Some("owner"))
            .unwrap();
        let a = author(Principal::claude(), Some("t-9"));
        let reqall = handoff(&mut s, &ho("reqall", "for reqall"), &a, NOW).unwrap();
        let skills = handoff(&mut s, &ho("skills", "for skills"), &a, NOW + 60).unwrap();
        assert_eq!(
            s.session(&key("c-reqall"), "rack")
                .unwrap()
                .unwrap()
                .handoff,
            Some(reqall.id)
        );
        assert_eq!(
            s.session(&key("c-skills"), "rack")
                .unwrap()
                .unwrap()
                .handoff,
            Some(skills.id)
        );
        // No project: the newest live handoff, whichever scope it is.
        s.session_or_new(&key("c-plain"), "rack").unwrap();
        s.set_session_link(&key("c-plain"), "rack", Some("t-9"), None)
            .unwrap();
        assert_eq!(
            s.session(&key("c-plain"), "rack").unwrap().unwrap().handoff,
            Some(skills.id)
        );
    }

    /// An agent whose harness names no thread writes under its own session id, and T3's
    /// thread is told to the hive later, with the transcript.
    #[test]
    fn a_handoff_under_the_sessions_own_id_still_counts_once_its_thread_is_known() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c1"), "rack").unwrap();
        let pointer = |s: &Store| s.session(&key("c1"), "rack").unwrap().unwrap().handoff;
        let own = author(Principal::claude(), Some("c1"));
        let first = handoff(&mut s, &ho("reqall", "under c1"), &own, NOW).unwrap();
        assert_eq!(pointer(&s), Some(first.id));
        s.set_session_link(&key("c1"), "rack", Some("t-9"), Some("owner"))
            .unwrap();
        assert_eq!(pointer(&s), Some(first.id));
        let thread = author(Principal::claude(), Some("t-9"));
        let second = handoff(&mut s, &ho("skills", "under t-9"), &thread, NOW + 60).unwrap();
        assert_eq!(pointer(&s), Some(second.id));
        forget(&mut s, second.id, &thread, false, NOW + 90).unwrap();
        assert_eq!(pointer(&s), Some(first.id));
    }

    #[test]
    fn forgetting_or_purging_one_scope_keeps_the_other_linked() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c1"), "rack").unwrap();
        let a = author(Principal::claude(), Some("c1"));
        let reqall = handoff(&mut s, &ho("reqall", "keep me"), &a, NOW).unwrap();
        let skills = handoff(&mut s, &ho("skills", "drop me"), &a, NOW + 60).unwrap();
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            Some(skills.id)
        );
        forget(&mut s, skills.id, &a, false, NOW + 90).unwrap();
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            Some(reqall.id)
        );
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![reqall.id]
        );
        let again = handoff(&mut s, &ho("skills", "drop me too"), &a, NOW + 120).unwrap();
        assert_eq!(s.purge(&[again.id]).unwrap().removed, vec![again.id]);
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            Some(reqall.id)
        );
    }

    #[test]
    fn forgetting_a_handoff_still_forgets_the_same_scope_one_it_replaced() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let first = handoff(&mut s, &ho("reqall", "first pass"), &a, NOW).unwrap();
        let second = handoff(&mut s, &ho("reqall", "second pass"), &a, NOW + 60).unwrap();
        forget(&mut s, second.id, &a, false, NOW + 90).unwrap();
        assert!(s.get(second.id).unwrap().unwrap().deleted);
        assert!(s.get(first.id).unwrap().unwrap().deleted);
    }

    fn hide_behind(store: &Store, newer: i64, older: i64) {
        store
            .conn()
            .execute(
                "UPDATE memories SET supersedes = ?2 WHERE id = ?1",
                params![newer, older],
            )
            .unwrap();
    }

    #[test]
    fn a_cross_scope_replacement_comes_back_when_that_scope_has_no_newer_handoff() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let reqall = handoff(&mut s, &ho("reqall", "hidden pass"), &a, NOW).unwrap();
        let skills = handoff(&mut s, &ho("skills", "other scope"), &a, NOW + 60).unwrap();
        hide_behind(&s, skills.id, reqall.id);
        assert!(
            s.handoffs_in("reqall", 5, &Principal::claude())
                .unwrap()
                .is_empty()
        );
        assert_eq!(relink_handoffs(s.conn(), Some("t-1")).unwrap(), 1);
        assert_eq!(s.get(skills.id).unwrap().unwrap().supersedes, None);
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![reqall.id]
        );
        assert_eq!(
            ids(&s.handoffs_in("skills", 5, &Principal::claude()).unwrap()),
            vec![skills.id]
        );
        let entry = s
            .log()
            .unwrap()
            .into_iter()
            .find(|e| e.op == "handoff-recover")
            .unwrap();
        assert_eq!(
            (
                entry.principal.name(),
                entry.payload["id"].as_i64(),
                entry.payload["cleared_supersedes"].as_i64()
            ),
            ("reqall", Some(skills.id), Some(reqall.id))
        );
        // Forgetting the other scope must not take the restored handoff with it.
        forget(&mut s, skills.id, &a, false, NOW + 90).unwrap();
        assert!(!s.get(reqall.id).unwrap().unwrap().deleted);
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![reqall.id]
        );
    }

    #[test]
    fn cross_scope_links_split_without_unhiding_previous_passes() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let older = handoff(&mut s, &ho("reqall", "old pass"), &a, NOW).unwrap();
        let newer = handoff(&mut s, &ho("reqall", "new pass"), &a, NOW + 60).unwrap();
        let skills = handoff(&mut s, &ho("skills", "other scope"), &a, NOW + 120).unwrap();
        // Simulate the legacy chain reqall → skills → reqall.
        hide_behind(&s, skills.id, older.id);
        hide_behind(&s, newer.id, skills.id);
        assert_eq!(relink_handoffs(s.conn(), None).unwrap(), 2);
        assert_eq!(s.get(skills.id).unwrap().unwrap().supersedes, None);
        assert_eq!(s.get(newer.id).unwrap().unwrap().supersedes, Some(older.id));
        assert_eq!(relink_handoffs(s.conn(), None).unwrap(), 0);
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![newer.id]
        );
        // The latest reqall note, hidden by the other scope, does come back. The old pass stays
        // behind it.
        hide_behind(&s, skills.id, newer.id);
        assert_eq!(relink_handoffs(s.conn(), Some("t-1")).unwrap(), 1);
        assert_eq!(s.get(skills.id).unwrap().unwrap().supersedes, None);
        assert_eq!(s.get(newer.id).unwrap().unwrap().supersedes, Some(older.id));
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![newer.id]
        );
    }

    #[test]
    fn forgetting_the_replacing_scope_keeps_the_one_it_hid() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let reqall = handoff(&mut s, &ho("reqall", "keep me"), &a, NOW).unwrap();
        let skills = handoff(&mut s, &ho("skills", "drop me"), &a, NOW + 60).unwrap();
        hide_behind(&s, skills.id, reqall.id);
        forget(&mut s, skills.id, &a, false, NOW + 90).unwrap();
        assert!(s.get(skills.id).unwrap().unwrap().deleted);
        assert!(!s.get(reqall.id).unwrap().unwrap().deleted);
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![reqall.id]
        );
    }

    #[test]
    fn restoring_a_cross_scope_replacement_does_not_hide_the_other_scope_again() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let reqall = handoff(&mut s, &ho("reqall", "keep me"), &a, NOW).unwrap();
        let skills = handoff(&mut s, &ho("skills", "put back"), &a, NOW + 60).unwrap();
        hide_behind(&s, skills.id, reqall.id);
        s.soft_delete(skills.id, &a, NOW + 90).unwrap();
        restore(
            &mut s,
            skills.id,
            &author(Principal::owner(), None),
            NOW + 120,
        )
        .unwrap();
        assert_eq!(s.get(skills.id).unwrap().unwrap().supersedes, None);
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![reqall.id]
        );
        assert_eq!(
            ids(&s.handoffs_in("skills", 5, &Principal::claude()).unwrap()),
            vec![skills.id]
        );
    }

    #[test]
    fn a_restored_handoff_comes_back_behind_the_one_written_meanwhile() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c1"), "rack").unwrap();
        let a = author(Principal::claude(), Some("c1"));
        let first = handoff(&mut s, &ho("reqall", "first pass"), &a, NOW).unwrap();
        let second = handoff(&mut s, &ho("reqall", "second pass"), &a, NOW + 60).unwrap();
        forget(&mut s, second.id, &a, false, NOW + 90).unwrap();
        let third = handoff(&mut s, &ho("reqall", "third pass"), &a, NOW + 120).unwrap();
        for id in [first.id, second.id] {
            restore(&mut s, id, &a, NOW + 150).unwrap();
            assert!(!s.get(id).unwrap().unwrap().deleted, "kept");
            assert_eq!(
                ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
                vec![third.id]
            );
        }
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            Some(third.id)
        );
        // The next pass stands in for all three, and forgetting it brings none of them back.
        let fourth = handoff(&mut s, &ho("reqall", "fourth pass"), &a, NOW + 180).unwrap();
        assert_eq!(fourth.replaced, Some(third.id));
        forget(&mut s, fourth.id, &a, false, NOW + 210).unwrap();
        assert!(
            s.handoffs_in("reqall", 5, &Principal::claude())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_rescoped_handoff_takes_its_older_passes_along() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("c1"));
        let owner = author(Principal::owner(), None);
        let first = handoff(&mut s, &ho("wrong", "first pass"), &a, NOW).unwrap();
        let second = handoff(&mut s, &ho("wrong", "second pass"), &a, NOW + 60).unwrap();
        rescope(&mut s, second.id, Some("reqall".into()), &owner, NOW + 90).unwrap();
        // The session's next handoff, and the next start of the hive, relink its notes.
        handoff(&mut s, &ho("skills", "other work"), &a, NOW + 120).unwrap();
        assert!(
            s.handoffs_in("wrong", 5, &Principal::claude())
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![second.id]
        );
        assert_eq!(
            s.get(second.id).unwrap().unwrap().supersedes,
            Some(first.id)
        );
    }

    #[test]
    fn a_handoff_moved_beside_another_leaves_only_the_later_one_live() {
        let owner = author(Principal::owner(), None);
        for moved_is_later in [true, false] {
            let mut s = Store::open_in_memory().unwrap();
            let a = author(Principal::claude(), Some("c1"));
            let scopes = if moved_is_later {
                ["reqall", "wrong"]
            } else {
                ["wrong", "reqall"]
            };
            let older = handoff(&mut s, &ho(scopes[0], "older"), &a, NOW).unwrap();
            let later = handoff(&mut s, &ho(scopes[1], "later"), &a, NOW + 60).unwrap();
            let moved = if moved_is_later { later.id } else { older.id };
            rescope(&mut s, moved, Some("reqall".into()), &owner, NOW + 90).unwrap();
            assert_eq!(
                ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
                vec![later.id],
                "moved is later: {moved_is_later}"
            );
        }
    }

    #[test]
    fn a_moved_handoff_is_the_one_its_projects_session_points_at() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c1"), "rack").unwrap();
        s.conn()
            .execute("UPDATE sessions SET project = 'reqall'", [])
            .unwrap();
        let a = author(Principal::claude(), Some("c1"));
        let moved = handoff(&mut s, &ho("wrong", "filed wrongly"), &a, NOW).unwrap();
        let other = handoff(&mut s, &ho("skills", "other work"), &a, NOW + 60).unwrap();
        let pointer = |s: &Store| s.session(&key("c1"), "rack").unwrap().unwrap().handoff;
        assert_eq!(pointer(&s), Some(other.id));
        let owner = author(Principal::owner(), None);
        rescope(&mut s, moved.id, Some("reqall".into()), &owner, NOW + 90).unwrap();
        assert_eq!(pointer(&s), Some(moved.id));
    }

    #[test]
    fn a_restored_owner_handoff_is_not_hidden_behind_an_agents() {
        let mut s = Store::open_in_memory().unwrap();
        let agent = author(Principal::claude(), Some("t-1"));
        let owner = author(Principal::owner(), Some("t-1"));
        let owners = handoff(&mut s, &ho("reqall", "the owner's"), &owner, NOW).unwrap();
        forget(&mut s, owners.id, &owner, false, NOW + 30).unwrap();
        let agents = handoff(&mut s, &ho("reqall", "the agent's"), &agent, NOW + 60).unwrap();
        restore(&mut s, owners.id, &owner, NOW + 90).unwrap();
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![agents.id, owners.id]
        );
    }

    #[test]
    fn opening_the_file_leaves_one_live_handoff_where_a_restore_left_two() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hive.db");
        let a = author(Principal::claude(), Some("t-1"));
        let mut s = Store::open(&path).unwrap();
        let first = handoff(&mut s, &ho("reqall", "first pass"), &a, NOW).unwrap();
        s.soft_delete(first.id, &a, NOW + 30).unwrap();
        let second = handoff(&mut s, &ho("reqall", "second pass"), &a, NOW + 60).unwrap();
        s.undelete(first.id, &a, NOW + 90).unwrap();
        drop(s);
        let s = Store::open(&path).unwrap();
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![second.id]
        );
        assert_eq!(
            s.get(second.id).unwrap().unwrap().supersedes,
            Some(first.id)
        );
    }

    #[test]
    fn a_note_that_replaces_a_handoff_takes_it_off_the_session() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c1"), "rack").unwrap();
        let a = author(Principal::claude(), Some("c1"));
        let h = handoff(&mut s, &ho("reqall", "to be replaced"), &a, NOW).unwrap();
        let fact = NewMemory {
            text: "The hive moved to the NAS".into(),
            kind: Kind::Fact,
            tags: vec![],
            scope: Some("reqall".into()),
            source: "conversation".into(),
            supersedes: Some(h.id),
            private: false,
        };
        remember(&mut s, fact, &a, false, NOW + 60).unwrap();
        assert_eq!(
            s.session(&key("c1"), "rack").unwrap().unwrap().handoff,
            None
        );
    }

    /// The purge brings the replaced handoff back, so it takes its place in the session again.
    #[test]
    fn purging_a_note_that_replaced_a_handoff_links_the_handoff_again() {
        let mut s = Store::open_in_memory().unwrap();
        s.session_or_new(&key("c1"), "rack").unwrap();
        let a = author(Principal::claude(), Some("c1"));
        let pointer = |s: &Store| s.session(&key("c1"), "rack").unwrap().unwrap().handoff;
        let first = handoff(&mut s, &ho("reqall", "replaced by a fact"), &a, NOW).unwrap();
        let fact = |text: &str, supersedes| NewMemory {
            text: text.into(),
            kind: Kind::Fact,
            tags: vec![],
            scope: Some("reqall".into()),
            source: "conversation".into(),
            supersedes: Some(supersedes),
            private: false,
        };
        let save = |s: &mut Store, new, at| match remember(s, new, &a, false, at).unwrap() {
            Saved::New(id) => id,
            Saved::Duplicate(id) => panic!("#{id} already says this"),
        };
        let note = save(&mut s, fact("The hive moved", first.id), NOW + 60);
        s.purge(&[note]).unwrap();
        assert_eq!(pointer(&s), Some(first.id));

        // With a later pass in the scope, the one that comes back goes behind it.
        let note = save(&mut s, fact("The hive moved on", first.id), NOW + 90);
        let second = handoff(&mut s, &ho("reqall", "a later pass"), &a, NOW + 120).unwrap();
        assert_eq!(second.replaced, None);
        s.purge(&[note]).unwrap();
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![second.id]
        );
        assert_eq!(pointer(&s), Some(second.id));
    }

    #[test]
    fn an_older_pass_moved_by_itself_goes_behind_the_later_one_there() {
        let mut s = Store::open_in_memory().unwrap();
        let a = author(Principal::claude(), Some("t-1"));
        let old = handoff(&mut s, &ho("reqall", "meant for skills"), &a, NOW).unwrap();
        let new = handoff(&mut s, &ho("reqall", "the pass after it"), &a, NOW + 60).unwrap();
        assert_eq!(new.replaced, Some(old.id));
        let skills = handoff(&mut s, &ho("skills", "for skills"), &a, NOW + 120).unwrap();
        let owner = author(Principal::owner(), None);
        rescope(&mut s, old.id, Some("skills".into()), &owner, NOW + 180).unwrap();
        let live = |scope: &str| ids(&s.handoffs_in(scope, 5, &Principal::claude()).unwrap());
        assert_eq!(live("reqall"), vec![new.id]);
        assert_eq!(live("skills"), vec![skills.id]);
    }

    /// The agent's pass may not stand in for the owner's before it, so the owner's later one
    /// has to stay in that place.
    #[test]
    fn an_agents_pass_moved_between_two_of_the_owners_brings_neither_back() {
        let mut s = Store::open_in_memory().unwrap();
        let agent = author(Principal::claude(), Some("t-1"));
        let owner = author(Principal::owner(), Some("t-1"));
        let first = handoff(&mut s, &ho("skills", "the owner's first"), &owner, NOW).unwrap();
        let moved = handoff(&mut s, &ho("reqall", "the agent's"), &agent, NOW + 60).unwrap();
        let last = handoff(&mut s, &ho("skills", "the owner's last"), &owner, NOW + 120).unwrap();
        assert_eq!(last.replaced, Some(first.id));
        rescope(&mut s, moved.id, Some("skills".into()), &owner, NOW + 180).unwrap();
        assert_eq!(
            ids(&s.handoffs_in("skills", 5, &Principal::claude()).unwrap()),
            vec![last.id, moved.id]
        );
        assert_eq!(relink_handoffs(s.conn(), None).unwrap(), 0);
    }

    /// Both are live when the owner's was restored after the agent wrote its own.
    #[test]
    fn a_handoff_beside_an_owners_and_an_agents_replaces_the_one_of_its_own_trust() {
        let mut s = Store::open_in_memory().unwrap();
        let agent = author(Principal::claude(), Some("t-1"));
        let owner = author(Principal::owner(), Some("t-1"));
        let live = |s: &Store| ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap());
        let owners = handoff(&mut s, &ho("reqall", "the owner's"), &owner, NOW).unwrap();
        forget(&mut s, owners.id, &owner, false, NOW + 60).unwrap();
        let agents = handoff(&mut s, &ho("reqall", "the agent's"), &agent, NOW + 120).unwrap();
        restore(&mut s, owners.id, &owner, NOW + 180).unwrap();
        assert_eq!(live(&s), vec![agents.id, owners.id]);

        let again = handoff(
            &mut s,
            &ho("reqall", "the owner's again"),
            &owner,
            NOW + 240,
        );
        let again = again.unwrap();
        assert_eq!(again.replaced, Some(owners.id));
        assert_eq!(live(&s), vec![again.id, agents.id]);
        // The newest is the owner's now, and an agent does not write after it.
        assert!(matches!(
            handoff(&mut s, &ho("reqall", "more"), &agent, NOW + 300),
            Err(OpError::Forbidden(Denied::ReplaceHigherTrust))
        ));
        assert_eq!(relink_handoffs(s.conn(), None).unwrap(), 0);
    }

    #[test]
    fn opening_the_file_clears_a_cross_scope_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hive.db");
        let reqall_id;
        let skills_id;
        {
            let mut s = Store::open(&path).unwrap();
            let a = author(Principal::claude(), Some("t-1"));
            reqall_id = handoff(&mut s, &ho("reqall", "hidden pass"), &a, NOW)
                .unwrap()
                .id;
            skills_id = handoff(&mut s, &ho("skills", "other scope"), &a, NOW + 60)
                .unwrap()
                .id;
            hide_behind(&s, skills_id, reqall_id);
            assert!(
                s.handoffs_in("reqall", 5, &Principal::claude())
                    .unwrap()
                    .is_empty()
            );
        }
        let s = Store::open(&path).unwrap();
        assert_eq!(s.get(skills_id).unwrap().unwrap().supersedes, None);
        assert_eq!(
            ids(&s.handoffs_in("reqall", 5, &Principal::claude()).unwrap()),
            vec![reqall_id]
        );
        assert_eq!(
            ids(&s.handoffs_in("skills", 5, &Principal::claude()).unwrap()),
            vec![skills_id]
        );
    }
}
