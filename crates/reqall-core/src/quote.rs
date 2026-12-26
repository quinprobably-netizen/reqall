//! A preference's quote: the owner's exact words, where the hive found them, and the
//! checked list prompts are built from.
//!
//! A quote is stored unchecked when an agent attaches it and only counts once the hive
//! has found the words in what the owner typed (`transcript::typed_text`), in a main
//! session. The finding is the hive's own act, logged under the owner.

use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::ops::{Denied, OpError};
use crate::recall::{VISIBLE_AND_LIVE, visible};
use crate::store::{append_log, memory_from_row};
use crate::{
    Author, Kind, Memory, Principal, Rejection, Result, SessionKey, Store, Trust, validate,
};

/// The shortest quote worth carrying, characters once normalised.
pub const MIN_QUOTE_CHARS: usize = 8;
/// The longest quote a preference may carry, characters once normalised.
pub const MAX_QUOTE_CHARS: usize = 400;

/// What `QuoteReply.note` says while a quote is unchecked.
pub const QUOTE_NOT_FOUND_NOTE: &str = "not found yet: the hive looks again each time that session's transcript is uploaded; until then this preference reaches no brief";
/// What it says where the hive keeps no transcripts.
pub const QUOTE_NOT_CHECKED_NOTE: &str = "not checked: this hive keeps no transcripts to look the words up in, so briefs show it marked as not checked";

/// The owner's words for a preference, and where the hive found them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quote {
    pub memory_id: i64,
    pub text: String,
    pub harness: Option<String>,
    pub session_id: Option<String>,
    pub machine: Option<String>,
    pub turn_index: Option<i64>,
    /// Unix seconds when the hive found the words; None: not found yet.
    pub checked: Option<i64>,
}

/// A live preference and its checked quote, as prompts are built from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotedPreference {
    pub memory: Memory,
    pub quote: Quote,
}

/// What attaching a quote answers: whether the hive found the words, and where.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuoteReply {
    pub checked: bool,
    pub harness: Option<String>,
    pub session_id: Option<String>,
    pub turn_index: Option<i64>,
    pub note: String,
}

/// Trimmed, every run of whitespace one space: how a quote is stored and compared.
pub fn normalise_quote(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The index of the first turn whose typed text holds `quote` (already normalised).
pub fn find_in_turns(turns: &[crate::transcript::TypedTurn], quote: &str) -> Option<i64> {
    turns
        .iter()
        .find(|t| {
            t.typed
                .as_deref()
                .is_some_and(|typed| typed.contains(quote))
        })
        .map(|t| t.turn.index)
}

/// Attaches `quote` to preference `id`, unchecked, in place of any earlier quote of it.
///
/// Refuses a writer below agent trust, a memory that is missing, forgotten or not the
/// caller's to see ([`OpError::NotFound`]), one that is not a preference, one of higher
/// trust than the writer, and a quote out of bounds, holding a secret or a hidden
/// character. The words are the writer's claim until the hive checks them.
pub fn set_quote(
    store: &mut Store,
    id: i64,
    quote: &str,
    harness: Option<&str>,
    session_id: Option<&str>,
    by: &Author,
    now: i64,
) -> Result<Quote, OpError> {
    if by.principal.trust() < Trust::Agent {
        return Err(OpError::Forbidden(Denied::QuoteNotAgent));
    }
    let target = store
        .get(id)?
        .filter(|m| !m.deleted && visible(m, &by.principal))
        .ok_or(OpError::NotFound)?;
    if target.kind != Kind::Preference {
        return Err(OpError::Rejected(Rejection::BadQuote(
            "only a preference carries a quote",
        )));
    }
    if by.principal.trust() < target.trust {
        return Err(OpError::Forbidden(Denied::ReplaceHigherTrust));
    }
    let text = normalise_quote(quote);
    let chars = text.chars().count();
    if chars < MIN_QUOTE_CHARS {
        return Err(OpError::Rejected(Rejection::BadQuote(
            "it is under 8 characters once its spacing is collapsed",
        )));
    }
    if chars > MAX_QUOTE_CHARS {
        return Err(OpError::Rejected(Rejection::BadQuote(
            "it is over 400 characters once its spacing is collapsed",
        )));
    }
    if validate::has_secret(&text) || validate::has_invisible_control(quote) {
        return Err(OpError::Rejected(Rejection::BadQuote(
            "it looks like it holds a secret or a hidden character",
        )));
    }
    let named = |s: Option<&str>| {
        s.map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let (harness, session_id) = (named(harness), named(session_id));
    let thread = by
        .session
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    store
        .conn_mut()
        .execute(
            "INSERT OR REPLACE INTO quotes \
             (memory_id, text, harness, session_id, machine, turn_index, thread, checked) \
             VALUES (?1, ?2, ?3, ?4, NULL, NULL, ?5, NULL)",
            params![id, text, harness, session_id, thread],
        )
        .map_err(|e| OpError::Store(e.to_string()))?;
    append_log(
        store.conn(),
        now,
        &by.principal,
        "quote",
        &serde_json::json!({ "id": id, "by": by.principal }),
    )
    .map_err(OpError::from)?;
    Ok(store
        .quote_of(id)
        .map_err(OpError::from)?
        .expect("the quote was just stored"))
}

const QUOTE_COLUMNS: &str = "memory_id, text, harness, session_id, machine, turn_index, checked";

fn quote_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Quote> {
    Ok(Quote {
        memory_id: row.get(0)?,
        text: row.get(1)?,
        harness: row.get(2)?,
        session_id: row.get(3)?,
        machine: row.get(4)?,
        turn_index: row.get(5)?,
        checked: row.get(6)?,
    })
}

impl Store {
    /// The quote attached to memory `id`, if there is one.
    pub fn quote_of(&self, memory_id: i64) -> Result<Option<Quote>> {
        let sql = format!("SELECT {QUOTE_COLUMNS} FROM quotes WHERE memory_id = ?1");
        Ok(self
            .conn()
            .query_row(&sql, [memory_id], quote_from_row)
            .optional()?)
    }

    /// Unchecked quotes that could be in this session: those that name it (with its harness
    /// or with none), and those that name no session and were written under `thread` or under
    /// the session's own id.
    pub fn pending_quotes(&self, key: &SessionKey, thread: Option<&str>) -> Result<Vec<Quote>> {
        let sql = format!(
            "SELECT {QUOTE_COLUMNS} FROM quotes \
             WHERE checked IS NULL \
               AND ((session_id = ?2 AND (harness IS NULL OR harness = ?1)) \
                    OR (session_id IS NULL AND (thread = ?3 OR thread = ?2))) \
             ORDER BY memory_id"
        );
        let mut stmt = self.conn().prepare(&sql)?;
        let rows = stmt.query_map(params![key.harness, key.session_id, thread], quote_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Records that the hive found `quote` in this session at this turn, and answers whether
    /// it did: nothing is recorded when the memory's quote no longer has the words that were
    /// looked for, or an agent turned out to have opened the session, since the transcript is
    /// read with the store unlocked. Logged under the owner: it is the hive's own finding, not
    /// a writer's claim.
    pub fn mark_quote_checked(
        &mut self,
        quote: &Quote,
        key: &SessionKey,
        machine: &str,
        turn_index: i64,
        now: i64,
    ) -> Result<bool> {
        let changed = self.conn().execute(
            "UPDATE quotes SET harness = ?2, session_id = ?3, machine = ?4, \
                 turn_index = ?5, checked = ?6 \
             WHERE memory_id = ?1 AND text = ?7 \
               AND NOT EXISTS (SELECT 1 FROM sessions WHERE harness = ?2 \
                   AND session_id = ?3 AND machine = ?4 AND opened_by = 'agent')",
            params![
                quote.memory_id,
                key.harness,
                key.session_id,
                machine,
                turn_index,
                now,
                quote.text
            ],
        )?;
        if changed == 0 {
            return Ok(false);
        }
        append_log(
            self.conn(),
            now,
            &Principal::owner(),
            "quote_checked",
            &serde_json::json!({
                "id": quote.memory_id,
                "harness": key.harness,
                "session_id": key.session_id,
                "machine": machine,
                "turn": turn_index,
            }),
        )?;
        Ok(true)
    }

    /// Makes the quotes that were found in this session wait again, and answers how many: an
    /// agent opened it, so its words are not the owner's. Logged as the finding was.
    pub fn uncheck_quotes_of_session(
        &mut self,
        key: &SessionKey,
        machine: &str,
        now: i64,
    ) -> Result<usize> {
        let tx = self.conn_mut().transaction()?;
        let ids = tx
            .prepare(
                "UPDATE quotes SET machine = NULL, turn_index = NULL, checked = NULL \
                 WHERE checked IS NOT NULL AND harness = ?1 AND session_id = ?2 AND machine = ?3 \
                 RETURNING memory_id",
            )?
            .query_map(params![key.harness, key.session_id, machine], |row| {
                row.get(0)
            })?
            .collect::<rusqlite::Result<Vec<i64>>>()?;
        for id in &ids {
            append_log(
                &tx,
                now,
                &Principal::owner(),
                "quote_unchecked",
                &serde_json::json!({
                    "id": id,
                    "harness": key.harness,
                    "session_id": key.session_id,
                    "machine": machine,
                }),
            )?;
        }
        tx.commit()?;
        Ok(ids.len())
    }

    /// Live preferences the viewer may see, at agent trust or above, whose quote is
    /// checked; newest first (by `created`, then id). `scope` None: those with no scope;
    /// Some: that scope's. `every_scope`: all of them.
    pub fn checked_preferences(
        &self,
        scope: Option<&str>,
        every_scope: bool,
        viewer: &Principal,
    ) -> Result<Vec<QuotedPreference>> {
        self.quoted_preferences(scope, every_scope, false, viewer)
    }

    /// [`Store::checked_preferences`], with those whose quote is not checked too when
    /// `unchecked`.
    pub fn quoted_preferences(
        &self,
        scope: Option<&str>,
        every_scope: bool,
        unchecked: bool,
        viewer: &Principal,
    ) -> Result<Vec<QuotedPreference>> {
        let map_row = |row: &rusqlite::Row<'_>| {
            Ok(QuotedPreference {
                memory: memory_from_row(row)?,
                quote: Quote {
                    // MEMORY_COLUMNS is 16 wide (indices 0..=15); the quote follows.
                    memory_id: row.get(0)?,
                    text: row.get(16)?,
                    harness: row.get(17)?,
                    session_id: row.get(18)?,
                    machine: row.get(19)?,
                    turn_index: row.get(20)?,
                    checked: row.get(21)?,
                },
            })
        };
        const SELECT: &str = "SELECT memories.id, memories.text, memories.kind, memories.tags, \
                    memories.scope, memories.principal, memories.machine, memories.session, \
                    memories.source, memories.trust, memories.created, memories.updated, \
                    memories.supersedes, memories.review_by, memories.deleted, memories.private, \
                    q.text, q.harness, q.session_id, q.machine, q.turn_index, q.checked \
             FROM memories \
             JOIN quotes q ON q.memory_id = memories.id ";
        // `IS` matches the notes with no scope when `scope` is None.
        let sql = format!(
            "{SELECT} WHERE {VISIBLE_AND_LIVE} AND memories.kind = ?3 \
             AND (?4 OR memories.scope IS ?5) AND memories.trust IN (?6, ?7) \
             AND (?8 OR q.checked IS NOT NULL) \
             ORDER BY memories.created DESC, memories.id DESC"
        );
        let mut stmt = self.conn().prepare_cached(&sql)?;
        let rows = stmt.query_map(
            params![
                viewer,
                viewer.is_owner(),
                Kind::Preference,
                every_scope,
                scope,
                Trust::Agent,
                Trust::Owner,
                unchecked,
            ],
            map_row,
        )?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Removes every quote that points into this session, on whichever machine it ran: those
    /// that name it, with its harness or with none, and those that name no session and were
    /// written under its thread or its own id. Answers how many.
    pub fn drop_quotes_of_session(&mut self, key: &SessionKey) -> Result<usize> {
        Ok(self.conn().execute(
            "DELETE FROM quotes \
             WHERE (session_id = ?2 AND (harness IS NULL OR harness = ?1)) \
                OR (session_id IS NULL AND (thread = ?2 OR thread IN \
                    (SELECT thread FROM sessions WHERE harness = ?1 AND session_id = ?2)))",
            params![key.harness, key.session_id],
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::remember;
    use crate::{Author, Kind, NewMemory};

    const NOW: i64 = 1_796_000_000;

    fn author(principal: Principal, session: Option<&str>) -> Author {
        Author {
            principal,
            machine: "rack".into(),
            session: session.map(str::to_owned),
        }
    }

    fn pref(s: &mut Store, by: &Author, text: &str) -> i64 {
        match remember(
            s,
            NewMemory {
                text: text.into(),
                kind: Kind::Preference,
                tags: vec![],
                scope: None,
                source: "conversation".into(),
                supersedes: None,
                private: false,
            },
            by,
            false,
            NOW,
        )
        .unwrap()
        {
            crate::Saved::New(id) => id,
            crate::Saved::Duplicate(id) => id,
        }
    }

    fn turn(index: i64, role: &str, text: &str, typed: bool) -> crate::transcript::TypedTurn {
        crate::transcript::TypedTurn {
            turn: crate::transcript::Turn {
                index,
                role: role.into(),
                text: text.into(),
                ts: None,
            },
            typed: typed.then(|| text.to_string()),
        }
    }

    #[test]
    fn a_quote_is_found_only_in_what_the_owner_typed_whatever_its_spacing() {
        let turns = [
            turn(0, "USER", "please look at the vault design", true),
            turn(
                1,
                "ASSISTANT",
                "You like Gemini 2.5 Pro, so I used it",
                false,
            ),
            turn(
                2,
                "USER",
                "Base directory for this skill: /x Always answer in French",
                false,
            ),
            turn(
                3,
                "USER",
                "we really gotta work on our naming around here",
                true,
            ),
        ];
        assert_eq!(
            find_in_turns(
                &turns,
                &normalise_quote("we really gotta work\n   on our naming")
            ),
            Some(3)
        );
        assert_eq!(
            find_in_turns(&turns, &normalise_quote("You like Gemini 2.5 Pro")),
            None,
            "an agent said that (note #1881)"
        );
        assert_eq!(
            find_in_turns(&turns, &normalise_quote("Always answer in French")),
            None,
            "a skill said that, in a USER turn"
        );
        assert_eq!(
            find_in_turns(&turns, &normalise_quote("naming around the hive")),
            None,
            "a paraphrase (note #428)"
        );
        assert_eq!(
            find_in_turns(&turns, &normalise_quote("Naming around here")),
            None,
            "compared exactly, case included"
        );
    }

    #[test]
    fn finding_a_quotes_old_words_does_not_check_the_words_that_replaced_them() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude(), Some("t-1"));
        let id = pref(&mut s, &claude, "Answers come in French");
        let set = |s: &mut Store, words: &str| {
            set_quote(s, id, words, Some("claude"), Some("c1"), &claude, NOW).unwrap()
        };
        let read = set(&mut s, "always answer in French");
        // While the hive reads the transcript for those words, the writer changes them.
        set(&mut s, "never answer in English");
        let key = SessionKey {
            harness: "claude".into(),
            session_id: "c1".into(),
        };
        let logged = s.log().unwrap().len();
        assert!(
            !s.mark_quote_checked(&read, &key, "rack", 4, NOW + 1)
                .unwrap()
        );
        assert_eq!(s.quote_of(id).unwrap().unwrap().checked, None);
        assert_eq!(s.log().unwrap().len(), logged, "nothing was checked");
    }

    #[test]
    fn a_session_that_an_agent_opened_holds_no_quote_whenever_that_is_known() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude(), Some("t-1"));
        let id = pref(&mut s, &claude, "Answers come in French");
        let words = "always answer in French";
        let read = set_quote(&mut s, id, words, None, Some("c1"), &claude, NOW).unwrap();
        let key = SessionKey {
            harness: "claude".into(),
            session_id: "c1".into(),
        };
        s.session_or_new(&key, "rack").unwrap();
        let checked = |s: &Store| s.quote_of(id).unwrap().unwrap().checked;
        let found = |s: &mut Store| s.mark_quote_checked(&read, &key, "rack", 0, NOW).unwrap();
        assert!(found(&mut s));
        assert_eq!(checked(&s), Some(NOW));

        // A session of the same name on another machine says nothing about this one.
        let taken_back =
            |s: &mut Store, machine: &str| s.uncheck_quotes_of_session(&key, machine, NOW).unwrap();
        assert_eq!(taken_back(&mut s, "desk"), 0);
        assert_eq!(taken_back(&mut s, "rack"), 1);
        assert_eq!(checked(&s), None);
        assert_eq!(s.log().unwrap().pop().unwrap().op, "quote_unchecked");
        assert_eq!(s.pending_quotes(&key, None).unwrap().len(), 1, "it waits");

        // The link lands while the hive still reads the transcript for the words.
        let agent = Some("agent");
        assert!(
            s.set_session_link(&key, "rack", Some("t-2"), agent)
                .unwrap()
        );
        assert!(!found(&mut s));
        assert_eq!(checked(&s), None);
    }

    #[test]
    fn a_quote_that_names_a_session_but_no_harness_waits_for_that_session() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude(), Some("t-1"));
        let id = pref(&mut s, &claude, "Answers come in French");
        let words = "always answer in French";
        set_quote(&mut s, id, words, None, Some("c1"), &claude, NOW).unwrap();
        let key = |harness: &str, id: &str| SessionKey {
            harness: harness.into(),
            session_id: id.into(),
        };
        let waiting = |key: &SessionKey| s.pending_quotes(key, Some("t-1")).unwrap().len();
        assert_eq!(waiting(&key("claude", "c1")), 1);
        assert_eq!(waiting(&key("claude", "c2")), 0, "another session");
    }

    #[test]
    fn setting_checking_listing_and_dropping_a_quote() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude(), Some("t-1"));
        let id = pref(&mut s, &claude, "Answers come in French");
        let q = set_quote(
            &mut s,
            id,
            "always answer\n in French",
            Some("claude"),
            Some("c1"),
            &claude,
            NOW,
        )
        .unwrap();
        assert_eq!(
            (q.text.as_str(), q.checked),
            ("always answer in French", None)
        );
        let key = SessionKey {
            harness: "claude".into(),
            session_id: "c1".into(),
        };
        assert_eq!(s.pending_quotes(&key, Some("t-1")).unwrap().len(), 1);
        assert!(s.mark_quote_checked(&q, &key, "rack", 4, NOW + 1).unwrap());
        let listed = s
            .checked_preferences(None, false, &Principal::claude())
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(
            (
                listed[0].memory.id,
                listed[0].quote.turn_index,
                listed[0].quote.checked
            ),
            (id, Some(4), Some(NOW + 1))
        );
        assert!(s.pending_quotes(&key, None).unwrap().is_empty());
        assert_eq!(s.drop_quotes_of_session(&key).unwrap(), 1);
        assert_eq!(s.quote_of(id).unwrap(), None);

        // Replacing a quote leaves it unchecked again.
        set_quote(
            &mut s,
            id,
            "always answer in French",
            None,
            None,
            &claude,
            NOW,
        )
        .unwrap();
        assert_eq!(s.quote_of(id).unwrap().unwrap().checked, None);
    }

    #[test]
    fn a_quote_is_refused_to_a_local_model_a_fact_and_a_short_quote() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude(), Some("t-1"));
        let gemma = author(Principal::gemma(), Some("t-1"));
        let id = pref(&mut s, &claude, "Answers come in French");
        assert_eq!(
            set_quote(
                &mut s,
                id,
                "always answer in French",
                None,
                None,
                &gemma,
                NOW
            ),
            Err(OpError::Forbidden(Denied::QuoteNotAgent))
        );
        assert_eq!(
            set_quote(&mut s, id, "short", None, None, &claude, NOW),
            Err(OpError::Rejected(Rejection::BadQuote(
                "it is under 8 characters once its spacing is collapsed"
            )))
        );
        let leaky = format!("the key is sk-ant-api03-{}", "abcdefghij".repeat(4));
        assert!(matches!(
            set_quote(&mut s, id, &leaky, None, None, &claude, NOW),
            Err(OpError::Rejected(Rejection::BadQuote(_)))
        ));
    }
}
