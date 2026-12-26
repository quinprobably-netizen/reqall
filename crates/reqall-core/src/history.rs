//! Exact file references from handoffs. Derive them at read time so forgetting
//! or purging a source never leaves an independent copy of the path or text.
use crate::render::{HEADER, render_block};
use crate::store::{MEMORY_COLUMNS, memory_from_row};
use crate::{Memory, Result, Store, resolve_scope};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Serialize, Deserialize)]
pub struct FileHit {
    pub memory: Memory,
    pub current: i64,
}

pub fn render_history(hits: &[FileHit]) -> String {
    let mut out = HEADER.to_owned();
    if hits.is_empty() {
        out.push_str("\n\nNo handoffs reference this path in that scope.");
    }
    for hit in hits {
        if hit.current == hit.memory.id {
            out.push_str("\n\nCurrent handoff\n");
        } else {
            out.push_str(&format!(
                "\n\nHistorical handoff (superseded, current #{})\n",
                hit.current
            ));
        }
        out.push_str(&render_block(&crate::Recalled {
            memory: hit.memory.clone(),
            stale: false,
        }));
    }
    out
}

// Handoffs collapse whitespace and join reading list items with "; ".
// Deliberately do not search prose, open files or resolve symlinks.
pub(crate) fn references(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .filter_map(|l| l.strip_prefix("Read first: "))
        .flat_map(|line| line.split("; "))
        .filter(|s| !s.is_empty())
}

pub(crate) fn path_key<'a>(path: &'a str, home: Option<&str>) -> (bool, &'a str) {
    // Only the caller's home may stand for ~. Keep relative paths distinct.
    if let Some(home) = home.filter(|s| s.starts_with('/') && s.len() > 1)
        && let Some(tail) = path.strip_prefix(home)
        && tail.starts_with('/')
    {
        return (true, tail);
    }
    path.strip_prefix('~')
        .filter(|s| s.starts_with('/'))
        .map_or((false, path), |s| (true, s))
}

pub(crate) fn handoff_rows(store: &Store, scope: Option<&str>) -> Result<Vec<Memory>> {
    // Exclude purged threads even if a second harness also linked to that thread.
    let mut stmt = store.conn().prepare_cached(
        "SELECT session_id FROM purged_sessions UNION SELECT session_id FROM sessions WHERE purged
         UNION SELECT thread FROM sessions WHERE purged AND thread IS NOT NULL",
    )?;
    let purged = stmt
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<HashSet<String>>>()?;
    let filter = if scope.is_some() { "AND scope=?1" } else { "" };
    let sql = format!(
        "SELECT {MEMORY_COLUMNS} FROM memories WHERE kind='handoff' AND deleted=0
        AND private=0 AND trust IN ('owner','agent') AND scope IS NOT NULL AND session IS NOT NULL
        {filter} ORDER BY created,id"
    );
    let mut stmt = store.conn().prepare_cached(&sql)?;
    let params = rusqlite::params_from_iter(scope);
    let mut out = Vec::new();
    for row in stmt.query_map(params, memory_from_row)? {
        let m = row?;
        if m.author
            .session
            .as_ref()
            .is_some_and(|s| !purged.contains(s))
        {
            out.push(m);
        }
    }
    Ok(out)
}

pub fn file_history(
    store: &Store,
    scope: &str,
    path: &str,
    home: Option<&str>,
) -> Result<Vec<FileHit>> {
    let scope = resolve_scope(store, scope.trim())?;
    let path = path.split_whitespace().collect::<Vec<_>>().join(" ");
    let key = path_key(&path, home);
    let mut hits = Vec::new();
    for m in handoff_rows(store, Some(&scope))?.into_iter().rev() {
        if references(&m.text).any(|v| path_key(v, home) == key) {
            // A note of another kind can replace a handoff too. A replacement has the higher
            // number, so the walk ends, even in a damaged file whose links loop.
            let mut current = m.id;
            while let Some(newer) = store.replacements_of(current)?.pop()
                && newer.id > current
            {
                current = newer.id;
            }
            hits.push(FileHit { memory: m, current });
            if hits.len() == 5 {
                break;
            }
        }
    }
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brief::fixtures::*;
    use crate::{Kind, NewHandoff, NewMemory, Principal, Trust, handoff::handoff};

    fn read_first(path: &str) -> NewHandoff {
        NewHandoff {
            scope: "project".into(),
            worked_on: "read /tmp/test.rs".into(),
            decided: String::new(),
            changed: String::new(),
            open: String::new(),
            read_first: vec![path.into()],
            skills: vec![],
        }
    }

    #[test]
    fn home_references_are_exact_and_disappear_on_session_purge() {
        let mut s = Store::open_in_memory().unwrap();
        session(&mut s, "a", Some("project"), Some("owner"), "test", 1, NOW);
        let by = who(Principal::claude(), "t-a");
        handoff(&mut s, &read_first("~/src/my file.rs"), &by, NOW).unwrap();
        let count = |s: &Store, path: &str| {
            file_history(s, "project", path, Some("/home/u"))
                .unwrap()
                .len()
        };
        assert_eq!(count(&s, "/home/u/src/my file.rs"), 1);
        assert_eq!(count(&s, "/src/my file.rs"), 0);
        assert_eq!(count(&s, "/tmp/test.rs"), 0);
        s.mark_session_purged(&key("a"), None).unwrap();
        assert_eq!(count(&s, "~/src/my file.rs"), 0);
    }

    #[test]
    fn a_handoff_that_a_note_replaced_is_history_and_names_the_newest_note() {
        let mut s = Store::open_in_memory().unwrap();
        let by = who(Principal::claude(), "t-a");
        let pass = handoff(&mut s, &read_first("src/main.rs"), &by, NOW)
            .unwrap()
            .id;
        let mut newest = pass;
        for text in ["The port is 8098 now", "The port is 9100 since the move"] {
            let correction = NewMemory {
                text: text.into(),
                kind: Kind::Fact,
                tags: vec![],
                scope: Some("project".into()),
                source: "conversation".into(),
                supersedes: Some(newest),
                private: false,
            };
            newest = s
                .insert(&correction, &by, Trust::Agent, None, NOW + 1)
                .unwrap();
        }
        let found = |s: &Store| {
            let hits = file_history(s, "project", "src/main.rs", None).unwrap();
            hits.iter()
                .map(|h| (h.memory.id, h.current))
                .collect::<Vec<_>>()
        };
        assert_eq!(found(&s), [(pass, newest)]);
        s.conn()
            .execute(
                "UPDATE memories SET supersedes = ?1 WHERE id = ?2",
                [newest, pass],
            )
            .unwrap();
        assert_eq!(found(&s), [(pass, newest)], "links that loop");
    }
}
