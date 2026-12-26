//! Rebuild continuation cases from surviving records. Later handoffs supply
//! labels, never candidates. No saved dataset to invalidate on forget or purge.
use crate::history::{handoff_rows, path_key, references};
use crate::{Memory, Result, Store};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Default, Debug, Serialize, Deserialize)]
pub struct Evaluation {
    pub threads: usize,
    pub prior_scope_threads: usize,
    pub first_scope_hits: usize,
    pub any_scope_hits: usize,
    pub reused_paths: usize,
    pub recent_paths: usize,
    pub returned_paths: usize,
    pub cited_decisions: usize,
    pub returned_decisions: usize,
}

impl std::fmt::Display for Evaluation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Owner threads with handoffs  {}", self.threads)?;
        writeln!(
            f,
            "First scoped brief matched a prior project  {}/{}",
            self.first_scope_hits, self.prior_scope_threads
        )?;
        writeln!(
            f,
            "Any scoped brief matched a prior project  {}/{}",
            self.any_scope_hits, self.prior_scope_threads
        )?;
        writeln!(
            f,
            "Reused paths in three latest live handoffs  {}/{}",
            self.recent_paths, self.reused_paths
        )?;
        writeln!(
            f,
            "Reused paths in returned note IDs  {}/{}",
            self.returned_paths, self.reused_paths
        )?;
        writeln!(
            f,
            "Cited decisions in returned note IDs  {}/{}",
            self.returned_decisions, self.cited_decisions
        )?;
        write!(
            f,
            "IDs may represent shortened handoffs. These counts measure retrieval opportunities, not use."
        )
    }
}

struct Read {
    ts: i64,
    brief: Option<String>,
    ids: Vec<i64>,
}

fn reads(store: &Store, since: i64) -> Result<HashMap<String, Vec<Read>>> {
    let mut stmt = store.conn().prepare_cached(
        "SELECT DISTINCT s.thread,l.id,l.ts,CASE WHEN l.op='brief' THEN l.scope END,l.ids
         FROM read_log l JOIN sessions s ON s.machine=l.machine AND
           (s.thread=l.session OR s.session_id=l.session OR
            (s.harness='cursor' AND l.session='agent-'||s.session_id))
         WHERE l.ts>=?1 AND l.op IN ('brief','recall','file_history')
           AND s.opened_by='owner' AND s.parent IS NULL AND s.purged=0 AND s.thread IS NOT NULL
         ORDER BY l.ts,l.id",
    )?;
    let mut rows = stmt.query([since])?;
    let mut out: HashMap<String, Vec<Read>> = HashMap::new();
    while let Some(row) = rows.next()? {
        out.entry(row.get(0)?).or_default().push(Read {
            ts: row.get(2)?,
            brief: row.get(3)?,
            ids: serde_json::from_str(&row.get::<_, String>(4)?)?,
        });
    }
    Ok(out)
}

fn citations(text: &str) -> impl Iterator<Item = i64> + '_ {
    text.split('#')
        .skip(1)
        .filter_map(|s| s.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok())
}

// Exclude URLs and bare commit IDs from path counts. Keep relative paths.
fn paths<'a>(m: &'a Memory, home: Option<&str>) -> impl Iterator<Item = (bool, &'a str)> {
    references(&m.text)
        .filter(|p| !p.contains("://") && (p.contains('/') || p.contains('.')))
        .map(move |p| path_key(p, home))
}

// One chronological sweep. Each older handoff enters this index once,
// regardless of how many later threads use its scope.
#[derive(Default)]
struct Past<'a> {
    live: BTreeSet<(i64, i64)>,
    sources: HashMap<(bool, &'a str), HashSet<i64>>,
    decisions: HashSet<i64>,
}

impl<'a> Past<'a> {
    fn add(&mut self, m: &'a Memory, home: Option<&str>, created: &HashMap<i64, i64>) {
        if let Some(id) = m.supersedes
            && let Some(&at) = created.get(&id)
        {
            self.live.remove(&(at, id));
        }
        self.live.insert((m.created, m.id));
        for key in paths(m, home) {
            self.sources.entry(key).or_default().insert(m.id);
        }
        if m.text.lines().any(|l| l.starts_with("Decided: ")) {
            self.decisions.insert(m.id);
        }
    }
}

pub fn evaluate(store: &Store, since: i64, home: Option<&str>) -> Result<Evaluation> {
    let notes = handoff_rows(store, None)?;
    let reads = reads(store, since)?;
    let mut by_thread: HashMap<&str, Vec<&Memory>> = HashMap::new();
    let mut created = HashMap::new();
    for m in &notes {
        by_thread
            .entry(m.author.session.as_deref().unwrap())
            .or_default()
            .push(m);
        created.insert(m.id, m.created);
    }
    let mut timeline = notes.iter().peekable();
    let mut past: HashMap<&str, Past> = HashMap::new();
    let mut stmt = store.conn().prepare_cached(
        "SELECT thread,min(first_ts) FROM sessions WHERE parent IS NULL AND opened_by='owner'
         AND purged=0 AND thread IS NOT NULL GROUP BY thread HAVING min(first_ts)>=?1 ORDER BY min(first_ts)",
    )?;
    let threads = stmt.query_map([since], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
    })?;
    let mut report = Evaluation::default();
    for row in threads {
        let (thread, start) = row?;
        let Some(own) = by_thread.get(thread.as_str()) else {
            continue;
        };
        let end = own[0].created;
        if end < start {
            continue;
        }
        report.threads += 1;
        let traffic = reads.get(&thread).map_or(&[][..], Vec::as_slice);
        while let Some(m) = timeline.next_if(|m| m.created < start) {
            past.entry(m.scope.as_deref().unwrap())
                .or_default()
                .add(m, home, &created);
        }
        let mut targets = HashSet::new();
        let mut seen_paths = HashSet::new();
        let mut seen_decisions = HashSet::new();
        let mut returned = HashSet::new();
        let mut activity = traffic.iter().filter(|r| r.ts >= start).peekable();
        for label in own {
            let scope = label.scope.as_deref().unwrap();
            let Some(prior) = past.get(scope) else {
                continue;
            };
            targets.insert(scope);
            // Do not give credit for a lookup at or after the citation.
            while let Some(read) = activity.next_if(|r| r.ts < label.created) {
                returned.extend(read.ids.iter().copied());
            }
            for key in paths(label, home) {
                if !seen_paths.insert((scope, key)) {
                    continue;
                }
                let Some(ids) = prior.sources.get(&key) else {
                    continue;
                };
                report.reused_paths += 1;
                let mut recent = prior.live.iter().rev().take(crate::brief::BRIEF_HANDOFFS);
                report.recent_paths += usize::from(recent.any(|(_, id)| ids.contains(id)));
                report.returned_paths += usize::from(!ids.is_disjoint(&returned));
            }
            for id in citations(&label.text) {
                if prior.decisions.contains(&id) && seen_decisions.insert(id) {
                    report.cited_decisions += 1;
                    report.returned_decisions += usize::from(returned.contains(&id));
                }
            }
        }
        if !targets.is_empty() {
            report.prior_scope_threads += 1;
            let mut scopes = traffic
                .iter()
                .filter(|r| r.ts >= start && r.ts < end)
                .filter_map(|r| r.brief.as_deref());
            report.first_scope_hits +=
                usize::from(scopes.clone().next().is_some_and(|s| targets.contains(s)));
            report.any_scope_hits += usize::from(scopes.any(|s| targets.contains(s)));
        }
    }
    Ok(report)
}
