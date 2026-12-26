//! Ranked recall: what an agent gets back for a question, and which memories are overdue.

use std::collections::{HashMap, HashSet};

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::render::{estimate_tokens, render_block};
use crate::scopes::ScopeMatcher;
use crate::store::{MEMORY_COLUMNS, memory_from_row};
use crate::wire::ListCursor;
use crate::{Memory, Principal, Result, Store, Trust};

/// Results per recall when the caller does not say.
pub const DEFAULT_K: usize = 5;
/// Tokens of rendered notes per recall when the caller does not say.
pub const DEFAULT_BUDGET_TOKENS: usize = 1_500;

/// How many matches are ranked before the top `k` are cut. Visibility and liveness are
/// filtered in SQL first, so this only bounds the work on a very common word.
const CANDIDATES: usize = 200;
/// A question longer than this many distinct words is cut, so the FTS query stays small.
const MAX_TERMS: usize = 32;
/// A memory's recency weight halves every this long, down to `RECENCY_FLOOR` of itself.
const HALF_LIFE_SECS: f64 = 90.0 * 86_400.0;
const RECENCY_FLOOR: f64 = 0.75;
/// Past `review_by`, a memory's score is multiplied by this: it falls below a fresh match
/// of similar relevance but is not hidden.
const STALE_FACTOR: f64 = 0.5;
/// Exact-scope affinity when the caller explicitly scoped the recall (`scope: Some(s)`).
const SCOPE_EXACT_BOOST: f64 = 1.25;
/// Scope-match boost when an unscoped query names a known scope or alias.
const SCOPE_MENTION_BOOST: f64 = 1.30;
/// Base relevance for scope-filed notes when an unscoped query names only a scope/alias.
const SCOPE_ONLY_RELEVANCE: f64 = 0.65;
/// Maximum number of oversized items `fill` may skip over while looking for smaller
/// high-ranked items that still fit the remaining token budget.
const FILL_SKIP_LIMIT: usize = 2;

/// Ultra-high-frequency English function words dropped from FTS queries when at least one
/// content term remains. Sorted for binary search.
const STOPWORDS: &[&str] = &[
    "a", "about", "also", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "during", "for", "from", "had", "has", "have", "how", "i",
    "if", "in", "into", "is", "it", "its", "just", "me", "my", "of", "on", "or", "our", "should",
    "so", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your",
];

/// A memory a reader may see: not deleted, not replaced by a live memory, and not another
/// agent's private one. `?1` is the viewer and `?2` whether the viewer is the owner.
/// `validate::find_duplicate` reuses it, so a duplicate is always something recall would show.
pub(crate) const VISIBLE_AND_LIVE: &str = "deleted = 0 \
     AND (private = 0 OR principal = ?1 OR ?2) \
     AND NOT EXISTS (SELECT 1 FROM memories newer \
                     WHERE newer.supersedes = memories.id AND newer.deleted = 0)";

/// On the wire every field but `text` may be left out, taking the defaults of [`RecallQuery::new`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallQuery {
    pub text: String,
    /// `Some(s)` limits results to scope `s` plus global (scope-less) memories; `None`
    /// searches every scope.
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default = "default_k")]
    pub k: usize,
    #[serde(default = "default_budget_tokens")]
    pub budget_tokens: usize,
}

fn default_k() -> usize {
    DEFAULT_K
}

fn default_budget_tokens() -> usize {
    DEFAULT_BUDGET_TOKENS
}

impl RecallQuery {
    pub fn new(text: impl Into<String>) -> RecallQuery {
        RecallQuery {
            text: text.into(),
            scope: None,
            k: DEFAULT_K,
            budget_tokens: DEFAULT_BUDGET_TOKENS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recalled {
    pub memory: Memory,
    /// Past its `review_by`: still returned, but ranked lower and labelled.
    pub stale: bool,
}

/// Whether `viewer` may see `m`: it is not private, or `viewer` wrote it, or `viewer` is the
/// owner. Says nothing about deletion.
pub fn visible(m: &Memory, viewer: &Principal) -> bool {
    !m.private || &m.author.principal == viewer || viewer.is_owner()
}

/// The memories `viewer` may see that best answer `q`, best first, at most `q.k` of them
/// and, past the first, no more than `q.budget_tokens` of rendered text.
///
/// Matches are ranked by BM25 over text and tags, nudged by query-term coverage, scope
/// affinity, recency and trust, with stale ones demoted. A query with no words in it (empty,
/// or only punctuation) returns the most recent memories instead. Deleted memories, and ones
/// a live memory supersedes, never appear.
pub fn recall(
    store: &Store,
    q: &RecallQuery,
    viewer: &Principal,
    now: i64,
) -> Result<Vec<Recalled>> {
    recall_in(store, None, q, viewer, now)
}

/// [`recall`] using an already-loaded [`ScopeMatcher`], avoiding repeated scope table scans.
pub fn recall_with_matcher(
    store: &Store,
    matcher: &ScopeMatcher,
    q: &RecallQuery,
    viewer: &Principal,
    now: i64,
) -> Result<Vec<Recalled>> {
    recall_in(store, Some(matcher), q, viewer, now)
}

fn recall_in(
    store: &Store,
    matcher: Option<&ScopeMatcher>,
    q: &RecallQuery,
    viewer: &Principal,
    now: i64,
) -> Result<Vec<Recalled>> {
    if q.k == 0 {
        return Ok(Vec::new());
    }
    // Whatever the caller asks for, no more than the ranked candidates can come back.
    let k = q.k.min(CANDIDATES);
    // A blank scope asks for every scope; a non-blank scope resolves through aliases, with a
    // single indexed lookup when no matcher is loaded.
    let asked = q.scope.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let scope = match (asked, matcher) {
        (None, _) => None,
        (Some(s), Some(matcher)) => Some(matcher.resolve(s)),
        (Some(s), None) => Some(crate::scopes::resolve_scope(store, s)?),
    };
    let terms = fts_terms(&q.text);
    let ranked = if terms.is_empty() {
        most_recent(store, scope.as_deref(), viewer, now)?
    } else {
        // Only a query with no scope of its own is searched for the names of scopes.
        let loaded;
        let matcher = match (&scope, matcher) {
            (Some(_), _) => None,
            (None, Some(matcher)) => Some(matcher),
            (None, None) => {
                loaded = ScopeMatcher::load(store)?;
                Some(&loaded)
            }
        };
        matches(
            store,
            matcher,
            &terms,
            &q.text,
            scope.as_deref(),
            k,
            viewer,
            now,
        )?
    };
    Ok(fill(ranked, k, q.budget_tokens, render_block))
}

/// Memories past their `review_by` that `viewer` may see, the longest overdue first, at most
/// `MAX_LIST` of them.
pub fn stale(store: &Store, viewer: &Principal, now: i64) -> Result<Vec<Memory>> {
    let sql = format!(
        "SELECT {MEMORY_COLUMNS} FROM memories \
         WHERE {VISIBLE_AND_LIVE} AND review_by IS NOT NULL AND review_by < ?3 \
         ORDER BY review_by, id LIMIT {MAX_LIST}"
    );
    let mut stmt = store.conn().prepare_cached(&sql)?;
    let rows = stmt.query_map(params![viewer, viewer.is_owner(), now], memory_from_row)?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// At most this many memories per `list`.
pub const MAX_LIST: usize = 1_000;

/// Up to `limit` (at most `MAX_LIST`) memories `viewer` may see, newest first. `Some(s)`
/// keeps only scope `s`; `None` lists every scope. Like recall, it leaves out deleted and
/// replaced memories.
pub fn list(
    store: &Store,
    scope: Option<&str>,
    limit: usize,
    viewer: &Principal,
) -> Result<Vec<Memory>> {
    list_page(store, scope, limit, None, viewer)
}

/// One page of [`list`]: the memories that come after `before` in listing order (`None`
/// starts at the newest). Reading page after page, each from the last memory of the one
/// before, visits every memory once even while new ones are being written.
pub fn list_page(
    store: &Store,
    scope: Option<&str>,
    limit: usize,
    before: Option<ListCursor>,
    viewer: &Principal,
) -> Result<Vec<Memory>> {
    list_page_for(store, scope, limit, before, viewer, true)
}

/// [`list_page`], with notes of kind `handoff` left out in SQL when `handoffs` is false, so a
/// page is never short of its limit because of them.
pub fn list_page_for(
    store: &Store,
    scope: Option<&str>,
    limit: usize,
    before: Option<ListCursor>,
    viewer: &Principal,
    handoffs: bool,
) -> Result<Vec<Memory>> {
    let exclude = if handoffs {
        None
    } else {
        Some(crate::Kind::Handoff)
    };
    let lim = limit.min(MAX_LIST) as i64;
    let before_created = before.map(|c| c.created);
    let before_id = before.map(|c| c.id);
    // Split scoped vs unscoped queries so SQLite uses the matching partial index
    // (`memories_live_scope_created` vs `memories_live_created`) without sorting.
    match scope {
        Some(scope) => {
            let sql = format!(
                "SELECT {MEMORY_COLUMNS} FROM memories \
                 WHERE {VISIBLE_AND_LIVE} AND scope = ?3 \
                   AND (?5 IS NULL OR created < ?5 OR (created = ?5 AND id < ?6)) \
                   AND (?7 IS NULL OR kind != ?7) \
                 ORDER BY created DESC, id DESC LIMIT ?4"
            );
            let mut stmt = store.conn().prepare_cached(&sql)?;
            let rows = stmt.query_map(
                params![
                    viewer,
                    viewer.is_owner(),
                    scope,
                    lim,
                    before_created,
                    before_id,
                    exclude,
                ],
                memory_from_row,
            )?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        }
        None => {
            let sql = format!(
                "SELECT {MEMORY_COLUMNS} FROM memories \
                 WHERE {VISIBLE_AND_LIVE} \
                   AND (?4 IS NULL OR created < ?4 OR (created = ?4 AND id < ?5)) \
                   AND (?6 IS NULL OR kind != ?6) \
                 ORDER BY created DESC, id DESC LIMIT ?3"
            );
            let mut stmt = store.conn().prepare_cached(&sql)?;
            let rows = stmt.query_map(
                params![
                    viewer,
                    viewer.is_owner(),
                    lim,
                    before_created,
                    before_id,
                    exclude,
                ],
                memory_from_row,
            )?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        }
    }
}

fn is_stopword(word: &str) -> bool {
    STOPWORDS.binary_search(&word).is_ok()
}

/// Distinct lowercased alphanumeric terms of `text`, dropping English stopwords when at least
/// one content term remains (up to [`MAX_TERMS`]).
pub(crate) fn fts_terms(text: &str) -> Vec<String> {
    let mut content: Vec<String> = Vec::new();
    let mut all: Vec<String> = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() {
            continue;
        }
        let word = word.to_lowercase();
        if all.len() < MAX_TERMS && !all.contains(&word) {
            all.push(word.clone());
        }
        if !is_stopword(&word) && content.len() < MAX_TERMS && !content.contains(&word) {
            content.push(word);
        }
    }
    if content.is_empty() { all } else { content }
}

/// Formats `terms` as a quoted FTS5 `OR` query.
pub(crate) fn fts_query_or(terms: &[String]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let quoted: Vec<String> = terms.iter().map(|t| format!("\"{t}\"")).collect();
    Some(quoted.join(" OR "))
}

/// Formats `terms` as a quoted FTS5 `AND` query.
pub(crate) fn fts_query_and(terms: &[String]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let quoted: Vec<String> = terms.iter().map(|t| format!("\"{t}\"")).collect();
    Some(quoted.join(" AND "))
}

/// Counts how many distinct query `terms` appear as whole alphanumeric tokens in `text` or
/// `tags` (or in `extra_covered` for scope-matched terms).
pub(crate) fn count_covered_terms(
    terms: &[String],
    text: &str,
    tags: &[String],
    extra_covered: Option<&HashSet<String>>,
) -> usize {
    if terms.len() <= 1 {
        return terms.len();
    }
    let mut found = vec![false; terms.len()];
    let mut count = 0usize;
    if let Some(extra) = extra_covered {
        for (i, term) in terms.iter().enumerate() {
            if extra.contains(term) {
                found[i] = true;
                count += 1;
            }
        }
        if count == terms.len() {
            return count;
        }
    }
    let mut check_tokens = |s: &str| -> bool {
        for tok in s.split(|c: char| !c.is_alphanumeric()) {
            if tok.is_empty() {
                continue;
            }
            for (i, term) in terms.iter().enumerate() {
                if !found[i] && eq_lower(tok, term) {
                    found[i] = true;
                    count += 1;
                    if count == terms.len() {
                        return true;
                    }
                }
            }
        }
        false
    };
    if !check_tokens(text) {
        for tag in tags {
            if check_tokens(tag) {
                break;
            }
        }
    }
    count
}

#[inline]
fn eq_lower(raw: &str, lower: &str) -> bool {
    if raw.is_ascii() && lower.is_ascii() {
        raw.eq_ignore_ascii_case(lower)
    } else {
        raw.to_lowercase() == lower
    }
}

fn query_fts_memories(
    store: &Store,
    fts: &str,
    scope: Option<&str>,
    viewer: &Principal,
    limit: usize,
) -> Result<Vec<(Memory, f64)>> {
    let lim = limit as i64;
    match scope {
        Some(scope) => {
            let sql = format!(
                "SELECT {MEMORY_COLUMNS}, f.rank \
                 FROM (SELECT rowid AS fid, bm25(memories_fts, 1.0, 1.5) AS rank \
                       FROM memories_fts WHERE memories_fts MATCH ?4) AS f \
                 JOIN memories ON memories.id = f.fid \
                 WHERE {VISIBLE_AND_LIVE} AND (scope IS NULL OR scope = ?3) \
                 ORDER BY f.rank LIMIT ?5"
            );
            let mut stmt = store.conn().prepare_cached(&sql)?;
            let rows = stmt
                .query_map(params![viewer, viewer.is_owner(), scope, fts, lim], |row| {
                    Ok((memory_from_row(row)?, row.get::<_, f64>(16)?))
                })?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        }
        None => {
            let sql = format!(
                "SELECT {MEMORY_COLUMNS}, f.rank \
                 FROM (SELECT rowid AS fid, bm25(memories_fts, 1.0, 1.5) AS rank \
                       FROM memories_fts WHERE memories_fts MATCH ?3) AS f \
                 JOIN memories ON memories.id = f.fid \
                 WHERE {VISIBLE_AND_LIVE} \
                 ORDER BY f.rank LIMIT ?4"
            );
            let mut stmt = store.conn().prepare_cached(&sql)?;
            let rows = stmt.query_map(params![viewer, viewer.is_owner(), fts, lim], |row| {
                Ok((memory_from_row(row)?, row.get::<_, f64>(16)?))
            })?;
            Ok(rows.collect::<rusqlite::Result<_>>()?)
        }
    }
}

/// FTS matches within one exact scope only (used to ensure scope-mentioned queries never lose
/// scoped matches to unrelated scopes).
fn query_fts_exact_scope(
    store: &Store,
    fts: &str,
    scope: &str,
    viewer: &Principal,
    limit: usize,
) -> Result<Vec<(Memory, f64)>> {
    let sql = format!(
        "SELECT {MEMORY_COLUMNS}, f.rank \
         FROM (SELECT rowid AS fid, bm25(memories_fts, 1.0, 1.5) AS rank \
               FROM memories_fts WHERE memories_fts MATCH ?4) AS f \
         JOIN memories ON memories.id = f.fid \
         WHERE {VISIBLE_AND_LIVE} AND scope = ?3 \
         ORDER BY f.rank LIMIT ?5"
    );
    let mut stmt = store.conn().prepare_cached(&sql)?;
    let rows = stmt.query_map(
        params![viewer, viewer.is_owner(), scope, fts, limit as i64],
        |row| Ok((memory_from_row(row)?, row.get::<_, f64>(16)?)),
    )?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Recent live visible memories filed directly under `scope` (used when an unscoped recall
/// query names only a scope or alias).
fn recent_in_exact_scope(
    store: &Store,
    scope: &str,
    viewer: &Principal,
    limit: usize,
) -> Result<Vec<Memory>> {
    let sql = format!(
        "SELECT {MEMORY_COLUMNS} FROM memories \
         WHERE {VISIBLE_AND_LIVE} AND scope = ?3 \
         ORDER BY created DESC, id DESC LIMIT ?4"
    );
    let mut stmt = store.conn().prepare_cached(&sql)?;
    let rows = stmt.query_map(
        params![viewer, viewer.is_owner(), scope, limit as i64],
        memory_from_row,
    )?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// FTS matches for `terms`, best first.
#[allow(clippy::too_many_arguments)]
fn matches(
    store: &Store,
    matcher: Option<&ScopeMatcher>,
    terms: &[String],
    raw_text: &str,
    scope: Option<&str>,
    k: usize,
    viewer: &Principal,
    now: i64,
) -> Result<Vec<Recalled>> {
    // For unscoped queries, recognize scope names and aliases mentioned in the query text so
    // notes filed under that scope (even without repeating its name in `text`) surface cleanly.
    let scope_hits = match (scope, matcher) {
        (None, Some(m)) => m.find(raw_text),
        _ => Vec::new(),
    };
    let mut matched_scope_terms: HashMap<&str, HashSet<String>> = HashMap::new();
    let mut all_scope_word_terms: HashSet<String> = HashSet::new();
    for hit in &scope_hits {
        let words: HashSet<String> = hit
            .word
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect();
        all_scope_word_terms.extend(words.iter().cloned());
        matched_scope_terms
            .entry(hit.scope.as_str())
            .or_default()
            .extend(words);
    }

    // Fast AND-intersection first when there are 2..=6 terms and no unscoped scope-mention
    // ambiguity; falls back to OR unless AND already provides ample candidates for reranking.
    let min_and_hits = (k.saturating_mul(4)).clamp(16, CANDIDATES);
    let mut found: Vec<(Memory, Option<f64>)> = Vec::new();
    let mut seen_ids: HashSet<i64> = HashSet::new();

    let use_and_fast = scope_hits.is_empty() && (2..=6).contains(&terms.len());
    let mut got_enough_and = false;
    let mut or_hit_cap = false;
    if use_and_fast && let Some(and_fts) = fts_query_and(terms) {
        let and_rows = query_fts_memories(store, &and_fts, scope, viewer, CANDIDATES)?;
        if and_rows.len() >= min_and_hits {
            got_enough_and = true;
            for (m, rank) in and_rows {
                seen_ids.insert(m.id);
                found.push((m, Some(rank)));
            }
        }
    }

    if !got_enough_and && let Some(or_fts) = fts_query_or(terms) {
        let or_rows = query_fts_memories(store, &or_fts, scope, viewer, CANDIDATES)?;
        or_hit_cap = or_rows.len() >= CANDIDATES;
        for (m, rank) in or_rows {
            if seen_ids.insert(m.id) {
                found.push((m, Some(rank)));
            }
        }
    }

    // Supplement unscoped queries that name a known scope or alias.
    if !scope_hits.is_empty() {
        let non_scope_terms: Vec<String> = terms
            .iter()
            .filter(|t| !all_scope_word_terms.contains(*t))
            .cloned()
            .collect();
        if let Some(sub_fts) = fts_query_or(&non_scope_terms) {
            // If the unscoped OR query did not hit CANDIDATES, every matching note in every
            // scope is already in `found`, so a per-scope FTS query would be redundant.
            if or_hit_cap {
                let per_scope = (CANDIDATES / scope_hits.len().max(1)).max(20);
                for hit in &scope_hits {
                    for (m, rank) in
                        query_fts_exact_scope(store, &sub_fts, &hit.scope, viewer, per_scope)?
                    {
                        if seen_ids.insert(m.id) {
                            found.push((m, Some(rank)));
                        }
                    }
                }
            }
        } else {
            // Query named only scope(s)/alias(es): surface recent notes filed in those scopes
            // even when they don't repeat the scope name in their text or tags.
            let per_scope = (CANDIDATES / scope_hits.len().max(1)).max(20);
            for hit in &scope_hits {
                for m in recent_in_exact_scope(store, &hit.scope, viewer, per_scope)? {
                    if seen_ids.insert(m.id) {
                        found.push((m, None));
                    }
                }
            }
        }
    }

    // BM25 is negative, more negative for a better match. Scale to 0..=1 against the best
    // match, so the recency, coverage, scope and trust nudges mean the same on any corpus.
    let best = found
        .iter()
        .filter_map(|(_, rank)| rank.map(|r| -r))
        .fold(0.0, f64::max);
    let total_terms = terms.len().max(1) as f64;

    let mut scored: Vec<(f64, Recalled)> = found
        .into_iter()
        .map(|(memory, rank)| {
            let relevance = match rank {
                Some(r) if best > 0.0 => (-r).max(0.0) / best,
                Some(_) => 1.0,
                None => SCOPE_ONLY_RELEVANCE,
            };
            let extra_covered = memory
                .scope
                .as_deref()
                .and_then(|sc| matched_scope_terms.get(sc));
            let coverage = if terms.len() >= 2 {
                let covered = count_covered_terms(terms, &memory.text, &memory.tags, extra_covered);
                0.45 + 0.55 * (covered as f64 / total_terms)
            } else {
                1.0
            };
            let scope_boost = if let Some(req_scope) = scope {
                if memory.scope.as_deref() == Some(req_scope) {
                    SCOPE_EXACT_BOOST
                } else {
                    1.0
                }
            } else if extra_covered.is_some() {
                SCOPE_MENTION_BOOST
            } else {
                1.0
            };
            let stale = is_stale(&memory, now);
            let score = relevance
                * coverage
                * scope_boost
                * recency(&memory, now)
                * trust_weight(memory.trust)
                * if stale { STALE_FACTOR } else { 1.0 };
            (score, Recalled { memory, stale })
        })
        .collect();
    // Ties go to the newer id.
    scored.sort_by(|(a, x), (b, y)| b.total_cmp(a).then(y.memory.id.cmp(&x.memory.id)));
    scored.truncate(CANDIDATES);
    Ok(scored.into_iter().map(|(_, item)| item).collect())
}

/// The newest memories, fresh before stale. When `scope` is given, notes in that scope come
/// ahead of global notes within each freshness tier.
fn most_recent(
    store: &Store,
    scope: Option<&str>,
    viewer: &Principal,
    now: i64,
) -> Result<Vec<Recalled>> {
    let memories: Vec<Memory> = match scope {
        Some(scope) => {
            // Two indexed queries (exact scope + global) avoid a full-table scan with OR.
            let scoped_sql = format!(
                "SELECT {MEMORY_COLUMNS} FROM memories \
                 WHERE {VISIBLE_AND_LIVE} AND scope = ?3 \
                 ORDER BY created DESC, id DESC LIMIT {CANDIDATES}"
            );
            let global_sql = format!(
                "SELECT {MEMORY_COLUMNS} FROM memories \
                 WHERE {VISIBLE_AND_LIVE} AND scope IS NULL \
                 ORDER BY created DESC, id DESC LIMIT {CANDIDATES}"
            );
            let mut out = Vec::new();
            {
                let mut stmt = store.conn().prepare_cached(&scoped_sql)?;
                let rows =
                    stmt.query_map(params![viewer, viewer.is_owner(), scope], memory_from_row)?;
                for row in rows {
                    out.push(row?);
                }
            }
            {
                let mut stmt = store.conn().prepare_cached(&global_sql)?;
                let rows = stmt.query_map(params![viewer, viewer.is_owner()], memory_from_row)?;
                for row in rows {
                    out.push(row?);
                }
            }
            out.sort_by(|a, b| {
                is_stale(a, now)
                    .cmp(&is_stale(b, now))
                    .then(a.scope.is_none().cmp(&b.scope.is_none()))
                    .then(b.created.cmp(&a.created))
                    .then(b.id.cmp(&a.id))
            });
            out.truncate(CANDIDATES);
            out
        }
        None => {
            let sql = format!(
                "SELECT {MEMORY_COLUMNS} FROM memories \
                 WHERE {VISIBLE_AND_LIVE} \
                 ORDER BY (review_by IS NOT NULL AND review_by < ?3), created DESC, id DESC \
                 LIMIT {CANDIDATES}"
            );
            let mut stmt = store.conn().prepare_cached(&sql)?;
            let rows = stmt.query_map(params![viewer, viewer.is_owner(), now], memory_from_row)?;
            rows.collect::<rusqlite::Result<_>>()?
        }
    };
    Ok(memories
        .into_iter()
        .map(|memory| {
            let stale = is_stale(&memory, now);
            Recalled { memory, stale }
        })
        .collect())
}

/// The first `k` of `ranked` that fit the token budget, counting each as `block` renders it. The
/// first always goes in, so a question with any match gets an answer. Up to [`FILL_SKIP_LIMIT`]
/// oversized items may be skipped so a single long handoff does not leave remaining budget
/// unused when a concise high-ranked note follows right behind it.
pub(crate) fn fill<T>(
    ranked: Vec<T>,
    k: usize,
    budget_tokens: usize,
    block: fn(&T) -> String,
) -> Vec<T> {
    let mut out = Vec::new();
    let mut used = 0;
    let mut skipped = 0;
    for item in ranked {
        if out.len() == k {
            break;
        }
        let cost = estimate_tokens(&block(&item));
        if !out.is_empty() && used + cost > budget_tokens {
            skipped += 1;
            if skipped > FILL_SKIP_LIMIT {
                break;
            }
            continue;
        }
        used += cost;
        out.push(item);
    }
    out
}

pub(crate) fn is_stale(m: &Memory, now: i64) -> bool {
    m.review_by.is_some_and(|due| due < now)
}

/// `RECENCY_FLOOR` to 1: a memory from now counts in full, one a half-life old a little
/// less, one from long ago `RECENCY_FLOOR` of that.
fn recency(m: &Memory, now: i64) -> f64 {
    let age = now.saturating_sub(m.created).max(0) as f64;
    RECENCY_FLOOR + (1.0 - RECENCY_FLOOR) * 0.5_f64.powf(age / HALF_LIFE_SECS)
}

/// A small edge, owner over agent over local-model over web.
fn trust_weight(t: Trust) -> f64 {
    match t {
        Trust::Owner => 1.0,
        Trust::Agent => 0.95,
        Trust::LocalModel => 0.9,
        Trust::Web => 0.85,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Author, Kind, NewMemory, Trust};

    const NOW: i64 = 1_796_000_000;
    const DAY: i64 = 86_400;

    fn author(principal: Principal) -> Author {
        Author {
            principal,
            machine: "rack".into(),
            session: None,
        }
    }

    fn mem(text: &str) -> NewMemory {
        NewMemory {
            text: text.into(),
            kind: Kind::Fact,
            tags: vec![],
            scope: None,
            source: "conversation".into(),
            supersedes: None,
            private: false,
        }
    }

    fn tagged(text: &str, tags: &[&str]) -> NewMemory {
        NewMemory {
            tags: tags.iter().map(|t| t.to_string()).collect(),
            ..mem(text)
        }
    }

    fn scoped(text: &str, scope: &str) -> NewMemory {
        NewMemory {
            scope: Some(scope.into()),
            ..mem(text)
        }
    }

    /// Stored by Claude, now.
    fn put(s: &mut Store, m: &NewMemory) -> i64 {
        put_as(s, m, Principal::claude(), Trust::Agent, NOW, None)
    }

    fn put_as(
        s: &mut Store,
        m: &NewMemory,
        who: Principal,
        trust: Trust,
        created: i64,
        review_by: Option<i64>,
    ) -> i64 {
        s.insert(m, &author(who), trust, review_by, created)
            .unwrap()
    }

    fn ids(items: &[Recalled]) -> Vec<i64> {
        items.iter().map(|r| r.memory.id).collect()
    }

    fn ask(s: &Store, text: &str) -> Vec<Recalled> {
        recall(s, &RecallQuery::new(text), &Principal::claude(), NOW).unwrap()
    }

    #[test]
    fn list_is_newest_first_visible_live_and_scoped() {
        let mut s = Store::open_in_memory().unwrap();
        let old = put_as(
            &mut s,
            &mem("old shared note"),
            Principal::claude(),
            Trust::Agent,
            NOW - DAY,
            None,
        );
        let newer = put(&mut s, &scoped("newer scoped note", "mica"));
        let private = put_as(
            &mut s,
            &NewMemory {
                private: true,
                ..mem("llama private note")
            },
            Principal::llama(),
            Trust::LocalModel,
            NOW,
            None,
        );
        let gone = put(&mut s, &mem("forgotten note"));
        s.soft_delete(gone, &author(Principal::claude()), NOW)
            .unwrap();
        let replaced = put_as(
            &mut s,
            &mem("replaced note"),
            Principal::claude(),
            Trust::Agent,
            NOW - 2 * DAY,
            None,
        );
        let replacement = put(
            &mut s,
            &NewMemory {
                supersedes: Some(replaced),
                ..mem("replacement note")
            },
        );

        let ids = |v: Vec<Memory>| v.into_iter().map(|m| m.id).collect::<Vec<_>>();
        assert_eq!(
            ids(list(&s, None, 10, &Principal::claude()).unwrap()),
            vec![replacement, newer, old]
        );
        assert_eq!(
            ids(list(&s, None, 10, &Principal::owner()).unwrap()),
            vec![replacement, private, newer, old]
        );
        assert_eq!(
            ids(list(&s, None, 2, &Principal::claude()).unwrap()),
            vec![replacement, newer]
        );
        assert_eq!(
            ids(list(&s, Some("mica"), 10, &Principal::claude()).unwrap()),
            vec![newer]
        );
        assert!(list(&s, None, 0, &Principal::claude()).unwrap().is_empty());
    }

    #[test]
    fn pages_visit_every_memory_once_in_listing_order() {
        let mut s = Store::open_in_memory().unwrap();
        // Three memories share each second, so a cursor on time alone would skip or repeat.
        for i in 0..25_i64 {
            put_as(
                &mut s,
                &mem(&format!("note {i}")),
                Principal::claude(),
                Trust::Agent,
                NOW - i / 3,
                None,
            );
        }
        let viewer = Principal::claude();
        let whole: Vec<i64> = list(&s, None, 100, &viewer)
            .unwrap()
            .iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(whole.len(), 25);

        let mut paged = Vec::new();
        let mut before = None;
        loop {
            let page = list_page(&s, None, 7, before, &viewer).unwrap();
            let Some(last) = page.last() else { break };
            before = Some(ListCursor::after(last));
            paged.extend(page.iter().map(|m| m.id));
        }
        assert_eq!(paged, whole);

        // A memory written while paging is newer than every cursor: it is not seen twice, and
        // nothing already read is repeated.
        let page = list_page(&s, None, 7, None, &viewer).unwrap();
        let cursor = ListCursor::after(page.last().unwrap());
        put_as(
            &mut s,
            &mem("written meanwhile"),
            Principal::claude(),
            Trust::Agent,
            NOW + 5,
            None,
        );
        let next = list_page(&s, None, 7, Some(cursor), &viewer).unwrap();
        assert_eq!(
            next.iter().map(|m| m.id).collect::<Vec<_>>(),
            whole[7..14].to_vec()
        );
    }

    #[test]
    fn list_all_reads_past_the_page_limit_and_stops_on_a_hive_without_paging() {
        let mut s = Store::open_in_memory().unwrap();
        let total = MAX_LIST * 2 + 300;
        for i in 0..total {
            put_as(
                &mut s,
                &mem(&format!("note {i}")),
                Principal::claude(),
                Trust::Agent,
                NOW - (i as i64) / 4,
                None,
            );
        }
        let viewer = Principal::owner();
        let mut calls = 0;
        let all = crate::wire::list_all(None, |request| {
            calls += 1;
            let crate::wire::Request::List {
                scope,
                limit,
                before,
            } = request
            else {
                panic!("list_all sends only List");
            };
            list_page(&s, scope.as_deref(), limit, before, &viewer)
        })
        .unwrap();
        assert_eq!(all.len(), total);
        assert_eq!(calls, 3);
        let mut seen: Vec<i64> = all.iter().map(|m| m.id).collect();
        assert!(
            all.windows(2)
                .all(|w| (w[0].created, w[0].id) > (w[1].created, w[1].id))
        );
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), total, "no memory twice");

        // A hive from before paging ignores the cursor and answers the first page again.
        let mut calls = 0;
        let capped = crate::wire::list_all(None, |request| {
            calls += 1;
            let crate::wire::Request::List { scope, limit, .. } = request else {
                panic!("list_all sends only List");
            };
            list_page(&s, scope.as_deref(), limit, None, &viewer)
        })
        .unwrap();
        assert_eq!(capped.len(), MAX_LIST, "the first page, once");
        assert_eq!(calls, 2);

        // A scope is passed through.
        let none = crate::wire::list_all(Some("mica"), |request| {
            let crate::wire::Request::List {
                scope,
                limit,
                before,
            } = request
            else {
                panic!("list_all sends only List");
            };
            assert_eq!(scope.as_deref(), Some("mica"));
            list_page(&s, scope.as_deref(), limit, before, &viewer)
        })
        .unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn recall_never_returns_more_than_it_ranks() {
        let mut s = Store::open_in_memory().unwrap();
        for i in 0..(CANDIDATES + 40) {
            put(&mut s, &mem(&format!("harbor note {i}")));
        }
        let q = RecallQuery {
            k: usize::MAX,
            budget_tokens: usize::MAX,
            ..RecallQuery::new("harbor")
        };
        let got = recall(&s, &q, &Principal::claude(), NOW).unwrap();
        assert_eq!(got.len(), CANDIDATES);
    }

    #[test]
    fn query_defaults_are_k5_and_1500_tokens() {
        let q = RecallQuery::new("ddr4");
        assert_eq!(
            (q.text.as_str(), q.scope, q.k, q.budget_tokens),
            ("ddr4", None, 5, 1500)
        );
    }

    #[test]
    fn returns_matching_memories_best_first() {
        let mut s = Store::open_in_memory().unwrap();
        let weak_a = put(&mut s, &tagged("DDR5 runs hotter than DDR4", &["memory"]));
        let both = put(
            &mut s,
            &tagged(
                "16 GB DDR4-3200 kit cost $189.50 on Amazon",
                &["ddr4", "price"],
            ),
        );
        let weak_b = put(
            &mut s,
            &tagged("The Acer Notebook price was $300", &["laptop"]),
        );
        for filler in [
            "The 9700X runs Curve Optimizer -25 on all cores",
            "The compositor is configured in Lua",
            "The RX7600 has 8 GB of VRAM",
        ] {
            put(&mut s, &mem(filler));
        }

        let got = ask(&s, "DDR4 price");
        assert_eq!(got.len(), 3, "only the three matches: {got:?}");
        assert_eq!(got[0].memory.id, both);
        let mut rest = ids(&got[1..]);
        rest.sort();
        assert_eq!(rest, vec![weak_a, weak_b]);
        assert!(got.iter().all(|r| !r.stale));
    }

    #[test]
    fn tags_are_searched_too() {
        let mut s = Store::open_in_memory().unwrap();
        let id = put(&mut s, &tagged("Kit cost $189.50", &["ddr4"]));
        put(&mut s, &mem("Something else entirely"));
        assert_eq!(ids(&ask(&s, "ddr4")), vec![id]);
    }

    #[test]
    fn scope_returns_scope_plus_global_only() {
        let mut s = Store::open_in_memory().unwrap();
        let mine = put(&mut s, &scoped("Overclock notes: runs hot", "station-oc"));
        let global = put(&mut s, &mem("Global note: runs hot too"));
        let other = put(
            &mut s,
            &scoped("Lantern notes: runs hot as well", "lantern"),
        );

        let q = RecallQuery {
            scope: Some("station-oc".into()),
            ..RecallQuery::new("runs hot")
        };
        let mut got = ids(&recall(&s, &q, &Principal::claude(), NOW).unwrap());
        got.sort();
        assert_eq!(got, vec![mine, global]);

        let mut all = ids(&ask(&s, "runs hot"));
        all.sort();
        assert_eq!(all, vec![mine, global, other], "no scope means every scope");
    }

    #[test]
    fn excludes_deleted_and_superseded() {
        let mut s = Store::open_in_memory().unwrap();
        let old = put(&mut s, &mem("The 9700X runs CO -20"));
        let replacement = NewMemory {
            supersedes: Some(old),
            ..mem("The 9700X runs CO -25")
        };
        let new = put(&mut s, &replacement);
        let gone = put(&mut s, &mem("The 9700X runs CO -30"));
        s.soft_delete(gone, &author(Principal::owner()), NOW + 1)
            .unwrap();

        assert_eq!(ids(&ask(&s, "9700X")), vec![new]);

        // Forgetting the replacement makes the memory it replaced live again.
        s.soft_delete(new, &author(Principal::owner()), NOW + 2)
            .unwrap();
        assert_eq!(ids(&ask(&s, "9700X")), vec![old]);
    }

    #[test]
    fn private_memories_only_for_their_author_and_the_owner() {
        let mut s = Store::open_in_memory().unwrap();
        let secret = NewMemory {
            private: true,
            ..mem("Gemma keeps the SearXNG token rotation notes")
        };
        let id = put_as(
            &mut s,
            &secret,
            Principal::gemma(),
            Trust::LocalModel,
            NOW,
            None,
        );
        let public = put(&mut s, &mem("The SearXNG instance lives on the Acer"));

        let seen_by =
            |who: &Principal| ids(&recall(&s, &RecallQuery::new("SearXNG"), who, NOW).unwrap());
        let mut own = seen_by(&Principal::gemma());
        own.sort();
        assert_eq!(own, vec![id, public]);
        assert_eq!(seen_by(&Principal::llama()), vec![public]);
        assert_eq!(seen_by(&Principal::claude()), vec![public]);
        assert!(seen_by(&Principal::owner()).contains(&id));
        assert!(seen_by(&Principal::owner()).contains(&public));

        // The empty-query path and `stale` apply the same rule.
        let recent = |who: &Principal| ids(&recall(&s, &RecallQuery::new(""), who, NOW).unwrap());
        assert!(recent(&Principal::gemma()).contains(&id));
        assert!(!recent(&Principal::claude()).contains(&id));
    }

    #[test]
    fn stale_is_returned_labelled_and_ranked_below_an_equal_fresh_match() {
        let mut s = Store::open_in_memory().unwrap();
        // The stale one is written last, so only the staleness can put it second.
        let fresh = put_as(
            &mut s,
            &tagged("DDR5 price check", &["price"]),
            Principal::claude(),
            Trust::Agent,
            NOW,
            Some(NOW + 30 * DAY),
        );
        let overdue = put_as(
            &mut s,
            &tagged("DDR5 price check", &["price"]),
            Principal::claude(),
            Trust::Agent,
            NOW,
            Some(NOW - 1),
        );
        let got = ask(&s, "DDR5 price");
        assert_eq!(ids(&got), vec![fresh, overdue]);
        assert_eq!(
            got.iter().map(|r| r.stale).collect::<Vec<_>>(),
            vec![false, true]
        );

        // Due exactly now is not yet stale.
        let due_now = put_as(
            &mut s,
            &mem("Unrelated gizmo"),
            Principal::claude(),
            Trust::Agent,
            NOW,
            Some(NOW),
        );
        assert!(!ask(&s, "gizmo")[0].stale, "id {due_now}");
    }

    #[test]
    fn newer_and_more_trusted_win_between_equal_matches() {
        let mut s = Store::open_in_memory().unwrap();
        let text = "DDR5 price check";
        // Written newest first so id order cannot explain the result.
        let new = put_as(
            &mut s,
            &mem(text),
            Principal::claude(),
            Trust::Agent,
            NOW,
            None,
        );
        let old = put_as(
            &mut s,
            &mem(text),
            Principal::claude(),
            Trust::Agent,
            NOW - 200 * DAY,
            None,
        );
        assert_eq!(ids(&ask(&s, "DDR5 price")), vec![new, old]);

        let mut s = Store::open_in_memory().unwrap();
        let web = put_as(
            &mut s,
            &mem(text),
            Principal::gemma(),
            Trust::Web,
            NOW,
            None,
        );
        let owner = put_as(
            &mut s,
            &mem(text),
            Principal::owner(),
            Trust::Owner,
            NOW,
            None,
        );
        let claude = put_as(
            &mut s,
            &mem(text),
            Principal::claude(),
            Trust::Agent,
            NOW,
            None,
        );
        let local = put_as(
            &mut s,
            &mem(text),
            Principal::llama(),
            Trust::LocalModel,
            NOW,
            None,
        );
        assert_eq!(ids(&ask(&s, "DDR5 price")), vec![owner, claude, local, web]);
    }

    #[test]
    fn relevance_still_beats_a_small_trust_edge() {
        let mut s = Store::open_in_memory().unwrap();
        let weak_owner = put_as(
            &mut s,
            &mem("DDR5 was mentioned once"),
            Principal::owner(),
            Trust::Owner,
            NOW,
            None,
        );
        let strong_web = put_as(
            &mut s,
            &tagged("DDR5 price DDR5 price list", &["ddr4", "price"]),
            Principal::gemma(),
            Trust::Web,
            NOW,
            None,
        );
        for filler in ["alpha", "beta", "gamma", "delta"] {
            put(&mut s, &mem(filler));
        }
        assert_eq!(ids(&ask(&s, "DDR5 price")), vec![strong_web, weak_owner]);
    }

    #[test]
    fn stops_at_k_and_at_budget() {
        let mut s = Store::open_in_memory().unwrap();
        for n in 0..3 {
            let text = format!("kit {n} {}", "x".repeat(114));
            assert_eq!(text.chars().count(), 120);
            put(&mut s, &mem(&text));
        }
        let with = |k, budget_tokens| RecallQuery {
            k,
            budget_tokens,
            ..RecallQuery::new("kit")
        };
        let n = |q: RecallQuery| recall(&s, &q, &Principal::claude(), NOW).unwrap().len();

        assert_eq!(n(RecallQuery::new("kit")), 3);
        assert_eq!(n(with(2, 1500)), 2);
        assert_eq!(n(with(5, 50)), 1);
        assert_eq!(n(with(5, 120)), 2, "a block is about 55 tokens");
        assert_eq!(
            n(with(5, 1)),
            1,
            "one is always returned when anything matches"
        );
        assert_eq!(n(with(0, 1500)), 0);
        assert_eq!(
            recall(&s, &with(5, 1500), &Principal::claude(), NOW)
                .unwrap()
                .len(),
            3
        );
        let nothing = RecallQuery {
            budget_tokens: 0,
            ..RecallQuery::new("absent")
        };
        assert!(
            recall(&s, &nothing, &Principal::claude(), NOW)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn fts_syntax_in_queries_is_harmless() {
        let mut s = Store::open_in_memory().unwrap();
        put(
            &mut s,
            &tagged("The DDR5 price rose 25 percent", &["price"]),
        );
        put(&mut s, &mem("CO runs on all cores"));
        let nasty = "x ".repeat(5_000);
        for q in [
            "\"unbalanced",
            "price*",
            "-25",
            "co:all",
            "NEAR AND OR",
            "🦀 ddr4",
            "",
            "   ",
            "\"\"",
            "'",
            "()",
            "{}",
            "^price",
            "NOT",
            "a:b:c",
            "price OR",
            "text:price",
            "\u{0}price",
            "\u{301}",
            "ａｂｃ",
            "名前",
            "é",
            "price\nddr5",
            nasty.as_str(),
        ] {
            assert!(
                recall(&s, &RecallQuery::new(q), &Principal::claude(), NOW).is_ok(),
                "{q:?}"
            );
        }
        // Operators are searched as words, not run.
        assert_eq!(ask(&s, "price*").len(), 1);
        assert_eq!(ask(&s, "-25").len(), 1);
        assert_eq!(ask(&s, "co:all").len(), 1);
        assert_eq!(ask(&s, "text:price").len(), 1);
    }

    #[test]
    fn an_empty_query_returns_the_most_recent_visible_memories() {
        let mut s = Store::open_in_memory().unwrap();
        let old = put_as(
            &mut s,
            &mem("old"),
            Principal::claude(),
            Trust::Agent,
            NOW - 3 * DAY,
            None,
        );
        let mid = put_as(
            &mut s,
            &mem("mid"),
            Principal::claude(),
            Trust::Agent,
            NOW - 2 * DAY,
            None,
        );
        let new = put_as(
            &mut s,
            &mem("new"),
            Principal::claude(),
            Trust::Agent,
            NOW - DAY,
            None,
        );
        let overdue = put_as(
            &mut s,
            &mem("overdue"),
            Principal::claude(),
            Trust::Agent,
            NOW,
            Some(NOW - 1),
        );
        let hidden = NewMemory {
            private: true,
            ..mem("hidden")
        };
        put_as(
            &mut s,
            &hidden,
            Principal::gemma(),
            Trust::LocalModel,
            NOW,
            None,
        );
        let gone = put(&mut s, &mem("gone"));
        s.soft_delete(gone, &author(Principal::owner()), NOW + 1)
            .unwrap();

        for q in ["", "  ", "?!", "🦀"] {
            let got = ask(&s, q);
            assert_eq!(ids(&got), vec![new, mid, old, overdue], "{q:?}");
            assert!(got[3].stale && !got[0].stale);
        }

        let two = RecallQuery {
            k: 2,
            ..RecallQuery::new("")
        };
        assert_eq!(
            ids(&recall(&s, &two, &Principal::claude(), NOW).unwrap()),
            vec![new, mid]
        );
        let scoped_q = RecallQuery {
            scope: Some("nowhere".into()),
            ..RecallQuery::new("")
        };
        let global = ids(&recall(&s, &scoped_q, &Principal::claude(), NOW).unwrap());
        assert_eq!(
            global.len(),
            4,
            "scope-less memories still count: {global:?}"
        );
    }

    #[test]
    fn visible_is_not_private_or_own_or_owner() {
        let mut s = Store::open_in_memory().unwrap();
        let open = put(&mut s, &mem("open"));
        let private = NewMemory {
            private: true,
            ..mem("private")
        };
        let mine = put_as(
            &mut s,
            &private,
            Principal::gemma(),
            Trust::LocalModel,
            NOW,
            None,
        );
        let (open, mine) = (s.get(open).unwrap().unwrap(), s.get(mine).unwrap().unwrap());
        for who in [
            Principal::owner(),
            Principal::claude(),
            Principal::llama(),
            Principal::gemma(),
        ] {
            assert!(visible(&open, &who));
        }
        assert!(visible(&mine, &Principal::gemma()));
        assert!(visible(&mine, &Principal::owner()));
        assert!(!visible(&mine, &Principal::claude()));
        assert!(!visible(&mine, &Principal::llama()));
    }

    #[test]
    fn stale_lists_overdue_live_visible_memories_most_overdue_first() {
        let mut s = Store::open_in_memory().unwrap();
        let by = |s: &mut Store, text: &str, review_by: Option<i64>| {
            put_as(
                s,
                &mem(text),
                Principal::claude(),
                Trust::Agent,
                NOW - 100 * DAY,
                review_by,
            )
        };
        let week = by(&mut s, "a week over", Some(NOW - 7 * DAY));
        let month = by(&mut s, "a month over", Some(NOW - 30 * DAY));
        by(&mut s, "not due yet", Some(NOW + DAY));
        by(&mut s, "due right now", Some(NOW));
        by(&mut s, "no review date", None);
        let gone = by(&mut s, "forgotten", Some(NOW - DAY));
        s.soft_delete(gone, &author(Principal::owner()), NOW)
            .unwrap();
        let old = by(&mut s, "replaced", Some(NOW - DAY));
        put(
            &mut s,
            &NewMemory {
                supersedes: Some(old),
                ..mem("the replacement")
            },
        );
        let private = NewMemory {
            private: true,
            ..mem("private and overdue")
        };
        let hidden = put_as(
            &mut s,
            &private,
            Principal::gemma(),
            Trust::LocalModel,
            NOW - 100 * DAY,
            Some(NOW - DAY),
        );

        let list = |who: &Principal| {
            stale(&s, who, NOW)
                .unwrap()
                .iter()
                .map(|m| m.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(list(&Principal::claude()), vec![month, week]);
        assert_eq!(list(&Principal::gemma()), vec![month, week, hidden]);
        assert!(list(&Principal::owner()).contains(&hidden));
    }

    #[test]
    fn stopwords_are_dropped_for_nl_queries_but_stopword_only_queries_still_match() {
        let mut s = Store::open_in_memory().unwrap();
        let target = put(&mut s, &mem("sqlite busy timeout set to five seconds"));
        let noise = put(
            &mut s,
            &mem("what is the plan for when we have that done in this week"),
        );

        let hits = recall(
            &s,
            &RecallQuery {
                text: "what is the sqlite busy timeout".into(),
                scope: None,
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        let ids: Vec<i64> = hits.iter().map(|r| r.memory.id).collect();
        assert_eq!(ids, vec![target]);
        assert!(!ids.contains(&noise));

        // Stopword-only queries fall back to all terms rather than returning empty.
        let stop_hits = recall(
            &s,
            &RecallQuery {
                text: "what is the".into(),
                scope: None,
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        assert!(stop_hits.iter().any(|r| r.memory.id == noise));
    }

    #[test]
    fn scoped_recall_prefers_exact_scope_over_global_and_isolates_other_scopes() {
        let mut s = Store::open_in_memory().unwrap();
        let scoped = put_as(
            &mut s,
            &NewMemory {
                scope: Some("balancer".into()),
                ..mem("scheduler quota uses token bucket window")
            },
            Principal::claude(),
            Trust::Agent,
            NOW - 10 * DAY,
            None,
        );
        let global = put_as(
            &mut s,
            &NewMemory {
                scope: None,
                ..mem("scheduler quota uses token bucket window")
            },
            Principal::claude(),
            Trust::Agent,
            NOW - DAY,
            None,
        );
        let other = put_as(
            &mut s,
            &NewMemory {
                scope: Some("mica".into()),
                ..mem("scheduler quota uses token bucket window")
            },
            Principal::claude(),
            Trust::Agent,
            NOW,
            None,
        );

        let hits = recall(
            &s,
            &RecallQuery {
                text: "scheduler quota".into(),
                scope: Some("balancer".into()),
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        let ids: Vec<i64> = hits.iter().map(|r| r.memory.id).collect();
        assert_eq!(ids, vec![scoped, global]);
        assert!(!ids.contains(&other), "must never leak another scope");

        // Empty scoped recall also puts exact scope ahead of global and isolates others.
        let recent = recall(
            &s,
            &RecallQuery {
                text: String::new(),
                scope: Some("balancer".into()),
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        let recent_ids: Vec<i64> = recent.iter().map(|r| r.memory.id).collect();
        assert_eq!(recent_ids, vec![scoped, global]);
    }

    #[test]
    fn unscoped_recall_recognizes_scope_aliases_and_preserves_privacy_and_deletion() {
        let mut s = Store::open_in_memory().unwrap();
        let on_gamebox = put_as(
            &mut s,
            &NewMemory {
                scope: Some("gamebox".into()),
                ..mem("DDR4 3600MHz kit runs stable at 1.35V")
            },
            Principal::claude(),
            Trust::Agent,
            NOW - 5 * DAY,
            None,
        );
        let on_laptop = put_as(
            &mut s,
            &NewMemory {
                scope: Some("laptop".into()),
                ..mem("DDR4 3600MHz kit runs stable at 1.35V")
            },
            Principal::claude(),
            Trust::Agent,
            NOW - DAY,
            None,
        );
        let hidden_private = put_as(
            &mut s,
            &NewMemory {
                scope: Some("gamebox".into()),
                private: true,
                ..mem("private gemma observation about DDR4")
            },
            Principal::gemma(),
            Trust::LocalModel,
            NOW,
            None,
        );
        let forgotten = put_as(
            &mut s,
            &NewMemory {
                scope: Some("gamebox".into()),
                ..mem("forgotten gamebox DDR4 note")
            },
            Principal::owner(),
            Trust::Owner,
            NOW,
            None,
        );
        s.soft_delete(forgotten, &author(Principal::owner()), NOW)
            .unwrap();
        crate::scopes::alias_set(
            &mut s,
            "glasshouse",
            "gamebox",
            &author(Principal::claude()),
            NOW,
        )
        .unwrap();

        let matcher = crate::scopes::ScopeMatcher::load(&s).unwrap();
        // Alias + term surfaces the gamebox note ahead of newer identical laptop note.
        let hits = recall_with_matcher(
            &s,
            &matcher,
            &RecallQuery {
                text: "glasshouse DDR4".into(),
                scope: None,
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        let ids: Vec<i64> = hits.iter().map(|r| r.memory.id).collect();
        assert_eq!(ids.first().copied(), Some(on_gamebox));
        assert!(ids.contains(&on_laptop));
        assert!(!ids.contains(&hidden_private));
        assert!(!ids.contains(&forgotten));

        // Alias-only query still finds live visible notes filed under the aliased scope.
        let alias_only = recall_with_matcher(
            &s,
            &matcher,
            &RecallQuery {
                text: "glasshouse".into(),
                scope: None,
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        let alias_ids: Vec<i64> = alias_only.iter().map(|r| r.memory.id).collect();
        assert_eq!(alias_ids, vec![on_gamebox]);
    }

    #[test]
    fn multi_term_coverage_outranks_single_term_stuffing() {
        let mut s = Store::open_in_memory().unwrap();
        let stuffed = put(
            &mut s,
            &mem("pipewire pipewire pipewire pipewire pipewire latency check"),
        );
        let exact = put(
            &mut s,
            &mem("pipewire bit-perfect playback uses fixed clock quantum"),
        );
        let hits = recall(
            &s,
            &RecallQuery {
                text: "pipewire clock quantum".into(),
                scope: None,
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        assert_eq!(hits.first().map(|r| r.memory.id), Some(exact));
        assert!(hits.iter().any(|r| r.memory.id == stuffed));
    }

    #[test]
    fn budget_fill_skips_oversized_item_for_concise_high_ranked_note() {
        let mut s = Store::open_in_memory().unwrap();
        let big = put_as(
            &mut s,
            &NewMemory {
                kind: Kind::Fact,
                ..mem(&format!("council deploy {}", "details ".repeat(55)))
            },
            Principal::owner(),
            Trust::Owner,
            NOW,
            None,
        );
        let small = put_as(
            &mut s,
            &mem("council deploy runs on desk"),
            Principal::claude(),
            Trust::Agent,
            NOW - DAY,
            None,
        );
        // Budget too small for `big` (~140 tokens) + framing, large enough for `small`.
        let hits = recall(
            &s,
            &RecallQuery {
                text: "council deploy".into(),
                scope: None,
                k: 5,
                budget_tokens: 75,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        let ids: Vec<i64> = hits.iter().map(|r| r.memory.id).collect();
        assert_eq!(ids, vec![small]);
        assert!(!ids.contains(&big));
    }
}
