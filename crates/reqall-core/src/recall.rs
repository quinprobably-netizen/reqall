//! Ranked recall: what an agent gets back for a question, and which memories are overdue.

use std::collections::{HashMap, HashSet};

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::render::{estimate_tokens, render_block};
use crate::scopes::{ScopeMatch, ScopeMatcher};
use crate::store::{MEMORY_COLUMNS, memory_from_row};
use crate::wire::ListCursor;
use crate::{Kind, Memory, Principal, Result, Store, Trust};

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
/// Combined with `SCOPE_MENTION_BOOST` (`0.80 * 1.30 = 1.04`), a fresh note filed in that
/// scope ranks ahead of incidental mentions of the scope name in other scopes while a note in
/// the scope that also mentions its own name still ranks highest (`1.0 * 1.30 = 1.30`).
const SCOPE_ONLY_RELEVANCE: f64 = 0.80;
/// Maximum number of oversized items `fill` may skip over while looking for smaller
/// high-ranked items that still fit the remaining token budget.
const FILL_SKIP_LIMIT: usize = 2;
/// Floor on corpus size for IDF weighting so tiny stores keep balanced term weights.
const IDF_DOC_FLOOR: f64 = 1_000.0;
/// Score boost for `Kind::Preference` notes when a query explicitly asks about a preference.
const PREFERENCE_INTENT_BOOST: f64 = 1.20;
/// Maximum clause-local candidates merged into compound-question rankings.
const CLAUSE_MERGE_TOP: usize = 20;
/// Minimum clause IDF coverage required to merge a clause-local candidate.
const CLAUSE_MIN_B: f64 = 0.40;
/// Relative score scale for clause-normalized candidates in compound questions.
const CLAUSE_SCORE_WEIGHT: f64 = 0.90;
/// Maximum independent clauses evaluated for a single compound query (bounds work under the
/// hive's store lock even on oversized inputs).
const MAX_CLAUSES: usize = 4;
/// Queries longer than this (bytes) are never clause-split (pasted logs/code, not a brief
/// multi-part question).
const MAX_CLAUSE_SPLIT_BYTES: usize = 2_048;
/// Hard cap on distinct per-term document-frequency lookups per recall request.
const MAX_TOTAL_DF_LOOKUPS: usize = 48;
/// Maximum scope mentions in a single query that receive supplemental SQL lookups (bounds
/// per-request work and candidate count even when a query lists dozens of scope names).
const MAX_SCOPE_SUPPLEMENTS: usize = 4;
/// Abstain when an unknown named term (`df = 0`, capitalized or containing a digit) appears
/// and the best candidate covers less than this share of total IDF weight.
const ABSTAIN_NAMED_MAX_B: f64 = 0.50;
/// Abstain when two or more unknown terms (`df = 0`, even lowercased) appear and the best
/// candidate covers less than this share of total IDF weight.
const ABSTAIN_MULTI_UNKNOWN_MAX_B: f64 = 0.35;
/// A clean sub-clause (no unknown names and fewer than two unknown terms) meeting this IDF
/// coverage overrides whole-query abstention so compound questions still answer their known half.
const ABSTAIN_CLAUSE_OVERRIDE_B: f64 = 0.50;
/// Local-model/web cap: a newer non-stale agent/owner note in the same scope caps an older
/// local-model or web note just below itself when it achieves at least these shares of the
/// lower-trust note's IDF coverage and score.
const LOCAL_CAP_MIN_B_RATIO: f64 = 0.75;
const LOCAL_CAP_MIN_SCORE_RATIO: f64 = 0.50;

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

/// Resolves an explicitly requested scope for `viewer`: exact shared scopes and aliases win
/// first, then any exact scope holding a live memory visible to `viewer` (so an author's own
/// private-only scope is never redirected by fuzzy typo matching), and only then unique
/// populated separator/edit-distance fallback.
pub fn resolve_scope_for_viewer(
    store: &Store,
    matcher: &ScopeMatcher,
    asked: &str,
    viewer: &Principal,
) -> Result<String> {
    let trimmed = asked.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    let exact = matcher.resolve(trimmed);
    if matcher.knows(&exact) {
        return Ok(exact);
    }
    if store.viewer_has_live_scope(trimmed, viewer)? {
        return Ok(trimmed.to_owned());
    }
    Ok(matcher.resolve_explicit(trimmed))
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
    // A blank scope asks for every scope; a non-blank scope resolves through aliases,
    // viewer-visible exact scopes, and safe unique typo/separator fallback.
    let asked = q.scope.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let terms = query_terms(&q.text);
    let loaded;
    let loaded_matcher = match matcher {
        Some(m) => Some(m),
        None if asked.is_some() || !terms.is_empty() => {
            loaded = ScopeMatcher::load(store)?;
            Some(&loaded)
        }
        None => None,
    };
    let scope = match (asked, loaded_matcher) {
        (None, _) => None,
        (Some(s), Some(matcher)) => Some(resolve_scope_for_viewer(store, matcher, s, viewer)?),
        (Some(s), None) => Some(crate::scopes::resolve_scope(store, s)?),
    };
    let ranked = if terms.is_empty() {
        most_recent(store, scope.as_deref(), viewer, now)?
    } else {
        matches(
            store,
            loaded_matcher.expect("matcher loaded when terms are non-empty"),
            &terms,
            &q.text,
            asked,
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

#[derive(Debug, Clone)]
struct QueryTerm {
    lower: String,
    is_named_form: bool,
}

fn is_named_token(raw: &str) -> bool {
    let Some(first) = raw.chars().next() else {
        return false;
    };
    first.is_alphabetic() && raw.chars().any(|c| c.is_uppercase() || c.is_ascii_digit())
}

/// Distinct lowercased alphanumeric terms of `text`, preserving whether any raw occurrence
/// had a named-entity shape (starts with a letter and contains an uppercase letter or digit).
fn query_terms(text: &str) -> Vec<QueryTerm> {
    let mut content: Vec<QueryTerm> = Vec::new();
    let mut all: Vec<QueryTerm> = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        if raw.is_empty() {
            continue;
        }
        let lower = raw.to_lowercase();
        let named = is_named_token(raw);
        if let Some(existing) = all.iter_mut().find(|t| t.lower == lower) {
            existing.is_named_form |= named;
        } else if all.len() < MAX_TERMS {
            all.push(QueryTerm {
                lower: lower.clone(),
                is_named_form: named,
            });
        }
        if !is_stopword(&lower) {
            if let Some(existing) = content.iter_mut().find(|t| t.lower == lower) {
                existing.is_named_form |= named;
            } else if content.len() < MAX_TERMS {
                content.push(QueryTerm {
                    lower,
                    is_named_form: named,
                });
            }
        }
    }
    if content.is_empty() { all } else { content }
}

/// Distinct lowercased alphanumeric terms of `text`, dropping English stopwords when at least
/// one content term remains (up to [`MAX_TERMS`]).
pub(crate) fn fts_terms(text: &str) -> Vec<String> {
    query_terms(text).into_iter().map(|t| t.lower).collect()
}

/// Universal technical synonyms applied ONLY when the original query term has `df = 0`.
fn df_zero_synonym(term: &str) -> Option<&'static str> {
    match term {
        "handset" | "smartphone" => Some("phone"),
        "wristwatch" | "smartwatch" => Some("watch"),
        "k8s" => Some("kubernetes"),
        "kubernetes" => Some("k8s"),
        "postgres" => Some("postgresql"),
        "postgresql" => Some("postgres"),
        "mobo" | "mainboard" => Some("motherboard"),
        _ => None,
    }
}

fn is_clause_aux_or_qword(word: &str) -> bool {
    matches!(
        word,
        "what"
            | "which"
            | "who"
            | "where"
            | "when"
            | "why"
            | "how"
            | "is"
            | "are"
            | "was"
            | "were"
            | "do"
            | "does"
            | "did"
            | "can"
            | "could"
            | "should"
            | "would"
            | "will"
            | "has"
            | "have"
            | "had"
    )
}

fn has_backref_pronoun(clause: &str) -> bool {
    clause
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "it" | "its"
                    | "them"
                    | "they"
                    | "their"
                    | "theirs"
                    | "this"
                    | "that"
                    | "these"
                    | "those"
            )
        })
}

/// Splits `text` on `?`, `;`, or `and`/`but`/`or` immediately followed by a question or
/// auxiliary word. Returns `(total_raw_clauses, self_contained_clauses)` where self-contained
/// clauses have at least 2 content terms and no back-reference pronouns (`it`, `them`, etc.).
/// Oversized inputs or queries with more than [`MAX_CLAUSES`] segments are not split.
fn split_clauses(text: &str) -> (usize, Vec<String>) {
    if text.len() > MAX_CLAUSE_SPLIT_BYTES {
        return (1, Vec::new());
    }
    let mut raw_parts: Vec<String> = Vec::new();
    for segment in text.split(['?', ';']) {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        // Scan whitespace-separated tokens with byte spans so we can split before
        // `and`/`but`/`or` followed by a question/auxiliary word.
        let mut tokens: Vec<(usize, usize, String)> = Vec::new();
        let bytes = seg.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let clean = seg[start..i]
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            tokens.push((start, i, clean));
        }
        let mut slice_start = 0usize;
        let mut idx = 0usize;
        while idx + 1 < tokens.len() {
            if matches!(tokens[idx].2.as_str(), "and" | "but" | "or")
                && is_clause_aux_or_qword(&tokens[idx + 1].2)
            {
                let left = seg[slice_start..tokens[idx].0]
                    .trim()
                    .trim_end_matches(',')
                    .trim();
                if !left.is_empty() {
                    raw_parts.push(left.to_owned());
                    if raw_parts.len() > MAX_CLAUSES {
                        return (1, Vec::new());
                    }
                }
                slice_start = tokens[idx + 1].0;
                idx += 2;
                continue;
            }
            idx += 1;
        }
        let tail = seg[slice_start..].trim();
        if !tail.is_empty() {
            raw_parts.push(tail.to_owned());
            if raw_parts.len() > MAX_CLAUSES {
                return (1, Vec::new());
            }
        }
    }
    let total_raw = raw_parts.len();
    let valid = raw_parts
        .into_iter()
        .filter(|clause| !has_backref_pronoun(clause) && query_terms(clause).len() >= 2)
        .collect();
    (total_raw, valid)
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

/// Count of live, viewer-visible memories (used as `N` in IDF term weighting).
fn live_visible_count(store: &Store, viewer: &Principal) -> Result<usize> {
    let sql = format!("SELECT count(*) FROM memories WHERE {VISIBLE_AND_LIVE}");
    let mut stmt = store.conn().prepare_cached(&sql)?;
    let n: i64 = stmt.query_row(params![viewer, viewer.is_owner()], |r| r.get(0))?;
    Ok(n.max(0) as usize)
}

/// Returns the viewer-visible live document frequency of `term` under SQLite's Porter FTS5
/// tokenizer, caching only the integer count (`O(1)` memory per term). Returns `Ok(None)` when
/// the per-request DF lookup budget is exhausted so callers never confuse budget exhaustion
/// with `df == 0`.
fn load_term_df(
    store: &Store,
    term: &str,
    viewer: &Principal,
    df_cache: &mut HashMap<String, usize>,
) -> Result<Option<usize>> {
    if let Some(&df) = df_cache.get(term) {
        return Ok(Some(df));
    }
    if df_cache.len() >= MAX_TOTAL_DF_LOOKUPS {
        return Ok(None);
    }
    let sql = format!(
        "SELECT count(*) \
         FROM (SELECT rowid AS fid FROM memories_fts WHERE memories_fts MATCH ?3) AS f \
         CROSS JOIN memories ON memories.id = f.fid \
         WHERE {VISIBLE_AND_LIVE}"
    );
    let mut stmt = store.conn().prepare_cached(&sql)?;
    let quoted = format!("\"{term}\"");
    let df: i64 = stmt.query_row(params![viewer, viewer.is_owner(), quoted], |r| r.get(0))?;
    let df = df.max(0) as usize;
    df_cache.insert(term.to_owned(), df);
    Ok(Some(df))
}

/// Computes per-candidate matched-term bitmasks over ONLY the already-verified visible
/// candidates in `cand_ids` (`O(CANDIDATES)` memory, streaming each term's FTS5 posting list
/// without retaining corpus-wide ID sets).
fn load_candidate_masks(
    store: &Store,
    cand_ids: &HashSet<i64>,
    effective_tokens: &[Vec<String>],
    df_cache: &HashMap<String, usize>,
) -> Result<HashMap<i64, u32>> {
    let mut masks: HashMap<i64, u32> = HashMap::with_capacity(cand_ids.len());
    if cand_ids.is_empty() {
        return Ok(masks);
    }
    let mut tok_bits: HashMap<&str, u32> = HashMap::new();
    for (i, eff) in effective_tokens.iter().enumerate() {
        if i >= 32 {
            break;
        }
        let bit = 1u32 << i;
        for tok in eff {
            // Skip tokens verified to have `df == 0`, while still checking tokens whose DF
            // lookup was skipped due to budget exhaustion (absent from `df_cache`).
            if df_cache.get(tok.as_str()).copied() != Some(0) {
                *tok_bits.entry(tok.as_str()).or_default() |= bit;
            }
        }
    }
    let mut stmt = store
        .conn()
        .prepare_cached("SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?1")?;
    for (tok, bits) in tok_bits {
        let quoted = format!("\"{tok}\"");
        let mut rows = stmt.query([quoted])?;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            if cand_ids.contains(&id) {
                *masks.entry(id).or_default() |= bits;
            }
        }
    }
    Ok(masks)
}

struct StreamCursor<'a> {
    bits: u32,
    rows: rusqlite::Rows<'a>,
    head: Option<(i64, Option<String>)>,
}

fn next_doc_row(rows: &mut rusqlite::Rows<'_>) -> rusqlite::Result<Option<(i64, Option<String>)>> {
    match rows.next()? {
        Some(row) => Ok(Some((row.get(0)?, row.get(1)?))),
        None => Ok(None),
    }
}

/// Streams viewer-visible matching documents in ascending `rowid` order across a K-way merge
/// (`K <= 32`, `O(K + k)` peak memory — no `O(N)` document map) to compute exact `max B(d)`
/// and recover up to `k` qualifying `(b, id)` evidence documents that met `needed_b` despite
/// BM25 `LIMIT CANDIDATES` truncation. Skips scanning entirely when even matching every known
/// term mathematically cannot reach `needed_b`.
#[allow(clippy::too_many_arguments)]
fn exact_visible_top_b(
    store: &Store,
    terms: &[QueryTerm],
    effective_tokens: &[Vec<String>],
    term_weights: &[f64],
    total_weight: f64,
    matched_scope_terms: &HashMap<String, HashSet<String>>,
    all_scope_word_terms: &HashSet<String>,
    scope: Option<&str>,
    viewer: &Principal,
    df_cache: &HashMap<String, usize>,
    needed_b: f64,
    recover_limit: usize,
) -> Result<(f64, Vec<(f64, i64)>)> {
    if total_weight <= 0.0 {
        return Ok((0.0, Vec::new()));
    }
    // Mathematical early exit: if summing every term that exists in FTS or is a scope word
    // still falls short of `needed_b`, no visible document can reach it.
    let mut max_possible_w = 0.0_f64;
    let mut tok_bits_map: HashMap<&str, u32> = HashMap::new();
    for (i, ((term, eff), &w)) in terms
        .iter()
        .zip(effective_tokens.iter())
        .zip(term_weights.iter())
        .enumerate()
    {
        if i >= 32 {
            break;
        }
        let bit = 1u32 << i;
        let mut any_fts = false;
        for tok in eff {
            if df_cache.get(tok.as_str()).copied() != Some(0) {
                *tok_bits_map.entry(tok.as_str()).or_default() |= bit;
                any_fts = true;
            }
        }
        if any_fts || all_scope_word_terms.contains(&term.lower) {
            max_possible_w += w;
        }
    }
    if max_possible_w / total_weight < needed_b || tok_bits_map.is_empty() {
        return Ok((0.0, Vec::new()));
    }

    let tokens: Vec<(String, u32)> = tok_bits_map
        .into_iter()
        .map(|(tok, bits)| (format!("\"{tok}\""), bits))
        .collect();
    let sql = match scope {
        Some(_) => format!(
            "SELECT f.fid, memories.scope \
             FROM (SELECT rowid AS fid FROM memories_fts WHERE memories_fts MATCH ?4 ORDER BY rowid ASC) AS f \
             CROSS JOIN memories ON memories.id = f.fid \
             WHERE {VISIBLE_AND_LIVE} AND (memories.scope IS NULL OR memories.scope = ?3)"
        ),
        None => format!(
            "SELECT f.fid, memories.scope \
             FROM (SELECT rowid AS fid FROM memories_fts WHERE memories_fts MATCH ?3 ORDER BY rowid ASC) AS f \
             CROSS JOIN memories ON memories.id = f.fid \
             WHERE {VISIBLE_AND_LIVE}"
        ),
    };

    // Prepare one statement per token (`<= 32`), then stream all cursors in a K-way rowid merge.
    let mut stmts: Vec<(String, u32, rusqlite::Statement<'_>)> = Vec::with_capacity(tokens.len());
    for (quoted, bits) in tokens {
        stmts.push((quoted, bits, store.conn().prepare(&sql)?));
    }
    let mut cursors: Vec<StreamCursor<'_>> = Vec::with_capacity(stmts.len());
    for (quoted, bits, stmt) in &mut stmts {
        let mut rows = match scope {
            Some(req_scope) => stmt.query(params![
                viewer,
                viewer.is_owner(),
                req_scope,
                quoted.as_str()
            ])?,
            None => stmt.query(params![viewer, viewer.is_owner(), quoted.as_str()])?,
        };
        let head = next_doc_row(&mut rows)?;
        if head.is_some() {
            cursors.push(StreamCursor {
                bits: *bits,
                rows,
                head,
            });
        }
    }

    let mut max_b = 0.0_f64;
    let keep = recover_limit.max(1);
    let mut top_qualifying: Vec<(f64, i64)> = Vec::with_capacity(keep + 1);

    while let Some(min_fid) = cursors
        .iter()
        .filter_map(|c| c.head.as_ref().map(|(id, _)| *id))
        .min()
    {
        let mut mask = 0u32;
        let mut doc_scope: Option<String> = None;
        for c in &mut cursors {
            if c.head.as_ref().is_some_and(|(id, _)| *id == min_fid) {
                mask |= c.bits;
                if doc_scope.is_none()
                    && let Some((_, sc)) = c.head.take()
                {
                    doc_scope = sc;
                }
                c.head = next_doc_row(&mut c.rows)?;
            }
        }
        let extra = doc_scope
            .as_deref()
            .and_then(|s| matched_scope_terms.get(s));
        let mut matched_w = 0.0_f64;
        for (i, (term, &w)) in terms.iter().zip(term_weights.iter()).enumerate() {
            let hit_fts = i < 32 && (mask & (1u32 << i)) != 0;
            let hit_scope = extra.is_some_and(|set| set.contains(&term.lower));
            if hit_fts || hit_scope {
                matched_w += w;
            }
        }
        let b = matched_w / total_weight;
        if b > max_b {
            max_b = b;
        }
        if b >= needed_b {
            top_qualifying.push((b, min_fid));
            top_qualifying.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
            if top_qualifying.len() > keep {
                top_qualifying.truncate(keep);
            }
        }
    }

    Ok((max_b, top_qualifying))
}

struct ScoredCandidate {
    score: f64,
    b: f64,
    recalled: Recalled,
}

struct CoverageBasis {
    effective_tokens: Vec<Vec<String>>,
    term_weights: Vec<f64>,
    total_weight: f64,
    matched_scope_terms: HashMap<String, HashSet<String>>,
}

impl CoverageBasis {
    fn coverage_for(&self, memory: &Memory, terms: &[QueryTerm], mask: u32) -> f64 {
        if self.total_weight <= 0.0 {
            return 0.0;
        }
        let extra_covered = memory
            .scope
            .as_deref()
            .and_then(|sc| self.matched_scope_terms.get(sc));
        let mut matched_w = 0.0_f64;
        for (i, (term, &w)) in terms.iter().zip(self.term_weights.iter()).enumerate() {
            let hit_fts = i < 32 && (mask & (1u32 << i)) != 0;
            let hit_scope = extra_covered.is_some_and(|set| set.contains(&term.lower));
            if hit_fts || hit_scope {
                matched_w += w;
            }
        }
        matched_w / self.total_weight
    }
}

struct SingleQueryEval {
    scored: Vec<ScoredCandidate>,
    max_b: f64,
    has_unknown_name: bool,
    unknown_count: usize,
    /// `(capped_low_trust_id, capper_authority_id)` pairs that qualified in this evaluation so
    /// compound clause merging never reverses an established trust cap.
    capped_by: Vec<(i64, i64)>,
    /// IDs recovered by `exact_visible_top_b` behind the BM25 cutoff.
    recovered_ids: HashSet<i64>,
    /// Per-term token/weight/scope basis used to compute `b`, allowing compound merges to
    /// score clause-only candidates on the exact full-query coverage basis.
    basis: CoverageBasis,
}

fn abstention_threshold(has_unknown_name: bool, unknown_count: usize) -> Option<f64> {
    match (has_unknown_name, unknown_count >= 2) {
        (true, true) => Some(ABSTAIN_NAMED_MAX_B.max(ABSTAIN_MULTI_UNKNOWN_MAX_B)),
        (true, false) => Some(ABSTAIN_NAMED_MAX_B),
        (false, true) => Some(ABSTAIN_MULTI_UNKNOWN_MAX_B),
        (false, false) => None,
    }
}

impl SingleQueryEval {
    fn triggers_abstention(&self) -> bool {
        (self.has_unknown_name && self.max_b < ABSTAIN_NAMED_MAX_B)
            || (self.unknown_count >= 2 && self.max_b < ABSTAIN_MULTI_UNKNOWN_MAX_B)
    }

    fn is_clean_override(&self) -> bool {
        !self.has_unknown_name && self.unknown_count < 2 && self.max_b >= ABSTAIN_CLAUSE_OVERRIDE_B
    }
}

fn add_tokens(target: &mut HashSet<String>, text: &str) {
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if !word.is_empty() {
            target.insert(word.to_lowercase());
        }
    }
}

/// Caps any `LocalModel` or `Web` note just below the strongest qualifying newer non-stale
/// `Agent`/`Owner` note in the same scope, returning every `(low_id, authority_id)` pair that
/// qualified so downstream compound merges can preserve those ordering constraints. When
/// `needed_b` is `Some(thresh)`, a below-threshold authority (`ab < thresh`) may not cap a
/// qualifying candidate (`cand.b >= thresh`), and no cap may drop the last qualifying candidate
/// that sits strictly above `stub_ceil` down to or below `stub_ceil`.
fn apply_local_model_cap(scored: &mut [ScoredCandidate], needed_b: Option<f64>) -> Vec<(i64, i64)> {
    let authorities: Vec<(i64, String, i64, f64, f64)> = scored
        .iter()
        .filter(|c| {
            !c.recalled.stale && matches!(c.recalled.memory.trust, Trust::Agent | Trust::Owner)
        })
        .filter_map(|c| {
            c.recalled.memory.scope.as_ref().map(|sc| {
                (
                    c.recalled.memory.id,
                    sc.clone(),
                    c.recalled.memory.created,
                    c.b,
                    c.score,
                )
            })
        })
        .collect();
    if authorities.is_empty() {
        return Vec::new();
    }
    let stub_ceil = needed_b.map(|thresh| {
        scored
            .iter()
            .filter(|c| c.b < thresh)
            .map(|c| c.score)
            .fold(0.0_f64, f64::max)
    });
    let mut order: Vec<usize> = (0..scored.len()).collect();
    order.sort_by(|&a, &b| {
        scored[a].score.total_cmp(&scored[b].score).then(
            scored[a]
                .recalled
                .memory
                .id
                .cmp(&scored[b].recalled.memory.id),
        )
    });
    let mut capped = Vec::new();
    for idx in order {
        if !matches!(
            scored[idx].recalled.memory.trust,
            Trust::LocalModel | Trust::Web
        ) {
            continue;
        }
        let Some(sc) = scored[idx].recalled.memory.scope.as_deref() else {
            continue;
        };
        let cand_b = scored[idx].b;
        let cand_score = scored[idx].score;
        let cand_created = scored[idx].recalled.memory.created;
        let cand_id = scored[idx].recalled.memory.id;
        let cand_qualifies = needed_b.is_some_and(|t| cand_b >= t);
        let best_newer_agent = authorities
            .iter()
            .filter(|(_, asc, acreated, ab, ascore)| {
                asc == sc
                    && *acreated > cand_created
                    && (!cand_qualifies || needed_b.is_none_or(|t| *ab >= t))
                    && *ab >= LOCAL_CAP_MIN_B_RATIO * cand_b
                    && *ascore >= LOCAL_CAP_MIN_SCORE_RATIO * cand_score
            })
            .max_by(|a, b| a.4.total_cmp(&b.4).then(a.0.cmp(&b.0)));
        if let Some(&(agent_id, _, _, _, agent_score)) = best_newer_agent {
            if let (Some(thresh), Some(ceil)) = (needed_b, stub_ceil)
                && cand_qualifies
                && cand_score > ceil
                && agent_score * (1.0 - 1e-6) <= ceil
                && !scored
                    .iter()
                    .enumerate()
                    .any(|(j, other)| j != idx && other.b >= thresh && other.score > ceil)
            {
                continue;
            }
            capped.push((cand_id, agent_id));
            if cand_score >= agent_score {
                scored[idx].score = agent_score * (1.0 - 1e-6);
            }
        }
    }
    capped
}

/// Enforces previously established `(low_id, authority_id)` cap pairs after compound score
/// merging so normalizing per-clause scores can never lift a capped older local-model/web note
/// back above its newer authoritative note. When `needed_b` is `Some(thresh)`, no cap (from a
/// below-threshold OR lower-scoring qualifying authority) may drop the last qualifying
/// candidate that sits strictly above `stub_ceil` down to or below `stub_ceil`, and recovered
/// qualifying candidates are never capped by below-threshold authorities.
fn enforce_recorded_caps(
    scored: &mut [ScoredCandidate],
    caps: &[(i64, i64)],
    needed_b: Option<f64>,
    recovered_ids: &HashSet<i64>,
) {
    if caps.is_empty() {
        return;
    }
    let stub_ceil = needed_b.map(|thresh| {
        scored
            .iter()
            .filter(|c| c.b < thresh)
            .map(|c| c.score)
            .fold(0.0_f64, f64::max)
    });
    // Process lower-scoring candidates first so the strongest qualifying candidate is preserved
    // if only one can remain strictly above `stub_ceil`.
    let mut order: Vec<usize> = (0..scored.len()).collect();
    order.sort_by(|&a, &b| {
        scored[a].score.total_cmp(&scored[b].score).then(
            scored[a]
                .recalled
                .memory
                .id
                .cmp(&scored[b].recalled.memory.id),
        )
    });
    for idx in order {
        let low_id = scored[idx].recalled.memory.id;
        let cand_b = scored[idx].b;
        let cand_score = scored[idx].score;
        let cand_qualifies = needed_b.is_some_and(|t| cand_b >= t);
        let cap_score = caps
            .iter()
            .filter(|&&(lid, _)| lid == low_id)
            .filter_map(|&(_, aid)| {
                scored
                    .iter()
                    .find(|c| c.recalled.memory.id == aid)
                    .map(|c| (c.score, c.b))
            })
            .filter(|&(ascore, ab)| {
                if !cand_qualifies {
                    return true;
                }
                let Some(thresh) = needed_b else {
                    return true;
                };
                if ab < thresh && recovered_ids.contains(&low_id) {
                    return false;
                }
                let ceil = stub_ceil.unwrap_or(0.0);
                // If this cap would move a qualifying candidate from strictly above `ceil` to
                // at/below `ceil`, require at least one other qualifying candidate to remain
                // strictly above `ceil` (holds unconditionally for both below-threshold and
                // lower-scoring qualifying authorities).
                if cand_score > ceil && ascore * (1.0 - 1e-6) <= ceil {
                    return scored
                        .iter()
                        .enumerate()
                        .any(|(j, other)| j != idx && other.b >= thresh && other.score > ceil);
                }
                ab >= thresh
                    || scored
                        .iter()
                        .enumerate()
                        .any(|(j, other)| j != idx && other.b >= thresh && other.score > ceil)
            })
            .map(|(ascore, _)| ascore)
            .reduce(f64::min);
        if let Some(limit) = cap_score
            && scored[idx].score >= limit
        {
            scored[idx].score = limit * (1.0 - 1e-6);
        }
    }
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Evaluates one query (either the full query or a sub-clause) with Porter-aligned per-term
/// IDF coverage, `df = 0` scope-typo and technical-synonym rescue, preference-intent boost,
/// and the local-model/web recency cap.
#[allow(clippy::too_many_arguments)]
fn score_single(
    store: &Store,
    matcher: &ScopeMatcher,
    terms: &[QueryTerm],
    raw_text: &str,
    asked_scope: Option<&str>,
    scope: Option<&str>,
    k: usize,
    viewer: &Principal,
    now: i64,
    n_floor: f64,
    df_cache: &mut HashMap<String, usize>,
    min_needed_b: Option<f64>,
) -> Result<SingleQueryEval> {
    // Bound scope scanning to a reasonable prefix so an oversized query cannot scan megabytes
    // through the trie. Ignore non-aliased scopes with zero live shared notes so private-only or
    // ghost scopes never suppress unknown-name detection. Keep all matched scope words in
    // `all_scope_word_terms` (so known scopes are never treated as unknown names), while
    // bounding supplemental SQL queries to `MAX_SCOPE_SUPPLEMENTS`.
    let scan_text = &raw_text[..floor_char_boundary(raw_text, MAX_CLAUSE_SPLIT_BYTES)];
    let mut scope_hits: Vec<ScopeMatch> = matcher
        .find(scan_text)
        .into_iter()
        .filter(|h| h.alias || matcher.stats(&h.scope).live_notes > 0)
        .filter(|h| scope.is_none_or(|req_scope| h.scope == req_scope))
        .collect();
    let mut matched_scope_terms: HashMap<String, HashSet<String>> = HashMap::new();
    let mut all_scope_word_terms: HashSet<String> = HashSet::new();
    for hit in &scope_hits {
        let mut words = HashSet::new();
        add_tokens(&mut words, &hit.word);
        all_scope_word_terms.extend(words.iter().cloned());
        matched_scope_terms
            .entry(hit.scope.clone())
            .or_default()
            .extend(words);
    }
    scope_hits.truncate(MAX_SCOPE_SUPPLEMENTS);
    if let Some(req_scope) = scope {
        let entry = matched_scope_terms.entry(req_scope.to_owned()).or_default();
        let mut explicit_words = HashSet::new();
        add_tokens(&mut explicit_words, req_scope);
        if let Some(raw_sc) = asked_scope {
            add_tokens(&mut explicit_words, raw_sc);
        }
        all_scope_word_terms.extend(explicit_words.iter().cloned());
        entry.extend(explicit_words);
    }

    // Per-term FTS5 document frequencies (`O(1)` memory per term), with safe `df = 0` rescue.
    // Track whether a term's DF lookup was skipped due to budget exhaustion (`None`) so it is
    // never misclassified as an unknown term (`df == 0`).
    let mut effective_tokens: Vec<Vec<String>> = Vec::with_capacity(terms.len());
    let mut term_budget_exhausted: Vec<bool> = Vec::with_capacity(terms.len());
    let mut fts_query_terms: Vec<String> = Vec::new();
    for term in terms {
        let Some(df) = load_term_df(store, &term.lower, viewer, df_cache)? else {
            // Budget exhausted: keep the term in FTS retrieval and treat neutrally for IDF
            // so later clauses still match known notes instead of returning empty.
            if !fts_query_terms.contains(&term.lower) {
                fts_query_terms.push(term.lower.clone());
            }
            effective_tokens.push(vec![term.lower.clone()]);
            term_budget_exhausted.push(true);
            continue;
        };
        if df > 0 || all_scope_word_terms.contains(&term.lower) {
            if df > 0 && !fts_query_terms.contains(&term.lower) {
                fts_query_terms.push(term.lower.clone());
            }
            effective_tokens.push(vec![term.lower.clone()]);
            term_budget_exhausted.push(false);
            continue;
        }
        // 1. Typo rescue: df = 0 term (>= 5 chars) uniquely matching one populated scope.
        if scope.is_none()
            && scope_hits.len() < MAX_SCOPE_SUPPLEMENTS
            && let Some(rescued_scope) = matcher.resolve_typo_scope(&term.lower)
        {
            if !scope_hits.iter().any(|h| h.scope == rescued_scope) {
                scope_hits.push(ScopeMatch {
                    scope: rescued_scope.clone(),
                    word: term.lower.clone(),
                    at: 0,
                    alias: false,
                });
            }
            let scope_entry = matched_scope_terms
                .entry(rescued_scope.clone())
                .or_default();
            all_scope_word_terms.insert(term.lower.clone());
            scope_entry.insert(term.lower.clone());
            let mut scope_toks: Vec<String> = rescued_scope
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_lowercase)
                .collect();
            for st in &scope_toks {
                // Keep rescued canonical scope tokens classified as scope words so typo-only
                // queries still trigger the exact-scope recent fallback.
                all_scope_word_terms.insert(st.clone());
                scope_entry.insert(st.clone());
                if load_term_df(store, st, viewer, df_cache)?.is_some_and(|d| d > 0)
                    && !fts_query_terms.contains(st)
                {
                    fts_query_terms.push(st.clone());
                }
            }
            if scope_toks.is_empty() {
                scope_toks.push(term.lower.clone());
            }
            effective_tokens.push(scope_toks);
            term_budget_exhausted.push(false);
            continue;
        }
        // 2. Universal technical synonym rescue when original term has df = 0.
        if let Some(syn) = df_zero_synonym(&term.lower)
            && load_term_df(store, syn, viewer, df_cache)?.is_some_and(|d| d > 0)
        {
            let syn_s = syn.to_owned();
            if !fts_query_terms.contains(&syn_s) {
                fts_query_terms.push(syn_s.clone());
            }
            effective_tokens.push(vec![syn_s]);
            term_budget_exhausted.push(false);
            continue;
        }
        effective_tokens.push(vec![term.lower.clone()]);
        term_budget_exhausted.push(false);
    }

    // Compute per-term IDF weights and unknown-term flags after rescue.
    let mut term_weights: Vec<f64> = Vec::with_capacity(terms.len());
    let mut has_unknown_name = false;
    let mut unknown_count = 0usize;
    let mut all_terms_have_fts = true;
    for ((term, eff), &exhausted) in terms
        .iter()
        .zip(effective_tokens.iter())
        .zip(term_budget_exhausted.iter())
    {
        if exhausted {
            all_terms_have_fts = false;
            // Neutral IDF weight when DF budget was exhausted; never treat as unknown term.
            term_weights.push(((n_floor + 1.0) / 10.5).ln());
            continue;
        }
        let df = eff
            .iter()
            .map(|tok| df_cache.get(tok.as_str()).copied().unwrap_or(0))
            .max()
            .unwrap_or(0);
        if df == 0 {
            all_terms_have_fts = false;
            if !all_scope_word_terms.contains(&term.lower) {
                unknown_count += 1;
                if term.is_named_form {
                    has_unknown_name = true;
                }
            }
        }
        let w = ((n_floor + 1.0) / (df as f64 + 0.5)).ln();
        term_weights.push(w);
    }
    let total_weight: f64 = term_weights.iter().sum();

    // Fast AND-intersection first when there are 2..=6 FTS terms, every term exists in FTS,
    // and there is no unscoped scope-mention ambiguity. Always retain AND rows when falling
    // back to OR so rare complete matches are never lost behind 200 shorter partial matches.
    let min_and_hits = (k.saturating_mul(4)).clamp(16, CANDIDATES);
    let mut found: Vec<(Memory, Option<f64>)> = Vec::new();
    let mut seen_ids: HashSet<i64> = HashSet::new();

    let unscoped_hits = if scope.is_none() {
        &scope_hits[..]
    } else {
        &[]
    };
    let use_and_fast =
        unscoped_hits.is_empty() && all_terms_have_fts && (2..=6).contains(&fts_query_terms.len());
    let mut got_enough_and = false;
    let mut or_hit_cap = false;
    if use_and_fast && let Some(and_fts) = fts_query_and(&fts_query_terms) {
        let and_rows = query_fts_memories(store, &and_fts, scope, viewer, CANDIDATES)?;
        if and_rows.len() >= min_and_hits {
            got_enough_and = true;
        }
        for (m, rank) in and_rows {
            if seen_ids.insert(m.id) {
                found.push((m, Some(rank)));
            }
        }
    }

    if !got_enough_and && let Some(or_fts) = fts_query_or(&fts_query_terms) {
        let or_rows = query_fts_memories(store, &or_fts, scope, viewer, CANDIDATES)?;
        or_hit_cap = or_rows.len() >= CANDIDATES;
        for (m, rank) in or_rows {
            if seen_ids.insert(m.id) {
                found.push((m, Some(rank)));
            }
        }
    }

    // Supplement unscoped queries that name a known scope or alias, bounded by MAX_SCOPE_SUPPLEMENTS
    // and total supplemental rows so candidate work stays strictly bounded.
    if !unscoped_hits.is_empty() {
        let non_scope_terms: Vec<String> = fts_query_terms
            .iter()
            .filter(|t| !all_scope_word_terms.contains(*t))
            .cloned()
            .collect();
        let max_total_candidates = CANDIDATES + MAX_SCOPE_SUPPLEMENTS * 20;
        if let Some(sub_fts) = fts_query_or(&non_scope_terms) {
            if or_hit_cap {
                let per_scope = (CANDIDATES / unscoped_hits.len().max(1)).clamp(20, 40);
                for hit in unscoped_hits {
                    if found.len() >= max_total_candidates {
                        break;
                    }
                    let take = (max_total_candidates - found.len()).min(per_scope);
                    for (m, rank) in
                        query_fts_exact_scope(store, &sub_fts, &hit.scope, viewer, take)?
                    {
                        if seen_ids.insert(m.id) {
                            found.push((m, Some(rank)));
                        }
                    }
                }
            }
        } else if non_scope_terms.is_empty() && unknown_count == 0 {
            // Query named only scope(s)/alias(es): surface recent notes filed in those scopes
            // even when they don't repeat the scope name in their text or tags.
            let per_scope = (CANDIDATES / unscoped_hits.len().max(1)).clamp(20, 40);
            for hit in unscoped_hits {
                if found.len() >= max_total_candidates {
                    break;
                }
                let take = (max_total_candidates - found.len()).min(per_scope);
                for m in recent_in_exact_scope(store, &hit.scope, viewer, take)? {
                    if seen_ids.insert(m.id) {
                        found.push((m, None));
                    }
                }
            }
        }
    }

    let cand_masks = load_candidate_masks(store, &seen_ids, &effective_tokens, df_cache)?;
    let basis = CoverageBasis {
        effective_tokens,
        term_weights,
        total_weight,
        matched_scope_terms,
    };

    let best = found
        .iter()
        .filter_map(|(_, rank)| rank.map(|r| -r))
        .fold(0.0, f64::max);
    let pref_intent = terms.iter().any(|t| t.lower.starts_with("prefer"));

    let score_memory = |memory: Memory, relevance: f64, b: f64| -> ScoredCandidate {
        let extra_covered = memory
            .scope
            .as_deref()
            .and_then(|sc| basis.matched_scope_terms.get(sc));
        let coverage = if terms.len() >= 2 {
            0.45 + 0.55 * b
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
        let pref_boost = if pref_intent && memory.kind == Kind::Preference {
            PREFERENCE_INTENT_BOOST
        } else {
            1.0
        };
        let stale = is_stale(&memory, now);
        let score = relevance
            * coverage
            * scope_boost
            * pref_boost
            * recency(&memory, now)
            * trust_weight(memory.trust)
            * if stale { STALE_FACTOR } else { 1.0 };
        ScoredCandidate {
            score,
            b,
            recalled: Recalled { memory, stale },
        }
    };

    let mut max_b = 0.0_f64;
    let mut scored: Vec<ScoredCandidate> = found
        .into_iter()
        .map(|(memory, rank)| {
            let relevance = match rank {
                Some(r) if best > 0.0 => (-r).max(0.0) / best,
                Some(_) => 1.0,
                None => SCOPE_ONLY_RELEVANCE,
            };
            let mask = cand_masks.get(&memory.id).copied().unwrap_or(0);
            let b = basis.coverage_for(&memory, terms, mask);
            if b > max_b {
                max_b = b;
            }
            score_memory(memory, relevance, b)
        })
        .collect();

    // If the OR candidate set hit CANDIDATES and `max_b` sits below a decision threshold
    // (either abstention or clean-clause override), run the O(K+k) streaming exact merge over
    // all live visible matches so corpus-wide BM25 truncation can never leak private notes by
    // flipping abstention or dropping the qualifying evidence note(s).
    let needed_b = match (
        abstention_threshold(has_unknown_name, unknown_count),
        min_needed_b,
    ) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let mut recovered_ids: HashSet<i64> = HashSet::new();
    if let Some(thresh) = needed_b
        && or_hit_cap
        && max_b < thresh
    {
        let (exact_b, recovered) = exact_visible_top_b(
            store,
            terms,
            &basis.effective_tokens,
            &basis.term_weights,
            basis.total_weight,
            &basis.matched_scope_terms,
            &all_scope_word_terms,
            scope,
            viewer,
            df_cache,
            thresh,
            k,
        )?;
        if exact_b > max_b {
            max_b = exact_b;
        }
        for (rec_b, rec_id) in recovered {
            if seen_ids.insert(rec_id)
                && let Some(memory) = store.get(rec_id)?
            {
                recovered_ids.insert(rec_id);
                scored.push(score_memory(memory, 1.0, rec_b));
            }
        }
    }

    // When a coverage threshold `thresh` gates whether this query/clause may answer at all,
    // floor EVERY qualifying candidate (`b >= thresh` — whether from AND, OR, or recovery)
    // strictly above all non-qualifying stubs (`b < thresh`) BEFORE trust capping and
    // `truncate(CANDIDATES)`, and prevent below-threshold authorities from capping qualifying
    // evidence back below stubs.
    if let Some(thresh) = needed_b
        && scored.iter().any(|c| c.b >= thresh)
    {
        let stub_ceil = scored
            .iter()
            .filter(|c| c.b < thresh)
            .map(|c| c.score)
            .fold(0.0_f64, f64::max);
        for cand in &mut scored {
            if cand.b >= thresh {
                let min_ev_score = stub_ceil * (1.0 + 1e-3) + cand.b * 1e-3;
                if cand.score < min_ev_score {
                    cand.score = min_ev_score;
                }
            }
        }
    }

    let capped_by = apply_local_model_cap(&mut scored, needed_b);
    scored.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(b.recalled.memory.id.cmp(&a.recalled.memory.id))
    });
    scored.truncate(CANDIDATES);

    Ok(SingleQueryEval {
        scored,
        max_b,
        has_unknown_name,
        unknown_count,
        capped_by,
        recovered_ids,
        basis,
    })
}

/// FTS matches for `terms`, best first.
#[allow(clippy::too_many_arguments)]
fn matches(
    store: &Store,
    matcher: &ScopeMatcher,
    terms: &[QueryTerm],
    raw_text: &str,
    asked_scope: Option<&str>,
    scope: Option<&str>,
    k: usize,
    viewer: &Principal,
    now: i64,
) -> Result<Vec<Recalled>> {
    let n_floor = (live_visible_count(store, viewer)? as f64).max(IDF_DOC_FLOOR);
    let mut df_cache: HashMap<String, usize> = HashMap::new();

    let full = score_single(
        store,
        matcher,
        terms,
        raw_text,
        asked_scope,
        scope,
        k,
        viewer,
        now,
        n_floor,
        &mut df_cache,
        None,
    )?;

    let (raw_clause_count, valid_clauses) = split_clauses(raw_text);
    let full_abstains = full.triggers_abstention();

    // Stream self-contained sub-clause evaluations when either:
    // - the query has >= 2 independent clauses to merge (multi-fact questions), OR
    // - the whole query would abstain on a compound question (`raw_clause_count >= 2`) and a
    //   clean sub-clause might answer its known half.
    if valid_clauses.len() >= 2
        || (full_abstains && raw_clause_count >= 2 && !valid_clauses.is_empty())
    {
        if full_abstains {
            let mut merged: HashMap<i64, ScoredCandidate> = HashMap::new();
            let mut recorded_caps = Vec::new();
            let mut recovered_ids = full.recovered_ids;
            for clause in &valid_clauses {
                let c_terms = query_terms(clause);
                if c_terms.len() < 2 {
                    continue;
                }
                let ev = score_single(
                    store,
                    matcher,
                    &c_terms,
                    clause,
                    asked_scope,
                    scope,
                    k,
                    viewer,
                    now,
                    n_floor,
                    &mut df_cache,
                    Some(ABSTAIN_CLAUSE_OVERRIDE_B),
                )?;
                if !ev.is_clean_override() {
                    continue;
                }
                // The full query declined to answer. Its trust ordering only applies
                // between notes that answer the same clean clause. Check before the
                // top-20 cut since either note can also enter through another clause.
                let eligible: HashSet<i64> = ev
                    .scored
                    .iter()
                    .filter(|c| c.b >= CLAUSE_MIN_B)
                    .map(|c| c.recalled.memory.id)
                    .collect();
                recorded_caps.extend(full.capped_by.iter().chain(&ev.capped_by).copied().filter(
                    |(low, authority)| eligible.contains(low) && eligible.contains(authority),
                ));
                recovered_ids.extend(ev.recovered_ids);
                // Filter by CLAUSE_MIN_B *before* taking CLAUSE_MERGE_TOP so low-coverage
                // BM25 stubs cannot push qualifying evidence past the 20-item cut.
                let qualifying: Vec<ScoredCandidate> = ev
                    .scored
                    .into_iter()
                    .filter(|c| eligible.contains(&c.recalled.memory.id))
                    .take(CLAUSE_MERGE_TOP)
                    .collect();
                let top = qualifying.first().map_or(0.0, |c| c.score);
                if top <= 0.0 {
                    continue;
                }
                for cand in qualifying {
                    let norm = cand.score / top;
                    let id = cand.recalled.memory.id;
                    merged
                        .entry(id)
                        .and_modify(|e| {
                            if norm > e.score {
                                e.score = norm;
                                e.b = cand.b;
                            }
                        })
                        .or_insert(ScoredCandidate {
                            score: norm,
                            b: cand.b,
                            recalled: cand.recalled,
                        });
                }
            }
            if merged.is_empty() {
                return Ok(Vec::new());
            }
            let mut out: Vec<ScoredCandidate> = merged.into_values().collect();
            let override_thresh = Some(ABSTAIN_CLAUSE_OVERRIDE_B);
            // Normalizing the clause scores must preserve the shared ordering.
            enforce_recorded_caps(&mut out, &recorded_caps, override_thresh, &recovered_ids);
            out.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then(b.recalled.memory.id.cmp(&a.recalled.memory.id))
            });
            out.truncate(CANDIDATES);
            return Ok(out.into_iter().map(|c| c.recalled).collect());
        }

        if valid_clauses.len() >= 2 {
            let full_top = full.scored.first().map_or(0.0, |c| c.score);
            let mut merged: HashMap<i64, ScoredCandidate> = HashMap::new();
            let mut clause_only_ids: HashSet<i64> = HashSet::new();
            let mut recorded_caps = full.capped_by;
            let mut recovered_ids = full.recovered_ids;
            if full_top > 0.0 {
                for cand in full.scored {
                    let norm = cand.score / full_top;
                    merged.insert(
                        cand.recalled.memory.id,
                        ScoredCandidate {
                            score: norm,
                            b: cand.b,
                            recalled: cand.recalled,
                        },
                    );
                }
            }
            for clause in &valid_clauses {
                let c_terms = query_terms(clause);
                if c_terms.len() < 2 {
                    continue;
                }
                let ev = score_single(
                    store,
                    matcher,
                    &c_terms,
                    clause,
                    asked_scope,
                    scope,
                    k,
                    viewer,
                    now,
                    n_floor,
                    &mut df_cache,
                    None,
                )?;
                if ev.triggers_abstention() {
                    continue;
                }
                recorded_caps.extend(ev.capped_by);
                recovered_ids.extend(ev.recovered_ids);
                let top = ev.scored.first().map_or(0.0, |c| c.score);
                if top <= 0.0 {
                    continue;
                }
                // Filter by CLAUSE_MIN_B before taking CLAUSE_MERGE_TOP so low-coverage stubs
                // never displace qualifying clause matches.
                for cand in ev
                    .scored
                    .into_iter()
                    .filter(|c| c.b >= CLAUSE_MIN_B)
                    .take(CLAUSE_MERGE_TOP)
                {
                    let contrib = CLAUSE_SCORE_WEIGHT * (cand.score / top);
                    let id = cand.recalled.memory.id;
                    merged
                        .entry(id)
                        .and_modify(|e| {
                            // Keep the full-query coverage basis intact while raising score;
                            // cross-clause coverage maxima must not disqualify full-query caps.
                            e.score = e.score.max(contrib);
                        })
                        .or_insert_with(|| {
                            clause_only_ids.insert(id);
                            ScoredCandidate {
                                score: contrib,
                                b: 0.0,
                                recalled: cand.recalled,
                            }
                        });
                }
            }
            // Compute exact full-query coverage for clause-only candidates so every merged
            // candidate shares one uniform full-query coverage basis before applying the
            // full-query threshold and trust caps (independent of BM25 truncation).
            if !clause_only_ids.is_empty() {
                let masks = load_candidate_masks(
                    store,
                    &clause_only_ids,
                    &full.basis.effective_tokens,
                    &df_cache,
                )?;
                for id in clause_only_ids {
                    if let Some(entry) = merged.get_mut(&id) {
                        let mask = masks.get(&id).copied().unwrap_or(0);
                        entry.b = full.basis.coverage_for(&entry.recalled.memory, terms, mask);
                    }
                }
            }
            let mut out: Vec<ScoredCandidate> = merged.into_values().collect();
            // Re-apply local-model cap on the uniform full-query coverage basis and enforce
            // every recorded cap from the full query and clauses while preserving any
            // full-query threshold guard so below-threshold authorities cannot demote
            // qualifying evidence.
            let full_thresh = abstention_threshold(full.has_unknown_name, full.unknown_count);
            apply_local_model_cap(&mut out, full_thresh);
            enforce_recorded_caps(&mut out, &recorded_caps, full_thresh, &recovered_ids);
            out.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then(b.recalled.memory.id.cmp(&a.recalled.memory.id))
            });
            out.truncate(CANDIDATES);
            return Ok(out.into_iter().map(|c| c.recalled).collect());
        }
    }

    if full_abstains {
        return Ok(Vec::new());
    }

    Ok(full.scored.into_iter().map(|c| c.recalled).collect())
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

/// Owner and agent notes clearly outrank lower-trust local-model harvests and web excerpts,
/// while a much stronger match from a lower tier can still surface ahead of a weak mention.
fn trust_weight(t: Trust) -> f64 {
    match t {
        Trust::Owner => 1.0,
        Trust::Agent => 0.95,
        Trust::LocalModel => 0.65,
        Trust::Web => 0.60,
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

    #[test]
    fn agent_note_outranks_legacy_local_model_note_with_slight_bm25_edge() {
        let mut s = Store::open_in_memory().unwrap();
        let noisy_local = put_as(
            &mut s,
            &scoped(
                "worker registration failed: worker not registered for write access on legacy bus",
                "broker-b",
            ),
            Principal::gemma(),
            Trust::LocalModel,
            NOW - 4 * DAY,
            None,
        );
        let authoritative = put_as(
            &mut s,
            &scoped(
                "worker is now registered for write access over mutual TLS on port 8443",
                "broker-b",
            ),
            Principal::claude(),
            Trust::Agent,
            NOW,
            None,
        );
        for filler in [
            "alpha storage setup",
            "beta display profile",
            "gamma audio pipeline",
            "delta build cache",
            "epsilon fan curve",
            "zeta network bridge",
        ] {
            put(&mut s, &mem(filler));
        }
        let hits = recall(
            &s,
            &RecallQuery {
                text: "worker registered write access".into(),
                scope: Some("broker-b".into()),
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        assert_eq!(hits[0].memory.id, authoritative);
        assert!(hits.iter().any(|r| r.memory.id == noisy_local));
    }

    #[test]
    fn explicit_scope_typo_resolves_to_unique_populated_scope() {
        let mut s = Store::open_in_memory().unwrap();
        let note = put(&mut s, &scoped("nightly backup verified cleanly", "reqall"));
        let hits = recall(
            &s,
            &RecallQuery {
                text: "nightly backup".into(),
                scope: Some("recall".into()),
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        assert_eq!(ids(&hits), vec![note]);
    }

    #[test]
    fn porter_stemming_matches_inflections_and_preserves_exact_ranking() {
        let mut s = Store::open_in_memory().unwrap();
        let target = put(
            &mut s,
            &mem("systemd timers configured for nightly backups"),
        );
        put(&mut s, &mem("unrelated storage tuning note"));
        let hits = ask(&s, "configuring backup timer");
        assert_eq!(ids(&hits), vec![target]);
    }

    #[test]
    fn abstains_on_unknown_named_topics_and_multi_unknown_lowercased_queries_without_leaking_private_notes()
     {
        let mut s = Store::open_in_memory().unwrap();
        for text in [
            "router gateway configuration on desktop",
            "LAN port configuration for local service",
            "cluster node health monitor on rack",
            "process exit status reporting guide",
            "metrics endpoint setup on rack",
            "network peer configuration guide",
        ] {
            put(&mut s, &mem(text));
        }
        // A private note under a private-only scope must NOT expose its term or scope name
        // to another agent's abstention check.
        put_as(
            &mut s,
            &NewMemory {
                private: true,
                scope: Some("ZephyrVault".into()),
                ..mem("ZephyrVault KestrelNet tunnel credentials")
            },
            Principal::gemma(),
            Trust::LocalModel,
            NOW,
            None,
        );

        // Unknown named entity + weak generic term match abstains (even when it matches a
        // private-only scope name of another agent).
        assert!(ask(&s, "ZephyrVault KestrelNet exit node configuration").is_empty());
        // Lowercased query with >= 2 unknown terms and weak generic match also abstains.
        assert!(ask(&s, "zephyrvault kestrelnet exit node configuration").is_empty());
        // Unknown token with digit (`net9`).
        assert!(ask(&s, "KestrelNet net9 peer configuration").is_empty());
        // Compound question where whole-query coverage is well below 0.50 (3 unknown names +
        // 1 unknown term in clause 2) still overrides abstention via clean clause 1.
        let compound = ask(
            &s,
            "What is the router gateway configuration, and does ZephyrVault KestrelNet net9 support NimbusProto?",
        );
        assert!(!compound.is_empty());
        assert!(compound[0].memory.text.contains("router gateway"));
        // Gemma (author of the private note) still sees her own note ranked first.
        let own = recall(
            &s,
            &RecallQuery::new("ZephyrVault KestrelNet"),
            &Principal::gemma(),
            NOW,
        )
        .unwrap();
        assert!(!own.is_empty());
        assert!(own[0].memory.text.contains("ZephyrVault"));
    }

    #[test]
    fn another_agents_private_note_cannot_flip_abstention_or_compound_override_and_evidence_surfaces()
     {
        // Reproduces Astra's exact counterexample: 201 short `alpha`, 200 short `beta`,
        // 200 short `gamma` notes + 1 longer target `beta gamma red blue green gold black`.
        // Adding an unrelated long private note (`oak` x 120) changes corpus avg doc length
        // and shifts the target across BM25's 200-candidate cutoff.
        let build_store = |with_private: bool| {
            let mut s = Store::open_in_memory().unwrap();
            for i in 0..201 {
                put(&mut s, &mem(&format!("alpha n{i}")));
            }
            for i in 0..200 {
                put(&mut s, &mem(&format!("beta m{i}")));
            }
            for i in 0..200 {
                put(&mut s, &mem(&format!("gamma p{i}")));
            }
            let target = put(&mut s, &mem("beta gamma red blue green gold black"));
            if with_private {
                put_as(
                    &mut s,
                    &NewMemory {
                        private: true,
                        ..mem(&"oak ".repeat(120))
                    },
                    Principal::gemma(),
                    Trust::LocalModel,
                    NOW,
                    None,
                );
            }
            (s, target)
        };

        let (s_without, target_without) = build_store(false);
        let (s_with, target_with) = build_store(true);
        let compound_q = "alpha beta gamma; NimbusProto KestrelNet";
        let without = ask(&s_without, compound_q);
        let with = ask(&s_with, compound_q);
        assert_eq!(without.is_empty(), with.is_empty());
        assert!(
            ids(&without).contains(&target_without),
            "qualifying evidence note must surface even when BM25 ranks it past CANDIDATES"
        );
        assert!(ids(&with).contains(&target_with));

        // Direct abstention fallback with same-scope fresh below-threshold Agent stubs (4 of 5
        // terms, b ~ 0.41) and a 1-day-old LocalModel target (5 of 5 terms, b ~ 0.51):
        // below-threshold authorities must NOT cap the only qualifying evidence below the stubs.
        let mut s_direct = Store::open_in_memory().unwrap();
        let terms5 = ["alpha", "beta", "gamma", "delta", "epsilon"];
        let mut idx = 0usize;
        for omit in 0..5 {
            let four: Vec<&str> = terms5
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != omit)
                .map(|(_, &t)| t)
                .collect();
            for _ in 0..50 {
                put(
                    &mut s_direct,
                    &scoped(&format!("{} u{idx}", four.join(" ")), "harbor"),
                );
                idx += 1;
            }
        }
        let long_local_target = put_as(
            &mut s_direct,
            &scoped(
                &format!(
                    "alpha beta gamma delta epsilon {}",
                    "fillerword ".repeat(80)
                ),
                "harbor",
            ),
            Principal::gemma(),
            Trust::LocalModel,
            NOW - DAY,
            None,
        );
        let direct = ask(&s_direct, "NimbusProto alpha beta gamma delta epsilon");
        assert!(
            ids(&direct).contains(&long_local_target),
            "below-threshold stubs must not cap or displace the only qualifying evidence: {:?}",
            ids(&direct)
        );
        // Both compound merge paths (non-abstaining multi-clause and abstention-override)
        // must also preserve the threshold guard so below-threshold stubs cannot demote the
        // only qualifying target outside default k=5.
        let compound_non_abstain = ask(
            &s_direct,
            "NimbusProto alpha beta; NimbusProto gamma delta epsilon",
        );
        assert!(
            ids(&compound_non_abstain).contains(&long_local_target),
            "compound multi-clause merge must preserve threshold guard: {:?}",
            ids(&compound_non_abstain)
        );
        let compound_override = ask(
            &s_direct,
            "nimbusproto alpha beta gamma delta epsilon; KestrelNet ZephyrVault",
        );
        assert!(
            ids(&compound_override).contains(&long_local_target),
            "compound abstention-override merge must preserve threshold guard: {:?}",
            ids(&compound_override)
        );

        // Two qualifying older LocalModel targets with 150 fresh below-threshold stubs (so both
        // targets appear inside CANDIDATES=200 on full query): mutual demotion via recorded caps
        // must never push BOTH qualifying targets below the stubs.
        let mut s_two = Store::open_in_memory().unwrap();
        let mut idx2 = 0usize;
        for omit in 0..5 {
            let four: Vec<&str> = terms5
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != omit)
                .map(|(_, &t)| t)
                .collect();
            for _ in 0..30 {
                put(
                    &mut s_two,
                    &scoped(&format!("{} v{idx2}", four.join(" ")), "harbor"),
                );
                idx2 += 1;
            }
        }
        let target_a = put_as(
            &mut s_two,
            &scoped(
                &format!(
                    "alpha beta gamma delta epsilon {}",
                    "fillerword ".repeat(80)
                ),
                "harbor",
            ),
            Principal::gemma(),
            Trust::LocalModel,
            NOW - DAY,
            None,
        );
        let target_b = put_as(
            &mut s_two,
            &scoped(
                &format!("alpha beta gamma delta epsilon {}", "secondpad ".repeat(80)),
                "harbor",
            ),
            Principal::gemma(),
            Trust::LocalModel,
            NOW - 2 * DAY,
            None,
        );
        let two_hits = ask(
            &s_two,
            "nimbusproto alpha beta gamma delta epsilon; KestrelNet ZephyrVault",
        );
        let two_ids = ids(&two_hits);
        assert!(
            two_ids.contains(&target_a) || two_ids.contains(&target_b),
            "at least one qualifying target must survive recorded caps above all stubs: {two_ids:?}"
        );

        // Even when a qualifying authority itself sits below `stub_ceil` (e.g. authority at
        // 0.717 vs below-threshold stubs boosted to 0.90), its recorded cap must not push the
        // sole higher-scoring qualifying candidate below `stub_ceil`.
        let mk_cand = |id: i64, trust: Trust, created: i64, score: f64, b: f64| ScoredCandidate {
            score,
            b,
            recalled: Recalled {
                memory: Memory {
                    id,
                    text: format!("note {id}"),
                    kind: Kind::Fact,
                    tags: vec![],
                    scope: Some("harbor".into()),
                    author: author(Principal::claude()),
                    source: "conversation".into(),
                    trust,
                    created,
                    updated: created,
                    supersedes: None,
                    review_by: None,
                    deleted: false,
                    private: false,
                },
                stale: false,
            },
        };
        let mut synthetic = vec![
            mk_cand(1, Trust::LocalModel, NOW - DAY, 1.0, 0.55),
            mk_cand(2, Trust::Agent, NOW, 0.717, 0.52),
            mk_cand(3, Trust::Agent, NOW, 0.90, 0.41),
            mk_cand(4, Trust::Agent, NOW, 0.90, 0.41),
            mk_cand(5, Trust::Agent, NOW, 0.90, 0.41),
            mk_cand(6, Trust::Agent, NOW, 0.90, 0.41),
            mk_cand(7, Trust::Agent, NOW, 0.90, 0.41),
        ];
        apply_local_model_cap(&mut synthetic, Some(0.50));
        enforce_recorded_caps(&mut synthetic, &[(1, 2)], Some(0.50), &HashSet::new());
        assert!(
            synthetic[0].score > 0.90,
            "sole qualifier above stub_ceil (0.90) must not be demoted below stubs by a 0.717 authority: {}",
            synthetic[0].score
        );

        // Clause-only candidates absent from the full-query top 200 must get their actual
        // full-query coverage before trust capping, so second-clause Agent notes cannot wear
        // clause-local coverage (1.0) to cap a full-query LocalModel qualifier — and adding
        // an unrelated invisible private note cannot flip the ranking.
        let build_clause_basis = |with_private: bool| {
            let mut s = Store::open_in_memory().unwrap();
            let qual = put_as(
                &mut s,
                &NewMemory {
                    scope: Some("harbor".into()),
                    ..mem("alpha beta gamma delta epsilon zeta")
                },
                Principal::gemma(),
                Trust::LocalModel,
                NOW - DAY,
                None,
            );
            for i in 0..199 {
                let term = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"][i % 6];
                put_as(
                    &mut s,
                    &NewMemory {
                        scope: Some("harbor".into()),
                        ..mem(&format!("{term} d{i}"))
                    },
                    Principal::claude(),
                    Trust::Agent,
                    NOW - 2 * DAY,
                    None,
                );
            }
            let pad = "padding ".repeat(20);
            for i in 0..5 {
                put_as(
                    &mut s,
                    &NewMemory {
                        scope: Some("harbor".into()),
                        ..mem(&format!("theta iota {pad} id{i}"))
                    },
                    Principal::claude(),
                    Trust::Agent,
                    NOW,
                    None,
                );
            }
            if with_private {
                put_as(
                    &mut s,
                    &NewMemory {
                        private: true,
                        ..mem(&"oak ".repeat(120))
                    },
                    Principal::gemma(),
                    Trust::LocalModel,
                    NOW,
                    None,
                );
            }
            (s, qual)
        };
        let (s_cb_no, qual_no) = build_clause_basis(false);
        let (s_cb_yes, qual_yes) = build_clause_basis(true);
        let q_cb = "alpha beta gamma delta epsilon zeta; theta iota; NimbusProto";
        let hits_cb_no = ask(&s_cb_no, q_cb);
        let hits_cb_yes = ask(&s_cb_yes, q_cb);
        assert_eq!(
            hits_cb_no.first().map(|r| r.memory.id),
            Some(qual_no),
            "clause-only Agent notes with low full-query coverage must not cap the sole full-query qualifier: {:?}",
            ids(&hits_cb_no)
        );
        assert_eq!(
            hits_cb_yes.first().map(|r| r.memory.id),
            Some(qual_yes),
            "invisible private note must not change compound qualifier rank: {:?}",
            ids(&hits_cb_yes)
        );

        // AND/OR union of 201 candidates where the 1 AND match ranks 201st before flooring:
        // flooring qualifying clause candidates before `truncate(CANDIDATES)` ensures an
        // unrelated private `oak x 120` note cannot flip the compound answer.
        let build_201 = |with_private: bool| {
            let mut s = Store::open_in_memory().unwrap();
            for term in ["alpha", "beta", "gamma"] {
                for i in 0..200 {
                    put(&mut s, &mem(&format!("{term} n{i}")));
                }
            }
            let target = put(
                &mut s,
                &mem(&format!("alpha beta gamma {}", "fillerword ".repeat(18))),
            );
            if with_private {
                put_as(
                    &mut s,
                    &NewMemory {
                        private: true,
                        ..mem(&"oak ".repeat(120))
                    },
                    Principal::gemma(),
                    Trust::LocalModel,
                    NOW,
                    None,
                );
            }
            (s, target)
        };
        let (s201_no, t201_no) = build_201(false);
        let (s201_yes, t201_yes) = build_201(true);
        let got201_no = ask(&s201_no, compound_q);
        let got201_yes = ask(&s201_yes, compound_q);
        assert!(
            ids(&got201_no).contains(&t201_no),
            "201st-ranked qualifying AND hit must survive truncate(CANDIDATES): {:?}",
            ids(&got201_no)
        );
        assert!(ids(&got201_yes).contains(&t201_yes));

        // Smaller corpus where target ranks 62nd (outside top 20, inside CANDIDATES=200):
        // filtering CLAUSE_MIN_B before taking CLAUSE_MERGE_TOP ensures an unrelated private
        // note shifting target from rank 62 to rank 1 cannot flip the compound answer.
        let build_small = |with_private: bool| {
            let mut s = Store::open_in_memory().unwrap();
            for i in 0..21 {
                put(&mut s, &mem(&format!("alpha n{i}")));
            }
            for i in 0..20 {
                put(&mut s, &mem(&format!("beta m{i}")));
            }
            for i in 0..20 {
                put(&mut s, &mem(&format!("gamma p{i}")));
            }
            let target = put(
                &mut s,
                &mem("beta gamma red blue green gold black white yellow gray violet"),
            );
            if with_private {
                put_as(
                    &mut s,
                    &NewMemory {
                        private: true,
                        ..mem(&"oak ".repeat(120))
                    },
                    Principal::gemma(),
                    Trust::LocalModel,
                    NOW,
                    None,
                );
            }
            (s, target)
        };
        let (small_no, small_t_no) = build_small(false);
        let (small_yes, small_t_yes) = build_small(true);
        let got_no = ask(&small_no, compound_q);
        let got_yes = ask(&small_yes, compound_q);
        assert!(ids(&got_no).contains(&small_t_no));
        assert!(ids(&got_yes).contains(&small_t_yes));
    }

    #[test]
    fn unrelated_clauses_cannot_cap_each_others_answers_when_the_full_query_abstains() {
        let mut s = Store::open_in_memory().unwrap();
        // Put the second clause's answers near the full-query BM25 cutoff.
        for i in 0..CANDIDATES - 1 {
            let term = ["alpha", "beta", "gamma", "delta"][i % 4];
            put_as(
                &mut s,
                &mem(&format!("{term} d{i}")),
                Principal::claude(),
                Trust::Agent,
                NOW - 2 * DAY,
                None,
            );
        }
        let only_answer = put_as(
            &mut s,
            &scoped("alpha beta gamma delta filler filler filler", "harbor"),
            Principal::gemma(),
            Trust::LocalModel,
            NOW - DAY,
            None,
        );
        for (i, len) in [30, 31, 31, 32, 33].into_iter().enumerate() {
            let scope = if i == 4 { "harbor" } else { "other" };
            put(
                &mut s,
                &scoped(
                    &format!("theta iota {}id{i}", "padding ".repeat(len)),
                    scope,
                ),
            );
        }
        let query = "alpha beta gamma delta; theta iota; NimbusProto KestrelNet";
        let before = ids(&ask(&s, query));
        assert!(before.contains(&only_answer), "{before:?}");

        // An invisible note changes FTS5's average document length. Even when the
        // same-scope agent note enters the full-query pool, it only answers clause two.
        put_as(
            &mut s,
            &NewMemory {
                private: true,
                ..mem(&"oak ".repeat(120))
            },
            Principal::gemma(),
            Trust::LocalModel,
            NOW,
            None,
        );
        assert_eq!(ids(&ask(&s, query)), before);
    }

    #[test]
    fn authors_private_only_scope_is_not_redirected_while_other_agents_get_typo_rescue() {
        let mut s = Store::open_in_memory().unwrap();
        let shared = put(&mut s, &scoped("shared harbor status", "harbor"));
        let private_only = put_as(
            &mut s,
            &NewMemory {
                private: true,
                scope: Some("harobr".into()),
                ..mem("private gemma note in harobr")
            },
            Principal::gemma(),
            Trust::LocalModel,
            NOW,
            None,
        );
        let q = RecallQuery {
            scope: Some("harobr".into()),
            ..RecallQuery::new("")
        };
        // Author sees their own exact private-only scope `harobr` without fuzzy redirection.
        let gemma_hits = recall(&s, &q, &Principal::gemma(), NOW).unwrap();
        assert_eq!(ids(&gemma_hits), vec![private_only]);
        // Another agent cannot see `harobr`, so fuzzy explicit resolution lands on `harbor`.
        let claude_hits = recall(&s, &q, &Principal::claude(), NOW).unwrap();
        assert_eq!(ids(&claude_hits), vec![shared]);
    }

    #[test]
    fn newer_agent_note_caps_stale_local_model_note_in_same_scope() {
        let mut s = Store::open_in_memory().unwrap();
        let old_local = put_as(
            &mut s,
            &scoped(
                "broker returned auth denied: worker not registered with write access",
                "broker",
            ),
            Principal::gemma(),
            Trust::LocalModel,
            NOW - 4 * DAY,
            None,
        );
        let newer_agent = put_as(
            &mut s,
            &scoped(
                "broker service registered with write access over mutual TLS on port 8443, replacing the legacy socket; keys rotate quarterly",
                "broker",
            ),
            Principal::claude(),
            Trust::Agent,
            NOW,
            None,
        );
        for filler in [
            "alpha storage setup",
            "beta display profile",
            "gamma audio pipeline",
            "delta build cache",
            "epsilon fan curve",
            "zeta network bridge",
        ] {
            put(&mut s, &mem(filler));
        }
        let hits = recall(
            &s,
            &RecallQuery {
                text: "Is the broker service registered with write access or still failing with auth denied?".into(),
                scope: Some("broker".into()),
                k: 5,
                budget_tokens: 2000,
            },
            &Principal::claude(),
            NOW,
        )
        .unwrap();
        assert_eq!(hits[0].memory.id, newer_agent);
        assert!(hits.iter().any(|r| r.memory.id == old_local));
    }

    #[test]
    fn compound_question_splits_independent_clauses_boosts_preferences_and_preserves_trust_cap() {
        let mut s = Store::open_in_memory().unwrap();
        let pref = put(
            &mut s,
            &NewMemory {
                kind: Kind::Preference,
                scope: Some("tooling".into()),
                ..mem("owner prefers strict lint gates enabled before release packaging")
            },
        );
        let fact = put(
            &mut s,
            &scoped(
                "deploy pipeline keeps Debian Bookworm container image for release builds",
                "deploy",
            ),
        );
        for i in 0..8 {
            put(
                &mut s,
                &scoped(
                    &format!("deploy release lint timing audit entry {i}"),
                    "deploy",
                ),
            );
        }
        // Notice neither clause contains a back-reference pronoun (`it`/`its`/`them`), so
        // clause splitting genuinely runs on both clauses.
        let query = "What is the owner's preference on strict lint gates for release packaging, and is the deploy pipeline keeping the Debian Bookworm container image?";
        let (_, clauses) = split_clauses(query);
        assert_eq!(
            clauses.len(),
            2,
            "both clauses must be self-contained: {clauses:?}"
        );
        let hits = ask(&s, query);
        let returned = ids(&hits);
        assert!(returned.contains(&pref), "missing pref in {returned:?}");
        assert!(returned.contains(&fact), "missing fact in {returned:?}");

        // Compound merging must also preserve full-query trust caps even when clause-1 coverage
        // lifts the older local-model note to 1.0 (reproducing Astra's exact counterexample).
        let mut s2 = Store::open_in_memory().unwrap();
        let old_local = put_as(
            &mut s2,
            &scoped("alpha beta", "harbor"),
            Principal::gemma(),
            Trust::LocalModel,
            NOW - 5 * DAY,
            None,
        );
        let newer_agent = put_as(
            &mut s2,
            &scoped("alpha gamma red green", "harbor"),
            Principal::claude(),
            Trust::Agent,
            NOW,
            None,
        );
        put(&mut s2, &scoped("gamma delta", "other"));
        for i in 0..10 {
            put(&mut s2, &mem(&format!("unrelated filler entry {i}")));
        }
        let compound_hits = ask(&s2, "alpha beta; gamma delta");
        let pos_agent = compound_hits
            .iter()
            .position(|r| r.memory.id == newer_agent)
            .expect("newer agent note present");
        let pos_local = compound_hits
            .iter()
            .position(|r| r.memory.id == old_local)
            .expect("old local note present");
        assert!(
            pos_agent < pos_local,
            "newer agent note must stay ahead of capped local note: {:?}",
            ids(&compound_hits)
        );

        // Appending an unknown-name clause (abstention-override branch) must also carry
        // `full.capped_by` so the older local-model note stays behind the newer agent note.
        let abstain_compound_hits = ask(&s2, "alpha beta; gamma delta; NimbusProto KestrelNet");
        let pos_agent2 = abstain_compound_hits
            .iter()
            .position(|r| r.memory.id == newer_agent)
            .expect("newer agent note present in abstention-override merge");
        let pos_local2 = abstain_compound_hits
            .iter()
            .position(|r| r.memory.id == old_local)
            .expect("old local note present in abstention-override merge");
        assert!(
            pos_agent2 < pos_local2,
            "full-query trust cap must persist in abstention-override merge: {:?}",
            ids(&abstain_compound_hits)
        );
    }

    #[test]
    fn df_budget_exhaustion_still_retrieves_matching_later_clauses() {
        let mut s = Store::open_in_memory().unwrap();
        let target = put(&mut s, &mem("zephyr lantern checksum verified"));
        for i in 0..30 {
            put(&mut s, &mem(&format!("fillerterm{i} note body")));
        }
        // Exhaust MAX_TOTAL_DF_LOOKUPS (48) across clauses 1 and 2, then ask for `target` in clause 3.
        let c1: Vec<String> = (0..26).map(|i| format!("fillerterm{i}")).collect();
        let c2: Vec<String> = (26..52).map(|i| format!("extraterm{i}")).collect();
        let query = format!(
            "{}; {}; zephyr lantern checksum",
            c1.join(" "),
            c2.join(" ")
        );
        let hits = ask(&s, &query);
        assert!(
            ids(&hits).contains(&target),
            "exhausting DF budget in earlier clauses must not suppress exact matches in clause 3: {:?}",
            ids(&hits)
        );
    }

    #[test]
    fn oversized_multi_clause_and_many_scope_queries_stay_strictly_bounded() {
        let mut s = Store::open_in_memory().unwrap();
        let note = put(&mut s, &mem("alpha beta target configuration"));
        let spam = "alpha beta; ".repeat(200);
        let (_, clauses) = split_clauses(&spam);
        assert!(
            clauses.is_empty(),
            "oversized semicolon spam must not split"
        );
        let hits = ask(&s, &spam);
        assert_eq!(ids(&hits), vec![note]);

        // 64 populated scopes named in one query stay bounded to MAX_SCOPE_SUPPLEMENTS scopes.
        let mut q_scopes = Vec::new();
        for i in 0..64 {
            let sc = format!("proj{i:02}");
            put(&mut s, &scoped(&format!("status note for {i}"), &sc));
            q_scopes.push(sc);
        }
        let many = ask(&s, &q_scopes.join(" "));
        assert_eq!(many.len(), MAX_SCOPE_SUPPLEMENTS);
    }

    #[test]
    fn df_zero_scope_typo_and_synonym_rescue_only_fire_on_unknown_terms() {
        let mut s = Store::open_in_memory().unwrap();
        let reqall_note = put(
            &mut s,
            &scoped("nightly snapshot verification passes", "reqall"),
        );
        let harbor_note = put(&mut s, &scoped("fresh snapshot", "harbor"));
        for i in 0..5 {
            put(
                &mut s,
                &scoped(&format!("see harbor reference {i}"), &format!("other-{i}")),
            );
        }
        let phone_note = put(&mut s, &mem("phone audio profile tuned with eq"));
        let sys_note = put(&mut s, &mem("system clock stays monotonic"));
        let systemd_note = put(&mut s, &scoped("user timer runs daily", "systemd"));

        // `reqal` has df = 0 -> uniquely rescues to populated scope `reqall`.
        let typo_hits = ask(&s, "reqal snapshot verification");
        assert_eq!(typo_hits[0].memory.id, reqall_note);

        // Typo-only scope query `harobr` must surface `harbor`'s own note ahead of five equally
        // recent incidental mentions of `harbor` in other scopes.
        let typo_only = ask(&s, "harobr");
        assert_eq!(
            typo_only[0].memory.id,
            harbor_note,
            "harbor's own note must outrank incidental mentions: {:?}",
            ids(&typo_only)
        );

        // `handset` has df = 0 -> rescues to `phone`.
        let syn_hits = ask(&s, "handset audio profile");
        assert_eq!(syn_hits[0].memory.id, phone_note);

        // `system` has df > 0 -> must NOT mutate into `systemd`.
        let known_hits = ask(&s, "system clock");
        assert_eq!(known_hits[0].memory.id, sys_note);
        assert!(!ids(&known_hits).contains(&systemd_note));
    }
}
