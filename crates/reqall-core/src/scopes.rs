//! Scopes and the aliases an agent gives them. An alias is another name or a topic phrase
//! ("ryzen" for gamebox, "load balancing" for balancer). Matching is exact, on word boundaries,
//! ignoring case. A local model never writes one.

use std::collections::{HashMap, HashSet};

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::store::append_log;
use crate::validate::{has_invisible_control, has_secret};
use crate::{Author, Denied, Error, OpError, Rejection, Result, Store, Trust};

/// An alias is stored and compared at least this long, once normalised.
pub const MIN_ALIAS_CHARS: usize = 3;
/// An alias is stored and compared at most this long, once normalised.
pub const MAX_ALIAS_CHARS: usize = 64;

/// One scope and the aliases that point at it. `kind` is unused in this build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeInfo {
    pub name: String,
    pub kind: Option<String>,
    pub aliases: Vec<String>,
}

/// A scope named in a text: `word` is what stood there, as written; `at` its character offset
/// in the text once every run of whitespace has been read as one space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeMatch {
    pub scope: String,
    pub word: String,
    pub at: usize,
    pub alias: bool,
}

/// Lower case, trimmed, every run of whitespace one space: how an alias is stored and compared.
pub fn normalise_alias(raw: &str) -> String {
    collapse_ws(raw).to_lowercase()
}

/// The scope `name` stands for: `name` itself when a scope has exactly that name; else the
/// scope its alias (compared as [`normalise_alias`] leaves it) points at; else `name` unchanged.
pub fn resolve_scope(store: &Store, name: &str) -> Result<String> {
    resolve_on(store.conn(), name)
}

/// Every scope whose name or alias stands in `text` as whole words, ignoring case.
///
/// The text is read with every run of whitespace as one space. A name matches where it stands,
/// with no letter, digit or `_` on either side (`-`, `.`, `/` and the ends of the text are
/// boundaries). Matches are ordered by where they start, the longer first among those that
/// start together; one that sits inside one already kept is dropped, and each scope is named
/// once, at its first match that remains.
pub fn match_scopes(store: &Store, text: &str) -> Result<Vec<ScopeMatch>> {
    Ok(ScopeMatcher::load(store)?.find(text))
}

/// Per-scope live note counts used to distinguish populated scopes from empty/local-only ones.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScopeStats {
    pub live_notes: u32,
    pub agent_notes: u32,
    pub handoffs: u32,
}

/// High-frequency everyday English words that frequently appear as incidental prose in
/// session-opening messages. When a scope shares one of these names (and was not matched
/// through an explicit alias), more specific scopes and the session's working-directory
/// project take precedence over it in automatic brief selection. Sorted for binary search.
const COMMON_SCOPE_WORDS: &[&str] = &[
    "agent", "agents", "app", "apps", "audio", "backup", "backups", "bar", "base", "bench",
    "board", "box", "branch", "bridge", "browser", "build", "builds", "cache", "card", "chat",
    "check", "client", "clip", "clips", "clock", "code", "color", "config", "core", "data",
    "debug", "design", "desktop", "diff", "disk", "display", "dock", "docs", "drive", "driver",
    "edit", "editor", "fan", "fans", "feed", "feeds", "file", "files", "fix", "fleet", "folder",
    "font", "fonts", "fork", "game", "games", "guard", "hardware", "home", "host", "image",
    "images", "index", "kernel", "key", "keys", "lab", "link", "links", "linux", "list", "local",
    "lock", "log", "logs", "mail", "main", "media", "memory", "menu", "merge", "mobile", "model",
    "models", "mount", "music", "net", "network", "node", "note", "notes", "panel", "patch",
    "path", "phone", "pipe", "plan", "plans", "player", "pool", "port", "power", "project",
    "prompt", "prompts", "proxy", "python", "query", "queue", "radio", "read", "recall", "relay",
    "repo", "review", "route", "run", "rust", "screen", "script", "scripts", "search", "server",
    "session", "setup", "shell", "skill", "skills", "socket", "sound", "start", "stop", "store",
    "stream", "style", "sync", "system", "tab", "tabs", "temp", "terminal", "test", "tests",
    "theme", "themes", "thread", "tool", "tools", "track", "tunnel", "turn", "turns", "tv",
    "update", "video", "voice", "watch", "web", "window", "work", "worker", "write",
];

/// Whether `scope` is a common everyday English word (case-insensitive).
pub fn is_common_word(scope: &str) -> bool {
    let lower = scope.trim().to_ascii_lowercase();
    COMMON_SCOPE_WORDS.binary_search(&lower.as_str()).is_ok()
}

/// The scopes and aliases read once, to match many texts as [`match_scopes`] does.
pub struct ScopeMatcher {
    candidates: Vec<Candidate>,
    nodes: Vec<TrieNode>,
    /// Direct O(1) root lookup for ASCII folded bytes (`0` means no edge).
    root_ascii: [u32; 128],
    /// Exact scope names for O(1) [`resolve`](Self::resolve).
    exact_scopes: HashSet<String>,
    /// Normalised alias -> canonical scope name for O(1) [`resolve`](Self::resolve).
    alias_to_scope: HashMap<String, String>,
    /// Folded needle strings grouped by canonical scope for fast pre-filtering in [`names`](Self::names).
    scope_needles: HashMap<String, Vec<String>>,
    /// Live note/handoff counts per canonical scope.
    scope_stats: HashMap<String, ScopeStats>,
}

#[derive(Default)]
struct TrieNode {
    edges: Vec<(char, u32)>,
    hits: Vec<u32>,
}

impl ScopeMatcher {
    /// Reads every scope name and alias now; later changes are not seen.
    pub fn load(store: &Store) -> Result<Self> {
        let raw = candidates(store.conn())?;
        let mut candidates_kept = Vec::with_capacity(raw.len());
        let mut nodes = vec![TrieNode::default()];
        let mut root_ascii = [0u32; 128];
        let mut exact_scopes = HashSet::new();
        let mut alias_to_scope = HashMap::new();
        let mut scope_needles: HashMap<String, Vec<String>> = HashMap::new();

        for candidate in raw {
            if candidate.alias {
                alias_to_scope.insert(candidate.needle.clone(), candidate.scope.clone());
            } else {
                exact_scopes.insert(candidate.scope.clone());
            }
            let folded: Vec<char> = candidate
                .needle
                .chars()
                .flat_map(char::to_lowercase)
                .collect();
            if folded.is_empty() {
                continue;
            }
            let folded_text: String = folded.iter().collect();
            scope_needles
                .entry(candidate.scope.clone())
                .or_default()
                .push(folded_text);
            let cand_idx = u32::try_from(candidates_kept.len()).expect("scope count fits u32");
            candidates_kept.push(candidate);

            let mut node_idx = 0usize;
            for (depth, &ch) in folded.iter().enumerate() {
                let next = if depth == 0 && (ch as u32) < 128 {
                    let slot = &mut root_ascii[ch as usize];
                    if *slot != 0 {
                        *slot as usize
                    } else {
                        let created = u32::try_from(nodes.len()).expect("trie size fits u32");
                        nodes.push(TrieNode::default());
                        *slot = created;
                        created as usize
                    }
                } else {
                    match nodes[node_idx].edges.binary_search_by_key(&ch, |&(c, _)| c) {
                        Ok(pos) => nodes[node_idx].edges[pos].1 as usize,
                        Err(pos) => {
                            let created = u32::try_from(nodes.len()).expect("trie size fits u32");
                            nodes.push(TrieNode::default());
                            nodes[node_idx].edges.insert(pos, (ch, created));
                            created as usize
                        }
                    }
                };
                node_idx = next;
            }
            nodes[node_idx].hits.push(cand_idx);
        }

        let scope_stats = load_scope_stats(store.conn())?;

        Ok(Self {
            candidates: candidates_kept,
            nodes,
            root_ascii,
            exact_scopes,
            alias_to_scope,
            scope_needles,
            scope_stats,
        })
    }

    /// Live note and handoff counts for `scope`.
    pub fn stats(&self, scope: &str) -> ScopeStats {
        self.scope_stats.get(scope).copied().unwrap_or_default()
    }

    /// Resolves an explicit scope name passed by a caller (e.g. `brief(scope)` or
    /// `recall(scope)`). Exact scope names and registered aliases always win first. When the
    /// asked name is completely unknown, falls back to a unique populated scope (with at least
    /// one live agent/owner note) matching after removing hyphens/underscores (e.g. `t3code` ->
    /// `t3-code`), or within Damerau-Levenshtein edit distance 1 for names of at least 5
    /// characters (e.g. `recall` -> `reqall`). Ambiguous matches are never guessed.
    pub fn resolve_explicit(&self, name: &str) -> String {
        let resolved = self.resolve(name);
        if self.exact_scopes.contains(&resolved) {
            return resolved;
        }
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return resolved;
        }
        self.resolve_fuzzy_populated(trimmed).unwrap_or(resolved)
    }

    /// If `token` (>= 5 characters, not already a known scope or alias) uniquely matches one
    /// populated scope (`agent_notes > 0`) after separator folding or at Damerau-Levenshtein
    /// edit distance 1, returns that canonical scope name. Used for rescuing `df = 0` query
    /// typos without ever perturbing known words.
    pub fn resolve_typo_scope(&self, token: &str) -> Option<String> {
        let trimmed = token.trim();
        if trimmed.chars().count() < 5 {
            return None;
        }
        let resolved = self.resolve(trimmed);
        if self.exact_scopes.contains(&resolved) {
            return None;
        }
        self.resolve_fuzzy_populated(trimmed)
    }

    fn resolve_fuzzy_populated(&self, trimmed: &str) -> Option<String> {
        let populated = || {
            self.exact_scopes
                .iter()
                .filter(|s| self.stats(s).agent_notes > 0)
        };
        // 1. Separator-folded exact match (`foo_bar` / `foobar` -> `foo-bar`).
        let folded = strip_separators(trimmed);
        if folded.len() >= 3 {
            let mut found: Option<&String> = None;
            let mut ambiguous = false;
            for scope in populated() {
                if strip_separators(scope) == folded {
                    if found.is_some() {
                        ambiguous = true;
                        break;
                    }
                    found = Some(scope);
                }
            }
            if ambiguous {
                return None;
            }
            if let Some(scope) = found {
                return Some(scope.clone());
            }
        }
        // 2. Unique Damerau-Levenshtein distance-1 match for longer names (>= 5 chars).
        let asked_chars: Vec<char> = trimmed.to_lowercase().chars().collect();
        if asked_chars.len() >= 5 {
            let mut found: Option<&String> = None;
            let mut ambiguous = false;
            for scope in populated() {
                let sc_chars: Vec<char> = scope.to_lowercase().chars().collect();
                if sc_chars.len() >= 5 && is_edit_distance_one(&asked_chars, &sc_chars) {
                    if found.is_some() {
                        ambiguous = true;
                        break;
                    }
                    found = Some(scope);
                }
            }
            if ambiguous {
                return None;
            }
            if let Some(scope) = found {
                return Some(scope.clone());
            }
        }
        None
    }

    /// Resolves `name` as [`resolve_scope`] does, without querying SQLite.
    pub fn resolve(&self, name: &str) -> String {
        if self.exact_scopes.contains(name) {
            return name.to_owned();
        }
        let alias = normalise_alias(name);
        if !alias.is_empty()
            && let Some(scope) = self.alias_to_scope.get(&alias)
        {
            return scope.clone();
        }
        name.to_owned()
    }

    /// Whether there is a note under exactly this scope.
    pub fn knows(&self, scope: &str) -> bool {
        self.exact_scopes.contains(scope)
    }

    #[inline]
    fn step_root(&self, ch: char) -> Option<usize> {
        let code = ch as u32;
        if code < 128 {
            let idx = self.root_ascii[code as usize];
            (idx != 0).then_some(idx as usize)
        } else {
            self.step(0, ch)
        }
    }

    #[inline]
    fn step(&self, node: usize, ch: char) -> Option<usize> {
        let edges = &self.nodes[node].edges;
        if edges.len() <= 8 {
            edges
                .iter()
                .find(|&&(c, _)| c == ch)
                .map(|&(_, next)| next as usize)
        } else {
            edges
                .binary_search_by_key(&ch, |&(c, _)| c)
                .ok()
                .map(|pos| edges[pos].1 as usize)
        }
    }

    /// [`match_scopes`] on `text`.
    pub fn find(&self, text: &str) -> Vec<ScopeMatch> {
        if self.candidates.is_empty() {
            return Vec::new();
        }
        let (collapsed, folded, map) = collapse_and_fold(text);
        if collapsed.is_empty() {
            return Vec::new();
        }
        self.find_folded(&collapsed, &folded, &map)
    }

    fn find_folded(&self, collapsed: &[char], folded: &[char], map: &[usize]) -> Vec<ScopeMatch> {
        let mut hits = Vec::new();
        for at in 0..folded.len() {
            if at > 0 && map[at] == map[at - 1] {
                continue;
            }
            let start = map[at];
            if start > 0 && is_word(collapsed[start - 1]) {
                continue;
            }
            let Some(mut node) = self.step_root(folded[at]) else {
                continue;
            };
            let mut end_at = at + 1;
            loop {
                if !self.nodes[node].hits.is_empty()
                    && let Some((span_start, span_end)) =
                        original_span(map, collapsed.len(), at, end_at - at)
                    && word_bounded(collapsed, span_start, span_end)
                {
                    let word: String = collapsed[span_start..span_end].iter().collect();
                    let len = span_end - span_start;
                    for &ci in &self.nodes[node].hits {
                        let candidate = &self.candidates[ci as usize];
                        hits.push(Hit {
                            scope: candidate.scope.clone(),
                            word: word.clone(),
                            at: span_start,
                            alias: candidate.alias,
                            len,
                        });
                    }
                }
                if end_at == folded.len() {
                    break;
                }
                let Some(next) = self.step(node, folded[end_at]) else {
                    break;
                };
                node = next;
                end_at += 1;
            }
        }
        hits.sort_by(|a, b| a.at.cmp(&b.at).then(b.len.cmp(&a.len)));
        let mut kept: Vec<ScopeMatch> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        // How far the names before it reach, a repeat of a scope already kept included: none of
        // them starts after this one, so one that ends by there stands inside a longer name.
        let mut covered = 0;
        for hit in hits {
            let end = hit.at + hit.len;
            if end <= covered {
                continue;
            }
            covered = end;
            if !seen.insert(hit.scope.clone()) {
                continue;
            }
            kept.push(ScopeMatch {
                scope: hit.scope,
                word: hit.word,
                at: hit.at,
                alias: hit.alias,
            });
        }
        kept
    }

    /// Whether [`find`](Self::find) names `scope` in `text`. A text holding none of the
    /// scope's own names, even inside other words, is answered without the full match.
    pub fn names(&self, text: &str, scope: &str) -> bool {
        let Some(needles) = self.scope_needles.get(scope) else {
            return false;
        };
        let (collapsed, folded, map) = collapse_and_fold(text);
        if collapsed.is_empty() {
            return false;
        }
        let folded_str: String = folded.iter().collect();
        if !needles.iter().any(|n| folded_str.contains(n.as_str())) {
            return false;
        }
        self.find_folded(&collapsed, &folded, &map)
            .iter()
            .any(|hit| hit.scope == scope)
    }
}

/// Points `alias` at `scope`. `scope` is resolved first, so an alias of an alias lands on the
/// scope. Setting an alias the scope already has changes nothing and succeeds.
pub fn alias_set(
    store: &mut Store,
    alias: &str,
    scope: &str,
    by: &Author,
    now: i64,
) -> Result<(), OpError> {
    if by.principal.trust() < Trust::Agent {
        return Err(OpError::Forbidden(Denied::AliasNotAgent));
    }
    let stored = normalise_alias(alias);
    if let Some(why) = alias_problem(alias, &stored) {
        return Err(OpError::Rejected(Rejection::BadAlias(why)));
    }
    let tx = store.conn_mut().transaction().map_err(Error::from)?;
    if is_scope_name(&tx, &stored)? {
        return Err(OpError::Rejected(Rejection::BadAlias(
            "it is a scope's own name",
        )));
    }
    let scope = resolve_on(&tx, scope)?;
    let listed: Option<i64> = tx
        .query_row("SELECT 1 FROM scopes WHERE name = ?1", [&scope], |r| {
            r.get(0)
        })
        .optional()
        .map_err(Error::from)?;
    if listed.is_none() {
        return Err(OpError::Rejected(Rejection::BadAlias(
            "there is no scope of that name: save a note under it first",
        )));
    }
    let existing: Option<String> = tx
        .query_row(
            "SELECT scope FROM aliases WHERE alias = ?1",
            [&stored],
            |r| r.get(0),
        )
        .optional()
        .map_err(Error::from)?;
    match existing {
        Some(current) if current == scope => return Ok(()),
        Some(_) => return Err(OpError::Forbidden(Denied::AliasTaken)),
        None => {}
    }
    tx.execute(
        "INSERT INTO aliases (alias, scope, principal, created) VALUES (?1, ?2, ?3, ?4)",
        params![stored, scope, by.principal, now],
    )
    .map_err(Error::from)?;
    append_log(
        &tx,
        now,
        &by.principal,
        "alias",
        &serde_json::json!({ "alias": stored, "scope": scope, "by": by }),
    )?;
    tx.commit().map_err(Error::from)?;
    Ok(())
}

/// Removes `alias`. A writer below [`Trust::Agent`] is refused, the same as [`alias_set`].
pub fn alias_drop(store: &mut Store, alias: &str, by: &Author, now: i64) -> Result<(), OpError> {
    if by.principal.trust() < Trust::Agent {
        return Err(OpError::Forbidden(Denied::AliasNotAgent));
    }
    let stored = normalise_alias(alias);
    let tx = store.conn_mut().transaction().map_err(Error::from)?;
    let scope: Option<String> = tx
        .query_row(
            "SELECT scope FROM aliases WHERE alias = ?1",
            [&stored],
            |r| r.get(0),
        )
        .optional()
        .map_err(Error::from)?;
    let Some(scope) = scope else {
        return Err(OpError::Rejected(Rejection::BadAlias(
            "there is no such alias",
        )));
    };
    tx.execute("DELETE FROM aliases WHERE alias = ?1", [&stored])
        .map_err(Error::from)?;
    append_log(
        &tx,
        now,
        &by.principal,
        "unalias",
        &serde_json::json!({ "alias": stored, "scope": scope, "by": by }),
    )?;
    tx.commit().map_err(Error::from)?;
    Ok(())
}

/// Every scope with its aliases, by name; aliases sorted.
pub fn scopes(store: &Store) -> Result<Vec<ScopeInfo>> {
    let mut stmt = store.conn().prepare(
        "SELECT s.name, s.kind, a.alias \
         FROM scopes s LEFT JOIN aliases a ON a.scope = s.name \
         ORDER BY s.name, a.alias",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, Option<String>>(2)?,
        ))
    })?;
    let mut out: Vec<ScopeInfo> = Vec::new();
    for row in rows {
        let (name, kind, alias) = row?;
        if out.last().is_some_and(|s| s.name == name) {
            if let Some(alias) = alias {
                out.last_mut().unwrap().aliases.push(alias);
            }
        } else {
            out.push(ScopeInfo {
                name,
                kind,
                aliases: alias.into_iter().collect(),
            });
        }
    }
    Ok(out)
}

struct Candidate {
    scope: String,
    needle: String,
    alias: bool,
}

struct Hit {
    scope: String,
    word: String,
    at: usize,
    alias: bool,
    len: usize,
}

/// Trimmed, with every run of whitespace read as one space. Letter case stays.
fn collapse_ws(raw: &str) -> String {
    let mut out = String::new();
    let mut spaced = false;
    for c in raw.chars() {
        if c.is_whitespace() {
            spaced = true;
        } else {
            if spaced && !out.is_empty() {
                out.push(' ');
            }
            spaced = false;
            out.push(c);
        }
    }
    out
}

/// Collapses whitespace and folds to lowercase in one pass, recording the source index of each
/// folded character in `collapsed`.
fn collapse_and_fold(raw: &str) -> (Vec<char>, Vec<char>, Vec<usize>) {
    let cap = raw.len();
    let mut collapsed = Vec::with_capacity(cap);
    let mut folded = Vec::with_capacity(cap);
    let mut map = Vec::with_capacity(cap);
    let mut spaced = false;
    for c in raw.chars() {
        if c.is_whitespace() {
            spaced = true;
        } else {
            if spaced && !collapsed.is_empty() {
                let idx = collapsed.len();
                collapsed.push(' ');
                folded.push(' ');
                map.push(idx);
            }
            spaced = false;
            let idx = collapsed.len();
            collapsed.push(c);
            if c.is_ascii() {
                folded.push(c.to_ascii_lowercase());
                map.push(idx);
            } else {
                for lower in c.to_lowercase() {
                    folded.push(lower);
                    map.push(idx);
                }
            }
        }
    }
    (collapsed, folded, map)
}

/// The original span a match at `at` in the folded text covers, or none when it starts or ends
/// in the middle of a character that folded into more than one.
fn original_span(map: &[usize], orig_len: usize, at: usize, nlen: usize) -> Option<(usize, usize)> {
    if at > 0 && map[at] == map[at - 1] {
        return None;
    }
    let end_at = at + nlen;
    if end_at < map.len() && map[end_at] == map[end_at - 1] {
        return None;
    }
    let start = map[at];
    let end = if end_at == map.len() {
        orig_len
    } else {
        map[end_at]
    };
    Some((start, end))
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn word_bounded(chars: &[char], start: usize, end: usize) -> bool {
    (start == 0 || !is_word(chars[start - 1])) && (end == chars.len() || !is_word(chars[end]))
}

/// Live, non-replaced note counts per scope (shared notes only so private notes never leak
/// into scope selection).
fn load_scope_stats(conn: &Connection) -> Result<HashMap<String, ScopeStats>> {
    let mut stmt = conn.prepare(
        "SELECT scope, \
                count(*), \
                sum(CASE WHEN trust IN ('agent', 'owner') THEN 1 ELSE 0 END), \
                sum(CASE WHEN kind = 'handoff' AND trust IN ('agent', 'owner') THEN 1 ELSE 0 END) \
         FROM memories \
         WHERE deleted = 0 AND private = 0 AND scope IS NOT NULL \
           AND NOT EXISTS (SELECT 1 FROM memories newer \
                           WHERE newer.supersedes = memories.id AND newer.deleted = 0) \
         GROUP BY scope",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            ScopeStats {
                live_notes: r.get::<_, i64>(1)?.max(0) as u32,
                agent_notes: r.get::<_, i64>(2)?.max(0) as u32,
                handoffs: r.get::<_, i64>(3)?.max(0) as u32,
            },
        ))
    })?;
    let mut out = HashMap::new();
    for row in rows {
        let (name, stats) = row?;
        out.insert(name, stats);
    }
    Ok(out)
}

fn strip_separators(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Whether `a` and `b` are within Damerau-Levenshtein distance 1 (single substitution,
/// insertion, deletion, or adjacent transposition), assuming `a != b`.
fn is_edit_distance_one(a: &[char], b: &[char]) -> bool {
    if a == b {
        return false;
    }
    let (la, lb) = (a.len(), b.len());
    if la.abs_diff(lb) > 1 {
        return false;
    }
    if la == lb {
        let diffs: Vec<usize> = (0..la).filter(|&i| a[i] != b[i]).collect();
        match diffs.as_slice() {
            [_] => true,
            [i, j] if *j == *i + 1 => a[*i] == b[*j] && a[*j] == b[*i],
            _ => false,
        }
    } else {
        let (short, long) = if la < lb { (a, b) } else { (b, a) };
        let (mut i, mut j) = (0, 0);
        let mut skipped = false;
        while i < short.len() && j < long.len() {
            if short[i] == long[j] {
                i += 1;
                j += 1;
            } else if skipped {
                return false;
            } else {
                skipped = true;
                j += 1;
            }
        }
        true
    }
}

fn candidates(conn: &Connection) -> Result<Vec<Candidate>> {
    let names: Vec<String> = {
        let mut stmt = conn.prepare("SELECT name FROM scopes")?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    let aliases: Vec<(String, String)> = {
        let mut stmt = conn.prepare("SELECT alias, scope FROM aliases")?;
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };
    let mut out = Vec::with_capacity(names.len() + aliases.len());
    for name in names {
        if !name.is_empty() {
            out.push(Candidate {
                needle: name.clone(),
                scope: name,
                alias: false,
            });
        }
    }
    for (alias, scope) in aliases {
        if !alias.is_empty() {
            out.push(Candidate {
                needle: alias,
                scope,
                alias: true,
            });
        }
    }
    Ok(out)
}

fn resolve_on(conn: &Connection, name: &str) -> Result<String> {
    let exact: Option<String> = conn
        .query_row("SELECT name FROM scopes WHERE name = ?1", [name], |r| {
            r.get(0)
        })
        .optional()?;
    if let Some(name) = exact {
        return Ok(name);
    }
    let alias = normalise_alias(name);
    if !alias.is_empty() {
        let found: Option<String> = conn
            .query_row(
                "SELECT scope FROM aliases WHERE alias = ?1",
                [&alias],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(scope) = found {
            return Ok(scope);
        }
    }
    Ok(name.to_owned())
}

/// Why `stored` (and the raw text it came from) cannot be an alias, if it cannot.
fn alias_problem(raw: &str, stored: &str) -> Option<&'static str> {
    let n = stored.chars().count();
    if n < MIN_ALIAS_CHARS {
        return Some("it is shorter than 3 characters");
    }
    if n > MAX_ALIAS_CHARS {
        return Some("it is longer than 64 characters");
    }
    if hides(raw) || hides(stored) {
        return Some("it holds a hidden character");
    }
    if raw.contains('`') || stored.contains('`') {
        return Some("it holds a backtick");
    }
    if has_bracket(raw) || has_bracket(stored) {
        return Some("it holds a bracket");
    }
    if has_secret(raw) || has_secret(stored) {
        return Some("it looks like a secret");
    }
    None
}

fn hides(s: &str) -> bool {
    has_invisible_control(s) || s.chars().any(|c| c.is_control() && !c.is_whitespace())
}

fn has_bracket(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, '[' | ']' | '(' | ')' | '{' | '}'))
}

fn is_scope_name(conn: &Connection, alias: &str) -> Result<bool, OpError> {
    let mut stmt = conn
        .prepare("SELECT name FROM scopes")
        .map_err(Error::from)?;
    let names = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(Error::from)?;
    for name in names {
        let name = name.map_err(Error::from)?;
        if normalise_alias(&name) == alias {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Author, Denied, Kind, NewMemory, OpError, Principal, Rejection, Store, Trust};

    const NOW: i64 = 1_796_000_000;
    fn agent() -> Author {
        Author {
            principal: Principal::claude(),
            machine: "rack".into(),
            session: None,
        }
    }
    /// A store with one agent note under each scope.
    fn store_with(scopes: &[&str]) -> Store {
        let mut s = Store::open_in_memory().unwrap();
        for scope in scopes {
            let m = NewMemory {
                text: format!("a note filed under {scope}"),
                kind: Kind::Fact,
                tags: vec![],
                scope: Some((*scope).into()),
                source: "conversation".into(),
                supersedes: None,
                private: false,
            };
            s.insert(&m, &agent(), Trust::Agent, None, NOW).unwrap();
        }
        s
    }
    fn found(s: &Store, text: &str) -> Vec<(String, String)> {
        match_scopes(s, text)
            .unwrap()
            .into_iter()
            .map(|m| (m.scope, m.word))
            .collect()
    }
    fn pair(scope: &str, word: &str) -> (String, String) {
        (scope.into(), word.into())
    }

    /// Each mention was compared with every one before it, while the hive kept everybody waiting.
    #[test]
    fn a_long_text_that_names_a_scope_all_over_is_read_at_once() {
        let matcher = ScopeMatcher::load(&store_with(&["alpha"])).unwrap();
        let text = "alpha ".repeat(100_000);
        let started = std::time::Instant::now();
        assert_eq!(matcher.find(&text).len(), 1);
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
    }

    #[test]
    fn a_scope_name_matches_as_whole_words_ignoring_case() {
        let s = store_with(&["reqall", "reqall-view", "gamebox", "balancer"]);
        assert_eq!(
            found(&s, "is Reqall slow today"),
            vec![pair("reqall", "Reqall")]
        );
        assert_eq!(
            found(&s, "fix the reqall-view graph"),
            vec![pair("reqall-view", "reqall-view")]
        );
        assert_eq!(found(&s, "unreqallable, reqalls and reqall_core"), vec![]);
        assert_eq!(
            found(&s, "see /home/kim/Work/gamebox/notes.md"),
            vec![pair("gamebox", "gamebox")]
        );
        assert_eq!(
            found(&s, "balancer.service on gamebox, then balancer again"),
            vec![pair("balancer", "balancer"), pair("gamebox", "gamebox")]
        );
        assert_eq!(found(&s, ""), vec![]);
    }

    #[test]
    fn a_scope_inside_a_repeated_longer_one_is_not_named() {
        let s = store_with(&["reqall", "reqall-view"]);
        assert_eq!(
            found(&s, "reqall-view is slow, so profile reqall-view"),
            vec![pair("reqall-view", "reqall-view")]
        );
        assert_eq!(
            found(&s, "reqall-view, then reqall-view, then reqall"),
            vec![pair("reqall-view", "reqall-view"), pair("reqall", "reqall")]
        );
    }

    #[test]
    fn a_loaded_matcher_names_a_scope_as_match_scopes_does() {
        let mut s = store_with(&["reqall", "reqall-view", "gamebox"]);
        alias_set(&mut s, "the hive", "reqall", &agent(), NOW).unwrap();
        let m = ScopeMatcher::load(&s).unwrap();
        for text in [
            "fix the reqall-view graph",
            "The   Hive forgot it",
            "unreqallable gameboxes",
            "GAMEBOX and reqall",
            "",
        ] {
            let want: Vec<_> = found(&s, text);
            let got: Vec<_> = m
                .find(text)
                .into_iter()
                .map(|h| (h.scope, h.word))
                .collect();
            assert_eq!(got, want, "{text}");
            for scope in ["reqall", "reqall-view", "gamebox"] {
                assert_eq!(
                    m.names(text, scope),
                    want.iter().any(|(sc, _)| sc == scope),
                    "{scope} in {text:?}"
                );
            }
        }
        // reqall stands inside reqall-view, which keeps it: names() must say no.
        assert!(!m.names("fix the reqall-view graph", "reqall"));
    }

    #[test]
    fn an_alias_may_be_a_phrase_and_resolves_to_its_scope() {
        let mut s = store_with(&["reqall", "gamebox", "balancer"]);
        alias_set(&mut s, "Load  Balancing", "balancer", &agent(), NOW).unwrap();
        alias_set(&mut s, "ryzen", "gamebox", &agent(), NOW).unwrap();
        alias_set(&mut s, "glasshouse", "ryzen", &agent(), NOW).unwrap(); // through an alias: lands on gamebox
        alias_set(&mut s, "the hive", "reqall", &agent(), NOW).unwrap();
        assert_eq!(
            found(&s, "is Load\n  balancing working"),
            vec![pair("balancer", "Load balancing")]
        );
        assert_eq!(
            found(&s, "The Hive forgot it"),
            vec![pair("reqall", "The Hive")]
        );
        assert!(match_scopes(&s, "ssh ryzen").unwrap()[0].alias);
        assert_eq!(resolve_scope(&s, "Ryzen").unwrap(), "gamebox");
        assert_eq!(resolve_scope(&s, "gamebox").unwrap(), "gamebox");
        assert_eq!(resolve_scope(&s, "nothing-known").unwrap(), "nothing-known");
        let all = scopes(&s).unwrap();
        assert_eq!(
            all.iter().find(|i| i.name == "gamebox").unwrap().aliases,
            ["glasshouse", "ryzen"]
        );
    }

    #[test]
    fn a_local_model_writes_no_alias_and_bad_ones_are_refused() {
        let mut s = store_with(&["reqall", "gamebox", "balancer"]);
        let gemma = Author {
            principal: Principal::gemma(),
            ..agent()
        };
        assert_eq!(
            alias_set(&mut s, "ryzen", "gamebox", &gemma, NOW),
            Err(OpError::Forbidden(Denied::AliasNotAgent))
        );
        for (alias, scope) in [
            ("ab", "gamebox"),
            ("REQALL", "gamebox"),
            ("ryzen", "no-such-scope"),
            ("a`b`c", "gamebox"),
        ] {
            assert!(
                matches!(
                    alias_set(&mut s, alias, scope, &agent(), NOW),
                    Err(OpError::Rejected(Rejection::BadAlias(_)))
                ),
                "{alias} -> {scope}"
            );
        }
        assert_eq!(alias_set(&mut s, "ryzen", "gamebox", &agent(), NOW), Ok(()));
        assert_eq!(
            alias_set(&mut s, "RYZEN", "gamebox", &agent(), NOW),
            Ok(()),
            "the same alias again is not an error"
        );
        assert_eq!(
            alias_set(&mut s, "ryzen", "balancer", &agent(), NOW),
            Err(OpError::Forbidden(Denied::AliasTaken))
        );
        assert_eq!(alias_drop(&mut s, " Ryzen ", &agent(), NOW), Ok(()));
        assert_eq!(resolve_scope(&s, "ryzen").unwrap(), "ryzen");
        let ops: Vec<String> = s
            .log()
            .unwrap()
            .into_iter()
            .map(|e| e.op)
            .filter(|op| op.contains("alias"))
            .collect();
        assert_eq!(ops, ["alias", "unalias"]);
    }

    #[test]
    fn matcher_resolves_in_memory_and_handles_unicode_and_overlapping_needles() {
        let mut s = store_with(&["gamebox", "reqall", "reqall-view"]);
        alias_set(&mut s, "the hive", "reqall", &agent(), NOW).unwrap();
        alias_set(&mut s, "the hive daemon", "reqall", &agent(), NOW).unwrap();
        alias_set(&mut s, "café", "gamebox", &agent(), NOW).unwrap();

        let m = ScopeMatcher::load(&s).unwrap();
        assert_eq!(m.resolve(" The  HIVE "), "reqall");
        assert_eq!(m.resolve("reqall-view"), "reqall-view");
        assert_eq!(m.resolve("unknown-scope"), "unknown-scope");
        assert_eq!(m.resolve("  "), resolve_scope(&s, "  ").unwrap());

        // Longest needle wins on overlap (`reqall-view` beats `reqall`, `the hive daemon` beats `the hive`),
        // and multi-char lowercase expansion (`İ` -> `i` + combining dot) keeps byte spans aligned.
        let sample = "İndex checking the hive daemon and reqall-view at CAFÉ";
        let hits = m.find(sample);
        let pairs: Vec<(&str, &str)> = hits
            .iter()
            .map(|h| (h.scope.as_str(), h.word.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("reqall", "the hive daemon"),
                ("reqall-view", "reqall-view"),
                ("gamebox", "CAFÉ"),
            ]
        );
        // `names` reports each matched scope accurately.
        assert!(m.names(sample, "reqall"));
        assert!(m.names(sample, "reqall-view"));
        assert!(m.names(sample, "gamebox"));
        assert!(!m.names(sample, "unknown"));
    }

    #[test]
    fn explicit_scope_resolves_unique_separator_or_typo_without_blurring_real_scopes() {
        let s = store_with(&[
            "reqall",
            "t3-code",
            "flint",
            "splint",
            "plaque",
            "claque",
            "north-star",
            "north__star",
        ]);
        let m = ScopeMatcher::load(&s).unwrap();
        // Exact populated scopes never blur into each other.
        assert_eq!(m.resolve_explicit("flint"), "flint");
        assert_eq!(m.resolve_explicit("splint"), "splint");
        assert_eq!(m.resolve_explicit("plaque"), "plaque");
        assert_eq!(m.resolve_explicit("claque"), "claque");
        // Unique distance-1 typo and separator-folded spelling resolve cleanly.
        assert_eq!(m.resolve_explicit("recall"), "reqall");
        assert_eq!(m.resolve_explicit("t3code"), "t3-code");
        assert_eq!(m.resolve_explicit("t3_code"), "t3-code");
        // Ambiguous separator folding must return unresolved rather than falling through to edit distance.
        assert_eq!(m.resolve_explicit("northstar"), "northstar");
        // Ambiguous distance-1 (matches both plaque and claque) stays unchanged.
        assert_eq!(m.resolve_explicit("blaque"), "blaque");
        // Completely unrelated scope stays unchanged.
        assert_eq!(m.resolve_explicit("harbor"), "harbor");
    }
}
