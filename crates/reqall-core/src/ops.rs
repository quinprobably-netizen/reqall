//! The two writes: `remember` and `forget`, and the trust rules that govern them.

use crate::recall::{is_stale, visible};
use crate::{Author, Kind, Memory, NewMemory, Principal, Rejection, Store, Trust, validate};

/// What `remember` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Saved {
    New(i64),
    Duplicate(i64),
}

/// Why a write was refused for lack of standing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Denied {
    #[error("that memory has higher trust than you; only a higher-trust writer can forget it")]
    ForgetHigherTrust,
    #[error(
        "that memory has higher trust than this write (a note from a web source counts as web trust), so it can't be replaced"
    )]
    ReplaceHigherTrust,
    #[error("a private note can't replace a shared one")]
    PrivateReplacesShared,
    #[error("a shared note can't replace a private one")]
    SharedReplacesPrivate,
    #[error("already replaced by #{by}; replace that one instead")]
    AlreadyReplaced { by: i64 },
    #[error(
        "you can restore what you forgot yourself, and an agent can restore what a local model forgot; the owner restores anything"
    )]
    RestoreNotOwner,
    #[error("only the owner can move a memory to another scope")]
    RescopeNotOwner,
    #[error("only the owner can repack the vault")]
    RepackNotOwner,
    #[error("only the owner can upload to the vault")]
    UploadNotOwner,
    #[error("only the owner can read the read log")]
    ReadsNotOwner,
    #[error("a local model cannot write an alias")]
    AliasNotAgent,
    #[error("that alias already points at another scope: drop it first")]
    AliasTaken,
    #[error("only the owner can say which thread drives a session")]
    LinkNotOwner,
    #[error("only the owner can archive session turns")]
    IndexNotOwner,
    #[error("a local model cannot write a handoff")]
    HandoffNotAgent,
    #[error("a local model cannot attach a quote")]
    QuoteNotAgent,
}

/// Why `remember` or `forget` did not go through. The `Display` text is what the writer is told.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OpError {
    #[error("refused: {0}")]
    Rejected(Rejection),
    #[error("not found: there is no such memory")]
    NotFound,
    #[error("forbidden: {0}")]
    Forbidden(Denied),
    #[error("store error: {0}")]
    Store(String),
}

impl From<Rejection> for OpError {
    fn from(r: Rejection) -> OpError {
        OpError::Rejected(r)
    }
}

impl From<crate::Error> for OpError {
    fn from(e: crate::Error) -> OpError {
        OpError::Store(e.to_string())
    }
}

/// A memory goes stale this long after it is written, when it has a default review date.
const WEB_REVIEW_SECS: i64 = 30 * 86_400;
const EVENT_REVIEW_SECS: i64 = 90 * 86_400;

/// The trust a write carries: the writer's own, unless the memory came from the web, which
/// is when its source is a URL or the writer read a web page in the same run
/// (`tainted_by_web`). Web content is `Trust::Web` whoever wrote it. See `is_url`: a URL
/// anywhere in the source counts, whatever its case, so a source cannot dodge it by how it is
/// spelled or by a word in front.
pub fn effective_trust(author: &Principal, source: &str, tainted_by_web: bool) -> Trust {
    if tainted_by_web || is_url(source) {
        Trust::Web
    } else {
        author.trust()
    }
}

/// A source is web when it holds `http://` or `https://` anywhere (any case), or starts with
/// a domain: dot-separated labels of letters, digits and `-`, then an optional port, then the
/// end or a `/` (`example.com/x`). A local file name such as `notes.md` passes for a domain;
/// that errs towards web trust, the safe side.
pub fn is_url(source: &str) -> bool {
    let lower = source.trim_start().to_ascii_lowercase();
    if lower.contains("http://") || lower.contains("https://") {
        return true;
    }
    let host_port = lower.split('/').next().unwrap_or("");
    let host = match host_port.split_once(':') {
        Some((host, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => host,
        Some(_) => return false,
        None => host_port,
    };
    let labels: Vec<&str> = host.split('.').collect();
    labels.len() >= 2
        && labels
            .iter()
            .all(|l| !l.is_empty() && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
}

/// When a new memory should next be reviewed: 30 days for web content (a web event
/// included), 90 days for any other event, never for the rest.
pub fn default_review_by(kind: Kind, trust: Trust, now: i64) -> Option<i64> {
    if trust == Trust::Web {
        Some(now + WEB_REVIEW_SECS)
    } else if kind == Kind::Event {
        Some(now + EVENT_REVIEW_SECS)
    } else {
        None
    }
}

/// Stores `m` as written by `author`.
///
/// The trust is the writer's (see `effective_trust`), never the caller's claim. A secret, or
/// any other rule `validate::check` enforces, refuses the write.
///
/// A duplicate returns the existing id and stores nothing, except that one past its review date
/// is reviewed by it, when the write is trusted as much (see `duplicate_of`). A memory counts
/// as a duplicate only when its content hash matches (case, punctuation and spacing aside),
/// recall would show it to the writer, it is in the write's scope or global, and its trust is
/// at least the write's (see `validate::find_duplicate`). A close SimHash is not a duplicate: a
/// corrected wording is stored. A private copy does not stop the same text being shared.
///
/// With `supersedes`, the target must be live and visible to the writer (anything else is
/// `NotFound`, so another agent's private memory is not revealed), must be private exactly
/// when the new memory is, must not outrank the write's trust, and must not already be
/// replaced by a live memory (`Forbidden`, naming the replacement if the writer can see it,
/// else `NotFound`). If the new text has the same content hash as the target, the target's
/// trust is at least the write's, and it is in the new memory's scope or global, nothing
/// changes. A higher-trust write is stored as a real replacement instead, so it is not folded
/// into a memory a lower-trust writer could forget. A close SimHash of the target is a real
/// replacement too, so the corrected wording is what gets stored. If the new text has the
/// same content hash as another memory, the target is retired (soft-deleted on its own, logged
/// with the writer) and that memory's id is returned, unless the target itself replaced a
/// memory: soft-deleting it alone would bring that older memory back, so a real replacement
/// is stored.
///
/// The caller must hold the store exclusively for the whole call (it checks, then writes).
pub fn remember(
    store: &mut Store,
    mut m: NewMemory,
    author: &Author,
    tainted_by_web: bool,
    now: i64,
) -> Result<Saved, OpError> {
    if m.kind == Kind::Handoff {
        return Err(OpError::Rejected(Rejection::HandoffKind));
    }
    // A blank scope means no scope. Stored as an empty string it would be neither: hidden
    // from every scoped recall, and not global either.
    m.scope = m
        .scope
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    validate::check(&m)?;
    let trust = effective_trust(&author.principal, &m.source, tainted_by_web);

    let mut retire = None;
    let mut fold_into_existing = true;
    // The session whose handoff this write replaces: its row must stop pointing at it.
    let mut handoff_of = None;
    if let Some(target_id) = m.supersedes {
        let target = live_visible(store, target_id, &author.principal)?;
        match (m.private, target.private) {
            (true, false) => return Err(OpError::Forbidden(Denied::PrivateReplacesShared)),
            (false, true) => return Err(OpError::Forbidden(Denied::SharedReplacesPrivate)),
            _ => {}
        }
        if trust < target.trust {
            return Err(OpError::Forbidden(Denied::ReplaceHigherTrust));
        }
        let replacements = store.replacements_of(target_id)?;
        if !replacements.is_empty() {
            // Naming a replacement the writer can't see would reveal it.
            return Err(
                match replacements.iter().find(|n| visible(n, &author.principal)) {
                    Some(n) => OpError::Forbidden(Denied::AlreadyReplaced { by: n.id }),
                    None => OpError::NotFound,
                },
            );
        }
        // Only a target in the same scope, or a global one, already says it where it is asked.
        // Same content hash only. A close SimHash is the correction, and it is stored below.
        let same_place = target.scope.is_none() || target.scope == m.scope;
        if target.trust >= trust && same_place && validate::says_the_same(&target.text, &m.text) {
            return duplicate_of(store, &target, trust, author, now);
        }
        if target.kind == Kind::Handoff {
            handoff_of = target.author.session;
        }
        if target.supersedes.is_none() {
            retire = Some(target_id);
        } else {
            // Soft-deleting a replacement on its own makes what it replaced live again, so it
            // is never retired, and the new memory is stored (a copy of an existing one at worst).
            fold_into_existing = false;
        }
    }

    if fold_into_existing
        && let Some(id) = validate::find_duplicate(
            store,
            &m.text,
            &author.principal,
            trust,
            m.scope.as_deref(),
            m.private,
        )?
        && let Some(existing) = store.get(id)?
    {
        if let Some(target_id) = retire {
            // The writer meant to retire the old memory; the new text is already stored.
            if !store.soft_delete(target_id, author, now)? {
                return Err(OpError::NotFound);
            }
            if let Some(session) = handoff_of {
                store.link_handoffs(&session)?;
            }
        }
        return duplicate_of(store, &existing, trust, author, now);
    }

    let review_by = default_review_by(m.kind, trust, now);
    let id = store.insert(&m, author, trust, review_by, now)?;
    if let Some(session) = handoff_of {
        store.link_handoffs(&session)?;
    }
    Ok(Saved::New(id))
}

/// Folds a write of the same words into `existing`. Past its review date, the note has just
/// been reviewed: its date starts again, unless the write is trusted less than the note.
fn duplicate_of(
    store: &mut Store,
    existing: &Memory,
    trust: Trust,
    author: &Author,
    now: i64,
) -> Result<Saved, OpError> {
    if is_stale(existing, now) && trust >= existing.trust {
        let due = default_review_by(existing.kind, existing.trust, now);
        store.set_review_by(existing.id, due, author, now)?;
    }
    Ok(Saved::Duplicate(existing.id))
}

/// Soft-deletes memory `id` and, with it, the notes hidden behind it in its supersede chain,
/// answering those older ids oldest first. A memory the forgetter cannot see
/// (missing, already forgotten, or another agent's private one) is `NotFound`, so the answer
/// reveals nothing; one with higher trust than the forgetter is `Forbidden`. Trust is checked
/// against the note named only: the notes behind it are already hidden from every reader, and
/// marking them changes who can bring them back, not what anyone sees. The forgetter's trust
/// is its principal's, or web when `tainted_by_web` (the same rule `remember` applies), so a
/// run that read a web page cannot delete what it could not replace.
pub fn forget_chain(
    store: &mut Store,
    id: i64,
    by: &Author,
    tainted_by_web: bool,
    now: i64,
) -> Result<Vec<i64>, OpError> {
    let target = live_visible(store, id, &by.principal)?;
    let trust = if tainted_by_web {
        Trust::Web
    } else {
        by.principal.trust()
    };
    if trust < target.trust {
        return Err(OpError::Forbidden(Denied::ForgetHigherTrust));
    }
    let session = (target.kind == Kind::Handoff).then(|| target.author.session.clone());
    match store.soft_delete_chain(id, by, now)? {
        Some(older) => {
            if let Some(Some(session)) = session {
                store.link_handoffs(&session)?;
            }
            Ok(older)
        }
        None => Err(OpError::NotFound),
    }
}

/// [`forget_chain`], answering nothing about the chain behind `id`.
pub fn forget(
    store: &mut Store,
    id: i64,
    by: &Author,
    tainted_by_web: bool,
    now: i64,
) -> Result<(), OpError> {
    forget_chain(store, id, by, tainted_by_web, now).map(|_| ())
}

/// Brings back the one forgotten memory named, exactly as it was. The owner may restore
/// anything; any principal may restore what it forgot itself (compared by name, so a session
/// whose model changed is another principal); and a principal of agent trust or higher may
/// restore what a local-model principal forgot, unless that was private. Everything else is
/// `Forbidden(RestoreNotOwner)`, and a non-owner learns nothing about an id it may not
/// restore: missing, never forgotten, and another's forget all answer the same. A memory that
/// does not exist, or is not forgotten, is `NotFound` for the owner. If a live memory replaced
/// it meanwhile, it comes back as a replaced memory: kept, and hidden from recall like any
/// other.
pub fn restore(store: &mut Store, id: i64, by: &Author, now: i64) -> Result<(), OpError> {
    if !by.principal.is_owner() {
        let allowed = store.forgotten_by(id)?.is_some_and(|forgot| {
            forgot == by.principal
                || (by.principal.trust() >= Trust::Agent && forgot.trust() == Trust::LocalModel)
        });
        let seen = store.get(id)?.is_some_and(|m| visible(&m, &by.principal));
        if !allowed || !seen {
            return Err(OpError::Forbidden(Denied::RestoreNotOwner));
        }
    }
    if store.undelete(id, by, now)? {
        if let Some(restored) = store.get(id)?
            && restored.kind == Kind::Handoff
            && let Some(session) = restored.author.session
        {
            store.link_handoffs(&session)?;
        }
        Ok(())
    } else {
        Err(OpError::NotFound)
    }
}

/// Files memory `id` under `scope` (`None`, or a blank scope, makes it global) without
/// touching its text, author, trust or dates. Only the owner may: a scope decides which
/// recalls a note answers, and a writer that could move any note could hide it from the
/// project it belongs to. For a note filed under the wrong project, this is
/// the fix that keeps its id. The scope must pass the same checks as on a new memory. A
/// missing or forgotten memory is `NotFound`.
pub fn rescope(
    store: &mut Store,
    id: i64,
    scope: Option<String>,
    by: &Author,
    now: i64,
) -> Result<(), OpError> {
    if !by.principal.is_owner() {
        return Err(OpError::Forbidden(Denied::RescopeNotOwner));
    }
    let scope = scope.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
    // The scope rules live in `validate::check`: run them on a note that is otherwise fine.
    validate::check(&NewMemory {
        text: "scope check".into(),
        kind: Kind::Fact,
        tags: Vec::new(),
        scope: scope.clone(),
        source: "rescope".into(),
        supersedes: None,
        private: false,
    })?;
    if store.set_scope(id, scope.as_deref(), by, now)? {
        Ok(())
    } else {
        Err(OpError::NotFound)
    }
}

/// The memory `id` if it exists, is not deleted and `viewer` may see it; otherwise `NotFound`,
/// the same answer for all three so a caller cannot tell them apart.
fn live_visible(store: &Store, id: i64, viewer: &Principal) -> Result<Memory, OpError> {
    store
        .get(id)?
        .filter(|m| !m.deleted && visible(m, viewer))
        .ok_or(OpError::NotFound)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RecallQuery, recall};

    const NOW: i64 = 1_796_000_000;
    const DAY: i64 = 86_400;

    fn author(principal: Principal) -> Author {
        Author {
            principal,
            machine: "rack".into(),
            session: Some("s1".into()),
        }
    }

    fn mem(text: &str) -> NewMemory {
        NewMemory {
            text: text.into(),
            kind: Kind::Fact,
            tags: vec!["overclock".into()],
            scope: None,
            source: "conversation".into(),
            supersedes: None,
            private: false,
        }
    }

    fn private(text: &str) -> NewMemory {
        NewMemory {
            private: true,
            ..mem(text)
        }
    }

    fn replacing(old: i64, m: NewMemory) -> NewMemory {
        NewMemory {
            supersedes: Some(old),
            ..m
        }
    }

    fn write(s: &mut Store, m: NewMemory, who: Principal) -> Result<Saved, OpError> {
        remember(s, m, &author(who), false, NOW)
    }

    /// Writes a memory that must be stored as new, and returns its id.
    fn put(s: &mut Store, m: NewMemory, who: Principal) -> i64 {
        match write(s, m, who) {
            Ok(Saved::New(id)) => id,
            other => panic!("expected a new memory, got {other:?}"),
        }
    }

    fn live_ids(s: &Store, who: Principal, query: &str) -> Vec<i64> {
        recall(s, &RecallQuery::new(query), &who, NOW)
            .unwrap()
            .iter()
            .map(|r| r.memory.id)
            .collect()
    }

    fn log_len(s: &Store) -> usize {
        s.log().unwrap().len()
    }

    const SECRET: &str = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789";
    const OLD: &str = "The 9700X is stable at CO offset -20 on all cores";
    const NEW: &str = "After the BIOS update the 9700X is stable at CO offset -25 instead";
    const NEWER: &str = "Now the 9700X runs CO offset -30 after the AGESA update";
    /// The correction probe's long fact. One changed word stays within `NEAR_DUP_BITS`,
    /// and "always" to "never" can land at distance 0.
    const LONG_FACT: &str = "The hive runs on the Acer Notebook, which is headless and always on, so every agent \
        on the desktop reaches it through ssh notebook reqall proxy over a Unix socket, while the desktop \
        keeps the Radeon RX7600 for local models and the Acer keeps the SearXNG instance, the write log, the \
        nightly backup and the sccache server for cargo builds on both machines";

    /// A one-word edit the old SimHash fold would have treated as the same note.
    fn close_edit(from: &str, to: &str) -> String {
        let edited = LONG_FACT.replacen(from, to, 1);
        assert_ne!(edited, LONG_FACT, "{from}");
        let distance = (validate::simhash(LONG_FACT) ^ validate::simhash(&edited)).count_ones();
        assert!(
            distance <= validate::NEAR_DUP_BITS,
            "{from} to {to} moved {distance} bits"
        );
        assert_ne!(
            validate::content_hash(LONG_FACT),
            validate::content_hash(&edited)
        );
        edited
    }

    fn three_generations(s: &mut Store) -> (i64, i64, i64) {
        let first = put(s, mem(OLD), Principal::claude());
        let second = put(s, replacing(first, mem(NEW)), Principal::claude());
        let third = put(s, replacing(second, mem(NEWER)), Principal::claude());
        (first, second, third)
    }

    #[test]
    fn url_source_or_web_taint_means_web_trust() {
        assert_eq!(
            effective_trust(&Principal::claude(), "https://x.y/z", false),
            Trust::Web
        );
        assert_eq!(
            effective_trust(&Principal::gemma(), "conversation", true),
            Trust::Web
        );
        assert_eq!(
            effective_trust(&Principal::claude(), "conversation", false),
            Trust::Agent
        );
        assert_eq!(
            effective_trust(&Principal::llama(), "/home/kim/notes.md", false),
            Trust::LocalModel
        );
        assert_eq!(
            effective_trust(&Principal::owner(), "conversation", false),
            Trust::Owner
        );
        assert_eq!(
            effective_trust(&Principal::owner(), "http://x.y", false),
            Trust::Web
        );
    }

    #[test]
    fn a_url_is_recognised_whatever_its_case_or_leading_space() {
        for source in [
            "HTTPS://x.y/z",
            "Http://x.y",
            "  https://x.y",
            "\thttp://x.y",
        ] {
            assert_eq!(
                effective_trust(&Principal::claude(), source, false),
                Trust::Web,
                "{source:?}"
            );
        }
        // A URL anywhere in the source, or a source that starts with a domain, is the web.
        for source in [
            "web: https://x.y",
            "Tom's Hardware review https://www.tomshardware.com/reviews/ryzen-9700x",
            "notes about HTTP://x.y",
            "example.com/x",
            "example.com",
            "WWW.Example.COM/a/b",
            "forum.level1techs.com:443/t/1",
            "  sub-domain.example.co.uk/",
        ] {
            assert_eq!(
                effective_trust(&Principal::claude(), source, false),
                Trust::Web,
                "{source:?}"
            );
        }
        // These are local sources.
        for source in [
            "https",
            "httpsfoo",
            "file:///tmp/a",
            "ftp-notes",
            "conversation",
            "/home/kim/notes.md",
            "~/Work/reqall/README.md",
            "owner said so. twice",
            "example. com",
        ] {
            assert_eq!(
                effective_trust(&Principal::claude(), source, false),
                Trust::Agent,
                "{source:?}"
            );
        }
    }

    #[test]
    fn review_by_defaults() {
        let by = |kind, trust| default_review_by(kind, trust, NOW);
        assert_eq!(by(Kind::Fact, Trust::Web), Some(NOW + 30 * DAY));
        assert_eq!(by(Kind::Event, Trust::Agent), Some(NOW + 90 * DAY));
        assert_eq!(by(Kind::Event, Trust::Owner), Some(NOW + 90 * DAY));
        assert_eq!(by(Kind::Event, Trust::LocalModel), Some(NOW + 90 * DAY));
        // A web event is held to the shorter, web, interval.
        assert_eq!(by(Kind::Event, Trust::Web), Some(NOW + 30 * DAY));
        assert_eq!(by(Kind::Fact, Trust::Agent), None);
        assert_eq!(by(Kind::Preference, Trust::Owner), None);
        assert_eq!(by(Kind::SourceNote, Trust::LocalModel), None);
        assert_eq!(by(Kind::Preference, Trust::Web), Some(NOW + 30 * DAY));
    }

    #[test]
    fn remember_stores_with_the_writers_identity_and_trust() {
        let mut s = Store::open_in_memory().unwrap();

        let id = put(
            &mut s,
            mem("The Acer Notebook has 4 cores"),
            Principal::llama(),
        );
        let m = s.get(id).unwrap().unwrap();
        assert_eq!(m.author, author(Principal::llama()));
        assert_eq!(m.trust, Trust::LocalModel);
        assert_eq!((m.created, m.review_by, m.supersedes), (NOW, None, None));

        let web = NewMemory {
            source: "https://example.org/notes".into(),
            ..mem("A web page says the Acer has 8 GB of memory")
        };
        let id = put(&mut s, web, Principal::owner());
        let m = s.get(id).unwrap().unwrap();
        assert_eq!((m.trust, m.review_by), (Trust::Web, Some(NOW + 30 * DAY)));

        let tainted = remember(
            &mut s,
            mem("The Radeon RX7600 draws about 165 watts"),
            &author(Principal::claude()),
            true,
            NOW,
        );
        let Ok(Saved::New(id)) = tainted else {
            panic!("{tainted:?}")
        };
        let m = s.get(id).unwrap().unwrap();
        assert_eq!((m.trust, m.review_by), (Trust::Web, Some(NOW + 30 * DAY)));

        let event = NewMemory {
            kind: Kind::Event,
            ..mem("The owner flashed the new BIOS on the desktop")
        };
        let id = put(&mut s, event, Principal::owner());
        let m = s.get(id).unwrap().unwrap();
        assert_eq!((m.trust, m.review_by), (Trust::Owner, Some(NOW + 90 * DAY)));
    }

    #[test]
    fn remember_refuses_text_hiding_characters_from_any_principal() {
        for who in [
            Principal::owner(),
            Principal::claude(),
            Principal::llama(),
            Principal::gemma(),
        ] {
            let mut s = Store::open_in_memory().unwrap();
            let refused = write(&mut s, mem("an ordinary fact\u{E0041}"), who.clone());
            assert!(
                matches!(
                    refused,
                    Err(OpError::Rejected(Rejection::InvisibleControl {
                        field: "text",
                        ..
                    }))
                ),
                "{who:?}: {refused:?}"
            );
            assert_eq!(log_len(&s), 0, "nothing is stored: {who:?}");
        }
    }

    #[test]
    fn remember_refuses_secrets_from_any_principal() {
        for who in [
            Principal::owner(),
            Principal::claude(),
            Principal::llama(),
            Principal::gemma(),
        ] {
            let mut s = Store::open_in_memory().unwrap();
            let in_text = write(&mut s, mem(&format!("the key is {SECRET}")), who.clone());
            assert_eq!(
                in_text,
                Err(OpError::Rejected(Rejection::LooksLikeSecret)),
                "{who:?}"
            );
            let in_source = NewMemory {
                source: "ghp_0123456789abcdefghijklmnopqrstuvwxyzAB".into(),
                ..mem("an ordinary fact")
            };
            assert_eq!(
                write(&mut s, in_source, who.clone()),
                Err(OpError::Rejected(Rejection::LooksLikeSecret)),
                "{who:?}"
            );
            // Web content and private notes are scanned the same.
            assert_eq!(
                remember(&mut s, private(SECRET), &author(who.clone()), true, NOW),
                Err(OpError::Rejected(Rejection::LooksLikeSecret)),
                "{who:?}"
            );
            assert_eq!(log_len(&s), 0, "nothing is stored: {who:?}");
        }
    }

    #[test]
    fn remember_applies_every_validation_rule() {
        let mut s = Store::open_in_memory().unwrap();
        assert_eq!(
            write(&mut s, mem(&"a".repeat(501)), Principal::claude()),
            Err(OpError::Rejected(Rejection::TooLong {
                field: "text",
                max: 500
            }))
        );
        let long_source = NewMemory {
            source: format!("https://x.y/{}", "a/".repeat(150)),
            ..mem("a fact")
        };
        assert_eq!(
            write(&mut s, long_source, Principal::claude()),
            Err(OpError::Rejected(Rejection::TooLong {
                field: "source",
                max: 300
            }))
        );
        let long_scope = NewMemory {
            scope: Some("s".repeat(65)),
            ..mem("a fact")
        };
        assert_eq!(
            write(&mut s, long_scope, Principal::claude()),
            Err(OpError::Rejected(Rejection::TooLong {
                field: "scope",
                max: 64
            }))
        );
        let no_source = NewMemory {
            source: " ".into(),
            ..mem("a fact")
        };
        assert_eq!(
            write(&mut s, no_source, Principal::owner()),
            Err(OpError::Rejected(Rejection::NoSource))
        );
        assert_eq!(log_len(&s), 0);
    }

    #[test]
    fn remember_returns_existing_id_for_a_duplicate() {
        let mut s = Store::open_in_memory().unwrap();
        let id = put(
            &mut s,
            mem("The Acer Notebook is the always-on second worker"),
            Principal::claude(),
        );
        assert_eq!(
            write(
                &mut s,
                mem("the Acer Notebook is the always on second worker!"),
                Principal::llama()
            ),
            Ok(Saved::Duplicate(id))
        );
        assert_eq!(log_len(&s), 1, "a duplicate stores nothing");
    }

    #[test]
    fn the_same_words_again_renew_a_note_past_its_review_date() {
        for replaces_it in [false, true] {
            let mut s = Store::open_in_memory().unwrap();
            let web = NewMemory {
                source: "https://example.com/ram".into(),
                ..mem("16 GB DDR4-3200 was $189.50")
            };
            let id = put(&mut s, web.clone(), Principal::claude());
            let again = NewMemory {
                supersedes: replaces_it.then_some(id),
                ..web
            };
            let write_at = |s: &mut Store, now: i64| {
                remember(s, again.clone(), &author(Principal::gemma()), false, now)
            };
            // Not due yet: nothing is written.
            assert_eq!(write_at(&mut s, NOW + 30 * DAY), Ok(Saved::Duplicate(id)));
            assert_eq!(log_len(&s), 1);
            let later = NOW + 40 * DAY;
            assert_eq!(write_at(&mut s, later), Ok(Saved::Duplicate(id)));
            let m = s.get(id).unwrap().unwrap();
            assert_eq!(
                (m.review_by, m.created, m.updated),
                (Some(later + 30 * DAY), NOW, later)
            );
            assert!(
                recall::stale(&s, &Principal::claude(), later)
                    .unwrap()
                    .is_empty()
            );
            let entry = s.log().unwrap().pop().unwrap();
            assert_eq!(
                (entry.op.as_str(), entry.payload["id"].as_i64()),
                ("review", Some(id))
            );
        }
    }

    #[test]
    fn a_less_trusted_write_does_not_renew_a_note() {
        let mut s = Store::open_in_memory().unwrap();
        let event = NewMemory {
            kind: Kind::Event,
            ..mem("the desktop moved to the new case")
        };
        let id = put(&mut s, event.clone(), Principal::owner());
        let later = NOW + 100 * DAY;
        assert_eq!(
            remember(&mut s, event, &author(Principal::claude()), false, later),
            Ok(Saved::Duplicate(id))
        );
        assert_eq!(s.get(id).unwrap().unwrap().review_by, Some(NOW + 90 * DAY));
        assert_eq!(log_len(&s), 1);
    }

    #[test]
    fn a_duplicate_of_a_private_note_is_invisible_to_other_writers() {
        let mut s = Store::open_in_memory().unwrap();
        let text = "Gemma keeps the Notebook fan curve notes to itself";
        let mine = put(&mut s, private(text), Principal::gemma());

        // Llama cannot see Gemma's note, so the same text is simply new for Llama.
        let theirs = put(&mut s, mem(text), Principal::llama());
        assert_ne!(theirs, mine);

        // Gemma writing it again privately finds its own note.
        assert_eq!(
            write(&mut s, private(text), Principal::gemma()),
            Ok(Saved::Duplicate(mine))
        );
    }

    #[test]
    fn a_private_note_does_not_stop_the_same_text_being_shared() {
        let mut s = Store::open_in_memory().unwrap();
        let text = "The Notebook fan curve is quietest at 40 percent";
        let private_id = put(&mut s, private(text), Principal::gemma());
        // Sharing what was first kept private is a new, shared memory.
        let shared_id = put(&mut s, mem(text), Principal::gemma());
        assert_ne!(shared_id, private_id);
        assert!(!s.get(shared_id).unwrap().unwrap().private);

        // The reverse: a shared note already says it, so a private copy is a duplicate.
        let other = "The Radeon RX7600 idles at 12 watts with the display off";
        let shared = put(&mut s, mem(other), Principal::claude());
        assert_eq!(
            write(&mut s, private(other), Principal::gemma()),
            Ok(Saved::Duplicate(shared))
        );
    }

    #[test]
    fn lower_trust_cannot_forget_higher() {
        let mut s = Store::open_in_memory().unwrap();
        let id = put(&mut s, mem(OLD), Principal::claude());

        assert_eq!(
            forget(&mut s, id, &author(Principal::gemma()), false, NOW + 1),
            Err(OpError::Forbidden(Denied::ForgetHigherTrust))
        );
        assert_eq!(
            forget(&mut s, id, &author(Principal::llama()), false, NOW + 1),
            Err(OpError::Forbidden(Denied::ForgetHigherTrust))
        );
        assert!(!s.get(id).unwrap().unwrap().deleted);
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![id]);

        assert_eq!(
            forget(&mut s, id, &author(Principal::owner()), false, NOW + 2),
            Ok(())
        );
        assert!(s.get(id).unwrap().unwrap().deleted);
        assert_eq!(
            live_ids(&s, Principal::claude(), "9700X"),
            Vec::<i64>::new()
        );
    }

    #[test]
    fn equal_or_higher_trust_may_forget() {
        let mut s = Store::open_in_memory().unwrap();
        // Same level: Llama and Gemma are both local-model.
        let a = put(
            &mut s,
            mem("Gemma noted the fan header is FAN2"),
            Principal::gemma(),
        );
        assert_eq!(
            forget(&mut s, a, &author(Principal::llama()), false, NOW + 1),
            Ok(())
        );
        // Claude outranks local models.
        let b = put(
            &mut s,
            mem("Llama noted the pump header is PUMP1"),
            Principal::llama(),
        );
        assert_eq!(
            forget(&mut s, b, &author(Principal::claude()), false, NOW + 1),
            Ok(())
        );
        // The writer can always forget its own.
        let c = put(
            &mut s,
            mem("Claude noted the board has two M.2 slots"),
            Principal::claude(),
        );
        assert_eq!(
            forget(&mut s, c, &author(Principal::claude()), false, NOW + 1),
            Ok(())
        );
        // Web-trust memories can be forgotten by anyone, whoever wrote them.
        let web = NewMemory {
            source: "https://example.org/page".into(),
            ..mem("The web claims the board supports 256 GB of memory")
        };
        let d = put(&mut s, web, Principal::owner());
        assert_eq!(
            forget(&mut s, d, &author(Principal::gemma()), false, NOW + 1),
            Ok(())
        );
    }

    #[test]
    fn forget_is_logged_with_the_forgetter() {
        let mut s = Store::open_in_memory().unwrap();
        let id = put(&mut s, mem(OLD), Principal::llama());
        forget(&mut s, id, &author(Principal::owner()), false, NOW + 5).unwrap();
        let log = s.log().unwrap();
        let last = log.last().unwrap();
        assert_eq!(
            (last.op.as_str(), last.principal.clone(), last.ts),
            ("delete", Principal::owner(), NOW + 5)
        );
    }

    #[test]
    fn forget_missing_id_is_not_found() {
        let mut s = Store::open_in_memory().unwrap();
        assert_eq!(
            forget(&mut s, 42, &author(Principal::owner()), false, NOW),
            Err(OpError::NotFound)
        );
        // Already forgotten counts as gone.
        let id = put(&mut s, mem(OLD), Principal::claude());
        forget(&mut s, id, &author(Principal::claude()), false, NOW + 1).unwrap();
        assert_eq!(
            forget(&mut s, id, &author(Principal::owner()), false, NOW + 2),
            Err(OpError::NotFound)
        );
    }

    #[test]
    fn another_agents_private_memory_is_not_found() {
        let mut s = Store::open_in_memory().unwrap();
        let mine = put(&mut s, private(OLD), Principal::gemma());
        let before = log_len(&s);

        // Llama cannot tell this memory exists: same answer as for an id that was never used.
        assert_eq!(
            forget(&mut s, mine, &author(Principal::llama()), false, NOW + 1),
            Err(OpError::NotFound)
        );
        assert_eq!(
            write(&mut s, replacing(mine, private(NEW)), Principal::llama()),
            Err(OpError::NotFound)
        );
        assert_eq!(
            write(&mut s, replacing(mine, mem(NEW)), Principal::llama()),
            Err(OpError::NotFound)
        );
        assert_eq!(
            forget(&mut s, mine, &author(Principal::llama()), false, NOW + 1),
            forget(&mut s, 9999, &author(Principal::llama()), false, NOW + 1)
        );
        assert_eq!(log_len(&s), before, "nothing was written");
        assert!(!s.get(mine).unwrap().unwrap().deleted);

        // Not being visible outranks not having enough trust: Claude's private note, Gemma forgets.
        let claudes = put(
            &mut s,
            private("Claude keeps a private note on CO offsets"),
            Principal::claude(),
        );
        assert_eq!(
            forget(&mut s, claudes, &author(Principal::gemma()), false, NOW + 1),
            Err(OpError::NotFound)
        );
        assert_eq!(
            write(&mut s, replacing(claudes, private(NEW)), Principal::gemma()),
            Err(OpError::NotFound)
        );

        // The author and the owner can see it, so they can forget it.
        assert_eq!(
            forget(&mut s, mine, &author(Principal::gemma()), false, NOW + 2),
            Ok(())
        );
        assert_eq!(
            forget(&mut s, claudes, &author(Principal::owner()), false, NOW + 2),
            Ok(())
        );
    }

    #[test]
    fn superseding_needs_the_same_trust_as_forgetting() {
        let mut s = Store::open_in_memory().unwrap();
        let old = put(&mut s, mem(OLD), Principal::claude());
        let before = log_len(&s);

        assert_eq!(
            write(&mut s, replacing(old, mem(NEW)), Principal::gemma()),
            Err(OpError::Forbidden(Denied::ReplaceHigherTrust))
        );
        assert_eq!(log_len(&s), before, "a refused replacement stores nothing");
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![old]);

        let Ok(Saved::New(new)) = write(&mut s, replacing(old, mem(NEW)), Principal::claude())
        else {
            panic!("claude may replace its own memory")
        };
        assert_eq!(s.get(new).unwrap().unwrap().supersedes, Some(old));
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![new]);
    }

    fn in_scope(text: &str, scope: Option<&str>) -> NewMemory {
        NewMemory {
            scope: scope.map(Into::into),
            ..mem(text)
        }
    }

    fn scoped_ids(s: &Store, scope: &str, query: &str) -> Vec<i64> {
        let q = RecallQuery {
            scope: Some(scope.into()),
            ..RecallQuery::new(query)
        };
        recall(s, &q, &Principal::claude(), NOW)
            .unwrap()
            .iter()
            .map(|r| r.memory.id)
            .collect()
    }

    #[test]
    fn the_same_text_in_another_scope_is_a_new_memory() {
        let mut s = Store::open_in_memory().unwrap();
        let text = "Builds use the 2024 edition";
        let attic = put(&mut s, in_scope(text, Some("attic")), Principal::claude());
        let reqall = match write(&mut s, in_scope(text, Some("reqall")), Principal::claude()) {
            Ok(Saved::New(id)) => id,
            other => panic!("a note in another scope is not a duplicate: {other:?}"),
        };
        assert_eq!(scoped_ids(&s, "reqall", "2024 edition"), vec![reqall]);
        assert_eq!(scoped_ids(&s, "attic", "2024 edition"), vec![attic]);

        // The same scope, or a global note, is still a duplicate.
        assert_eq!(
            write(&mut s, in_scope(text, Some("reqall")), Principal::claude()),
            Ok(Saved::Duplicate(reqall))
        );
        let global = put(
            &mut s,
            in_scope("Tor is off by default", None),
            Principal::claude(),
        );
        assert_eq!(
            write(
                &mut s,
                in_scope("Tor is off by default", Some("cloak")),
                Principal::claude()
            ),
            Ok(Saved::Duplicate(global))
        );
        // A scoped note does not absorb a global one.
        let only_attic = put(
            &mut s,
            in_scope("Cargo uses sccache", Some("attic")),
            Principal::claude(),
        );
        assert!(matches!(
            write(&mut s, in_scope("Cargo uses sccache", None), Principal::claude()),
            Ok(Saved::New(id)) if id != only_attic
        ));
    }

    #[test]
    fn replacing_with_the_same_text_in_another_scope_is_a_real_replacement() {
        let mut s = Store::open_in_memory().unwrap();
        let text = "Builds use the 2024 edition";
        let old = put(&mut s, in_scope(text, Some("attic")), Principal::claude());
        let new = match write(
            &mut s,
            replacing(old, in_scope(text, Some("reqall"))),
            Principal::claude(),
        ) {
            Ok(Saved::New(id)) => id,
            other => panic!("moving a note to another scope must store it: {other:?}"),
        };
        assert_eq!(s.get(new).unwrap().unwrap().supersedes, Some(old));
        assert_eq!(scoped_ids(&s, "reqall", "2024 edition"), vec![new]);
    }

    #[test]
    fn higher_and_equal_trust_may_supersede() {
        let mut s = Store::open_in_memory().unwrap();
        let by_claude = put(&mut s, mem(OLD), Principal::claude());
        let owner_new = put(&mut s, replacing(by_claude, mem(NEW)), Principal::owner());
        assert_eq!(live_ids(&s, Principal::owner(), "9700X"), vec![owner_new]);

        // Llama and Gemma share a level.
        let gemma_old = put(
            &mut s,
            mem("Gemma measured the Notebook at 32 watts"),
            Principal::gemma(),
        );
        let llama_new = put(
            &mut s,
            replacing(
                gemma_old,
                mem("Llama re-measured the Notebook at 29 watts under load"),
            ),
            Principal::llama(),
        );
        assert_eq!(
            live_ids(&s, Principal::owner(), "Notebook"),
            vec![llama_new]
        );
    }

    #[test]
    fn a_replacement_that_came_from_the_web_has_web_trust() {
        let mut s = Store::open_in_memory().unwrap();
        let old = put(&mut s, mem(OLD), Principal::claude());

        // Claude, but quoting a web page: the write carries web trust, below the memory it targets.
        let from_url = NewMemory {
            source: "https://example.org/forum".into(),
            ..replacing(old, mem(NEW))
        };
        assert_eq!(
            write(&mut s, from_url, Principal::claude()),
            Err(OpError::Forbidden(Denied::ReplaceHigherTrust))
        );
        assert_eq!(
            remember(
                &mut s,
                replacing(old, mem(NEW)),
                &author(Principal::claude()),
                true,
                NOW
            ),
            Err(OpError::Forbidden(Denied::ReplaceHigherTrust))
        );
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![old]);
    }

    #[test]
    fn superseding_a_missing_or_forgotten_memory_is_not_found() {
        let mut s = Store::open_in_memory().unwrap();
        assert_eq!(
            write(&mut s, replacing(77, mem(NEW)), Principal::owner()),
            Err(OpError::NotFound)
        );
        let gone = put(&mut s, mem(OLD), Principal::claude());
        forget(&mut s, gone, &author(Principal::claude()), false, NOW + 1).unwrap();
        assert_eq!(
            write(&mut s, replacing(gone, mem(NEW)), Principal::claude()),
            Err(OpError::NotFound)
        );
        assert_eq!(log_len(&s), 2);
    }

    #[test]
    fn a_private_note_cannot_replace_a_shared_one_or_the_reverse() {
        let mut s = Store::open_in_memory().unwrap();
        let shared = put(&mut s, mem(OLD), Principal::gemma());
        let own_private = put(
            &mut s,
            private("Gemma keeps a private note on fan speeds"),
            Principal::gemma(),
        );
        let before = log_len(&s);

        let denied = write(&mut s, replacing(shared, private(NEW)), Principal::gemma());
        assert_eq!(
            denied,
            Err(OpError::Forbidden(Denied::PrivateReplacesShared))
        );
        assert!(
            denied
                .unwrap_err()
                .to_string()
                .contains("a private note can't replace a shared one")
        );

        let denied = write(
            &mut s,
            replacing(own_private, mem("Fan speeds are best left on auto")),
            Principal::gemma(),
        );
        assert_eq!(
            denied,
            Err(OpError::Forbidden(Denied::SharedReplacesPrivate))
        );
        assert!(
            denied
                .unwrap_err()
                .to_string()
                .contains("a shared note can't replace a private one")
        );

        assert_eq!(log_len(&s), before);
        assert_eq!(live_ids(&s, Principal::gemma(), "9700X"), vec![shared]);
    }

    #[test]
    fn a_shared_repeat_is_folded_into_the_shared_copy_behind_the_writers_private_one() {
        let mut s = Store::open_in_memory().unwrap();
        put(&mut s, private(OLD), Principal::claude());
        let shared = put(&mut s, mem(OLD), Principal::claude());
        assert_eq!(
            write(&mut s, mem(OLD), Principal::claude()),
            Ok(Saved::Duplicate(shared)),
            "the private copy hid the shared one, and the note was stored again"
        );
        // Another agent's repeat was always folded; so is the owner's, who sees both.
        assert_eq!(
            write(&mut s, mem(OLD), Principal::gemma()),
            Ok(Saved::Duplicate(shared))
        );
    }

    #[test]
    fn a_private_note_can_replace_its_own_private_note() {
        let mut s = Store::open_in_memory().unwrap();
        let old = put(&mut s, private(OLD), Principal::gemma());
        let new = put(&mut s, replacing(old, private(NEW)), Principal::gemma());
        assert_eq!(live_ids(&s, Principal::gemma(), "9700X"), vec![new]);
        // Still private: nobody else sees either, and the owner sees the replacement.
        assert_eq!(live_ids(&s, Principal::llama(), "9700X"), Vec::<i64>::new());
        assert_eq!(live_ids(&s, Principal::owner(), "9700X"), vec![new]);
    }

    #[test]
    fn a_memory_that_is_already_replaced_cannot_be_replaced_again() {
        let mut s = Store::open_in_memory().unwrap();
        let m = put(&mut s, mem(OLD), Principal::gemma());
        let c = put(&mut s, replacing(m, mem(NEW)), Principal::claude());
        let before = log_len(&s);

        let denied = write(
            &mut s,
            replacing(m, mem("The 9700X needs no Curve Optimizer at all")),
            Principal::gemma(),
        );
        assert_eq!(
            denied,
            Err(OpError::Forbidden(Denied::AlreadyReplaced { by: c }))
        );
        assert_eq!(
            denied.unwrap_err().to_string(),
            format!("forbidden: already replaced by #{c}; replace that one instead")
        );
        assert_eq!(log_len(&s), before);
        assert_eq!(
            live_ids(&s, Principal::gemma(), "9700X"),
            vec![c],
            "no fork"
        );

        // The advice works for a writer who outranks the replacement.
        let e = put(
            &mut s,
            replacing(c, mem("The 9700X is back to CO offset -20 after the RMA")),
            Principal::claude(),
        );
        assert_eq!(live_ids(&s, Principal::gemma(), "9700X"), vec![e]);

        // Forgetting the replacement takes the chain behind it with it: nothing comes back
        // to life by a forget, and the oldest memory cannot be replaced while it is forgotten.
        forget(&mut s, e, &author(Principal::claude()), false, NOW + 1).unwrap();
        assert_eq!(live_ids(&s, Principal::gemma(), "9700X"), Vec::<i64>::new());
        assert_eq!(
            write(
                &mut s,
                replacing(m, mem("The 9700X needs no Curve Optimizer at all")),
                Principal::gemma()
            ),
            Err(OpError::NotFound)
        );
        // Bringing an older version back is an explicit restore of that note; the memory can
        // then be replaced again.
        restore(&mut s, m, &author(Principal::claude()), NOW + 2).unwrap();
        assert_eq!(live_ids(&s, Principal::gemma(), "9700X"), vec![m]);
        put(
            &mut s,
            replacing(m, mem("The 9700X needs no Curve Optimizer at all")),
            Principal::gemma(),
        );
    }

    #[test]
    fn an_invisible_replacement_is_not_named() {
        let mut s = Store::open_in_memory().unwrap();
        let m = put(&mut s, private(OLD), Principal::gemma());
        // Only the owner may replace an agent's private note (with a private one of their own).
        let n = put(&mut s, replacing(m, private(NEW)), Principal::owner());

        // Gemma cannot see N, so naming it would leak it: the answer is plain NotFound.
        assert_eq!(
            write(
                &mut s,
                replacing(m, private("Gemma's second thoughts on CO offsets")),
                Principal::gemma()
            ),
            Err(OpError::NotFound)
        );
        // The owner can see N, so is told.
        assert_eq!(
            write(
                &mut s,
                replacing(m, private("Owner's second thoughts on CO offsets")),
                Principal::owner()
            ),
            Err(OpError::Forbidden(Denied::AlreadyReplaced { by: n }))
        );
        assert_eq!(live_ids(&s, Principal::owner(), "9700X"), vec![n]);
    }

    #[test]
    fn a_replacement_that_says_what_another_memory_says_retires_the_target() {
        let mut s = Store::open_in_memory().unwrap();
        let x = put(
            &mut s,
            mem("The Acer Notebook is the always-on second worker"),
            Principal::claude(),
        );
        let target = put(&mut s, mem(OLD), Principal::claude());

        let saved = write(
            &mut s,
            replacing(
                target,
                mem("the Acer Notebook is the always on second worker!"),
            ),
            Principal::claude(),
        );
        assert_eq!(saved, Ok(Saved::Duplicate(x)));
        assert!(s.get(target).unwrap().unwrap().deleted, "target retired");
        assert!(!s.get(x).unwrap().unwrap().deleted);
        assert_eq!(
            live_ids(&s, Principal::claude(), "9700X"),
            Vec::<i64>::new()
        );
        assert_eq!(log_len(&s), 3, "two inserts and the retirement");
        let log = s.log().unwrap();
        let last = log.last().unwrap();
        assert_eq!(
            (last.op.as_str(), last.principal.clone(), last.ts),
            ("delete", Principal::claude(), NOW)
        );
    }

    #[test]
    fn a_replacement_that_says_what_the_target_says_changes_nothing() {
        let mut s = Store::open_in_memory().unwrap();
        let target = put(&mut s, mem(OLD), Principal::claude());
        let saved = write(
            &mut s,
            replacing(
                target,
                mem("the 9700X is stable at CO offset -20 on ALL cores."),
            ),
            Principal::claude(),
        );
        assert_eq!(saved, Ok(Saved::Duplicate(target)));
        assert!(!s.get(target).unwrap().unwrap().deleted);
        assert_eq!(log_len(&s), 1);
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![target]);
    }

    #[test]
    fn superseding_with_a_close_edit_stores_the_new_wording() {
        // Reproduced by the correction probe: both came back Duplicate(1) and kept the old text.
        for (from, to) in [("nightly", "weekly"), ("always", "never")] {
            let mut s = Store::open_in_memory().unwrap();
            let edited = close_edit(from, to);
            let old = put(&mut s, mem(LONG_FACT), Principal::claude());
            let saved = write(&mut s, replacing(old, mem(&edited)), Principal::claude());
            let Ok(Saved::New(id)) = saved else {
                panic!("{from} to {to}: the correction was not stored: {saved:?}");
            };
            assert_ne!(id, old);
            let stored = s.get(id).unwrap().unwrap();
            assert_eq!(stored.text, edited, "{from} to {to}");
            assert_eq!(stored.supersedes, Some(old));
            let prior = s.get(old).unwrap().unwrap();
            assert_eq!(prior.text, LONG_FACT);
            assert!(!prior.deleted, "the old wording stays as history");
            assert_eq!(live_ids(&s, Principal::claude(), to), vec![id]);
            assert!(
                live_ids(&s, Principal::claude(), from).is_empty(),
                "{from} stays only on the hidden note"
            );
        }
    }

    #[test]
    fn remembering_a_close_edit_stores_it_beside_the_original() {
        for (from, to) in [("nightly", "weekly"), ("always", "never")] {
            let mut s = Store::open_in_memory().unwrap();
            let edited = close_edit(from, to);
            let old = put(&mut s, mem(LONG_FACT), Principal::claude());
            let id = put(&mut s, mem(&edited), Principal::claude());
            assert_ne!(id, old);
            assert_eq!(s.get(id).unwrap().unwrap().text, edited);
            assert_eq!(s.get(old).unwrap().unwrap().text, LONG_FACT);
            assert!(s.get(id).unwrap().unwrap().supersedes.is_none());
            let mut live = live_ids(&s, Principal::claude(), "Notebook");
            live.sort();
            assert_eq!(live, vec![old, id]);
            // The corrected wording still dedups on an exact repeat.
            assert_eq!(
                write(&mut s, mem(&format!("  {edited}! ")), Principal::claude()),
                Ok(Saved::Duplicate(id))
            );
            assert_eq!(
                write(&mut s, mem(LONG_FACT), Principal::llama()),
                Ok(Saved::Duplicate(old))
            );
        }
    }

    #[test]
    fn a_close_edit_of_a_private_note_is_stored_and_stays_private() {
        let mut s = Store::open_in_memory().unwrap();
        let edited = close_edit("always", "never");
        let old = put(&mut s, private(LONG_FACT), Principal::gemma());
        let id = put(&mut s, private(&edited), Principal::gemma());
        assert_ne!(id, old);
        let stored = s.get(id).unwrap().unwrap();
        assert!(stored.private);
        assert_eq!(stored.text, edited);
        assert_eq!(
            live_ids(&s, Principal::llama(), "Notebook"),
            Vec::<i64>::new()
        );
        let mut seen = live_ids(&s, Principal::owner(), "Notebook");
        seen.sort();
        assert_eq!(seen, vec![old, id]);
        assert_eq!(live_ids(&s, Principal::gemma(), "never"), vec![id]);
    }

    #[test]
    fn a_lower_trust_close_edit_is_stored_beside_the_higher_note() {
        let mut s = Store::open_in_memory().unwrap();
        let edited = close_edit("always", "never");
        let higher = put(&mut s, mem(LONG_FACT), Principal::claude());
        let lower = put(&mut s, mem(&edited), Principal::gemma());
        assert_ne!(lower, higher);
        let stored = s.get(lower).unwrap().unwrap();
        assert_eq!(stored.text, edited);
        assert_eq!(stored.trust, Trust::LocalModel);
        assert_eq!(s.get(higher).unwrap().unwrap().text, LONG_FACT);
        assert!(!s.get(higher).unwrap().unwrap().deleted);
        let mut live = live_ids(&s, Principal::owner(), "Notebook");
        live.sort();
        assert_eq!(live, vec![higher, lower]);
    }

    #[test]
    fn a_higher_trust_confirmation_of_the_targets_text_is_stored_not_absorbed() {
        let mut s = Store::open_in_memory().unwrap();
        let gemma = put(&mut s, mem(OLD), Principal::gemma());

        // Claude re-confirms Gemma's memory word for word: its own memory, superseding Gemma's.
        let Ok(Saved::New(claude)) = write(&mut s, replacing(gemma, mem(OLD)), Principal::claude())
        else {
            panic!("a confirmation from a higher-trust writer is a new memory")
        };
        let stored = s.get(claude).unwrap().unwrap();
        assert_eq!(
            (stored.trust, stored.supersedes),
            (Trust::Agent, Some(gemma))
        );
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![claude]);

        // Gemma forgetting its own memory no longer removes the confirmation.
        forget(&mut s, gemma, &author(Principal::gemma()), false, NOW + 1).unwrap();
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![claude]);
    }

    #[test]
    fn an_owner_confirmation_of_a_web_memory_does_not_keep_web_trust() {
        let mut s = Store::open_in_memory().unwrap();
        let web = NewMemory {
            source: "https://example.org/forum".into(),
            ..mem(OLD)
        };
        let w = put(&mut s, web, Principal::claude());
        assert_eq!(s.get(w).unwrap().unwrap().trust, Trust::Web);

        let Ok(Saved::New(owner)) = write(&mut s, replacing(w, mem(OLD)), Principal::owner())
        else {
            panic!("an owner confirmation is a new memory")
        };
        let stored = s.get(owner).unwrap().unwrap();
        assert_eq!((stored.trust, stored.review_by), (Trust::Owner, None));
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![owner]);

        // A web-tainted run cannot delete it.
        assert_eq!(
            forget(&mut s, owner, &author(Principal::claude()), true, NOW + 1),
            Err(OpError::Forbidden(Denied::ForgetHigherTrust))
        );
    }

    #[test]
    fn retiring_a_target_does_not_bring_back_what_it_replaced() {
        let mut s = Store::open_in_memory().unwrap();
        let p = put(
            &mut s,
            mem("The Acer Notebook answers on 10.0.0.5"),
            Principal::claude(),
        );
        let t = put(
            &mut s,
            replacing(
                p,
                mem("As of December the Acer Notebook answers on 10.0.0.7 over the LAN"),
            ),
            Principal::claude(),
        );
        let x = put(
            &mut s,
            mem("The Acer Notebook is the always-on second worker"),
            Principal::claude(),
        );
        let mut live = live_ids(&s, Principal::claude(), "Acer");
        live.sort();
        assert_eq!(live, vec![t, x]);

        // T is replaced by text that X already says. Deleting T would make stale P live
        // again, so T is replaced for real (a same-text copy of X is acceptable clutter).
        let Ok(Saved::New(n)) = write(
            &mut s,
            replacing(t, mem("the Acer Notebook is the always on second worker!")),
            Principal::claude(),
        ) else {
            panic!("a target that replaced something is replaced, not retired")
        };
        assert!(!s.get(t).unwrap().unwrap().deleted);
        let mut live = live_ids(&s, Principal::claude(), "Acer");
        live.sort();
        assert_eq!(live, vec![x, n], "P stays hidden behind T");
        // And P is not a duplicate candidate either.
        let again = put(
            &mut s,
            mem("The Acer Notebook answers on 10.0.0.5"),
            Principal::claude(),
        );
        assert!(![p, t].contains(&again));
    }

    #[test]
    fn retiring_a_target_for_a_duplicate_needs_the_same_standing_as_superseding() {
        let mut s = Store::open_in_memory().unwrap();
        put(
            &mut s,
            mem("The Acer Notebook is the always-on second worker"),
            Principal::gemma(),
        );
        let target = put(&mut s, mem(OLD), Principal::claude());
        let before = log_len(&s);
        // Gemma cannot replace Claude's memory, duplicate or not.
        assert_eq!(
            write(
                &mut s,
                replacing(
                    target,
                    mem("The Acer Notebook is the always-on second worker")
                ),
                Principal::gemma()
            ),
            Err(OpError::Forbidden(Denied::ReplaceHigherTrust))
        );
        assert!(!s.get(target).unwrap().unwrap().deleted);
        assert_eq!(log_len(&s), before);

        // An invisible target is NotFound, duplicate or not.
        let hidden = put(&mut s, private(NEW), Principal::llama());
        assert_eq!(
            write(
                &mut s,
                replacing(
                    hidden,
                    private("The Acer Notebook is the always-on second worker")
                ),
                Principal::gemma()
            ),
            Err(OpError::NotFound)
        );
        assert!(!s.get(hidden).unwrap().unwrap().deleted);
    }

    #[test]
    fn a_replacement_that_duplicates_only_a_less_trusted_memory_still_replaces() {
        let mut s = Store::open_in_memory().unwrap();
        let text = "The Acer Notebook is the always-on second worker";
        let low = put(&mut s, mem(text), Principal::gemma());
        let target = put(&mut s, mem(OLD), Principal::claude());
        // The only match is below Claude's trust, so it is not a duplicate: a real replacement.
        let Ok(Saved::New(new)) = write(&mut s, replacing(target, mem(text)), Principal::claude())
        else {
            panic!("expected a new memory")
        };
        assert_ne!(new, low);
        assert_eq!(s.get(new).unwrap().unwrap().supersedes, Some(target));
        assert!(
            !s.get(target).unwrap().unwrap().deleted,
            "hidden, not deleted"
        );
        assert_eq!(
            live_ids(&s, Principal::claude(), "9700X"),
            Vec::<i64>::new()
        );
    }

    // A duplicate must not let a lower-trust writer absorb, and later hide, a higher-trust write.

    #[test]
    fn a_lower_trust_memory_does_not_absorb_a_higher_trust_write() {
        let mut s = Store::open_in_memory().unwrap();
        let gemma = put(&mut s, mem(OLD), Principal::gemma());
        // The owner says the same thing: stored in their own right, not folded into Gemma's.
        let owner = put(&mut s, mem(OLD), Principal::owner());
        assert_ne!(owner, gemma);
        assert_eq!(s.get(owner).unwrap().unwrap().trust, Trust::Owner);

        // Gemma forgetting its own memory no longer removes the owner's fact.
        forget(&mut s, gemma, &author(Principal::gemma()), false, NOW + 1).unwrap();
        assert_eq!(live_ids(&s, Principal::owner(), "9700X"), vec![owner]);

        // The other way round is a real duplicate: the owner's memory already says it.
        assert_eq!(
            write(&mut s, mem(OLD), Principal::gemma()),
            Ok(Saved::Duplicate(owner))
        );
        assert_eq!(
            write(&mut s, mem(OLD), Principal::owner()),
            Ok(Saved::Duplicate(owner))
        );
    }

    #[test]
    fn a_replaced_memory_is_not_a_duplicate() {
        let mut s = Store::open_in_memory().unwrap();
        let f = put(&mut s, mem(OLD), Principal::llama());
        put(
            &mut s,
            replacing(f, mem("Junk: the 9700X has no overclocking headroom")),
            Principal::gemma(),
        );
        assert_eq!(
            live_ids(&s, Principal::llama(), "CO offset"),
            Vec::<i64>::new()
        );

        // F is hidden from recall, so saying it again must store it, not point at F.
        let again = put(&mut s, mem(OLD), Principal::llama());
        assert_ne!(again, f);
        assert_eq!(live_ids(&s, Principal::llama(), "CO offset"), vec![again]);
    }

    #[test]
    fn a_web_memory_does_not_absorb_a_conversation_write() {
        let mut s = Store::open_in_memory().unwrap();
        let from_web = NewMemory {
            source: "https://example.org/forum".into(),
            ..mem(OLD)
        };
        let web = put(&mut s, from_web.clone(), Principal::claude());
        assert_eq!(s.get(web).unwrap().unwrap().trust, Trust::Web);

        // Claude saying it from the conversation carries Claude's trust: a new memory.
        let claude = put(&mut s, mem(OLD), Principal::claude());
        assert_ne!(claude, web);
        assert_eq!(s.get(claude).unwrap().unwrap().trust, Trust::Agent);
        // Forgetting the web one leaves it.
        forget(&mut s, web, &author(Principal::claude()), false, NOW + 1).unwrap();
        assert_eq!(live_ids(&s, Principal::claude(), "9700X"), vec![claude]);

        // Web content again is a duplicate of either: Claude's memory already says it.
        assert_eq!(
            write(&mut s, from_web, Principal::llama()),
            Ok(Saved::Duplicate(claude))
        );
    }

    #[test]
    fn a_tainted_run_is_judged_as_web_trust_when_forgetting() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = put(&mut s, mem(OLD), Principal::claude());
        let by = author(Principal::claude());

        assert_eq!(
            forget(&mut s, claude, &by, true, NOW + 1),
            Err(OpError::Forbidden(Denied::ForgetHigherTrust))
        );
        assert!(!s.get(claude).unwrap().unwrap().deleted);
        assert_eq!(forget(&mut s, claude, &by, false, NOW + 2), Ok(()));

        // Taint only lowers standing: web memories can still be forgotten, and invisible
        // ones are still not found.
        let web = put(
            &mut s,
            NewMemory {
                source: "https://example.org/page".into(),
                ..mem("A forum post says the board takes 256 GB")
            },
            Principal::claude(),
        );
        let hidden = put(&mut s, private(NEW), Principal::gemma());
        assert_eq!(
            forget(&mut s, hidden, &by, true, NOW + 3),
            Err(OpError::NotFound)
        );
        assert_eq!(forget(&mut s, web, &by, true, NOW + 3), Ok(()));
    }

    #[test]
    fn errors_read_as_instructions_a_model_can_act_on() {
        let secret = OpError::Rejected(Rejection::LooksLikeSecret).to_string();
        assert!(secret.starts_with("refused: "), "{secret}");
        assert!(secret.contains("secret"), "{secret}");

        let too_long = OpError::Rejected(Rejection::TooLong {
            field: "source",
            max: 300,
        })
        .to_string();
        assert_eq!(
            too_long,
            "refused: the source is longer than 300 characters"
        );

        assert!(OpError::NotFound.to_string().starts_with("not found"));
        let forbidden = OpError::Forbidden(Denied::ForgetHigherTrust).to_string();
        assert!(forbidden.starts_with("forbidden: "), "{forbidden}");
        assert!(forbidden.contains("higher trust"), "{forbidden}");
        assert_eq!(
            OpError::Store("disk full".into()).to_string(),
            "store error: disk full"
        );
    }

    #[test]
    fn forgetting_a_replacement_takes_what_it_replaced_with_it() {
        let mut s = Store::open_in_memory().unwrap();
        let (first, second, third) = three_generations(&mut s);
        assert_eq!(
            forget_chain(&mut s, third, &author(Principal::claude()), false, NOW + 1),
            Ok(vec![first, second])
        );
        for id in [first, second, third] {
            assert!(s.get(id).unwrap().unwrap().deleted, "#{id}");
        }
        assert!(live_ids(&s, Principal::claude(), "9700X offset").is_empty());
        let log = s.log().unwrap();
        let deletes: Vec<_> = log.iter().filter(|e| e.op == "delete").collect();
        assert_eq!(
            deletes
                .iter()
                .map(|e| e.payload["id"].as_i64().unwrap())
                .collect::<Vec<_>>(),
            vec![first, second, third]
        );
        assert_eq!(deletes[0].payload["with"], third);
        assert!(deletes[2].payload.get("with").is_none());
    }

    #[test]
    fn a_note_restored_behind_a_forgotten_one_is_not_forgotten_with_the_next() {
        let mut s = Store::open_in_memory().unwrap();
        let (first, second, third) = three_generations(&mut s);
        let by = author(Principal::claude());
        let live = |s: &Store| {
            let mut live = live_ids(s, Principal::claude(), "9700X offset");
            live.sort_unstable();
            live
        };
        assert_eq!(
            forget_chain(&mut s, second, &by, false, NOW + 1),
            Ok(vec![first])
        );
        restore(&mut s, first, &by, NOW + 2).unwrap();
        assert_eq!(live(&s), vec![first, third]);
        assert_eq!(forget_chain(&mut s, third, &by, false, NOW + 3), Ok(vec![]));
        assert_eq!(live(&s), vec![first]);
    }

    #[test]
    fn a_restore_brings_back_the_one_note_named() {
        let mut s = Store::open_in_memory().unwrap();
        let (first, _second, third) = three_generations(&mut s);
        let owner = author(Principal::owner());
        forget(&mut s, third, &author(Principal::claude()), false, NOW + 1).unwrap();
        restore(&mut s, third, &owner, NOW + 2).unwrap();
        assert_eq!(
            live_ids(&s, Principal::claude(), "9700X offset"),
            vec![third]
        );
        assert!(
            s.get(first).unwrap().unwrap().deleted,
            "what was hidden before stays put away"
        );
        // The explicit way back to an older version: forget the head, restore the older note.
        forget(&mut s, third, &author(Principal::claude()), false, NOW + 3).unwrap();
        restore(&mut s, first, &owner, NOW + 4).unwrap();
        assert_eq!(
            live_ids(&s, Principal::claude(), "9700X offset"),
            vec![first]
        );
    }

    #[test]
    fn an_agent_restores_what_a_local_model_forgot_and_anyone_restores_their_own_forget() {
        let mut s = Store::open_in_memory().unwrap();
        let id = put(
            &mut s,
            mem("Gemma gathered this fact about the vault"),
            Principal::gemma(),
        );
        let (agent, gemma, llama, owner) = (
            author(Principal::claude()),
            author(Principal::gemma()),
            author(Principal::llama()),
            author(Principal::owner()),
        );
        let other_agent = author(Principal::parse("gemini-4-neon").unwrap());
        let refused = Err(OpError::Forbidden(Denied::RestoreNotOwner));

        // A local model's forget: another local model may not undo it; the one that did it may; so may an agent.
        forget(&mut s, id, &gemma, false, NOW + 1).unwrap();
        assert_eq!(s.forgotten_by(id).unwrap(), Some(Principal::gemma()));
        assert_eq!(restore(&mut s, id, &llama, NOW + 2), refused);
        assert_eq!(restore(&mut s, id, &gemma, NOW + 2), Ok(()));
        forget(&mut s, id, &gemma, false, NOW + 3).unwrap();
        assert_eq!(restore(&mut s, id, &agent, NOW + 4), Ok(()));

        // An agent's forget: the last forget decides. Another agent may not undo it; the same principal may; so may the owner.
        forget(&mut s, id, &agent, false, NOW + 5).unwrap();
        assert_eq!(s.forgotten_by(id).unwrap(), Some(Principal::claude()));
        assert_eq!(restore(&mut s, id, &other_agent, NOW + 6), refused);
        assert_eq!(
            restore(&mut s, id, &gemma, NOW + 6),
            refused,
            "an earlier forget of its own gives a principal nothing"
        );
        assert_eq!(restore(&mut s, id, &agent, NOW + 6), Ok(()));
        forget(&mut s, id, &agent, false, NOW + 7).unwrap();
        assert_eq!(restore(&mut s, id, &owner, NOW + 8), Ok(()));

        // The owner's forget is the owner's alone to undo.
        forget(&mut s, id, &owner, false, NOW + 9).unwrap();
        assert_eq!(restore(&mut s, id, &agent, NOW + 10), refused);
        assert_eq!(restore(&mut s, id, &owner, NOW + 10), Ok(()));
        // A note that is live, and an id that does not exist.
        assert_eq!(
            restore(&mut s, id, &owner, NOW + 11),
            Err(OpError::NotFound)
        );
        assert_eq!(
            restore(&mut s, 999, &agent, NOW + 11),
            refused,
            "an agent learns nothing about ids it may not restore"
        );
    }

    #[test]
    fn a_private_note_is_restored_by_its_writer_or_the_owner_alone() {
        let mut s = Store::open_in_memory().unwrap();
        let own = NewMemory {
            private: true,
            ..mem("Gemma keeps this about its own runs")
        };
        let id = put(&mut s, own, Principal::gemma());
        let (agent, gemma) = (author(Principal::claude()), author(Principal::gemma()));
        for by in [&gemma, &author(Principal::owner())] {
            forget(&mut s, id, &gemma, false, NOW + 1).unwrap();
            assert_eq!(
                restore(&mut s, id, &agent, NOW + 2),
                restore(&mut s, 999, &agent, NOW + 2),
                "an agent cannot tell that it is there"
            );
            assert!(s.get(id).unwrap().unwrap().deleted);
            assert_eq!(restore(&mut s, id, by, NOW + 3), Ok(()));
        }
    }

    #[test]
    fn the_notes_forgotten_with_a_replacement_are_the_forgetters_to_restore_too() {
        let mut s = Store::open_in_memory().unwrap();
        let (first, second, third) = three_generations(&mut s);
        let agent = author(Principal::claude());
        forget(&mut s, third, &agent, false, NOW + 1).unwrap();
        assert_eq!(s.forgotten_by(first).unwrap(), Some(Principal::claude()));
        assert_eq!(
            restore(
                &mut s,
                second,
                &author(Principal::parse("gemini-4-neon").unwrap()),
                NOW + 2
            ),
            Err(OpError::Forbidden(Denied::RestoreNotOwner))
        );
        assert_eq!(restore(&mut s, first, &agent, NOW + 2), Ok(()));
        assert_eq!(
            live_ids(&s, Principal::claude(), "9700X offset"),
            vec![first]
        );
    }

    #[test]
    fn a_chain_longer_than_the_limit_is_left_alone() {
        let mut s = Store::open_in_memory().unwrap();
        // Straight into the store: sixty-odd near-identical texts would be folded as duplicates by `remember`.
        let mut head = s
            .insert(
                &mem("generation 0 of a long chain"),
                &author(Principal::claude()),
                Trust::Agent,
                None,
                NOW,
            )
            .unwrap();
        for n in 1..=crate::store::MAX_CHAIN + 1 {
            head = s
                .insert(
                    &replacing(head, mem(&format!("generation {n} of a long chain"))),
                    &author(Principal::claude()),
                    Trust::Agent,
                    None,
                    NOW,
                )
                .unwrap();
        }
        assert!(matches!(
            forget(&mut s, head, &author(Principal::claude()), false, NOW),
            Err(OpError::Store(_))
        ));
        assert!(!s.get(head).unwrap().unwrap().deleted);
    }

    #[test]
    fn a_memory_is_restored_by_who_forgot_it_or_the_owner() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude());
        let owner = author(Principal::owner());
        let Saved::New(id) =
            remember(&mut s, mem("the desktop runs CO -25"), &claude, false, NOW).unwrap()
        else {
            panic!("new")
        };

        // Not forgotten, and an id that does not exist: nothing to restore, for the owner.
        assert_eq!(restore(&mut s, id, &owner, NOW), Err(OpError::NotFound));
        assert_eq!(restore(&mut s, 999, &owner, NOW), Err(OpError::NotFound));

        forget(&mut s, id, &claude, false, NOW + 1).unwrap();
        assert!(
            recall(
                &s,
                &RecallQuery::new("desktop"),
                &Principal::claude(),
                NOW + 2
            )
            .unwrap()
            .is_empty()
        );

        // A local model cannot undo an agent's forget; the agent that forgot it can undo its
        // own, and so can the owner.
        assert_eq!(
            restore(&mut s, id, &author(Principal::gemma()), NOW + 2),
            Err(OpError::Forbidden(Denied::RestoreNotOwner))
        );
        assert!(s.get(id).unwrap().unwrap().deleted);

        restore(&mut s, id, &claude, NOW + 3).unwrap();
        let back = s.get(id).unwrap().unwrap();
        assert!(!back.deleted);
        assert_eq!(
            (back.trust, back.author.principal.clone()),
            (Trust::Agent, Principal::claude())
        );
        let found = recall(
            &s,
            &RecallQuery::new("desktop"),
            &Principal::claude(),
            NOW + 4,
        )
        .unwrap();
        assert_eq!(found.len(), 1);
        // Twice is nothing the second time.
        assert_eq!(restore(&mut s, id, &owner, NOW + 5), Err(OpError::NotFound));

        forget(&mut s, id, &claude, false, NOW + 6).unwrap();
        restore(&mut s, id, &owner, NOW + 7).unwrap();
        assert!(!s.get(id).unwrap().unwrap().deleted);

        let log = s.log().unwrap();
        let last = log.last().unwrap();
        assert_eq!(
            (last.op.as_str(), last.principal.name()),
            ("restore", "owner")
        );
        assert_eq!(last.payload["id"], id);
    }

    #[test]
    fn a_restored_memory_that_was_replaced_meanwhile_stays_hidden() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude());
        let owner = author(Principal::owner());
        let Saved::New(old) = remember(
            &mut s,
            mem("the fan curve tops out at 70 percent"),
            &claude,
            false,
            NOW,
        )
        .unwrap() else {
            panic!("new")
        };
        let Saved::New(newer) = remember(
            &mut s,
            NewMemory {
                supersedes: Some(old),
                ..mem("the fan curve tops out at 85 percent since the reflash")
            },
            &claude,
            false,
            NOW + 1,
        )
        .unwrap() else {
            panic!("new")
        };
        // Forget the old one's row directly, as a consolidation run would.
        assert!(s.soft_delete(old, &claude, NOW + 2).unwrap());
        restore(&mut s, old, &owner, NOW + 3).unwrap();
        let found = recall(
            &s,
            &RecallQuery::new("fan curve"),
            &Principal::claude(),
            NOW + 4,
        )
        .unwrap();
        assert_eq!(
            found.iter().map(|r| r.memory.id).collect::<Vec<_>>(),
            vec![newer]
        );
    }

    #[test]
    fn the_owner_moves_a_note_to_another_scope_and_nothing_else_changes() {
        let mut s = Store::open_in_memory().unwrap();
        let gemma = author(Principal::gemma());
        let owner = author(Principal::owner());
        let Saved::New(id) = remember(
            &mut s,
            NewMemory {
                scope: Some("reqall".into()),
                tags: vec!["player".into()],
                ..mem("the phone player keeps its wait screen")
            },
            &gemma,
            false,
            NOW,
        )
        .unwrap() else {
            panic!("new")
        };
        let before = s.get(id).unwrap().unwrap();

        // Scoped recall finds it under the wrong project, not the right one.
        let scoped = |s: &Store, scope: &str| {
            let q = RecallQuery {
                scope: Some(scope.into()),
                ..RecallQuery::new("player wait screen")
            };
            recall(s, &q, &Principal::claude(), NOW + 1).unwrap().len()
        };
        assert_eq!((scoped(&s, "reqall"), scoped(&s, "cloak")), (1, 0));

        assert_eq!(
            rescope(&mut s, id, Some("cloak".into()), &gemma, NOW + 1),
            Err(OpError::Forbidden(Denied::RescopeNotOwner))
        );
        assert_eq!(
            rescope(
                &mut s,
                id,
                Some("cloak".into()),
                &author(Principal::claude()),
                NOW + 1
            ),
            Err(OpError::Forbidden(Denied::RescopeNotOwner))
        );
        rescope(&mut s, id, Some("  cloak ".into()), &owner, NOW + 2).unwrap();
        assert_eq!((scoped(&s, "reqall"), scoped(&s, "cloak")), (0, 1));

        let after = s.get(id).unwrap().unwrap();
        assert_eq!(after.scope.as_deref(), Some("cloak"));
        assert_eq!(
            (
                &after.text,
                &after.author,
                after.trust,
                after.created,
                &after.tags
            ),
            (
                &before.text,
                &before.author,
                before.trust,
                before.created,
                &before.tags
            )
        );
        let last = s.log().unwrap().pop().unwrap();
        assert_eq!(
            (last.op.as_str(), last.principal.name()),
            ("rescope", "owner")
        );
        assert_eq!(
            (&last.payload["from"], &last.payload["to"]),
            (&serde_json::json!("reqall"), &serde_json::json!("cloak"))
        );

        // A blank scope makes it global: every scoped recall then sees it.
        rescope(&mut s, id, Some("  ".into()), &owner, NOW + 3).unwrap();
        assert_eq!(s.get(id).unwrap().unwrap().scope, None);
        assert_eq!((scoped(&s, "reqall"), scoped(&s, "cloak")), (1, 1));
    }

    #[test]
    fn a_rescope_is_refused_for_a_bad_scope_or_a_missing_memory() {
        let mut s = Store::open_in_memory().unwrap();
        let owner = author(Principal::owner());
        let Saved::New(id) =
            remember(&mut s, mem("the Acer stays headless"), &owner, false, NOW).unwrap()
        else {
            panic!("new")
        };
        assert!(matches!(
            rescope(&mut s, id, Some("s".repeat(65)), &owner, NOW),
            Err(OpError::Rejected(Rejection::TooLong { field: "scope", .. }))
        ));
        assert!(matches!(
            rescope(&mut s, id, Some("ra\u{202E}ck".into()), &owner, NOW),
            Err(OpError::Rejected(Rejection::InvisibleControl {
                field: "scope",
                ..
            }))
        ));
        assert_eq!(s.get(id).unwrap().unwrap().scope, None);
        assert_eq!(
            rescope(&mut s, 999, Some("acer".into()), &owner, NOW),
            Err(OpError::NotFound)
        );
        forget(&mut s, id, &owner, false, NOW + 1).unwrap();
        assert_eq!(
            rescope(&mut s, id, Some("acer".into()), &owner, NOW + 2),
            Err(OpError::NotFound)
        );
    }

    #[test]
    fn a_blank_scope_is_stored_as_no_scope() {
        let mut s = Store::open_in_memory().unwrap();
        let claude = author(Principal::claude());
        let Saved::New(blank) = remember(
            &mut s,
            NewMemory {
                scope: Some("   ".into()),
                ..mem("the blower is a WINSINN 9733")
            },
            &claude,
            false,
            NOW,
        )
        .unwrap() else {
            panic!("new")
        };
        assert_eq!(s.get(blank).unwrap().unwrap().scope, None);
        let Saved::New(padded) = remember(
            &mut s,
            NewMemory {
                scope: Some(" gamebox ".into()),
                ..mem("the K80 sits in the second slot")
            },
            &claude,
            false,
            NOW,
        )
        .unwrap() else {
            panic!("new")
        };
        assert_eq!(
            s.get(padded).unwrap().unwrap().scope.as_deref(),
            Some("gamebox")
        );

        // Global, so a scoped recall still finds the first; and a blank scope in the question
        // asks every scope.
        let ask = |scope: Option<&str>, text: &str| {
            let q = RecallQuery {
                scope: scope.map(str::to_owned),
                ..RecallQuery::new(text)
            };
            recall(&s, &q, &Principal::claude(), NOW + 1).unwrap().len()
        };
        assert_eq!(ask(Some("harbor"), "blower WINSINN"), 1);
        assert_eq!(ask(Some("harbor"), "K80 slot"), 0);
        assert_eq!(ask(Some(" "), "K80 slot"), 1);
        assert_eq!(ask(Some(""), "K80 slot"), 1);
    }
}
