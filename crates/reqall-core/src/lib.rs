//! reqall-core: the memory model and the SQLite store behind the reqall hive.

pub mod brief;
pub mod evaluate;
pub mod handoff;
pub mod history;
pub mod model;
pub mod ops;
pub mod quote;
pub mod readlog;
pub mod recall;
pub mod render;
pub mod scopes;
pub mod sessions;
pub mod store;
pub mod tokens;
pub mod transcript;
pub mod validate;
pub mod wire;

pub use handoff::{HandoffSaved, NewHandoff, render_handoff};
pub use model::{Author, Kind, Memory, NewMemory, Principal, PrincipalError, Trust};
pub use ops::{
    Denied, OpError, Saved, default_review_by, effective_trust, forget, forget_chain, remember,
    rescope, restore,
};
pub use quote::{Quote, QuoteReply, QuotedPreference, find_in_turns, normalise_quote, set_quote};
pub use readlog::{ChecksReply, MAX_READS_PAGE, NewRead, ReadEntry, ReadStats};
pub use recall::{
    MAX_LIST, RecallQuery, Recalled, list, list_page, list_page_for, recall, recall_with_matcher,
    stale, visible,
};
pub use render::{estimate_tokens, render};
pub use scopes::{ScopeInfo, ScopeMatch, alias_drop, alias_set, match_scopes, resolve_scope};
pub use sessions::{
    IndexReply, MAX_SESSION_CHARS, MAX_SESSIONS_PAGE, NewSessionTurn, SessionHit, SessionKey,
    SessionRow, SessionSearchQuery, TurnRef, TurnSpan, VaultFacts, archived_turns, fit_session,
    index_turns, render_sessions, replace_turns, search_sessions, source_turn, upsert_turns,
};
pub use store::{FileReport, LogEntry, Purged, Store, fold_wal, inspect_file};
pub use tokens::{Tokens, TokensError};
pub use validate::Rejection;
pub use wire::{ListCursor, list_all, sessions_all};

/// Everything that can go wrong in `reqall-core`.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("database error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// The file's filesystem cannot do WAL, which concurrent writers depend on.
    #[error("database did not enter WAL mode (journal_mode is {0:?})")]
    NotWal(String),
    /// The file belongs to another program.
    #[error("not a reqall database: it has tables, but not a store's")]
    NotAStore,
    /// The file was made by a build with another schema, and this build cannot read it safely.
    #[error("database schema is version {found}, this build reads version {expected}")]
    SchemaVersion { found: i64, expected: i64 },
    /// The copy of an older file made before its schema changes could not be made or read back.
    #[error("could not copy the database before changing its schema: {0}")]
    PreMigrationCopy(String),
    /// A purge deleted its rows, but could not rewrite the file without what they held.
    #[error("deleted, but the text may still be in the file ({0}): run the same purge again")]
    NotCleaned(String),
    /// A supersede chain too long to follow, or one that loops.
    #[error("{0}")]
    SupersedeChain(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
