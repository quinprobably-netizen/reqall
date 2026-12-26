//! The manual commands: `reqall recall|remember|forget|restore|rescope|list|show|stale|alias|handoff|handoffs|brief`. They
//! are the owner's own way into the hive: at the owner's terminal they connect as the `owner`
//! principal. Typed inside an agent's session they act as that agent instead (see
//! `acting_as`). What they write is not web-tainted (a URL source still lowers the trust to
//! web, on the hive's side).
//!
//! Exit status: 0 on success, 1 when the hive refuses (validation, not found, forbidden),
//! 2 when it cannot be reached, this machine's config cannot make the call or the answer cannot
//! be written out. Errors go to stderr; a refusal is the hive's own text.
//!
//! Everything printed goes through [`sanitize`] first. A memory's text can come from a web
//! page, and a terminal obeys escape sequences (a clipboard write, a title change, a link),
//! so nothing but plain text, newlines and tabs reaches it raw.

use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Subcommand, ValueEnum};
use reqall_core::render::{HEADER, render, utc_date};
use reqall_core::sessions::DEFAULT_FULL_TURN_CHARS;
use reqall_core::wire::{BriefReply, RememberReply, Request};
use reqall_core::{
    HandoffSaved, Kind, MAX_READS_PAGE, Memory, NewHandoff, NewMemory, Principal, Quote,
    QuoteReply, QuotedPreference, ReadEntry, ReadStats, RecallQuery, Recalled, ScopeInfo,
    SessionHit, SessionKey, SessionSearchQuery, Tokens, Trust, render_sessions,
};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::client::{Client, ClientError, Hive, Transport, ssh_run};
use crate::config::{self, Config, ConfigError};

/// Exit status when the hive refuses a request.
pub const EXIT_REFUSED: u8 = 1;
/// Exit status when the hive cannot be reached or the config cannot make the call.
pub const EXIT_UNREACHABLE: u8 = 2;

/// How many characters of a memory's text a `list` or `stale` line shows.
const LINE_TEXT_CHARS: usize = 80;

#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum Manual {
    /// Print the memories that best answer a question, as the agents see them.
    Recall {
        query: String,
        /// Only this scope (and memories with no scope).
        #[arg(long)]
        scope: Option<String>,
        /// How many memories to print at most.
        #[arg(short = 'k', long = "top")]
        k: Option<usize>,
    },
    /// Save a memory as the owner (inside an agent's session: as that agent).
    Remember {
        /// What to remember, at most 500 characters. Secrets are refused.
        text: String,
        /// What sort of memory this is.
        #[arg(long, value_enum)]
        kind: KindArg,
        /// Where it came from: a URL (which makes it web trust) or a note such as `conversation`.
        #[arg(long)]
        source: String,
        /// A tag; repeat for more (at most 5).
        #[arg(long = "tag", value_name = "TAG")]
        tags: Vec<String>,
        /// What it is about (a project, a machine); recall can be limited to a scope.
        #[arg(long)]
        scope: Option<String>,
        /// The id of the memory this one replaces.
        #[arg(long, value_name = "ID", value_parser = clap::value_parser!(i64).range(1..))]
        supersedes: Option<i64>,
        /// Visible to the owner only, not to the agents.
        #[arg(long)]
        private: bool,
        /// The owner's exact words behind this preference; the hive checks them against
        /// the transcript. Preference only.
        #[arg(long)]
        quote: Option<String>,
        /// The harness of the session the quote is in.
        #[arg(long = "quote-harness")]
        quote_harness: Option<String>,
        /// The session the quote is in.
        #[arg(long = "quote-session")]
        quote_session: Option<String>,
    },
    /// Attach the owner's exact words to an existing preference, keeping its id. The hive
    /// checks them against the transcript.
    Quote {
        #[arg(value_parser = clap::value_parser!(i64).range(1..))]
        id: i64,
        /// The owner's exact words.
        quote: String,
        /// The harness of the session they are in.
        #[arg(long)]
        harness: Option<String>,
        /// The session they are in.
        #[arg(long)]
        session: Option<String>,
    },
    /// Quote-checked preferences, and the local-model ones to hide.
    Prefs {
        #[command(subcommand)]
        action: PrefsCmd,
    },
    /// Hide a memory, and the older notes it replaced behind it.
    Forget {
        #[arg(value_parser = clap::value_parser!(i64).range(1..))]
        id: i64,
    },
    /// Bring a forgotten memory back: the undo for forget. You may restore what you forgot
    /// yourself, and (as an agent) what a local model forgot; the owner restores anything.
    Restore {
        #[arg(value_parser = clap::value_parser!(i64).range(1..))]
        id: i64,
    },
    /// File memories under another scope, keeping their ids, text, author, trust and dates:
    /// for notes saved under the wrong project, and to fold spellings of a scope into one.
    Rescope {
        /// The scope to file them under.
        #[arg(long, conflicts_with = "global", required_unless_present = "global")]
        to: Option<String>,
        /// Remove the scope instead: the notes become global.
        #[arg(long)]
        global: bool,
        /// Move every live note of this scope, instead of naming ids.
        #[arg(long, conflicts_with = "ids", required_unless_present = "ids")]
        from: Option<String>,
        /// The memories to move.
        #[arg(value_parser = clap::value_parser!(i64).range(1..))]
        ids: Vec<i64>,
    },
    /// One line per memory, newest first.
    List {
        /// Only this scope.
        #[arg(long)]
        scope: Option<String>,
        /// How many memories to list at most; more than 1000 are read from the hive in pages.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Print one memory, and say so if a newer one replaced it.
    Show {
        #[arg(value_parser = clap::value_parser!(i64).range(1..))]
        id: i64,
    },
    /// One line per memory past its review date, the longest overdue first.
    Stale,
    /// Replay later handoffs against earlier evidence (owner only).
    Evaluate {
        #[arg(long, default_value_t=14,value_parser=clap::value_parser!(u32).range(1..))]
        days: u32,
        /// Print aggregate counts as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Find handoffs that reference this exact path, including superseded versions.
    FileHistory {
        #[arg(long)]
        scope: String,
        path: String,
    },
    /// Full-text search across indexed past agent session transcripts.
    SessionSearch {
        query: String,
        /// Show complete indexed hits. Use session-turn for the original turn.
        #[arg(long)]
        full: bool,
        /// Limit to one harness (claude, codex, antigravity, cursor, pi, omp).
        #[arg(long)]
        harness: Option<String>,
        /// Limit to one session/conversation id.
        #[arg(long)]
        session_id: Option<String>,
        /// How many excerpts to print at most.
        #[arg(short = 'k', long = "top")]
        k: Option<usize>,
    },
    /// What agents asked the hive and what came back: one line per read, newest first. The
    /// owner's alone.
    Reads {
        /// How many reads to print at most.
        #[arg(long, default_value_t = 50)]
        limit: usize,
        /// Only recalls that returned nothing.
        #[arg(long, conflicts_with = "stats")]
        empty: bool,
        /// Print counts over the last `--days` days instead.
        #[arg(long)]
        stats: bool,
        /// The window `--stats` counts over.
        #[arg(long, default_value_t = 14)]
        days: u32,
    },
    /// Print one whole turn of an archived session, by the harness, session and turn that
    /// session-search printed.
    SessionTurn {
        /// The harness (claude, codex, antigravity, cursor, pi, omp).
        harness: String,
        /// The session id, without the `@machine` part.
        session: String,
        /// The turn's number.
        #[arg(value_parser = clap::value_parser!(i64).range(0..))]
        turn: i64,
        /// The machine after the `@`, needed only when the session ran on several.
        #[arg(long)]
        machine: Option<String>,
        /// At most this many characters of the turn (default 20000; the hive never sends
        /// more than 60000).
        #[arg(long, value_name = "N")]
        max_chars: Option<usize>,
    },
    /// Give a project or machine another name, or a topic phrase.
    Alias {
        #[command(subcommand)]
        action: AliasCmd,
    },
    /// Write this session's handoff, replacing its previous one in the same scope.
    Handoff {
        /// The project or machine this work belongs to.
        #[arg(long)]
        scope: String,
        /// What this session worked on.
        #[arg(long)]
        worked_on: String,
        /// What was decided.
        #[arg(long)]
        decided: Option<String>,
        /// What changed: files, units, machines.
        #[arg(long)]
        changed: Option<String>,
        /// What is left open.
        #[arg(long)]
        open: Option<String>,
        /// A path, commit or URL the next session should read. Repeat for more.
        #[arg(long = "read-first", value_name = "P")]
        read_first: Vec<String>,
        /// A skill the next session should load. Repeat for more.
        #[arg(long = "skill", value_name = "N")]
        skills: Vec<String>,
    },
    /// A scope's last handoffs, the sessions there that left none, and the owner's quoted words.
    Brief {
        /// The project or machine, or an alias of one.
        scope: Option<String>,
        /// The session's first message, when the scope is not named yet.
        #[arg(long)]
        message: Option<String>,
    },
    /// Print a scope's live handoffs, newest first, as recall prints notes.
    Handoffs {
        /// The project or machine, or an alias of one.
        scope: String,
        /// How many to print at most. The hive never sends more than 20.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
}

/// `reqall alias add|drop|list`. An alias is another name, or a topic phrase, for a scope.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum AliasCmd {
    /// Point an alias at a scope that already has a note.
    Add {
        /// The other name, or a topic phrase ("load balancing").
        alias: String,
        /// The scope it stands for.
        #[arg(long)]
        scope: String,
    },
    /// Remove an alias.
    Drop {
        /// The alias to remove.
        alias: String,
    },
    /// One line per scope that has aliases.
    List,
}

/// `reqall prefs list|hide-local`.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum PrefsCmd {
    /// The quote-checked preferences prompts are built from, one line each. With
    /// `--unquoted` instead: the live preferences at agent trust with no checked quote.
    List {
        /// Only this scope's (without `--every-scope`, no scope at all).
        #[arg(long)]
        scope: Option<String>,
        /// Every scope's.
        #[arg(long = "every-scope")]
        every_scope: bool,
        /// List the ones with no checked quote instead.
        #[arg(long)]
        unquoted: bool,
    },
    /// List the live preferences at local-model trust; with `--apply`, forget each and
    /// write their ids to the state file for the day.
    HideLocal {
        /// Forget them, for real.
        #[arg(long)]
        apply: bool,
    },
}

/// Token management subcommands (`reqall token list|add`). Never prints secret values.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum TokenCmd {
    /// List configured principals and their trust tiers.
    List,
    /// Mint individual 256-bit random tokens for one or more principals (preserving existing
    /// ones) and print the trust each new one's writes carry. The hive's tokens file is the
    /// one that counts: where the hive is reached over ssh, the tokens are minted there and
    /// this machine's file is replaced by a copy of the hive's.
    Add {
        /// Principal / model ids to add (e.g. gemini-4-neon, gpt-6.2-sol, claude-opus-5-5).
        #[arg(required = true)]
        principals: Vec<String>,
    },
    /// Print the tokens file itself: for `reqall token add` on another machine.
    #[command(hide = true)]
    Export,
}

/// The vault's subcommands (`reqall vault push`): whole agent transcripts kept by the hive.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum VaultCmd {
    /// Send each agent transcript's new bytes to the hive's vault, newest first. Exit 1 when
    /// a file failed, 2 when the hive cannot be reached.
    Push {
        /// Send everything, with no cap on the bytes sent in this run, and read every transcript
        /// to see whether the vault holds the same.
        #[arg(long)]
        all: bool,
        /// Start no new file once this many uncompressed MiB were sent.
        #[arg(long, value_name = "N", default_value_t = crate::vault::DEFAULT_MAX_MIB)]
        max_mib: u64,
    },
    /// Write one session's whole transcript, unfiltered, to stdout, from the hive's machine.
    /// For the owner only: refused inside an agent's session.
    Cat {
        /// The machine the session ran on; needed when it ran on more than one.
        #[arg(long)]
        machine: Option<String>,
        /// The harness (claude, codex, antigravity, cursor, pi, omp).
        harness: String,
        /// The session id.
        session: String,
    },
    /// Ask the hive to rewrite idle sessions' vault files as one frame each, which makes them
    /// smaller. Exit 1 when the hive refuses, 2 when it cannot be reached.
    Repack {
        /// Only sessions last uploaded more than this many hours ago.
        #[arg(long, value_name = "H", default_value_t = 24)]
        idle_hours: u64,
        /// At most this many sessions in one run, oldest upload first.
        #[arg(long, value_name = "N", default_value_t = 200)]
        limit: usize,
    },
}

/// Runs `reqall coverage`.
pub fn run_coverage(copy: Option<std::path::PathBuf>, max_idle_secs: u64) -> ExitCode {
    crate::coverage::run(copy, max_idle_secs)
}

/// Runs `reqall vault <cmd>`.
pub fn run_vault(cmd: VaultCmd) -> ExitCode {
    match cmd {
        VaultCmd::Push { all, max_mib } => {
            crate::vault::push(crate::vault::PushOptions { all, max_mib })
        }
        VaultCmd::Cat {
            machine,
            harness,
            session,
        } => crate::vault::cat(machine.as_deref(), &harness, &session),
        VaultCmd::Repack { idle_hours, limit } => crate::vault::repack(idle_hours, limit),
    }
}

/// `Kind`, as the command line spells it.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum KindArg {
    Fact,
    Preference,
    Event,
    SourceNote,
}

impl From<KindArg> for Kind {
    fn from(k: KindArg) -> Kind {
        match k {
            KindArg::Fact => Kind::Fact,
            KindArg::Preference => Kind::Preference,
            KindArg::Event => Kind::Event,
            KindArg::SourceNote => Kind::SourceNote,
        }
    }
}

/// What a command prints.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Output {
    /// For stdout, without a final newline. Empty when there is nothing to list.
    pub stdout: String,
    /// For stderr: why stdout is empty, so that nothing looks like a hang, or what the
    /// answer on stdout could not include.
    pub note: Option<&'static str>,
}

impl Output {
    fn text(stdout: String) -> Output {
        Output { stdout, note: None }
    }

    /// An empty listing: nothing on stdout (so a script sees no lines), a note on stderr.
    fn nothing(note: &'static str) -> Output {
        Output {
            stdout: String::new(),
            note: Some(note),
        }
    }
}

/// `2026-12-10 14:02  claude-fable-5-2@station  recall  scope=reqall  3 notes  "vault design"`.
fn read_line(r: &ReadEntry) -> String {
    let minute = r.ts.rem_euclid(86_400) / 60;
    let mut line = format!(
        "{} {:02}:{:02}  {}@{}  {}",
        utc_date(r.ts),
        minute / 60,
        minute % 60,
        r.principal.name(),
        r.machine,
        r.op
    );
    if let Some(scope) = &r.scope {
        line.push_str(&format!("  scope={scope}"));
    }
    if let Some(matched) = &r.matched {
        line.push_str(&format!("  matched={matched:?}"));
    }
    let unit = if r.op == "session_search" {
        "turns"
    } else {
        "notes"
    };
    line.push_str(&format!("  {} {unit}", r.ids.len()));
    if !r.sessions.is_empty() {
        line.push_str(&format!("  {} sessions", r.sessions.len()));
    }
    if let Some(query) = &r.query {
        line.push_str(&format!("  {query:?}"));
    }
    line
}

pub(crate) fn file_history(
    hive: &mut dyn Hive,
    scope: String,
    path: String,
) -> Result<String, ClientError> {
    if scope.trim().is_empty() || path.trim().is_empty() {
        return Err(ClientError::Hive("scope and path are required".into()));
    }
    let hits: Vec<reqall_core::history::FileHit> = decode(
        "file_history",
        hive.call(Request::FileHistory {
            scope,
            path,
            home: std::env::var("HOME").ok(),
        })?,
    )?;
    Ok(reqall_core::history::render_history(&hits))
}

/// Runs `cmd` against the hive: sends its request and turns the answer into text.
/// `now` (Unix seconds) decides whether a shown memory is past its review date.
pub fn execute(hive: &mut dyn Hive, cmd: Manual, now: i64) -> Result<Output, ClientError> {
    match cmd {
        Manual::Recall { query, scope, k } => {
            let mut query = RecallQuery::new(query);
            query.scope = scope;
            if let Some(k) = k {
                query.k = k;
            }
            let found: Vec<Recalled> = decode("recall", hive.call(Request::Recall { query })?)?;
            Ok(Output::text(render(&found)))
        }
        Manual::Remember {
            text,
            kind,
            source,
            tags,
            scope,
            supersedes,
            private,
            quote,
            quote_harness,
            quote_session,
        } => {
            let kind: Kind = kind.into();
            if quote.is_some() && kind != Kind::Preference {
                return Err(ClientError::Hive(
                    "--quote goes only with a preference: add --kind preference".into(),
                ));
            }
            let memory = NewMemory {
                text,
                kind,
                tags,
                scope,
                source,
                supersedes,
                private,
            };
            let reply: RememberReply = decode(
                "remember",
                hive.call(Request::Remember {
                    memory,
                    tainted: false,
                })?,
            )?;
            let (id, trust) = (reply.id, reply.trust.name());
            let line = if reply.duplicate {
                format!("already saved as #{id} (trust {trust})")
            } else {
                format!("saved #{id} (trust {trust})")
            };
            Ok(Output::text(match quote {
                Some(quote) => with_quote(hive, id, line, quote, quote_harness, quote_session)?,
                None => line,
            }))
        }
        Manual::Quote {
            id,
            quote,
            harness,
            session,
        } => {
            let reply: QuoteReply = decode(
                "quote",
                hive.call(Request::QuoteSet {
                    id,
                    quote,
                    harness,
                    session,
                })?,
            )?;
            Ok(Output::text(format!(
                "quote attached to #{id}{}",
                quote_suffix(&reply)
            )))
        }
        Manual::Prefs { action } => match action {
            PrefsCmd::List {
                scope,
                every_scope,
                unquoted,
            } => {
                if unquoted {
                    prefs_unquoted(hive, scope, every_scope)
                } else {
                    let found: Vec<QuotedPreference> = decode(
                        "preferences",
                        hive.call(Request::Preferences { scope, every_scope })?,
                    )?;
                    if found.is_empty() {
                        return Ok(Output::nothing("no quote-checked preferences"));
                    }
                    let lines: Vec<String> = found.iter().map(quoted_line).collect();
                    Ok(Output::text(lines.join("\n")))
                }
            }
            PrefsCmd::HideLocal { apply } => prefs_hide_local(hive, apply, now),
        },
        Manual::Forget { id } => {
            let answer = hive.call(Request::Forget { id, tainted: false })?;
            // A hive from before the chain forget answers without `with`.
            let with: Vec<i64> = match answer.get("with") {
                Some(with) => decode("forget", with.clone())?,
                None => Vec::new(),
            };
            Ok(Output::text(if with.is_empty() {
                format!("forgot #{id}")
            } else {
                format!("forgot #{id} and the replaced {} behind it", ids(&with))
            }))
        }
        Manual::Restore { id } => Ok(Output::text(restore(hive, id)?)),
        Manual::Rescope {
            to,
            global: _,
            from,
            ids,
        } => {
            let targets: Vec<i64> = match &from {
                Some(scope) => crate::client::list_all(hive, Some(scope))?
                    .iter()
                    .map(|m| m.id)
                    .collect(),
                None => ids,
            };
            let place = match &to {
                Some(scope) => format!("scope {scope}"),
                None => "no scope (global)".to_owned(),
            };
            if targets.is_empty() {
                return Ok(Output::nothing("no memories to move"));
            }
            let mut moved = 0usize;
            for id in &targets {
                let asked = hive.call(Request::Rescope {
                    id: *id,
                    scope: to.clone(),
                });
                match asked {
                    Ok(_) => moved += 1,
                    Err(ClientError::Hive(refusal)) => {
                        let why = if refusal.starts_with("malformed request") {
                            RESCOPE_UNKNOWN.to_owned()
                        } else {
                            refusal
                        };
                        // Say how far it got: the moves already made stay made.
                        return Err(ClientError::Hive(format!(
                            "#{id}: {why} (moved {moved} of {} to {place} before this)",
                            targets.len()
                        )));
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(Output::text(format!(
                "moved {moved} {} to {place}",
                if moved == 1 { "memory" } else { "memories" }
            )))
        }
        Manual::List { scope, limit } => {
            // One answer holds at most MAX_LIST memories; a longer listing is read in pages.
            let memories: Vec<Memory> = if limit > reqall_core::MAX_LIST {
                let mut all = crate::client::list_all(hive, scope.as_deref())?;
                all.truncate(limit);
                all
            } else {
                decode(
                    "list",
                    hive.call(Request::List {
                        scope,
                        limit,
                        before: None,
                    })?,
                )?
            };
            Ok(listing(&memories, "no memories"))
        }
        Manual::Show { id } => {
            let (stdout, note) = show(hive, id, now)?;
            Ok(Output { stdout, note })
        }
        Manual::Stale => {
            let memories: Vec<Memory> = decode("stale", hive.call(Request::Stale)?)?;
            Ok(listing(&memories, "nothing is past its review date"))
        }
        Manual::Evaluate { days, json } => {
            let data = hive.call(Request::Evaluate {
                days,
                home: std::env::var("HOME").ok(),
            })?;
            let report: reqall_core::evaluate::Evaluation = decode("evaluate", data.clone())?;
            Ok(Output::text(if json {
                data.to_string()
            } else {
                report.to_string()
            }))
        }
        Manual::FileHistory { scope, path } => Ok(Output::text(file_history(hive, scope, path)?)),
        Manual::SessionSearch {
            query,
            full,
            harness,
            session_id,
            k,
        } => {
            let mut q = SessionSearchQuery::new(query.clone());
            q.harness = harness;
            q.session_id = session_id;
            if let Some(k) = k {
                q.k = k;
            }
            let hits: Vec<SessionHit> = decode(
                "session_search",
                hive.call(Request::SessionSearch { query: q })?,
            )?;
            Ok(Output::text(crate::excerpts::render(hits, &query, full)))
        }
        Manual::Reads {
            limit,
            empty,
            stats,
            days,
        } => {
            if stats {
                let since = now.saturating_sub(i64::from(days) * 86_400);
                let s: ReadStats = decode("read_stats", hive.call(Request::ReadStats { since })?)?;
                return Ok(Output::text(format!(
                    "recalls: {}\nempty_recalls: {}\nbriefs: {}\nnudges: {}\nlive_notes: {}\nnever_returned: {}",
                    s.recalls, s.empty_recalls, s.briefs, s.nudges, s.live_notes, s.never_returned
                )));
            }
            let mut lines = Vec::new();
            let mut before_id = None;
            while lines.len() < limit {
                let page: Vec<ReadEntry> = decode(
                    "reads",
                    hive.call(Request::Reads {
                        before_id,
                        limit: MAX_READS_PAGE,
                    })?,
                )?;
                let Some(last) = page.last() else { break };
                before_id = Some(last.id);
                lines.extend(
                    page.iter()
                        .filter(|r| !empty || (r.op == "recall" && r.ids.is_empty()))
                        .map(read_line),
                );
            }
            lines.truncate(limit);
            if lines.is_empty() {
                return Ok(Output::nothing("no reads logged"));
            }
            Ok(Output::text(lines.join("\n")))
        }
        Manual::SessionTurn {
            harness,
            session,
            turn,
            machine,
            max_chars,
        } => {
            let hit: SessionHit = decode(
                "session_turn",
                hive.call(Request::SessionTurn {
                    key: SessionKey {
                        harness,
                        session_id: session,
                    },
                    machine,
                    turn_index: turn,
                    max_chars: max_chars.unwrap_or(DEFAULT_FULL_TURN_CHARS),
                })?,
            )?;
            Ok(Output::text(render_sessions(&[hit])))
        }
        Manual::Alias { action } => match action {
            AliasCmd::Add { alias, scope } => {
                let value = hive.call(Request::AliasSet { alias, scope })?;
                let alias = value
                    .get("alias")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let scope = value
                    .get("scope")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if alias.is_empty() || scope.is_empty() {
                    return Err(ClientError::Unreachable(
                        "unexpected answer to alias".into(),
                    ));
                }
                Ok(Output::text(format!("{alias} names {scope}")))
            }
            AliasCmd::Drop { alias } => {
                let value = hive.call(Request::AliasDrop { alias })?;
                let dropped = value
                    .get("dropped")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ClientError::Unreachable("unexpected answer to alias".into()))?;
                Ok(Output::text(format!("dropped {dropped}")))
            }
            AliasCmd::List => {
                let all: Vec<ScopeInfo> = decode("scopes", hive.call(Request::Scopes)?)?;
                let lines: Vec<String> = all
                    .into_iter()
                    .filter(|s| !s.aliases.is_empty())
                    .map(|s| format!("{}: {}", s.name, s.aliases.join(", ")))
                    .collect();
                if lines.is_empty() {
                    Ok(Output::nothing("no aliases"))
                } else {
                    Ok(Output::text(lines.join("\n")))
                }
            }
        },
        Manual::Handoff {
            scope,
            worked_on,
            decided,
            changed,
            open,
            read_first,
            skills,
        } => {
            let saved: HandoffSaved = decode(
                "handoff",
                hive.call(Request::Handoff {
                    handoff: NewHandoff {
                        scope: scope.clone(),
                        worked_on,
                        decided: decided.unwrap_or_default(),
                        changed: changed.unwrap_or_default(),
                        open: open.unwrap_or_default(),
                        read_first,
                        skills,
                    },
                })?,
            )?;
            Ok(Output::text(handoff_line(&scope, &saved)))
        }
        Manual::Brief { scope, message } => {
            let reply: BriefReply = decode(
                "brief",
                hive.call(Request::Brief {
                    message,
                    scope,
                    project: None,
                })?,
            )?;
            Ok(Output::text(reply.text))
        }
        Manual::Handoffs { scope, limit } => {
            let memories: Vec<Memory> = decode(
                "handoffs",
                hive.call(Request::Handoffs {
                    scope,
                    limit: limit.min(reqall_core::handoff::MAX_HANDOFFS),
                })?,
            )?;
            let found: Vec<Recalled> = memories
                .into_iter()
                .map(|memory| Recalled {
                    memory,
                    stale: false,
                })
                .collect();
            Ok(Output::text(render(&found)))
        }
    }
}

/// `handoff #41 saved for scope reqall` or `…, in place of #37`.
pub(crate) fn handoff_line(scope: &str, saved: &HandoffSaved) -> String {
    match saved.replaced {
        Some(old) => format!(
            "handoff #{} saved for scope {scope}, in place of #{old}",
            saved.id
        ),
        None => format!("handoff #{} saved for scope {scope}", saved.id),
    }
}

/// `; quote found in claude/<id> turn 14`, or `; quote not found yet: …` (the note says it).
fn quote_suffix(reply: &QuoteReply) -> String {
    if reply.checked {
        format!(
            "; quote found in {}/{} turn {}",
            reply.harness.as_deref().unwrap_or(""),
            reply.session_id.as_deref().unwrap_or(""),
            reply.turn_index.unwrap_or(0)
        )
    } else {
        format!("; quote {}", reply.note)
    }
}

/// One line of `prefs list`: `#12 reqall claude-opus-5-5 2026-12-09 "<words>" — <text>`.
fn quoted_line(p: &QuotedPreference) -> String {
    let m = &p.memory;
    format!(
        "#{} {} {} {} \"{}\" — {}",
        m.id,
        m.scope.as_deref().unwrap_or("global"),
        m.author.principal.name(),
        utc_date(m.created),
        p.quote.text,
        one_line(&m.text, 500)
    )
}

/// `prefs list --unquoted`: live preferences at agent trust or above with no checked quote.
fn prefs_unquoted(
    hive: &mut dyn Hive,
    scope: Option<String>,
    every_scope: bool,
) -> Result<Output, ClientError> {
    let scoped_req = (!every_scope).then_some(scope.as_deref()).flatten();
    let checked: Vec<QuotedPreference> = decode(
        "preferences",
        hive.call(Request::Preferences {
            scope: scoped_req.map(str::to_owned),
            every_scope: every_scope || scoped_req.is_none(),
        })?,
    )?;
    let checked_ids: std::collections::HashSet<i64> = checked.iter().map(|p| p.memory.id).collect();
    // When filtering to one scope, ask the hive for only that scope (which also resolves
    // aliases) instead of paging through the entire database.
    let all = crate::client::list_all(hive, scoped_req)?;
    let lines: Vec<String> = all
        .iter()
        .filter(|m| {
            m.kind == Kind::Preference
                && m.trust >= Trust::Agent
                && !checked_ids.contains(&m.id)
                && (every_scope || scoped_req.is_some() || m.scope.is_none())
        })
        .map(|m| {
            format!(
                "#{} {} {} {} — {}",
                m.id,
                m.scope.as_deref().unwrap_or("global"),
                m.author.principal.name(),
                utc_date(m.created),
                one_line(&m.text, 500)
            )
        })
        .collect();
    if lines.is_empty() {
        return Ok(Output::nothing("no unquoted preferences at agent trust"));
    }
    Ok(Output::text(lines.join("\n")))
}

/// `prefs hide-local [--apply]`: the live local-model preferences, forgotten only with
/// `--apply`, their ids added to the day's state file.
fn prefs_hide_local(hive: &mut dyn Hive, apply: bool, now: i64) -> Result<Output, ClientError> {
    let all = crate::client::list_all(hive, None)?;
    let targets: Vec<i64> = all
        .iter()
        .filter(|m| m.kind == Kind::Preference && m.trust == Trust::LocalModel)
        .map(|m| m.id)
        .collect();
    let count = targets.len();
    let noun = if count == 1 {
        "preference"
    } else {
        "preferences"
    };
    if !apply {
        let mut out = format!("{count} live {noun} at local-model trust");
        for id in &targets {
            out.push_str(&format!("\n#{id}"));
        }
        out.push_str("\n(run with --apply to hide them)");
        return Ok(Output::text(out));
    }
    let dir = config::state_dir().ok_or_else(|| {
        ClientError::Unreachable("no state directory: set XDG_STATE_HOME or HOME".into())
    })?;
    std::fs::create_dir_all(&dir)
        .map_err(|e| ClientError::Unreachable(format!("{}: {e}", dir.display())))?;
    let file = dir.join(format!("hidden-local-preferences-{}.txt", utc_date(now)));
    let failed = |e: std::io::Error| ClientError::Unreachable(format!("{}: {e}", file.display()));
    // Added to just before each one goes: a later run the same day, or one that stops halfway,
    // must not lose the ids an undo needs.
    let mut record = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file)
        .map_err(failed)?;
    for &id in &targets {
        writeln!(record, "{id}").map_err(failed)?;
        hive.call(Request::Forget { id, tainted: false })?;
    }
    Ok(Output::text(format!("hid {count} local-model {noun}")))
}

/// An answer that is not the shape the request promises: the hive and this client disagree.
pub(crate) fn decode<T: DeserializeOwned>(op: &str, value: Value) -> Result<T, ClientError> {
    serde_json::from_value(value)
        .map_err(|e| ClientError::Unreachable(format!("unexpected answer to {op}: {e}")))
}

/// What `restore` says to a hive from before it could restore, in place of that hive's
/// `malformed request`.
const RESTORE_UNKNOWN: &str =
    "this hive is too old to restore a memory: update reqall on the hive's machine";
/// The same for `rescope`.
const RESCOPE_UNKNOWN: &str =
    "this hive is too old to move a memory to another scope: update reqall on the hive's machine";

/// What `show` says when the hive cannot tell whether the memory was replaced.
pub(crate) const REPLACEMENTS_UNKNOWN: &str =
    "this hive is too old to say whether a newer memory replaced this one";

/// Memory `id` as `show` prints it, for the CLI and for `reqall mcp`: the rendered note, and
/// before it, when live memories replaced it, a line naming them. A replaced note is kept and
/// can still be shown, so without that line someone would build on a dead note. The second
/// value is [`REPLACEMENTS_UNKNOWN`] when the hive could not be asked.
pub(crate) fn show(
    hive: &mut dyn Hive,
    id: i64,
    now: i64,
) -> Result<(String, Option<&'static str>), ClientError> {
    let memory: Memory = decode("show", hive.call(Request::Show { id })?)?;
    // Only a preference carries a quote, so only one is asked for.
    let is_preference = memory.kind == Kind::Preference;
    let stale = memory.review_by.is_some_and(|due| due < now);
    let rendered = render(&[Recalled { memory, stale }]);
    let (text, note) = match replacements(hive, id)? {
        None => (rendered, Some(REPLACEMENTS_UNKNOWN)),
        Some(by) if by.is_empty() => (rendered, None),
        Some(by) => {
            // Between the data header and the note, so it is read before the note is.
            let body = rendered.strip_prefix(HEADER).unwrap_or(&rendered);
            (
                format!(
                    "{HEADER}\n\n#{id} was replaced by {}. It is kept as history: read the newer note, and do not build on this one.{body}",
                    ids(&by)
                ),
                None,
            )
        }
    };
    // Under the note, when one is attached: the checked date and place, or not checked.
    let text = if is_preference {
        match quote_of(hive, id)? {
            Some(q) => format!("{text}\n{}", quote_line(&q)),
            None => text,
        }
    } else {
        text
    };
    Ok((text, note))
}

/// The quote attached to `id`, if the hive knows one. An older hive that cannot answer
/// `quote_get` is treated as having none, as `replacements` treats it there.
pub(crate) fn quote_of(hive: &mut dyn Hive, id: i64) -> Result<Option<Quote>, ClientError> {
    match hive.call(Request::QuoteGet { id }) {
        Ok(value) => decode("quote", value),
        Err(ClientError::Hive(refusal)) if refusal.starts_with("malformed request") => Ok(None),
        Err(e) => Err(e),
    }
}

/// `quote (checked 2026-12-10, claude/<id> turn 14): "<words>"`, or `(not checked)`.
fn quote_line(q: &Quote) -> String {
    match q.checked {
        Some(ts) => format!(
            "quote (checked {}, {}/{} turn {}): \"{}\"",
            utc_date(ts),
            q.harness.as_deref().unwrap_or(""),
            q.session_id.as_deref().unwrap_or(""),
            q.turn_index.unwrap_or(0),
            q.text
        ),
        None => format!("quote (not checked): \"{}\"", q.text),
    }
}

/// `e`, said so that it is clear that `done` was done before it.
fn after(done: &str, missing: &str, e: ClientError) -> ClientError {
    let said = |why: String| format!("{done}, but {missing}: {why}");
    match e {
        ClientError::Hive(why) => ClientError::Hive(said(why)),
        ClientError::Unreachable(why) => ClientError::Unreachable(said(why)),
        e => e,
    }
}

/// Attaches `quote` to the note `id`, just saved as `line` says, and adds to `line` whether the
/// hive found the words.
pub(crate) fn with_quote(
    hive: &mut dyn Hive,
    id: i64,
    line: String,
    quote: String,
    harness: Option<String>,
    session: Option<String>,
) -> Result<String, ClientError> {
    let checked: QuoteReply = hive
        .call(Request::QuoteSet {
            id,
            quote,
            harness,
            session,
        })
        .and_then(|value| decode("quote", value))
        .map_err(|e| after(&line, "the quote is not attached", e))?;
    Ok(line + &quote_suffix(&checked))
}

/// Restores a forgotten memory and says so.
pub(crate) fn restore(hive: &mut dyn Hive, id: i64) -> Result<String, ClientError> {
    hive.call(Request::Restore { id }).map_err(|e| match e {
        ClientError::Hive(refusal) if refusal.starts_with("malformed request") => {
            ClientError::Hive(RESTORE_UNKNOWN.into())
        }
        e => e,
    })?;
    let done = format!("restored #{id}");
    let by = replacements(hive, id)
        .map_err(|e| after(&done, "what replaces it is not known", e))?
        .unwrap_or_default();
    // A memory replaced before (or while) it was forgotten comes back replaced:
    // without this line the restorer would look for it in recall and not find it.
    Ok(if by.is_empty() {
        done
    } else {
        format!(
            "{done}, which stays replaced by {}: recall shows the newer note",
            ids(&by)
        )
    })
}

/// The ids of the live memories that replaced `id` (those the caller may see), or `None` when
/// the hive does not know the question: one from before `replacements` existed answers
/// `malformed request`, and the memory itself can still be shown.
fn replacements(hive: &mut dyn Hive, id: i64) -> Result<Option<Vec<i64>>, ClientError> {
    match hive.call(Request::Replacements { id }) {
        Ok(value) => decode("replacements", value).map(Some),
        Err(ClientError::Hive(refusal)) if refusal.starts_with("malformed request") => Ok(None),
        Err(e) => Err(e),
    }
}

/// `#4, #9`.
pub(crate) fn ids(ids: &[i64]) -> String {
    let ids: Vec<String> = ids.iter().map(|id| format!("#{id}")).collect();
    ids.join(", ")
}

/// The data-only header, then one line per memory. Nothing at all when there are none.
pub(crate) fn listing(memories: &[Memory], empty: &'static str) -> Output {
    if memories.is_empty() {
        return Output::nothing(empty);
    }
    let mut out = String::from(HEADER);
    for memory in memories {
        out.push('\n');
        out.push_str(&line(memory));
    }
    Output::text(out)
}

/// `#7     web         2026-12-04 16 GB DDR4-3200 was $189.50`: id, trust, the day it was
/// written, and the start of its text, on one line whatever the text holds.
fn line(m: &Memory) -> String {
    format!(
        "#{:<5} {:<11} {} {}",
        m.id,
        m.trust.name(),
        utc_date(m.created),
        one_line(&m.text, LINE_TEXT_CHARS)
    )
}

/// `text` with every run of whitespace (newlines and tabs included) as one space, cut to `max`
/// characters with a trailing `…` when it was longer. Other control characters stay in; they
/// are made visible when the line is printed.
fn one_line(text: &str, max: usize) -> String {
    let plain = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if plain.chars().count() <= max {
        return plain;
    }
    let mut cut: String = plain.chars().take(max).collect();
    cut.push('…');
    cut
}

/// Unicode's format characters (category Cf, Unicode 16.0) as inclusive ranges: invisible, and
/// able to reorder or hide what is shown (bidi controls, zero-width characters, the byte order
/// mark). The tag block U+E0000 to U+E007F is whole, and U+2060 to U+206F takes in the
/// unassigned U+2065. Beyond Cf: the Variation Selectors Supplement (U+E0100 to U+E01EF),
/// invisible and able to carry bytes, and the line and paragraph separators (see `is_hidden`).
const FORMAT_CHARS: &[(u32, u32)] = &[
    (0x00AD, 0x00AD),
    (0x0600, 0x0605),
    (0x061C, 0x061C),
    (0x06DD, 0x06DD),
    (0x070F, 0x070F),
    (0x0890, 0x0891),
    (0x08E2, 0x08E2),
    (0x180E, 0x180E),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0xFEFF, 0xFEFF),
    (0xFFF9, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE007F),
    (0xE0100, 0xE01EF),
];

/// Whether a terminal could act on `c`, or `c` could hide or reorder what is around it.
/// Newlines and tabs are plain layout.
fn is_hidden(c: char) -> bool {
    if c == '\n' || c == '\t' {
        return false;
    }
    if c.is_control() {
        return true;
    }
    if matches!(c, '\u{2028}' | '\u{2029}') {
        return true;
    }
    let u = c as u32;
    !c.is_ascii() && FORMAT_CHARS.iter().any(|&(lo, hi)| lo <= u && u <= hi)
}

/// `text` with every control character (the C0 and C1 ones, DEL, carriage return included),
/// format character, tag character, supplementary variation selector and line or paragraph
/// separator written as a visible `\u{XXXX}`. Newlines and tabs stay.
/// The one filter between what the hive says and what is shown: the owner's terminal, and the
/// model reading `reqall mcp`'s results or the hook's brief.
pub fn sanitize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if is_hidden(c) {
            out.push_str(&format!("\\u{{{:04X}}}", c as u32));
        } else {
            out.push(c);
        }
    }
    out
}

pub(crate) fn put_stdout(text: &str) {
    crate::print_out(&sanitize(text));
}

pub(crate) fn put_stderr(text: &str) {
    let _ = write!(std::io::stderr().lock(), "{}", sanitize(text));
}

/// Prints a command-line usage error (or `--help`) as clap words it, tamed like everything
/// else (it echoes what was typed), and returns the status clap asks for.
pub fn usage(e: &clap::Error) -> ExitCode {
    let text = e.render().to_string();
    if e.use_stderr() {
        put_stderr(&text);
    } else {
        put_stdout(&text);
    }
    ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(EXIT_UNREACHABLE))
}

/// The exit status for a failed call.
pub fn exit_code(e: &ClientError) -> u8 {
    match e {
        ClientError::Hive(_) => EXIT_REFUSED,
        ClientError::Unreachable(_) | ClientError::Config(_) => EXIT_UNREACHABLE,
    }
}

/// Loads this machine's config, connects as the owner, runs `cmd` and prints the result.
pub fn run(cmd: Manual) -> ExitCode {
    match try_run(cmd) {
        Ok(output) => {
            if !output.stdout.is_empty() {
                put_stdout(&format!("{}\n", output.stdout));
            }
            if let Some(note) = output.note {
                put_stderr(&format!("{note}\n"));
            }
            ExitCode::SUCCESS
        }
        Err((code, message)) => {
            put_stderr(&format!("{message}\n"));
            ExitCode::from(code)
        }
    }
}

fn try_run(cmd: Manual) -> Result<Output, (u8, String)> {
    // A blind review seat reads nothing from the hive, whichever command it types.
    if crate::hook::blind() {
        return Err((EXIT_REFUSED, crate::hook::BLIND.to_owned()));
    }
    // A usage error, before any config is loaded: exit 2, like other bad invocations.
    if let Manual::Remember {
        kind,
        quote: Some(_),
        ..
    } = &cmd
        && *kind != KindArg::Preference
    {
        return Err((
            EXIT_UNREACHABLE,
            "--quote goes only with a preference: add --kind preference".into(),
        ));
    }
    if matches!(cmd, Manual::Handoff { .. })
        && crate::opener::current() == crate::opener::Opener::Agent
    {
        return Err((EXIT_REFUSED, crate::opener::REPORT_TO_PARENT.to_owned()));
    }
    if let Manual::Brief { scope, message } = &cmd {
        if crate::opener::current() == crate::opener::Opener::Agent {
            return Err((EXIT_REFUSED, crate::opener::BRIEF_FOR_OWNER.to_owned()));
        }
        let has_scope = scope.as_ref().is_some_and(|s| !s.trim().is_empty());
        let has_message = message.as_ref().is_some_and(|s| !s.trim().is_empty());
        if !has_scope && !has_message {
            return Err((
                EXIT_UNREACHABLE,
                "a brief needs a scope or a message".into(),
            ));
        }
    }
    let fail = |e: ClientError| (exit_code(&e), e.to_string());
    let (cfg, tokens) =
        config::load().map_err(|e| (EXIT_UNREACHABLE, format!("reqall config: {e}")))?;
    let (principal, session) =
        acting_as(&cfg, &tokens, &|key| std::env::var(key).ok()).map_err(fail)?;
    let mut client = Client::connect(&cfg, &tokens, principal)
        .map_err(fail)?
        .with_session(session);
    execute(&mut client, cmd, unix_now()).map_err(fail)
}

/// What an agent harness puts in the environment of the commands its agent runs.
const AGENT_SESSION_VARS: [&str; 12] = [
    "T3CODE_THREAD_ID",
    "CLAUDECODE",
    "CLAUDE_CODE_SESSION_ID",
    "AI_AGENT",
    "CODEX_THREAD_ID",
    "CODEX_SANDBOX",
    "GEMINI_CLI",
    "ANTIGRAVITY_AGENT",
    "ANTIGRAVITY_CONVERSATION_ID",
    "CURSOR_AGENT",
    "OPENCODE",
    "OMPCODE",
];

/// Who the manual commands act as, and the session to record with a write.
///
/// At the owner's own terminal: the owner. Inside an agent's session the command is typed by
/// the agent, so it acts as the agent, exactly as the MCP tools would. Otherwise an agent that
/// reaches for the CLI (when its MCP server is down, say) would write owner-trust notes,
/// which the prompt snapshot then presents as the owner's own words, and would read every
/// agent's private notes.
///
/// Not every harness says that it runs the command. One with no terminal at all is an agent's
/// too, whose harness is not known, unless `REQALL_PRINCIPAL` says otherwise.
///
/// `REQALL_PRINCIPAL` names the principal outright. `REQALL_PRINCIPAL=owner` is how an agent
/// carries out an owner-only step (`rescope`, or a `restore` only the owner may do) the owner
/// asked for: one visible word in the command, not a default.
///
/// An agent's session is the one its harness names (see `session_from_env`). The owner's is
/// `REQALL_SESSION` alone: a write in the owner's name is not the agent's session speaking,
/// and an owner-trust handoff there is one that session could not replace.
pub(crate) fn acting_as(
    cfg: &Config,
    tokens: &Tokens,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<(Principal, Option<String>), ClientError> {
    let set = |key: &str| {
        env(key)
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    };
    let principal = match set("REQALL_PRINCIPAL") {
        Some(raw) => Principal::from_model_name(&raw)
            .ok_or_else(|| ClientError::Config(format!("invalid REQALL_PRINCIPAL {raw:?}")))?,
        None if in_agent_session(env) => {
            return crate::mcp::agent_session_principal(cfg, tokens, None);
        }
        None if !at_a_terminal() => Principal::parse("agent").expect("a valid name"),
        None => Principal::owner(),
    };
    let session = crate::mcp::session_from_env(&|key| {
        env(key).filter(|_| key == "REQALL_SESSION" || !principal.is_owner())
    });
    Ok((principal, session))
}

/// Whether a person may be typing: a pipe can take the place of one or two of these, not of all.
fn at_a_terminal() -> bool {
    io::stdin().is_terminal() || io::stdout().is_terminal() || io::stderr().is_terminal()
}

/// Whether the command runs inside an agent's session: one of the variables an agent harness
/// sets is there and not blank.
pub(crate) fn in_agent_session(env: &dyn Fn(&str) -> Option<String>) -> bool {
    AGENT_SESSION_VARS
        .iter()
        .any(|key| env(key).is_some_and(|v| !v.trim().is_empty()))
}

/// How much of a failed command's stderr an error message quotes.
const MAX_SAID_CHARS: usize = 400;

/// Where `reqall token add` mints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MintAt {
    /// In this machine's tokens file: the hive reads it (its socket is on this machine).
    Here,
    /// On the hive's machine, over ssh. The hive reads only its own tokens file, so a token
    /// minted in this machine's copy would be one the hive never accepts.
    Hive { host: String },
}

/// Decides from this machine's config (as [`config::load_config_from`] answers) where tokens
/// are minted. A config that is there but unreadable is an error: it would be a guess.
pub(crate) fn mint_at(config: Result<Config, ConfigError>) -> Result<MintAt, String> {
    match config {
        Ok(cfg) => match Transport::parse(&cfg.hive)? {
            Transport::Unix(_) => Ok(MintAt::Here),
            Transport::Ssh { host } => Ok(MintAt::Hive { host }),
        },
        Err(e) => Err(e.to_string()),
    }
}

/// `name: its writes carry <trust> trust`, one line per principal, and a warning when any is
/// at agent trust: the trust comes from the name alone, so a local model minted under a name
/// the hive does not know as local would write with a cloud agent's trust.
fn trust_lines(principals: &[&Principal]) -> String {
    let mut out = String::new();
    for p in principals {
        out.push_str(&format!(
            "\n{}: its writes carry {} trust",
            p.name(),
            p.trust().name()
        ));
    }
    if principals.iter().any(|p| p.trust() == Trust::Agent) {
        out.push_str(
            "\nagent trust is the cloud agents' level, given to every name without a local-model prefix: a local model needs a name with one (such as local-) to be held at local-model trust",
        );
    }
    out
}

/// Mints, in the tokens file at `path`, a token for each of `principals` that has none, and
/// says which were new and the trust their writes carry. Never the tokens themselves.
pub(crate) fn token_add_here(path: &Path, principals: &[Principal]) -> Result<String, String> {
    let added = Tokens::ensure_principals(path, principals).map_err(|e| e.to_string())?;
    if added.is_empty() {
        return Ok("all requested principals already have tokens".into());
    }
    let names: Vec<&str> = added.iter().map(Principal::name).collect();
    let added: Vec<&Principal> = added.iter().collect();
    Ok(format!(
        "minted 256-bit tokens in {} for: {}{}",
        path.display(),
        names.join(", "),
        trust_lines(&added)
    ))
}

/// Mints on the hive's machine and makes the tokens file at `path` a copy of the hive's.
/// `remote` builds the command that runs its words on `host` ([`ssh_run`], outside tests).
///
/// The hive's file is read into memory, checked to be a tokens file that holds every
/// requested principal, and only then written over `path` (a new file renamed into place,
/// mode 0600), so a failed or half-done hop leaves the local copy as it was. Nothing read from
/// it is printed or put in an error.
pub(crate) fn token_add_on_hive(
    path: &Path,
    host: &str,
    principals: &[Principal],
    remote: &dyn Fn(&[&str]) -> Command,
) -> Result<String, String> {
    // What this machine had, to say afterwards what is new here. A copy that cannot be read
    // is replaced like a missing one.
    let before = Tokens::load(path).ok();

    let mut mint = vec!["reqall", "token", "add"];
    mint.extend(principals.iter().map(Principal::name));
    run_remote(remote(&mint), host, "reqall token add")?;

    // Before the hive's file is read, so that the copy read last is the one that stays.
    let held = Tokens::lock(path).map_err(|e| e.to_string())?;
    let copied = run_remote(
        remote(&["reqall", "token", "export"]),
        host,
        "reading its tokens file",
    )?;
    let unchanged = "this machine's tokens file is unchanged";
    let text = String::from_utf8(copied)
        .map_err(|_| format!("the tokens file on {host} is not text; {unchanged}"))?;
    let tokens = Tokens::parse(&text)
        .map_err(|why| format!("the tokens file on {host} is not valid ({why}); {unchanged}"))?;
    if let Some(missing) = principals.iter().find(|p| tokens.get(p).is_none()) {
        return Err(format!(
            "the hive on {host} has no token for {} after minting; {unchanged}",
            missing.name()
        ));
    }
    tokens.save(path, &held).map_err(|e| e.to_string())?;

    let had = |p: &Principal| before.as_ref().and_then(|b| b.get(p)) == tokens.get(p);
    let (old, new): (Vec<&Principal>, Vec<&Principal>) = principals.iter().partition(|p| had(p));
    let mut out = format!(
        "{} is now a copy of the hive's tokens file on {host} ({} principals)",
        path.display(),
        tokens.principals().count()
    );
    if !old.is_empty() {
        let names: Vec<&str> = old.iter().map(|p| p.name()).collect();
        out.push_str(&format!(
            "\nalready had the hive's token for: {}",
            names.join(", ")
        ));
    }
    if !new.is_empty() {
        let names: Vec<&str> = new.iter().map(|p| p.name()).collect();
        out.push_str(&format!("\nnew here: {}", names.join(", ")));
        out.push_str(&trust_lines(&new));
    }
    Ok(out)
}

/// Runs one command on the hive's machine and returns its stdout. A failure is described by
/// what the command said on stderr, never by its stdout (which may be the tokens file).
fn run_remote(mut cmd: Command, host: &str, what: &str) -> Result<Vec<u8>, String> {
    let out = cmd
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("hive unreachable: ssh {host}: {e}"))?;
    if out.status.success() {
        return Ok(out.stdout);
    }
    let said: String = String::from_utf8_lossy(&out.stderr)
        .trim()
        .chars()
        .take(MAX_SAID_CHARS)
        .collect();
    // ssh itself exits 255 when it cannot connect; anything else is the far command's status.
    Err(if out.status.code() == Some(255) {
        format!("hive unreachable: ssh {host}: {said}")
    } else {
        format!("{what} on {host} failed: {said}")
    })
}

/// Runs `reqall token list|add` (never prints secret values). `list` reads this machine's
/// `tokens.toml`; `add` mints where the hive will see it (see [`mint_at`]).
pub fn run_token(cmd: TokenCmd) -> ExitCode {
    let dir = match config::config_dir() {
        Ok(d) => d,
        Err(e) => {
            put_stderr(&format!("reqall config: {e}\n"));
            return ExitCode::from(EXIT_UNREACHABLE);
        }
    };
    // Where the config cannot be read, `add` says so itself, and `list` shows the named hive's.
    let managed = config::load_config_from(&dir).is_ok_and(|cfg| cfg.managed);
    let path = match config::tokens_path(&dir, managed) {
        Ok(path) => path,
        Err(e) => {
            put_stderr(&format!("reqall config: {e}\n"));
            return ExitCode::from(EXIT_UNREACHABLE);
        }
    };
    match cmd {
        TokenCmd::List => match Tokens::load(&path) {
            Ok(tokens) => {
                let mut lines = Vec::new();
                for p in tokens.principals() {
                    lines.push(format!("{:<36} {}", p.name(), p.trust().name()));
                }
                if lines.is_empty() {
                    put_stderr("no principals configured\n");
                } else {
                    put_stdout(&format!("{}\n", lines.join("\n")));
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                put_stderr(&format!("reqall token: {e}\n"));
                ExitCode::from(EXIT_UNREACHABLE)
            }
        },
        // The file, wherever this machine keeps it: only this side knows.
        TokenCmd::Export if io::stdout().is_terminal() => {
            put_stderr("reqall token: these are secrets, and not for a terminal\n");
            ExitCode::from(EXIT_REFUSED)
        }
        TokenCmd::Export => {
            // Loaded first, which checks who else can read it.
            let read = Tokens::load(&path).map_err(|e| e.to_string());
            match read.and_then(|_| std::fs::read(&path).map_err(|e| e.to_string())) {
                Ok(text) if io::stdout().write_all(&text).is_ok() => ExitCode::SUCCESS,
                Ok(_) => ExitCode::from(EXIT_UNREACHABLE),
                Err(e) => {
                    put_stderr(&format!("reqall token: {e}\n"));
                    ExitCode::from(EXIT_UNREACHABLE)
                }
            }
        }
        TokenCmd::Add { principals } => {
            let mut parsed = Vec::with_capacity(principals.len());
            for raw in &principals {
                match Principal::from_model_name(raw) {
                    Some(p) => parsed.push(p),
                    None => {
                        put_stderr(&format!("reqall token: invalid principal {raw:?}\n"));
                        return ExitCode::from(EXIT_REFUSED);
                    }
                }
            }
            let done = match mint_at(config::load_config_from(&dir)) {
                Ok(MintAt::Here) => token_add_here(&path, &parsed),
                Ok(MintAt::Hive { host }) => {
                    token_add_on_hive(&path, &host, &parsed, &|words| ssh_run(&host, words))
                }
                Err(e) => Err(e),
            };
            match done {
                Ok(said) => {
                    put_stdout(&format!("{said}\n"));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    put_stderr(&format!("reqall token: {e}\n"));
                    ExitCode::from(EXIT_UNREACHABLE)
                }
            }
        }
    }
}

pub(crate) fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqall_core::{Author, Trust};
    use serde_json::json;

    /// Answers each request with the next scripted reply and remembers what it was asked.
    struct Scripted {
        replies: Vec<Result<Value, ClientError>>,
        asked: Vec<Request>,
    }

    impl Scripted {
        fn new(reply: Result<Value, ClientError>) -> Scripted {
            Scripted::script(vec![reply])
        }

        /// Answers the requests in order, one reply each.
        fn script(replies: Vec<Result<Value, ClientError>>) -> Scripted {
            Scripted {
                replies,
                asked: Vec::new(),
            }
        }
    }

    impl Hive for Scripted {
        fn call(&mut self, req: Request) -> Result<Value, ClientError> {
            self.asked.push(req);
            self.replies.remove(0)
        }
    }

    fn memory(id: i64, text: &str) -> Memory {
        Memory {
            id,
            text: text.into(),
            kind: Kind::Fact,
            tags: vec![],
            scope: None,
            author: Author {
                principal: Principal::owner(),
                machine: "rack".into(),
                session: None,
            },
            source: "conversation".into(),
            trust: Trust::Owner,
            // 2026-12-04 07:33:20 UTC
            created: 1_796_369_600,
            updated: 1_796_369_600,
            supersedes: None,
            review_by: None,
            deleted: false,
            private: false,
        }
    }

    fn remember_cmd() -> Manual {
        Manual::Remember {
            text: "The hive runs on the Acer".into(),
            kind: KindArg::SourceNote,
            source: "https://example.com/acer".into(),
            tags: vec!["hive".into(), "acer".into()],
            scope: Some("reqall".into()),
            supersedes: Some(4),
            private: true,
            quote: None,
            quote_harness: None,
            quote_session: None,
        }
    }

    #[test]
    fn remember_sends_every_field_untainted() {
        let mut hive = Scripted::new(Ok(json!({"id": 9, "duplicate": false, "trust": "web"})));
        let out = execute(&mut hive, remember_cmd(), 0).unwrap();
        assert_eq!(out.stdout, "saved #9 (trust web)");
        assert_eq!(
            hive.asked,
            [Request::Remember {
                memory: NewMemory {
                    text: "The hive runs on the Acer".into(),
                    kind: Kind::SourceNote,
                    tags: vec!["hive".into(), "acer".into()],
                    scope: Some("reqall".into()),
                    source: "https://example.com/acer".into(),
                    supersedes: Some(4),
                    private: true,
                },
                tainted: false,
            }]
        );
    }

    #[test]
    fn a_duplicate_is_reported_as_one() {
        let mut hive = Scripted::new(Ok(json!({"id": 3, "duplicate": true, "trust": "owner"})));
        let out = execute(&mut hive, remember_cmd(), 0).unwrap();
        assert_eq!(out.stdout, "already saved as #3 (trust owner)");
    }

    #[test]
    fn forget_is_not_web_tainted() {
        let mut hive = Scripted::new(Ok(json!({"forgotten": 5})));
        let out = execute(&mut hive, Manual::Forget { id: 5 }, 0).unwrap();
        assert_eq!(out.stdout, "forgot #5");
        assert_eq!(
            hive.asked,
            [Request::Forget {
                id: 5,
                tainted: false
            }]
        );

        // The chain behind the forgotten note is named, oldest first as the hive answers.
        let mut hive = Scripted::new(Ok(json!({"forgotten": 5, "with": [2, 3]})));
        let out = execute(&mut hive, Manual::Forget { id: 5 }, 0).unwrap();
        assert_eq!(out.stdout, "forgot #5 and the replaced #2, #3 behind it");
    }

    #[test]
    fn recall_takes_the_default_k_unless_told() {
        let cmd = |k| Manual::Recall {
            query: "ddr4".into(),
            scope: Some("pc".into()),
            k,
        };
        let mut hive = Scripted::new(Ok(json!([])));
        let out = execute(&mut hive, cmd(None), 0).unwrap();
        assert!(out.stdout.contains("No matching notes"));
        let mut want = RecallQuery::new("ddr4");
        want.scope = Some("pc".into());
        assert_eq!(
            hive.asked,
            [Request::Recall {
                query: want.clone()
            }]
        );

        let mut hive = Scripted::new(Ok(json!([])));
        execute(&mut hive, cmd(Some(2)), 0).unwrap();
        want.k = 2;
        assert_eq!(hive.asked, [Request::Recall { query: want }]);
    }

    #[test]
    fn show_labels_a_memory_past_its_review_date() {
        let mut m = memory(7, "old news");
        m.review_by = Some(1_798_934_400); // 2027-01-03
        let reply = serde_json::to_value(&m).unwrap();
        let shown = |now| {
            let mut hive = Scripted::script(vec![Ok(reply.clone()), Ok(json!([]))]);
            execute(&mut hive, Manual::Show { id: 7 }, now)
                .unwrap()
                .stdout
        };
        assert!(shown(1_798_934_401).contains("stale since 2027-01-03"));
        assert!(!shown(1_798_934_399).contains("stale"));
    }

    #[test]
    fn show_asks_what_replaced_the_memory_and_says_so_before_the_note() {
        let note = serde_json::to_value(memory(635, "the hive listens on port 80")).unwrap();
        let mut hive = Scripted::script(vec![Ok(note.clone()), Ok(json!([722, 730]))]);
        let out = execute(&mut hive, Manual::Show { id: 635 }, 0).unwrap();
        assert_eq!(
            hive.asked,
            [Request::Show { id: 635 }, Request::Replacements { id: 635 }]
        );
        assert_eq!(
            out.stdout,
            format!(
                "{HEADER}\n\n#635 was replaced by #722, #730. It is kept as history: read the newer \
                 note, and do not build on this one.\n\n```memory id=635 trust=owner kind=fact \
                 author=owner@rack source=conversation created=2026-12-04\n\u{2502} the hive listens \
                 on port 80\n```"
            )
        );
        assert_eq!(out.note, None);

        // Nothing replaced it: the note alone, exactly as recall renders it.
        let mut hive = Scripted::script(vec![Ok(note.clone()), Ok(json!([]))]);
        let out = execute(&mut hive, Manual::Show { id: 635 }, 0).unwrap();
        let alone = render(&[Recalled {
            memory: memory(635, "the hive listens on port 80"),
            stale: false,
        }]);
        assert_eq!((out.stdout.as_str(), out.note), (alone.as_str(), None));
    }

    #[test]
    fn show_still_prints_the_note_when_an_older_hive_cannot_say_what_replaced_it() {
        let note = serde_json::to_value(memory(7, "old news")).unwrap();
        let old_hive = "malformed request: unknown variant `replacements`, expected one of `ping`";
        let mut hive = Scripted::script(vec![
            Ok(note.clone()),
            Err(ClientError::Hive(old_hive.into())),
        ]);
        let out = execute(&mut hive, Manual::Show { id: 7 }, 0).unwrap();
        assert!(out.stdout.contains("\u{2502} old news"), "{}", out.stdout);
        assert!(!out.stdout.contains("replaced"), "{}", out.stdout);
        // Not knowing is said, on stderr, not passed off as "nothing replaced it".
        assert_eq!(out.note, Some(REPLACEMENTS_UNKNOWN));

        // Any other failure of the second question is a failure of `show`.
        let mut hive = Scripted::script(vec![
            Ok(note.clone()),
            Err(ClientError::Hive(
                "internal error: the store is locked".into(),
            )),
        ]);
        assert!(matches!(
            execute(&mut hive, Manual::Show { id: 7 }, 0),
            Err(ClientError::Hive(_))
        ));
        let mut hive = Scripted::script(vec![
            Ok(note),
            Err(ClientError::Unreachable("ssh notebook: gone".into())),
        ]);
        assert!(matches!(
            execute(&mut hive, Manual::Show { id: 7 }, 0),
            Err(ClientError::Unreachable(_))
        ));
    }

    #[test]
    fn restore_asks_the_hive_and_says_when_the_memory_comes_back_replaced() {
        let mut hive = Scripted::script(vec![Ok(json!({"restored": 5})), Ok(json!([]))]);
        let out = execute(&mut hive, Manual::Restore { id: 5 }, 0).unwrap();
        assert_eq!(out.stdout, "restored #5");
        assert_eq!(
            hive.asked,
            [Request::Restore { id: 5 }, Request::Replacements { id: 5 }]
        );

        let mut hive = Scripted::script(vec![Ok(json!({"restored": 5})), Ok(json!([9]))]);
        let out = execute(&mut hive, Manual::Restore { id: 5 }, 0).unwrap();
        assert_eq!(
            out.stdout,
            "restored #5, which stays replaced by #9: recall shows the newer note"
        );

        // A hive from before `restore` does not know the word. Its own answer ("malformed
        // request: unknown variant...") reads like a bug in this command, so say what it is.
        let old_hive = "malformed request: unknown variant `restore`, expected one of `ping`";
        let mut hive = Scripted::new(Err(ClientError::Hive(old_hive.into())));
        let e = execute(&mut hive, Manual::Restore { id: 5 }, 0).unwrap_err();
        assert_eq!(
            (exit_code(&e), e.to_string().as_str()),
            (
                1,
                "this hive is too old to restore a memory: update reqall on the hive's machine"
            )
        );

        // The hive's refusal (not the owner, nothing forgotten under that id) is passed on,
        // and nothing more is asked.
        let mut hive = Scripted::new(Err(ClientError::Hive("not found".into())));
        let e = execute(&mut hive, Manual::Restore { id: 5 }, 0).unwrap_err();
        assert_eq!((exit_code(&e), e.to_string().as_str()), (1, "not found"));
        assert_eq!(hive.asked.len(), 1);
    }

    /// Each asks the hive twice. When only the second question fails, the first is done, and
    /// an error that does not say so reads as if nothing had been.
    #[test]
    fn a_save_or_restore_that_was_done_says_so_when_the_next_question_fails() {
        let saved = json!({"id": 5, "duplicate": false, "trust": "agent"});
        let remember = || Manual::Remember {
            text: "Prefers tabs".into(),
            kind: KindArg::Preference,
            tags: vec![],
            scope: None,
            source: "conversation".into(),
            supersedes: None,
            private: false,
            quote: Some("tabs".into()),
            quote_harness: None,
            quote_session: None,
        };
        let refused = || ClientError::Hive("the quote was refused: it is short".into());
        let gone = || ClientError::Unreachable("ssh notebook: gone".into());
        for (cmd, first, error, said) in [
            (
                remember(),
                &saved,
                refused(),
                "saved #5 (trust agent), but the quote is not attached: the quote was refused: it is short",
            ),
            (
                remember(),
                &saved,
                gone(),
                "hive unreachable: saved #5 (trust agent), but the quote is not attached: ssh notebook: gone",
            ),
            (
                Manual::Restore { id: 5 },
                &json!({"restored": 5}),
                gone(),
                "hive unreachable: restored #5, but what replaces it is not known: ssh notebook: gone",
            ),
        ] {
            let code = exit_code(&error);
            let mut hive = Scripted::script(vec![Ok(first.clone()), Err(error)]);
            let e = execute(&mut hive, cmd, 0).unwrap_err();
            assert_eq!((exit_code(&e), e.to_string().as_str()), (code, said));
        }
    }

    #[test]
    fn rescope_moves_the_named_memories_and_says_how_far_it_got_when_refused() {
        let cmd = |to: Option<&str>, from: Option<&str>, ids: &[i64]| Manual::Rescope {
            to: to.map(str::to_owned),
            global: to.is_none(),
            from: from.map(str::to_owned),
            ids: ids.to_vec(),
        };
        let mut hive =
            Scripted::script(vec![Ok(json!({"rescoped": 5})), Ok(json!({"rescoped": 9}))]);
        let out = execute(&mut hive, cmd(Some("cloak"), None, &[5, 9]), 0).unwrap();
        assert_eq!(out.stdout, "moved 2 memories to scope cloak");
        assert_eq!(
            hive.asked,
            [
                Request::Rescope {
                    id: 5,
                    scope: Some("cloak".into())
                },
                Request::Rescope {
                    id: 9,
                    scope: Some("cloak".into())
                },
            ]
        );

        let mut hive = Scripted::script(vec![Ok(json!({"rescoped": 5}))]);
        let out = execute(&mut hive, cmd(None, None, &[5]), 0).unwrap();
        assert_eq!(out.stdout, "moved 1 memory to no scope (global)");
        assert_eq!(hive.asked, [Request::Rescope { id: 5, scope: None }]);

        // The second is refused: the first stays moved, and the answer says so.
        let mut hive = Scripted::script(vec![
            Ok(json!({"rescoped": 5})),
            Err(ClientError::Hive(
                "not found: there is no such memory".into(),
            )),
        ]);
        let e = execute(&mut hive, cmd(Some("cloak"), None, &[5, 9, 12]), 0).unwrap_err();
        assert_eq!(
            (exit_code(&e), e.to_string().as_str()),
            (
                1,
                "#9: not found: there is no such memory (moved 1 of 3 to scope cloak before this)"
            )
        );
        assert_eq!(hive.asked.len(), 2, "nothing is asked after a refusal");

        let old_hive = "malformed request: unknown variant `rescope`, expected one of `ping`";
        let mut hive = Scripted::new(Err(ClientError::Hive(old_hive.into())));
        let e = execute(&mut hive, cmd(Some("cloak"), None, &[5]), 0).unwrap_err();
        assert!(e.to_string().contains("too old to move a memory"), "{e}");
    }

    #[test]
    fn rescope_from_a_scope_moves_every_live_note_in_it() {
        let listed = vec![memory(31, "first"), memory(30, "second")];
        let mut hive = Scripted::script(vec![
            Ok(serde_json::to_value(&listed).unwrap()),
            Ok(json!({"rescoped": 31})),
            Ok(json!({"rescoped": 30})),
        ]);
        let cmd = Manual::Rescope {
            to: Some("t3".into()),
            global: false,
            from: Some("t3-code".into()),
            ids: vec![],
        };
        let out = execute(&mut hive, cmd, 0).unwrap();
        assert_eq!(out.stdout, "moved 2 memories to scope t3");
        assert!(matches!(
            &hive.asked[0],
            Request::List { scope: Some(s), before: None, .. } if s == "t3-code"
        ));
        assert_eq!(hive.asked.len(), 3);

        // An empty scope moves nothing and asks for nothing more.
        let mut hive = Scripted::script(vec![Ok(json!([]))]);
        let cmd = Manual::Rescope {
            to: Some("t3".into()),
            global: false,
            from: Some("nothing-here".into()),
            ids: vec![],
        };
        let out = execute(&mut hive, cmd, 0).unwrap();
        assert_eq!(hive.asked.len(), 1);
        assert!(out.stdout.is_empty(), "{:?}", out.stdout);
    }

    #[test]
    fn a_limit_over_one_answer_reads_the_hive_in_pages() {
        // 1000 memories fill one answer; the listing reads on from the last one.
        let page: Vec<Memory> = (0..reqall_core::MAX_LIST as i64)
            .map(|n| {
                let mut m = memory(5_000 - n, "a note");
                m.created -= n;
                m
            })
            .collect();
        let last = page.last().unwrap().clone();
        let mut older = memory(3, "the oldest note");
        older.created = last.created - 1;
        let mut hive = Scripted::script(vec![Ok(json!(page)), Ok(json!([older]))]);
        let list = Manual::List {
            scope: Some("pc".into()),
            limit: 1_500,
        };
        let out = execute(&mut hive, list, 0).unwrap();
        assert_eq!(
            out.stdout.lines().count(),
            1 + 1_001,
            "the header, then every memory"
        );
        assert!(
            out.stdout.ends_with("the oldest note"),
            "the oldest is last"
        );
        assert_eq!(
            hive.asked,
            [
                Request::List {
                    scope: Some("pc".into()),
                    limit: reqall_core::MAX_LIST,
                    before: None,
                },
                Request::List {
                    scope: Some("pc".into()),
                    limit: reqall_core::MAX_LIST,
                    before: Some(reqall_core::ListCursor::after(&last)),
                },
            ]
        );
    }

    #[test]
    fn lines_hold_id_trust_date_and_the_start_of_the_text() {
        let mut web = memory(12, "16 GB DDR4-3200 was $189.50");
        web.trust = Trust::Web;
        assert_eq!(
            line(&web),
            "#12    web         2026-12-04 16 GB DDR4-3200 was $189.50"
        );
        let mut local = memory(3, "x");
        local.trust = Trust::LocalModel;
        assert_eq!(line(&local), "#3     local-model 2026-12-04 x");
    }

    #[test]
    fn a_listing_starts_with_the_data_header() {
        let mut hive = Scripted::new(Ok(json!([memory(1, "one"), memory(2, "two")])));
        let out = execute(
            &mut hive,
            Manual::List {
                scope: None,
                limit: 20,
            },
            0,
        )
        .unwrap();
        let lines: Vec<&str> = out.stdout.lines().collect();
        assert_eq!(lines.len(), 3, "{}", out.stdout);
        assert_eq!(lines[0], reqall_core::render::HEADER);
        assert!(lines[1].starts_with("#1 ") && lines[2].starts_with("#2 "));
        assert_eq!(out.note, None);
        // Nothing to list: no header either.
        let mut hive = Scripted::new(Ok(json!([])));
        let out = execute(
            &mut hive,
            Manual::List {
                scope: None,
                limit: 20,
            },
            0,
        )
        .unwrap();
        assert_eq!(out.stdout, "");
    }

    #[test]
    fn sanitize_keeps_text_newlines_and_tabs() {
        for plain in [
            "plain ASCII, `fences`, {braces} and \\ backslashes",
            "line one\n\tline two\n",
            "café, naïve, 日本語, русский, ✓, 🦀, ½",
            "",
        ] {
            assert_eq!(sanitize(plain), plain);
        }
    }

    #[test]
    fn sanitize_shows_every_control_and_format_character() {
        let cases = [
            ('\u{0}', "\\u{0000}"),
            ('\u{7}', "\\u{0007}"),
            ('\u{8}', "\\u{0008}"),
            ('\r', "\\u{000D}"),
            ('\u{1b}', "\\u{001B}"),
            ('\u{7f}', "\\u{007F}"),
            ('\u{80}', "\\u{0080}"),
            ('\u{85}', "\\u{0085}"),
            ('\u{9b}', "\\u{009B}"),
            ('\u{9d}', "\\u{009D}"),
            ('\u{9f}', "\\u{009F}"),
            ('\u{ad}', "\\u{00AD}"),
            ('\u{61c}', "\\u{061C}"),
            ('\u{200b}', "\\u{200B}"),
            ('\u{200d}', "\\u{200D}"),
            ('\u{200e}', "\\u{200E}"),
            ('\u{200f}', "\\u{200F}"),
            ('\u{202a}', "\\u{202A}"),
            ('\u{202e}', "\\u{202E}"),
            ('\u{2060}', "\\u{2060}"),
            ('\u{2066}', "\\u{2066}"),
            ('\u{2069}', "\\u{2069}"),
            ('\u{feff}', "\\u{FEFF}"),
            ('\u{e0001}', "\\u{E0001}"),
            ('\u{e0041}', "\\u{E0041}"),
            ('\u{e007f}', "\\u{E007F}"),
            // Variation Selectors Supplement: invisible, and enough of them carry bytes.
            ('\u{e0100}', "\\u{E0100}"),
            ('\u{e01ef}', "\\u{E01EF}"),
            // Line and paragraph separators: a reader may take either as a line break.
            ('\u{2028}', "\\u{2028}"),
            ('\u{2029}', "\\u{2029}"),
        ];
        for (raw, shown) in cases {
            assert_eq!(
                sanitize(&format!("a{raw}b")),
                format!("a{shown}b"),
                "{raw:?}"
            );
        }
        // The OSC 52 clipboard write, whole.
        assert_eq!(
            sanitize("x\u{1b}]52;c;aGk=\u{7}y"),
            "x\\u{001B}]52;c;aGk=\\u{0007}y"
        );
    }

    #[test]
    fn the_format_table_is_sorted_and_apart() {
        assert!(FORMAT_CHARS.iter().all(|(lo, hi)| lo <= hi));
        assert!(FORMAT_CHARS.windows(2).all(|w| w[0].1 < w[1].0));
    }

    #[test]
    fn one_line_flattens_and_cuts() {
        // Whitespace of every kind becomes one space; other characters are left for `sanitize`.
        assert_eq!(
            one_line("a\n\n b\t\u{1b}[0m c\r\u{2028}d", 80),
            "a b \u{1b}[0m c d"
        );
        assert_eq!(one_line("abc", 3), "abc");
        assert_eq!(one_line("abcd", 3), "abc…");
        // Characters, not bytes.
        assert_eq!(one_line("ééééé", 4), "éééé…");
        assert_eq!(one_line("  \n ", 80), "");
    }

    #[test]
    fn an_empty_listing_prints_nothing_and_says_why_on_stderr() {
        let mut hive = Scripted::new(Ok(json!([])));
        let out = execute(&mut hive, Manual::Stale, 0).unwrap();
        assert_eq!(out.stdout, "");
        assert!(out.note.is_some());
    }

    #[test]
    fn a_reply_of_the_wrong_shape_is_not_a_crash() {
        let mut hive = Scripted::new(Ok(json!({"nope": 1})));
        let e = execute(&mut hive, Manual::Stale, 0).unwrap_err();
        assert!(matches!(e, ClientError::Unreachable(_)), "{e:?}");
        assert!(e.to_string().contains("unexpected answer to stale"), "{e}");
    }

    #[test]
    fn errors_pass_through_with_their_exit_codes() {
        let mut hive = Scripted::new(Err(ClientError::Hive("refused: no".into())));
        let e = execute(&mut hive, Manual::Forget { id: 1 }, 0).unwrap_err();
        assert_eq!((exit_code(&e), e.to_string().as_str()), (1, "refused: no"));
        assert_eq!(exit_code(&ClientError::Unreachable("x".into())), 2);
        assert_eq!(exit_code(&ClientError::Config("x".into())), 2);
    }

    fn config(hive: &str) -> Config {
        Config {
            machine: "rack".into(),
            hive: hive.into(),
            managed: false,
            project_roots: Vec::new(),
            index_sessions: false,
            keep_transcripts: false,
        }
    }

    fn principal(name: &str) -> Principal {
        Principal::parse(name).unwrap()
    }

    #[test]
    fn tokens_are_minted_where_the_hive_reads_them() {
        // On the hive's own machine the hive is a socket: its tokens file is this one.
        assert_eq!(
            mint_at(Ok(config("unix:/run/user/1000/reqall/hive.sock"))),
            Ok(MintAt::Here)
        );
        // Anywhere else the hive is across ssh and reads its own file, not this machine's.
        assert_eq!(
            mint_at(Ok(config("ssh:notebook"))),
            Ok(MintAt::Hive {
                host: "notebook".into()
            })
        );
        // The installer mints before it writes a config.
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            mint_at(config::load_config_from(dir.path())),
            Ok(MintAt::Here)
        );
        // A config that is there but cannot be used is an error, not a guess.
        std::fs::write(dir.path().join(config::CONFIG_FILE), "machine = \n").unwrap();
        let e = mint_at(config::load_config_from(dir.path())).unwrap_err();
        assert!(e.contains("config.toml"), "{e}");
        assert!(mint_at(Ok(config("tcp:1.2.3.4"))).is_err());
    }

    #[test]
    fn new_tokens_are_listed_with_the_trust_their_writes_carry() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.toml");
        let asked = [
            principal("owner"),
            principal("hermes-9b"),
            principal("local-hermes-9b"),
            principal("gemma"),
        ];
        let said = token_add_here(&path, &asked).unwrap();
        let lines: Vec<&str> = said.lines().collect();
        assert_eq!(
            lines[0],
            format!(
                "minted 256-bit tokens in {} for: owner, hermes-9b, local-hermes-9b, gemma",
                path.display()
            )
        );
        assert_eq!(
            lines[1..5],
            [
                "owner: its writes carry owner trust",
                // A local model under a name the hive does not know as local: this line and
                // the warning under the list are the owner's chance to see it.
                "hermes-9b: its writes carry agent trust",
                "local-hermes-9b: its writes carry local-model trust",
                "gemma: its writes carry local-model trust",
            ]
        );
        assert!(
            lines[5].starts_with("agent trust is the cloud agents' level"),
            "{said}"
        );
        assert!(
            lines[5].contains("local-model prefix") && lines[5].contains("local-"),
            "{said}"
        );
        assert_eq!(lines.len(), 6, "{said}");
        // The example the warning gives is a prefix the hive really holds at local-model trust.
        assert_eq!(principal("local-x").trust(), Trust::LocalModel);
        // No token is in what is said.
        let tokens = Tokens::load(&path).unwrap();
        for p in &asked {
            assert!(!said.contains(tokens.get(p).unwrap()), "{said}");
        }

        // Nothing new: nothing to warn about. Only local-model names: no warning either.
        assert_eq!(
            token_add_here(&path, &asked).unwrap(),
            "all requested principals already have tokens"
        );
        let said = token_add_here(&path, &[principal("local-2-mini")]).unwrap();
        assert!(
            said.ends_with("local-2-mini: its writes carry local-model trust"),
            "{said}"
        );
    }

    /// A stand-in for the hive's machine: `reqall token add NAME...` appends a token for each
    /// name to the file at `hive`, and `reqall token export` prints that file. `sh` plays ssh, as in
    /// the client's tests.
    fn fake_hive(hive: &Path) -> impl Fn(&[&str]) -> Command + '_ {
        move |words| {
            let script = r#"
                hive="$1"; shift
                if [ "$1 $2 $3" = "reqall token add" ]; then
                    shift 3
                    for name in "$@"; do
                        grep -q "^\"$name\" = " "$hive" \
                            || printf '"%s" = "hive-minted-%s-token"\n' "$name" "$name" >> "$hive"
                    done
                    echo "minted (the far side's own words are not shown)"
                elif [ "$*" = "reqall token export" ]; then
                    cat "$hive"
                else
                    echo "unexpected: $*" >&2; exit 64
                fi
            "#;
            let mut cmd = Command::new("sh");
            cmd.arg("-c").arg(script).arg("sh").arg(hive).args(words);
            cmd
        }
    }

    fn write_private(path: &Path, text: &str) {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
            .unwrap();
        f.write_all(text.as_bytes()).unwrap();
    }

    #[test]
    fn token_add_over_ssh_mints_on_the_hive_and_copies_its_tokens_file_here() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let hive = dir.path().join("hive-tokens.toml");
        write_private(
            &hive,
            "[tokens]\n\"owner\" = \"hive-owner-token\"\n\"claude\" = \"hive-claude-token\"\n",
        );
        // This machine's copy: the owner's token matches the hive's, and it holds a token for
        // `claude` that was minted here by mistake, which the hive never accepted.
        let local = dir.path().join("tokens.toml");
        write_private(
            &local,
            "[tokens]\nowner = \"hive-owner-token\"\nclaude = \"minted-here-by-mistake\"\n",
        );

        let asked = [
            principal("gpt-6.2-luna"),
            principal("claude"),
            principal("owner"),
        ];
        let said = token_add_on_hive(&local, "notebook", &asked, &fake_hive(&hive)).unwrap();

        // The hive minted the new one, and this machine's file is now the hive's.
        let here = Tokens::load(&local).unwrap();
        assert_eq!(here.get(&asked[0]), Some("hive-minted-gpt-6.2-luna-token"));
        assert_eq!(here.get(&asked[1]), Some("hive-claude-token"));
        assert_eq!(here.get(&asked[2]), Some("hive-owner-token"));
        assert_eq!(here.principals().count(), 3);
        let mode = std::fs::metadata(&local).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert!(
            !dir.path().join("tokens.toml.tmp").exists(),
            "written, then renamed"
        );

        let lines: Vec<&str> = said.lines().collect();
        assert_eq!(
            lines,
            [
                format!(
                    "{} is now a copy of the hive's tokens file on notebook (3 principals)",
                    local.display()
                )
                .as_str(),
                "already had the hive's token for: owner",
                "new here: gpt-6.2-luna, claude",
                "gpt-6.2-luna: its writes carry agent trust",
                "claude: its writes carry agent trust",
                "agent trust is the cloud agents' level, given to every name without a local-model prefix: a local model needs a name with one (such as local-) to be held at local-model trust",
            ]
        );
        // Neither a token nor the far side's own output is echoed.
        assert!(
            !said.contains("token\"") && !said.contains("-token"),
            "{said}"
        );
        assert!(!said.contains("far side"), "{said}");
    }

    /// Two sessions mint at once: the copy that was read first must not be the one that stays.
    #[test]
    fn an_older_copy_of_the_hives_tokens_file_does_not_replace_a_newer_one() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        let (hive, local) = (at("hive-tokens.toml"), at("tokens.toml"));
        let (read, done) = (at("read"), at("done"));
        write_private(&hive, "[tokens]\n\"owner\" = \"hive-owner-token\"\n");
        let near = fake_hive(&hive);
        // The first one's copy is a while on its way.
        let slow = |words: &[&str]| {
            if words != ["reqall", "token", "export"] {
                return near(words);
            }
            let script = r#"
                cat "$1"; touch "$2"
                for _ in 1 2 3 4 5; do [ -e "$3" ] || sleep 0.1; done
            "#;
            let mut cmd = Command::new("sh");
            cmd.args(["-c", script, "sh"]).args([&hive, &read, &done]);
            cmd
        };
        let (first, second) = ([principal("gpt-6.2-luna")], [principal("gemini-4-neon")]);
        std::thread::scope(|s| {
            s.spawn(|| token_add_on_hive(&local, "notebook", &first, &slow).unwrap());
            while !read.exists() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            token_add_on_hive(&local, "notebook", &second, &near).unwrap();
            std::fs::write(&done, "").unwrap();
        });
        let here = Tokens::load(&local).unwrap();
        assert!(here.get(&second[0]).is_some(), "{here:?}");
    }

    #[test]
    fn a_failed_hop_leaves_this_machines_tokens_file_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let local = dir.path().join("tokens.toml");
        let mine = "[tokens]\nowner = \"local-owner-token\"\n";
        write_private(&local, mine);
        let asked = [principal("gpt-6.2-luna")];
        let sh = |script: &'static str| {
            move |_: &[&str]| {
                let mut cmd = Command::new("sh");
                cmd.args(["-c", script]);
                cmd
            }
        };
        let unchanged = |what: &str| {
            assert_eq!(std::fs::read_to_string(&local).unwrap(), mine, "{what}");
        };

        // ssh cannot connect: exit 255 and its own words.
        let down =
            sh("echo 'ssh: connect to host notebook port 22: No route to host' >&2; exit 255");
        let e = token_add_on_hive(&local, "notebook", &asked, &down).unwrap_err();
        assert!(e.starts_with("hive unreachable: ssh notebook:"), "{e}");
        assert!(e.contains("No route to host"), "{e}");
        unchanged("ssh down");

        // The far `reqall token add` refuses.
        let refuses = sh("echo 'reqall token: tokens file is readable by group' >&2; exit 2");
        let e = token_add_on_hive(&local, "notebook", &asked, &refuses).unwrap_err();
        assert!(e.starts_with("reqall token add on notebook failed:"), "{e}");
        assert!(e.contains("readable by group"), "{e}");
        unchanged("the hive refused");

        // The hive's file comes back cut off, empty, or without the principal asked for:
        // never written here, and never quoted in the error.
        for (what, script) in [
            ("cut off", "printf '[tokens]\\nowner = \"hive-secret-tok'"),
            ("empty", "true"),
            ("not text", "printf '\\377\\376'"),
            (
                "no such principal",
                "printf '[tokens]\\nowner = \"hive-secret-token\"\\n'",
            ),
            // A failure that printed part of the file before it died.
            (
                "died",
                "printf '[tokens]\\nowner = \"hive-secret-token\"\\n'; echo 'cat: I/O error' >&2; [ \"$0\" = never ]",
            ),
        ] {
            // The mint step succeeds (it prints nothing the test needs); the read is `script`.
            let remote = move |words: &[&str]| {
                let mut cmd = Command::new("sh");
                if words[0] == "cat" {
                    cmd.args(["-c", script]);
                } else {
                    cmd.args(["-c", "true"]);
                }
                cmd
            };
            let e = token_add_on_hive(&local, "notebook", &asked, &remote).unwrap_err();
            assert!(
                !e.contains("hive-secret"),
                "{what}: the error quotes the file: {e}"
            );
            assert!(e.contains("notebook"), "{what}: {e}");
            unchanged(what);
        }
    }
}
