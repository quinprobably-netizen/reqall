//! `reqall hook prompt`: what a harness runs as its hook, to hand a session that a person opened
//! its project's brief on the first message. `reqall setup` puts it into the harness's settings.
//!
//! It prints nothing to stderr and exits 0 in every case: in Claude Code and Codex an exit of 2
//! would block the message.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime};

use reqall_core::sessions::fit_session;
use reqall_core::transcript::{clean_turn_text, cut_t3_blocks, t3_inline_message};
use reqall_core::wire::{BriefReply, Request};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::cli::sanitize;
use crate::client::Client;
use crate::config;
use crate::opener::{Opener, for_hook};

/// What every hive command says in a blind review seat.
pub const BLIND: &str = "this session is a blind review seat: the hive is closed to it";
pub const HIVE_DEADLINE: Duration = Duration::from_secs(2);
/// Failed fetches of one session's brief. The claim is released after each failure
/// until this many have been recorded; the next prompt then skips the hook.
pub const BRIEF_ATTEMPTS: u32 = 3;
/// At most this much of the first message is sent to the hive.
pub const MAX_MESSAGE_CHARS: usize = 4_000;
/// How much of the hook's stdin is read.
const MAX_STDIN_BYTES: u64 = 1 << 20;
/// Brief markers older than this are swept when a new one is created.
const MARKER_MAX_AGE: Duration = Duration::from_secs(30 * 86_400);

#[derive(clap::Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum HookCmd {
    /// On a session's first message, print the brief, as the harness wants it.
    Prompt {
        /// Whose hook this is.
        #[arg(long, value_enum, default_value = "claude")]
        harness: HookHarness,
    },
}

/// A harness whose hook can put text before the model.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookHarness {
    Claude,
    Codex,
    Gemini,
    Antigravity,
}

impl HookHarness {
    pub fn name(self) -> &'static str {
        match self {
            HookHarness::Claude => "claude",
            HookHarness::Codex => "codex",
            HookHarness::Gemini => "gemini",
            HookHarness::Antigravity => "antigravity",
        }
    }

    /// What the harness reads from the hook's stdout: `text` for the model, or nothing to say.
    fn answer(self, text: Option<&str>) -> String {
        match (self, text) {
            (HookHarness::Claude | HookHarness::Codex, text) => text.unwrap_or("").to_owned(),
            // These two read JSON, and nothing at all is not JSON.
            (HookHarness::Gemini | HookHarness::Antigravity, None) => "{}".to_owned(),
            (HookHarness::Gemini, Some(text)) => json!({"hookSpecificOutput": {
                "hookEventName": "BeforeAgent", "additionalContext": text,
            }})
            .to_string(),
            (HookHarness::Antigravity, Some(text)) => {
                json!({"injectSteps": [{"systemMessage": {"systemMessage": text}}]}).to_string()
            }
        }
    }
}

/// What a hook is told about the message it runs before.
struct Asked {
    session_id: String,
    prompt: String,
    cwd: Option<String>,
    model: Option<String>,
}

/// Reads the harness's own spelling of it. None for anything else, and for a session that
/// another one started, where the harness says so.
fn asked(harness: HookHarness, value: &Value) -> Option<Asked> {
    let text = |key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    if harness == HookHarness::Antigravity {
        let session_id = text("conversationId")?;
        if text("rootConversationId").is_some_and(|root| root != session_id) {
            return None;
        }
        return Some(Asked {
            session_id,
            prompt: text("lastUserInput").unwrap_or_default(),
            cwd: text("cwd").or_else(|| {
                let first = value.pointer("/workspacePaths/0")?.as_str()?;
                Some(first.to_owned())
            }),
            model: text("modelName"),
        });
    }
    Some(Asked {
        session_id: text("session_id")?,
        prompt: value.get("prompt")?.as_str()?.to_owned(),
        cwd: text("cwd"),
        model: text("model"),
    })
}

/// How a settings file runs this binary: by its full path, since a harness started from a
/// desktop may not have it on PATH, and not every one runs its hooks in a shell.
pub(crate) fn command_line(args: &[&str]) -> String {
    let path = this_exe().display().to_string();
    let plain = path
        .chars()
        .all(|c| c.is_alphanumeric() || "/._-+".contains(c));
    let path = if plain { path } else { format!("\"{path}\"") };
    format!("{path} {}", args.join(" "))
}

/// The path of this binary, also once a newer one has taken its place on disk.
pub(crate) fn this_exe() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("reqall"));
    match exe.to_string_lossy().strip_suffix(" (deleted)") {
        Some(path) => PathBuf::from(path),
        None => exe,
    }
}

/// Whether this process is a blind review seat (`REQALL_BLIND` set and not blank).
pub fn blind() -> bool {
    std::env::var("REQALL_BLIND").is_ok_and(|v| !v.trim().is_empty())
}

/// Runs `reqall hook <cmd>`.
pub fn run(cmd: HookCmd) -> ExitCode {
    match cmd {
        HookCmd::Prompt { harness } => {
            run_prompt(harness);
            ExitCode::SUCCESS
        }
    }
}

/// The JSON `hook` reads from stdin, or None for anything else. At most 1 MiB.
fn read_hook_json() -> Option<Value> {
    let mut buf = Vec::new();
    std::io::stdin()
        .lock()
        .take(MAX_STDIN_BYTES)
        .read_to_end(&mut buf)
        .ok()?;
    let text = String::from_utf8(buf).ok()?;
    serde_json::from_str(&text).ok()
}

/// `hook prompt`: on the first message of a session a person opened, print the brief of the
/// project that message names, else of the one the session works in (or the nudge).
fn run_prompt(harness: HookHarness) {
    let brief = first_brief(harness);
    let text = brief.as_deref().map(sanitize);
    let answer = harness.answer(text.as_deref());
    if !answer.is_empty() {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{answer}").and_then(|()| out.flush());
    }
}

fn first_brief(harness: HookHarness) -> Option<String> {
    let Asked {
        session_id,
        prompt,
        cwd,
        model,
    } = asked(harness, &read_hook_json()?)?;
    // An environment variable of a harness says that an agent runs the command, and here the
    // harness itself does. Claude Code's also says how it was started.
    match for_hook(Some(&session_id)) {
        Opener::Owner => {}
        Opener::Unknown if harness != HookHarness::Claude => {}
        _ => return None,
    }
    let marker = marker_path(&session_id)?;
    let dir = marker.parent()?;
    std::fs::create_dir_all(dir).ok()?;
    // Creating the marker is the first-writer claim. A second hook for the same
    // session finds it and prints nothing. A fetch that fails removes it until
    // [`BRIEF_ATTEMPTS`] failures have been recorded, so a timeout does not spend
    // the session's brief.
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&marker)
        .ok()?;
    let message = message_of(&prompt);
    let started = Instant::now();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(fetch_brief(harness, model, message, cwd, session_id));
    });
    // Sweep expired markers while the hive request is already in flight so directory
    // scanning never delays the start of `fetch_brief` inside the 2-second hook deadline.
    sweep_markers(dir);
    let remaining = HIVE_DEADLINE.saturating_sub(started.elapsed());
    // On a timeout the thread is left behind; the process exits without it.
    match rx.recv_timeout(remaining) {
        Ok(Ok(text)) => Some(text),
        _ => {
            release_on_failure(&marker);
            None
        }
    }
}

/// Records one failed fetch against `marker`. The count is written before the claim
/// is removed, so a crash keeps the claim instead of retrying without a bound.
/// Returns whether the claim was released for another attempt.
fn release_on_failure(marker: &Path) -> bool {
    let path = marker.with_extension("attempts");
    let previous = std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let count = previous.saturating_add(1);
    if std::fs::write(&path, format!("{count}\n")).is_err() {
        return false;
    }
    if count >= BRIEF_ATTEMPTS {
        return false;
    }
    std::fs::remove_file(marker).is_ok()
}

/// What of a hook's `prompt` goes to the hive: the message without T3 Code's own notes and
/// instruction blocks, cleaned as a turn's text is, and no longer than the hive reads.
fn message_of(prompt: &str) -> String {
    let prompt = cut_t3_blocks(prompt);
    let cleaned = clean_turn_text(t3_inline_message(&prompt).unwrap_or(&prompt));
    cleaned.chars().take(MAX_MESSAGE_CHARS).collect()
}

/// Asks the hive for the brief of `message`, as this session's agent.
fn fetch_brief(
    harness: HookHarness,
    model: Option<String>,
    message: String,
    cwd: Option<String>,
    fallback_session: String,
) -> Result<String, String> {
    let (cfg, tokens) = config::load().map_err(|e| e.to_string())?;
    let who = model.as_deref().unwrap_or(harness.name());
    let (principal, session) =
        crate::mcp::agent_session_principal(&cfg, &tokens, Some(who)).map_err(|e| e.to_string())?;
    let project = cwd.and_then(|cwd| {
        let home = PathBuf::from(std::env::var_os("HOME")?);
        cfg.projects(&home).scope_of(Path::new(&cwd))
    });
    let session = Some(session.unwrap_or_else(|| fit_session(&fallback_session)));
    let mut client = Client::connect(&cfg, &tokens, principal)
        .map_err(|e| e.to_string())?
        .with_session(session);
    let value = client
        .call(Request::Brief {
            message: Some(message),
            scope: None,
            project,
        })
        .map_err(|e| e.to_string())?;
    let reply: BriefReply = serde_json::from_value(value).map_err(|e| e.to_string())?;
    Ok(reply.text)
}

/// The marker recording that `session_id` already got its brief. The id itself
/// when it is 1 to 64 characters of `[A-Za-z0-9-]` (a filename), else its
/// SHA-256 in hex.
fn marker_path(session_id: &str) -> Option<PathBuf> {
    let name: String = if (1..=64).contains(&session_id.chars().count())
        && session_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-')
    {
        session_id.to_owned()
    } else {
        format!("{:x}", Sha256::digest(session_id.as_bytes()))
    };
    Some(config::state_dir()?.join("briefed").join(name))
}

/// Removes markers older than 30 days.
fn sweep_markers(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = metadata.modified() else {
            continue;
        };
        if now
            .duration_since(modified)
            .is_ok_and(|age| age > MARKER_MAX_AGE)
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hive_is_asked_about_the_message_not_t3_codes_notes_ahead_of_it() {
        let prompt = "Context handoff (full_thread_summary):\nFrom thread t, runs 1-3: work on the parser.\n\nUser message:\nnow look at the printer";
        assert_eq!(message_of(prompt), "now look at the printer");
        assert_eq!(
            message_of("now look at the printer"),
            "now look at the printer"
        );
        let long = "x".repeat(MAX_MESSAGE_CHARS + 50);
        assert_eq!(message_of(&long).chars().count(), MAX_MESSAGE_CHARS);
    }

    #[test]
    fn a_failed_brief_releases_its_claim_until_the_attempt_bound() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("c1");
        for attempt in 1..BRIEF_ATTEMPTS {
            std::fs::write(&marker, b"").unwrap();
            assert!(
                release_on_failure(&marker),
                "attempt {attempt} should leave another try"
            );
            assert!(!marker.exists(), "attempt {attempt} kept the claim");
        }
        std::fs::write(&marker, b"").unwrap();
        assert!(
            !release_on_failure(&marker),
            "the last failure keeps the claim"
        );
        assert!(marker.exists());
        let counted = std::fs::read_to_string(marker.with_extension("attempts")).unwrap();
        assert_eq!(counted.trim(), BRIEF_ATTEMPTS.to_string());
    }

    #[test]
    fn every_harness_is_read_and_answered_in_its_own_spelling() {
        let usual = json!({"session_id": "s1", "prompt": "hello", "cwd": "/w", "model": "m"});
        for harness in [HookHarness::Claude, HookHarness::Codex, HookHarness::Gemini] {
            let asked = asked(harness, &usual).unwrap();
            assert_eq!((&*asked.session_id, &*asked.prompt), ("s1", "hello"));
            assert_eq!(asked.cwd.as_deref(), Some("/w"));
        }
        assert!(asked(HookHarness::Claude, &json!({"session_id": "s1"})).is_none());

        let mut agy = json!({"conversationId": "c1", "rootConversationId": "c1",
            "lastUserInput": "hello", "workspacePaths": ["/w"], "modelName": "m"});
        let read = asked(HookHarness::Antigravity, &agy).unwrap();
        assert_eq!((&*read.session_id, &*read.prompt), ("c1", "hello"));
        assert_eq!(read.cwd.as_deref(), Some("/w"));
        agy["rootConversationId"] = json!("another");
        assert!(asked(HookHarness::Antigravity, &agy).is_none());

        assert_eq!(HookHarness::Claude.answer(Some("a\nb")), "a\nb");
        assert_eq!(HookHarness::Codex.answer(None), "");
        assert_eq!(HookHarness::Gemini.answer(None), "{}");
        let gemini: Value =
            serde_json::from_str(&HookHarness::Gemini.answer(Some("a\nb"))).unwrap();
        assert_eq!(gemini["hookSpecificOutput"]["additionalContext"], "a\nb");
        let agy: Value =
            serde_json::from_str(&HookHarness::Antigravity.answer(Some("a\nb"))).unwrap();
        assert_eq!(
            agy["injectSteps"][0]["systemMessage"]["systemMessage"],
            "a\nb"
        );
    }
}
