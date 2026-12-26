//! The transcripts that agent harnesses leave on this machine: where each keeps them, and
//! which project a session worked in.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use reqall_core::transcript::Harness;
use serde_json::Value;

use crate::project::{Projects, Spelling};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptFile {
    pub harness: Harness,
    pub path: PathBuf,
    pub session_id: String,
    pub size: u64,
    pub mtime_secs: u64,
    /// The same to the nanosecond, to see that a file changed.
    pub mtime_nanos: u64,
    /// Which file it is, whatever its name.
    pub inode: u64,
    /// A session that another session started. There can be thousands, so they are read after
    /// the sessions a person opened.
    pub subagent: bool,
}

/// Every agent transcript under `home`, one for each session. The folders named here may be
/// links, as someone may keep them on another disk. Below them no link is followed: it could lead
/// to a file that is no transcript, or in a circle.
///
/// Where a session has several files, as after a copy of a project's folder, the one written last
/// is the session: they would take turns replacing each other in the archive and the vault.
pub fn discover_transcripts(home: &Path) -> Vec<TranscriptFile> {
    one_for_each_session(find_transcripts(home))
}

/// Of `files`, the one of each session that was written last.
pub(crate) fn one_for_each_session(files: Vec<TranscriptFile>) -> Vec<TranscriptFile> {
    let mut last: BTreeMap<(&'static str, String), usize> = BTreeMap::new();
    let mut out: Vec<TranscriptFile> = Vec::new();
    for tf in files {
        match last.entry((tf.harness.name(), tf.session_id.clone())) {
            Entry::Vacant(new) => {
                new.insert(out.len());
                out.push(tf);
            }
            Entry::Occupied(held) => {
                let held = &mut out[*held.get()];
                let written = |tf: &TranscriptFile| (tf.mtime_nanos, tf.size, tf.path.clone());
                if written(&tf) > written(held) {
                    *held = tf;
                }
            }
        }
    }
    out
}

/// [`discover_transcripts`], with every file of a session.
pub(crate) fn find_transcripts(home: &Path) -> Vec<TranscriptFile> {
    let mut out = Vec::new();

    // 1. Claude Code: ~/.claude/projects/<project>/<session>.jsonl.
    collect_claude_profile(&home.join(".claude/projects"), &mut out);

    // 2. Codex: ~/.codex/sessions/YYYY/MM/DD/*.jsonl (recursive walk), and the folder where it
    // keeps the files of archived threads.
    for folder in ["sessions", "archived_sessions"] {
        collect_codex(&home.join(".codex").join(folder), &mut out);
    }

    // 3. Antigravity: the folders of the profiles that T3 Code starts it with, of its terminal
    //    program and of its desktop app.
    let profiles = home.join(".t3/userdata/providers/antigravity");
    if let Ok(profiles) = fs::read_dir(profiles) {
        for profile in profiles.flatten().filter(is_dir) {
            let folder = profile.path().join("antigravity-acp");
            if !folder.is_symlink() {
                collect_antigravity(&folder, &mut out);
            }
        }
    }
    for folder in ["antigravity-cli", "antigravity"] {
        collect_antigravity(&home.join(".gemini").join(folder), &mut out);
    }

    // 4. Cursor: ~/.cursor/projects/<project>/agent-transcripts/<agent>/<agent>.jsonl. The
    //    session id is the agent's name without its `agent-` prefix.
    let cursor_root = home.join(".cursor").join("projects");
    if let Ok(projects) = fs::read_dir(&cursor_root) {
        for proj in projects.flatten().filter(is_dir) {
            let Ok(agents) = fs::read_dir(proj.path().join("agent-transcripts")) else {
                continue;
            };
            if proj.path().join("agent-transcripts").is_symlink() {
                continue;
            }
            for agent in agents.flatten().filter(is_dir) {
                let name = agent.file_name().to_string_lossy().into_owned();
                let id = name.strip_prefix("agent-").unwrap_or(&name).to_string();
                let transcript = agent.path().join(format!("{name}.jsonl"));
                if !id.is_empty()
                    && transcript.is_file()
                    && let Some(tf) = make_transcript(Harness::Cursor, transcript, Some(id))
                {
                    out.push(tf);
                }
            }
        }
    }

    for harness in [Harness::Pi, Harness::Omp] {
        let root = home.join(format!(".{}/agent/sessions", harness.name()));
        collect_local_sessions(harness, &root, &mut out);
    }
    out
}

/// Whether it is a folder itself, not a link to one.
fn is_dir(entry: &fs::DirEntry) -> bool {
    entry.file_type().is_ok_and(|ty| ty.is_dir())
}

/// The conversations in one of Antigravity's folders:
/// `brain/<conversation>/.system_generated/logs/transcript.jsonl`.
fn collect_antigravity(folder: &Path, out: &mut Vec<TranscriptFile>) {
    let brain = folder.join("brain");
    let Ok(conversations) = fs::read_dir(&brain) else {
        return;
    };
    if brain.is_symlink() {
        return;
    }
    for conversation in conversations.flatten().filter(is_dir) {
        let id = conversation.file_name().to_string_lossy().into_owned();
        let generated = conversation.path().join(".system_generated");
        let logs = generated.join("logs");
        let transcript = logs.join("transcript.jsonl");
        if !generated.is_symlink()
            && !logs.is_symlink()
            && transcript.is_file()
            && let Some(tf) = make_transcript(Harness::Antigravity, transcript, Some(id))
        {
            out.push(tf);
        }
    }
}

/// The sessions of Pi or OMP: `<project>/<timestamp>_<session-id>.jsonl`. Other files beside
/// them are not sessions.
fn collect_local_sessions(harness: Harness, root: &Path, out: &mut Vec<TranscriptFile>) {
    let Ok(projects) = fs::read_dir(root) else {
        return;
    };
    for project in projects.flatten() {
        if !is_dir(&project) {
            continue;
        }
        let Ok(files) = fs::read_dir(project.path()) else {
            continue;
        };
        for file in files.flatten() {
            let path = file.path();
            if file.file_type().is_ok_and(|ty| ty.is_file())
                && path.extension().is_some_and(|ext| ext == "jsonl")
                && let Some((_, id)) = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.split_once('_'))
                && !id.is_empty()
                && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && let Some(tf) = make_transcript(harness, path.clone(), Some(id.to_owned()))
            {
                out.push(tf);
            }
        }
    }
}

fn collect_claude_profile(claude_root: &Path, out: &mut Vec<TranscriptFile>) {
    if let Ok(projects) = fs::read_dir(claude_root) {
        for proj in projects.flatten() {
            if !is_dir(&proj) {
                continue;
            }
            if let Ok(entries) = fs::read_dir(proj.path()) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if is_dir(&entry) {
                        collect_claude_subagents(&p, out);
                    } else if p.extension().and_then(|s| s.to_str()) == Some("jsonl")
                        && let Some(tf) = make_transcript(Harness::Claude, p, None)
                    {
                        out.push(tf);
                    }
                }
            }
        }
    }
}

/// The subagent transcripts of one Claude session folder. They are indexed for session
/// search only. The session id is `<session>/<agent file stem>`, which keeps a subagent's
/// turns apart from its parent's and still says whose they are.
fn collect_claude_subagents(session_dir: &Path, out: &mut Vec<TranscriptFile>) {
    let Some(session) = session_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
    else {
        return;
    };
    let agents = session_dir.join("subagents");
    if !agents.is_symlink() {
        collect_claude_agents(&agents, "", &session, out);
    }
}

/// The transcripts in `dir` whose names start with `prefix`, and those of the folders in it. The
/// run of a workflow has such a folder, where only `agent-<id>.jsonl` is a transcript: its
/// journal lies beside them.
fn collect_claude_agents(dir: &Path, prefix: &str, session: &str, out: &mut Vec<TranscriptFile>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if is_dir(&entry) {
            collect_claude_agents(&p, "agent-", session, out);
            continue;
        }
        if p.extension().and_then(|s| s.to_str()) != Some("jsonl") {
            continue;
        }
        let Some(stem) = p.file_stem().map(|s| s.to_string_lossy().into_owned()) else {
            continue;
        };
        if stem.starts_with(prefix)
            && let Some(mut tf) =
                make_transcript(Harness::Claude, p, Some(format!("{session}/{stem}")))
        {
            tf.subagent = true;
            out.push(tf);
        }
    }
}

fn collect_codex(dir: &Path, out: &mut Vec<TranscriptFile>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if is_dir(&entry) {
            collect_codex(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("jsonl")
            && let Some(tf) = make_transcript(Harness::Codex, p, None)
        {
            out.push(tf);
        }
    }
}

pub(crate) fn make_transcript(
    harness: Harness,
    path: PathBuf,
    explicit_id: Option<String>,
) -> Option<TranscriptFile> {
    let meta = fs::symlink_metadata(&path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .unwrap_or_default();
    let session_id = explicit_id.unwrap_or_else(|| {
        path.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".into())
    });
    Some(TranscriptFile {
        harness,
        path,
        session_id,
        size: meta.len(),
        mtime_secs: modified.as_secs(),
        mtime_nanos: modified.as_nanos() as u64,
        inode: meta.ino(),
        subagent: false,
    })
}

/// The working directory a transcript recorded, from its first records: `cwd` on a Claude
/// record, `payload.cwd` on a Codex `session_meta` or `turn_context`. Antigravity transcripts
/// record none. Reads a bounded prefix, because one record can be megabytes long.
fn recorded_cwd(path: &Path) -> Option<String> {
    const MAX_LINES: usize = 64;
    const MAX_BYTES: u64 = 4 << 20;
    let file = File::open(path).ok()?;
    let reader = BufReader::new(file.take(MAX_BYTES));
    for line in reader.lines().take(MAX_LINES) {
        let Ok(line) = line else {
            break;
        };
        let Ok(val) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        let cwd = val
            .get("cwd")
            .or_else(|| val.pointer("/payload/cwd"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(cwd) = cwd {
            return Some(cwd.to_string());
        }
    }
    None
}

/// The project a transcript worked in, as a scope name, when the transcript itself says so.
pub(crate) fn project_hint(tf: &TranscriptFile, projects: &Projects) -> Option<String> {
    if let Some(cwd) = recorded_cwd(&tf.path) {
        return projects.scope_of(Path::new(&cwd));
    }
    // `projects/<folder>/<session>.jsonl` for Claude Code, and
    // `projects/<folder>/agent-transcripts/<agent>/<agent>.jsonl` for Cursor.
    let (up, spelling) = match tf.harness {
        Harness::Claude => (1, Spelling::Claude),
        Harness::Cursor => (3, Spelling::Cursor),
        _ => return None,
    };
    let folder = tf.path.ancestors().nth(up)?.file_name()?.to_string_lossy();
    projects.scope_of_folder(&folder, spelling)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write as _;
    use std::time::Duration;

    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    pub(crate) fn write_transcript(path: &Path, lines: &[String], mtime_secs: u64) -> PathBuf {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut f = File::create(path).unwrap();
        for line in lines {
            writeln!(f, "{line}").unwrap();
        }
        f.set_modified(UNIX_EPOCH + Duration::from_secs(mtime_secs))
            .unwrap();
        path.to_path_buf()
    }

    pub(crate) fn turn(topic: &str) -> String {
        let text =
            format!("About {topic}: the fan curve on the box must stay below sixty percent. ")
                .repeat(3);
        json!({"type": "user", "message": {"content": text}}).to_string()
    }

    #[test]
    fn pi_and_omp_sessions_are_found_and_links_are_not_followed() {
        let home = TempDir::new().unwrap();
        let h = home.path();
        for name in ["pi", "omp"] {
            let dir = h.join(format!(".{name}/agent/sessions/-Work"));
            let file = write_transcript(&dir.join("stamp_abc-123.jsonl"), &[turn("hi")], 100);
            std::os::unix::fs::symlink(file, dir.join("stamp_alias.jsonl")).unwrap();
            write_transcript(&dir.join("unrelated.jsonl"), &[turn("hi")], 100);
        }
        let mut found: Vec<_> = discover_transcripts(h)
            .into_iter()
            .map(|tf| (tf.harness.name(), tf.session_id, tf.subagent))
            .collect();
        found.sort();
        assert_eq!(
            found,
            [
                ("omp", "abc-123".into(), false),
                ("pi", "abc-123".into(), false)
            ]
        );
    }

    #[test]
    fn discovery_finds_the_sessions_of_every_harness_and_claude_subagents() {
        let home = TempDir::new().unwrap();
        let h = home.path();
        let line = [turn("x")];
        write_transcript(&h.join(".claude/projects/-p/main1.jsonl"), &line, 100);
        write_transcript(
            &h.join(".claude/projects/-p/main1/subagents/agent-a1.jsonl"),
            &line,
            100,
        );
        write_transcript(
            &h.join(".claude/projects/-p/main1/subagents/agent-a1.meta.json"),
            &line,
            100,
        );
        // The run of a workflow keeps its agents in a folder of its own, beside its journal.
        let run = h.join(".claude/projects/-p/main1/subagents/workflows/wf_5e9c");
        write_transcript(&run.join("agent-a2.jsonl"), &line, 100);
        write_transcript(&run.join("journal.jsonl"), &line, 100);
        write_transcript(
            &h.join(".claude/projects/-p/main1/tool-results/out.jsonl"),
            &line,
            100,
        );
        write_transcript(&h.join(".claude/projects/-p/notes.txt"), &line, 100);
        write_transcript(
            &h.join(".codex/sessions/2026/12/07/rollout-9.jsonl"),
            &line,
            100,
        );
        write_transcript(
            &h.join(".t3/userdata/providers/antigravity/prov1/antigravity-acp/brain/conv7/.system_generated/logs/transcript.jsonl"),
            &line,
            100,
        );
        write_transcript(
            &h.join(".t3/userdata/providers/antigravity/prov1/antigravity-acp/brain/conv7/.system_generated/logs/transcript_full.jsonl"),
            &line,
            100,
        );
        // A link below the named folders is not followed.
        let elsewhere = h.join("elsewhere/antigravity-acp/brain/conv0/.system_generated/logs");
        write_transcript(&elsewhere.join("transcript.jsonl"), &line, 100);
        let profiles = h.join(".t3/userdata/providers/antigravity");
        for (at, to) in [
            ("prov2", "elsewhere"),
            ("prov3/antigravity-acp", "elsewhere/antigravity-acp"),
            (
                "prov4/antigravity-acp/brain",
                "elsewhere/antigravity-acp/brain",
            ),
        ] {
            let at = profiles.join(at);
            fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(h.join(to), at).unwrap();
        }
        // Its terminal program and its desktop app each have a folder of their own; the app
        // also keeps a copy of its folder from before an update.
        for (folder, conversation) in [
            ("antigravity-cli", "conv8"),
            ("antigravity", "conv9"),
            ("antigravity-backup", "conv9"),
        ] {
            let logs = h
                .join(".gemini")
                .join(folder)
                .join("brain")
                .join(conversation)
                .join(".system_generated/logs");
            write_transcript(&logs.join("transcript.jsonl"), &line, 100);
            write_transcript(&logs.join("transcript_full.jsonl"), &line, 100);
        }

        let mut found: Vec<(&'static str, String, bool, u64)> = discover_transcripts(h)
            .into_iter()
            .map(|tf| (tf.harness.name(), tf.session_id, tf.subagent, tf.mtime_secs))
            .collect();
        found.sort();
        assert_eq!(
            found,
            [
                ("antigravity", "conv7".to_string(), false, 100),
                ("antigravity", "conv8".to_string(), false, 100),
                ("antigravity", "conv9".to_string(), false, 100),
                ("claude", "main1".to_string(), false, 100),
                ("claude", "main1/agent-a1".to_string(), true, 100),
                ("claude", "main1/agent-a2".to_string(), true, 100),
                ("codex", "rollout-9".to_string(), false, 100),
            ]
        );
    }

    #[test]
    fn cursor_transcripts_are_discovered_with_their_project() {
        // A home whose own path has no dot, so that Cursor's spelling of a directory under it
        // (every `/` written as `-`, no leading `-`) is all the test depends on.
        let home = tempfile::Builder::new()
            .prefix("cursorhome")
            .tempdir()
            .unwrap();
        let h = home.path();
        fs::create_dir_all(h.join("Work/atlas/.git")).unwrap();
        // Cursor's spelling of a working directory: every `/` written as `-`, no leading `-`,
        // and each part without its leading dots (`/home/u/.t3/x` is `home-u-t3-x`).
        let cursor_dir = |cwd: &Path| {
            cwd.to_string_lossy()
                .split('/')
                .map(|part| part.trim_start_matches('.'))
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join("-")
        };
        let project = cursor_dir(&h.join("Work/atlas"));
        // A T3 worktree is its project's, as it is for a Claude transcript; a T3 scratch
        // directory names no project.
        fs::create_dir_all(h.join(".t3/worktrees/beacon/stage1")).unwrap();
        fs::create_dir_all(h.join(".t3/scratch/2026-01-02-a-question")).unwrap();
        for (agent, cwd) in [
            ("agent-wt", ".t3/worktrees/beacon/stage1"),
            ("agent-sc", ".t3/scratch/2026-01-02-a-question"),
        ] {
            let dir = cursor_dir(&h.join(cwd));
            write_transcript(
                &h.join(format!(
                    ".cursor/projects/{dir}/agent-transcripts/{agent}/{agent}.jsonl"
                )),
                &[turn("x")],
                100,
            );
        }
        let line = [turn("x")];
        write_transcript(
            &h.join(format!(
                ".cursor/projects/{project}/agent-transcripts/agent-1ba8/agent-1ba8.jsonl"
            )),
            &line,
            100,
        );
        // A scratch directory Cursor made for itself names no project.
        write_transcript(
            &h.join(".cursor/projects/tmp-t3-cursor-text-Syyleb/agent-transcripts/agent-77/agent-77.jsonl"),
            &line,
            100,
        );
        // Anything else under agent-transcripts is not a transcript.
        write_transcript(
            &h.join(format!(
                ".cursor/projects/{project}/agent-transcripts/agent-1ba8/notes.jsonl"
            )),
            &line,
            100,
        );

        let mut found: Vec<(&'static str, String, bool, Option<String>)> = discover_transcripts(h)
            .into_iter()
            .map(|tf| {
                let hint = project_hint(&tf, &Projects::new(h, &[]));
                (tf.harness.name(), tf.session_id, tf.subagent, hint)
            })
            .collect();
        found.sort();
        assert_eq!(
            found,
            [
                (
                    "cursor",
                    "1ba8".to_string(),
                    false,
                    Some("atlas".to_string())
                ),
                ("cursor", "77".to_string(), false, None),
                ("cursor", "sc".to_string(), false, None),
                (
                    "cursor",
                    "wt".to_string(),
                    false,
                    Some("beacon".to_string())
                ),
            ]
        );
    }
}
