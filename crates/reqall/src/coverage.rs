//! `reqall coverage`: compares the agent transcripts on this machine's disk with what the
//! hive's vault holds, and lists every gap.
//!
//! A local transcript is matched to this machine's session row by (harness, session id), as
//! `reqall vault push` matches them. With `--copy DIR`, a copy of the vault (a backup, a
//! mirror) is checked too: every uploaded session of every machine must be there, whole.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use reqall_core::SessionRow;
use reqall_core::render::utc_date;

use crate::cli::{self, EXIT_REFUSED, EXIT_UNREACHABLE};
use crate::transcripts::{TranscriptFile, find_transcripts, one_for_each_session};
use crate::vault;

/// The default of `--max-idle-secs`: a transcript written to within this long may still be
/// waiting for its next push.
pub const MAX_IDLE_SECS: u64 = 3600;
/// A copy may be this far behind the last change to a session's vault file (its last upload,
/// or a repack since) before it counts as a gap.
pub const COPY_GRACE_SECS: i64 = 26 * 3600;

/// One table line: the local transcripts of one harness on one machine, last written on one
/// UTC day.
#[derive(Debug, PartialEq, Eq)]
pub struct Line {
    pub harness: String,
    pub machine: String,
    pub day: String,
    pub on_disk: usize,
    /// Those whose row holds exactly the bytes on disk.
    pub in_vault: usize,
    /// Those whose row has a handoff.
    pub with_handoff: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Reason {
    /// The hive has no upload of this transcript.
    Missing,
    /// The vault holds `have` bytes of a transcript of `want` bytes (or more, when the file was
    /// rewritten shorter since).
    Short { have: u64, want: u64 },
    /// The copy directory has no file for this session.
    CopyMissing,
    /// The copy's file is `have` bytes; the vault's is `want`.
    CopySize { have: u64, want: u64 },
    /// The session was purged, but the copy still holds its file at `path` (relative to the
    /// copy directory): it must be removed by hand. Reported at once, with no grace.
    CopyPurgedPresent { path: String },
}

#[derive(Debug, PartialEq, Eq)]
pub struct Gap {
    pub harness: String,
    pub session_id: String,
    pub machine: String,
    pub reason: Reason,
    /// Seconds since the transcript was last written (`Missing`, `Short`) or since the
    /// session's vault file last changed (`CopyMissing`, `CopySize`, `CopyPurgedPresent`).
    pub idle_secs: u64,
}

pub struct Report {
    /// Newest day first.
    pub lines: Vec<Line>,
    /// Oldest first.
    pub gaps: Vec<Gap>,
}

/// `local` is this machine's transcripts, `rows` every session row of the hive.
pub fn report(
    local: &[TranscriptFile],
    rows: &[SessionRow],
    machine: &str,
    now_secs: u64,
    max_idle_secs: u64,
    copy: Option<&Path>,
) -> Report {
    let ours: HashMap<(&str, &str), &SessionRow> = rows
        .iter()
        .filter(|r| r.machine == machine)
        .map(|r| ((r.harness.as_str(), r.session_id.as_str()), r))
        .collect();

    // (day, harness) -> (on disk, in vault, with handoff)
    let mut counts: BTreeMap<(String, &str), (usize, usize, usize)> = BTreeMap::new();
    let mut gaps = Vec::new();
    for tf in local {
        let harness = tf.harness.name();
        let row = ours.get(&(harness, tf.session_id.as_str())).copied();
        let day = utc_date(i64::try_from(tf.mtime_secs).unwrap_or(i64::MAX));
        let count = counts.entry((day, harness)).or_default();
        count.0 += 1;
        if row.is_some_and(|r| r.raw_len == tf.size) {
            count.1 += 1;
        }
        if row.is_some_and(|r| r.handoff.is_some()) {
            count.2 += 1;
        }

        let idle_secs = now_secs.saturating_sub(tf.mtime_secs);
        if tf.size == 0 || idle_secs <= max_idle_secs {
            continue;
        }
        let reason = match row {
            Some(r) if r.purged => continue,
            Some(r) if r.raw_len == tf.size => continue,
            Some(r) if r.vault_path.is_some() => Reason::Short {
                have: r.raw_len,
                want: tf.size,
            },
            _ => Reason::Missing,
        };
        gaps.push(Gap {
            harness: harness.to_string(),
            session_id: tf.session_id.clone(),
            machine: machine.to_string(),
            reason,
            idle_secs,
        });
    }

    if let Some(copy) = copy {
        gaps.extend(rows.iter().filter_map(|r| copy_gap(r, copy, now_secs)));
    }
    gaps.sort_by(|a, b| {
        b.idle_secs
            .cmp(&a.idle_secs)
            .then_with(|| a.harness.cmp(&b.harness))
            .then_with(|| a.machine.cmp(&b.machine))
            .then_with(|| a.session_id.cmp(&b.session_id))
    });

    let mut lines: Vec<Line> = counts
        .into_iter()
        .map(|((day, harness), (on_disk, in_vault, with_handoff))| Line {
            harness: harness.to_string(),
            machine: machine.to_string(),
            day,
            on_disk,
            in_vault,
            with_handoff,
        })
        .collect();
    // Newest day first; within a day, by harness.
    lines.sort_by(|a, b| b.day.cmp(&a.day).then_with(|| a.harness.cmp(&b.harness)));
    Report { lines, gaps }
}

/// The gap in the copy directory for one row, if any: its file at `<copy>/<vault_path>` must
/// be `zst_len` bytes once the file's last change (`file_changed`, else the last upload) is
/// `COPY_GRACE_SECS` old, and a purged row's file must not be there at all.
fn copy_gap(row: &SessionRow, copy: &Path, now_secs: u64) -> Option<Gap> {
    let rel = row.vault_path.as_deref()?;
    // The hive may be on another machine: its paths lead nowhere but into the copy.
    let inside = |part| matches!(part, std::path::Component::Normal(_));
    if !Path::new(rel).components().all(inside) {
        return None;
    }
    let now = i64::try_from(now_secs).unwrap_or(i64::MAX);
    let changed = row.file_changed.or(row.uploaded);
    let age = changed.map_or(i64::MAX, |u| now.saturating_sub(u));
    let reason = if row.purged {
        std::fs::symlink_metadata(copy.join(rel)).ok()?;
        Reason::CopyPurgedPresent {
            path: rel.to_string(),
        }
    } else if age < COPY_GRACE_SECS {
        return None;
    } else {
        match std::fs::metadata(copy.join(rel)) {
            Err(_) => Reason::CopyMissing,
            Ok(meta) if meta.len() != row.zst_len => Reason::CopySize {
                have: meta.len(),
                want: row.zst_len,
            },
            Ok(_) => return None,
        }
    };
    Some(Gap {
        harness: row.harness.clone(),
        session_id: row.session_id.clone(),
        machine: row.machine.clone(),
        reason,
        idle_secs: changed.map_or(0, |u| u64::try_from(now.saturating_sub(u)).unwrap_or(0)),
    })
}

/// The report as printed: the table, then `gaps: N` and one line per gap.
fn render(report: &Report) -> String {
    let mut out = format!(
        "{:<10}  {:<11}  {:<12}  {:>7}  {:>8}  {:>7}\n",
        "day", "harness", "machine", "on disk", "in vault", "handoff"
    );
    for l in &report.lines {
        out.push_str(&format!(
            "{:<10}  {:<11}  {:<12}  {:>7}  {:>8}  {:>7}\n",
            l.day, l.harness, l.machine, l.on_disk, l.in_vault, l.with_handoff
        ));
    }
    out.push_str(&format!("gaps: {}\n", report.gaps.len()));
    for g in &report.gaps {
        let hours = g.idle_secs as f64 / 3600.0;
        let what = match g.reason {
            Reason::Missing => format!("not in the vault; idle {hours:.1} h"),
            Reason::Short { have, want } => {
                format!("the vault holds {have} of {want} bytes; idle {hours:.1} h")
            }
            Reason::CopyMissing => format!("not in the copy; changed {hours:.1} h ago"),
            Reason::CopySize { have, want } => {
                format!("the copy is {have} bytes, the vault's {want}; changed {hours:.1} h ago")
            }
            Reason::CopyPurgedPresent { ref path } => {
                format!("purged, but the copy still holds {path}: remove it")
            }
        };
        out.push_str(&format!(
            "{} {} on {}: {what}\n",
            g.harness, g.session_id, g.machine
        ));
    }
    out
}

/// Looks through Claude Code's transcripts independently of upload discovery. Never
/// upload an unexpected file just because coverage found it.
fn check_profiles(home: &Path, local: &[TranscriptFile]) -> std::io::Result<()> {
    use std::collections::HashSet;
    let discovered: HashSet<_> = local.iter().map(|f| f.path.as_path()).collect();
    let named = |path: &Path, e: std::io::Error| {
        std::io::Error::new(e.kind(), format!("{}: {e}", path.display()))
    };
    let root = home.join(".claude/projects");
    if root.try_exists()? {
        let mut dirs = vec![(root, 0)];
        while let Some((dir, depth)) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).map_err(|e| named(&dir, e))? {
                let entry = entry?;
                let path = entry.path();
                let meta = match std::fs::metadata(&path) {
                    Ok(meta) => meta,
                    // A link to nothing, or a file deleted just now: no transcript is there.
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(named(&path, e)),
                };
                // projects/<project>/<session>/subagents, where the run of a workflow has a folder
                // of its own with its agents and its journal.
                let holds_transcripts = match depth {
                    0 | 1 => true,
                    2 => path.ends_with("subagents"),
                    _ => entry.file_type().map_err(|e| named(&path, e))?.is_dir(),
                };
                let agent = || entry.file_name().as_encoded_bytes().starts_with(b"agent-");
                if meta.is_dir() && holds_transcripts {
                    dirs.push((path, depth + 1));
                } else if (matches!(depth, 1 | 3) || (depth > 3 && agent()))
                    && meta.is_file()
                    && meta.len() > 0
                    && path.extension().is_some_and(|ext| ext == "jsonl")
                    && !discovered.contains(path.as_path())
                {
                    return Err(std::io::Error::other(format!(
                        "discovery skipped {}",
                        path.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

/// `reqall coverage [--copy DIR] [--max-idle-secs N]`. Exit 0: no gap; 1: gaps; 2: hive unreachable.
pub fn run(copy: Option<PathBuf>, max_idle_secs: u64) -> ExitCode {
    let (home, machine, mut client) = match vault::open("reqall coverage") {
        Ok(opened) => opened,
        Err(code) => return ExitCode::from(code),
    };
    // Every machine's rows: the copy check covers them all.
    let rows = match vault::session_rows(&mut client, None) {
        Ok(rows) => rows,
        Err(e) => {
            // Even a refusal leaves nothing checked: 1 is kept for "gaps".
            cli::put_stderr(&format!("reqall coverage: {e}\n"));
            return ExitCode::from(EXIT_UNREACHABLE);
        }
    };
    let local = find_transcripts(&home);
    if let Err(e) = check_profiles(&home, &local) {
        cli::put_stderr(&format!("reqall coverage: incomplete profile scan: {e}\n"));
        return ExitCode::from(EXIT_REFUSED);
    }
    let local = one_for_each_session(local);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let report = report(&local, &rows, &machine, now, max_idle_secs, copy.as_deref());
    cli::put_stdout(&render(&report));
    if report.gaps.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(EXIT_REFUSED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    use reqall_core::SessionRow;
    use reqall_core::transcript::Harness;

    use crate::transcripts::{TranscriptFile, discover_transcripts};

    #[test]
    fn a_profile_omitted_by_upload_discovery_cannot_report_clean_coverage() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(".claude/projects/project");
        fs::create_dir_all(root.join("s/subagents")).unwrap();
        fs::write(root.join("s.jsonl"), "{}").unwrap();
        fs::write(root.join("s/subagents/agent-a.jsonl"), "{}").unwrap();
        assert!(check_profiles(tmp.path(), &[]).is_err());
        let all = discover_transcripts(tmp.path());
        assert!(check_profiles(tmp.path(), &all[..1]).is_err());
        check_profiles(tmp.path(), &all).unwrap();
        // The agents of a workflow's run have a folder of their own, beside its journal.
        let run = root.join("s/subagents/workflows/wf_5e9c");
        fs::create_dir_all(&run).unwrap();
        fs::write(run.join("journal.jsonl"), "{}").unwrap();
        check_profiles(tmp.path(), &all).unwrap();
        fs::write(run.join("agent-b.jsonl"), "{}").unwrap();
        assert!(check_profiles(tmp.path(), &all).is_err());
        check_profiles(tmp.path(), &discover_transcripts(tmp.path())).unwrap();
        // A copy of a project folder has a second file of the same session.
        let copy = tmp.path().join(".claude/projects/copy");
        fs::create_dir_all(&copy).unwrap();
        fs::write(copy.join("s.jsonl"), "{}").unwrap();
        check_profiles(tmp.path(), &find_transcripts(tmp.path())).unwrap();
    }

    /// As a linked project folder is once the folder it stood for was deleted.
    #[test]
    fn a_link_to_nothing_does_not_stop_the_check() {
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join(".claude/projects/p");
        fs::create_dir_all(&project).unwrap();
        std::os::unix::fs::symlink("gone", project.with_file_name("linked")).unwrap();
        check_profiles(tmp.path(), &[]).unwrap();
        // What cannot be looked at is still an error, and says where.
        fs::write(project.join("s.jsonl"), "a transcript").unwrap();
        let mode = |m| fs::set_permissions(&project, fs::Permissions::from_mode(m)).unwrap();
        mode(0o600);
        let said = check_profiles(tmp.path(), &[]).unwrap_err().to_string();
        mode(0o700);
        assert!(said.contains("s.jsonl"), "{said}");
    }

    const MACHINE: &str = "desk";
    /// 2026-12-08T12:00:00Z.
    const NOW: u64 = 1_796_731_200;
    const HOUR: u64 = 3600;

    fn transcript(harness: Harness, session_id: &str, size: u64, idle: u64) -> TranscriptFile {
        TranscriptFile {
            harness,
            path: PathBuf::from(format!("/nonexistent/{session_id}.jsonl")),
            session_id: session_id.into(),
            size,
            mtime_secs: NOW - idle,
            mtime_nanos: 0,
            inode: 0,
            subagent: false,
        }
    }

    fn row(session_id: &str, raw_len: u64) -> SessionRow {
        SessionRow {
            id: 1,
            harness: "claude".into(),
            session_id: session_id.into(),
            machine: MACHINE.into(),
            project: None,
            parent: None,
            first_ts: None,
            last_ts: None,
            turns: 0,
            vault_path: Some(format!("{MACHINE}/claude/{session_id}.jsonl.zst")),
            raw_len,
            zst_len: raw_len / 2,
            sha256: Some("00".into()),
            uploaded: Some((NOW - 2 * HOUR) as i64),
            purged: false,
            handoff: None,
            repacked_raw_len: 0,
            file_changed: None,
            thread: None,
            opened_by: None,
        }
    }

    fn report_of(local: &[TranscriptFile], rows: &[SessionRow]) -> Report {
        report(local, rows, MACHINE, NOW, MAX_IDLE_SECS, None)
    }

    #[test]
    fn an_idle_transcript_missing_from_the_vault_is_a_gap() {
        let local = [transcript(Harness::Claude, "s1", 100, 2 * HOUR)];
        let r = report_of(&local, &[]);
        assert_eq!(
            r.gaps,
            [Gap {
                harness: "claude".into(),
                session_id: "s1".into(),
                machine: MACHINE.into(),
                reason: Reason::Missing,
                idle_secs: 2 * HOUR,
            }]
        );
    }

    #[test]
    fn a_transcript_still_being_written_is_not_a_gap() {
        let local = [transcript(Harness::Claude, "s1", 100, 600)];
        let r = report_of(&local, &[]);
        assert_eq!(r.gaps, []);
        assert_eq!(r.lines.len(), 1);
        assert_eq!((r.lines[0].on_disk, r.lines[0].in_vault), (1, 0));
    }

    #[test]
    fn a_short_vault_copy_is_a_gap_with_both_lengths() {
        let local = [transcript(Harness::Claude, "s1", 100, 2 * HOUR)];
        let r = report_of(&local, &[row("s1", 60)]);
        assert_eq!(r.gaps.len(), 1, "{:?}", r.gaps);
        assert_eq!(
            r.gaps[0].reason,
            Reason::Short {
                have: 60,
                want: 100
            }
        );
        assert_eq!(r.gaps[0].idle_secs, 2 * HOUR);
        assert_eq!(r.lines[0].in_vault, 0);
    }

    #[test]
    fn a_purged_session_is_not_a_gap() {
        let local = [transcript(Harness::Claude, "s1", 100, 30 * HOUR)];
        let mut purged = row("s1", 60);
        purged.purged = true;
        // Even with a copy directory that lacks its file.
        let copy = tempfile::tempdir().unwrap();
        let r = report(
            &local,
            &[purged],
            MACHINE,
            NOW,
            MAX_IDLE_SECS,
            Some(copy.path()),
        );
        assert_eq!(r.gaps, []);
        assert_eq!(r.lines[0].on_disk, 1);
    }

    #[test]
    fn the_copy_grace_counts_from_the_last_change_to_the_file() {
        let copy = tempfile::tempdir().unwrap();
        let at = |hours: u64| Some((NOW - hours * HOUR) as i64);
        // Uploaded 30 hours ago and repacked 2 hours ago: the copy still has the old size.
        let mut repacked = row("repacked", 100);
        repacked.uploaded = at(30);
        repacked.file_changed = at(2);
        // Repacked 27 hours ago: the copy should have caught up.
        let mut late = row("late", 100);
        late.uploaded = at(40);
        late.file_changed = at(27);
        // A row from a hive that does not record the change falls back to the upload.
        let mut old = row("old", 100);
        old.uploaded = at(27);
        for r in [&repacked, &late, &old] {
            let path = copy.path().join(r.vault_path.as_deref().unwrap());
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, b"the size before the repack").unwrap();
        }
        let r = report(
            &[],
            &[repacked, late, old],
            MACHINE,
            NOW,
            MAX_IDLE_SECS,
            Some(copy.path()),
        );
        let gaps: Vec<(&str, u64)> = r
            .gaps
            .iter()
            .map(|g| (g.session_id.as_str(), g.idle_secs))
            .collect();
        assert_eq!(gaps, [("late", 27 * HOUR), ("old", 27 * HOUR)]);
    }

    #[test]
    fn a_purged_file_left_in_the_copy_is_a_gap_at_once() {
        let copy = tempfile::tempdir().unwrap();
        let mut left = row("left", 100);
        left.purged = true;
        // Purged an hour after its upload: no grace.
        left.uploaded = Some((NOW - HOUR) as i64);
        let rel = left.vault_path.clone().unwrap();
        let path = copy.path().join(&rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"12345").unwrap();
        // Purged and gone from the copy: no gap.
        let mut gone = row("gone", 100);
        gone.purged = true;
        let r = report(
            &[],
            &[left, gone],
            MACHINE,
            NOW,
            MAX_IDLE_SECS,
            Some(copy.path()),
        );
        assert_eq!(
            r.gaps,
            [Gap {
                harness: "claude".into(),
                session_id: "left".into(),
                machine: MACHINE.into(),
                reason: Reason::CopyPurgedPresent { path: rel.clone() },
                idle_secs: HOUR,
            }]
        );
        assert!(render(&r).contains(&format!(
            "claude left on {MACHINE}: purged, but the copy still holds {rel}: remove it"
        )));
    }

    #[test]
    fn lines_count_per_harness_and_day() {
        let local = [
            transcript(Harness::Claude, "a", 100, 2 * HOUR),
            transcript(Harness::Claude, "b", 50, 3 * HOUR),
            transcript(Harness::Cursor, "c", 70, 4 * HOUR),
            // The day before (NOW is noon).
            transcript(Harness::Claude, "d", 80, 20 * HOUR),
        ];
        let mut b = row("b", 50);
        b.handoff = Some((NOW - HOUR) as i64);
        let rows = [row("a", 100), b, row("d", 80)];
        let r = report_of(&local, &rows);
        let line = |harness: &str, day: &str, on_disk, in_vault, with_handoff| Line {
            harness: harness.into(),
            machine: MACHINE.into(),
            day: day.into(),
            on_disk,
            in_vault,
            with_handoff,
        };
        assert_eq!(
            r.lines,
            [
                line("claude", "2026-12-08", 2, 2, 1),
                line("cursor", "2026-12-08", 1, 0, 0),
                line("claude", "2026-12-07", 1, 1, 0),
            ]
        );
        // Only the Cursor transcript is missing.
        assert_eq!(r.gaps.len(), 1, "{:?}", r.gaps);
        assert_eq!(
            (r.gaps[0].harness.as_str(), &r.gaps[0].reason),
            ("cursor", &Reason::Missing)
        );
    }

    #[test]
    fn a_copy_is_only_late_after_26_hours() {
        let copy = tempfile::tempdir().unwrap();
        let uploaded = |row: &mut SessionRow, hours: u64| {
            row.uploaded = Some((NOW - hours * HOUR) as i64);
        };
        // Another machine's rows are checked too.
        let mut a = row("a", 100);
        a.machine = "acer".into();
        uploaded(&mut a, 27);
        let mut b = row("b", 100);
        uploaded(&mut b, 2);
        let mut c = row("c", 100);
        uploaded(&mut c, 30);
        c.zst_len = 9;
        let c_path = copy.path().join(c.vault_path.as_deref().unwrap());
        fs::create_dir_all(c_path.parent().unwrap()).unwrap();
        fs::write(&c_path, b"12345").unwrap();

        let r = report(
            &[],
            &[a, b, c],
            MACHINE,
            NOW,
            MAX_IDLE_SECS,
            Some(copy.path()),
        );
        assert_eq!(
            r.gaps,
            [
                Gap {
                    harness: "claude".into(),
                    session_id: "c".into(),
                    machine: MACHINE.into(),
                    reason: Reason::CopySize { have: 5, want: 9 },
                    idle_secs: 30 * HOUR,
                },
                Gap {
                    harness: "claude".into(),
                    session_id: "a".into(),
                    machine: "acer".into(),
                    reason: Reason::CopyMissing,
                    idle_secs: 27 * HOUR,
                },
            ]
        );
    }
}
