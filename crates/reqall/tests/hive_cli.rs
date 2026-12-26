//! `reqall hive vault verify`, `vault cat`, `backup` and `serve`, run as the binary beside a hive
//! that still holds the database open, and `restore` where no hive runs.

use std::fs;
use std::io::{Read as _, Write as _};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqall_core::wire::{Envelope, Request, Response};
use reqall_core::{Principal, SessionKey, SessionRow, Store, Tokens};
use reqall_hive::principals::Principals;
use reqall_hive::server::Server;
use reqall_hive::vault::{Vault, sha256_hex};
use rustix::process::{Pid, Resource, Rlimit, getrlimit, prlimit};
use serde_json::Value;

const TOKENS: &str = "[tokens]\nowner = \"owner-token-0123456789abcdef\"\n";

/// A hive with a vault in a temp directory, spoken to in process.
struct Rig {
    dir: tempfile::TempDir,
    server: Server,
}

fn rig() -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(&dir.path().join("hive.db")).unwrap();
    let principals = Principals::from_tokens(Tokens::parse(TOKENS).unwrap());
    let vault = Vault::open(&dir.path().join("vault")).unwrap();
    let server = Server::new(store, principals).with_vault(vault);
    Rig { dir, server }
}

/// `reqall hive`, away from the hive and the config of whoever runs the tests.
fn hive_command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_reqall"));
    command.arg("hive").env("HOME", "/nonexistent");
    for key in [
        "XDG_STATE_HOME",
        "XDG_CONFIG_HOME",
        "REQALL_CONFIG_DIR",
        "REQALL_BLIND",
    ] {
        command.env_remove(key);
    }
    command
}

fn key(id: &str) -> SessionKey {
    SessionKey {
        harness: "claude".into(),
        session_id: id.into(),
    }
}

impl Rig {
    fn db(&self) -> PathBuf {
        self.dir.path().join("hive.db")
    }

    fn vault(&self) -> PathBuf {
        self.dir.path().join("vault")
    }

    fn call(&self, machine: &str, request: Request) -> Value {
        let env = Envelope {
            principal: Principal::owner(),
            token: "owner-token-0123456789abcdef".into(),
            machine: machine.into(),
            session: None,
            proto: reqall_core::wire::PROTO,
            request,
        };
        match self
            .server
            .handle_line(&serde_json::to_string(&env).unwrap())
        {
            Response::Ok { value } => value,
            Response::Err { error } => panic!("{error}"),
        }
    }

    /// Uploads `whole[raw_offset..]` as one frame from `machine`.
    fn upload(&self, machine: &str, k: &SessionKey, raw_offset: u64, whole: &[u8]) {
        let begun = self.call(
            machine,
            Request::VaultBegin {
                key: k.clone(),
                raw_offset,
                raw_len: whole.len() as u64,
                sha256: sha256_hex(whole),
                project: None,
                parent: None,
            },
        );
        let upload = begun["upload"].as_u64().unwrap();
        let zst = zstd::encode_all(&whole[raw_offset as usize..], 3).unwrap();
        self.call(
            machine,
            Request::VaultChunk {
                upload,
                data: BASE64.encode(zst),
            },
        );
        self.call(machine, Request::VaultCommit { upload });
    }

    fn row(&self, k: &SessionKey, machine: &str) -> SessionRow {
        Store::open(&self.db())
            .unwrap()
            .session(k, machine)
            .unwrap()
            .unwrap()
    }

    fn file(&self, k: &SessionKey, machine: &str) -> PathBuf {
        self.vault().join(self.row(k, machine).vault_path.unwrap())
    }

    /// Runs `reqall hive vault <args> --db <db> --vault <vault> <rest>`.
    fn hive_vault(&self, sub: &str, rest: &[&str]) -> Output {
        hive_command()
            .args(["vault", sub, "--db"])
            .arg(self.db())
            .arg("--vault")
            .arg(self.vault())
            .args(rest)
            .output()
            .unwrap()
    }

    /// Has `command` run `reqall hive serve` on these files, listening on `socket`.
    fn serving<'a>(&self, command: &'a mut Command, socket: &Path) -> &'a mut Command {
        let tokens = self.dir.path().join("tokens.toml");
        fs::write(&tokens, TOKENS).unwrap();
        fs::set_permissions(&tokens, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        command
            .args(["serve", "--db"])
            .arg(self.db())
            .arg("--socket")
            .arg(socket)
            .arg("--principals")
            .arg(&tokens)
            .arg("--vault")
            .arg(self.vault())
    }
}

/// A process that ends with the test.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn append(path: &Path, bytes: &[u8]) {
    fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
}

#[test]
fn verify_reports_a_file_that_was_damaged() {
    let rig = rig();
    let (s1, s2) = (key("s1"), key("s2"));
    rig.upload("rack", &s1, 0, b"one\n");
    rig.upload("rack", &s1, 4, b"one\ntwo\n");
    let s2_bytes: Vec<u8> = (0..400)
        .flat_map(|i| format!("line {i}\n").into_bytes())
        .collect();
    rig.upload("desk", &s2, 0, &s2_bytes);

    let out = rig.hive_vault("verify", &[]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(text(&out.stdout), "verified 2, failed 0, orphans 0\n");

    // Bytes past the recorded length (an append whose row update never happened) are not
    // part of the record and do not fail it.
    append(&rig.file(&s1, "rack"), b"\x28\xb5\x2f\xfdjunk");
    let out = rig.hive_vault("verify", &[]);
    assert!(out.status.success(), "{}", text(&out.stdout));
    assert_eq!(text(&out.stdout), "verified 2, failed 0, orphans 0\n");

    // One byte flipped in the middle of s2's file.
    let path = rig.file(&s2, "desk");
    let mut bytes = fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    fs::write(&path, &bytes).unwrap();
    let out = rig.hive_vault("verify", &[]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stdout));
    let said = text(&out.stdout);
    let lines: Vec<&str> = said.lines().collect();
    assert_eq!(lines.len(), 2, "{said}");
    assert!(
        lines[0].contains("claude s2@desk") && lines[0].contains("mismatch"),
        "{said}"
    );
    assert_eq!(lines[1], "verified 1, failed 1, orphans 0");

    // A file shorter than its recorded length fails too.
    bytes[mid] ^= 0x01;
    fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
    let out = rig.hive_vault("verify", &[]);
    assert_eq!(out.status.code(), Some(1));
    let said = text(&out.stdout);
    assert!(
        said.contains("claude s2@desk") && said.contains("fewer than"),
        "{said}"
    );
    assert!(
        said.ends_with("verified 1, failed 1, orphans 0\n"),
        "{said}"
    );
}

/// The row keeps the length from before a repack when the hive is killed between the repack's
/// rename and its record, or when the database is restored from a backup made before it. The
/// nightly unit repacks only after `verify` passed, and that repack is what puts the row right.
#[test]
fn a_file_repacked_since_its_row_was_written_passes_until_the_next_repack_records_it() {
    let Rig { dir, server } = rig();
    // Every look at the clock is a second later.
    let clock = AtomicI64::new(1_800_000_000);
    let rig = Rig {
        dir,
        server: server.with_clock(move || clock.fetch_add(1, Ordering::SeqCst)),
    };
    let k = key("s1");
    let mut whole = Vec::new();
    for i in 0..30 {
        let from = whole.len() as u64;
        whole.extend(format!("{i:059}\n").into_bytes());
        rig.upload("rack", &k, from, &whole);
    }
    let row = rig.row(&k, "rack");
    let packed = Vault::existing(&rig.vault())
        .unwrap()
        .repack(
            row.vault_path.as_deref().unwrap(),
            row.zst_len,
            row.raw_len,
            row.sha256.as_deref().unwrap(),
        )
        .unwrap();
    assert!(packed < row.zst_len);
    assert_eq!(rig.row(&k, "rack").zst_len, row.zst_len);

    let out = rig.hive_vault("verify", &[]);
    assert_eq!(text(&out.stdout), "verified 1, failed 0, orphans 0\n");
    assert!(out.status.success());
    let out = rig.hive_vault("cat", &["claude", "s1"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(out.stdout, whole);

    rig.call(
        "rack",
        Request::VaultRepack {
            idle_hours: 0,
            limit: 10,
        },
    );
    assert_eq!(rig.row(&k, "rack").zst_len, packed);
    assert_eq!(fs::metadata(rig.file(&k, "rack")).unwrap().len(), packed);
}

#[test]
fn verify_lists_files_no_row_names_and_still_exits_0() {
    let rig = rig();
    rig.upload("rack", &key("s1"), 0, b"one\n");
    let vault = rig.vault();
    // A file a restore left without a row, in a directory of its own and beside s1's.
    for rel in [
        "claude/desk/12-gone.jsonl.zst",
        "claude/rack/3-old.jsonl.zst",
    ] {
        fs::create_dir_all(vault.join(rel).parent().unwrap()).unwrap();
        fs::write(vault.join(rel), zstd::encode_all(&b"old\n"[..], 3).unwrap()).unwrap();
    }
    // Not orphans: the spool, and temporary files a crash left (names starting with '.').
    fs::write(vault.join(".spool/in-progress.zst"), b"half").unwrap();
    fs::write(vault.join("claude/rack/.1-s1.jsonl.zst.append"), b"half").unwrap();
    fs::create_dir_all(vault.join(".hidden")).unwrap();
    fs::write(vault.join(".hidden/x.zst"), b"x").unwrap();

    let out = rig.hive_vault("verify", &[]);
    assert!(out.status.success(), "{}", text(&out.stdout));
    assert_eq!(
        text(&out.stdout),
        "orphan: claude/desk/12-gone.jsonl.zst\n\
         orphan: claude/rack/3-old.jsonl.zst\n\
         verified 1, failed 0, orphans 2\n"
    );
}

#[test]
fn verify_skips_a_purged_row_unless_its_file_is_still_there() {
    let rig = rig();
    let (s1, s2) = (key("s1"), key("s2"));
    rig.upload("rack", &s1, 0, b"one\n");
    rig.upload("rack", &s2, 0, b"two\n");
    let left = rig.file(&s1, "rack");
    let gone = rig.file(&s2, "rack");
    let mut store = Store::open(&rig.db()).unwrap();
    store.mark_session_purged(&s1, None).unwrap();
    store.mark_session_purged(&s2, None).unwrap();
    fs::remove_file(&gone).unwrap();

    let out = rig.hive_vault("verify", &[]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stdout));
    let said = text(&out.stdout);
    let lines: Vec<&str> = said.lines().collect();
    assert_eq!(lines.len(), 2, "{said}");
    assert!(
        lines[0].contains("claude s1@rack")
            && lines[0].contains("purged, but its file is still in the vault"),
        "{said}"
    );
    assert_eq!(lines[1], "verified 0, failed 1, orphans 0");
    fs::remove_file(&left).unwrap();
    let out = rig.hive_vault("verify", &[]);
    assert!(out.status.success(), "{}", text(&out.stdout));
    assert_eq!(text(&out.stdout), "verified 0, failed 0, orphans 0\n");
}

#[test]
fn a_second_hive_is_refused_before_it_touches_the_running_hives_files() {
    let rig = rig();
    // The running hive: something answers on the socket, and an upload is in its spool.
    let socket = rig.dir.path().join("hive.sock");
    let _live = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    let spooled = rig.vault().join(".spool/in-progress.zst");
    fs::write(&spooled, b"half an upload").unwrap();
    // It is an older build, and so is its database: a `user_version` of 3 in the file's header.
    for end in ["", "-wal", "-shm"] {
        fs::remove_file(format!("{}{end}", rig.db().display())).unwrap();
    }
    drop(Store::open(&rig.db()).unwrap());
    let mut older = fs::read(rig.db()).unwrap();
    older[60..64].copy_from_slice(&3u32.to_be_bytes());
    fs::write(rig.db(), &older).unwrap();

    let mut second = hive_command();
    let out = rig.serving(&mut second, &socket).output().unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(
        text(&out.stderr).contains("another hive is already listening"),
        "{}",
        text(&out.stderr)
    );
    assert_eq!(fs::read(&spooled).unwrap(), b"half an upload");
    assert!(
        fs::read(rig.db()).unwrap() == older,
        "the database was migrated under the running hive"
    );
}

/// Whether the hive answers on `stream`: anything will do, a refusal included.
fn answers(stream: &mut UnixStream) -> bool {
    stream.write_all(b"{}\n").is_ok() && stream.read(&mut [0; 256]).is_ok_and(|n| n > 0)
}

fn comes_to_answer(socket: &Path) -> UnixStream {
    let start = Instant::now();
    loop {
        if let Ok(mut stream) = UnixStream::connect(socket)
            && answers(&mut stream)
        {
            return stream;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "no answer");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A line for the log is no reason to end, or to leave a call without its answer.
#[test]
fn a_hive_whose_log_nobody_reads_goes_on_serving() {
    let rig = rig();
    let socket = rig.dir.path().join("hive.sock");
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let mut command = hive_command();
    let serving = rig.serving(&mut command, &socket).stderr(writer);
    let _hive = Running(serving.spawn().unwrap());
    let mut stream = comes_to_answer(&socket);

    // Half written: the log says so, and the tokens the hive has stay good.
    fs::write(rig.dir.path().join("tokens.toml"), "[tok").unwrap();
    let token = "owner-token-0123456789abcdef";
    writeln!(
        stream,
        r#"{{"principal":"owner","token":"{token}","machine":"desk","request":{{"op":"ping"}}}}"#
    )
    .unwrap();
    let mut answer = [0; 256];
    let read = stream.read(&mut answer).unwrap();
    assert!(text(&answer[..read]).contains("pong"), "no answer");
}

/// Whoever comes when the system gives the hive no more threads is turned away. The others
/// keep their hive.
#[test]
fn a_hive_that_gets_no_more_threads_goes_on_serving() {
    let rig = rig();
    let socket = rig.dir.path().join("hive.sock");
    let mut command = hive_command();
    let serving = rig.serving(&mut command, &socket).stderr(Stdio::null());
    let hive = Running(serving.spawn().unwrap());
    let mut first = comes_to_answer(&socket);

    let limit = |to| prlimit(Some(Pid::from_child(&hive.0)), Resource::Nproc, to).unwrap();
    let before = limit(Rlimit {
        current: Some(0),
        ..getrlimit(Resource::Nproc)
    });
    let mut next = UnixStream::connect(&socket).unwrap();
    assert!(!answers(&mut next), "there was a thread for it");
    assert!(answers(&mut first), "the hive is gone");
    limit(before);
    comes_to_answer(&socket);
}

#[test]
fn cat_prints_the_original_bytes() {
    let rig = rig();
    let k = key("s1");
    // Two frames, as two uploads make them; and the same session id on another machine.
    let whole = b"{\"type\":\"user\"}\nthe second line\n".to_vec();
    rig.upload("rack", &k, 0, &whole[..16]);
    rig.upload("rack", &k, 16, &whole);
    rig.upload("desk", &k, 0, b"another machine's transcript\n");
    // Bytes past the recorded length are never printed.
    append(&rig.file(&k, "rack"), b"not part of the record");

    let out = rig.hive_vault("cat", &["--machine", "rack", "claude", "s1"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(out.stdout, whole);
    // As `reqall vault cat` words it.
    let out = rig.hive_vault("cat", &["--machine=desk", "--", "claude", "s1"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(out.stdout, b"another machine's transcript\n");

    // Without --machine, a session on two machines is not guessed at.
    let out = rig.hive_vault("cat", &["claude", "s1"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    let said = text(&out.stderr);
    assert!(said.contains("desk") && said.contains("rack"), "{said}");

    // A session the hive does not know.
    let out = rig.hive_vault("cat", &["--machine", "rack", "claude", "nope"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert!(
        text(&out.stderr).contains("no vault file"),
        "{}",
        text(&out.stderr)
    );
}

#[test]
fn verify_and_cat_change_nothing_in_the_vault() {
    let rig = rig();
    rig.upload("rack", &key("s1"), 0, b"one\n");
    // A spool file of an upload in progress, which Vault::open would clear.
    let spooled = rig.vault().join(".spool/in-progress.zst");
    fs::write(&spooled, b"half an upload").unwrap();
    assert!(rig.hive_vault("verify", &[]).status.success());
    assert!(rig.hive_vault("cat", &["claude", "s1"]).status.success());
    assert_eq!(fs::read(&spooled).unwrap(), b"half an upload");
    // A database that is not there is not created.
    let out = hive_command()
        .args(["vault", "verify", "--db"])
        .arg(rig.dir.path().join("none.db"))
        .arg("--vault")
        .arg(rig.vault())
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(!rig.dir.path().join("none.db").exists());
}

/// Runs `reqall hive` where no file can grow past 64 KiB, which a copy of the database does: a
/// full disk.
fn hive_on_a_full_disk(args: &[&Path]) -> Output {
    Command::new("bash")
        .args(["-c", "trap '' XFSZ; ulimit -f 64; exec \"$@\"", "bash"])
        .args([env!("CARGO_BIN_EXE_reqall"), "hive"])
        .args(args)
        .output()
        .unwrap()
}

/// What a failed copy leaves would fill the disk up a little more every night.
#[test]
fn a_backup_or_restore_that_does_not_fit_leaves_nothing_behind() {
    let rig = rig();
    let (db, backups) = (rig.db(), rig.dir.path().join("backup"));
    let out = hive_on_a_full_disk(&[
        "backup".as_ref(),
        "--db".as_ref(),
        &db,
        "--dir".as_ref(),
        &backups,
    ]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("backup to "));
    assert_eq!(names(&backups), [""; 0]);

    let plain = rig.dir.path().join("plain.db");
    reqall_hive::backup::backup_to_file(&db, &plain).unwrap();
    let home = rig.dir.path().join("elsewhere");
    fs::create_dir(&home).unwrap();
    let out = hive_on_a_full_disk(&[
        "restore".as_ref(),
        "--db".as_ref(),
        &home.join("hive.db"),
        "--from".as_ref(),
        &plain,
        "--socket".as_ref(),
        &home.join("hive.sock"),
    ]);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("copy to "));
    assert_eq!(names(&home), ["hive.db.lock"]);
}

/// The last line says what was done, and it was done: nobody has to be there to read it.
#[test]
fn a_finished_backup_whose_reader_has_left_is_no_failure() {
    let r = rig();
    let copies = r.dir.path().join("copies");
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out = hive_command()
        .args([
            Path::new("backup"),
            Path::new("--db"),
            &r.db(),
            Path::new("--dir"),
            &copies,
        ])
        .stdout(writer)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert_eq!(names(&copies).len(), 1);
}

fn names(dir: &Path) -> Vec<String> {
    fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect()
}
