//! The hive that reqall looks after itself: started when something first needs it, stopped with
//! `reqall hive stop`, and filing past sessions while it runs. All of it is this user's: the
//! database, the socket and the tokens lie in the state directory.

use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use clap::Subcommand;
use reqall_core::Principal;
use reqall_hive::command::{self, Command as HiveCommand, Paths};
use reqall_hive::server::Server;
use rustix::fs::OFlags;
use rustix::net::sockopt::socket_peercred;
use rustix::process::{Pid, Signal};

use crate::cli::EXIT_UNREACHABLE;
use crate::client::{Transport, check_peer};
use crate::config;
use crate::hook::this_exe;
use crate::index;
use crate::vault;

/// How long a hive may take to answer once started. The first start of a new version may
/// bring a large database to its schema.
const START_TIMEOUT: Duration = Duration::from_secs(20);
/// How long one may take to stop.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);
/// Between two passes over the transcripts.
const INDEX_EVERY: Duration = Duration::from_secs(300);
/// Between two looks at whether this hive is still the one to run.
const CHECK_EVERY: Duration = Duration::from_secs(5);
/// A log longer than this is begun again at the next start.
const MAX_LOG_BYTES: u64 = 1 << 20;
/// What a hive that reqall starts is given of its environment: where the files are, and none
/// of what an agent's session holds (its keys, or whose session it is).
const KEPT_ENV: [&str; 6] = ["HOME", "PATH", "USER", "LANG", "XDG_STATE_HOME", "TMPDIR"];

/// This process is the hive: it must not start another.
static SERVING: AtomicBool = AtomicBool::new(false);

#[derive(Subcommand, Debug)]
pub enum HiveCmd {
    /// Say whether the hive runs, and where its files are.
    Status,
    /// Stop the hive. It starts again when an agent next needs it.
    Stop,
    #[command(flatten)]
    Hive(HiveCommand),
}

/// Runs `reqall hive …`.
pub fn run(cmd: HiveCmd) -> ExitCode {
    let paths = match paths() {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("reqall hive: {e}");
            return ExitCode::from(EXIT_UNREACHABLE);
        }
    };
    match cmd {
        HiveCmd::Status => status(&paths),
        HiveCmd::Stop => match stop(&paths.socket) {
            Ok(true) => {
                println!("stopped");
                ExitCode::SUCCESS
            }
            Ok(false) => {
                println!("the hive was not running");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("reqall hive: {e}");
                ExitCode::FAILURE
            }
        },
        HiveCmd::Hive(serve @ HiveCommand::Serve { .. }) => {
            // One that is told where its files are is run by someone else, with other tokens.
            let plain = matches!(
                &serve,
                HiveCommand::Serve {
                    db: None,
                    socket: None,
                    principals: None,
                    ..
                }
            );
            // Taken for the config of a named hive, one with a mistake in it would leave a hive
            // that never looks at it again.
            if plain
                && let Err(e) = config::config_dir().and_then(|dir| config::load_config_from(&dir))
            {
                eprintln!("reqall hive: {e}");
                return ExitCode::FAILURE;
            }
            let own = plain && is_managed();
            SERVING.store(true, Ordering::Relaxed);
            if own && let Err(e) = config::mint(&Principal::owner()) {
                eprintln!("reqall hive: {e}");
                return ExitCode::FAILURE;
            }
            // Out of the terminal's session, or closing the terminal would end it. Fails where
            // this process leads a group already, which is one that a service manager started.
            let _ = rustix::process::setsid();
            if !own {
                // One that the config has only now begun to name takes over the database of the
                // hive that reqall ran until then, which ends once it has seen that.
                if let HiveCommand::Serve { db: None, .. } = &serve {
                    command::wait_for_database(&paths.db, CHECK_EVERY * 4);
                }
                return command::run(serve, &paths, |_| {});
            }
            let wanted = Wanted::now();
            let serve = wanted.apply(serve, &paths);
            command::run(serve, &paths, move |server| {
                let (index, keep) = (wanted.index, wanted.keep);
                std::thread::spawn(move || {
                    loop {
                        file_sessions(index, keep);
                        std::thread::sleep(INDEX_EVERY);
                    }
                });
                // Apart from the filing, which can take long.
                std::thread::spawn(move || end_when_outdated(&wanted, &server));
            })
        }
        HiveCmd::Hive(offline) => {
            // These need the database to themselves. An agent could start the hive again right
            // after a stop, so it is stopped here, and the command holds the database's lock.
            let own = matches!(
                &offline,
                HiveCommand::Purge { db: None, .. }
                    | HiveCommand::PurgeSession { db: None, .. }
                    | HiveCommand::Restore { db: None, .. }
            );
            if own
                && is_managed()
                && let Err(e) = stop(&paths.socket)
            {
                eprintln!("reqall hive: {e}");
                return ExitCode::FAILURE;
            }
            command::run(offline, &paths, |_| {})
        }
    }
}

fn is_managed() -> bool {
    config::config_dir()
        .and_then(|dir| config::load_config_from(&dir))
        .is_ok_and(|cfg| cfg.managed)
}

/// Where this user's hive keeps its files. One that the config names listens where it says, and
/// takes the tokens that `reqall token add` makes for it.
fn paths() -> Result<Paths, String> {
    let state = config::state_dir().ok_or("HOME is not set")?;
    let named = || {
        let dir = config::config_dir().ok()?;
        let cfg = config::load_config_from(&dir).ok()?;
        match Transport::parse(&cfg.hive) {
            Ok(Transport::Unix(socket)) if !cfg.managed => Some((socket, dir)),
            _ => None,
        }
    };
    let (socket, tokens) = named().unwrap_or_else(|| (state.join("hive.sock"), state.clone()));
    Ok(Paths {
        db: state.join("hive.db"),
        socket,
        principals: tokens.join(config::TOKENS_FILE),
        vault: state.join("vault"),
    })
}

/// What the config asks of the hive that is fixed once it serves.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Wanted {
    /// Whose config it is.
    dir: PathBuf,
    /// Whether it could be read. Nothing is filed by one that could not.
    valid: bool,
    /// Whether it still asks for this hive, and not for one that it names.
    managed: bool,
    /// Past sessions can be searched.
    index: bool,
    /// Whole transcripts are kept.
    keep: bool,
}

impl Wanted {
    fn now() -> Wanted {
        let dir = config::hive_config_dir().unwrap_or_default();
        let cfg = config::load_config_from(&dir).ok();
        Wanted {
            dir,
            valid: cfg.is_some(),
            managed: cfg.as_ref().is_some_and(|cfg| cfg.managed),
            index: cfg.as_ref().is_some_and(|cfg| cfg.index_sessions),
            keep: cfg.is_some_and(|cfg| cfg.keep_transcripts),
        }
    }

    fn apply(&self, mut serve: HiveCommand, paths: &Paths) -> HiveCommand {
        if let HiveCommand::Serve {
            vault,
            no_transcript_index,
            ..
        } = &mut serve
        {
            *no_transcript_index |= !self.index;
            if self.keep {
                vault.get_or_insert_with(|| paths.vault.clone());
            }
        }
        serve
    }
}

/// Ends the hive once it is out of date, because a newer program took this one's place or the
/// config asks for something else. The next agent that calls starts it as it should be.
fn end_when_outdated(wanted: &Wanted, server: &Server) {
    loop {
        std::thread::sleep(CHECK_EVERY);
        let replaced = std::fs::read_link("/proc/self/exe").is_ok_and(|exe| exe != this_exe());
        let now = Wanted::now();
        // A config that cannot be read now says nothing.
        if replaced || now.valid && now != *wanted {
            eprintln!("reqall hive: out of date, ending");
            server.exit_when_idle();
        }
    }
}

/// Files the new turns of past sessions.
fn file_sessions(index: bool, keep: bool) {
    if index {
        match index::run_once(&index::Options::default()) {
            Ok(tally) => {
                for error in tally.errors {
                    eprintln!("reqall hive: sessions: {error}");
                }
            }
            Err(e) => eprintln!("reqall hive: sessions: {e}"),
        }
    }
    if keep {
        vault::push_quietly();
    }
}

fn status(paths: &Paths) -> ExitCode {
    let code = match UnixStream::connect(&paths.socket) {
        Ok(stream) => {
            let pid = socket_peercred(&stream).map(|cred| cred.pid.as_raw_nonzero());
            match pid {
                Ok(pid) => println!("running, process {pid}"),
                Err(_) => println!("running"),
            }
            ExitCode::SUCCESS
        }
        Err(_) => {
            println!("not running (it starts when an agent first needs it)");
            ExitCode::FAILURE
        }
    };
    if is_managed()
        && let Ok(dir) = config::hive_config_dir()
    {
        println!("config:   {}", dir.join(config::CONFIG_FILE).display());
    }
    println!("memories: {}", paths.db.display());
    println!("log:      {}", log_path(&paths.socket).display());
    code
}

/// Beside the socket.
fn log_path(socket: &Path) -> PathBuf {
    socket.with_file_name("hive.log")
}

/// Whether a hive answers on `socket`. One that is still opening its database, which can take a
/// while after an upgrade, is waited for; one that gives up closes the connection.
fn answers(socket: &Path) -> bool {
    let ask = || -> std::io::Result<bool> {
        let mut stream = UnixStream::connect(socket)?;
        stream.set_read_timeout(Some(START_TIMEOUT))?;
        // No request, so it needs no token. Any answer to it will do.
        stream.write_all(b"{}\n")?;
        // Read to its end: the hive takes a caller who leaves before that for a lost one.
        let mut said = String::new();
        BufReader::new(stream).read_line(&mut said)?;
        Ok(said.ends_with('\n'))
    };
    ask().unwrap_or(false)
}

/// Starts the hive unless one answers on `socket`, and waits until it does.
pub(crate) fn ensure_running(socket: &Path) -> Result<(), String> {
    if SERVING.load(Ordering::Relaxed) || answers(socket) {
        return Ok(());
    }
    // The hive keeps what this config says it may, so nobody else's stands in for it.
    let goes_by = config::hive_config_dir().map_err(|e| e.to_string())?;
    let file = goes_by.join(config::CONFIG_FILE);
    let cfg = config::load_config_from(&goes_by)
        .map_err(|e| format!("the hive was not started, as its config cannot be read: {e}"))?;
    if !cfg.managed {
        return Err(format!(
            "the hive was not started: {} names another one, {}, which this config has to name too",
            file.display(),
            cfg.hive
        ));
    }
    let log = log_path(socket);
    let named = |e: std::io::Error| format!("{}: {e}", log.display());
    if let Some(dir) = log.parent() {
        std::fs::create_dir_all(dir).map_err(named)?;
    }
    // Others may be starting one at this moment, with the same log.
    let out = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(OFlags::NOFOLLOW.bits() as i32)
        .open(&log)
        .map_err(named)?;
    let mut before = out.metadata().map_err(named)?.len();
    if before > MAX_LOG_BYTES {
        out.set_len(0).map_err(named)?;
        before = 0;
    }
    let err = out.try_clone().map_err(named)?;
    let exe = this_exe();
    let mut child = Command::new(&exe)
        .args(["hive", "serve"])
        .env_clear()
        .envs(
            KEPT_ENV
                .iter()
                .filter_map(|key| Some((key, std::env::var_os(key)?))),
        )
        .env("REQALL_CONFIG_DIR", goes_by)
        .current_dir("/")
        .stdin(Stdio::null())
        .stdout(out)
        .stderr(err)
        .spawn()
        .map_err(|e| format!("cannot start the hive ({}): {e}", exe.display()))?;
    let started = Instant::now();
    let mut ended = None;
    loop {
        if answers(socket) {
            // Taken note of when it ends: until then a stopped hive would still look alive.
            std::thread::spawn(move || child.wait());
            return Ok(());
        }
        // One that ended may have lost to another started at the same moment, whose socket
        // then answers shortly.
        if ended.is_none() && matches!(child.try_wait(), Ok(Some(_))) {
            ended = Some(Instant::now());
        }
        if started.elapsed() > START_TIMEOUT
            || ended.is_some_and(|at| at.elapsed() > Duration::from_secs(2))
        {
            let said = std::fs::read(&log).unwrap_or_default();
            let said = said.get(before as usize..).unwrap_or_default();
            let said = String::from_utf8_lossy(said);
            let last = said.lines().last().unwrap_or("it said nothing");
            return Err(format!(
                "the hive did not start: {last} (see {})",
                log.display()
            ));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Stops the hive that answers on `socket` when it is not this program: an older version, whose
/// file a newer one has replaced.
pub(crate) fn stop_outdated(socket: &Path) -> Result<(), String> {
    let Ok(stream) = UnixStream::connect(socket) else {
        return Ok(());
    };
    let Ok(cred) = socket_peercred(&stream) else {
        return Ok(());
    };
    let runs = std::fs::read_link(format!("/proc/{}/exe", cred.pid.as_raw_nonzero()));
    // The kernel adds " (deleted)" to a program whose file is gone.
    if runs.is_ok_and(|runs| runs != this_exe()) {
        stop(socket)?;
    }
    Ok(())
}

/// Stops the hive that answers on `socket`. Answers whether there was one.
pub(crate) fn stop(socket: &Path) -> Result<bool, String> {
    let Ok(stream) = UnixStream::connect(socket) else {
        return Ok(false);
    };
    // Something else may answer there, by way of a link: a session bus, say.
    if socket.is_symlink() {
        return Err(format!(
            "{} is a link, not a hive's socket",
            socket.display()
        ));
    }
    check_peer(&stream, socket)?;
    // The process at the other end of the socket, so that no other one is ever signalled.
    let cred = socket_peercred(&stream).map_err(|e| format!("who serves the socket: {e}"))?;
    let pid: Pid = cred.pid;
    let runs = std::fs::read(format!("/proc/{}/cmdline", pid.as_raw_nonzero()));
    let runs = runs.map_err(|e| format!("what serves the socket: {e}"))?;
    let mut words = runs.split(|&b| b == 0).skip(1);
    if words.next() != Some(b"hive") || words.next() != Some(b"serve") {
        return Err(format!(
            "process {} on {} is not a hive",
            pid.as_raw_nonzero(),
            socket.display()
        ));
    }
    rustix::process::kill_process(pid, Signal::TERM)
        .map_err(|e| format!("cannot stop process {}: {e}", pid.as_raw_nonzero()))?;
    drop(stream);
    let started = Instant::now();
    while rustix::process::test_kill_process(pid).is_ok() {
        if started.elapsed() > STOP_TIMEOUT {
            return Err(format!("process {} did not stop", pid.as_raw_nonzero()));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(true)
}
