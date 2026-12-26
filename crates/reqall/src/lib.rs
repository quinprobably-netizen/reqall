//! Shared memory for coding agents: the client side, and the hive that it looks after.

// The standard ones panic once the reader has left (`reqall list | head`), which would stop a
// command half way through its work. In the modules below these go on without it, and pass what
// they print through `cli::sanitize`, names of files included. Tests keep the standard ones, whose
// output the test runner holds back.
#[cfg(not(test))]
macro_rules! print {
    ($($arg:tt)*) => { crate::cli::put_stdout(&format!($($arg)*)) };
}
#[cfg(not(test))]
macro_rules! println {
    ($($arg:tt)*) => { crate::cli::put_stdout(&format!("{}\n", format_args!($($arg)*))) };
}
#[cfg(not(test))]
macro_rules! eprintln {
    ($($arg:tt)*) => { crate::cli::put_stderr(&format!("{}\n", format_args!($($arg)*))) };
}

pub mod cli;
pub mod client;
pub mod config;
pub mod coverage;
mod excerpts;
pub mod hook;
pub mod index;
pub mod mcp;
pub mod opener;
pub mod own_hive;
pub mod project;
pub mod proxy;
pub mod settings_text;
pub mod setup;
pub mod transcripts;
pub mod vault;

use std::io::Write as _;
use std::process::ExitCode;
use std::sync::OnceLock;

/// Why something meant for stdout did not get there.
static CUT_OFF: OnceLock<std::io::Error> = OnceLock::new();

/// Prints on stdout, and goes on whatever comes of it. A reader that has left (`reqall list |
/// head`) had what it wanted; what a full disk cut off is for [`finish`] to say.
pub(crate) fn print_out(text: &str) {
    let mut out = std::io::stdout().lock();
    if let Err(e) = out.write_all(text.as_bytes()).and_then(|()| out.flush())
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        let _ = CUT_OFF.set(e);
    }
}

/// The exit status of a command that ended with `code`: a failure when some of its output was
/// lost, since part of a listing would pass for the whole of it.
pub fn finish(code: ExitCode) -> ExitCode {
    match CUT_OFF.get() {
        Some(e) if code == ExitCode::SUCCESS => {
            cli::put_stderr(&format!("reqall: the output could not be written: {e}\n"));
            ExitCode::from(cli::EXIT_UNREACHABLE)
        }
        _ => code,
    }
}
