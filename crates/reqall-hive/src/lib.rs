// The standard ones panic once nobody reads any more: for want of a line in its log the hive would
// end or leave a call unanswered, and a finished backup would count as failed. Tests keep them,
// since the test runner holds their output back.
#[cfg(not(test))]
macro_rules! println {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stdout().lock(), $($arg)*);
    }};
}
#[cfg(not(test))]
macro_rules! eprintln {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stderr().lock(), $($arg)*);
    }};
}

pub mod backup;
pub mod command;
pub mod principals;
pub mod purge;
pub mod server;
pub mod uploads;
pub mod vault;
#[cfg(feature = "web")]
pub mod web;
