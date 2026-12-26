//! `reqall`: shared memory for coding agents.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use reqall::cli::{self, Manual};

#[derive(Parser)]
#[command(
    name = "reqall",
    version,
    about = "Shared memory for your coding agents, whichever harness they run in"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Put the memory into the agent harnesses on this machine. Shows every change first.
    Setup(reqall::setup::Options),
    /// The hive that holds the memories: its state, backups, and removing a leaked secret.
    Hive {
        #[command(subcommand)]
        action: reqall::own_hive::HiveCmd,
    },
    /// File the turns of recent agent sessions for session_search, now. The hive does so itself
    /// every few minutes.
    Index(reqall::index::Options),
    /// Carry hive lines between stdin/stdout and the local hive socket (for `ssh <host> reqall proxy`).
    Proxy {
        /// The hive's socket (default: the config's).
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// What a harness runs as its hook: `hook prompt` prints a session's first-message brief.
    /// `reqall setup` installs it.
    Hook {
        #[command(subcommand)]
        action: reqall::hook::HookCmd,
    },
    /// Serve the shared memory to an agent session as MCP tools over stdio: recall, remember,
    /// forget, restore, show, list, session_search, session_turn, alias, handoff, brief and
    /// file_history.
    Mcp {
        /// Principal (model id) to authenticate as, exactly: overrides T3 thread/env/client
        /// detection, and is never replaced by its family's token.
        #[arg(long)]
        principal: Option<String>,
    },
    /// Inspect or mint individual 256-bit tokens (never prints secret values). Tokens are
    /// minted in the hive's tokens.toml, over ssh when the hive is on another machine.
    Token {
        #[command(subcommand)]
        action: cli::TokenCmd,
    },
    /// The vault: every agent session's whole transcript, compressed, kept by the hive.
    Vault {
        #[command(subcommand)]
        action: cli::VaultCmd,
    },
    /// Compare the agent transcripts on this machine with what the hive's vault holds and list
    /// every gap. Exit 1 when there is a gap, 2 when the hive cannot be reached.
    Coverage {
        /// Also check a copy of the vault in this directory: every session of every machine
        /// uploaded over 26 hours ago must be there, whole.
        #[arg(long, value_name = "DIR")]
        copy: Option<PathBuf>,
        /// A transcript written to within this many seconds is not yet a gap.
        #[arg(long, value_name = "N", default_value_t = reqall::coverage::MAX_IDLE_SECS)]
        max_idle_secs: u64,
    },
    #[command(flatten)]
    Manual(Manual),
}

fn main() -> ExitCode {
    // What reqall writes is for this user alone, whatever the login says.
    rustix::process::umask(rustix::fs::Mode::from_raw_mode(0o077));
    reqall::finish(run())
}

fn run() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => return cli::usage(&e),
    };
    // A blind review seat must not read the hive at all: every command that could reach it
    // refuses. `hook` and `mcp` answer for themselves (silence, and a refusing tool result).
    if reqall::hook::blind() && !matches!(cli.command, Command::Hook { .. } | Command::Mcp { .. }) {
        eprintln!("{}", reqall::hook::BLIND);
        return ExitCode::from(cli::EXIT_REFUSED);
    }
    match cli.command {
        Command::Proxy { socket } => {
            let result = reqall::proxy::socket_path(socket).and_then(|socket| {
                reqall::proxy::run(&socket, std::io::stdin(), std::io::stdout().lock())
                    .map_err(|e| e.to_string())
            });
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("hive unreachable: {}", cli::sanitize(&e));
                    ExitCode::from(cli::EXIT_UNREACHABLE)
                }
            }
        }
        Command::Setup(options) => reqall::setup::run(&options),
        Command::Hive { action } => reqall::own_hive::run(action),
        Command::Index(options) => reqall::index::run(&options),
        Command::Hook { action } => reqall::hook::run(action),
        Command::Mcp { principal } => reqall::mcp::run(principal),
        Command::Token { action } => cli::run_token(action),
        Command::Vault { action } => cli::run_vault(action),
        Command::Coverage {
            copy,
            max_idle_secs,
        } => cli::run_coverage(copy, max_idle_secs),
        Command::Manual(command) => cli::run(command),
    }
}
