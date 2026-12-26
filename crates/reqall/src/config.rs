//! The client's configuration: `config.toml` in the config directory, `$REQALL_CONFIG_DIR` or
//! else `~/.config/reqall`, and `tokens.toml` (mode 0600). The tokens of a hive that the config
//! names are in the config directory too. Those of reqall's own hive are in the state directory
//! with its socket, so that whoever finds the one finds the other.
//!
//! Every setting has a default, and the file need not exist:
//!
//! ```toml
//! machine = "laptop"             # default: the host name
//! project_roots = ["~/code"]     # folders whose children are projects without being repositories
//! index_sessions = true          # file past sessions for session_search
//! keep_transcripts = false       # also keep every session's whole transcript, compressed
//! # hive = "ssh:server"          # a hive you run yourself; or "unix:/path/to/hive.sock"
//! ```
//!
//! Without `hive`, reqall looks after a hive of its own on this machine: it is started when
//! something first needs it, and a token is made for each agent the first time it calls. With
//! `hive`, starting it and making tokens (`reqall token add`) are up to you.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use reqall_core::{Principal, Tokens, TokensError};
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::client::Transport;
use crate::project::Projects;

pub const CONFIG_FILE: &str = "config.toml";
pub const TOKENS_FILE: &str = "tokens.toml";

/// `config.toml` as it is written.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigFile {
    machine: Option<String>,
    hive: Option<String>,
    #[serde(default)]
    project_roots: Vec<PathBuf>,
    index_sessions: Option<bool>,
    #[serde(default)]
    keep_transcripts: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// This machine's name, recorded as the author's machine on every write.
    pub machine: String,
    /// How to reach the hive: `unix:<path>` or `ssh:<host>`.
    pub hive: String,
    /// The hive is reqall's own: started when needed, and given a token for each new agent.
    pub managed: bool,
    /// Folders whose children are projects.
    pub project_roots: Vec<PathBuf>,
    /// Whether reqall's own hive files past sessions for `session_search`.
    pub index_sessions: bool,
    /// Whether it keeps their whole transcripts too.
    pub keep_transcripts: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot find the config directory: set REQALL_CONFIG_DIR or HOME")]
    NoDir,
    #[error("cannot read {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path} is not a valid config: {message}")]
    Invalid { path: PathBuf, message: String },
    #[error(transparent)]
    Tokens(#[from] TokensError),
}

/// `$REQALL_CONFIG_DIR`, else `$XDG_CONFIG_HOME/reqall`, else `~/.config/reqall`.
pub fn config_dir() -> Result<PathBuf, ConfigError> {
    let set = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = set("REQALL_CONFIG_DIR") {
        return Ok(PathBuf::from(dir));
    }
    if let Some(dir) = set("XDG_CONFIG_HOME") {
        return Ok(PathBuf::from(dir).join("reqall"));
    }
    set("HOME")
        .map(|home| PathBuf::from(home).join(".config").join("reqall"))
        .ok_or(ConfigError::NoDir)
}

/// This machine's reqall state directory: `$XDG_STATE_HOME/reqall`, else
/// `~/.local/state/reqall`. None when neither variable is set.
pub fn state_dir() -> Option<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    match var("XDG_STATE_HOME") {
        Some(state) => Some(PathBuf::from(state).join("reqall")),
        None => Some(PathBuf::from(var("HOME")?).join(".local/state/reqall")),
    }
}

/// Where the state directory notes whose config reqall's own hive goes by.
const FOLLOWED_FILE: &str = "config_dir";

/// The directory of the config that reqall's own hive goes by. Whichever program first needs the
/// hive starts it, perhaps with a config directory of its own, and there is one hive for all of
/// them. So it goes by the config of whoever ran `reqall setup`, there or not, else by the one in
/// the usual place, and by this environment's only where there is neither. It may name another hive,
/// and then reqall is to run none.
pub(crate) fn hive_config_dir() -> Result<PathBuf, ConfigError> {
    let here = config_dir()?;
    let noted = state_dir()
        .and_then(|state| fs::read_to_string(state.join(FOLLOWED_FILE)).ok())
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute());
    let usual = std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config/reqall"));
    let usual = usual.filter(|dir| dir.is_absolute() && dir.join(CONFIG_FILE).exists());
    Ok(noted.or(usual).unwrap_or(here))
}

/// Notes this environment's config, there or yet to be written, as the one that reqall's own hive
/// goes by.
pub(crate) fn follow_this_config() -> Result<(), String> {
    let here = config_dir().map_err(|e| e.to_string())?;
    let (Some(state), Some(name)) = (state_dir(), here.to_str()) else {
        return Ok(());
    };
    let path = state.join(FOLLOWED_FILE);
    let as_noted = fs::read_to_string(&path).is_ok_and(|noted| noted == name);
    if as_noted || !here.is_absolute() {
        return Ok(());
    }
    let _held = crate::index::lock_state_file(&path)?;
    save_state(&path, name)
}

/// The state `job` left in `path`, or an empty one when there is no such file yet.
pub(crate) fn load_state<T: DeserializeOwned + Default>(
    path: &Path,
    job: &str,
) -> Result<T, String> {
    match fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw)
            .map_err(|e| format!("malformed {job} state {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

/// Writes a job's state where only the owner can read it, under a temporary name first, so a
/// run killed mid-write leaves the old file whole. The job holds the lock of `path`, so that
/// name can always be the same, and what a killed run left there goes with the next save.
pub(crate) fn save_state(path: &Path, state: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("state path {} has no parent", path.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let _ = fs::remove_file(&tmp);
    let written = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .and_then(|mut f| {
            f.write_all(state.as_bytes())?;
            f.sync_all()
        })
        .and_then(|()| fs::rename(&tmp, path));
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", path.display()));
    }
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// The config and the tokens from the config directory.
pub fn load() -> Result<(Config, Tokens), ConfigError> {
    load_from(&config_dir()?)
}

/// The config and the tokens from `dir`. The tokens file must be mode 0600. Reqall's own hive
/// may have no tokens file yet.
pub fn load_from(dir: &Path) -> Result<(Config, Tokens), ConfigError> {
    let config = load_config_from(dir)?;
    let tokens = match Tokens::load(&tokens_path(dir, config.managed)?) {
        Err(TokensError::Read { source, .. })
            if config.managed && source.kind() == std::io::ErrorKind::NotFound =>
        {
            Tokens::default()
        }
        loaded => loaded?,
    };
    Ok((config, tokens))
}

/// Where the tokens are, for the config in `dir`. `managed`: for reqall's own hive.
pub(crate) fn tokens_path(dir: &Path, managed: bool) -> Result<PathBuf, ConfigError> {
    if managed {
        return Ok(state_dir().ok_or(ConfigError::NoDir)?.join(TOKENS_FILE));
    }
    Ok(dir.join(TOKENS_FILE))
}

/// Only `config.toml` from `dir`, or the defaults when there is none.
pub fn load_config_from(dir: &Path) -> Result<Config, ConfigError> {
    let path = dir.join(CONFIG_FILE);
    let text = match fs::read_to_string(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        read => read.map_err(|source| ConfigError::Read {
            path: path.clone(),
            source,
        })?,
    };
    let invalid = |message: String| ConfigError::Invalid {
        path: path.clone(),
        message,
    };
    let file: ConfigFile = toml::from_str(&text).map_err(|e| invalid(e.message().to_string()))?;
    let managed = file.hive.is_none();
    let hive = match file.hive {
        Some(hive) => hive,
        None => {
            let socket = own_socket().ok_or(ConfigError::NoDir)?;
            format!("unix:{}", socket.display())
        }
    };
    Transport::parse(&hive).map_err(|e| invalid(format!("hive: {e}")))?;
    let machine = file.machine.unwrap_or_else(host_name);
    if machine.trim().is_empty() {
        return Err(invalid("machine is empty".into()));
    }
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty());
    let project_roots = file
        .project_roots
        .into_iter()
        .map(|root| match (root.strip_prefix("~"), &home) {
            (Ok(rest), Some(home)) => PathBuf::from(home).join(rest),
            _ => root,
        })
        .collect();
    Ok(Config {
        machine,
        hive,
        managed,
        project_roots,
        index_sessions: file.index_sessions.unwrap_or(true),
        keep_transcripts: file.keep_transcripts,
    })
}

impl Config {
    /// Where projects are looked for, under `home`.
    pub fn projects(&self, home: &Path) -> Projects {
        Projects::new(home, &self.project_roots)
    }
}

/// The socket of reqall's own hive. It lies with the database and not in `$XDG_RUNTIME_DIR`,
/// which an agent's environment may lack: two addresses would mean two hives on one database.
pub fn own_socket() -> Option<PathBuf> {
    Some(state_dir()?.join("hive.sock"))
}

fn host_name() -> String {
    let name = rustix::system::uname();
    let name = name.nodename().to_string_lossy();
    // The hive refuses a longer one.
    let name: String = name.trim().chars().take(64).collect();
    if name.is_empty() {
        "this-machine".into()
    } else {
        name
    }
}

/// Makes a token for `principal` in this machine's tokens file, and answers the file as it is
/// then. For reqall's own hive only.
pub(crate) fn mint(principal: &Principal) -> Result<Tokens, ConfigError> {
    let path = tokens_path(Path::new(""), true)?;
    Tokens::ensure_principals(&path, std::slice::from_ref(principal))?;
    Ok(Tokens::load(&path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(text: &str) -> Result<Config, ConfigError> {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(CONFIG_FILE), text).unwrap();
        load_config_from(dir.path())
    }

    #[test]
    fn without_a_file_reqall_looks_after_its_own_hive() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = load_config_from(dir.path()).unwrap();
        assert!(cfg.managed && cfg.index_sessions && !cfg.keep_transcripts);
        assert!(cfg.hive.starts_with("unix:") && cfg.hive.ends_with("reqall/hive.sock"));
        assert!(!cfg.machine.is_empty());
        let beside = tokens_path(dir.path(), true).unwrap();
        assert_eq!(beside.parent(), own_socket().unwrap().parent());
    }

    #[test]
    fn a_hive_that_is_named_is_the_users_to_run() {
        let dir = tempfile::tempdir().unwrap();
        let text = "machine = \"desk\"\nhive = \"ssh:server\"\n";
        fs::write(dir.path().join(CONFIG_FILE), text).unwrap();
        let cfg = load_config_from(dir.path()).unwrap();
        assert!(!cfg.managed);
        assert_eq!(
            (cfg.machine.as_str(), cfg.hive.as_str()),
            ("desk", "ssh:server")
        );
        let missing = load_from(dir.path()).unwrap_err();
        assert!(missing.to_string().contains("tokens.toml"), "{missing}");
    }

    #[test]
    fn a_config_that_cannot_be_meant_is_refused() {
        for (text, why) in [
            ("hive = \"tcp:1.2.3.4\"", "not a hive address"),
            ("machine = \" \"", "machine is empty"),
            ("hvie = \"ssh:server\"", "unknown field"),
        ] {
            let e = config(text).unwrap_err().to_string();
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn a_root_may_start_at_the_home_directory() {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        let cfg = config("project_roots = [\"~/code\", \"/srv/work\"]").unwrap();
        assert_eq!(cfg.project_roots, [home.join("code"), "/srv/work".into()]);
    }
}
