//! Who is calling: the principals file maps each principal to its token, and every request's
//! envelope must carry the right one. When loaded from a file path, a changed file is
//! reloaded automatically so newly minted model tokens take effect without a restart.

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use reqall_core::sessions::MAX_SESSION_CHARS;
use reqall_core::wire::Envelope;
use reqall_core::{Author, Tokens, TokensError};

/// Longest `machine` name an envelope may carry (it is stored with every write).
const MAX_MACHINE_CHARS: usize = 64;

/// Tells one tokens file from the next. The time alone does not: two agents can each be given
/// a token within one tick of the file system's clock. Every save makes a new file.
type Stamp = (i64, i64, u64, u64);

fn stamp_of(path: &Path) -> Option<Stamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.mtime(), meta.mtime_nsec(), meta.ino(), meta.len()))
}

#[derive(Debug)]
struct Cached {
    tokens: Tokens,
    stamp: Option<Stamp>,
}

/// The hive's view of the tokens file.
#[derive(Debug)]
pub struct Principals {
    path: Option<PathBuf>,
    state: RwLock<Cached>,
}

impl Principals {
    /// Reads the principals file (the tokens file, mode 0600) at `path`.
    pub fn load(path: &Path) -> Result<Principals, TokensError> {
        let stamp = stamp_of(path);
        let tokens = Tokens::load(path)?;
        Ok(Principals {
            path: Some(path.to_path_buf()),
            state: RwLock::new(Cached { tokens, stamp }),
        })
    }

    pub fn from_tokens(tokens: Tokens) -> Principals {
        Principals {
            path: None,
            state: RwLock::new(Cached {
                tokens,
                stamp: None,
            }),
        }
    }

    fn reload_if_changed(&self) {
        let Some(path) = &self.path else {
            return;
        };
        let on_disk = stamp_of(path);
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            if guard.stamp == on_disk {
                return;
            }
        }
        match Tokens::load(path) {
            Ok(tokens) => {
                let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
                guard.tokens = tokens;
                guard.stamp = on_disk;
            }
            // The file is gone: whoever removed it meant to revoke every token. Keeping the
            // old ones in memory would leave them valid until the next restart.
            Err(TokensError::Read { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
                if guard.stamp.is_some() || guard.tokens.principals().next().is_some() {
                    eprintln!(
                        "reqall hive: the tokens file {} is gone: every token is refused until it is back",
                        path.display()
                    );
                }
                guard.tokens = Tokens::default();
                guard.stamp = None;
            }
            // Unreadable or malformed (half-written, wrong mode): keep the tokens that were
            // good, and look again on the next request.
            Err(e) => {
                eprintln!("reqall hive: failed to reload tokens file: {e}");
            }
        }
    }

    /// The author of `env`'s request, when its token is its principal's. The error is what
    /// the caller is told: it names the principal, never the token.
    pub fn authenticate(&self, env: &Envelope) -> Result<Author, String> {
        self.reload_if_changed();
        let valid = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            guard.tokens.check(&env.principal, &env.token)
        };
        if !valid {
            return Err(format!("bad credentials for {}", env.principal.name()));
        }
        // Both are stored with every write and printed on a note's info line.
        if reqall_core::validate::has_invisible_control(&env.machine)
            || env
                .session
                .as_deref()
                .is_some_and(reqall_core::validate::has_invisible_control)
        {
            return Err(
                "the machine name and session must not hold invisible or text-reordering characters"
                    .to_string(),
            );
        }
        if env.machine.trim().is_empty() || env.machine.chars().count() > MAX_MACHINE_CHARS {
            return Err(format!(
                "the machine name must be 1 to {MAX_MACHINE_CHARS} characters"
            ));
        }
        if env
            .session
            .as_ref()
            .is_some_and(|s| s.chars().count() > MAX_SESSION_CHARS)
        {
            return Err(format!(
                "the session must be at most {MAX_SESSION_CHARS} characters"
            ));
        }
        Ok(Author {
            principal: env.principal.clone(),
            machine: env.machine.clone(),
            session: env.session.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqall_core::Principal;
    use reqall_core::wire::Request;
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    use std::time::Duration;

    fn write_tokens(path: &Path, body: &str, mode: u32) {
        let _ = std::fs::remove_file(path);
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(path)
            .unwrap();
        // Exercise loose permissions even under a private umask.
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(std::fs::Permissions::from_mode(mode))
            .unwrap();
        f.write_all(body.as_bytes()).unwrap();
        // The reload is keyed on mtime: make sure the next write gets a later one.
        std::thread::sleep(Duration::from_millis(20));
    }

    fn env(principal: &str, token: &str) -> Envelope {
        Envelope {
            principal: Principal::parse(principal).unwrap(),
            token: token.into(),
            machine: "rack".into(),
            session: None,
            proto: reqall_core::wire::PROTO,
            request: Request::Ping,
        }
    }

    #[test]
    fn a_newly_minted_token_works_without_a_restart_and_a_replaced_one_stops() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.toml");
        write_tokens(
            &path,
            "[tokens]\nclaude = \"first-token-aaaaaaaaaaaaaaaa\"\n",
            0o600,
        );
        let p = Principals::load(&path).unwrap();
        assert!(
            p.authenticate(&env("claude", "first-token-aaaaaaaaaaaaaaaa"))
                .is_ok()
        );
        assert!(
            p.authenticate(&env("gemini-4-neon", "second-token-bbbbbbbbbbbbbbb"))
                .is_err()
        );

        write_tokens(
            &path,
            "[tokens]\nclaude = \"rotated-token-cccccccccccccc\"\ngemini-4-neon = \"second-token-bbbbbbbbbbbbbbb\"\n",
            0o600,
        );
        assert!(
            p.authenticate(&env("gemini-4-neon", "second-token-bbbbbbbbbbbbbbb"))
                .is_ok()
        );
        assert!(
            p.authenticate(&env("claude", "rotated-token-cccccccccccccc"))
                .is_ok()
        );
        let e = p
            .authenticate(&env("claude", "first-token-aaaaaaaaaaaaaaaa"))
            .unwrap_err();
        assert!(
            e.contains("bad credentials for claude") && !e.contains("first-token"),
            "{e}"
        );
    }

    #[test]
    fn a_broken_file_keeps_the_last_good_tokens_and_a_fixed_one_is_picked_up() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.toml");
        write_tokens(
            &path,
            "[tokens]\nclaude = \"first-token-aaaaaaaaaaaaaaaa\"\n",
            0o600,
        );
        let p = Principals::load(&path).unwrap();

        // Half-written.
        write_tokens(&path, "[tokens]\nclaude = \"first-tok", 0o600);
        assert!(
            p.authenticate(&env("claude", "first-token-aaaaaaaaaaaaaaaa"))
                .is_ok()
        );
        // Readable by others: refused as a tokens file, so the old tokens stand.
        write_tokens(
            &path,
            "[tokens]\nclaude = \"leaked-token-dddddddddddddd\"\n",
            0o644,
        );
        assert!(
            p.authenticate(&env("claude", "first-token-aaaaaaaaaaaaaaaa"))
                .is_ok()
        );
        assert!(
            p.authenticate(&env("claude", "leaked-token-dddddddddddddd"))
                .is_err()
        );

        write_tokens(
            &path,
            "[tokens]\nclaude = \"fixed-token-eeeeeeeeeeeeeee\"\n",
            0o600,
        );
        assert!(
            p.authenticate(&env("claude", "fixed-token-eeeeeeeeeeeeeee"))
                .is_ok()
        );
        assert!(
            p.authenticate(&env("claude", "first-token-aaaaaaaaaaaaaaaa"))
                .is_err()
        );
    }

    #[test]
    fn deleting_the_tokens_file_revokes_every_token_until_it_is_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.toml");
        write_tokens(
            &path,
            "[tokens]\nowner = \"owner-token-ffffffffffffffff\"\n",
            0o600,
        );
        let p = Principals::load(&path).unwrap();
        assert!(
            p.authenticate(&env("owner", "owner-token-ffffffffffffffff"))
                .is_ok()
        );

        std::fs::remove_file(&path).unwrap();
        assert!(
            p.authenticate(&env("owner", "owner-token-ffffffffffffffff"))
                .is_err()
        );
        assert!(
            p.authenticate(&env("owner", "owner-token-ffffffffffffffff"))
                .is_err()
        );

        write_tokens(
            &path,
            "[tokens]\nowner = \"owner-token-ffffffffffffffff\"\n",
            0o600,
        );
        assert!(
            p.authenticate(&env("owner", "owner-token-ffffffffffffffff"))
                .is_ok()
        );
    }

    #[test]
    fn a_machine_or_session_with_hidden_characters_is_refused() {
        let p = Principals::from_tokens(
            Tokens::parse("[tokens]\nclaude = \"first-token-aaaaaaaaaaaaaaaa\"\n").unwrap(),
        );
        let mut e = env("claude", "first-token-aaaaaaaaaaaaaaaa");
        e.machine = "ra\u{202E}ck".into();
        assert!(p.authenticate(&e).unwrap_err().contains("invisible"));
        let mut e = env("claude", "first-token-aaaaaaaaaaaaaaaa");
        e.session = Some("thread\u{E0041}".into());
        assert!(p.authenticate(&e).unwrap_err().contains("invisible"));
        assert!(
            p.authenticate(&env("claude", "first-token-aaaaaaaaaaaaaaaa"))
                .is_ok()
        );
    }

    #[test]
    fn an_overlong_machine_or_session_is_refused() {
        let p = Principals::from_tokens(
            Tokens::parse("[tokens]\nclaude = \"first-token-aaaaaaaaaaaaaaaa\"\n").unwrap(),
        );
        let mut e = env("claude", "first-token-aaaaaaaaaaaaaaaa");
        e.machine = "m".repeat(MAX_MACHINE_CHARS + 1);
        assert!(p.authenticate(&e).unwrap_err().contains("machine name"));
        let mut e = env("claude", "first-token-aaaaaaaaaaaaaaaa");
        e.session = Some("s".repeat(MAX_SESSION_CHARS + 1));
        assert!(p.authenticate(&e).unwrap_err().contains("session"));
    }
}
