//! The tokens file shared by the hive and its clients: TOML with a `[tokens]` table mapping
//! each principal (`owner`, `llama`, `gemma`, and each model id such as `claude-opus-5-5`,
//! `gpt-6.2-sol`, `gemini-4-neon`) to its individual 256-bit secret. The file must be mode 0600,
//! and no two principals may share a token.
//!
//! No token is ever printed: `Debug` redacts them, and a parse error names only the file and
//! the line, since TOML's own messages quote the source text.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::Principal;

#[derive(Debug, thiserror::Error)]
pub enum TokensError {
    #[error("cannot read tokens file {path}: {source}")]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "tokens file {path} is readable by group or others (mode {mode:04o}); run: chmod 600 {path}"
    )]
    NotPrivate { path: PathBuf, mode: u32 },
    #[error(
        "tokens file {path} is not valid ({reason}); it needs a [tokens] table mapping each principal to a unique token"
    )]
    Invalid { path: PathBuf, reason: String },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    tokens: BTreeMap<Principal, String>,
}

/// Each principal's token, as read from the tokens file.
#[derive(Clone, Default)]
pub struct Tokens {
    by_principal: BTreeMap<Principal, String>,
}

impl fmt::Debug for Tokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let who: Vec<&str> = self.by_principal.keys().map(Principal::name).collect();
        f.debug_struct("Tokens")
            .field("principals", &who)
            .finish_non_exhaustive()
    }
}

impl Tokens {
    /// Reads the tokens file at `path`, refusing one that group or others can read or write.
    /// The mode is checked on the opened file, so it is the file that is then read.
    pub fn load(path: &Path) -> Result<Tokens, TokensError> {
        let read_err = |source| TokensError::Read {
            path: path.to_path_buf(),
            source,
        };
        let mut file = std::fs::File::open(path).map_err(read_err)?;
        let mode = file.metadata().map_err(read_err)?.permissions().mode() & 0o7777;
        if mode & 0o077 != 0 {
            return Err(TokensError::NotPrivate {
                path: path.to_path_buf(),
                mode,
            });
        }
        let mut text = String::new();
        file.read_to_string(&mut text).map_err(read_err)?;
        Tokens::parse(&text).map_err(|reason| TokensError::Invalid {
            path: path.to_path_buf(),
            reason,
        })
    }

    /// Parses the file's text. The error says where, never what (it could quote a token).
    pub fn parse(text: &str) -> Result<Tokens, String> {
        let file: File = toml::from_str(text).map_err(|e| match e.span() {
            Some(span) => format!(
                "error on line {}",
                1 + text[..span.start].matches('\n').count()
            ),
            None => "malformed".to_string(),
        })?;
        if let Some((p, _)) = file.tokens.iter().find(|(_, t)| t.trim().is_empty()) {
            return Err(format!("the token for {} is empty", p.name()));
        }
        // A token that two principals share proves nothing about which of them is calling.
        // Principals are sorted by name (BTreeMap), and only their names are ever shown.
        let ordered: Vec<(&Principal, &String)> = file.tokens.iter().collect();
        let mut shared: Vec<&str> = Vec::new();
        for (i, (_, token)) in ordered.iter().enumerate() {
            let same: Vec<&str> = ordered[i..]
                .iter()
                .filter(|(_, other)| other == token)
                .map(|(q, _)| q.name())
                .collect();
            if same.len() > 1 {
                shared = same;
                break;
            }
        }
        if let Some((last, first)) = shared.split_last() {
            return Err(format!("{} and {last} share one token", first.join(", ")));
        }
        Ok(Tokens {
            by_principal: file.tokens,
        })
    }

    /// `principal`'s token, if the file has one.
    pub fn get(&self, principal: &Principal) -> Option<&str> {
        self.by_principal.get(principal).map(String::as_str)
    }

    /// All configured principals in deterministic order.
    pub fn principals(&self) -> impl Iterator<Item = &Principal> {
        self.by_principal.keys()
    }

    /// Whether `token` is `principal`'s. Compares digests, so the time taken says nothing
    /// about how much of the token was right.
    pub fn check(&self, principal: &Principal, token: &str) -> bool {
        self.get(principal)
            .is_some_and(|known| Sha256::digest(known) == Sha256::digest(token))
    }

    /// Generates a fresh 256-bit (32-byte) random lowercase hex token from `/dev/urandom`.
    pub fn mint_token() -> std::io::Result<String> {
        let mut buf = [0u8; 32];
        let mut urandom = std::fs::File::open("/dev/urandom")?;
        urandom.read_exact(&mut buf)?;
        let mut hex = String::with_capacity(64);
        for b in buf {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex)
    }

    /// Waits until nothing else is changing the tokens file at `path`, and keeps others from it
    /// until the answer is dropped: sessions each told to mint a token for their model do so at
    /// the same moment. Taken before reading what [`Tokens::save`] will write. It is the folder
    /// that is locked, so no file is left behind.
    pub fn lock(path: &Path) -> Result<std::fs::File, TokensError> {
        let folder = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        std::fs::create_dir_all(folder)
            .and_then(|()| std::fs::File::open(folder))
            .and_then(|folder| folder.lock().map(|()| folder))
            .map_err(|source| TokensError::Read {
                path: path.to_path_buf(),
                source,
            })
    }

    /// Ensures every principal in `principals` has an individual 256-bit token in `path`,
    /// preserving all existing tokens and writing atomically with mode 0600.
    /// Returns the list of principals that were newly minted.
    pub fn ensure_principals(
        path: &Path,
        principals: &[Principal],
    ) -> Result<Vec<Principal>, TokensError> {
        let held = Tokens::lock(path)?;
        // Only no file at all is an empty one: what is saved below takes the place of any other.
        let (mut existing, there) = match Tokens::load(path) {
            Err(TokensError::Read { source, .. }) if source.kind() == ErrorKind::NotFound => {
                (Tokens::default(), false)
            }
            loaded => (loaded?, true),
        };
        let mut added = Vec::new();
        for p in principals {
            if !existing.by_principal.contains_key(p) {
                let tok = Tokens::mint_token().map_err(|source| TokensError::Read {
                    path: path.to_path_buf(),
                    source,
                })?;
                existing.by_principal.insert(p.clone(), tok);
                added.push(p.clone());
            }
        }
        if added.is_empty() && there {
            return Ok(added);
        }
        existing.save(path, &held)?;
        Ok(added)
    }

    /// Writes this token map atomically to `path` with mode 0600. `_held` is what
    /// [`Tokens::lock`] gave.
    pub fn save(&self, path: &Path, _held: &std::fs::File) -> Result<(), TokensError> {
        let io_err = |source| TokensError::Read {
            path: path.to_path_buf(),
            source,
        };
        let tmp = path.with_extension("toml.tmp");
        // Left by a killed run, or a link that someone put there.
        match std::fs::remove_file(&tmp) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(io_err(e)),
            _ => {}
        }
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(io_err)?;
        writeln!(
            f,
            "# reqall principals' tokens (mode 0600). Shared by the hive and its clients."
        )
        .map_err(io_err)?;
        writeln!(f, "[tokens]").map_err(io_err)?;
        for (p, tok) in &self.by_principal {
            let key = if p.name().contains('.') {
                format!("\"{}\"", p.name())
            } else {
                p.name().to_owned()
            };
            let tok = toml::Value::String(tok.clone());
            writeln!(f, "{key} = {tok}").map_err(io_err)?;
        }
        f.sync_all().map_err(io_err)?;
        drop(f);
        std::fs::rename(&tmp, path).map_err(io_err)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    const GOOD: &str = "[tokens]\nowner = \"o-secret\"\nclaude = \"c-secret\"\nllama = \"d-secret\"\ngemma = \"gemma-secret\"\n\"gpt-6.2-sol\" = \"g-secret\"\ngemini-4-neon = \"n-secret\"\n";

    fn write(dir: &Path, mode: u32, text: &str) -> PathBuf {
        let path = dir.join("tokens.toml");
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(&path)
            .unwrap();
        f.write_all(text.as_bytes()).unwrap();
        // The umask may have cleared bits; set exactly what the test asked for.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        path
    }

    #[test]
    fn loads_standard_and_model_principals() {
        let dir = tempfile::tempdir().unwrap();
        let t = Tokens::load(&write(dir.path(), 0o600, GOOD)).unwrap();
        assert_eq!(t.get(&Principal::llama()), Some("d-secret"));
        assert!(t.check(&Principal::claude(), "c-secret"));
        assert!(t.check(&Principal::parse("gpt-6.2-sol").unwrap(), "g-secret"));
        assert!(t.check(&Principal::parse("gemini-4-neon").unwrap(), "n-secret"));
        assert!(!t.check(&Principal::claude(), "o-secret"));
        assert!(!t.check(&Principal::claude(), ""));
    }

    #[test]
    fn refuses_a_file_others_can_read() {
        for mode in [0o644, 0o640, 0o604, 0o620] {
            let dir = tempfile::tempdir().unwrap();
            let path = write(dir.path(), mode, GOOD);
            let e = Tokens::load(&path).unwrap_err().to_string();
            assert!(e.contains(&path.display().to_string()), "{e}");
            assert!(e.contains("chmod 600"), "{e}");
        }
    }

    #[test]
    fn a_missing_principal_has_no_token() {
        let t = Tokens::parse("[tokens]\nclaude = \"c\"\n").unwrap();
        assert_eq!(t.get(&Principal::gemma()), None);
        assert!(!t.check(&Principal::gemma(), ""));
    }

    #[test]
    fn errors_never_quote_a_token() {
        for bad in [
            "[tokens]\nclaude = \"c-secret\"\n\"BAD NAME\" = \"b-secret\"\n",
            "[tokens]\nclaude = c-secret\n",
            "[tokens]\nclaude = \"c-secret\"\nowner = 12345678\n",
        ] {
            let e = Tokens::parse(bad).unwrap_err();
            assert!(!e.contains("secret") && !e.contains("12345678"), "{e}");
            assert!(e.contains("line"), "{e}");
        }
        assert!(Tokens::parse("[tokens]\nclaude = \" \"\n").is_err());
    }

    #[test]
    fn two_principals_cannot_share_a_token() {
        let e = Tokens::parse(
            "[tokens]\nowner = \"same-secret\"\nclaude = \"other-secret\"\ngemma = \"same-secret\"\n",
        )
        .unwrap_err();
        assert_eq!(e, "gemma and owner share one token");
        let e = Tokens::parse(
            "[tokens]\ngemma = \"same-secret\"\nllama = \"same-secret\"\nowner = \"same-secret\"\n",
        )
        .unwrap_err();
        assert_eq!(e, "gemma, llama and owner share one token");
        // Through the file, the error still names the principals and never the token.
        let dir = tempfile::tempdir().unwrap();
        let path = write(
            dir.path(),
            0o600,
            "[tokens]\nowner = \"same-secret\"\nclaude = \"same-secret\"\n",
        );
        let e = Tokens::load(&path).unwrap_err().to_string();
        assert!(e.contains("claude and owner share one token"), "{e}");
        assert!(!e.contains("secret"), "{e}");
        // Tokens that differ are fine, even by one character.
        assert!(Tokens::parse("[tokens]\nowner = \"secret-1\"\nclaude = \"secret-2\"\n").is_ok());
    }

    #[test]
    fn debug_shows_who_but_not_the_tokens() {
        let t = Tokens::parse(GOOD).unwrap();
        let shown = format!("{t:?}");
        assert!(!shown.contains("secret"), "{shown}");
        assert!(shown.contains("claude"), "{shown}");
        assert!(shown.contains("gpt-6.2-sol"), "{shown}");
    }

    #[test]
    fn ensure_principals_mints_256_bit_unique_tokens_and_preserves_existing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.toml");
        let p1 = Principal::owner();
        let p2 = Principal::parse("gpt-6.2-sol").unwrap();
        let p3 = Principal::parse("gemini-4-neon").unwrap();

        let added = Tokens::ensure_principals(&path, &[p1.clone(), p2.clone()]).unwrap();
        assert_eq!(added, vec![p1.clone(), p2.clone()]);
        let first = Tokens::load(&path).unwrap();
        assert_eq!(first.get(&p1).unwrap().len(), 64);
        assert_eq!(first.get(&p2).unwrap().len(), 64);
        assert_ne!(first.get(&p1), first.get(&p2));

        // Second call keeps existing tokens and only adds the new one.
        let added2 =
            Tokens::ensure_principals(&path, &[p1.clone(), p2.clone(), p3.clone()]).unwrap();
        assert_eq!(added2, vec![p3.clone()]);
        let second = Tokens::load(&path).unwrap();
        assert_eq!(second.get(&p1), first.get(&p1));
        assert_eq!(second.get(&p2), first.get(&p2));
        assert_eq!(second.get(&p3).unwrap().len(), 64);
    }

    /// As when several sessions are each told to mint a token for their model.
    #[test]
    fn tokens_added_at_the_same_moment_all_stay() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), 0o600, "[tokens]\nowner = \"o-secret\"\n");
        let new: Vec<Principal> = (0..8)
            .map(|n| Principal::parse(&format!("model-{n}")).unwrap())
            .collect();
        std::thread::scope(|s| {
            for p in new.chunks(1) {
                s.spawn(|| Tokens::ensure_principals(&path, p).unwrap());
            }
        });
        let tokens = Tokens::load(&path).unwrap();
        assert_eq!(tokens.get(&Principal::owner()), Some("o-secret"));
        assert!(new.iter().all(|p| tokens.get(p).is_some()), "{tokens:?}");
    }

    /// It may well be there: the new file would hold the new token and none of the others.
    #[test]
    fn a_tokens_file_that_cannot_be_looked_at_is_not_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.toml");
        // A link that leads round in a circle: an error for everyone, but no missing file.
        std::os::unix::fs::symlink(&path, &path).unwrap();
        let added = Tokens::ensure_principals(&path, &[Principal::claude()]);
        assert!(matches!(added, Err(TokensError::Read { .. })), "{added:?}");
        assert!(path.is_symlink());
    }

    #[test]
    fn a_token_with_quotes_or_backslashes_survives_a_save() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), 0o600, "[tokens]\nowner = 'a\"b\\c'\n");
        let known = Principal::owner();
        assert_eq!(Tokens::load(&path).unwrap().get(&known), Some("a\"b\\c"));
        Tokens::ensure_principals(&path, &[Principal::claude()]).unwrap();
        assert_eq!(Tokens::load(&path).unwrap().get(&known), Some("a\"b\\c"));
    }
}
