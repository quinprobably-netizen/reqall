//! The vault: one zstd file per agent session, checked against a SHA-256 of its bytes.
//!
//! These files are the only long-term copy of the owner's transcripts, so two things hold for
//! every method: a write that fails or does not check never leaves a file shorter than it was
//! (and leaves no file where there was none), and no path names anything outside the vault
//! root.
//! Files are written as concatenated zstd frames; a zstd decoder reads them as one stream.
//! Everything that reads a file back streams it, since a transcript can be hundreds of MB.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest as _, Sha256};

/// What new vault frames are compressed at. Clients use the same level.
pub const ZSTD_LEVEL: i32 = 19;
/// The longest safe-name part of a vault file name.
pub const MAX_NAME_CHARS: usize = 80;

/// Where uploads wait, under the root, until they are appended.
const SPOOL: &str = ".spool";

#[derive(Debug, thiserror::Error)]
pub enum VaultError {
    #[error(
        "the vault file does not match: expected {expected_len} bytes with sha256 {expected}, found {found_len} bytes with sha256 {found}"
    )]
    Mismatch {
        expected: String,
        found: String,
        expected_len: u64,
        found_len: u64,
    },
    #[error("the vault file holds {found} bytes, fewer than the {recorded} recorded")]
    Short { found: u64, recorded: u64 },
    #[error("{0} is not inside the vault")]
    Outside(String),
    #[error("{0}")]
    Io(String),
}

fn io_err(path: &Path) -> impl Fn(io::Error) -> VaultError + '_ {
    move |e| VaultError::Io(format!("{}: {e}", path.display()))
}

fn make_private_dir(dir: &Path) -> Result<(), VaultError> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(io_err(dir))
}

/// Makes a directory entry (a new, renamed or removed file) durable.
fn sync_dir(dir: &Path) -> Result<(), VaultError> {
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(io_err(dir))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of `bytes` as lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// A reader that hashes and counts what passes through it, and remembers whether the
/// reading side (not a writer it is copied into) failed.
struct Hashing<R> {
    inner: R,
    hasher: Sha256,
    len: u64,
    failed: bool,
}

impl<R> Hashing<R> {
    fn new(inner: R) -> Self {
        Hashing {
            inner,
            hasher: Sha256::new(),
            len: 0,
            failed: false,
        }
    }

    fn sha256(&self) -> String {
        hex(&self.hasher.clone().finalize())
    }
}

impl<R: Read> Read for Hashing<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self.inner.read(buf) {
            Ok(n) => {
                self.hasher.update(&buf[..n]);
                self.len += n as u64;
                Ok(n)
            }
            Err(e) => {
                if e.kind() != io::ErrorKind::Interrupted {
                    self.failed = true;
                }
                Err(e)
            }
        }
    }
}

/// Compares what was read through `h` (and how the read ended) with the record.
fn compare<R>(
    h: &Hashing<R>,
    read_error: Option<io::Error>,
    raw_len: u64,
    sha256: &str,
) -> Result<(), VaultError> {
    let found = match read_error {
        Some(e) => format!("unknown (the bytes stop being readable zstd: {e})"),
        None => h.sha256(),
    };
    if h.len == raw_len && found.eq_ignore_ascii_case(sha256) {
        Ok(())
    } else {
        Err(VaultError::Mismatch {
            expected: sha256.to_string(),
            found,
            expected_len: raw_len,
            found_len: h.len,
        })
    }
}

/// Decompresses the file at `path` as a stream and compares it with the record.
fn check(path: &Path, raw_len: u64, sha256: &str) -> Result<(), VaultError> {
    let file = File::open(path).map_err(io_err(path))?;
    let decoder = zstd::stream::read::Decoder::new(file).map_err(io_err(path))?;
    let mut h = Hashing::new(decoder);
    let read_error = io::copy(&mut h, &mut io::sink()).err();
    compare(&h, read_error, raw_len, sha256)
}

/// `s` as one path component: every character outside [A-Za-z0-9._-] becomes '_', as do a
/// leading or trailing '.' and a '.' that follows another (so no name holds "..", even next
/// to the ".jsonl.zst" suffix), clipped to MAX_NAME_CHARS. An empty `s` is "_".
fn safe_name(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars().take(MAX_NAME_CHARS) {
        let keep = c.is_ascii_alphanumeric()
            || c == '_'
            || c == '-'
            || (c == '.' && !out.is_empty() && !out.ends_with('.'));
        out.push(if keep { c } else { '_' });
    }
    if out.ends_with('.') {
        out.pop();
        out.push('_');
    }
    if out.is_empty() {
        out.push('_');
    }
    out
}

/// Where a replacement for `path` is built before it is renamed over it:
/// `.<file name>.<kind>` (`replace`, `append` or `repack`) in the same directory. `rel_path`
/// never makes a name that starts with '.', so a temporary file left by a crash is never taken
/// for a session's file; the next build of the same kind for the same file removes it.
fn temp_path(path: &Path, kind: &str) -> PathBuf {
    let mut name = std::ffi::OsString::from(".");
    name.push(path.file_name().expect("a resolved path names a file"));
    name.push(".");
    name.push(kind);
    path.with_file_name(name)
}

/// A new private temporary file at `tmp`, after removing one a crash left there.
fn create_temp(tmp: &Path) -> Result<File, VaultError> {
    match fs::remove_file(tmp) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(io_err(tmp)(e)),
        _ => {}
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(tmp)
        .map_err(io_err(tmp))
}

/// The names in the directory `dir`, none when it is not one. A symlink is not followed.
fn names_in(dir: &Path) -> Result<Vec<String>, VaultError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) if meta.is_dir() => {}
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(io_err(dir)(e)),
        _ => return Ok(Vec::new()),
    }
    fs::read_dir(dir)
        .and_then(|entries| {
            entries
                .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
                .collect()
        })
        .map_err(io_err(dir))
}

static SPOOL_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct Vault {
    /// Canonical, so that "inside" can be checked against resolved paths.
    root: PathBuf,
}

impl Vault {
    /// Opens the directory, creating it mode 0700. Removes anything left in `<root>/.spool`.
    pub fn open(root: &Path) -> Result<Vault, VaultError> {
        make_private_dir(root)?;
        let root = root.canonicalize().map_err(io_err(root))?;
        // The root's own entry, so a vault made just now survives a power loss.
        if let Some(parent) = root.parent() {
            sync_dir(parent)?;
        }
        let spool = root.join(SPOOL);
        match fs::symlink_metadata(&spool) {
            Ok(meta) if meta.is_dir() => fs::remove_dir_all(&spool).map_err(io_err(&spool))?,
            Ok(_) => fs::remove_file(&spool).map_err(io_err(&spool))?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_err(&spool)(e)),
        }
        make_private_dir(&spool)?;
        Ok(Vault { root })
    }

    /// The vault at `root` for reading only, beside a hive that may be writing it: unlike
    /// `open`, nothing is created and the spool (which holds uploads in progress) is left be.
    /// `root` must exist.
    pub fn existing(root: &Path) -> Result<Vault, VaultError> {
        let root = root.canonicalize().map_err(io_err(root))?;
        if !root.is_dir() {
            return Err(VaultError::Io(format!(
                "{}: not a directory",
                root.display()
            )));
        }
        Ok(Vault { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// "<harness>/<machine>/<row id>-<safe name>.jsonl.zst". The safe name is the session id
    /// with every character outside [A-Za-z0-9._-] replaced by '_', a leading '.' replaced
    /// by '_', clipped to MAX_NAME_CHARS. harness and machine are made safe the same way.
    /// A trailing '.' and a '.' right after another are replaced too, so no rel path holds
    /// ".."; an empty part becomes "_".
    pub fn rel_path(row_id: i64, harness: &str, machine: &str, session_id: &str) -> String {
        format!(
            "{}/{}/{row_id}-{}.jsonl.zst",
            safe_name(harness),
            safe_name(machine),
            safe_name(session_id)
        )
    }

    /// The files made for `session_id` in `harness`, on any machine and under any row number:
    /// transcripts, and what a crash left of a rewrite of one (see `temp_path`). Each is its
    /// path and the path of the transcript it is or was to become. A name holds only
    /// MAX_NAME_CHARS of an id, made safe, so it can be another session's too.
    pub fn files_of(
        &self,
        harness: &str,
        session_id: &str,
    ) -> Result<Vec<(String, String)>, VaultError> {
        let harness = safe_name(harness);
        let wanted = format!("{}.jsonl.zst", safe_name(session_id));
        let mut found = Vec::new();
        for machine in names_in(&self.root.join(&harness))? {
            let dir = format!("{harness}/{machine}");
            for name in names_in(&self.root.join(&dir))? {
                let whole = name
                    .strip_prefix('.')
                    .and_then(|name| name.rsplit_once('.'))
                    .map_or(name.as_str(), |(whole, _kind)| whole);
                if whole.split_once('-').is_some_and(|(row, rest)| {
                    row.bytes().all(|b| b.is_ascii_digit()) && rest == wanted
                }) {
                    found.push((format!("{dir}/{name}"), format!("{dir}/{whole}")));
                }
            }
        }
        found.sort();
        Ok(found)
    }

    /// `rel` under the root, refused if it is absolute, holds anything but plain names
    /// (`..`, `.`), or reaches outside the root through a symlink.
    fn resolve(&self, rel: &str) -> Result<PathBuf, VaultError> {
        let outside = || VaultError::Outside(rel.to_string());
        let p = Path::new(rel);
        if rel.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
            return Err(outside());
        }
        let full = self.root.join(p);
        // The deepest part of the path that exists must resolve inside the root; anything
        // below it is created as plain directories and files.
        let mut probe = full.as_path();
        loop {
            match probe.canonicalize() {
                Ok(real) if real.starts_with(&self.root) => return Ok(full),
                Ok(_) => return Err(outside()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    // A dangling symlink would be followed when the file is created.
                    if fs::symlink_metadata(probe).is_ok() {
                        return Err(outside());
                    }
                    probe = probe.parent().ok_or_else(outside)?;
                }
                Err(e) => return Err(io_err(probe)(e)),
            }
        }
    }

    /// A new private file in `<root>/.spool` for an upload's compressed bytes.
    pub fn spool(&self) -> Result<(PathBuf, File), VaultError> {
        let dir = self.root.join(SPOOL);
        make_private_dir(&dir)?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        loop {
            let seq = SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("{}-{nanos}-{seq}.zst", std::process::id()));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => return Ok((path, file)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io_err(&path)(e)),
            }
        }
    }

    /// Appends the bytes of `frames` to the first `keep_zst_len` bytes of the file at `rel`
    /// (creating it if `keep_zst_len` is 0), then decompresses the whole result and compares
    /// its length and SHA-256 with what is expected. Answers the new compressed length, or
    /// Mismatch. Removes `frames` either way. A failure never leaves the file shorter than it
    /// was when the call began:
    ///
    /// - The file is exactly `keep_zst_len` long, or shorter (a repack whose new length was
    ///   never recorded, or lost bytes): the frames are written at its real end and checked
    ///   in place; on a mismatch or any error it is cut back to the length it had.
    /// - The file is longer (an append whose record was never updated, or a file appended to
    ///   and repacked since a restored row was saved): the result is built in a private
    ///   temporary file beside it from its first `keep_zst_len` bytes and the frames, checked,
    ///   and renamed over it only once it checks; on any failure the file is left byte for
    ///   byte as it was.
    /// - `keep_zst_len` is 0 and a file is already there: the replacement is built and checked
    ///   beside it the same way. A file that did not exist before the call is removed on
    ///   failure.
    /// - `keep_zst_len` is above 0 and there is no file: Mismatch, so that the client sends
    ///   the whole transcript again from byte 0.
    ///
    /// After a new file is checked, every directory from its parent up to the root is synced;
    /// after a rename, its directory.
    pub fn append_checked(
        &self,
        rel: &str,
        keep_zst_len: u64,
        frames: &Path,
        expect_raw_len: u64,
        expect_sha256: &str,
    ) -> Result<u64, VaultError> {
        let result = self.append(rel, keep_zst_len, frames, expect_raw_len, expect_sha256);
        // A spool file left behind is cleared on the next open; the answer stands either way.
        let _ = fs::remove_file(frames);
        result
    }

    fn append(
        &self,
        rel: &str,
        keep: u64,
        frames: &Path,
        expect_raw_len: u64,
        expect_sha256: &str,
    ) -> Result<u64, VaultError> {
        let path = self.resolve(rel)?;
        let dir = path.parent().expect("a resolved path is below the root");
        make_private_dir(dir)?;
        // Again, now that the directories exist, so nothing was swapped in on the way.
        let path = self.resolve(rel)?;
        let mut src = File::open(frames).map_err(io_err(frames))?;
        let created = keep == 0;
        if created && fs::symlink_metadata(&path).is_ok() {
            return Self::build_beside(&path, dir, 0, &mut src, expect_raw_len, expect_sha256);
        }
        if !created {
            match fs::metadata(&path) {
                Ok(meta) if meta.len() > keep => {
                    return Self::build_beside(
                        &path,
                        dir,
                        keep,
                        &mut src,
                        expect_raw_len,
                        expect_sha256,
                    );
                }
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    return Err(VaultError::Mismatch {
                        expected: expect_sha256.to_string(),
                        found: "none: there is no file".to_string(),
                        expected_len: expect_raw_len,
                        found_len: 0,
                    });
                }
                Err(e) => return Err(io_err(&path)(e)),
            }
        }
        // Where the new frames go, which is also where a failure cuts the file back to.
        let (mut file, base) = if created {
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
                .map_err(io_err(&path))?;
            (file, 0)
        } else {
            let file = OpenOptions::new()
                .write(true)
                .open(&path)
                .map_err(io_err(&path))?;
            let len = file.metadata().map_err(io_err(&path))?.len();
            // Not longer than recorded (a longer file was built beside above). Shorter: a
            // repack whose new length never reached the record, or lost bytes; append at the
            // real end and let the check tell the two apart.
            (file, keep.min(len))
        };

        let outcome = file
            .set_len(base)
            .and_then(|()| file.seek(SeekFrom::Start(base)))
            .and_then(|_| io::copy(&mut src, &mut file))
            .and_then(|n| file.sync_all().map(|()| n))
            .map_err(io_err(&path))
            .and_then(|n| check(&path, expect_raw_len, expect_sha256).map(|()| base + n))
            .and_then(|len| {
                // A new file's name, and any directories made for it, up to the root.
                if created {
                    for dir in self.dirs_up_to_root(&path) {
                        sync_dir(&dir)?;
                    }
                }
                Ok(len)
            });
        match outcome {
            Ok(len) => Ok(len),
            Err(failure) => match Self::cut_back(&path, dir, file, base, created) {
                Ok(()) => Err(failure),
                Err(e) => Err(VaultError::Io(format!(
                    "{failure}; and cutting {} back to {base} bytes failed too, so it no longer matches its record: {e}",
                    path.display()
                ))),
            },
        }
    }

    /// An append that must not touch the file until it checks: the first `keep` bytes of the
    /// file (none for a replace from 0) and then the new frames are written to a temporary
    /// file beside it, which is checked and renamed over the file only once it checks. On any
    /// failure the file is left as it was. Answers the new compressed length.
    fn build_beside(
        path: &Path,
        dir: &Path,
        keep: u64,
        src: &mut File,
        expect_raw_len: u64,
        expect_sha256: &str,
    ) -> Result<u64, VaultError> {
        let tmp = temp_path(path, if keep == 0 { "replace" } else { "append" });
        let result = create_temp(&tmp)
            .and_then(|mut out| {
                let mut old = File::open(path).map_err(io_err(path))?.take(keep);
                let kept = io::copy(&mut old, &mut out).map_err(io_err(path))?;
                if kept != keep {
                    return Err(VaultError::Io(format!(
                        "{}: shrank to {kept} bytes while being read",
                        path.display()
                    )));
                }
                io::copy(src, &mut out)
                    .and_then(|n| out.sync_all().map(|()| keep + n))
                    .map_err(io_err(&tmp))
            })
            .and_then(|n| check(&tmp, expect_raw_len, expect_sha256).map(|()| n))
            .and_then(|n| fs::rename(&tmp, path).map(|()| n).map_err(io_err(path)));
        match result {
            Ok(n) => {
                sync_dir(dir)?;
                Ok(n)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    /// The directories from `file`'s parent up to and including the root, nearest first.
    /// Empty for a path that is not inside the root.
    fn dirs_up_to_root(&self, file: &Path) -> Vec<PathBuf> {
        if !file.starts_with(&self.root) {
            return Vec::new();
        }
        file.ancestors()
            .skip(1)
            .take_while(|d| d.starts_with(&self.root))
            .map(Path::to_path_buf)
            .collect()
    }

    /// Undoes a failed append: back to `base` bytes, or no file if it was `created`.
    fn cut_back(
        path: &Path,
        dir: &Path,
        file: File,
        base: u64,
        created: bool,
    ) -> Result<(), VaultError> {
        if created {
            drop(file);
            fs::remove_file(path).map_err(io_err(path))?;
            sync_dir(dir)
        } else {
            file.set_len(base)
                .and_then(|()| file.sync_all())
                .map_err(io_err(path))
        }
    }

    /// The uncompressed bytes.
    pub fn read_raw(&self, rel: &str) -> Result<Box<dyn Read>, VaultError> {
        let path = self.resolve(rel)?;
        let file = File::open(&path).map_err(io_err(&path))?;
        let decoder = zstd::stream::read::Decoder::new(file).map_err(io_err(&path))?;
        Ok(Box::new(decoder))
    }

    pub fn verify(&self, rel: &str, raw_len: u64, sha256: &str) -> Result<(), VaultError> {
        check(&self.resolve(rel)?, raw_len, sha256)
    }

    /// Decompresses the first `zst_len` bytes of the file into `out` as a stream and compares
    /// what came out with the record. Bytes past `zst_len` (an append whose record was never
    /// updated) are not read. A file shorter than `zst_len` is read whole: it passes when that
    /// is what the record describes (a repack whose new length was never recorded) and is
    /// `Short` when not. `out` has had every byte by the time a mismatch is found, so a caller
    /// that must not pass on unchecked bytes gives it a sink.
    pub fn copy_checked(
        &self,
        rel: &str,
        zst_len: u64,
        raw_len: u64,
        sha256: &str,
        out: &mut dyn Write,
    ) -> Result<(), VaultError> {
        let path = self.resolve(rel)?;
        let file = File::open(&path).map_err(io_err(&path))?;
        let found = file.metadata().map_err(io_err(&path))?.len();
        let decoder =
            zstd::stream::read::Decoder::new(file.take(zst_len)).map_err(io_err(&path))?;
        let mut h = Hashing::new(decoder);
        let checked = match io::copy(&mut h, out) {
            Ok(_) => compare(&h, None, raw_len, sha256),
            Err(e) if h.failed => compare(&h, Some(e), raw_len, sha256),
            Err(e) => Err(VaultError::Io(format!("writing it out: {e}"))),
        };
        match checked {
            Err(VaultError::Mismatch { .. }) if found < zst_len => Err(VaultError::Short {
                found,
                recorded: zst_len,
            }),
            other => other,
        }
    }

    /// `verify` of the first `zst_len` bytes only: see `copy_checked`.
    pub fn verify_prefix(
        &self,
        rel: &str,
        zst_len: u64,
        raw_len: u64,
        sha256: &str,
    ) -> Result<(), VaultError> {
        self.copy_checked(rel, zst_len, raw_len, sha256, &mut io::sink())
    }

    /// Rewrites the first `zst_len` bytes of the file (its recorded part; bytes past it are
    /// not read) as one frame at ZSTD_LEVEL, checks the result, then replaces the old file by
    /// rename. Answers the new compressed length; when that is not smaller than the recorded
    /// part (or the whole file, if it is shorter than its record), the file is left as it was
    /// and that length is answered.
    pub fn repack(
        &self,
        rel: &str,
        zst_len: u64,
        raw_len: u64,
        sha256: &str,
    ) -> Result<u64, VaultError> {
        let path = self.resolve(rel)?;
        let dir = path.parent().expect("a resolved path is below the root");
        let old_len = fs::metadata(&path)
            .map_err(io_err(&path))?
            .len()
            .min(zst_len);
        let tmp = temp_path(&path, "repack");
        let result = Self::pack_into(&path, zst_len, &tmp, raw_len, sha256);
        let new_len = match result {
            Ok(len) if len < old_len => len,
            other => {
                let _ = fs::remove_file(&tmp);
                return other.map(|_| old_len);
            }
        };
        if let Err(e) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(io_err(&path)(e));
        }
        sync_dir(dir)?;
        Ok(new_len)
    }

    /// Writes the first `zst_len` bytes of `path`, decompressed, to a new file `tmp` as one
    /// frame, checking the old bytes and the new file against the record. Answers the new
    /// file's length.
    fn pack_into(
        path: &Path,
        zst_len: u64,
        tmp: &Path,
        raw_len: u64,
        sha256: &str,
    ) -> Result<u64, VaultError> {
        let src = File::open(path).map_err(io_err(path))?;
        let decoder = zstd::stream::read::Decoder::new(src.take(zst_len)).map_err(io_err(path))?;
        let out = create_temp(tmp)?;
        let mut encoder =
            zstd::stream::write::Encoder::new(out, ZSTD_LEVEL).map_err(io_err(tmp))?;
        encoder.include_checksum(true).map_err(io_err(tmp))?;
        let mut h = Hashing::new(decoder);
        match io::copy(&mut h, &mut encoder) {
            Ok(_) => compare(&h, None, raw_len, sha256)?,
            Err(e) if h.failed => compare(&h, Some(e), raw_len, sha256)?,
            Err(e) => return Err(io_err(tmp)(e)),
        }
        let out = encoder.finish().map_err(io_err(tmp))?;
        out.sync_all().map_err(io_err(tmp))?;
        let len = out.metadata().map_err(io_err(tmp))?.len();
        drop(out);
        check(tmp, raw_len, sha256)?;
        Ok(len)
    }

    /// Whether there is a file (or anything else) at `rel`.
    pub fn exists(&self, rel: &str) -> Result<bool, VaultError> {
        let path = self.resolve(rel)?;
        match fs::symlink_metadata(&path) {
            Ok(_) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(io_err(&path)(e)),
        }
    }

    /// Removes the file. Ok(false) if it was not there.
    pub fn remove(&self, rel: &str) -> Result<bool, VaultError> {
        let path = self.resolve(rel)?;
        match fs::remove_file(&path) {
            Ok(()) => {
                sync_dir(path.parent().expect("a resolved path is below the root"))?;
                Ok(true)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(io_err(&path)(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    fn frame(raw: &[u8]) -> Vec<u8> {
        zstd::encode_all(raw, ZSTD_LEVEL).unwrap()
    }

    fn read_all(mut r: Box<dyn Read>) -> Vec<u8> {
        let mut out = Vec::new();
        r.read_to_end(&mut out).unwrap();
        out
    }

    fn new_vault() -> (tempfile::TempDir, Vault) {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(&dir.path().join("vault")).unwrap();
        (dir, vault)
    }

    /// Puts `raw`'s compressed frame in a spool file, as an upload would.
    fn spooled(vault: &Vault, raw: &[u8]) -> PathBuf {
        let (path, mut file) = vault.spool().unwrap();
        file.write_all(&frame(raw)).unwrap();
        path
    }

    const REL: &str = "claude/desk/7-s1.jsonl.zst";

    #[test]
    fn two_appends_read_back_as_the_whole_file() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        let n1 = vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        assert!(!first.exists(), "the spooled frames are removed");
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), n1);
        let second = spooled(&vault, b"two\n");
        let n2 = vault
            .append_checked(REL, n1, &second, 8, &sha256_hex(b"one\ntwo\n"))
            .unwrap();
        assert!(n2 > n1);
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), n2);
        assert_eq!(read_all(vault.read_raw(REL).unwrap()), b"one\ntwo\n");
        assert!(vault.verify(REL, 8, &sha256_hex(b"one\ntwo\n")).is_ok());
    }

    #[test]
    fn a_wrong_hash_leaves_the_file_as_it_was() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        let n1 = vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        let second = spooled(&vault, b"two\n");
        let err = vault
            .append_checked(REL, n1, &second, 8, &sha256_hex(b"something else"))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert!(
            !second.exists(),
            "the spooled frames are removed on failure too"
        );
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), n1);
        assert!(vault.verify(REL, 4, &sha256_hex(b"one\n")).is_ok());
    }

    #[test]
    fn a_wrong_length_is_a_mismatch_too() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        let err = vault
            .append_checked(REL, 0, &first, 5, &sha256_hex(b"one\n"))
            .unwrap_err();
        match err {
            VaultError::Mismatch {
                expected_len,
                found_len,
                ..
            } => {
                assert_eq!((expected_len, found_len), (5, 4));
            }
            other => panic!("expected a mismatch, got {other}"),
        }
    }

    #[test]
    fn a_first_append_that_fails_leaves_no_file() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        let err = vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"something else"))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert!(!vault.root().join(REL).exists());
        assert!(!first.exists());
    }

    #[test]
    fn frames_that_are_not_zstd_are_refused_and_rolled_back() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        let n1 = vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        let (junk, mut file) = vault.spool().unwrap();
        file.write_all(b"this is not a zstd frame").unwrap();
        let err = vault
            .append_checked(REL, n1, &junk, 8, &sha256_hex(b"one\ntwo\n"))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), n1);
        assert!(vault.verify(REL, 4, &sha256_hex(b"one\n")).is_ok());
    }

    #[test]
    fn bytes_past_the_recorded_length_are_dropped_by_an_append() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        let n1 = vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        // A crash after an append and before the row was updated leaves bytes past n1.
        let mut file = fs::OpenOptions::new()
            .append(true)
            .open(vault.root().join(REL))
            .unwrap();
        file.write_all(&[0xAB; 100]).unwrap();
        drop(file);
        assert_eq!(
            fs::metadata(vault.root().join(REL)).unwrap().len(),
            n1 + 100
        );
        let second = spooled(&vault, b"two\n");
        vault
            .append_checked(REL, n1, &second, 8, &sha256_hex(b"one\ntwo\n"))
            .unwrap();
        assert_eq!(read_all(vault.read_raw(REL).unwrap()), b"one\ntwo\n");
    }

    #[test]
    fn a_failed_append_onto_a_file_longer_than_its_record_leaves_it_as_it_was() {
        let (_dir, vault) = new_vault();
        let lines: Vec<String> = (0..3).map(|i| format!("{i:059}\n")).collect();
        let (mut raw, recorded) = append_lines(&vault, &lines);
        let path = vault.root().join(REL);
        // As after a restore: the file was appended to and repacked since its row was saved,
        // so it is one frame longer than the row says, and the row's length cuts that frame.
        let mut later = raw.clone();
        for i in 3..40 {
            later.extend_from_slice(format!("{i:059}\n").as_bytes());
        }
        fs::write(&path, frame(&later)).unwrap();
        assert!(fs::metadata(&path).unwrap().len() > recorded);
        let before = fs::read(&path).unwrap();

        raw.extend_from_slice(b"next\n");
        let frames = spooled(&vault, b"next\n");
        let err = vault
            .append_checked(REL, recorded, &frames, raw.len() as u64, &sha256_hex(&raw))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert_eq!(fs::read(&path).unwrap(), before, "not cut, not changed");
        assert!(!frames.exists());
        assert_eq!(
            dir_entries(&vault),
            vec!["7-s1.jsonl.zst"],
            "no temporary file left"
        );
    }

    #[test]
    fn an_append_onto_a_file_longer_than_its_record_is_built_beside_it() {
        let (_dir, vault) = new_vault();
        let lines = vec!["one\n".to_string(), "two\n".to_string()];
        let (mut raw, recorded) = append_lines(&vault, &lines);
        let path = vault.root().join(REL);
        // A crash after an append and before the row was updated left a frame past the record.
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(&frame(b"unrecorded\n"))
            .unwrap();
        let earlier = vault.read_raw(REL).unwrap();
        raw.extend_from_slice(b"three\n");
        let frames = spooled(&vault, b"three\n");
        let len = vault
            .append_checked(REL, recorded, &frames, raw.len() as u64, &sha256_hex(&raw))
            .unwrap();
        assert_eq!(len, recorded + frame(b"three\n").len() as u64);
        assert_eq!(fs::metadata(&path).unwrap().len(), len);
        assert!(
            vault
                .verify(REL, raw.len() as u64, &sha256_hex(&raw))
                .is_ok()
        );
        // Put in place by rename: a reader that opened the old file still reads it whole.
        assert_eq!(read_all(earlier), b"one\ntwo\nunrecorded\n");
        assert_eq!(dir_entries(&vault), vec!["7-s1.jsonl.zst"]);
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn an_append_to_a_missing_file_is_a_mismatch_so_the_client_sends_it_all() {
        let (_dir, vault) = new_vault();
        let frames = spooled(&vault, b"two\n");
        let err = vault
            .append_checked(REL, 25, &frames, 8, &sha256_hex(b"one\ntwo\n"))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert!(!vault.root().join(REL).exists());
        assert!(!frames.exists());
    }

    #[test]
    fn a_file_with_bytes_past_its_record_is_repacked_from_its_recorded_part() {
        let (_dir, vault) = new_vault();
        let lines: Vec<String> = (0..50).map(|i| format!("{i:059}\n")).collect();
        let (raw, recorded) = append_lines(&vault, &lines);
        let sha = sha256_hex(&raw);
        let path = vault.root().join(REL);
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(&frame(b"unrecorded\n"))
            .unwrap();
        let packed = vault.repack(REL, recorded, raw.len() as u64, &sha).unwrap();
        assert!(packed < recorded, "{packed} >= {recorded}");
        assert_eq!(fs::metadata(&path).unwrap().len(), packed);
        assert!(vault.verify(REL, raw.len() as u64, &sha).is_ok());
        assert_eq!(read_all(vault.read_raw(REL).unwrap()), raw);

        // Not smaller than its record: the record's length stands, not the file's.
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(&frame(b"unrecorded\n"))
            .unwrap();
        assert_eq!(
            vault.repack(REL, packed, raw.len() as u64, &sha).unwrap(),
            packed
        );
        vault
            .verify_prefix(REL, packed, raw.len() as u64, &sha)
            .unwrap();
    }

    #[test]
    fn a_session_id_never_escapes_the_vault() {
        let (_dir, vault) = new_vault();
        let long = "x".repeat(300);
        for id in [
            "../../etc/passwd",
            "a/b",
            "/abs",
            "..",
            long.as_str(),
            "ünï/cödé",
        ] {
            let rel = Vault::rel_path(7, "claude", "desk", id);
            assert!(
                rel.starts_with("claude/desk/7-") && rel.ends_with(".jsonl.zst"),
                "{rel}"
            );
            assert!(
                !rel.contains("..") && rel.matches('/').count() == 2,
                "{rel}"
            );
            assert!(
                rel.len() <= "claude/desk/7-".len() + MAX_NAME_CHARS * 4 + ".jsonl.zst".len(),
                "{rel}"
            );
        }
        // The safe name is ASCII, so it is at most MAX_NAME_CHARS bytes.
        assert_eq!(
            Vault::rel_path(7, "claude", "desk", &long),
            format!("claude/desk/7-{}.jsonl.zst", "x".repeat(MAX_NAME_CHARS))
        );
        assert_eq!(
            Vault::rel_path(7, "../h", ".m", "ünï/cödé"),
            "_._h/_m/7-_n__c_d_.jsonl.zst"
        );
        // A trailing '.' would meet the suffix's '.' and make "..".
        assert_eq!(Vault::rel_path(7, "c", "", ".."), "c/_/7-__.jsonl.zst");
        assert!(matches!(
            vault.read_raw("../outside"),
            Err(VaultError::Outside(_))
        ));
        assert!(matches!(
            vault.remove("/etc/hostname"),
            Err(VaultError::Outside(_))
        ));
        assert!(matches!(
            vault.verify("a/../../x", 0, ""),
            Err(VaultError::Outside(_))
        ));
    }

    #[test]
    fn a_symlink_out_of_the_vault_is_refused() {
        let (dir, vault) = new_vault();
        let outside = dir.path().join("outside");
        fs::create_dir(&outside).unwrap();
        std::os::unix::fs::symlink(&outside, vault.root().join("claude")).unwrap();
        let first = spooled(&vault, b"one\n");
        let err = vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap_err();
        assert!(matches!(err, VaultError::Outside(_)), "{err}");
        assert!(!first.exists());
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
    }

    #[test]
    fn repack_makes_one_smaller_file_with_the_same_bytes() {
        let (_dir, vault) = new_vault();
        let mut raw = Vec::new();
        let mut zst_len = 0;
        for i in 0..200 {
            let line = format!("{i:059}\n");
            assert_eq!(line.len(), 60);
            raw.extend_from_slice(line.as_bytes());
            let frames = spooled(&vault, line.as_bytes());
            zst_len = vault
                .append_checked(REL, zst_len, &frames, raw.len() as u64, &sha256_hex(&raw))
                .unwrap();
        }
        let packed = vault
            .repack(REL, zst_len, raw.len() as u64, &sha256_hex(&raw))
            .unwrap();
        assert!(packed < zst_len, "{packed} >= {zst_len}");
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), packed);
        assert!(
            vault
                .verify(REL, raw.len() as u64, &sha256_hex(&raw))
                .is_ok()
        );
        assert_eq!(read_all(vault.read_raw(REL).unwrap()), raw);
        // Packed already: a second repack is not smaller and leaves the file alone.
        assert_eq!(
            vault
                .repack(REL, packed, raw.len() as u64, &sha256_hex(&raw))
                .unwrap(),
            packed
        );
        // A repack against the wrong record changes nothing.
        let err = vault
            .repack(REL, packed, raw.len() as u64, &sha256_hex(b"other"))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), packed);
        let leftovers: Vec<_> = fs::read_dir(vault.root().join("claude/desk"))
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(leftovers.len(), 1, "{leftovers:?}");
    }

    /// Appends `lines` one frame each, as uploads would, and answers (raw bytes, zst length).
    fn append_lines(vault: &Vault, lines: &[String]) -> (Vec<u8>, u64) {
        let mut raw = Vec::new();
        let mut zst_len = 0;
        for line in lines {
            raw.extend_from_slice(line.as_bytes());
            let frames = spooled(vault, line.as_bytes());
            zst_len = vault
                .append_checked(REL, zst_len, &frames, raw.len() as u64, &sha256_hex(&raw))
                .unwrap();
        }
        (raw, zst_len)
    }

    #[test]
    fn a_file_shorter_than_a_stale_record_after_repack_takes_the_next_append() {
        let (_dir, vault) = new_vault();
        let lines: Vec<String> = (0..50).map(|i| format!("{i:059}\n")).collect();
        let (mut raw, recorded) = append_lines(&vault, &lines);
        // Repack shortened the file, but its new length never reached the record.
        let packed = vault
            .repack(REL, recorded, raw.len() as u64, &sha256_hex(&raw))
            .unwrap();
        assert!(packed < recorded);
        raw.extend_from_slice(b"next\n");
        let frames = spooled(&vault, b"next\n");
        let new_len = vault
            .append_checked(REL, recorded, &frames, raw.len() as u64, &sha256_hex(&raw))
            .unwrap();
        assert_eq!(new_len, packed + frame(b"next\n").len() as u64);
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), new_len);
        assert!(
            vault
                .verify(REL, raw.len() as u64, &sha256_hex(&raw))
                .is_ok()
        );
        assert_eq!(read_all(vault.read_raw(REL).unwrap()), raw);
        assert!(!frames.exists());
    }

    #[test]
    fn a_really_truncated_file_fails_the_check_and_is_left_as_it_was() {
        let (_dir, vault) = new_vault();
        let lines = vec!["one\n".to_string(), "two\n".to_string()];
        let (mut raw, recorded) = append_lines(&vault, &lines);
        let path = vault.root().join(REL);
        // Lost bytes: the file is shorter than recorded and no longer what it was.
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(recorded - 3)
            .unwrap();
        let before = fs::read(&path).unwrap();
        raw.extend_from_slice(b"three\n");
        let frames = spooled(&vault, b"three\n");
        let err = vault
            .append_checked(REL, recorded, &frames, raw.len() as u64, &sha256_hex(&raw))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert_eq!(fs::read(&path).unwrap(), before);
        assert!(!frames.exists());
    }

    #[test]
    fn directories_are_synced_from_the_file_up_to_the_root_and_no_further() {
        let (_dir, vault) = new_vault();
        let rel = "h/m/7-s.jsonl.zst";
        let root = vault.root();
        assert_eq!(
            vault.dirs_up_to_root(&root.join(rel)),
            vec![root.join("h/m"), root.join("h"), root.to_path_buf()]
        );
        assert_eq!(
            vault.dirs_up_to_root(&root.join("f.zst")),
            vec![root.to_path_buf()]
        );
        // A sibling whose name only starts with the root's is not inside it.
        let mut sibling = root.as_os_str().to_owned();
        sibling.push("2/x/f.zst");
        assert!(vault.dirs_up_to_root(Path::new(&sibling)).is_empty());
        // And a first append into brand-new harness and machine directories succeeds.
        let frames = spooled(&vault, b"one\n");
        let n = vault
            .append_checked(rel, 0, &frames, 4, &sha256_hex(b"one\n"))
            .unwrap();
        assert_eq!(fs::metadata(root.join(rel)).unwrap().len(), n);
    }

    fn dir_entries(vault: &Vault) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(vault.root().join("claude/desk"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_failed_replace_from_zero_leaves_the_old_file_as_it_was() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        let before = fs::read(vault.root().join(REL)).unwrap();
        let frames = spooled(&vault, b"new\n");
        let err = vault
            .append_checked(REL, 0, &frames, 4, &sha256_hex(b"something else"))
            .unwrap_err();
        assert!(matches!(err, VaultError::Mismatch { .. }), "{err}");
        assert_eq!(fs::read(vault.root().join(REL)).unwrap(), before);
        assert!(vault.verify(REL, 4, &sha256_hex(b"one\n")).is_ok());
        assert_eq!(dir_entries(&vault), vec!["7-s1.jsonl.zst"]);
        assert!(!frames.exists());
    }

    #[test]
    fn a_replace_from_zero_puts_the_new_bytes_in_place_by_rename() {
        let (_dir, vault) = new_vault();
        let lines = vec!["one\n".to_string(), "two\n".to_string()];
        append_lines(&vault, &lines);
        // A reader that started before the replace keeps the old, whole file.
        let earlier = vault.read_raw(REL).unwrap();
        let frames = spooled(&vault, b"fresh\n");
        let len = vault
            .append_checked(REL, 0, &frames, 6, &sha256_hex(b"fresh\n"))
            .unwrap();
        assert_eq!(len, frame(b"fresh\n").len() as u64);
        assert_eq!(fs::metadata(vault.root().join(REL)).unwrap().len(), len);
        assert_eq!(read_all(vault.read_raw(REL).unwrap()), b"fresh\n");
        assert_eq!(read_all(earlier), b"one\ntwo\n");
        assert_eq!(dir_entries(&vault), vec!["7-s1.jsonl.zst"]);
    }

    #[test]
    fn a_temporary_file_left_by_a_crash_is_never_a_session_file() {
        let (_dir, vault) = new_vault();
        let path = vault.root().join(REL);
        for kind in ["replace", "append", "repack"] {
            let tmp = temp_path(&path, kind);
            assert_eq!(tmp.parent(), path.parent());
            let name = tmp.file_name().unwrap().to_str().unwrap();
            // rel_path never makes a name that starts with '.' or lacks the suffix.
            assert!(
                name.starts_with('.') && !name.ends_with(".jsonl.zst"),
                "{name}"
            );
        }
        for id in [".x", ".", ".jsonl.zst", ".7-s1.jsonl.zst.replace"] {
            let rel = Vault::rel_path(7, "claude", "desk", id);
            assert!(!rel.rsplit('/').next().unwrap().starts_with('.'), "{rel}");
        }
        // A crash left a half-written replacement behind; the next replace clears it.
        let first = spooled(&vault, b"one\n");
        vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        fs::write(temp_path(&path, "replace"), b"half a replacement").unwrap();
        let frames = spooled(&vault, b"fresh\n");
        vault
            .append_checked(REL, 0, &frames, 6, &sha256_hex(b"fresh\n"))
            .unwrap();
        assert_eq!(dir_entries(&vault), vec!["7-s1.jsonl.zst"]);
        assert_eq!(read_all(vault.read_raw(REL).unwrap()), b"fresh\n");
        // And the next repack clears its own.
        fs::write(temp_path(&path, "repack"), b"half a repack").unwrap();
        let fresh = frame(b"fresh\n").len() as u64;
        vault
            .repack(REL, fresh, 6, &sha256_hex(b"fresh\n"))
            .unwrap();
        assert_eq!(dir_entries(&vault), vec!["7-s1.jsonl.zst"]);
    }

    #[test]
    fn a_checked_read_covers_the_recorded_length_only() {
        let (dir, vault) = new_vault();
        let lines = vec!["one\n".to_string(), "two\n".to_string()];
        let (raw, zst_len) = append_lines(&vault, &lines);
        let sha = sha256_hex(&raw);
        let path = vault.root().join(REL);
        // Bytes past the record: not read, not printed, not a failure.
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(&frame(b"unrecorded\n"))
            .unwrap();
        let mut out = Vec::new();
        vault
            .copy_checked(REL, zst_len, raw.len() as u64, &sha, &mut out)
            .unwrap();
        assert_eq!(out, raw);
        vault
            .verify_prefix(REL, zst_len, raw.len() as u64, &sha)
            .unwrap();
        // A wrong record is a mismatch; a file shorter than the record is Short.
        assert!(matches!(
            vault.verify_prefix(REL, zst_len, raw.len() as u64, &sha256_hex(b"x")),
            Err(VaultError::Mismatch { .. })
        ));
        let whole_len = fs::metadata(&path).unwrap().len();
        assert!(matches!(
            vault.verify_prefix(REL, whole_len + 1, raw.len() as u64, &sha),
            Err(VaultError::Short { found, recorded }) if found == whole_len && recorded == whole_len + 1
        ));

        // A vault opened for reading leaves the spool alone and creates nothing.
        let (_spooled, _file) = vault.spool().unwrap();
        let spool_before = fs::read_dir(vault.root().join(".spool")).unwrap().count();
        let reader = Vault::existing(&dir.path().join("vault")).unwrap();
        reader
            .verify_prefix(REL, zst_len, raw.len() as u64, &sha)
            .unwrap();
        assert_eq!(
            fs::read_dir(vault.root().join(".spool")).unwrap().count(),
            spool_before
        );
        assert!(Vault::existing(&dir.path().join("none")).is_err());
        assert!(!dir.path().join("none").exists());
    }

    #[test]
    fn remove_says_whether_the_file_was_there() {
        let (_dir, vault) = new_vault();
        let first = spooled(&vault, b"one\n");
        vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        assert!(vault.remove(REL).unwrap());
        assert!(!vault.root().join(REL).exists());
        assert!(!vault.remove(REL).unwrap());
    }

    #[test]
    fn files_are_private() {
        let (_dir, vault) = new_vault();
        let (spool, _file) = vault.spool().unwrap();
        let first = spooled(&vault, b"one\n");
        vault
            .append_checked(REL, 0, &first, 4, &sha256_hex(b"one\n"))
            .unwrap();
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&vault.root().join(REL)), 0o600);
        assert_eq!(mode(&spool), 0o600);
        for d in ["", ".spool", "claude", "claude/desk"] {
            assert_eq!(mode(&vault.root().join(d)), 0o700, "{d:?}");
        }
    }

    #[test]
    fn opening_the_vault_clears_the_spool() {
        let (dir, vault) = new_vault();
        let (left, _file) = vault.spool().unwrap();
        fs::write(vault.root().join(".spool/left"), b"half an upload").unwrap();
        let root = dir.path().join("vault");
        drop(vault);
        let vault = Vault::open(&root).unwrap();
        assert!(!left.exists());
        assert!(!vault.root().join(".spool/left").exists());
    }

    #[test]
    fn sha256_hex_is_lowercase_hex() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
