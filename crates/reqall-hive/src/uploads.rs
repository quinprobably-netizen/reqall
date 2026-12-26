//! Uploads into the vault that are in progress, and the lock that lets one operation at a
//! time work on a session's vault file.
//!
//! An upload's compressed bytes wait in a spool file (from `Vault::spool`) until it is
//! committed. Uploads outlive the connection that began them, so a client can reconnect and
//! carry on; one that is never finished is dropped (its spool file removed) when the same
//! session begins again, or an hour after it began.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use reqall_core::wire::{MAX_UPLOAD_BYTES, MAX_VAULT_CHUNK_BYTES};
use reqall_core::{Principal, SessionKey};

/// An upload begun longer ago than this is dropped when any upload begins.
pub const UPLOAD_TTL_SECS: i64 = 3_600;

/// What an upload was begun with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewUpload {
    /// Who began it, and from which machine: only they may add to it or commit it.
    pub principal: Principal,
    pub machine: String,
    pub key: SessionKey,
    pub raw_offset: u64,
    pub raw_len: u64,
    pub sha256: String,
    pub project: Option<String>,
    pub parent: Option<String>,
}

/// One upload in progress. Dropping it removes its spool file.
#[derive(Debug)]
pub struct Upload {
    pub meta: NewUpload,
    /// Unix seconds.
    pub begun: i64,
    spool: PathBuf,
    file: File,
    received: u64,
}

impl Upload {
    /// The spool file holding the compressed bytes received so far.
    pub fn spool(&self) -> &Path {
        &self.spool
    }

    /// Compressed bytes received so far.
    pub fn received(&self) -> u64 {
        self.received
    }

    fn belongs_to(&self, principal: &Principal, machine: &str) -> bool {
        self.meta.principal == *principal && self.meta.machine == machine
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        // Gone already once a commit has appended it; a file left behind is cleared when the
        // vault is next opened.
        let _ = fs::remove_file(&self.spool);
    }
}

/// The uploads in progress, by id.
#[derive(Debug, Default)]
pub struct Uploads {
    inner: Mutex<Inner>,
}

#[derive(Debug, Default)]
struct Inner {
    last_id: u64,
    open: HashMap<u64, Upload>,
}

const NO_SUCH_UPLOAD: &str =
    "no such upload: it was never begun, was committed or dropped, or is not yours; begin again";

impl Uploads {
    /// Registers an upload writing to `spool` (a path and its open file) and answers its id.
    /// Drops uploads begun more than UPLOAD_TTL_SECS before `now`, and any earlier upload of
    /// the same session from the same machine.
    pub fn begin(&self, meta: NewUpload, spool: (PathBuf, File), now: i64) -> u64 {
        let mut inner = self.inner();
        inner.expire(now);
        inner
            .open
            .retain(|_, u| !(u.meta.key == meta.key && u.meta.machine == meta.machine));
        inner.last_id += 1;
        let id = inner.last_id;
        let (spool, file) = spool;
        inner.open.insert(
            id,
            Upload {
                meta,
                begun: now,
                spool,
                file,
                received: 0,
            },
        );
        id
    }

    /// Appends `bytes` (compressed, already decoded from base64) to upload `id` and answers
    /// the total received. Refused when the chunk is over MAX_VAULT_CHUNK_BYTES, when the id
    /// is unknown or not `principal`'s from `machine`, or when the total would pass
    /// MAX_UPLOAD_BYTES (which drops the upload). A failed write drops the upload too.
    pub fn chunk(
        &self,
        id: u64,
        principal: &Principal,
        machine: &str,
        bytes: &[u8],
    ) -> Result<u64, String> {
        if bytes.len() > MAX_VAULT_CHUNK_BYTES {
            return Err(format!(
                "a vault chunk is at most {MAX_VAULT_CHUNK_BYTES} bytes once decoded; this one is {}",
                bytes.len()
            ));
        }
        let mut inner = self.inner();
        let upload = match inner.open.get_mut(&id) {
            Some(u) if u.belongs_to(principal, machine) => u,
            _ => return Err(NO_SUCH_UPLOAD.to_string()),
        };
        let total = upload.received + bytes.len() as u64;
        if total > MAX_UPLOAD_BYTES {
            inner.open.remove(&id);
            return Err(format!(
                "an upload is at most {MAX_UPLOAD_BYTES} compressed bytes; this one is dropped"
            ));
        }
        match upload.file.write_all(bytes) {
            Ok(()) => {
                upload.received = total;
                Ok(total)
            }
            Err(e) => {
                let said = format!(
                    "writing to the spool file {} failed, so the upload is dropped: {e}",
                    upload.spool.display()
                );
                inner.open.remove(&id);
                eprintln!("reqall hive: {said}");
                Err(said)
            }
        }
    }

    /// Removes upload `id` and hands it over, for its commit. Refused, leaving it in place,
    /// when it is unknown or not `principal`'s from `machine`.
    pub fn take(&self, id: u64, principal: &Principal, machine: &str) -> Result<Upload, String> {
        let mut inner = self.inner();
        match inner.open.get(&id) {
            Some(u) if u.belongs_to(principal, machine) => {
                Ok(inner.open.remove(&id).expect("just found"))
            }
            _ => Err(NO_SUCH_UPLOAD.to_string()),
        }
    }

    /// Whether an upload of `key` from `machine` is begun and not yet committed or dropped.
    pub fn in_progress(&self, key: &SessionKey, machine: &str) -> bool {
        self.inner()
            .open
            .values()
            .any(|u| u.meta.key == *key && u.meta.machine == machine)
    }

    /// Drops every upload begun more than UPLOAD_TTL_SECS before `now`.
    pub fn expire(&self, now: i64) {
        self.inner().expire(now);
    }

    /// The registry, even after a thread panicked holding it: each upload is whole between
    /// calls.
    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl Inner {
    fn expire(&mut self, now: i64) {
        self.open
            .retain(|_, u| now.saturating_sub(u.begun) <= UPLOAD_TTL_SECS);
    }
}

/// The lock of each (session, machine) that is held or waited for.
type LockMap = HashMap<(SessionKey, String), Arc<Mutex<()>>>;

/// One lock per (session, machine): whatever works on that session's vault file (a commit,
/// a repack) runs under it, so two never interleave.
#[derive(Debug, Default)]
pub struct SessionLocks {
    held: Mutex<LockMap>,
}

impl SessionLocks {
    /// Runs `f` while holding the lock of `key` on `machine`, waiting for it if another
    /// thread holds it.
    pub fn with<T>(&self, key: &SessionKey, machine: &str, f: impl FnOnce() -> T) -> T {
        let slot = (key.clone(), machine.to_string());
        let lock = Arc::clone(self.map().entry(slot.clone()).or_default());
        let out = {
            let _held = lock.lock().unwrap_or_else(|p| p.into_inner());
            f()
        };
        // Clones are only made under the map's lock, so a count of two (the map's and this
        // one) means nobody else is waiting: the entry can go.
        let mut map = self.map();
        if Arc::strong_count(&lock) == 2 {
            map.remove(&slot);
        }
        out
    }

    fn map(&self) -> MutexGuard<'_, LockMap> {
        self.held.lock().unwrap_or_else(|p| p.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    fn key(id: &str) -> SessionKey {
        SessionKey {
            harness: "claude".into(),
            session_id: id.into(),
        }
    }

    fn meta(id: &str, machine: &str) -> NewUpload {
        NewUpload {
            principal: Principal::claude(),
            machine: machine.into(),
            key: key(id),
            raw_offset: 0,
            raw_len: 4,
            sha256: "00".repeat(32),
            project: None,
            parent: None,
        }
    }

    fn spool(dir: &Path, name: &str) -> (PathBuf, File) {
        let path = dir.join(name);
        let file = File::create(&path).unwrap();
        (path, file)
    }

    #[test]
    fn a_second_begin_for_the_same_session_drops_the_first() {
        let dir = tempfile::tempdir().unwrap();
        let uploads = Uploads::default();
        let first = uploads.begin(meta("s1", "desk"), spool(dir.path(), "a"), 100);
        let other_machine = uploads.begin(meta("s1", "rack"), spool(dir.path(), "b"), 100);
        let again = uploads.begin(meta("s1", "desk"), spool(dir.path(), "c"), 100);
        assert_ne!(first, again);
        assert!(!dir.path().join("a").exists());
        let me = Principal::claude();
        assert!(uploads.take(first, &me, "desk").is_err());
        assert!(uploads.take(other_machine, &me, "rack").is_ok());
        let up = uploads.take(again, &me, "desk").unwrap();
        assert_eq!(up.spool(), dir.path().join("c"));
        drop(up);
        assert!(
            !dir.path().join("c").exists(),
            "dropping an upload removes its spool"
        );
    }

    #[test]
    fn chunks_add_up_and_only_the_owner_may_add() {
        let dir = tempfile::tempdir().unwrap();
        let uploads = Uploads::default();
        let id = uploads.begin(meta("s1", "desk"), spool(dir.path(), "a"), 100);
        let me = Principal::claude();
        assert_eq!(uploads.chunk(id, &me, "desk", b"abc").unwrap(), 3);
        assert_eq!(uploads.chunk(id, &me, "desk", b"de").unwrap(), 5);
        assert!(
            uploads
                .chunk(id, &Principal::gemma(), "desk", b"x")
                .is_err()
        );
        assert!(uploads.chunk(id, &me, "rack", b"x").is_err());
        assert!(uploads.take(id, &Principal::gemma(), "desk").is_err());
        let big = vec![0; MAX_VAULT_CHUNK_BYTES + 1];
        assert!(uploads.chunk(id, &me, "desk", &big).is_err());
        assert!(uploads.in_progress(&key("s1"), "desk"));
        assert!(!uploads.in_progress(&key("s1"), "rack"));
        assert!(!uploads.in_progress(&key("s2"), "desk"));
        let up = uploads.take(id, &me, "desk").unwrap();
        assert!(
            !uploads.in_progress(&key("s1"), "desk"),
            "taken for its commit"
        );
        assert_eq!(up.received(), 5);
        assert_eq!(fs::read(up.spool()).unwrap(), b"abcde");
    }

    #[test]
    fn uploads_older_than_an_hour_are_dropped_when_one_begins() {
        let dir = tempfile::tempdir().unwrap();
        let uploads = Uploads::default();
        let old = uploads.begin(meta("s1", "desk"), spool(dir.path(), "a"), 100);
        let kept = uploads.begin(meta("s2", "desk"), spool(dir.path(), "b"), 200);
        uploads.begin(
            meta("s3", "desk"),
            spool(dir.path(), "c"),
            100 + UPLOAD_TTL_SECS + 1,
        );
        let me = Principal::claude();
        assert!(uploads.take(old, &me, "desk").is_err());
        assert!(!dir.path().join("a").exists());
        assert!(uploads.take(kept, &me, "desk").is_ok());
        uploads.expire(i64::MAX);
        assert!(!dir.path().join("c").exists());
    }

    #[test]
    fn one_session_lock_is_held_at_a_time() {
        let locks = Arc::new(SessionLocks::default());
        let inside = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let (locks, inside, most) = (locks.clone(), inside.clone(), most.clone());
                thread::spawn(move || {
                    locks.with(&key("s1"), "desk", || {
                        let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                        most.fetch_max(now, Ordering::SeqCst);
                        thread::sleep(Duration::from_millis(20));
                        inside.fetch_sub(1, Ordering::SeqCst);
                    })
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(most.load(Ordering::SeqCst), 1);
        assert!(locks.map().is_empty(), "an unused lock is not kept");
        // Another session, or the same one on another machine, is not held up.
        locks.with(&key("s1"), "desk", || {
            locks.with(&key("s1"), "rack", || {});
            locks.with(&key("s2"), "desk", || {});
        });
    }
}
