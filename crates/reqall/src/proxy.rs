//! `reqall proxy`: carries hive lines between stdin/stdout and the local hive socket, so a
//! client on another machine can reach the hive with `ssh <host> reqall proxy`. It reads no
//! tokens itself; the hive checks the ones inside the lines.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};

use crate::client::{Transport, check_peer};
use crate::config;
use crate::own_hive;

/// The socket to proxy to: `explicit` if given, else the hive's in the config. A config that
/// reaches the hive over ssh is an error: the proxy runs where the hive does. Reqall's own hive
/// is started when it is not running.
pub fn socket_path(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    let dir = config::config_dir().map_err(|e| e.to_string())?;
    let cfg = config::load_config_from(&dir).map_err(|e| e.to_string())?;
    match Transport::parse(&cfg.hive)? {
        Transport::Unix(path) => {
            if cfg.managed {
                own_hive::ensure_running(&path)?;
            }
            Ok(path)
        }
        Transport::Ssh { host } => Err(format!(
            "this machine reaches the hive over ssh ({host}); run reqall proxy on the hive's machine"
        )),
    }
}

/// Copies `input` to the hive at `socket` and the hive's lines to `output`, flushing each
/// line, until the hive closes the connection. When `input` ends, the hive is told so and
/// finishes answering what it already has.
pub fn run(
    socket: &Path,
    mut input: impl Read + Send + 'static,
    mut output: impl Write,
) -> io::Result<()> {
    let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", socket.display()));
    let stream = UnixStream::connect(socket).map_err(named)?;
    check_peer(&stream, socket).map_err(io::Error::other)?;
    let mut upstream = stream.try_clone().map_err(named)?;
    std::thread::spawn(move || {
        let _ = io::copy(&mut input, &mut upstream);
        let _ = upstream.shutdown(Shutdown::Write);
    });
    let mut replies = BufReader::new(stream);
    let mut line = Vec::new();
    loop {
        line.clear();
        if replies.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        output.write_all(&line)?;
        output.flush()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqall_core::Store;
    use reqall_hive::principals::Principals;
    use reqall_hive::server::{Server, listen};
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::Arc;

    #[test]
    fn carries_lines_both_ways() {
        let dir = tempfile::tempdir().unwrap();
        let tokens = dir.path().join("tokens.toml");
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tokens)
            .unwrap();
        f.write_all(b"[tokens]\nclaude = \"c-tok-123\"\n").unwrap();
        let store = Store::open(&dir.path().join("hive.db")).unwrap();
        let server = Arc::new(Server::new(store, Principals::load(&tokens).unwrap()));
        let socket = dir.path().join("hive.sock");
        let listener = listen(&socket).unwrap();
        std::thread::spawn(move || server.serve(listener));

        let input = concat!(
            r#"{"principal":"claude","token":"c-tok-123","machine":"rack","request":{"op":"ping"}}"#,
            "\n",
            "garbage\n",
            r#"{"principal":"claude","token":"c-tok-123","machine":"rack","request":{"op":"stale"}}"#,
            "\n",
        );
        let mut output = Vec::new();
        run(&socket, io::Cursor::new(input), &mut output).unwrap();
        let lines: Vec<serde_json::Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert_eq!(lines[0]["value"], "pong");
        assert_eq!(lines[1]["status"], "err");
        assert_eq!(lines[2]["value"], serde_json::json!([]));
    }

    #[test]
    fn a_missing_hive_names_the_socket() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("gone.sock");
        let e = run(&socket, io::empty(), io::sink()).unwrap_err();
        assert!(e.to_string().contains("gone.sock"), "{e}");
    }

    #[test]
    fn an_explicit_socket_wins() {
        assert_eq!(
            socket_path(Some("/tmp/x.sock".into())).unwrap(),
            PathBuf::from("/tmp/x.sock")
        );
    }
}
