//! `reqall setup` against a home directory of its own, with stand-ins for the harnesses.

use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{Value, json};

struct Home(tempfile::TempDir);

impl Home {
    fn new() -> Home {
        Home(tempfile::tempdir().unwrap())
    }

    fn path(&self, rest: &str) -> PathBuf {
        self.0.path().join(rest)
    }

    fn write(&self, rest: &str, text: &str) {
        let path = self.path(rest);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    fn read(&self, rest: &str) -> String {
        std::fs::read_to_string(self.path(rest)).unwrap()
    }

    fn json(&self, rest: &str) -> Value {
        serde_json::from_str(&self.read(rest)).unwrap()
    }

    /// A harness's program: a shell script that notes its arguments.
    fn program(&self, name: &str) {
        let script = format!("#!/bin/sh\necho \"$@\" >> \"$HOME/{name}.calls\"\n");
        self.write(&format!("bin/{name}"), &script);
        let mode = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(self.path(&format!("bin/{name}")), mode).unwrap();
    }

    fn setup(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_reqall"));
        command
            .arg("setup")
            .args(args)
            .env_clear()
            .env("HOME", self.0.path())
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin", self.path("bin").display()),
            );
        command
    }

    fn ok(&self, args: &[&str]) -> String {
        let out = self.setup(args);
        let said = String::from_utf8(out.stdout).unwrap();
        let errors = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{args:?}: {said}{errors}");
        said
    }
}

const EXE: &str = env!("CARGO_BIN_EXE_reqall");

#[test]
fn nothing_changes_before_a_yes() {
    let home = Home::new();
    home.write(".gemini/settings.json", "{}\n");
    for args in [
        &["--harness", "gemini"][..],
        &["--harness", "gemini", "--dry-run"],
    ] {
        let said = home.ok(args);
        assert!(said.contains("mcpServers.reqall"), "{said}");
        assert_eq!(home.read(".gemini/settings.json"), "{}\n");
    }
    assert!(!home.path(".gemini/settings.json.bak-reqall").exists());
}

#[test]
fn a_harness_with_a_settings_file_gets_the_server_and_the_hook_and_loses_them_again() {
    let home = Home::new();
    let gemini =
        "{\n  \"theme\": \"dark\",\n  \"mcpServers\": {\"other\": {\"command\": \"x\"}}\n}\n";
    let omp = "{\"mcpServers\": {\"other\": {\"command\": \"x\"}}}";
    home.write(".gemini/settings.json", gemini);
    home.write(".omp/agent/mcp.json", omp);
    let args = [
        "--harness",
        "gemini",
        "--harness",
        "omp",
        "--harness",
        "antigravity",
        "--yes",
    ];
    home.ok(&args);

    let v = home.json(".gemini/settings.json");
    assert_eq!(
        v["mcpServers"]["reqall"],
        json!({"command": EXE, "args": ["mcp"]})
    );
    let hook = v["hooks"]["BeforeAgent"][0]["hooks"][0]["command"]
        .as_str()
        .unwrap();
    assert!(
        hook.ends_with("reqall hook prompt --harness gemini"),
        "{hook}"
    );
    assert_eq!(
        home.json(".omp/agent/mcp.json")["mcpServers"]["reqall"]["command"],
        EXE
    );
    let agy = home.json(".gemini/config/hooks.json");
    assert_eq!(agy["reqall"]["PreInvocation"][0]["timeout"], 5);

    assert!(home.ok(&args).contains("Nothing to change"));

    home.ok(&["--remove", "--yes"]);
    assert_eq!(home.read(".gemini/settings.json"), gemini);
    assert_eq!(home.read(".omp/agent/mcp.json"), omp);
    assert_eq!(home.json(".gemini/config/hooks.json"), json!({}));
    assert_eq!(home.json(".gemini/config/mcp_config.json"), json!({}));
}

#[test]
fn a_harness_with_a_command_of_its_own_is_asked_to_do_it() {
    let home = Home::new();
    home.program("claude");
    home.program("codex");
    home.write(".claude/settings.json", "{\"model\": \"m\"}\n");
    let said = home.ok(&["--yes"]);
    assert!(said.contains("/hooks in Codex"), "{said}");
    assert_eq!(
        home.read("claude.calls"),
        format!("mcp add --scope user reqall -- {EXE} mcp\n")
    );
    assert_eq!(
        home.read("codex.calls"),
        format!("mcp add reqall -- {EXE} mcp\n")
    );
    for file in [".claude/settings.json", ".codex/hooks.json"] {
        let v = home.json(file);
        let hook = &v["hooks"]["UserPromptSubmit"][0]["hooks"][0];
        assert_eq!(hook["type"], "command", "{file}");
    }
    assert_eq!(
        home.read(".claude/settings.json.bak-reqall"),
        "{\"model\": \"m\"}\n"
    );
}

/// It has no command to take a server out, and its newer versions want to be told where to put one.
#[test]
fn opencode_is_asked_in_the_words_it_knows_and_its_entry_is_cut_out_of_its_file() {
    for (says, global) in [("--url", ""), ("--global", " --global")] {
        let home = Home::new();
        home.program("opencode");
        let script = home.read("bin/opencode").replace(
            "echo \"$@\"",
            &format!("case \"$*\" in *--help) echo '{says}'; exit;; esac; echo \"$@\""),
        );
        home.write("bin/opencode", &script);
        home.ok(&["--harness", "opencode", "--yes"]);
        let call = format!("mcp add reqall{global} -- {EXE} mcp\n");
        assert_eq!(home.read("opencode.calls"), call);
    }
    let home = Home::new();
    let file = ".config/opencode/opencode.jsonc";
    home.write(
        file,
        "{\"mcp\": {\"a\": {}, \"reqall\": {\"command\": [\"/opt/old/reqall\", \"mcp\"]}}}",
    );
    home.ok(&["--remove", "--yes"]);
    assert_eq!(home.json(file), json!({"mcp": {"a": {}}}));
    let commented = r#"{ // mine
  "mcp": {
    "a": {}, // the first
    "reqall": {"command": ["/opt/old/reqall", "mcp"]}, /* ours */
  },
  "theme": "dark", // the last
}"#;
    home.write(file, commented);
    home.ok(&["--remove", "--yes"]);
    let left = home.read(file);
    for stays in [
        "// mine",
        "\"a\": {}",
        "// the first",
        "// the last",
        "\"dark\"",
    ] {
        assert!(left.contains(stays), "{left}");
    }
    assert!(!left.contains("/opt/old/reqall"), "{left}");
    // And it still is what OpenCode reads.
    home.program("opencode");
    let said = home.ok(&["--harness", "opencode", "--dry-run"]);
    assert!(said.contains("mcp add reqall"), "{said}");
}

#[test]
fn without_hooks_only_the_tools_go_in() {
    let home = Home::new();
    home.write(".gemini/settings.json", "{}\n");
    home.ok(&["--harness", "gemini", "--no-hooks", "--yes"]);
    let v = home.json(".gemini/settings.json");
    assert!(
        v.get("hooks").is_none() && v["mcpServers"]["reqall"].is_object(),
        "{v}"
    );
}

/// What a harness's own command would overwrite has to be seen before it is run.
#[test]
fn a_server_that_is_there_in_any_form_is_not_handed_to_the_harness_again() {
    let exe = EXE;
    for (entry, says) in [
        (
            format!("command = \"{exe}\"\nargs = [\"mcp\"]"),
            "already set up",
        ),
        (
            format!("command = \"{exe}\"\nargs = [\"mcp\"]\nenabled = false"),
            "turned off",
        ),
        (
            format!("command = \"{exe}\"\nargs = [\"mcp\", \"--principal\", \"x\"]"),
            "other arguments",
        ),
        (
            "url = \"https://example.org/mcp?key=k\"".to_owned(),
            "another address",
        ),
        ("command = \"/opt/mine\"".to_owned(), "/opt/mine"),
        ("startup_timeout_sec = 3".to_owned(), "something else"),
    ] {
        let home = Home::new();
        home.program("codex");
        let before = format!("[mcp_servers.reqall]\n{entry}\n");
        home.write(".codex/config.toml", &before);
        let said = home.ok(&["--harness", "codex", "--no-hooks", "--yes"]);
        assert!(
            said.contains(says) && !said.contains("key=k"),
            "{entry}: {said}"
        );
        assert!(!home.path("codex.calls").exists(), "{entry}");
        assert_eq!(home.read(".codex/config.toml"), before);

        // What setup leaves alone going in, it leaves alone going out.
        home.setup(&["--remove", "--yes"]);
        let ours = ["already set up", "turned off"].contains(&says);
        assert_eq!(home.path("codex.calls").exists(), ours, "{entry}");
    }
    let home = Home::new();
    home.program("claude");
    let url = r#"{"mcpServers": {"reqall": {"type": "http", "url": "http://localhost:1"}}}"#;
    home.write(".claude.json", url);
    let said = home.ok(&["--harness", "claude", "--no-hooks", "--yes"]);
    assert!(said.contains("left alone"), "{said}");
    assert!(!home.path("claude.calls").exists());
}

#[test]
fn removal_finds_the_hook_of_another_copy_and_spares_the_ones_that_only_name_reqall() {
    let home = Home::new();
    let hook = |command: &str| json!({"hooks": [{"type": "command", "command": command}]});
    let mine = hook("notify-send 'reqall hook ran'");
    let v = json!({"hooks": {
        "UserPromptSubmit": [mine, hook("\"/opt/my tools/reqall\" hook prompt --harness claude")],
        "Stop": [hook("/opt/x/reqall hook prompt")],
    }});
    home.write(".claude/settings.json", &v.to_string());
    home.ok(&["--remove", "--yes"]);
    assert_eq!(
        home.json(".claude/settings.json"),
        json!({"hooks": {"UserPromptSubmit": [mine], "Stop": [hook("/opt/x/reqall hook prompt")]}})
    );
}

#[test]
fn removal_says_so_when_a_file_that_names_reqall_cannot_be_read() {
    let home = Home::new();
    let commented = "{ // mine\n\"mcpServers\": {\"reqall\": {\"command\": \"x\"}}}";
    home.write(".cursor/mcp.json", commented);
    home.write(".gemini/settings.json", "{ // no such thing here\n}");
    let out = home.setup(&["--remove", "--yes"]);
    assert_eq!(out.status.code(), Some(1));
    let said = String::from_utf8(out.stdout).unwrap();
    assert!(
        said.contains("by hand") && said.contains("Cursor"),
        "{said}"
    );
    assert!(!said.contains("Gemini"), "{said}");
    assert_eq!(home.read(".cursor/mcp.json"), commented);
}

#[test]
fn another_copy_of_reqall_is_taken_out_and_a_file_with_comments_is_read() {
    let home = Home::new();
    home.program("codex");
    let other = "[mcp_servers.reqall]\ncommand = \"/opt/old/reqall\"\nargs = [\"mcp\"]\n";
    home.write(".codex/config.toml", other);
    let said = home.ok(&["--harness", "codex", "--no-hooks", "--yes"]);
    assert!(said.contains("`--remove` takes it out"), "{said}");
    home.ok(&["--remove", "--harness", "codex", "--yes"]);
    assert!(home.read("codex.calls").contains("mcp remove reqall"));

    home.program("opencode");
    let commented =
        format!("{{ // mine\n\"mcp\": {{\"reqall\": {{\"command\": [\"{EXE}\", \"mcp\"]}},}} }}");
    home.write(".config/opencode/opencode.jsonc", &commented);
    let said = home.ok(&["--harness", "opencode", "--yes"]);
    assert!(said.contains("already set up"), "{said}");
}

/// The harness would rename a new file over it.
#[test]
fn a_read_only_file_is_not_handed_to_the_harness() {
    use std::os::unix::fs::PermissionsExt;
    let home = Home::new();
    home.program("codex");
    home.write(".codex/config.toml", "model = \"x\"\n");
    let file = home.path(".codex/config.toml");
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o444)).unwrap();
    let out = home.setup(&["--harness", "codex", "--no-hooks", "--yes"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("read-only"));
    assert!(!home.path("codex.calls").exists());

    // One that cannot be read at all may have reqall in it.
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read(&file).is_err() {
        let out = home.setup(&["--remove", "--yes"]);
        assert_eq!(out.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&out.stdout).contains("by hand"));
    }
}

#[test]
fn a_codex_home_that_is_not_there_yet_is_made() {
    let home = Home::new();
    home.program("codex");
    let check = "#!/bin/sh\n[ -d \"$CODEX_HOME\" ] || exit 1\n";
    home.write("bin/codex", check);
    let out = home
        .command(&["--harness", "codex", "--no-hooks", "--yes"])
        .env("CODEX_HOME", home.path("elsewhere/codex"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
}

/// Some harnesses give the command to a shell, some do not, and no quoting is right for both.
#[test]
fn a_path_that_a_shell_would_read_as_more_than_a_path_is_refused() {
    let home = Home::new();
    home.write(".gemini/settings.json", "{}\n");
    let program = home.path("a $(chime) folder/reqall");
    std::fs::create_dir_all(program.parent().unwrap()).unwrap();
    // By another program: one that this process has open to write cannot be run.
    let copied = Command::new("cp").arg(EXE).arg(&program).status().unwrap();
    assert!(copied.success());
    let out = Command::new(&program)
        .args(["setup", "--harness", "gemini", "--yes"])
        .env_clear()
        .env("HOME", home.0.path())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("move reqall"));
    assert_eq!(home.read(".gemini/settings.json"), "{}\n");
}

/// A server of that name may be a hive someone set up by hand, for another machine perhaps.
#[test]
fn a_reqall_that_runs_something_else_is_left_alone() {
    let home = Home::new();
    let before = "{\"mcpServers\": {\"reqall\": {\"command\": \"/opt/mine\"}}}";
    home.write(".cursor/mcp.json", before);
    let said = home.ok(&["--harness", "cursor", "--yes"]);
    assert!(
        said.contains("left alone") && said.contains("/opt/mine"),
        "{said}"
    );
    assert_eq!(home.read(".cursor/mcp.json"), before);
}

#[test]
fn settings_that_are_not_json_are_named_and_not_touched() {
    let home = Home::new();
    home.write(".cursor/mcp.json", "{ \"mcpServers\": ");
    let out = home.setup(&["--harness", "cursor", "--yes"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stdout).contains("not JSON"));
    assert_eq!(home.read(".cursor/mcp.json"), "{ \"mcpServers\": ");
    assert!(!Path::new(&home.path(".cursor/mcp.json.bak-reqall")).exists());
}

/// The copy is what someone goes back to: one that a full disk cut off must not pass for whole.
#[test]
fn a_backup_that_did_not_fit_is_made_again() {
    let home = Home::new();
    let before = format!("{{\"note\": \"{}\"}}\n", "x".repeat(100_000));
    home.write(".cursor/mcp.json", &before);
    let out = Command::new("bash")
        .args(["-c", "trap '' XFSZ; ulimit -f 64; exec \"$@\"", "bash", EXE])
        .args(["setup", "--harness", "cursor", "--yes"])
        .env_clear()
        .env("HOME", home.0.path())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(home.read(".cursor/mcp.json") == before);
    assert!(!home.path(".cursor/mcp.json.bak-reqall").exists());
    home.ok(&["--harness", "cursor", "--yes"]);
    assert!(home.read(".cursor/mcp.json.bak-reqall") == before);
}
