//! Changes to a harness's settings file, made in its text: an entry is spliced in or cut out,
//! and every other byte stays. The file is never written back from a parsed copy, which would
//! move a key or respell a value of a file that someone keeps by hand.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::hook::this_exe;

/// One hook entry: the event it is listed under, and the command it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookSite {
    pub event: &'static str,
    pub command: String,
    /// In the unit the harness counts in.
    pub timeout: u32,
}

impl HookSite {
    /// The entry spliced into the event's list, on one line.
    fn entry(&self) -> String {
        format!(
            "{{\"hooks\": [{{\"type\": \"command\", \"command\": {}, \"timeout\": {}}}]}}",
            Value::from(self.command.as_str()),
            self.timeout
        )
    }
}

/// The file itself, where `path` is a link: renaming over a link would put a plain file in its
/// place.
pub(crate) fn behind_link(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Adds the hook to the settings at `path`. Answers whether anything changed.
pub(crate) fn install_hook(path: &Path, site: &HookSite) -> Result<bool, String> {
    edit(
        path,
        |text| add_hook(text, site),
        |v| strip_hook_entries(v, site.event),
    )
}

/// Cuts every reqall hook listed under `event` out of the settings at `path`.
pub(crate) fn uninstall_hook(path: &Path, event: &str) -> Result<bool, String> {
    edit(
        path,
        |text| remove_hook(text, event),
        |v| strip_hook_entries(v, event),
    )
}

/// Sets the member at `keys` (`mcpServers`, `reqall`) to `value` in the settings at `path`.
pub(crate) fn install_member(path: &Path, keys: &[&str], value: &Value) -> Result<bool, String> {
    edit(
        path,
        |text| add_member(text, keys, value),
        |v| strip_member(v, keys),
    )
}

/// Cuts the member at `keys` out, and every object above it that this leaves empty.
pub(crate) fn uninstall_member(path: &Path, keys: &[&str]) -> Result<bool, String> {
    edit(
        path,
        |text| remove_member(text, keys),
        |v| strip_member(v, keys),
    )
}

/// [`uninstall_member`] for a file that may have comments, which stay.
pub(crate) fn uninstall_commented(path: &Path, keys: &[&str]) -> Result<bool, String> {
    let change = |text: &str| {
        let mut way = way_to(&without_comments(text), keys)?;
        let Some((mut object, at)) = way.pop() else {
            return Ok(None);
        };
        let (mut from, mut to) = object.span(at);
        let marks = blank_comments(text);
        let has_comment = |from: usize, to: usize| marks[from..to] != text[from..to];
        // An object that this leaves empty goes too, unless a comment is left in it.
        while object.members.len() == 1
            && let Some((outer, at)) = way.pop()
        {
            let (start, end) = outer.span(at);
            if has_comment(start, from) || has_comment(to, end) {
                break;
            }
            (object, from, to) = (outer, start, end);
        }
        // Only the member goes and one comma, the one after it or else the one before.
        let after = marks[to..]
            .find(|c: char| !c.is_whitespace())
            .map(|n| to + n);
        let before = marks[..from].rfind(|c: char| !c.is_whitespace());
        let is_comma = |at: &usize| marks.as_bytes()[*at] == b',';
        let comma = after.filter(is_comma).or(before.filter(is_comma));
        let mut left = String::with_capacity(text.len());
        let mut end = 0;
        let mut cuts = [Some((from, to)), comma.map(|at| (at, at + 1))];
        cuts.sort();
        for (start, stop) in cuts.into_iter().flatten() {
            left.push_str(&text[end..start]);
            end = stop;
        }
        left.push_str(&text[end..]);
        Ok(Some(left))
    };
    edit_as(path, without_comments, change, |v| strip_member(v, keys))
}

/// Applies `change` to the text at `path`: checked, backed up once, and renamed into place.
/// `strip` takes what `change` may touch out of a parsed copy; the rest must be equal.
fn edit(
    path: &Path,
    change: impl FnOnce(&str) -> Result<Option<String>, String>,
    strip: impl Fn(&mut Value),
) -> Result<bool, String> {
    edit_as(path, str::to_owned, change, strip)
}

/// [`edit`] for a text that `plain` makes JSON of.
fn edit_as(
    path: &Path,
    plain: impl Fn(&str) -> String,
    change: impl FnOnce(&str) -> Result<Option<String>, String>,
    strip: impl Fn(&mut Value),
) -> Result<bool, String> {
    let path = &behind_link(path);
    let (original, existed) = read_settings(path)?;
    let Some(new) = change(&original).map_err(|e| format!("{}: {e}", path.display()))? else {
        return Ok(false); // nothing written, the file's time does not change
    };
    // Renaming a new file over it would work all the same.
    if existed && is_read_only(path) {
        return Err(format!("{} is read-only", path.display()));
    }
    verify_only_the_entry_changed(path, &plain(&original), &plain(&new), strip)?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    backup_once(path, existed)?;
    write_settings(path, &new, existed)?;
    Ok(true)
}

/// Whether its owner took back the right to write to the file.
pub(crate) fn is_read_only(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.permissions().readonly())
}

/// JSON with comments, and with commas after the last of a list, as plain JSON. What is not JSON
/// becomes spaces, so everything else stands where it stood.
pub(crate) fn without_comments(text: &str) -> String {
    let mut plain = blank_comments(text).into_bytes();
    // What came last, and before that: a comma is only one too many after a value.
    let (mut last, mut before) = (0, b'{');
    let mut at = 0;
    while let Some(&byte) = plain.get(at) {
        match byte {
            b' ' | b'\t' | b'\n' | b'\r' => {
                at += 1;
                continue;
            }
            b']' | b'}' if plain[last] == b',' && !b"{[,".contains(&before) => plain[last] = b' ',
            _ => {}
        }
        before = plain[last];
        last = at;
        at = if byte == b'"' {
            string_end(&plain, at)
        } else {
            at + 1
        };
    }
    String::from_utf8(plain).unwrap_or_default()
}

/// `text` with spaces for its comments.
fn blank_comments(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut plain = bytes.to_vec();
    let mut at = 0;
    while at < bytes.len() {
        let rest = &bytes[at..];
        let blank = if rest.starts_with(b"//") {
            rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len())
        } else if rest.starts_with(b"/*") {
            let end = rest[2..].windows(2).position(|w| w == b"*/");
            end.map_or(rest.len(), |end| end + 4)
        } else {
            0
        };
        plain[at..at + blank].fill(b' ');
        at = match bytes[at] {
            b'"' => string_end(bytes, at),
            _ => at + blank.max(1),
        };
    }
    // Only whole comments went.
    String::from_utf8(plain).unwrap_or_default()
}

/// The end of the string that starts at `at`, its closing quote included.
fn string_end(bytes: &[u8], at: usize) -> usize {
    let mut p = at + 1;
    while p < bytes.len() {
        match bytes[p] {
            b'\\' => p += 2,
            b'"' => return p + 1,
            _ => p += 1,
        }
    }
    p.min(bytes.len())
}

/// The settings text, and whether the file was there. A missing file starts from an empty
/// object. A link that leads nowhere is refused: the file it names may be on a disk that is
/// not there now, and a new one would take the link's place.
pub(crate) fn read_settings(path: &Path) -> Result<(String, bool), String> {
    match std::fs::read_to_string(path) {
        Ok(text) if text.trim().is_empty() => Ok(("{}".into(), true)),
        Ok(text) => Ok((text, true)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && path.is_symlink() => Err(format!(
            "{} is a link to a file that is not there",
            path.display()
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(("{}".into(), false)),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Checked before it is written: both texts parse, and with what may change taken out of
/// both, the two values are equal.
fn verify_only_the_entry_changed(
    path: &Path,
    before: &str,
    after: &str,
    strip: impl Fn(&mut Value),
) -> Result<(), String> {
    let refused = |why: String| {
        format!(
            "{}: refusing to write it, it would change more than its own entry: {why}",
            path.display()
        )
    };
    let mut old: Value = serde_json::from_str(before).map_err(|e| refused(e.to_string()))?;
    let mut new: Value = serde_json::from_str(after).map_err(|e| refused(e.to_string()))?;
    strip(&mut old);
    strip(&mut new);
    if old != new {
        return Err(refused("the settings differ outside it".into()));
    }
    Ok(())
}

/// Takes every reqall hook under `event` out of a parsed settings value, dropping an
/// entry, the event's list and then a `hooks` object that this left empty.
fn strip_hook_entries(value: &mut Value, event: &str) {
    let Some(top) = value.as_object_mut() else {
        return;
    };
    let Some(hooks) = top.get_mut("hooks") else {
        return;
    };
    let Some(hooks) = hooks.as_object_mut() else {
        return;
    };
    hooks.retain(|name, list| {
        if name != event {
            return true;
        }
        if let Some(items) = list.as_array_mut() {
            items.retain_mut(|item| {
                if !is_hook_entry(item) {
                    return true;
                }
                let commands = item["hooks"].as_array_mut().expect("the entry's commands");
                commands.retain(|command| !is_hook_command(command));
                !commands.is_empty()
            });
            !items.is_empty()
        } else {
            true
        }
    });
    let hooks_empty = hooks.is_empty();
    if hooks_empty {
        top.remove("hooks");
    }
}

/// Whether a parsed `hooks.<event>` element holds one of ours.
fn is_hook_entry(element: &Value) -> bool {
    let Some(commands) = element.get("hooks").and_then(Value::as_array) else {
        return false;
    };
    commands.iter().any(is_hook_command)
}

fn is_hook_command(command: &Value) -> bool {
    command
        .get("command")
        .and_then(Value::as_str)
        .is_some_and(runs_our_hook)
}

/// Whether `command` is a hook as `reqall setup` writes it, this one or another copy of the
/// program: its path, quoted or not, and `hook prompt` with at most the harness. A command that
/// does more, or only mentions reqall, is someone's own.
pub(crate) fn runs_our_hook(command: &str) -> bool {
    let Some((program, words)) = (match command.strip_prefix('"') {
        Some(rest) => rest.split_once("\" "),
        None => command.split_once(' '),
    }) else {
        return false;
    };
    let program = Path::new(program);
    let named = program.file_name().and_then(|name| name.to_str());
    if program != this_exe() && named != Some("reqall") {
        return false;
    }
    let words: Vec<&str> = words.split(' ').collect();
    match words[..] {
        ["hook", "prompt"] => true,
        ["hook", "prompt", "--harness", name] => name.bytes().all(|b| b.is_ascii_lowercase()),
        _ => false,
    }
}

/// Before the first change the file as it was is copied beside it, once; later
/// runs leave that copy alone.
pub(crate) fn backup_once(path: &Path, existed: bool) -> Result<(), String> {
    if !existed {
        return Ok(());
    }
    let backup = PathBuf::from(format!("{}.bak-reqall", path.display()));
    if backup.exists() {
        return Ok(());
    }
    // It gets its name once it is whole: later runs would take half a copy for the backup.
    let part = PathBuf::from(format!("{}.part", backup.display()));
    // What a killed run left, or a link that would be written through.
    let _ = std::fs::remove_file(&part);
    std::fs::copy(path, &part)
        .and_then(|_| std::fs::File::open(&part)?.sync_all())
        .and_then(|()| std::fs::rename(&part, &backup))
        .map_err(|e| {
            let _ = std::fs::remove_file(&part);
            format!("{}: {e}", backup.display())
        })
}

/// Writes `text` beside the old file and renames it over, keeping the old
/// file's mode.
pub(crate) fn write_settings(path: &Path, text: &str, existed: bool) -> Result<(), String> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let tmp = PathBuf::from(format!("{}.reqall-tmp", path.display()));
    let mode = if existed {
        std::fs::metadata(path)
            .map(|m| m.permissions().mode() & 0o777)
            .unwrap_or(0o644)
    } else {
        0o644
    };
    let written = (|| -> std::io::Result<()> {
        // A leftover from a killed run is replaced; `create_new` never follows a link there.
        match std::fs::remove_file(&tmp) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", path.display()));
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// `settings` with the site's entry spliced in; None when its event has a reqall hook already.
pub fn add_hook(settings: &str, site: &HookSite) -> Result<Option<String>, String> {
    validate(settings, Some(site))?;
    let structure = scan(settings);
    if hook_entry_in(settings, &structure, site.event) {
        return Ok(None);
    }
    let entry = site.entry();
    let inserted = if let Some(array) = structure.event_array(site.event) {
        if array.elems.is_empty() {
            splice_at(settings, array.end - 1, &entry)
        } else {
            let last = *array.elems.last().expect("non-empty");
            splice_at(
                settings,
                last.1,
                &format!(",{}{entry}", ws_before(settings, last.0)),
            )
        }
    } else if let Some(hooks) = &structure.hooks {
        let member = format!("\"{}\": [{entry}]", site.event);
        if hooks.members.is_empty() {
            splice_at(settings, hooks.end - 1, &member)
        } else {
            let last = hooks.members.last().expect("non-empty");
            splice_at(
                settings,
                last.value_end,
                &format!(",{}{member}", ws_before(settings, last.key_start)),
            )
        }
    } else if structure.top.members.is_empty() {
        splice_at(
            settings,
            structure.top.end - 1,
            &format!("\"hooks\": {{\"{}\": [{entry}]}}", site.event),
        )
    } else {
        let last = structure.top.members.last().expect("non-empty");
        splice_at(
            settings,
            last.value_end,
            &format!(
                ",{}\"hooks\": {{\"{}\": [{entry}]}}",
                ws_before(settings, last.key_start),
                site.event
            ),
        )
    };
    Ok(Some(inserted))
}

/// `settings` with every reqall hook under `event` cut out; None when there is none.
pub fn remove_hook(settings: &str, event: &str) -> Result<Option<String>, String> {
    validate(settings, None)?;
    if !hook_entry_in(settings, &scan(settings), event) {
        return Ok(None);
    }
    Ok(Some(remove_all(settings.to_owned(), event)))
}

/// The old text must be JSON with an object at the top, `hooks` an object if it
/// is there, and (for `add_hook`) the event's value a list if it is there.
fn validate(text: &str, site: Option<&HookSite>) -> Result<(), String> {
    let value: Value = serde_json::from_str(text).map_err(|e| format!("is not JSON: {e}"))?;
    let Some(top) = value.as_object() else {
        return Err("is not JSON with an object at the top: the top value is not an object".into());
    };
    let hooks = match top.get("hooks") {
        None => None,
        Some(hooks) => Some(hooks.as_object().ok_or_else(|| {
            "is not JSON with an object at the top: `hooks` is not an object".to_string()
        })?),
    };
    if let (Some(site), Some(hooks)) = (site, hooks)
        && let Some(list) = hooks.get(site.event)
        && !list.is_array()
    {
        return Err(format!("`hooks.{}` is not a list", site.event));
    }
    Ok(())
}

/// Cuts every reqall hook under `event` out of a (valid) settings text, one at a
/// time and rescanning after each cut: the entry with the comma and whitespace
/// that joined it, then the event's list if that left it empty, then `hooks`
/// if that left it empty. An entry that holds other commands too loses only ours.
fn remove_all(mut text: String, event: &str) -> String {
    loop {
        let structure = scan(&text);
        let Some(array) = structure.event_array(event) else {
            return text;
        };
        let ours = |span: &(usize, usize)| is_hook_entry_text(&text[span.0..span.1]);
        let Some(at) = array.elems.iter().position(ours) else {
            return text;
        };
        if let Some((start, end)) = command_among_others(&text, array.elems[at].0) {
            text = splice_span(&text, start, end);
            continue;
        }
        let (start, end) = element_cut(array, at);
        let emptied = array.elems.len() == 1;
        text = splice_span(&text, start, end);
        if !emptied {
            continue;
        }
        // The list is empty now: cut its member, then `hooks` if that emptied it.
        let structure = scan(&text);
        let Some(hooks) = &structure.hooks else {
            return text;
        };
        let Some(at) = hooks.members.iter().position(|m| m.key == event) else {
            return text;
        };
        let (start, end) = member_cut(hooks, at);
        text = splice_span(&text, start, end);
        let structure = scan(&text);
        if structure
            .hooks
            .as_ref()
            .is_some_and(|hooks| hooks.members.is_empty())
        {
            let at = structure
                .top
                .members
                .iter()
                .position(|m| m.key == "hooks")
                .expect("the hooks member");
            let (start, end) = member_cut(&structure.top, at);
            text = splice_span(&text, start, end);
        }
    }
}

/// The span that cuts element `at` out of a list: with the comma and whitespace that joined it.
fn element_cut(array: &ArrayInfo, at: usize) -> (usize, usize) {
    if array.elems.len() == 1 {
        array.elems[0]
    } else if at == 0 {
        (array.elems[0].0, array.elems[1].0)
    } else {
        (array.elems[at - 1].1, array.elems[at].1)
    }
}

/// The span that cuts our first command out of the entry starting at `entry`, when the entry
/// holds other commands as well.
fn command_among_others(text: &str, entry: usize) -> Option<(usize, usize)> {
    let scanner = Scanner {
        bytes: text.as_bytes(),
        text,
    };
    let object = scanner.object(entry);
    let member = object.members.iter().find(|m| m.key == "hooks")?;
    let commands = scanner.array(member_value_start(text, member.key_start));
    let at = commands.elems.iter().position(|&(start, end)| {
        serde_json::from_str(&text[start..end]).is_ok_and(|command| is_hook_command(&command))
    })?;
    (commands.elems.len() > 1).then(|| element_cut(&commands, at))
}

/// The span that cuts member `at` out of an object: with the comma and
/// whitespace that joined it (the comma before it, else the one after it).
fn member_cut(object: &ObjectInfo, at: usize) -> (usize, usize) {
    let member = &object.members[at];
    if object.members.len() == 1 {
        (member.key_start, member.value_end)
    } else if at == 0 {
        (member.key_start, object.members[1].key_start)
    } else {
        (object.members[at - 1].value_end, member.value_end)
    }
}

fn splice_at(text: &str, at: usize, insertion: &str) -> String {
    format!("{}{insertion}{}", &text[..at], &text[at..])
}

fn splice_span(text: &str, start: usize, end: usize) -> String {
    format!("{}{}", &text[..start], &text[end..])
}

/// The whitespace standing right before byte `at` (back to the comma, bracket
/// or brace it follows).
fn ws_before(text: &str, at: usize) -> &str {
    let bytes = text.as_bytes();
    let mut start = at;
    while start > 0 && matches!(bytes[start - 1], b' ' | b'\t' | b'\n' | b'\r') {
        start -= 1;
    }
    &text[start..at]
}

/// `text` with the member at `keys` set to `value`; None when it already is.
pub fn add_member(text: &str, keys: &[&str], value: &Value) -> Result<Option<String>, String> {
    let parsed = object_at_top(text)?;
    let mut held = Some(&parsed);
    for key in keys {
        held = held.and_then(|v| v.get(key));
    }
    if held == Some(value) {
        return Ok(None);
    }
    let cut = remove_member(text, keys)?;
    let work = cut.as_deref().unwrap_or(text);
    // Walk down as far as the objects are there, and write the rest as one member.
    let scanner = Scanner {
        bytes: work.as_bytes(),
        text: work,
    };
    let mut object = scanner.object(scanner.skip_ws(0));
    let mut depth = 0;
    while depth + 1 < keys.len() {
        let Some(member) = object.members.iter().find(|m| m.key == keys[depth]) else {
            break;
        };
        let start = member_value_start(work, member.key_start);
        if work.as_bytes()[start] != b'{' {
            return Err(format!("`{}` is not an object", keys[..=depth].join(".")));
        }
        object = scanner.object(start);
        depth += 1;
    }
    let mut inner = value.clone();
    for key in keys[depth + 1..].iter().rev() {
        inner = Value::Object([(key.to_string(), inner)].into_iter().collect());
    }
    let member = format!("{}: {inner}", Value::from(keys[depth]));
    Ok(Some(match object.members.last() {
        None => splice_at(work, object.end - 1, &member),
        Some(last) => splice_at(
            work,
            last.value_end,
            &format!(",{}{member}", ws_before(work, last.key_start)),
        ),
    }))
}

/// `text` without the member at `keys`, nor any object above it that this leaves empty; None
/// when it is not there.
pub fn remove_member(text: &str, keys: &[&str]) -> Result<Option<String>, String> {
    Ok(member_at(text, keys)?.map(|(object, at)| {
        let (start, end) = member_cut(&object, at);
        splice_span(text, start, end)
    }))
}

/// What [`remove_member`] cuts out: which member, of which object.
fn member_at(text: &str, keys: &[&str]) -> Result<Option<(ObjectInfo, usize)>, String> {
    let mut way = way_to(text, keys)?;
    while way.len() > 1 && way[way.len() - 1].0.members.len() == 1 {
        way.pop();
    }
    Ok(way.pop())
}

/// The member at `keys` and the ones it is in, the outermost first: which member, of which
/// object. Empty when it is not there.
fn way_to(text: &str, keys: &[&str]) -> Result<Vec<(ObjectInfo, usize)>, String> {
    object_at_top(text)?;
    let scanner = Scanner {
        bytes: text.as_bytes(),
        text,
    };
    let mut object = scanner.object(scanner.skip_ws(0));
    let mut path = Vec::new();
    for (depth, key) in keys.iter().enumerate() {
        let Some(at) = object.members.iter().position(|m| m.key == *key) else {
            return Ok(Vec::new());
        };
        let start = member_value_start(text, object.members[at].key_start);
        path.push((object, at));
        if depth + 1 == keys.len() {
            break;
        }
        if text.as_bytes()[start] != b'{' {
            return Ok(Vec::new());
        }
        object = scanner.object(start);
    }
    Ok(path)
}

/// Takes the member at `keys` out of a parsed copy as [`remove_member`] does from the text.
fn strip_member(value: &mut Value, keys: &[&str]) {
    let [key, rest @ ..] = keys else { return };
    let Some(object) = value.as_object_mut() else {
        return;
    };
    if let Some(inner) = object.get_mut(*key) {
        strip_member(inner, rest);
        if rest.is_empty() || inner.as_object().is_some_and(serde_json::Map::is_empty) {
            object.remove(*key);
        }
    }
}

fn object_at_top(text: &str) -> Result<Value, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| format!("is not JSON: {e}"))?;
    if !value.is_object() {
        return Err("is not JSON with an object at the top".into());
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// the scanner: byte spans of the way to `hooks.<event>`, over valid JSON text

struct Member {
    key: String,
    key_start: usize,
    value_end: usize,
}

struct ObjectInfo {
    end: usize,
    members: Vec<Member>,
}

impl ObjectInfo {
    /// Where the member at `at` starts and ends.
    fn span(&self, at: usize) -> (usize, usize) {
        (self.members[at].key_start, self.members[at].value_end)
    }
}

struct ArrayInfo {
    end: usize,
    elems: Vec<(usize, usize)>,
}

struct Structure {
    top: ObjectInfo,
    hooks: Option<ObjectInfo>,
    /// (event name, its member in `hooks`, its list when the value is one)
    events: Vec<(String, ArrayInfo)>,
}

impl Structure {
    fn event_array(&self, name: &str) -> Option<&ArrayInfo> {
        self.events
            .iter()
            .find(|(event, _)| event == name)
            .map(|(_, array)| array)
    }
}

/// Whether the list under `hooks.<name>` already holds a reqall hook.
fn hook_entry_in(text: &str, structure: &Structure, name: &str) -> bool {
    let Some(array) = structure.event_array(name) else {
        return false;
    };
    array
        .elems
        .iter()
        .any(|span| is_hook_entry_text(&text[span.0..span.1]))
}

fn is_hook_entry_text(element: &str) -> bool {
    serde_json::from_str::<Value>(element).is_ok_and(|value| is_hook_entry(&value))
}

/// The spans on the way to `hooks.<event>`. The text is valid JSON (checked
/// before), so the scanner only walks: objects, lists and strings, escapes
/// included.
fn scan(text: &str) -> Structure {
    let scanner = Scanner {
        bytes: text.as_bytes(),
        text,
    };
    let top_start = scanner.skip_ws(0);
    let top = scanner.object(top_start);
    let hooks = top
        .members
        .iter()
        .find(|m| m.key == "hooks")
        .and_then(|member| {
            let value_start = member_value_start(text, member.key_start);
            (text.as_bytes()[value_start] == b'{').then(|| scanner.object(value_start))
        });
    let events = match &hooks {
        None => Vec::new(),
        Some(hooks) => hooks
            .members
            .iter()
            .filter_map(|member| {
                let value_start = member_value_start(text, member.key_start);
                (text.as_bytes()[value_start] == b'[')
                    .then(|| (member.key.clone(), scanner.array(value_start)))
            })
            .collect(),
    };
    Structure { top, hooks, events }
}

/// Where a member's value starts: past its key and the colon.
fn member_value_start(text: &str, key_start: usize) -> usize {
    let scanner = Scanner {
        bytes: text.as_bytes(),
        text,
    };
    let key_end = scanner.string(key_start);
    let colon = scanner.skip_ws(key_end);
    scanner.skip_ws(colon + 1)
}

struct Scanner<'a> {
    bytes: &'a [u8],
    text: &'a str,
}

impl Scanner<'_> {
    fn skip_ws(&self, mut at: usize) -> usize {
        while at < self.bytes.len() && matches!(self.bytes[at], b' ' | b'\t' | b'\n' | b'\r') {
            at += 1;
        }
        at
    }

    /// The end of the string starting at `at` (its closing quote included).
    fn string(&self, at: usize) -> usize {
        string_end(self.bytes, at)
    }

    /// The end of the value starting at `at`.
    fn value(&self, at: usize) -> usize {
        match self.bytes[at] {
            b'{' => self.object(at).end,
            b'[' => self.array(at).end,
            b'"' => self.string(at),
            _ => {
                let mut p = at;
                while p < self.bytes.len()
                    && !matches!(
                        self.bytes[p],
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r'
                    )
                {
                    p += 1;
                }
                p
            }
        }
    }

    fn object(&self, start: usize) -> ObjectInfo {
        let mut members = Vec::new();
        let mut p = self.skip_ws(start + 1);
        if self.bytes[p] == b'}' {
            return ObjectInfo {
                end: p + 1,
                members,
            };
        }
        loop {
            let key_start = p;
            let key_end = self.string(p);
            let key = serde_json::from_str(&self.text[key_start..key_end]).unwrap_or_default();
            p = self.skip_ws(key_end);
            p = self.skip_ws(p + 1); // the colon
            let value_end = self.value(p);
            members.push(Member {
                key,
                key_start,
                value_end,
            });
            p = self.skip_ws(value_end);
            if self.bytes[p] == b',' {
                p = self.skip_ws(p + 1);
            } else {
                return ObjectInfo {
                    end: p + 1,
                    members,
                };
            }
        }
    }

    fn array(&self, start: usize) -> ArrayInfo {
        let mut elems = Vec::new();
        let mut p = self.skip_ws(start + 1);
        if self.bytes[p] == b']' {
            return ArrayInfo { end: p + 1, elems };
        }
        loop {
            let elem_start = p;
            let elem_end = self.value(p);
            elems.push((elem_start, elem_end));
            p = self.skip_ws(elem_end);
            if self.bytes[p] == b',' {
                p = self.skip_ws(p + 1);
            } else {
                return ArrayInfo { end: p + 1, elems };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A settings file laid out the way no JSON writer would: tabs, uneven spacing, keys out of
    /// alphabetical order, a number in exponent form, escapes and a brace inside a string.
    const ODD: &str = "{\n\t\"permissions\": {\"allow\": [\"Bash(ls:*)\"],   \"deny\": []},\n\t\"model\": \"fable\",\n\t\"hooks\": {\n\t\t\"SessionStart\": [ {\"matcher\": \"^(startup)$\", \"hooks\": [{\"type\": \"command\", \"command\": \"bash greet.sh session\", \"timeout\": 10}]} ],\n\t\t\"PreToolUse\": [{\"matcher\":\"Bash\",\"hooks\":[{\"type\":\"command\",\"command\":\"$HOME/.local/bin/git-guard || exit 2\",\"timeout\":10}]}]\n\t},\n\t\"enabledPlugins\": {\"zeta@x\": true, \"alpha@x\": false},\n\t\"autoCompactWindow\": 1e3,\n\t\"theme\": \"caf\\u00e9 \\\"dark\\\" {not a brace}\"\n}\n";
    const ENTRY: &str = "{\"hooks\": [{\"type\": \"command\", \"command\": \"/opt/bin/reqall hook prompt\", \"timeout\": 5}]}";

    /// What was put in, when `after` is `before` with exactly one run of bytes inserted.
    fn one_insertion<'a>(before: &str, after: &'a str) -> Option<&'a str> {
        let head = before
            .bytes()
            .zip(after.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        let tail = before[head..]
            .bytes()
            .rev()
            .zip(after[head..].bytes().rev())
            .take_while(|(a, b)| a == b)
            .count();
        (head + tail == before.len()).then(|| &after[head..after.len() - tail])
    }

    fn value(text: &str) -> serde_json::Value {
        serde_json::from_str(text).unwrap()
    }

    fn prompt() -> HookSite {
        HookSite {
            event: "UserPromptSubmit",
            command: "/opt/bin/reqall hook prompt".into(),
            timeout: 5,
        }
    }

    fn start() -> HookSite {
        HookSite {
            event: "SessionStart",
            command: "/opt/bin/reqall hook prompt --harness codex".into(),
            timeout: 5,
        }
    }

    #[test]
    fn install_changes_nothing_but_its_own_entry() {
        let after = add_hook(ODD, &prompt())
            .unwrap()
            .expect("an entry is added");
        let inserted = one_insertion(ODD, &after)
            .expect("one run of bytes went in; nothing else moved or changed");
        assert_eq!(inserted, format!(",\n\t\t\"UserPromptSubmit\": [{ENTRY}]"));

        let at = |needle: &str| {
            after
                .find(needle)
                .unwrap_or_else(|| panic!("{needle} is gone:\n{after}"))
        };
        let order = [
            "\"permissions\": {\"allow\": [\"Bash(ls:*)\"],   \"deny\": []}",
            "\"model\": \"fable\"",
            "\"hooks\": {",
            "\"SessionStart\": [ {\"matcher\"",
            "\"PreToolUse\": [{\"matcher\":\"Bash\"",
            "\"UserPromptSubmit\"",
            "\"enabledPlugins\": {\"zeta@x\": true, \"alpha@x\": false}",
            "\"autoCompactWindow\": 1e3",
            "\"theme\": \"caf\\u00e9 \\\"dark\\\" {not a brace}\"",
        ];
        assert!(order.windows(2).all(|w| at(w[0]) < at(w[1])), "{after}");
        let mut without = value(&after);
        assert_eq!(
            without["hooks"]
                .as_object_mut()
                .unwrap()
                .remove("UserPromptSubmit"),
            Some(value(&format!("[{ENTRY}]")))
        );
        assert_eq!(without, value(ODD));

        assert_eq!(add_hook(&after, &prompt()).unwrap(), None);
        assert_eq!(
            remove_hook(&after, "UserPromptSubmit").unwrap().as_deref(),
            Some(ODD)
        );
        assert_eq!(remove_hook(ODD, "UserPromptSubmit").unwrap(), None);
        let started = add_hook(ODD, &start()).unwrap().unwrap();
        assert_eq!(
            one_insertion(ODD, &started),
            Some(
                format!(
                    ", {}",
                    ENTRY.replace("hook prompt", "hook prompt --harness codex")
                )
                .as_str()
            )
        );
        assert_eq!(
            value(&started)["hooks"]["SessionStart"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn install_finds_its_place_in_every_layout_and_uninstall_undoes_it() {
        let layouts = [
            ("{}", true),
            ("{\"model\": \"fable\"}\n", true),
            (
                "{\n  \"model\": \"fable\",\n  \"hooks\": {\n    \"UserPromptSubmit\": [\n      {\"hooks\": [{\"type\": \"command\", \"command\": \"other-tool\"}]}\n    ]\n  }\n}\n",
                true,
            ),
            (
                "{\"hooks\":{\"SessionStart\":[{\"hooks\":[{\"type\":\"command\",\"command\":\"bash greet.sh\"}]}]}}",
                true,
            ),
            ("{\n  \"model\": \"fable\",\n  \"hooks\": {}\n}\n", false),
        ];
        for (before, exact) in layouts {
            for (event, list, word) in [
                (&prompt(), "UserPromptSubmit", "prompt"),
                (&start(), "SessionStart", "prompt --harness codex"),
            ] {
                let after = add_hook(before, event).unwrap().unwrap();
                assert!(
                    one_insertion(before, &after).is_some(),
                    "{before:?} -> {after:?}"
                );
                let entries = value(&after)["hooks"][list].as_array().unwrap().clone();
                let had = value(before)["hooks"][list].as_array().map_or(0, Vec::len);
                assert_eq!(entries.len(), had + 1, "{after}");
                assert_eq!(
                    entries.last().unwrap()["hooks"][0]["command"],
                    format!("/opt/bin/reqall hook {word}")
                );
                assert_eq!(add_hook(&after, event).unwrap(), None);
                let back = remove_hook(&after, list).unwrap().unwrap();
                if exact {
                    assert_eq!(back, before);
                } else {
                    assert_eq!(value(&back), value("{\"model\": \"fable\"}"));
                }
            }
        }
    }

    /// Claude Code's own editor adds a command to the group that is there.
    #[test]
    fn commands_the_owner_added_beside_ours_stay() {
        const OURS: &str =
            r#"{"type": "command", "command": "/opt/bin/reqall hook prompt", "timeout": 5}"#;
        const THEIRS: &str = r#"{"type": "command", "command": "bash {notes}.sh"}"#;
        const MORE: &str = r#"{"type": "command", "command": "chime"}"#;
        let strip = |v: &mut Value| strip_hook_entries(v, "UserPromptSubmit");
        let with = |commands: &str| {
            format!("{{\"hooks\": {{\"UserPromptSubmit\": [{{\"hooks\": [{commands}]}}]}}}}")
        };
        for (before, left) in [
            (format!("{OURS}, {THEIRS}"), THEIRS.to_owned()),
            (format!("{THEIRS}, {OURS}"), THEIRS.to_owned()),
            (
                format!("{THEIRS},\n {OURS}, {MORE}"),
                format!("{THEIRS}, {MORE}"),
            ),
        ] {
            let before = with(&before);
            let after = remove_hook(&before, "UserPromptSubmit").unwrap().unwrap();
            assert_eq!(after, with(&left));
            verify_only_the_entry_changed(Path::new("s"), &before, &after, strip).unwrap();
        }
        // Losing one of them is refused.
        let gone = with(MORE);
        let before = with(&format!("{OURS}, {THEIRS}, {MORE}"));
        assert!(verify_only_the_entry_changed(Path::new("s"), &before, &gone, strip).is_err());
    }

    #[test]
    fn only_a_command_that_setup_wrote_counts_as_ours() {
        let own = format!("{} hook prompt", this_exe().display());
        for ours in [
            "/opt/bin/reqall hook prompt",
            "/opt/bin/reqall hook prompt --harness gemini",
            "\"/opt/my tools/reqall\" hook prompt --harness codex",
            own.as_str(),
        ] {
            assert!(runs_our_hook(ours), "{ours}");
        }
        for theirs in [
            "notify 'reqall hook ran'",
            "/opt/bin/reqall hook prompt && chime",
            "/opt/bin/reqall hook prompt --harness codex; chime",
            "/opt/bin/reqall hook prompt --harness $(chime)",
            "/opt/bin/not-reqall hook prompt",
            "env X=1 /opt/bin/reqall hook prompt",
            "/opt/bin/reqall recall x",
            "/opt/bin/reqall",
        ] {
            assert!(!runs_our_hook(theirs), "{theirs}");
            let text = json_entry(theirs);
            assert_eq!(remove_hook(&text, "UserPromptSubmit").unwrap(), None);
        }
        // Ours, but where setup never puts one.
        let text = json_entry("/opt/bin/reqall hook prompt");
        assert_eq!(remove_hook(&text, "SessionStart").unwrap(), None);
    }

    fn json_entry(command: &str) -> String {
        let hook = serde_json::json!({"type": "command", "command": command});
        serde_json::json!({"hooks": {"UserPromptSubmit": [{"hooks": [hook]}]}}).to_string()
    }

    #[test]
    fn a_link_to_nowhere_and_a_read_only_file_are_left_as_they_are() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("link.json");
        std::os::unix::fs::symlink(dir.path().join("gone.json"), &link).unwrap();
        let keys = ["mcpServers", "reqall"];
        let e = install_member(&link, &keys, &value("1")).unwrap_err();
        assert!(e.contains("not there") && link.is_symlink(), "{e}");

        let fixed = dir.path().join("fixed.json");
        std::fs::write(&fixed, "{}").unwrap();
        std::fs::set_permissions(&fixed, std::fs::Permissions::from_mode(0o444)).unwrap();
        let e = install_member(&fixed, &keys, &value("1")).unwrap_err();
        assert!(e.contains("read-only"), "{e}");
        assert_eq!(std::fs::read_to_string(&fixed).unwrap(), "{}");
    }

    #[test]
    fn comments_go_and_what_looks_like_one_in_a_string_stays() {
        let text = r#"{ // the first
            "url": "http://x//y", /* two, "of" them */
            "quote": "a \" // b", "back": "c:\\",
            "list": [1, 2, /* none */ ], // last
        }"#;
        assert_eq!(
            value(&without_comments(text)),
            serde_json::json!({"url": "http://x//y", "quote": "a \" // b", "back": "c:\\",
                "list": [1, 2]})
        );
        assert_eq!(without_comments(text).len(), text.len());
        for broken in ["{ /* open", "{\"open", "{ //", "{,}", "[1,,]"] {
            assert!(serde_json::from_str::<Value>(&without_comments(broken)).is_err());
        }
    }

    #[test]
    fn a_member_goes_from_a_file_with_comments_and_the_comments_stay() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("settings.jsonc");
        for (before, after) in [
            (r#"{"mcp":{"reqall":{"command":["x","mcp"]}},}"#, "{}"),
            (r#"{"a":1, "mcp":{"reqall":{}}, }"#, r#"{"a":1,  }"#),
            (
                "{\"mcp\": {\"reqall\": {}, // ours\n// theirs\n\"b\": {}}}",
                "{\"mcp\": { // ours\n// theirs\n\"b\": {}}}",
            ),
            (
                "{\"mcp\": {\"b\": {} // first\n, // then\n\"reqall\": {}}}",
                "{\"mcp\": {\"b\": {} // first\n // then\n}}",
            ),
            (
                "{\"mcp\": {\n// \"docs\": {}\n\"reqall\": {}\n}, \"a\": 1}",
                "{\"mcp\": {\n// \"docs\": {}\n\n}, \"a\": 1}",
            ),
            (
                "{\"a\": 1, // last\n\"mcp\": {\"reqall\": {}}}",
                "{\"a\": 1 // last\n}",
            ),
        ] {
            std::fs::write(&file, before).unwrap();
            assert_eq!(
                uninstall_commented(&file, &["mcp", "reqall"]),
                Ok(true),
                "{before}"
            );
            assert_eq!(std::fs::read_to_string(&file).unwrap(), after);
        }
    }

    #[test]
    fn a_file_that_is_not_an_object_of_json_is_refused() {
        for bad in [
            "",
            "{ \"hooks\": ",
            "[1, 2]",
            "{\"hooks\": []}",
            "{\"hooks\": {\"UserPromptSubmit\": {}}}",
        ] {
            assert!(add_hook(bad, &prompt()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_server_goes_in_and_comes_out_without_moving_anything_else() {
        let server = value(r#"{"command": "/opt/bin/reqall", "args": ["mcp"]}"#);
        let keys = ["mcpServers", "reqall"];
        for before in [
            "{}",
            "{\"theme\": \"dark\"}\n",
            "{\n  \"mcpServers\": {\n    \"other\": {\"command\": \"x\"}\n  },\n  \"theme\": 1e3\n}\n",
            ODD,
        ] {
            let after = add_member(before, &keys, &server).unwrap().unwrap();
            assert!(one_insertion(before, &after).is_some(), "{after}");
            assert_eq!(value(&after)["mcpServers"]["reqall"], server);
            assert_eq!(add_member(&after, &keys, &server).unwrap(), None);
            let back = remove_member(&after, &keys).unwrap().unwrap();
            assert_eq!(back, before);
            assert_eq!(remove_member(&back, &keys).unwrap(), None);
        }
    }

    #[test]
    fn a_server_that_changed_is_replaced_and_its_neighbours_stay() {
        let keys = ["mcp", "servers", "reqall"];
        let before = r#"{"mcp": {"servers": {"a": 1, "reqall": {"old": true}, "b": 2}}}"#;
        let after = add_member(before, &keys, &value(r#"{"new": true}"#))
            .unwrap()
            .unwrap();
        assert_eq!(
            value(&after),
            value(r#"{"mcp": {"servers": {"a": 1, "b": 2, "reqall": {"new": true}}}}"#)
        );
        assert!(add_member(r#"{"mcp": []}"#, &keys, &value("1")).is_err());
        assert!(add_member("[]", &keys, &value("1")).is_err());
    }

    #[test]
    fn a_change_is_backed_up_once_and_keeps_the_files_mode_and_link() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("dotfiles.json");
        let link = dir.path().join("settings.json");
        std::fs::write(&real, "{\"a\": 1}\n").unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let keys = ["mcpServers", "reqall"];

        assert!(install_member(&link, &keys, &value("{}")).unwrap());
        assert!(!install_member(&link, &keys, &value("{}")).unwrap());
        assert!(install_member(&link, &keys, &value("{\"x\": 1}")).unwrap());
        assert!(link.is_symlink());
        let mode = std::fs::metadata(&real).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        let backup = dir.path().join("dotfiles.json.bak-reqall");
        assert_eq!(std::fs::read_to_string(backup).unwrap(), "{\"a\": 1}\n");

        assert!(uninstall_member(&link, &keys).unwrap());
        assert_eq!(std::fs::read_to_string(&real).unwrap(), "{\"a\": 1}\n");
    }
}
