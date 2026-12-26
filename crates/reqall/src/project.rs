//! Which project a working directory belongs to, as a scope name.
//!
//! A project is the repository around the directory: a git worktree counts as the repository
//! it was made from. `project_roots` in the config names folders whose children are projects
//! where they are in no repository.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use reqall_core::validate::MAX_SCOPE_CHARS;

/// Folders read while a harness's folder name is matched against the directories that exist.
const MAX_FOLDERS_READ: usize = 400;

/// How much of a worktree's `.git` file is read: one line with a path.
const MAX_GIT_FILE: u64 = 8 << 10;

/// Where projects are looked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Projects {
    home: PathBuf,
    roots: Vec<PathBuf>,
}

impl Projects {
    pub fn new(home: &Path, roots: &[PathBuf]) -> Projects {
        // T3 Code keeps a project's worktrees in `~/.t3/worktrees/<project>/`.
        let mut all = vec![home.join(".t3").join("worktrees")];
        all.extend(roots.iter().cloned());
        Projects {
            home: home.to_path_buf(),
            roots: all,
        }
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    /// The scope for a working directory, or None where it says nothing about a project: the
    /// home directory itself, or a directory in no repository and under no root.
    pub fn scope_of(&self, cwd: &Path) -> Option<String> {
        self.repository_of(cwd).or_else(|| {
            let first = self
                .roots
                .iter()
                .find_map(|root| cwd.strip_prefix(root).ok()?.components().next())?;
            clean_scope(&first.as_os_str().to_string_lossy())
        })
    }

    /// The name of the repository around `cwd`.
    fn repository_of(&self, cwd: &Path) -> Option<String> {
        for dir in cwd.ancestors() {
            // A home directory kept in git (dotfiles) is not the project of all below it.
            if dir == self.home || dir.parent().is_none() {
                return None;
            }
            let git = dir.join(".git");
            let Ok(meta) = fs::metadata(&git) else {
                continue;
            };
            let repository = if meta.is_dir() {
                Some(dir.to_path_buf())
            } else {
                Some(main_checkout(&git).unwrap_or_else(|| dir.to_path_buf()))
            };
            return repository?
                .file_name()
                .and_then(|name| clean_scope(&name.to_string_lossy()));
        }
        None
    }

    /// The scope behind a folder that a harness named after a working directory. The spelling
    /// loses information (`a-b` may be `a/b`), so it is matched against the directories that
    /// exist, and the longest match wins. No match gives no scope.
    pub fn scope_of_folder(&self, folder: &str, spelling: Spelling) -> Option<String> {
        let home = spelling.path(&self.home);
        let rest = folder.strip_prefix(&home)?.strip_prefix('-')?;
        let mut left = MAX_FOLDERS_READ;
        let dir = find_dir(&self.home, rest, spelling, &mut left)?;
        self.scope_of(&dir)
    }
}

/// How a harness writes a working directory as one folder name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spelling {
    /// Every character that is not a letter or digit becomes `-`.
    Claude,
    /// The same, with each part's leading dots dropped and no leading `-`.
    Cursor,
}

impl Spelling {
    fn part(self, part: &str) -> String {
        let part = match self {
            Spelling::Claude => part,
            Spelling::Cursor => part.trim_start_matches('.'),
        };
        part.chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect()
    }

    pub(crate) fn path(self, path: &Path) -> String {
        let path = path.to_string_lossy();
        let parts: Vec<String> = path
            .split('/')
            .filter(|part| !part.is_empty())
            .map(|part| self.part(part))
            .filter(|part| !part.is_empty())
            .collect();
        match self {
            Spelling::Claude => format!("-{}", parts.join("-")),
            Spelling::Cursor => parts.join("-"),
        }
    }
}

/// The directory below `dir` that `rest` spells, or the deepest one it starts with.
fn find_dir(dir: &Path, rest: &str, spelling: Spelling, left: &mut usize) -> Option<PathBuf> {
    *left = left.checked_sub(1)?;
    let mut matches: Vec<(usize, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir).ok()?.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let part = spelling.part(&entry.file_name().to_string_lossy());
        let fits = !part.is_empty()
            && (rest == part
                || rest
                    .strip_prefix(&part)
                    .is_some_and(|tail| tail.starts_with('-')));
        if fits {
            matches.push((part.len(), entry.path()));
        }
    }
    matches.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (len, path) in &matches {
        if *len == rest.len() {
            return Some(path.clone());
        }
        if let Some(found) = find_dir(path, &rest[len + 1..], spelling, left) {
            return Some(found);
        }
    }
    matches.into_iter().next().map(|(_, path)| path)
}

/// The main checkout behind a worktree's `.git` file (`gitdir: <main>/.git/worktrees/<name>`).
/// None for a submodule, whose own folder names it.
fn main_checkout(git_file: &Path) -> Option<PathBuf> {
    // A repository that someone else made may have anything there, a pipe or an endless device.
    if !fs::metadata(git_file).ok()?.is_file() {
        return None;
    }
    let mut text = String::new();
    let file = fs::File::open(git_file).ok()?;
    file.take(MAX_GIT_FILE).read_to_string(&mut text).ok()?;
    let gitdir = Path::new(text.strip_prefix("gitdir:")?.trim());
    let gitdir = git_file.parent()?.join(gitdir);
    let worktrees = gitdir.parent()?;
    if worktrees.file_name()? != "worktrees" {
        return None;
    }
    let common = worktrees.parent()?;
    if common.file_name()? == ".git" {
        return Some(common.parent()?.to_path_buf());
    }
    // A bare repository: `<name>.git/worktrees/<worktree>`.
    Some(common.with_extension(""))
}

/// A folder's name as a scope: lowercase, spaces as dashes, nothing but `[a-z0-9._-]`, at most
/// the hive's scope length.
fn clean_scope(raw: &str) -> Option<String> {
    let mut out = String::new();
    for c in raw.trim().chars() {
        let c = c.to_ascii_lowercase();
        let mapped = if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            c
        } else if c.is_whitespace() {
            '-'
        } else {
            continue;
        };
        if mapped == '-' && out.ends_with('-') {
            continue;
        }
        if out.len() >= MAX_SCOPE_CHARS {
            break;
        }
        out.push(mapped);
    }
    let out = out.trim_matches(['-', '.']).to_string();
    (!out.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(at: &Path) {
        fs::create_dir_all(at.join(".git")).unwrap();
    }

    #[test]
    fn a_repository_names_the_project_of_everything_in_it() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        repo(&home);
        repo(&home.join("code/My App"));
        fs::create_dir_all(home.join("code/My App/src/deep")).unwrap();
        fs::create_dir_all(home.join("notes")).unwrap();
        let projects = Projects::new(&home, &[]);
        assert_eq!(
            projects
                .scope_of(&home.join("code/My App/src/deep"))
                .as_deref(),
            Some("my-app")
        );
        assert_eq!(projects.scope_of(&home), None, "dotfiles in git");
        assert_eq!(projects.scope_of(&home.join("notes")), None);
        assert_eq!(projects.scope_of(Path::new("/")), None);
    }

    #[test]
    fn a_worktree_belongs_to_the_repository_it_was_made_from() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        repo(&home.join("code/widget"));
        let worktree = home.join("elsewhere/fix-42");
        fs::create_dir_all(&worktree).unwrap();
        let main = home.join("code/widget/.git/worktrees/fix-42");
        fs::write(
            worktree.join(".git"),
            format!("gitdir: {}\n", main.display()),
        )
        .unwrap();
        // A submodule's `.git` is a file too, and it is its own project.
        let submodule = home.join("code/widget/vendor/lib");
        fs::create_dir_all(&submodule).unwrap();
        fs::write(submodule.join(".git"), "gitdir: ../../.git/modules/lib\n").unwrap();
        let bare = home.join("trees/a");
        fs::create_dir_all(&bare).unwrap();
        fs::write(bare.join(".git"), "gitdir: /srv/gadget.git/worktrees/a\n").unwrap();

        let projects = Projects::new(home, &[]);
        assert_eq!(projects.scope_of(&worktree).as_deref(), Some("widget"));
        assert_eq!(projects.scope_of(&submodule).as_deref(), Some("lib"));
        assert_eq!(projects.scope_of(&bare).as_deref(), Some("gadget"));
    }

    #[test]
    fn a_worktree_under_a_root_still_belongs_to_its_repository() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        repo(&home.join("code/widget"));
        let worktree = home.join("code/widget-fix");
        fs::create_dir_all(&worktree).unwrap();
        let main = home.join("code/widget/.git/worktrees/widget-fix");
        let link = format!("gitdir: {}\n", main.display());
        fs::write(worktree.join(".git"), link).unwrap();
        repo(&home.join("code/group/inner"));
        fs::create_dir_all(home.join("code/loose/src")).unwrap();
        let projects = Projects::new(home, &[home.join("code")]);
        let scope = |cwd: &str| projects.scope_of(&home.join(cwd));
        assert_eq!(scope("code/widget-fix").as_deref(), Some("widget"));
        assert_eq!(scope("code/group/inner").as_deref(), Some("inner"));
        assert_eq!(scope("code/loose/src").as_deref(), Some("loose"));
    }

    #[test]
    fn the_children_of_a_root_are_projects_without_a_repository() {
        let home = Path::new("/home/u");
        let projects = Projects::new(home, &[home.join("Work")]);
        let scope = |cwd: &str| projects.scope_of(Path::new(cwd));
        assert_eq!(scope("/home/u/Work/Atlas/src").as_deref(), Some("atlas"));
        assert_eq!(
            scope("/home/u/.t3/worktrees/atlas/t3-018adf7b").as_deref(),
            Some("atlas")
        );
        assert_eq!(scope("/home/u/Work"), None);
        assert_eq!(scope("/home/u/other/atlas"), None);
    }

    #[test]
    fn a_folder_name_is_matched_against_the_directories_that_exist() {
        // A name without a dot, so that only the parts under test have one.
        let dir = tempfile::Builder::new().prefix("home").tempdir().unwrap();
        let home = dir.path();
        repo(&home.join("code/atlas"));
        repo(&home.join("code/atlas-view"));
        fs::create_dir_all(home.join("code/atlas-view/crates")).unwrap();
        repo(&home.join(".config/dots"));
        let projects = Projects::new(home, &[]);
        for spelling in [Spelling::Claude, Spelling::Cursor] {
            let scope =
                |cwd: &str| projects.scope_of_folder(&spelling.path(&home.join(cwd)), spelling);
            assert_eq!(
                scope("code/atlas-view/crates").as_deref(),
                Some("atlas-view")
            );
            assert_eq!(scope("code/atlas/view").as_deref(), Some("atlas-view"));
            assert_eq!(scope("code/atlas").as_deref(), Some("atlas"));
            assert_eq!(scope(".config/dots").as_deref(), Some("dots"));
            assert_eq!(scope("code/gone"), None);
        }
        assert_eq!(
            projects.scope_of_folder("tmp-scratch", Spelling::Cursor),
            None
        );
    }
}
