//! Vault confinement: the single place that turns a note path into a location on disk.
//!
//! Note paths reach engraph from untrusted places: MCP and HTTP callers, note
//! frontmatter (`archived_from`), migration previews, and rows already stored in the
//! index. `Path::join` gives no protection against any of them. It drops the vault
//! root when the right-hand side is absolute and keeps `..` segments as they are.
//!
//! Every read, write, move, or delete of a note must therefore get its path from this
//! module instead of calling `vault_path.join(...)` directly. A path is accepted when:
//!
//! - it is relative to the vault and has no `..`, root, or drive prefix component,
//! - it names a `.md` file, the only kind of file engraph indexes,
//! - no symlink along the way leads outside the vault.

use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};

/// A note path that has been checked against the vault root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedNote {
    /// Normalized vault-relative path (`/`-separated, no `.` or empty segments).
    /// Use this as the key when inserting into the store.
    pub rel: String,
    /// Location on disk: `vault_path` joined with `rel`.
    pub path: PathBuf,
}

impl ConfinedNote {
    /// Vault-relative folder of the note, or an empty string at the vault root.
    pub fn folder(&self) -> &str {
        self.rel.rsplit_once('/').map(|(f, _)| f).unwrap_or("")
    }
}

/// Check a vault-relative note path. The note does not have to exist.
pub fn resolve_note(vault_path: &Path, rel: &str) -> Result<ConfinedNote> {
    let rel_norm = normalize_relative(rel)?;
    if !rel_norm.ends_with(".md") {
        bail!("not a markdown note: '{rel}' (only .md files are allowed)");
    }
    let path = vault_path.join(&rel_norm);
    ensure_inside(vault_path, &path)
        .with_context(|| format!("path is outside the vault: '{rel}'"))?;
    Ok(ConfinedNote {
        rel: rel_norm,
        path,
    })
}

/// Check the note `name` inside `folder`. An empty folder means the vault root.
pub fn resolve_in_folder(vault_path: &Path, folder: &str, name: &str) -> Result<ConfinedNote> {
    if folder.is_empty() {
        resolve_note(vault_path, name)
    } else {
        resolve_note(vault_path, &format!("{folder}/{name}"))
    }
}

/// Location on disk of a path that was read back from the store.
///
/// Rows are checked again on every use: a database written by an older version may
/// hold paths that point outside the vault.
pub fn stored_note_path(vault_path: &Path, stored: &str) -> Result<PathBuf> {
    resolve_note(vault_path, stored).map(|n| n.path)
}

/// Whether `folder` is a plain vault-relative folder (lexical check, no disk access).
pub fn is_relative_folder(folder: &str) -> bool {
    folder.is_empty() || normalize_relative(folder).is_ok()
}

/// Reject absolute paths and `..`, and drop `.` and empty segments.
fn normalize_relative(rel: &str) -> Result<String> {
    let mut parts: Vec<&str> = Vec::new();
    for component in Path::new(rel).components() {
        match component {
            Component::Normal(part) => match part.to_str() {
                Some(part) => parts.push(part),
                None => bail!("path is not valid UTF-8: '{rel}'"),
            },
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("path must be relative to the vault and must not contain '..': '{rel}'")
            }
        }
    }
    if parts.is_empty() {
        bail!("path is empty: '{rel}'");
    }
    Ok(parts.join("/"))
}

/// Follow symlinks from the deepest part of `path` that exists and require the result
/// to be inside the vault.
///
/// Going up to the deepest existing entry matters when several directories are about to
/// be created: in `link/new/note.md`, only `link` exists, and it is the symlink.
/// Existence is tested without following links, so a dangling symlink counts as existing
/// and is refused instead of being written through.
fn ensure_inside(vault_path: &Path, path: &Path) -> Result<()> {
    let root = vault_path
        .canonicalize()
        .with_context(|| format!("cannot resolve vault path {}", vault_path.display()))?;

    let mut existing = path;
    loop {
        match existing.symlink_metadata() {
            Ok(_) => break,
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
                existing = existing.parent().context("no existing parent directory")?;
            }
            Err(e) => {
                return Err(e).with_context(|| format!("cannot access {}", existing.display()));
            }
        }
    }

    let real = existing
        .canonicalize()
        .with_context(|| format!("cannot resolve {}", existing.display()))?;
    if !real.starts_with(&root) {
        bail!("{} resolves to {}", existing.display(), real.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vault() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let vault = tmp.path().join("vault");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(vault.join("notes")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(vault.join("notes/a.md"), "a").unwrap();
        std::fs::write(outside.join("secret.md"), "secret").unwrap();
        (tmp, vault, outside)
    }

    #[test]
    fn accepts_existing_and_new_notes() {
        let (_tmp, vault, _) = vault();
        let note = resolve_note(&vault, "notes/a.md").unwrap();
        assert_eq!(note.rel, "notes/a.md");
        assert_eq!(note.path, vault.join("notes/a.md"));
        assert_eq!(note.folder(), "notes");

        // Neither the folders nor the file have to exist yet.
        let note = resolve_note(&vault, "new/deep/folder/b.md").unwrap();
        assert_eq!(note.path, vault.join("new/deep/folder/b.md"));
        assert_eq!(resolve_note(&vault, "root.md").unwrap().folder(), "");
    }

    #[test]
    fn accepts_names_that_only_look_like_traversal() {
        let (_tmp, vault, _) = vault();
        for rel in ["..notes/a.md", "notes/v1..v2.md", "notes/...md", "~/a.md"] {
            assert_eq!(resolve_note(&vault, rel).unwrap().rel, rel);
        }
    }

    #[test]
    fn normalizes_redundant_segments() {
        let (_tmp, vault, _) = vault();
        for rel in ["./notes/a.md", "notes//a.md", "notes/./a.md"] {
            assert_eq!(resolve_note(&vault, rel).unwrap().rel, "notes/a.md");
        }
    }

    #[test]
    fn rejects_absolute_paths_and_parent_segments() {
        let (_tmp, vault, outside) = vault();
        let absolute_outside = outside.join("secret.md");
        let absolute_inside = vault.join("notes/a.md");
        for rel in [
            absolute_outside.to_str().unwrap(),
            absolute_inside.to_str().unwrap(),
            "../outside/secret.md",
            "notes/../../outside/secret.md",
            "notes/../notes/a.md",
            "..",
            ".",
            "",
        ] {
            assert!(resolve_note(&vault, rel).is_err(), "accepted {rel:?}");
        }
    }

    #[test]
    fn rejects_files_that_are_not_notes() {
        let (_tmp, vault, _) = vault();
        for rel in ["notes/a.txt", ".obsidian/plugins/x/main.js", ".git/config"] {
            assert!(resolve_note(&vault, rel).is_err(), "accepted {rel:?}");
        }
    }

    #[test]
    fn folder_variant_covers_root_and_escapes() {
        let (_tmp, vault, outside) = vault();
        // An empty folder is the vault root, not the filesystem root.
        assert_eq!(resolve_in_folder(&vault, "", "a.md").unwrap().rel, "a.md");
        assert_eq!(resolve_in_folder(&vault, ".", "a.md").unwrap().rel, "a.md");
        assert_eq!(
            resolve_in_folder(&vault, "x/y/", "a.md").unwrap().rel,
            "x/y/a.md"
        );
        for folder in ["..", "../outside", "/", outside.to_str().unwrap()] {
            assert!(resolve_in_folder(&vault, folder, "a.md").is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_that_leave_the_vault() {
        use std::os::unix::fs::symlink;
        let (_tmp, vault, outside) = vault();
        symlink(&outside, vault.join("linkdir")).unwrap();
        symlink(outside.join("secret.md"), vault.join("link.md")).unwrap();
        symlink(outside.join("missing.md"), vault.join("dangling.md")).unwrap();

        for rel in [
            "link.md",
            "dangling.md",
            "linkdir/secret.md",
            "linkdir/new.md",
            // The direct parent does not exist, but an ancestor leads outside.
            "linkdir/new/deeper/note.md",
        ] {
            assert!(resolve_note(&vault, rel).is_err(), "accepted {rel:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn accepts_symlinks_that_stay_in_the_vault() {
        use std::os::unix::fs::symlink;
        let (tmp, vault, _) = vault();
        symlink(vault.join("notes"), vault.join("alias")).unwrap();
        assert!(resolve_note(&vault, "alias/a.md").is_ok());
        assert!(resolve_note(&vault, "alias/new/b.md").is_ok());

        // The vault itself may be reached through a symlink.
        let via_link = tmp.path().join("vault-link");
        symlink(&vault, &via_link).unwrap();
        let note = resolve_note(&via_link, "notes/a.md").unwrap();
        assert_eq!(note.path, via_link.join("notes/a.md"));
    }
}
