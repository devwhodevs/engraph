//! Regression tests for vault confinement: no operation may read, write, move, or
//! delete a file outside the vault, whether the path comes from a caller, from note
//! frontmatter, or from a row that is already in the store.
//!
//! The MCP and HTTP entry points are covered next to their handlers, in `serve.rs` and
//! `http.rs`. The path check itself is covered in `confine.rs`.

use std::path::{Path, PathBuf};

use crate::config::Config;
use crate::context::{self, ContextParams};
use crate::llm::MockLlm;
use crate::migrate::{
    Category, Classification, FileClassification, MigrationPreview, apply_preview,
    generate_preview, undo_last,
};
use crate::store::Store;
use crate::writer::{self, *};

const SECRET: &str = "---\naliases:\n  - topsecretalias\n---\n# Secret\n\nprivate data\n";

struct Fixture {
    _tmp: tempfile::TempDir,
    vault: PathBuf,
    outside: PathBuf,
    store: Store,
    embedder: MockLlm,
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        // Canonical, as `engraph index` stores it (macOS temp dirs are symlinked).
        let base = tmp.path().canonicalize().unwrap();
        let vault = base.join("vault");
        let outside = base.join("outside");
        std::fs::create_dir_all(&vault).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.md"), SECRET).unwrap();
        Self {
            _tmp: tmp,
            vault,
            outside,
            store: Store::open_memory().unwrap(),
            embedder: MockLlm::new(256),
        }
    }

    /// Write a file into the vault and add a row for it.
    fn add_note(&self, rel: &str, content: &str) {
        let path = self.vault.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();
        self.add_row(rel, &path);
    }

    /// Add only a row, the way a database poisoned by an older version would have it.
    fn add_row(&self, stored: &str, real: &Path) -> i64 {
        let mtime = std::fs::metadata(real)
            .unwrap()
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        let docid = crate::docid::generate_docid(stored);
        self.store
            .insert_file(stored, "hash", mtime, &[], &docid, None, None)
            .unwrap()
    }

    /// Both ways to spell the outside note: absolute, and relative with `..`.
    fn outside_spellings(&self) -> [String; 2] {
        [
            self.outside.join("secret.md").to_str().unwrap().to_string(),
            "../outside/secret.md".to_string(),
        ]
    }

    /// The outside directory holds exactly the original file and nothing else.
    fn assert_outside_untouched(&self) {
        let names: Vec<_> = std::fs::read_dir(&self.outside)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, ["secret.md"]);
        let content = std::fs::read_to_string(self.outside.join("secret.md")).unwrap();
        assert_eq!(content, SECRET);
    }

    fn create(&mut self, folder: Option<&str>, content: &str) -> anyhow::Result<WriteResult> {
        create_note(
            CreateNoteInput {
                content: content.into(),
                filename: Some("new".into()),
                type_hint: None,
                tags: vec![],
                folder: folder.map(Into::into),
                created_by: "test".into(),
                auto_link: None,
            },
            &self.store,
            &mut self.embedder,
            &self.vault,
            None,
        )
    }

    fn params(&self) -> ContextParams<'_> {
        ContextParams {
            store: &self.store,
            vault_path: &self.vault,
            profile: None,
        }
    }
}

// ── Caller-supplied folders ─────────────────────────────────────

#[test]
fn create_refuses_folders_outside_the_vault() {
    let mut f = Fixture::new();
    let absolute = f.outside.to_str().unwrap().to_string();
    for folder in ["../outside", "../outside/new", "a/../../outside", &absolute] {
        assert!(f.create(Some(folder), "body").is_err(), "{folder}");
    }
    assert!(f.store.get_all_files().unwrap().is_empty());
    f.assert_outside_untouched();
}

#[test]
fn create_still_makes_new_subfolders() {
    let mut f = Fixture::new();
    let result = f.create(Some("a/b/c/"), "body").unwrap();
    assert_eq!(result.path, "a/b/c/new.md");
    assert_eq!(result.folder, "a/b/c");
    assert!(f.vault.join("a/b/c/new.md").exists());
    assert!(f.store.get_file("a/b/c/new.md").unwrap().is_some());
}

#[test]
fn create_with_empty_folder_uses_the_vault_root() {
    // Used to resolve to "/new.md", at the root of the filesystem.
    let mut f = Fixture::new();
    let result = f.create(Some(""), "body").unwrap();
    assert_eq!(result.path, "new.md");
    assert!(f.vault.join("new.md").exists());
}

#[test]
fn create_ignores_centroids_outside_the_vault() {
    let mut f = Fixture::new();
    // Same vector as the note, so the poisoned folder would be the best match.
    let vector = f.embedder.hash_to_vector("body");
    f.store
        .upsert_folder_centroid("../outside", &vector, 1)
        .unwrap();
    let result = f.create(None, "body").unwrap();
    assert_eq!(result.path, "00-Inbox/new.md");
    f.assert_outside_untouched();
}

#[test]
fn move_refuses_folders_outside_the_vault() {
    let f = Fixture::new();
    f.add_note("note.md", "# Note\n");
    let absolute = f.outside.to_str().unwrap().to_string();
    for folder in ["../outside", "a/../../outside", &absolute] {
        assert!(
            move_note("note.md", folder, &f.store, &f.vault).is_err(),
            "{folder}"
        );
    }
    assert!(f.vault.join("note.md").exists());
    assert!(f.store.get_file("note.md").unwrap().is_some());
    f.assert_outside_untouched();

    let moved = move_note("note.md", "x/y", &f.store, &f.vault).unwrap();
    assert_eq!(moved.path, "x/y/note.md");
    assert!(f.vault.join("x/y/note.md").exists());
}

// ── Unarchive ───────────────────────────────────────────────────

#[test]
fn unarchive_refuses_a_file_outside_the_vault() {
    let mut f = Fixture::new();
    let planted = "---\narchived: true\narchived_from: restored.md\n---\n\nbody\n";
    std::fs::write(f.outside.join("planted.md"), planted).unwrap();
    let absolute = f.outside.join("planted.md").to_str().unwrap().to_string();
    for file in ["../outside/planted.md", &absolute] {
        assert!(unarchive_note(file, &f.store, &mut f.embedder, &f.vault).is_err());
    }
    assert!(f.outside.join("planted.md").exists());
    assert!(!f.vault.join("restored.md").exists());
}

#[test]
fn unarchive_refuses_archived_from_outside_the_vault() {
    let mut f = Fixture::new();
    let absolute = f.outside.join("new.md").to_str().unwrap().to_string();
    for target in [
        "../outside/new.md",
        &absolute,
        ".obsidian/plugins/x/main.js",
    ] {
        let note = format!("---\narchived: true\narchived_from: {target}\n---\n\nbody\n");
        f.add_note("04-Archive/note.md", &note);
        let result = unarchive_note("04-Archive/note.md", &f.store, &mut f.embedder, &f.vault);
        assert!(result.is_err(), "{target}");
        assert!(f.vault.join("04-Archive/note.md").exists());
        assert!(!f.vault.join(".obsidian").exists());
    }
    f.assert_outside_untouched();
}

#[test]
fn archive_and_unarchive_still_round_trip() {
    let mut f = Fixture::new();
    f.add_note("a/b/note.md", "# Note\n\nbody\n");
    let archived = archive_note("a/b/note.md", &f.store, &f.vault, None).unwrap();
    assert_eq!(archived.path, "04-Archive/a/b/note.md");
    let restored = unarchive_note(&archived.path, &f.store, &mut f.embedder, &f.vault).unwrap();
    assert_eq!(restored.path, "a/b/note.md");
    assert!(f.vault.join("a/b/note.md").exists());
    assert!(!f.vault.join("04-Archive/a/b/note.md").exists());
}

// ── Rows already in the store ───────────────────────────────────

/// Every operation that takes a stored path, run against a row that points outside.
#[test]
fn stored_paths_outside_the_vault_are_refused() {
    type Op = fn(&mut Fixture, &str) -> bool;
    let ops: [(&str, Op); 11] = [
        ("read", |f, p| {
            context::context_read(&f.params(), p).is_ok_and(|n| n.content.contains("private data"))
        }),
        ("read_section", |f, p| {
            context::read_section(&f.store, &f.vault, p, "Secret").is_ok()
        }),
        ("append", |f, p| {
            let input = AppendInput {
                file: p.into(),
                content: "x".into(),
                modified_by: "test".into(),
            };
            append_to_note(input, &f.store, &mut f.embedder, &f.vault).is_ok()
        }),
        ("update_metadata", |f, p| {
            let input = UpdateMetadataInput {
                file: p.into(),
                tags: Some(vec!["x".into()]),
                aliases: None,
                modified_by: "test".into(),
            };
            update_metadata(input, &f.store, &f.vault).is_ok()
        }),
        ("edit", |f, p| {
            let input = EditInput {
                file: p.into(),
                heading: "Secret".into(),
                content: "x".into(),
                mode: EditMode::Replace,
                modified_by: "test".into(),
            };
            edit_note(&f.store, &f.vault, &input, None).is_ok()
        }),
        ("rewrite", |f, p| {
            let input = RewriteInput {
                file: p.into(),
                content: "overwritten".into(),
                preserve_frontmatter: false,
                modified_by: "test".into(),
            };
            rewrite_note(&f.store, &f.vault, &input).is_ok()
        }),
        ("edit_frontmatter", |f, p| {
            let input = EditFrontmatterInput {
                file: p.into(),
                operations: vec![FrontmatterOp::AddTag("x".into())],
                modified_by: "test".into(),
            };
            writer::edit_frontmatter(&f.store, &f.vault, &input).is_ok()
        }),
        ("move", |f, p| {
            move_note(p, "inside", &f.store, &f.vault).is_ok()
        }),
        ("archive", |f, p| {
            archive_note(p, &f.store, &f.vault, None).is_ok()
        }),
        ("delete soft", |f, p| {
            delete_note(&f.store, &f.vault, p, DeleteMode::Soft, "04-Archive").is_ok()
        }),
        ("delete hard", |f, p| {
            delete_note(&f.store, &f.vault, p, DeleteMode::Hard, "04-Archive").is_ok()
        }),
    ];
    let mut leaks = Vec::new();
    for (name, op) in ops {
        for spelling in 0..2 {
            let mut f = Fixture::new();
            let stored = f.outside_spellings()[spelling].clone();
            f.add_row(&stored, &f.outside.join("secret.md"));
            if op(&mut f, &stored) {
                leaks.push(format!("{name}: {stored}"));
            } else {
                f.assert_outside_untouched();
            }
        }
    }
    assert!(leaks.is_empty(), "escaped the vault:\n{}", leaks.join("\n"));
}

#[test]
fn stored_paths_that_are_not_notes_are_refused() {
    let f = Fixture::new();
    f.add_note(".obsidian/plugins/x/main.js", "original");
    let input = RewriteInput {
        file: ".obsidian/plugins/x/main.js".into(),
        content: "overwritten".into(),
        preserve_frontmatter: false,
        modified_by: "test".into(),
    };
    assert!(rewrite_note(&f.store, &f.vault, &input).is_err());
    let content = std::fs::read_to_string(f.vault.join(".obsidian/plugins/x/main.js")).unwrap();
    assert_eq!(content, "original");
}

#[test]
fn context_bundles_do_not_read_outside_the_vault() {
    let f = Fixture::new();
    f.add_note("projects/app.md", "# App\n");
    let app = f.store.get_file("projects/app.md").unwrap().unwrap().id;
    std::fs::write(f.outside.join("secret.md"), "- [ ] private data\n").unwrap();
    let mut results = Vec::new();
    for stored in f.outside_spellings() {
        let id = f.add_row(&stored, &f.outside.join("secret.md"));
        f.store.insert_edge(id, app, "wikilink").unwrap();
        f.store.insert_edge(id, app, "mention").unwrap();
        results.push(crate::search::InternalSearchResult {
            file_id: id,
            file_path: stored,
            docid: None,
            score: 1.0,
            confidence: 1.0,
            heading: None,
            snippet: String::new(),
        });
    }

    let project = context::context_project(&f.params(), "app").unwrap();
    assert!(project.active_tasks.is_empty());
    // `private` is only in the outside file, so a snippet with it was read from disk.
    let who = context::context_who(&f.params(), "app").unwrap();
    assert!(who.mentioned_in.iter().all(|m| m.snippet.is_empty()));
    let topic = context::context_topic_from_results(&f.params(), "t", &results, 0).unwrap();
    assert!(
        topic
            .sections
            .iter()
            .all(|s| !s.content.contains("private"))
    );
}

#[test]
fn link_discovery_does_not_read_outside_the_vault() {
    let f = Fixture::new();
    for stored in f.outside_spellings() {
        f.add_row(&stored, &f.outside.join("secret.md"));
    }
    let index = crate::links::build_name_index(&f.store, &f.vault).unwrap();
    assert!(index.iter().all(|e| e.name != "topsecretalias"));
}

#[test]
fn integrity_check_drops_rows_outside_the_vault() {
    let f = Fixture::new();
    f.add_note("note.md", "# Note\n");
    f.add_note("sub/note2.md", "# Note\n");
    for stored in f.outside_spellings() {
        f.add_row(&stored, &f.outside.join("secret.md"));
    }

    assert_eq!(verify_index_integrity(&f.store, &f.vault).unwrap(), 2);
    let mut left: Vec<_> = f.store.get_all_files().unwrap();
    left.sort_by(|a, b| a.path.cmp(&b.path));
    let left: Vec<_> = left.iter().map(|r| r.path.as_str()).collect();
    assert_eq!(left, ["note.md", "sub/note2.md"]);
    f.assert_outside_untouched();
}

// ── Migration ───────────────────────────────────────────────────

fn preview(from: &str, to: &str) -> MigrationPreview {
    MigrationPreview {
        migration_id: "m1".into(),
        files: vec![FileClassification {
            path: from.into(),
            classification: Classification {
                category: Category::Project,
                confidence: 0.9,
                signal: "test".into(),
                suggested_path: Some(to.into()),
            },
        }],
        uncertain: vec![],
        skipped: 0,
    }
}

#[test]
fn migrate_apply_refuses_targets_outside_the_vault() {
    let f = Fixture::new();
    f.add_note("note.md", "# Note\n");
    let absolute = f.outside.join("note.md").to_str().unwrap().to_string();
    for target in ["../outside/note.md", &absolute] {
        let result = apply_preview(&preview("note.md", target), &f.store, &f.vault).unwrap();
        assert_eq!(result.moved, 0, "{target}");
        assert_eq!(result.errors.len(), 1);
    }
    assert!(f.vault.join("note.md").exists());
    f.assert_outside_untouched();
}

#[test]
fn migrate_undo_refuses_logged_paths_outside_the_vault() {
    let f = Fixture::new();
    f.add_note("01-Projects/note.md", "# Note\n");
    f.store
        .log_migration(
            "m1",
            "../outside/note.md",
            "01-Projects/note.md",
            "Project",
            0.9,
        )
        .unwrap();
    let result = undo_last(&f.store, &f.vault).unwrap();
    assert_eq!(result.restored, 0);
    assert!(f.vault.join("01-Projects/note.md").exists());
    f.assert_outside_untouched();
}

#[test]
fn migrate_undo_restores_the_original_root_path() {
    // Undo used to store "./note.md", which the next index run treated as a new file.
    let f = Fixture::new();
    f.add_note("note.md", "# Note\n");
    let apply = preview("note.md", "01-Projects/note.md");
    assert_eq!(apply_preview(&apply, &f.store, &f.vault).unwrap().moved, 1);
    assert_eq!(undo_last(&f.store, &f.vault).unwrap().restored, 1);
    assert!(f.store.get_file("note.md").unwrap().is_some());
}

#[test]
fn migrate_preview_does_not_read_outside_the_vault() {
    let f = Fixture::new();
    std::fs::write(f.outside.join("secret.md"), "- [ ] private data\n").unwrap();
    for stored in f.outside_spellings() {
        f.add_row(&stored, &f.outside.join("secret.md"));
    }
    let preview = generate_preview(&f.store, &f.vault, None).unwrap();
    assert!(preview.files.is_empty() && preview.uncertain.is_empty());
    assert_eq!(preview.skipped, 2);
}

// ── Indexer and watcher ─────────────────────────────────────────

#[test]
fn index_file_refuses_to_store_paths_outside_the_vault() {
    let mut f = Fixture::new();
    for rel in f.outside_spellings() {
        let result = crate::indexer::index_file(
            &rel,
            SECRET,
            "hash",
            &f.store,
            &mut f.embedder,
            &f.vault,
            &Config::default(),
        );
        assert!(result.is_err(), "{rel}");
    }
    assert!(f.store.get_all_files().unwrap().is_empty());
}

#[cfg(unix)]
mod symlinks {
    use super::*;
    use crate::watcher::{WatchEvent, run_consumer};
    use std::os::unix::fs::symlink;
    use std::sync::Arc;
    use tokio::sync::Mutex;

    #[test]
    fn writes_through_a_symlinked_folder_are_refused() {
        let mut f = Fixture::new();
        symlink(&f.outside, f.vault.join("link")).unwrap();
        f.add_note("note.md", "# Note\n");
        for folder in ["link", "link/new/deeper"] {
            assert!(f.create(Some(folder), "body").is_err(), "{folder}");
            assert!(move_note("note.md", folder, &f.store, &f.vault).is_err());
        }
        assert!(f.vault.join("note.md").exists());
        f.assert_outside_untouched();
    }

    #[test]
    fn temp_files_are_not_written_through_symlinks() {
        let mut f = Fixture::new();
        f.add_note("note.md", "# Note\n");
        std::fs::create_dir_all(f.vault.join("x")).unwrap();
        for link in ["note.md.tmp", "x/new.md.tmp"] {
            symlink(f.outside.join("secret.md"), f.vault.join(link)).unwrap();
        }
        let input = RewriteInput {
            file: "note.md".into(),
            content: "new body".into(),
            preserve_frontmatter: false,
            modified_by: "test".into(),
        };
        rewrite_note(&f.store, &f.vault, &input).unwrap();
        f.create(Some("x"), "body").unwrap();
        f.assert_outside_untouched();
        let note = std::fs::read_to_string(f.vault.join("note.md")).unwrap();
        assert_eq!(note, "new body");
    }

    #[test]
    fn walk_skips_symlinks_that_leave_the_vault() {
        let f = Fixture::new();
        f.add_note("note.md", "# Note\n");
        symlink(f.outside.join("secret.md"), f.vault.join("leak.md")).unwrap();
        symlink(f.vault.join("note.md"), f.vault.join("alias.md")).unwrap();
        let files = crate::indexer::walk_vault(&f.vault, &[], true).unwrap();
        assert_eq!(files, [f.vault.join("alias.md"), f.vault.join("note.md")]);
    }

    /// Run one batch of events through the watcher and return the stored paths.
    async fn watch(f: Fixture, events: Vec<WatchEvent>) -> (Fixture, Vec<String>) {
        let store = Arc::new(Mutex::new(f.store));
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        tx.send(events).await.unwrap();
        drop(tx);
        run_consumer(
            rx,
            store.clone(),
            Arc::new(Mutex::new(Box::new(MockLlm::new(256)) as _)),
            Arc::new(f.vault.clone()),
            Arc::new(None),
            Config::default(),
            Default::default(),
        )
        .await;
        let store = Arc::into_inner(store).unwrap().into_inner();
        let paths = store
            .get_all_files()
            .unwrap()
            .into_iter()
            .map(|r| r.path)
            .collect();
        (Fixture { store, ..f }, paths)
    }

    #[tokio::test]
    async fn watcher_ignores_changes_behind_a_symlink() {
        let f = Fixture::new();
        symlink(&f.outside, f.vault.join("link")).unwrap();
        std::fs::write(f.vault.join("note.md"), "# Note\n").unwrap();
        let events = vec![
            WatchEvent::Changed(f.vault.join("link/secret.md")),
            WatchEvent::Changed(f.vault.join("note.md")),
        ];
        let (_f, paths) = watch(f, events).await;
        assert_eq!(paths, ["note.md"]);
    }

    #[tokio::test]
    async fn watcher_does_not_edit_a_note_moved_behind_a_symlink() {
        let f = Fixture::new();
        // The watcher strips this field from notes that were moved by hand.
        let moved = "---\nsuggested_folder: x\ncreated_by: claude-code\n---\n\nbody\n";
        std::fs::write(f.outside.join("secret.md"), moved).unwrap();
        symlink(&f.outside, f.vault.join("link")).unwrap();
        f.add_row("secret.md", &f.outside.join("secret.md"));
        let events = vec![WatchEvent::Moved {
            from: f.vault.join("secret.md"),
            to: f.vault.join("link/secret.md"),
        }];
        let (f, paths) = watch(f, events).await;
        assert!(paths.is_empty());
        let content = std::fs::read_to_string(f.outside.join("secret.md")).unwrap();
        assert_eq!(content, moved);
    }
}
