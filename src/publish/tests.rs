use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::thread;

use super::{
    PublishError, Staging, create_fresh_private_dir, create_private_file, is_fresh_dir_candidate,
    numbered, rename_no_replace,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("scand-publish-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mode(path: &Path) -> u32 {
    fs::metadata(path).unwrap().permissions().mode() & 0o777
}

fn staged(dir: &Scratch, dest: &str, content: &str) -> Staging {
    let mut s = Staging::create_beside(&dir.path(dest)).unwrap();
    s.file().write_all(content.as_bytes()).unwrap();
    s
}

#[test]
fn a_staging_file_is_new_hidden_owner_only_and_beside_the_destination() {
    let dir = Scratch::new("staging");
    let dest = dir.path("out.pdf");
    let a = Staging::create_beside(&dest).unwrap();
    let b = Staging::create_beside(&dest).unwrap();
    assert_ne!(a.path(), b.path(), "two runs never share a staging file");
    for s in [&a, &b] {
        assert_eq!(s.path().parent(), dest.parent());
        let name = s.path().file_name().unwrap().to_string_lossy();
        assert!(name.starts_with('.') && name.ends_with(".part"), "{name}");
        assert_eq!(mode(s.path()), 0o600);
    }
    assert_eq!(dir.names().len(), 2);
}

#[test]
fn dropping_an_unpublished_staging_file_removes_only_that_file() {
    let dir = Scratch::new("drop");
    fs::write(dir.path("other.part"), "x").unwrap();
    let s = staged(&dir, "out.pdf", "data");
    let path = s.path().to_path_buf();
    assert!(path.exists());
    drop(s);
    assert!(!path.exists());
    assert_eq!(dir.names(), ["other.part"]);
}

#[test]
fn publishing_makes_the_whole_file_appear_and_keeps_it_owner_only() {
    let dir = Scratch::new("publish");
    let dest = dir.path("out.pdf");
    staged(&dir, "out.pdf", "complete").publish(&dest).unwrap();
    assert_eq!(fs::read_to_string(&dest).unwrap(), "complete");
    assert_eq!(mode(&dest), 0o600);
    assert_eq!(dir.names(), ["out.pdf"]);
}

#[test]
fn publishing_onto_an_existing_file_fails_and_changes_nothing() {
    let dir = Scratch::new("exists");
    let dest = dir.path("out.pdf");
    fs::write(&dest, "earlier").unwrap();
    let result = staged(&dir, "out.pdf", "new").publish(&dest);
    match result {
        Err(PublishError::Exists(path)) => assert_eq!(path, dest),
        other => panic!("expected Exists, got {other:?}"),
    }
    assert_eq!(fs::read_to_string(&dest).unwrap(), "earlier");
    assert_eq!(dir.names(), ["out.pdf"], "the staging file is gone");
}

#[test]
fn a_dangling_symlink_at_the_destination_counts_as_existing() {
    let dir = Scratch::new("dangling");
    let dest = dir.path("out.pdf");
    symlink(dir.path("nowhere"), &dest).unwrap();
    let result = staged(&dir, "out.pdf", "new").publish(&dest);
    assert!(matches!(result, Err(PublishError::Exists(_))), "{result:?}");
    assert!(!dir.path("nowhere").exists());
}

#[test]
fn the_error_says_already_exists() {
    let error = PublishError::Exists(PathBuf::from("/x/out.pdf"));
    assert_eq!(error.to_string(), "/x/out.pdf: already exists");
}

#[test]
fn rename_no_replace_moves_when_free_and_refuses_when_taken() {
    let dir = Scratch::new("rename");
    fs::write(dir.path("a"), "a").unwrap();
    fs::write(dir.path("b"), "b").unwrap();
    let error = rename_no_replace(&dir.path("a"), &dir.path("b")).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read_to_string(dir.path("a")).unwrap(), "a");
    assert_eq!(fs::read_to_string(dir.path("b")).unwrap(), "b");
    rename_no_replace(&dir.path("a"), &dir.path("c")).unwrap();
    assert_eq!(fs::read_to_string(dir.path("c")).unwrap(), "a");
    assert!(!dir.path("a").exists());
}

#[test]
fn numbered_names_go_before_the_extension() {
    assert_eq!(
        numbered(Path::new("/d/scan.pdf"), 2),
        Path::new("/d/scan (2).pdf")
    );
    assert_eq!(
        numbered(Path::new("scan.pdf"), 3),
        Path::new("scan (3).pdf")
    );
    assert_eq!(numbered(Path::new("scan"), 2), Path::new("scan (2)"));
    assert_eq!(
        numbered(Path::new("a.b.pdf"), 10),
        Path::new("a.b (10).pdf")
    );
}

#[test]
fn a_numbered_publish_takes_the_next_free_name() {
    let dir = Scratch::new("numbered");
    let dest = dir.path("scan.pdf");
    let first = staged(&dir, "scan.pdf", "one")
        .publish_numbered(&dest)
        .unwrap();
    let second = staged(&dir, "scan.pdf", "two")
        .publish_numbered(&dest)
        .unwrap();
    let third = staged(&dir, "scan.pdf", "three")
        .publish_numbered(&dest)
        .unwrap();
    assert_eq!(first, dest);
    assert_eq!(second, dir.path("scan (2).pdf"));
    assert_eq!(third, dir.path("scan (3).pdf"));
    assert_eq!(fs::read_to_string(&first).unwrap(), "one");
    assert_eq!(fs::read_to_string(&second).unwrap(), "two");
    assert_eq!(fs::read_to_string(&third).unwrap(), "three");
    assert_eq!(dir.names(), ["scan (2).pdf", "scan (3).pdf", "scan.pdf"]);
}

#[test]
fn racing_numbered_publishes_never_replace_each_other() {
    let dir = Scratch::new("race");
    let dest = dir.path("scan.pdf");
    let taken: Vec<PathBuf> = thread::scope(|scope| {
        let handles: Vec<_> = (0..16)
            .map(|i| {
                let dest = dest.clone();
                let dir = &dir;
                scope.spawn(move || {
                    staged(dir, "scan.pdf", &format!("content {i}"))
                        .publish_numbered(&dest)
                        .unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let distinct: HashSet<&PathBuf> = taken.iter().collect();
    assert_eq!(distinct.len(), 16, "every run got its own name: {taken:?}");
    let contents: HashSet<String> = taken
        .iter()
        .map(|p| fs::read_to_string(p).unwrap())
        .collect();
    assert_eq!(contents.len(), 16, "no file holds another run's content");
    assert_eq!(dir.names().len(), 16, "no staging file is left");
}

#[test]
fn a_private_file_is_created_exclusively_with_mode_0600() {
    let dir = Scratch::new("private");
    let path = dir.path("f.txt");
    drop(create_private_file(&path).unwrap());
    assert_eq!(mode(&path), 0o600);
    assert_eq!(
        create_private_file(&path).unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    symlink(dir.path("target"), dir.path("link")).unwrap();
    assert_eq!(
        create_private_file(&dir.path("link")).unwrap_err().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert!(!dir.path("target").exists(), "the symlink was not followed");
}

#[test]
fn a_fresh_private_dir_is_new_or_empty_and_owner_only() {
    let dir = Scratch::new("fresh");
    let new = dir.path("new");
    assert!(is_fresh_dir_candidate(&new));
    create_fresh_private_dir(&new).unwrap();
    assert_eq!(mode(&new), 0o700);

    // An empty directory is taken over, whatever its mode was.
    let empty = dir.path("empty");
    fs::create_dir(&empty).unwrap();
    fs::set_permissions(&empty, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(is_fresh_dir_candidate(&empty));
    create_fresh_private_dir(&empty).unwrap();
    assert_eq!(mode(&empty), 0o700);

    // Anything with content, a file, or a symlink is refused.
    fs::write(new.join("stale.txt"), "x").unwrap();
    assert!(!is_fresh_dir_candidate(&new));
    assert!(create_fresh_private_dir(&new).is_err());
    fs::write(dir.path("file"), "x").unwrap();
    assert!(create_fresh_private_dir(&dir.path("file")).is_err());
    symlink(&empty, dir.path("link")).unwrap();
    assert!(!is_fresh_dir_candidate(&dir.path("link")));
    assert!(create_fresh_private_dir(&dir.path("link")).is_err());
}
