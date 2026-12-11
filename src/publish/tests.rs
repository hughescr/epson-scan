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
        numbered(Path::new("/d/scan.pdf"), 1),
        Path::new("/d/scan-1.pdf")
    );
    assert_eq!(numbered(Path::new("scan.pdf"), 3), Path::new("scan-3.pdf"));
    assert_eq!(numbered(Path::new("scan"), 2), Path::new("scan-2"));
    assert_eq!(numbered(Path::new("a.b.pdf"), 10), Path::new("a.b-10.pdf"));
    // After a whole name, an incomplete suffix included.
    assert_eq!(
        numbered(Path::new("2026-12-06 Scan (incomplete).pdf"), 1),
        Path::new("2026-12-06 Scan (incomplete)-1.pdf")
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
    assert_eq!(second, dir.path("scan-1.pdf"));
    assert_eq!(third, dir.path("scan-2.pdf"));
    assert_eq!(fs::read_to_string(&first).unwrap(), "one");
    assert_eq!(fs::read_to_string(&second).unwrap(), "two");
    assert_eq!(fs::read_to_string(&third).unwrap(), "three");
    assert_eq!(dir.names(), ["scan-1.pdf", "scan-2.pdf", "scan.pdf"]);
}

#[test]
fn an_existing_dash_one_is_skipped_and_nothing_is_replaced() {
    let dir = Scratch::new("dashone");
    let dest = dir.path("scan.pdf");
    // The name and its `-1` are taken, `-2` is free: the new file is `-2`,
    // and neither existing file changes.
    fs::write(&dest, "zero").unwrap();
    fs::write(dir.path("scan-1.pdf"), "one").unwrap();
    let taken = staged(&dir, "scan.pdf", "new")
        .publish_numbered(&dest)
        .unwrap();
    assert_eq!(taken, dir.path("scan-2.pdf"));
    assert_eq!(fs::read_to_string(&dest).unwrap(), "zero");
    assert_eq!(fs::read_to_string(dir.path("scan-1.pdf")).unwrap(), "one");
    assert_eq!(fs::read_to_string(&taken).unwrap(), "new");
}

#[test]
fn a_gap_in_the_numbers_is_not_filled_before_the_lowest_free_one() {
    // `-1` is free although `-2` is taken: the lowest free number is used.
    let dir = Scratch::new("gap");
    let dest = dir.path("scan.pdf");
    fs::write(&dest, "zero").unwrap();
    fs::write(dir.path("scan-2.pdf"), "two").unwrap();
    let taken = staged(&dir, "scan.pdf", "new")
        .publish_numbered(&dest)
        .unwrap();
    assert_eq!(taken, dir.path("scan-1.pdf"));
}

#[test]
fn an_incomplete_name_is_numbered_after_the_suffix() {
    let dir = Scratch::new("incomplete");
    let dest = dir.path("2026-12-06 Scan (incomplete).pdf");
    fs::write(&dest, "zero").unwrap();
    let taken = staged(&dir, "x.pdf", "new")
        .publish_numbered(&dest)
        .unwrap();
    assert_eq!(taken, dir.path("2026-12-06 Scan (incomplete)-1.pdf"));
}

#[test]
fn a_dangling_symlink_counts_as_taken_and_is_not_followed() {
    let dir = Scratch::new("dangling-numbered");
    let dest = dir.path("scan.pdf");
    std::os::unix::fs::symlink(dir.path("nowhere"), &dest).unwrap();
    let taken = staged(&dir, "scan.pdf", "new")
        .publish_numbered(&dest)
        .unwrap();
    assert_eq!(taken, dir.path("scan-1.pdf"));
    assert!(!dir.path("nowhere").exists());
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

// ---- exactly-once publication (secfix item 5) and durability (item 6) -----------------------------

#[test]
fn in_the_hard_link_fallback_a_successful_link_is_publication_even_if_the_old_name_stays() {
    let dir = Scratch::new("linkfallback");
    let locked = dir.path("locked");
    fs::create_dir(&locked).unwrap();
    let from = locked.join("staged.part");
    fs::write(&from, "pdf").unwrap();
    // The old name cannot be removed: its directory is read-only.
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o500)).unwrap();
    let to = dir.path("out.pdf");
    let result = super::rename_no_replace_with(&from, &to, |_, _| {
        Err(std::io::Error::from_raw_os_error(
            rustix::io::Errno::NOTSUP.raw_os_error(),
        ))
    });
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(result.is_ok(), "the link published the file: {result:?}");
    assert_eq!(fs::read_to_string(&to).unwrap(), "pdf");
}

#[test]
fn the_staged_digest_is_the_sha256_and_length_of_what_was_written() {
    let dir = Scratch::new("digest");
    let mut s = staged(&dir, "out.pdf", "hello, scanner");
    let (sha, len) = s.digest().unwrap();
    assert_eq!(len, 14);
    let want = ring::digest::digest(&ring::digest::SHA256, b"hello, scanner");
    assert_eq!(&sha[..], want.as_ref());
    // Writing goes on at the end after a digest.
    s.file().write_all(b"!").unwrap();
    assert_eq!(s.digest().unwrap().1, 15);
}

#[test]
fn the_intent_is_recorded_for_the_free_name_just_before_the_rename() {
    let dir = Scratch::new("intent");
    fs::write(dir.path("out.pdf"), "taken").unwrap();
    let s = staged(&dir, "out.pdf", "new");
    let mut seen = Vec::new();
    let path = s
        .publish_numbered_with(&dir.path("out.pdf"), &mut |candidate| {
            // Called before the rename: the name is still free.
            assert!(!candidate.exists());
            seen.push(candidate.to_path_buf());
            Ok(())
        })
        .unwrap();
    assert_eq!(path, dir.path("out-1.pdf"));
    assert_eq!(seen, [dir.path("out-1.pdf")], "a taken name is skipped");
    assert_eq!(fs::read_to_string(&path).unwrap(), "new");
}

#[test]
fn a_publish_with_candidates_takes_the_first_free_one_of_its_own_names() {
    let dir = Scratch::new("candidates");
    fs::write(dir.path("Long Sender - Title.pdf"), "taken").unwrap();
    fs::write(dir.path("Title-1.pdf"), "taken").unwrap();
    let s = staged(&dir, "Long Sender - Title.pdf", "new");
    let mut asked = Vec::new();
    let path = s
        .publish_candidates_with(
            &mut |n| {
                asked.push(n);
                if n == 0 {
                    dir.path("Long Sender - Title.pdf")
                } else {
                    // A name that gives up words to make room for its number.
                    dir.path(&format!("Title-{n}.pdf"))
                }
            },
            &mut |_| Ok(()),
        )
        .unwrap();
    assert_eq!(path, dir.path("Title-2.pdf"));
    assert_eq!(asked, [0, 1, 2]);
    assert_eq!(fs::read_to_string(&path).unwrap(), "new");
    assert_eq!(
        fs::read_to_string(dir.path("Long Sender - Title.pdf")).unwrap(),
        "taken"
    );
}

#[test]
fn a_failed_intent_publishes_nothing() {
    let dir = Scratch::new("intentfail");
    let s = staged(&dir, "out.pdf", "new");
    let error = s
        .publish_numbered_with(&dir.path("out.pdf"), &mut |_| {
            Err(std::io::Error::other("disk full"))
        })
        .unwrap_err();
    assert!(matches!(error, PublishError::Intent { .. }), "{error:?}");
    assert!(dir.names().is_empty(), "{:?}", dir.names());
}

#[test]
fn a_publish_whose_folder_cannot_be_flushed_says_so_and_is_still_published() {
    use super::fault::{self, Point};
    fault::reset();
    let dir = Scratch::new("notdurable");
    let s = staged(&dir, "out.pdf", "new");
    fault::fail_at(Point::SyncOutDir, 0);
    let error = s.publish_numbered(&dir.path("out.pdf")).unwrap_err();
    fault::reset();
    match error {
        PublishError::NotDurable { path, .. } => assert_eq!(path, dir.path("out.pdf")),
        other => panic!("{other:?}"),
    }
    assert_eq!(fs::read_to_string(dir.path("out.pdf")).unwrap(), "new");
}

#[test]
fn trust_checks_refuse_symlinks_foreign_owners_and_group_writable_directories() {
    use super::{check_owned_dir, check_private_dir, current_uid, open_regular_nofollow};
    let dir = Scratch::new("trust");
    let uid = current_uid();
    let private = dir.path("private");
    fs::create_dir(&private).unwrap();
    fs::set_permissions(&private, fs::Permissions::from_mode(0o700)).unwrap();
    check_private_dir(&private, uid).unwrap();
    assert!(
        check_private_dir(&private, uid + 1).is_err(),
        "foreign owner"
    );
    fs::set_permissions(&private, fs::Permissions::from_mode(0o770)).unwrap();
    assert!(check_private_dir(&private, uid).is_err(), "group-writable");
    // The Desktop check judges the owner only.
    check_owned_dir(&private, uid).unwrap();
    assert!(check_owned_dir(&private, uid + 1).is_err());
    symlink(&private, dir.path("link")).unwrap();
    assert!(
        check_private_dir(&dir.path("link"), uid).is_err(),
        "symlink"
    );

    fs::write(dir.path("file"), "x").unwrap();
    symlink(dir.path("file"), dir.path("filelink")).unwrap();
    symlink(dir.path("gone"), dir.path("dangling")).unwrap();
    assert!(open_regular_nofollow(&dir.path("file"), 10).is_ok());
    assert!(
        open_regular_nofollow(&dir.path("file"), 0).is_err(),
        "too large"
    );
    for link in ["filelink", "dangling"] {
        let e = open_regular_nofollow(&dir.path(link), 10).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied, "{link}");
    }
    assert_eq!(
        open_regular_nofollow(&dir.path("missing"), 10)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::NotFound
    );
    assert!(open_regular_nofollow(&private, 10).is_err(), "a directory");
}
