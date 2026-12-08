//! The removal runs on a scratch directory standing in for the home
//! directory (with its own `Library/Caches`); nothing here touches the real
//! one.

use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use super::{
    ASIDE_PREFIX, CacheError, MODEL_CACHE_DIR, Removal, aside_leftovers, caches_root,
    model_cache_path, open_in_exe_dir, remove_model_cache,
};
use crate::testdir::Scratch;

/// A model cache shaped like the real one, with a few files.
fn make_cache(caches: &Path, exe: &str) {
    let bundle = caches
        .join(exe)
        .join(MODEL_CACHE_DIR)
        .join("26B131")
        .join("1D23F4B0")
        .join("CD5B.bundle")
        .join("H15C.bundle");
    fs::create_dir_all(bundle.join("main_1024").join("main_ane")).unwrap();
    fs::write(bundle.join("H15C.e5"), b"model").unwrap();
    fs::write(
        bundle
            .join("main_1024")
            .join("main_ane")
            .join("model.anehash"),
        b"hash",
    )
    .unwrap();
}

/// A scratch home directory and its `Library/Caches`.
fn home(s: &Scratch) -> (PathBuf, PathBuf) {
    let home = s.path("home");
    let caches = caches_root(&home);
    fs::create_dir_all(&caches).unwrap();
    (home, caches)
}

#[test]
fn removes_exactly_the_model_cache_of_the_named_executable() {
    let s = Scratch::new("vcache-exact");
    let (home, caches) = home(&s);
    make_cache(&caches, "scand");
    make_cache(&caches, "other");
    fs::write(caches.join("scand").join(".vision-check.lock"), b"").unwrap();
    fs::create_dir_all(caches.join("scand").join("com.apple.e5rt.e5bundlecache2")).unwrap();
    fs::write(caches.join("scand").join("keep.txt"), b"x").unwrap();

    let removal = remove_model_cache(&home, OsStr::new("scand")).unwrap();
    assert_eq!(removal, Removal::Removed { entries: 9 });
    assert!(!model_cache_path(&caches, OsStr::new("scand")).exists());
    assert_eq!(
        s.names_in(&caches.join("scand")),
        [
            ".vision-check.lock",
            "com.apple.e5rt.e5bundlecache2",
            "keep.txt"
        ]
    );
    assert!(
        model_cache_path(&caches, OsStr::new("other"))
            .join("26B131")
            .exists()
    );
}

#[test]
fn an_absent_cache_or_executable_directory_is_nothing_to_remove() {
    let s = Scratch::new("vcache-absent");
    let (home, caches) = home(&s);
    fs::create_dir_all(caches.join("scand")).unwrap();
    assert_eq!(
        remove_model_cache(&home, OsStr::new("scand")).unwrap(),
        Removal::Absent
    );
    assert_eq!(
        remove_model_cache(&home, OsStr::new("never-ran")).unwrap(),
        Removal::Absent
    );
    assert_eq!(
        remove_model_cache(&s.path("no-such-home"), OsStr::new("scand")).unwrap(),
        Removal::Absent
    );
    assert_eq!(s.names_in(&caches.join("scand")), Vec::<String>::new());
}

#[test]
fn names_that_are_not_one_plain_component_are_refused() {
    let s = Scratch::new("vcache-names");
    let (home, caches) = home(&s);
    make_cache(&caches, "scand");
    make_cache(&s.path("outside"), "x");
    for bad in [
        "",
        ".",
        "..",
        "../outside/x",
        "scand/..",
        "a/b",
        "/abs",
        "nul\0x",
    ] {
        let err = remove_model_cache(&home, OsStr::new(bad)).unwrap_err();
        assert!(matches!(err, CacheError::BadName(_)), "{bad:?}: {err}");
    }
    let long = "a".repeat(256);
    assert!(matches!(
        remove_model_cache(&home, OsStr::new(&long)),
        Err(CacheError::BadName(_))
    ));
    assert!(model_cache_path(&caches, OsStr::new("scand")).exists());
    assert!(model_cache_path(&s.path("outside"), OsStr::new("x")).exists());
}

#[test]
fn a_symlinked_executable_directory_is_not_followed() {
    let s = Scratch::new("vcache-exe-link");
    let (home, caches) = home(&s);
    make_cache(&s.path("elsewhere"), "victim");
    symlink(s.path("elsewhere").join("victim"), caches.join("scand")).unwrap();
    let err = remove_model_cache(&home, OsStr::new("scand")).unwrap_err();
    assert!(matches!(err, CacheError::Symlink(_)), "{err}");
    assert!(
        model_cache_path(&s.path("elsewhere"), OsStr::new("victim"))
            .join("26B131")
            .exists()
    );
}

#[test]
fn a_symlinked_model_cache_directory_is_not_followed() {
    let s = Scratch::new("vcache-dir-link");
    let (home, caches) = home(&s);
    make_cache(&s.path("elsewhere"), "victim");
    fs::create_dir_all(caches.join("scand")).unwrap();
    symlink(
        model_cache_path(&s.path("elsewhere"), OsStr::new("victim")),
        caches.join("scand").join(MODEL_CACHE_DIR),
    )
    .unwrap();
    let err = remove_model_cache(&home, OsStr::new("scand")).unwrap_err();
    assert!(matches!(err, CacheError::Symlink(_)), "{err}");
    assert!(
        model_cache_path(&s.path("elsewhere"), OsStr::new("victim"))
            .join("26B131")
            .exists()
    );
    // The link itself is left as it was.
    assert!(
        fs::symlink_metadata(caches.join("scand").join(MODEL_CACHE_DIR))
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

#[test]
fn a_symlinked_caches_or_library_directory_is_not_followed() {
    // Caches is a link.
    let s = Scratch::new("vcache-root-link");
    let home = s.path("home");
    fs::create_dir_all(home.join("Library")).unwrap();
    make_cache(&s.path("real"), "scand");
    symlink(s.path("real"), caches_root(&home)).unwrap();
    let err = remove_model_cache(&home, OsStr::new("scand")).unwrap_err();
    assert!(matches!(err, CacheError::Symlink(_)), "{err}");
    assert!(
        model_cache_path(&s.path("real"), OsStr::new("scand"))
            .join("26B131")
            .exists()
    );

    // Library, a directory above Caches, is a link.
    let s = Scratch::new("vcache-library-link");
    let home = s.path("home");
    fs::create_dir_all(&home).unwrap();
    let real_library = s.path("real-library");
    make_cache(&real_library.join("Caches"), "scand");
    symlink(&real_library, home.join("Library")).unwrap();
    let err = remove_model_cache(&home, OsStr::new("scand")).unwrap_err();
    assert!(matches!(err, CacheError::Symlink(_)), "{err}");
    assert!(
        model_cache_path(&real_library.join("Caches"), OsStr::new("scand"))
            .join("26B131")
            .exists()
    );
}

#[test]
fn symlinks_inside_the_cache_are_removed_as_links_and_their_targets_kept() {
    let s = Scratch::new("vcache-inner-link");
    let (home, caches) = home(&s);
    make_cache(&caches, "scand");
    let outside = s.path("outside");
    fs::create_dir_all(outside.join("deep")).unwrap();
    fs::write(outside.join("deep").join("precious"), b"keep").unwrap();
    fs::write(outside.join("file"), b"keep").unwrap();
    let cache = model_cache_path(&caches, OsStr::new("scand"));
    symlink(&outside, cache.join("dir-link")).unwrap();
    symlink(outside.join("file"), cache.join("26B131").join("file-link")).unwrap();
    symlink(s.path("nowhere"), cache.join("dangling")).unwrap();

    let removal = remove_model_cache(&home, OsStr::new("scand")).unwrap();
    assert_eq!(removal, Removal::Removed { entries: 12 });
    assert!(!cache.exists());
    assert_eq!(
        fs::read(outside.join("deep").join("precious")).unwrap(),
        b"keep"
    );
    assert_eq!(fs::read(outside.join("file")).unwrap(), b"keep");
}

#[test]
fn a_model_cache_that_is_not_a_directory_is_refused() {
    let s = Scratch::new("vcache-file");
    let (home, caches) = home(&s);
    fs::create_dir_all(caches.join("scand")).unwrap();
    fs::write(caches.join("scand").join(MODEL_CACHE_DIR), b"odd").unwrap();
    let err = remove_model_cache(&home, OsStr::new("scand")).unwrap_err();
    assert!(matches!(err, CacheError::NotADirectory(_)), "{err}");
    assert!(caches.join("scand").join(MODEL_CACHE_DIR).is_file());

    fs::write(caches.join("plainfile"), b"odd").unwrap();
    let err = remove_model_cache(&home, OsStr::new("plainfile")).unwrap_err();
    assert!(matches!(err, CacheError::NotADirectory(_)), "{err}");
}

#[test]
fn the_lock_file_is_created_down_a_walk_that_follows_no_symlink() {
    let s = Scratch::new("vcache-lockfile");
    let home = s.path("home");
    fs::create_dir_all(&home).unwrap();
    // Missing directories are created.
    let lock = OsStr::new(".lock");
    open_in_exe_dir(&home, OsStr::new("scand"), lock).unwrap();
    assert!(caches_root(&home).join("scand").join(".lock").is_file());

    // A symlinked lock file, Library or executable directory is refused.
    let target = s.path("target");
    fs::write(&target, b"keep").unwrap();
    symlink(&target, caches_root(&home).join("scand").join(".link")).unwrap();
    let err = open_in_exe_dir(&home, OsStr::new("scand"), OsStr::new(".link")).unwrap_err();
    assert!(matches!(err, CacheError::Symlink(_)), "{err}");
    symlink(s.path("elsewhere"), caches_root(&home).join("linked")).unwrap();
    let err = open_in_exe_dir(&home, OsStr::new("linked"), lock).unwrap_err();
    assert!(matches!(err, CacheError::Symlink(_)), "{err}");
    let other = s.path("other-home");
    fs::create_dir_all(&other).unwrap();
    fs::create_dir_all(s.path("real-library")).unwrap();
    symlink(s.path("real-library"), other.join("Library")).unwrap();
    let err = open_in_exe_dir(&other, OsStr::new("scand"), lock).unwrap_err();
    assert!(matches!(err, CacheError::Symlink(_)), "{err}");
    assert_eq!(s.names_in(&s.path("real-library")), Vec::<String>::new());
    assert_eq!(fs::read(&target).unwrap(), b"keep");
    for bad in ["..", "a/b", ""] {
        assert!(matches!(
            open_in_exe_dir(&home, OsStr::new(bad), lock),
            Err(CacheError::BadName(_))
        ));
        assert!(matches!(
            open_in_exe_dir(&home, OsStr::new("scand"), OsStr::new(bad)),
            Err(CacheError::BadName(_))
        ));
    }
}

#[test]
fn siblings_and_leftovers_of_an_interrupted_removal_are_never_removed() {
    let s = Scratch::new("vcache-leftover");
    let (home, caches) = home(&s);
    make_cache(&caches, "scand");
    let exe = caches.join("scand");
    fs::create_dir_all(exe.join(format!("{ASIDE_PREFIX}123-456")).join("x")).unwrap();
    fs::create_dir_all(exe.join(format!("{ASIDE_PREFIX}---"))).unwrap();
    fs::write(exe.join(format!("{ASIDE_PREFIX}789")), b"a file").unwrap();
    let removal = remove_model_cache(&home, OsStr::new("scand")).unwrap();
    assert_eq!(removal, Removal::Removed { entries: 9 });
    let left = [
        format!("{ASIDE_PREFIX}---"),
        format!("{ASIDE_PREFIX}123-456"),
        format!("{ASIDE_PREFIX}789"),
    ];
    assert_eq!(s.names_in(&exe), left);
    assert_eq!(aside_leftovers(&exe), left);
}
