//! `Scand.app` made from stand-in programs in a scratch folder: its members,
//! property lists (read back by macOS's own `plutil`), the checks, the tree
//! hash and the removal. Nothing is signed here (see `install`'s tests and
//! `scand bundle`).

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use super::{
    BUNDLE_ID, HELPER_APP, HELPER_ID, Sources, allowed, assemble, bundle_of, check, members,
    plist_string, remove, signing_order, source_hashes, tree_hash,
};
use crate::agent::tests::plist_as_json;
use crate::testdir::Scratch;

fn executable(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

/// Stand-ins for every built file, with or without the optional ones.
fn sources(dir: &Path, full: bool) -> Sources {
    for name in ["scand", "scand-app", "scand-apple-name", "scand-progress"] {
        executable(&dir.join(name), &format!("#!/bin/sh\necho {name}\n"));
    }
    for name in ["paddle-serve", "ovis-serve"] {
        executable(&dir.join(name), "#!/bin/sh\n");
    }
    fs::write(dir.join("Scand.icns"), b"icns").unwrap();
    Sources {
        app: dir.join("scand-app"),
        service: dir.join("scand"),
        name_helper: full.then(|| dir.join("scand-apple-name")),
        progress: full.then(|| dir.join("scand-progress")),
        icon: dir.join("Scand.icns"),
        engines: if full {
            vec![dir.join("ovis-serve"), dir.join("paddle-serve")]
        } else {
            Vec::new()
        },
        version: "1.2.3".to_owned(),
    }
}

/// Every entry below `dir`, relative, sorted.
fn tree(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if fs::symlink_metadata(&p).unwrap().is_dir() {
                stack.push(p.clone());
            }
            out.push(p.strip_prefix(dir).unwrap().to_string_lossy().into_owned());
        }
    }
    out.sort();
    out
}

#[test]
fn a_full_build_makes_every_member_with_its_mode_and_no_link() {
    let s = Scratch::new("bundle-full");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let app = s.path("Scand.app");
    assemble(&members(&sources(&src, true)), &app).unwrap();
    assert_eq!(
        tree(&app),
        [
            "Contents",
            "Contents/Helpers",
            "Contents/Helpers/scand Progress.app",
            "Contents/Helpers/scand Progress.app/Contents",
            "Contents/Helpers/scand Progress.app/Contents/Info.plist",
            "Contents/Helpers/scand Progress.app/Contents/MacOS",
            "Contents/Helpers/scand Progress.app/Contents/MacOS/scand-progress",
            "Contents/Helpers/scand Progress.app/Contents/Resources",
            "Contents/Helpers/scand Progress.app/Contents/Resources/Scand.icns",
            "Contents/Info.plist",
            "Contents/Library",
            "Contents/Library/LaunchAgents",
            "Contents/Library/LaunchAgents/com.rungie.scand.plist",
            "Contents/MacOS",
            "Contents/MacOS/ovis-serve",
            "Contents/MacOS/paddle-serve",
            "Contents/MacOS/scand",
            "Contents/MacOS/scand-app",
            "Contents/MacOS/scand-apple-name",
            "Contents/PkgInfo",
            "Contents/Resources",
            "Contents/Resources/Scand.icns",
        ]
    );
    for rel in tree(&app) {
        let path = app.join(&rel);
        let meta = fs::symlink_metadata(&path).unwrap();
        assert!(!meta.file_type().is_symlink(), "{rel}");
        let mode = meta.mode() & 0o777;
        let expected = if meta.is_dir() || rel.contains("/MacOS/") {
            0o755
        } else {
            0o644
        };
        assert_eq!(mode, expected, "{rel}");
    }
    assert_eq!(fs::metadata(&app).unwrap().mode() & 0o777, 0o755);
    // The service is the build's bytes; the helper sits where the worker
    // looks for it.
    assert_eq!(
        fs::read_to_string(app.join("Contents/MacOS/scand")).unwrap(),
        "#!/bin/sh\necho scand\n"
    );
    let service = app.join("Contents/MacOS/scand");
    assert_eq!(
        crate::progress::display::helper_for(&service),
        Some(app.join(crate::progress::display::BUNDLE_HELPER))
    );
    assert!(app.join(crate::progress::display::BUNDLE_HELPER).is_file());
    assert_eq!(
        fs::read_to_string(app.join("Contents/PkgInfo")).unwrap(),
        "APPL????"
    );
    assert!(check(&app).unwrap().is_empty());
}

#[test]
fn a_build_without_the_optional_programs_makes_a_smaller_app() {
    let s = Scratch::new("bundle-small");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let app = s.path("Scand.app");
    let sources = sources(&src, false);
    assemble(&members(&sources), &app).unwrap();
    assert!(!app.join("Contents/Helpers").exists());
    assert!(!app.join("Contents/MacOS/scand-apple-name").exists());
    assert_eq!(
        fs::read_dir(app.join("Contents/MacOS")).unwrap().count(),
        2,
        "the window and the service"
    );
    assert!(check(&app).unwrap().is_empty());
    // Signed inside out: no helper, then the service, then the bundle.
    assert_eq!(
        signing_order(&sources),
        [
            (
                "Contents/MacOS/scand".to_owned(),
                "com.rungie.scand.service".to_owned()
            ),
            (String::new(), BUNDLE_ID.to_owned()),
        ]
    );
}

#[test]
fn the_property_lists_name_the_programs_the_identifiers_and_the_icon() {
    let s = Scratch::new("bundle-plists");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let app = s.path("Scand.app");
    assemble(&members(&sources(&src, true)), &app).unwrap();
    let info = plist_as_json(&fs::read_to_string(app.join("Contents/Info.plist")).unwrap());
    assert_eq!(info["CFBundleIdentifier"], "com.rungie.scand");
    assert_eq!(info["CFBundleExecutable"], "scand-app");
    assert_eq!(info["CFBundleName"], "Scand");
    assert_eq!(info["CFBundleIconFile"], "Scand");
    assert_eq!(info["CFBundlePackageType"], "APPL");
    assert_eq!(info["CFBundleShortVersionString"], "1.2.3");
    assert_eq!(info["LSUIElement"], false, "a Dock icon while it is open");
    assert_eq!(info["LSMinimumSystemVersion"], "14.0");
    let helper = plist_as_json(
        &fs::read_to_string(app.join(HELPER_APP).join("Contents/Info.plist")).unwrap(),
    );
    assert_eq!(helper["CFBundleIdentifier"], HELPER_ID);
    assert_eq!(helper["CFBundleExecutable"], "scand-progress");
    assert_eq!(helper["CFBundleName"], "scand");
    assert_eq!(helper["CFBundleIconFile"], "Scand");
    assert_eq!(helper["LSUIElement"], true, "an accessory: no Dock icon");
    let job = plist_as_json(
        &fs::read_to_string(app.join("Contents/Library/LaunchAgents/com.rungie.scand.plist"))
            .unwrap(),
    );
    assert_eq!(job["BundleProgram"], "Contents/MacOS/scand");
    assert_eq!(job["Label"], "com.rungie.scand");
    // The identifier is read back from the text as the service's watch does.
    let text = fs::read_to_string(app.join("Contents/Info.plist")).unwrap();
    assert_eq!(
        plist_string(&text, "CFBundleIdentifier").as_deref(),
        Some("com.rungie.scand")
    );
    assert_eq!(plist_string(&text, "NoSuchKey"), None);
    // Identifiers use `com.rungie.`: no member mentions `hughescr`.
    for rel in tree(&app) {
        let path = app.join(&rel);
        if path.is_file() {
            let bytes = fs::read(&path).unwrap();
            assert!(
                !String::from_utf8_lossy(&bytes).contains("hughescr"),
                "{rel}"
            );
        }
    }
}

#[test]
fn signing_goes_inside_out_with_fixed_identifiers() {
    let s = Scratch::new("bundle-sign");
    let order = signing_order(&sources(&s.path(""), true));
    assert_eq!(
        order,
        [
            (HELPER_APP.to_owned(), HELPER_ID.to_owned()),
            (
                "Contents/MacOS/scand".to_owned(),
                "com.rungie.scand.service".to_owned()
            ),
            (
                "Contents/MacOS/scand-apple-name".to_owned(),
                "com.rungie.scand.scand-apple-name".to_owned()
            ),
            (
                "Contents/MacOS/ovis-serve".to_owned(),
                "com.rungie.scand.ovis-serve".to_owned()
            ),
            (
                "Contents/MacOS/paddle-serve".to_owned(),
                "com.rungie.scand.paddle-serve".to_owned()
            ),
            (String::new(), "com.rungie.scand".to_owned()),
        ]
    );
}

#[test]
fn the_check_names_anything_scand_did_not_make_and_every_link() {
    let s = Scratch::new("bundle-check");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let app = s.path("Scand.app");
    assemble(&members(&sources(&src, true)), &app).unwrap();
    // What codesign writes is allowed.
    fs::create_dir(app.join("Contents/_CodeSignature")).unwrap();
    fs::write(app.join("Contents/_CodeSignature/CodeResources"), "x").unwrap();
    assert!(check(&app).unwrap().is_empty());
    fs::write(app.join("Contents/Resources/notes.txt"), "mine").unwrap();
    std::os::unix::fs::symlink("/etc/hosts", app.join("Contents/MacOS/linked")).unwrap();
    // A member of the wrong kind: a folder where a program belongs.
    fs::remove_file(app.join("Contents/MacOS/ovis-serve")).unwrap();
    fs::create_dir(app.join("Contents/MacOS/ovis-serve")).unwrap();
    let wrong = check(&app).unwrap();
    assert_eq!(
        wrong,
        [
            "Contents/MacOS/linked",
            "Contents/MacOS/ovis-serve",
            "Contents/Resources/notes.txt"
        ]
    );
    // A link in the place of the member it names is not the member.
    fs::remove_file(app.join("Contents/MacOS/scand")).unwrap();
    std::os::unix::fs::symlink(src.join("scand"), app.join("Contents/MacOS/scand")).unwrap();
    assert!(
        check(&app)
            .unwrap()
            .contains(&"Contents/MacOS/scand".to_owned())
    );
    // A bundle that is itself a link is refused outright.
    let link = s.path("Linked.app");
    std::os::unix::fs::symlink(&app, &link).unwrap();
    assert!(check(&link).is_err());
    assert!(allowed(Path::new("Contents/MacOS/paddle-serve")));
    assert!(!allowed(Path::new("Contents/MacOS/evil-serve")));
}

#[test]
fn the_tree_hash_changes_with_any_byte_mode_or_entry() {
    let s = Scratch::new("bundle-hash");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let app = s.path("Scand.app");
    let sources = sources(&src, true);
    assemble(&members(&sources), &app).unwrap();
    let first = tree_hash(&app).unwrap();
    // The same members made again elsewhere: the same hash.
    let twin = s.path("Twin.app");
    assemble(&members(&sources), &twin).unwrap();
    assert_eq!(tree_hash(&twin).unwrap(), first);
    let service = app.join("Contents/MacOS/scand");
    fs::write(&service, "#!/bin/sh\necho changed\n").unwrap();
    let changed = tree_hash(&app).unwrap();
    assert_ne!(changed, first);
    fs::set_permissions(&service, fs::Permissions::from_mode(0o700)).unwrap();
    assert_ne!(tree_hash(&app).unwrap(), changed);
    fs::write(twin.join("Contents/extra"), "").unwrap();
    assert_ne!(tree_hash(&twin).unwrap(), first);
    std::os::unix::fs::symlink("/etc", twin.join("Contents/linked")).unwrap();
    assert!(tree_hash(&twin).is_err(), "a link is never hashed through");
    // What a member is made of: a source's bytes and mode, a text's bytes.
    let hashes = source_hashes(&members(&sources)).unwrap();
    assert!(hashes.contains_key("Contents/MacOS/scand"));
    assert!(hashes.contains_key("Contents/Info.plist"));
    assert!(!hashes.contains_key("Contents/MacOS"), "folders have none");
}

#[test]
fn removal_takes_only_what_scand_made_and_never_follows_a_link() {
    let s = Scratch::new("bundle-remove");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let app = s.path("Scand.app");
    assemble(&members(&sources(&src, true)), &app).unwrap();
    assert!(remove(&app).unwrap().is_empty());
    assert!(!app.exists());
    assert!(remove(&app).unwrap().is_empty(), "nothing there is fine");
    // With a file of the owner's and a link to one of theirs.
    assemble(&members(&sources(&src, true)), &app).unwrap();
    let theirs = s.path("theirs.txt");
    fs::write(&theirs, "keep").unwrap();
    fs::write(app.join("Contents/Resources/notes.txt"), "mine").unwrap();
    std::os::unix::fs::symlink(&theirs, app.join("Contents/MacOS/linked")).unwrap();
    let left = remove(&app).unwrap();
    assert_eq!(
        left,
        ["Contents/MacOS/linked", "Contents/Resources/notes.txt"]
    );
    assert_eq!(fs::read_to_string(&theirs).unwrap(), "keep");
    assert_eq!(
        fs::read_to_string(app.join("Contents/Resources/notes.txt")).unwrap(),
        "mine"
    );
    assert!(!app.join("Contents/MacOS/scand").exists());
    assert!(!app.join("Contents/Library").exists());
    assert!(!app.join("Contents/Helpers").exists());
    // A link in the bundle's place is not removed.
    let link = s.path("Linked.app");
    std::os::unix::fs::symlink(&src, &link).unwrap();
    assert!(remove(&link).is_err());
    assert!(src.join("scand").is_file());
}

#[test]
fn removal_is_never_redirected_by_a_link_on_the_way_or_in_place_of_a_folder() {
    let s = Scratch::new("bundle-redirect");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    // A folder of the owner's, laid out like a bundle's members.
    let theirs = s.path("theirs");
    fs::create_dir_all(theirs.join("MacOS")).unwrap();
    fs::write(theirs.join("MacOS/scand"), "keep").unwrap();
    fs::write(theirs.join("Scand.icns"), "keep").unwrap();
    // A member folder replaced by a link to it: the link stays, nothing
    // behind it is removed.
    let app = s.path("Scand.app");
    assemble(&members(&sources(&src, true)), &app).unwrap();
    fs::remove_file(app.join("Contents/Resources/Scand.icns")).unwrap();
    fs::remove_dir(app.join("Contents/Resources")).unwrap();
    std::os::unix::fs::symlink(&theirs, app.join("Contents/Resources")).unwrap();
    let left = remove(&app).unwrap();
    assert_eq!(left, ["Contents/Resources"]);
    assert_eq!(
        fs::read_to_string(theirs.join("Scand.icns")).unwrap(),
        "keep"
    );
    // A link on the bundle's path (its parent reached through a link): not
    // removed at all.
    let real = s.path("real-apps");
    fs::create_dir(&real).unwrap();
    assemble(&members(&sources(&src, true)), &real.join("Scand.app")).unwrap();
    std::os::unix::fs::symlink(&real, s.path("apps-link")).unwrap();
    let err = remove(&s.path("apps-link/Scand.app")).unwrap_err();
    assert!(err.contains("nothing was removed"), "{err}");
    assert!(real.join("Scand.app/Contents/MacOS/scand").is_file());
}

#[test]
fn only_a_real_app_with_scands_identifier_is_proven_scands() {
    let s = Scratch::new("bundle-prove");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let fresh = |name: &str| {
        let app = s.path(name);
        assemble(&members(&sources(&src, true)), &app).unwrap();
        app
    };
    assert!(super::prove_ours(&fresh("Scand.app")).is_ok());
    // Another identifier.
    let other = fresh("Other.app");
    let text = fs::read_to_string(other.join("Contents/Info.plist")).unwrap();
    fs::write(
        other.join("Contents/Info.plist"),
        text.replace(BUNDLE_ID, "com.example.scand"),
    )
    .unwrap();
    let why = super::prove_ours(&other).unwrap_err();
    assert!(why.contains("com.example.scand"), "{why}");
    // A link at the main program, at MacOS, at Contents; a missing plist.
    let linked_exe = fresh("Exe.app");
    fs::remove_file(linked_exe.join("Contents/MacOS/scand-app")).unwrap();
    std::os::unix::fs::symlink("/bin/sh", linked_exe.join("Contents/MacOS/scand-app")).unwrap();
    let linked_macos = fresh("MacOS.app");
    fs::rename(
        linked_macos.join("Contents/MacOS"),
        s.path("macos-elsewhere"),
    )
    .unwrap();
    std::os::unix::fs::symlink(
        s.path("macos-elsewhere"),
        linked_macos.join("Contents/MacOS"),
    )
    .unwrap();
    let linked_contents = fresh("Contents.app");
    fs::rename(
        linked_contents.join("Contents"),
        s.path("contents-elsewhere"),
    )
    .unwrap();
    std::os::unix::fs::symlink(
        s.path("contents-elsewhere"),
        linked_contents.join("Contents"),
    )
    .unwrap();
    let no_plist = fresh("NoPlist.app");
    fs::remove_file(no_plist.join("Contents/Info.plist")).unwrap();
    for app in [&linked_exe, &linked_macos, &linked_contents, &no_plist] {
        assert!(super::prove_ours(app).is_err(), "{}", app.display());
    }
    // A link on the way to it.
    std::os::unix::fs::symlink(s.path(""), s.path("via")).unwrap();
    assert!(super::prove_ours(&s.path("via/Scand.app")).is_err());
}

#[test]
fn a_program_inside_an_app_finds_its_bundle_and_a_development_build_does_not() {
    assert_eq!(
        bundle_of(Path::new("/Applications/Scand.app/Contents/MacOS/scand")),
        Some(PathBuf::from("/Applications/Scand.app"))
    );
    assert_eq!(
        bundle_of(Path::new("/x/Other.app/Contents/MacOS/anything")),
        Some(PathBuf::from("/x/Other.app"))
    );
    for exe in [
        "/Users/me/code/epson-scan/target/debug/scand",
        "/Users/me/Library/Application Support/scand/bin/scand",
        "/Applications/Scand.app/Contents/Helpers/scand Progress.app/scand",
        "/x/Scand/Contents/MacOS/scand",
        "scand",
    ] {
        assert_eq!(bundle_of(Path::new(exe)), None, "{exe}");
    }
}

#[test]
fn an_unreadable_source_leaves_no_half_made_bundle() {
    let s = Scratch::new("bundle-fail");
    let src = s.path("build");
    fs::create_dir(&src).unwrap();
    let mut sources = sources(&src, true);
    sources.icon = src.join("missing.icns");
    let app = s.path("Scand.app");
    let err = assemble(&members(&sources), &app).unwrap_err();
    assert!(err.contains("missing.icns"), "{err}");
    assert!(!app.exists());
    // An existing destination is never written into.
    fs::create_dir(&app).unwrap();
    fs::write(app.join("keep"), "keep").unwrap();
    sources.icon = src.join("Scand.icns");
    assert!(assemble(&members(&sources), &app).is_err());
    assert_eq!(fs::read_to_string(app.join("keep")).unwrap(), "keep");
}
