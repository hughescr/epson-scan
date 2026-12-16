//! The bundle watch and the self-uninstall on real folders in a scratch
//! directory (moved, put in a scratch home's `.Trash`, deleted, replaced),
//! with a fake uninstaller: nothing here unregisters, boots out or removes
//! anything outside the scratch folder.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{
    Bundle, Finished, Gate, Held, Places, SelfWatch, Uninstaller, Verdict, finish, in_trash, spawn,
};
use crate::daemon::Log;
use crate::install::Agent;
use crate::models::LockError;
use crate::testdir::Scratch;

#[derive(Default)]
struct Lines(Mutex<Vec<String>>);

impl Log for Lines {
    fn line(&self, text: &str) {
        self.0.lock().unwrap().push(text.to_owned());
    }
}

impl Lines {
    fn text(&self) -> String {
        self.0.lock().unwrap().join("\n")
    }
}

/// A bundle of scand's at `app`: its service, its main program and
/// `Info.plist` with the identifier `id`.
fn make_app(app: &Path, id: &str) {
    let macos = app.join("Contents/MacOS");
    fs::create_dir_all(&macos).unwrap();
    for exe in ["scand", "scand-app"] {
        fs::write(macos.join(exe), "#!/bin/sh\n").unwrap();
        fs::set_permissions(macos.join(exe), fs::Permissions::from_mode(0o755)).unwrap();
    }
    fs::write(
        app.join("Contents/Info.plist"),
        crate::bundle::info_plist("1.0").replace(crate::bundle::BUNDLE_ID, id),
    )
    .unwrap();
}

struct Rig {
    scratch: Scratch,
    home: PathBuf,
    app: PathBuf,
}

fn rig() -> Rig {
    let scratch = Scratch::new("selfwatch");
    let home = scratch.path("home");
    fs::create_dir(&home).unwrap();
    let apps = scratch.path("Applications");
    fs::create_dir(&apps).unwrap();
    let app = apps.join("Scand.app");
    make_app(&app, crate::bundle::BUNDLE_ID);
    Rig { scratch, home, app }
}

impl Rig {
    fn places(&self) -> Places {
        Places::new(&self.home, crate::publish::current_uid())
    }

    fn open(&self) -> Bundle {
        Bundle::open(&self.app, std::ffi::OsStr::new("scand"), self.places()).unwrap()
    }

    /// The scratch home's Trash.
    fn trash_dir(&self) -> PathBuf {
        let trash = self.home.join(".Trash");
        fs::create_dir_all(&trash).unwrap();
        trash
    }

    fn trash(&self) -> PathBuf {
        let to = self.trash_dir().join("Scand.app");
        fs::rename(&self.app, &to).unwrap();
        to
    }

    /// A gate that takes the scratch app for the installed one.
    fn gate(&self, owned: bool, settle: Duration) -> Gate {
        Gate {
            app: self.app.clone(),
            places: self.places(),
            settle,
            owned: Box::new(move |_| owned),
        }
    }
}

#[test]
fn in_place_moved_trashed_and_deleted_are_told_apart() {
    let r = rig();
    let bundle = r.open();
    assert_eq!(bundle.classify(), Verdict::InPlace);
    // Moved elsewhere: the service keeps running.
    let elsewhere = r.scratch.path("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    fs::rename(&r.app, elsewhere.join("Scand.app")).unwrap();
    assert_eq!(
        bundle.classify(),
        Verdict::Moved(elsewhere.join("Scand.app"))
    );
    assert!(!bundle.classify().stops());
    // Moved back: in place again.
    fs::rename(elsewhere.join("Scand.app"), &r.app).unwrap();
    assert_eq!(bundle.classify(), Verdict::InPlace);
    // Into the user's Trash.
    let trashed = r.trash();
    assert_eq!(bundle.classify(), Verdict::Trashed(trashed.clone()));
    assert!(bundle.classify().stops());
    // Put back from the Trash.
    fs::rename(&trashed, &r.app).unwrap();
    assert_eq!(bundle.classify(), Verdict::InPlace);
    // Deleted outright.
    fs::remove_dir_all(&r.app).unwrap();
    assert!(matches!(bundle.classify(), Verdict::Deleted(_)));
}

#[test]
fn a_folder_merely_named_trash_is_a_move() {
    let r = rig();
    let bundle = r.open();
    for place in [
        "elsewhere/.Trash",
        "elsewhere/.Trashes/501",
        "home/Other/.Trash",
    ] {
        let dir = r.scratch.path(place);
        fs::create_dir_all(&dir).unwrap();
        fs::rename(&r.app, dir.join("Scand.app")).unwrap();
        let verdict = bundle.classify();
        assert_eq!(verdict, Verdict::Moved(dir.join("Scand.app")), "{place}");
        assert!(!verdict.stops(), "{place}");
        fs::rename(dir.join("Scand.app"), &r.app).unwrap();
    }
}

#[test]
fn a_bundle_without_its_executable_or_info_plist_is_unknown_not_deleted() {
    let r = rig();
    let bundle = r.open();
    fs::remove_file(r.app.join("Contents/MacOS/scand")).unwrap();
    let Verdict::Unknown(why) = bundle.classify() else {
        panic!("{:?}", bundle.classify());
    };
    assert!(why.contains("without") && why.contains("scand"), "{why}");
    assert!(!bundle.classify().stops());
    let r = rig();
    let bundle = r.open();
    fs::remove_file(r.app.join("Contents/Info.plist")).unwrap();
    assert!(matches!(bundle.classify(), Verdict::Unknown(_)));
}

#[test]
fn a_folder_that_cannot_be_looked_at_is_unknown_never_deleted() {
    // EACCES at the original path: in place, but the Applications folder
    // cannot be searched.
    let r = rig();
    let bundle = r.open();
    let apps = r.app.parent().unwrap().to_path_buf();
    fs::set_permissions(&apps, fs::Permissions::from_mode(0o000)).unwrap();
    let verdict = bundle.classify();
    fs::set_permissions(&apps, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(matches!(verdict, Verdict::Unknown(_)), "{verdict:?}");
    // Gone from its path, into a folder that cannot be searched: the kernel
    // has a path for it, but nothing there can be shown gone.
    let r = rig();
    let bundle = r.open();
    let hidden = r.scratch.path("hidden");
    fs::create_dir(&hidden).unwrap();
    fs::rename(&r.app, hidden.join("Scand.app")).unwrap();
    fs::set_permissions(&hidden, fs::Permissions::from_mode(0o000)).unwrap();
    let verdict = bundle.classify();
    fs::set_permissions(&hidden, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(matches!(verdict, Verdict::Unknown(_)), "{verdict:?}");
    assert!(!verdict.stops());
}

#[test]
fn another_copy_of_scand_at_the_original_path_is_an_update() {
    // The old copy trashed, or moved away, or deleted, and a new one in its
    // place (an install's swap, or a copy dragged over the old one).
    for how in ["trash", "move", "delete"] {
        let r = rig();
        let bundle = r.open();
        match how {
            "trash" => drop(r.trash()),
            "move" => fs::rename(&r.app, r.scratch.path("old.app")).unwrap(),
            _ => fs::remove_dir_all(&r.app).unwrap(),
        }
        make_app(&r.app, crate::bundle::BUNDLE_ID);
        assert_eq!(bundle.classify(), Verdict::Replaced, "{how}");
        assert!(bundle.classify().stops());
    }
    // Another app at that path is no update of scand's.
    let r = rig();
    let bundle = r.open();
    let trashed = r.trash();
    make_app(&r.app, "com.example.other");
    assert_eq!(bundle.classify(), Verdict::Trashed(trashed));
    // A folder there that is not an app at all: not deleted (the original
    // path exists), not replaced.
    let r = rig();
    let bundle = r.open();
    fs::remove_dir_all(&r.app).unwrap();
    fs::create_dir(&r.app).unwrap();
    let verdict = bundle.classify();
    assert!(
        matches!(verdict, Verdict::Unknown(_) | Verdict::Deleted(_)),
        "{verdict:?}"
    );
    assert_ne!(verdict, Verdict::Replaced);
}

#[test]
fn only_this_users_trash_folders_are_trash() {
    let places = Places {
        home: PathBuf::from("/Users/me"),
        uid: 501,
    };
    assert!(in_trash(Path::new("/Users/me/.Trash/Scand.app"), &places));
    assert!(in_trash(
        Path::new("/Users/me/.Trash/sub/Scand.app"),
        &places
    ));
    assert!(in_trash(
        Path::new("/Volumes/Disk/.Trashes/501/Scand.app"),
        &places
    ));
    assert!(in_trash(Path::new("/.Trashes/501/Scand.app"), &places));
    assert!(!in_trash(Path::new("/Users/me/.Trash"), &places));
    assert!(!in_trash(
        Path::new("/Volumes/Disk/.Trashes/502/Scand.app"),
        &places
    ));
    assert!(!in_trash(
        Path::new("/Users/other/.Trash/Scand.app"),
        &places
    ));
    assert!(!in_trash(
        Path::new("/Users/me/Documents/.Trash/Scand.app"),
        &places
    ));
    assert!(!in_trash(
        Path::new("/Volumes/Disk/x/.Trashes/501/Scand.app"),
        &places
    ));
    assert!(!in_trash(Path::new("/Applications/Scand.app"), &places));
    assert!(!in_trash(Path::new("/Users/me/Trash/Scand.app"), &places));
    assert!(!in_trash(
        Path::new("/Users/me/.Trashcan/Scand.app"),
        &places
    ));
}

/// What the lock of a fake uninstaller does.
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum LockSays {
    #[default]
    Taken,
    Busy,
    Fails,
}

/// What the fake uninstaller was asked, in order.
struct FakeUninstaller {
    calls: Vec<String>,
    lock: LockSays,
    owned: bool,
    job: Option<Agent>,
}

impl Default for FakeUninstaller {
    fn default() -> Self {
        Self {
            calls: Vec::new(),
            lock: LockSays::Taken,
            owned: true,
            job: None,
        }
    }
}

impl Uninstaller for FakeUninstaller {
    fn lock(&mut self) -> Result<Held, LockError> {
        self.calls.push("lock".to_owned());
        match self.lock {
            LockSays::Taken => Ok(Held(None)),
            LockSays::Busy => Err(LockError::Busy("held".to_owned())),
            LockSays::Fails => Err(LockError::Failed("cannot open".to_owned())),
        }
    }

    fn owns(&mut self, _: &Path) -> bool {
        self.calls.push("owns".to_owned());
        self.owned
    }

    fn remove_files(&mut self, bundle: &Path, models: bool) -> Result<String, String> {
        self.calls
            .push(format!("remove-files {} models={models}", bundle.display()));
        Ok("removed the models".to_owned())
    }

    fn unregister(&mut self, bundle: &Path) -> Result<(), String> {
        self.calls.push(format!("unregister {}", bundle.display()));
        Ok(())
    }

    fn job(&mut self) -> Result<Agent, String> {
        self.calls.push("job".to_owned());
        Ok(self.job.unwrap_or(Agent::Absent))
    }

    fn bootout_detached(&mut self) -> Result<(), String> {
        self.calls.push("bootout".to_owned());
        Ok(())
    }

    fn pause(&mut self, d: Duration) {
        self.calls.push(format!("pause {}", d.as_secs()));
    }
}

/// `finish`'s outcome alone.
fn run(bundle: &Bundle, u: &mut dyn Uninstaller, log: &Lines, models: bool) -> Finished {
    finish(bundle, u, log, models).0
}

#[test]
fn a_trashed_app_is_uninstalled_from_the_trash_then_booted_out_all_under_the_lock() {
    let r = rig();
    let bundle = r.open();
    let trashed = r.trash();
    let mut u = FakeUninstaller {
        job: Some(Agent::Running(std::process::id())),
        ..FakeUninstaller::default()
    };
    let log = Lines::default();
    let (finished, held) = finish(&bundle, &mut u, &log, true);
    assert_eq!(finished, Finished::Uninstalled);
    assert!(held.is_some(), "the lock is handed back, still held");
    assert_eq!(
        u.calls,
        [
            "lock".to_owned(),
            "owns".to_owned(),
            format!("remove-files {} models=true", r.app.display()),
            format!("unregister {}", trashed.display()),
            "job".to_owned(),
            "bootout".to_owned(),
            "pause 3".to_owned(),
        ]
    );
    assert!(
        log.text()
            .contains("the configuration, the spool and the logs are kept")
    );
    // The job is another process's (or none): no boot-out.
    let mut u = FakeUninstaller {
        job: Some(Agent::Running(1)),
        ..FakeUninstaller::default()
    };
    run(&bundle, &mut u, &log, true);
    assert!(!u.calls.iter().any(|c| c == "bootout"), "{:?}", u.calls);
    // A worker not seen to end: the model files are kept.
    let mut u = FakeUninstaller::default();
    run(&bundle, &mut u, &log, false);
    assert!(
        u.calls.iter().any(|c| c.ends_with("models=false")),
        "{:?}",
        u.calls
    );
}

#[test]
fn a_trashed_bundle_that_is_not_proven_scands_is_never_run() {
    let r = rig();
    let bundle = r.open();
    let trashed = r.trash();
    // Its identifier changed in the Trash (another app's bundle at that
    // path, say), or its main program became a link.
    fs::write(
        trashed.join("Contents/Info.plist"),
        crate::bundle::info_plist("1.0").replace(crate::bundle::BUNDLE_ID, "com.example.other"),
    )
    .unwrap();
    let mut u = FakeUninstaller::default();
    let log = Lines::default();
    assert_eq!(run(&bundle, &mut u, &log, true), Finished::Uninstalled);
    assert!(
        !u.calls.iter().any(|c| c.starts_with("unregister")),
        "{:?}",
        u.calls
    );
    assert!(
        log.text().contains("unregistering failed"),
        "{}",
        log.text()
    );
    fs::write(
        trashed.join("Contents/Info.plist"),
        crate::bundle::info_plist("1.0"),
    )
    .unwrap();
    let exe = trashed.join("Contents/MacOS/scand-app");
    fs::remove_file(&exe).unwrap();
    std::os::unix::fs::symlink("/bin/sh", &exe).unwrap();
    let mut u = FakeUninstaller::default();
    run(&bundle, &mut u, &Lines::default(), true);
    assert!(
        !u.calls.iter().any(|c| c.starts_with("unregister")),
        "{:?}",
        u.calls
    );
}

#[test]
fn a_deleted_app_has_no_program_to_unregister_with_and_is_booted_out() {
    let r = rig();
    let bundle = r.open();
    fs::remove_dir_all(&r.app).unwrap();
    let mut u = FakeUninstaller {
        job: Some(Agent::Running(std::process::id())),
        ..FakeUninstaller::default()
    };
    let log = Lines::default();
    assert_eq!(run(&bundle, &mut u, &log, true), Finished::Uninstalled);
    assert_eq!(
        u.calls,
        [
            "lock".to_owned(),
            "owns".to_owned(),
            format!("remove-files {} models=true", r.app.display()),
            "job".to_owned(),
            "bootout".to_owned(),
            "pause 3".to_owned(),
        ]
    );
    assert!(log.text().contains("until the app is next opened"));
}

#[test]
fn an_app_that_came_back_moved_or_was_replaced_keeps_everything() {
    // Put back from the Trash while the service stopped.
    let r = rig();
    let bundle = r.open();
    let trashed = r.trash();
    fs::rename(&trashed, &r.app).unwrap();
    let mut u = FakeUninstaller::default();
    assert_eq!(
        run(&bundle, &mut u, &Lines::default(), true),
        Finished::Kept(Verdict::InPlace)
    );
    assert_eq!(u.calls, ["lock"], "classified under the lock, then nothing");
    // Moved out of the Trash to another folder.
    let trashed = r.trash();
    fs::rename(&trashed, r.scratch.path("Scand.app")).unwrap();
    let mut u = FakeUninstaller::default();
    assert!(matches!(
        run(&bundle, &mut u, &Lines::default(), true),
        Finished::Kept(Verdict::Moved(_))
    ));
    assert_eq!(u.calls, ["lock"]);
    // An update: a new copy in its place.
    let r = rig();
    let bundle = r.open();
    drop(r.trash());
    make_app(&r.app, crate::bundle::BUNDLE_ID);
    let log = Lines::default();
    let mut u = FakeUninstaller::default();
    assert_eq!(
        run(&bundle, &mut u, &log, true),
        Finished::Kept(Verdict::Replaced)
    );
    assert_eq!(u.calls, ["lock"]);
    assert!(log.text().contains("an update"), "{}", log.text());
}

#[test]
fn lock_contention_and_a_lock_that_cannot_be_taken_both_do_nothing_and_are_told_apart() {
    let r = rig();
    let bundle = r.open();
    fs::remove_dir_all(&r.app).unwrap();
    for (says, want) in [
        (LockSays::Busy, Finished::Busy),
        (
            LockSays::Fails,
            Finished::LockFailed("cannot open".to_owned()),
        ),
    ] {
        let mut u = FakeUninstaller {
            lock: says,
            job: Some(Agent::Running(std::process::id())),
            ..FakeUninstaller::default()
        };
        let log = Lines::default();
        let (finished, held) = finish(&bundle, &mut u, &log, true);
        assert_eq!(finished, want);
        assert!(held.is_none());
        assert_eq!(
            u.calls,
            ["lock"],
            "nothing removed, unregistered or booted out"
        );
    }
}

#[test]
fn an_installation_not_proven_scands_removes_nothing() {
    let r = rig();
    let bundle = r.open();
    drop(r.trash());
    let mut u = FakeUninstaller {
        owned: false,
        job: Some(Agent::Running(std::process::id())),
        ..FakeUninstaller::default()
    };
    assert_eq!(
        run(&bundle, &mut u, &Lines::default(), true),
        Finished::NotOurs
    );
    assert_eq!(u.calls, ["lock", "owns"]);
}

/// The real lock and files step below a scratch home, with launchd and the
/// registration faked.
struct RealFiles {
    home: PathBuf,
    calls: Vec<String>,
}

impl Uninstaller for RealFiles {
    fn lock(&mut self) -> Result<Held, LockError> {
        self.calls.push("lock".to_owned());
        crate::models::try_command_lock(&self.home).map(|f| Held(Some(f)))
    }
    fn owns(&mut self, _: &Path) -> bool {
        true
    }
    fn remove_files(&mut self, bundle: &Path, models: bool) -> Result<String, String> {
        self.calls.push("remove-files".to_owned());
        crate::install::remove_after_self_uninstall_with(&self.home, bundle, &[], models)
    }
    fn unregister(&mut self, _: &Path) -> Result<(), String> {
        self.calls.push("unregister".to_owned());
        Ok(())
    }
    fn job(&mut self) -> Result<Agent, String> {
        self.calls.push("job".to_owned());
        Ok(Agent::Running(std::process::id()))
    }
    fn bootout_detached(&mut self) -> Result<(), String> {
        self.calls.push("bootout".to_owned());
        Ok(())
    }
    fn pause(&mut self, _: Duration) {}
}

#[test]
fn an_install_or_uninstall_running_is_the_update_marker_and_nothing_is_removed() {
    let r = rig();
    let home = r.home.clone();
    // The model folder, with a file that must survive an update.
    let models = crate::models::models_dir(&home);
    fs::create_dir_all(models.join("paddle")).unwrap();
    fs::write(models.join("paddle/config.json"), "{}").unwrap();
    let bundle = r.open();
    drop(r.trash());
    let held = crate::models::command_lock(&home).unwrap();
    let mut u = RealFiles {
        home: home.clone(),
        calls: Vec::new(),
    };
    let log = Lines::default();
    assert_eq!(run(&bundle, &mut u, &log, true), Finished::Busy);
    assert_eq!(u.calls, ["lock"], "no removal, no unregister, no boot-out");
    assert!(models.join("paddle/config.json").is_file());
    assert!(log.text().contains("an install or uninstall is running"));
    // Without the lock: removed as far as the record proves (nothing here
    // is scand's), then unregistered and booted out, the lock still held
    // when it ends.
    drop(held);
    u.calls.clear();
    let (finished, held) = finish(&bundle, &mut u, &log, true);
    assert_eq!(finished, Finished::Uninstalled);
    assert_eq!(
        u.calls,
        ["lock", "remove-files", "unregister", "job", "bootout"]
    );
    assert!(
        crate::models::command_lock(&home).is_err(),
        "still held by the self-uninstall"
    );
    drop(held);
    assert!(crate::models::command_lock(&home).is_ok());
    assert!(models.join("paddle/config.json").is_file());
}

#[test]
fn a_command_lock_whose_file_cannot_be_opened_is_a_failure_not_contention() {
    let r = rig();
    // The lock's folder is a file: the lock cannot be taken at all.
    let caches = crate::vision::cache::caches_root(&r.home);
    fs::create_dir_all(&caches).unwrap();
    fs::write(caches.join("scand"), "not a folder").unwrap();
    let bundle = r.open();
    fs::remove_dir_all(&r.app).unwrap();
    let mut u = RealFiles {
        home: r.home.clone(),
        calls: Vec::new(),
    };
    let log = Lines::default();
    assert!(matches!(
        run(&bundle, &mut u, &log, true),
        Finished::LockFailed(_)
    ));
    assert_eq!(u.calls, ["lock"]);
    assert!(log.text().contains("cannot be taken"), "{}", log.text());
}

/// Spawn the watch of `bundle` with `settle`; the verdicts come on the
/// returned channel.
fn watch(bundle: Bundle, settle: Duration) -> mpsc::Receiver<Verdict> {
    let (tx, rx) = mpsc::channel();
    spawn(
        Arc::new(bundle),
        Box::new(move |v| tx.send(v).unwrap()),
        Arc::new(Lines::default()),
        settle,
    )
    .unwrap();
    rx
}

#[test]
fn the_watch_reports_a_trashed_app_once_and_ignores_a_move() {
    let r = rig();
    let rx = watch(r.open(), Duration::from_millis(300));
    // Moved: no verdict that stops the service.
    let elsewhere = r.scratch.path("elsewhere");
    fs::create_dir(&elsewhere).unwrap();
    fs::rename(&r.app, elsewhere.join("Scand.app")).unwrap();
    assert!(
        rx.recv_timeout(Duration::from_millis(2500)).is_err(),
        "a move does not stop the service"
    );
    // Then into the Trash, from there.
    let trash = r.trash_dir();
    fs::rename(elsewhere.join("Scand.app"), trash.join("Scand.app")).unwrap();
    let verdict = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(verdict, Verdict::Trashed(trash.join("Scand.app")));
}

#[test]
fn the_watch_reports_a_deleted_app() {
    let r = rig();
    let rx = watch(r.open(), Duration::from_millis(300));
    // A replaced executable in place re-arms, and stops nothing.
    let exe = r.app.join("Contents/MacOS/scand");
    fs::remove_file(&exe).unwrap();
    fs::write(&exe, "#!/bin/sh\n").unwrap();
    assert!(rx.recv_timeout(Duration::from_millis(2500)).is_err());
    fs::remove_dir_all(&r.app).unwrap();
    let verdict = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(matches!(verdict, Verdict::Deleted(_)), "{verdict:?}");
}

#[test]
fn the_settling_wait_sees_a_put_back_and_a_slow_replacement() {
    // Put back within the settling wait: nothing stops.
    let r = rig();
    let rx = watch(r.open(), Duration::from_secs(3));
    let trashed = r.trash();
    std::thread::sleep(Duration::from_millis(1600));
    fs::rename(&trashed, &r.app).unwrap();
    assert!(
        rx.recv_timeout(Duration::from_secs(4)).is_err(),
        "a bundle put back keeps the service"
    );
    // Replaced within the settling wait: "replaced", never trashed.
    let r = rig();
    let rx = watch(r.open(), Duration::from_secs(3));
    drop(r.trash());
    std::thread::sleep(Duration::from_millis(1600));
    make_app(&r.app, crate::bundle::BUNDLE_ID);
    let verdict = rx.recv_timeout(Duration::from_secs(6)).unwrap();
    assert_eq!(verdict, Verdict::Replaced);
}

#[test]
fn the_daemon_s_watch_starts_only_for_the_installed_app_and_sets_the_stop_flag() {
    let log: Arc<dyn Log> = Arc::new(Lines::default());
    let stop = Arc::new(AtomicBool::new(false));
    let r = rig();
    let service = r.app.join("Contents/MacOS/scand");
    // The real gate: only /Applications/Scand.app. A development build
    // (this test binary, in target/), a program outside any bundle, one that
    // does not exist, and an app anywhere else are all inert.
    let real = Gate::real(&r.home, crate::publish::current_uid());
    let me = std::env::current_exe().unwrap();
    assert!(SelfWatch::start(&me, &stop, &log, &real).is_none());
    let loose = r.scratch.path("scand");
    fs::write(&loose, "").unwrap();
    assert!(SelfWatch::start(&loose, &stop, &log, &real).is_none());
    assert!(SelfWatch::start(&r.scratch.path("missing"), &stop, &log, &real).is_none());
    assert!(
        SelfWatch::start(&service, &stop, &log, &real).is_none(),
        "a bundle not at /Applications/Scand.app is inert"
    );
    // At the gate's path but not proven the installed service's, or with
    // another identifier: inert.
    let settle = Duration::from_millis(300);
    assert!(SelfWatch::start(&service, &stop, &log, &r.gate(false, settle)).is_none());
    fs::write(
        r.app.join("Contents/Info.plist"),
        crate::bundle::info_plist("1.0").replace(crate::bundle::BUNDLE_ID, "com.example.other"),
    )
    .unwrap();
    assert!(SelfWatch::start(&service, &stop, &log, &r.gate(true, settle)).is_none());
    fs::write(
        r.app.join("Contents/Info.plist"),
        crate::bundle::info_plist("1.0"),
    )
    .unwrap();
    // Proven: watching; trashing the app stops the service.
    let watch = SelfWatch::start(&service, &stop, &log, &r.gate(true, settle)).unwrap();
    assert_eq!(watch.verdict(), None);
    assert!(!stop.load(std::sync::atomic::Ordering::SeqCst));
    drop(r.trash());
    for _ in 0..100 {
        if stop.load(std::sync::atomic::Ordering::SeqCst) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(stop.load(std::sync::atomic::Ordering::SeqCst));
    assert!(matches!(watch.verdict(), Some(Verdict::Trashed(_))));
}
