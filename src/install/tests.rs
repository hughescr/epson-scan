//! `scand install`, `uninstall` and `status` below a temporary home, with a
//! fake launchd, registration, window, preferences, keychain and
//! `codesign`: nothing here loads or registers a job, opens an app, signs a
//! file, touches the real `/Applications` or the real home folder. The
//! bundle goes to `HOME/Applications` in every test, also those that play
//! the real installation (`launchd: true`); the fake refuses any path
//! outside the test's scratch folder.

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{
    Agent, DEFAULT_IDENTITY, Identity, Layout, Options, Sign, System, UninstallOptions, Waits,
    configured_readers, default_config, home_of, install, parse_identities, parse_print, status,
    uninstall,
};
use crate::bundle;
use crate::daemon::lease;
use crate::testdir::Scratch;

/// A launchd, registration, window, preferences, keychain and `codesign`
/// that only remember.
// Each flag is one way it can misbehave.
#[allow(clippy::struct_excessive_bools)]
struct Fake {
    /// Every path given must be below it.
    root: PathBuf,
    events: Vec<String>,
    loaded: Agent,
    identities: Vec<Identity>,
    /// The keychain cannot be asked.
    keychain_fails: bool,
    /// launchd cannot say what it has (every query fails).
    unknown: bool,
    /// How many queries fail after each stop, before it says gone.
    flaky_after_stop: usize,
    /// Queries still to fail.
    unknown_after_bootout: usize,
    /// Queries made.
    queries: usize,
    /// The installed service's bytes when the service was stopped.
    at_bootout: Option<Vec<u8>>,
    service: PathBuf,
    fail_bootout: bool,
    fail_open: bool,
    /// The next open fails because another service was loaded just before
    /// it (by someone else).
    other_loads_at_open: bool,
    /// An opened app's service shows no process (it ends at once).
    starts_dead: bool,
    /// The registration waits for the user's approval.
    approval: bool,
    /// `codesign --verify` fails.
    fail_verify: bool,
    /// The worker lease to take when the service is stopped (a worker
    /// whose daemon's wait ran out, still scanning).
    lease_at_bootout: Option<PathBuf>,
    held: Option<lease::Held>,
    /// The service's daemon's lock: let go when the service is stopped.
    agents_daemon: Option<lease::Held>,
    /// The daemon lock that a daemon started by hand takes when the
    /// service is stopped.
    daemon_at_bootout: Option<PathBuf>,
    daemon_held: Option<lease::Held>,
    /// The home whose model lock is tried when something is signed and when
    /// the service is stopped.
    model_lock_home: Option<PathBuf>,
    /// Whether that lock was free then, and when.
    model_lock_free: Vec<(&'static str, bool)>,
    /// The next registration fails (why), as a verb that timed out would.
    fail_register: Option<String>,
    /// The program of the job launchd has (when loaded).
    program: Option<PathBuf>,
    /// The next registration succeeds, but the job that then runs under
    /// scand's label is another program.
    register_foreign: bool,
    /// At the next registration, this file (the install record) is
    /// replaced by a folder that is not empty.
    manifest_dir_at_register: Option<PathBuf>,
    /// At the next registration, this folder is moved to that path.
    move_bundle_at_register: Option<(PathBuf, PathBuf)>,
}

impl Fake {
    fn new(root: PathBuf, service: PathBuf) -> Self {
        Self {
            root,
            events: Vec::new(),
            loaded: Agent::Absent,
            identities: Vec::new(),
            keychain_fails: false,
            unknown: false,
            flaky_after_stop: 0,
            unknown_after_bootout: 0,
            queries: 0,
            at_bootout: None,
            service,
            fail_bootout: false,
            fail_open: false,
            other_loads_at_open: false,
            starts_dead: false,
            approval: false,
            fail_verify: false,
            lease_at_bootout: None,
            held: None,
            agents_daemon: None,
            daemon_at_bootout: None,
            daemon_held: None,
            model_lock_home: None,
            model_lock_free: Vec::new(),
            fail_register: None,
            program: None,
            register_foreign: false,
            manifest_dir_at_register: None,
            move_bundle_at_register: None,
        }
    }

    fn below_root(&self, path: &Path) {
        assert!(
            path.starts_with(&self.root),
            "{} is outside the test's folder",
            path.display()
        );
        assert!(!path.starts_with("/Applications"), "{}", path.display());
    }

    /// The install must never run (or close, or open) an app that is not
    /// proven scand's: the fake fails the test if asked to.
    #[allow(clippy::unused_self)] // a method reads naturally at the call sites
    fn ours(&self, app: &Path, what: &str) {
        if let Err(why) = bundle::prove_ours(app) {
            panic!("asked to {what} an app that is not proven scand's: {why}");
        }
    }

    /// Which version a bundle is: the echo line of its service.
    fn which(app: &Path) -> String {
        let text = fs::read_to_string(app.join(bundle::MACOS).join(bundle::SERVICE_EXE))
            .unwrap_or_default();
        text.lines()
            .find_map(|l| l.strip_prefix("echo "))
            .unwrap_or("?")
            .to_owned()
    }

    /// The events that reach launchd, the registration and the window (not
    /// the signing).
    fn service_events(&self) -> Vec<String> {
        self.events
            .iter()
            .filter(|e| !e.starts_with("sign ") && *e != "verify")
            .cloned()
            .collect()
    }

    fn signs(&self) -> Vec<String> {
        self.events
            .iter()
            .filter(|e| e.starts_with("sign "))
            .cloned()
            .collect()
    }
}

impl System for Fake {
    fn loaded(&mut self) -> Result<Agent, String> {
        self.queries += 1;
        if self.unknown {
            return Err("launchctl print ended with status 5: Input/output error".to_owned());
        }
        if self.unknown_after_bootout > 0 {
            self.unknown_after_bootout -= 1;
            return Err("launchctl print ended with a signal".to_owned());
        }
        Ok(self.loaded)
    }

    fn bootout(&mut self) -> Result<(), String> {
        self.events.push("bootout".to_owned());
        if self.fail_bootout {
            return Err("Boot-out failed: 5: Input/output error".to_owned());
        }
        self.at_bootout = fs::read(&self.service).ok();
        self.unknown_after_bootout = self.flaky_after_stop;
        if let Some(path) = &self.lease_at_bootout {
            self.held = lease::try_take(path).unwrap();
        }
        self.agents_daemon = None;
        if let Some(path) = &self.daemon_at_bootout {
            self.daemon_held = lease::try_take(path).unwrap();
        }
        if let Some(home) = &self.model_lock_home {
            self.model_lock_free
                .push(("bootout", crate::models::model_lock_free(home)));
        }
        self.loaded = Agent::Absent;
        Ok(())
    }

    fn quit_app(&mut self, app: &Path) -> Result<(), String> {
        self.below_root(app);
        self.ours(app, "quit");
        self.events.push("quit".to_owned());
        Ok(())
    }

    fn open_app(&mut self, app: &Path) -> Result<(), String> {
        self.below_root(app);
        self.ours(app, "open");
        let which = Self::which(app);
        self.events.push(format!("open {which}"));
        if self.fail_open {
            self.fail_open = false;
            return Err("LSOpenURLsWithRole() failed with error -10810".to_owned());
        }
        Ok(())
    }

    fn register(&mut self, app: &Path) -> Result<String, String> {
        self.below_root(app);
        self.ours(app, "register");
        let which = Self::which(app);
        self.events.push(format!("register {which}"));
        if let Some((from, to)) = self.move_bundle_at_register.take() {
            fs::rename(from, to).unwrap();
        }
        if let Some(why) = self.fail_register.take() {
            return Err(why);
        }
        if let Some(manifest) = self.manifest_dir_at_register.take() {
            fs::remove_file(&manifest).unwrap();
            fs::create_dir(&manifest).unwrap();
            fs::write(manifest.join("x"), "").unwrap();
        }
        if self.other_loads_at_open {
            self.other_loads_at_open = false;
            self.loaded = Agent::Running(999);
            self.program = Some(PathBuf::from("/elsewhere/Other.app/Contents/MacOS/scand"));
            return Err("Operation not permitted".to_owned());
        }
        if self.register_foreign {
            self.register_foreign = false;
            self.loaded = Agent::Running(777);
            self.program = Some(PathBuf::from("/elsewhere/Other.app/Contents/MacOS/scand"));
            return Ok("registered".to_owned());
        }
        self.loaded = if self.starts_dead || self.approval {
            self.starts_dead = false;
            Agent::Loaded
        } else {
            Agent::Running(4242)
        };
        self.program = Some(app.join(bundle::MACOS).join(bundle::SERVICE_EXE));
        Ok(if self.approval {
            "requiresApproval"
        } else {
            "registered"
        }
        .to_owned())
    }

    fn registration(&mut self, app: &Path) -> Result<String, String> {
        self.below_root(app);
        self.ours(app, "registration");
        self.events.push("registration".to_owned());
        Ok(if self.approval {
            "requiresApproval"
        } else {
            "enabled"
        }
        .to_owned())
    }

    fn unregister(&mut self, app: &Path) -> Result<(), String> {
        self.below_root(app);
        self.ours(app, "unregister");
        self.events.push("unregister".to_owned());
        Ok(())
    }

    fn job_program(&mut self) -> Result<Option<PathBuf>, String> {
        if self.unknown {
            return Err("launchctl print ended with status 5".to_owned());
        }
        Ok(match self.loaded {
            Agent::Absent => None,
            _ => self.program.clone(),
        })
    }

    fn forget_preferences(&mut self, domain: &str) -> Result<(), String> {
        self.events.push(format!("forget {domain}"));
        Ok(())
    }

    fn identities(&mut self) -> Result<Vec<Identity>, String> {
        if self.keychain_fails {
            return Err("security: SecKeychainSearchCopyNext: keychain locked".to_owned());
        }
        Ok(self.identities.clone())
    }

    fn sign(
        &mut self,
        path: &Path,
        identity: Option<&str>,
        identifier: &str,
    ) -> Result<(), String> {
        self.below_root(path);
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        self.events.push(format!(
            "sign {name} as {identifier} with {}",
            identity.unwrap_or("adhoc")
        ));
        if let Some(home) = &self.model_lock_home {
            self.model_lock_free
                .push(("sign", crate::models::model_lock_free(home)));
        }
        Ok(())
    }

    fn verify(&mut self, app: &Path) -> Result<(), String> {
        self.below_root(app);
        self.events.push("verify".to_owned());
        if self.fail_verify {
            return Err("a sealed resource is missing or invalid".to_owned());
        }
        Ok(())
    }
}

struct Rig {
    scratch: Scratch,
    home: PathBuf,
    build: PathBuf,
    engines: PathBuf,
    layout: Layout,
    fake: Fake,
}

fn executable(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

/// A paddle model's files in `dir` (enough for a configuration naming it to
/// load, not the pinned files).
fn paddle_model(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    for file in ["config.json", "preprocessor_config.json", "tokenizer.json"] {
        fs::write(dir.join(file), "{}").unwrap();
    }
    let mut weights = 2u64.to_le_bytes().to_vec();
    weights.extend_from_slice(b"{}weights");
    fs::write(dir.join("model.safetensors"), weights).unwrap();
}

/// A private configuration with `text` (its folder made owner only).
fn configuration(layout: &Layout, text: &str) {
    fs::create_dir_all(&layout.support).unwrap();
    fs::set_permissions(&layout.support, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(&layout.config, text).unwrap();
    fs::set_permissions(&layout.config, fs::Permissions::from_mode(0o600)).unwrap();
}

fn identity(hash: char, name: &str) -> Identity {
    Identity {
        hash: hash.to_string().repeat(40),
        name: name.to_owned(),
    }
}

fn rig() -> Rig {
    let scratch = Scratch::new("install");
    let home = scratch.path("home");
    fs::create_dir(&home).unwrap();
    let build = scratch.path("build");
    fs::create_dir(&build).unwrap();
    executable(&build.join("scand"), "#!/bin/sh\necho scand one\n");
    executable(&build.join("scand-apple-name"), "#!/bin/sh\n");
    executable(&build.join("scand-app"), "#!/bin/sh\necho the window\n");
    executable(
        &build.join("scand-progress"),
        "#!/bin/sh\necho the helper\n",
    );
    fs::write(build.join("Scand.icns"), b"icns-bytes").unwrap();
    let engines = scratch.path("engines-build");
    fs::create_dir(&engines).unwrap();
    executable(&engines.join("paddle-serve"), "#!/bin/sh\n");
    executable(&engines.join("ovis-serve"), "#!/bin/sh\n");
    let layout = Layout::new(&home, &home.join("Applications"));
    let fake = Fake::new(scratch.path(""), layout.service());
    Rig {
        scratch,
        home,
        build,
        engines,
        layout,
        fake,
    }
}

impl Rig {
    /// Install options: the programs without the engines, the real
    /// installation played (launchd), short waits, the bundle below the
    /// test's home.
    fn options(&self) -> Options {
        Options {
            from: self.build.clone(),
            engines: Vec::new(),
            sign: Sign::Auto,
            start: true,
            dry_run: false,
            home: self.home.clone(),
            launchd: true,
            applications: self.layout.applications.clone(),
            models: None,
            pinned: crate::models::manifest::pinned(),
            model_env: false,
            waits: Waits {
                lease: Duration::from_millis(300),
                start: Duration::from_millis(300),
                settle: Duration::from_millis(5),
                stop: Some(Duration::from_secs(2)),
            },
            real_home: None,
        }
    }

    fn uninstall_options(&self) -> UninstallOptions {
        UninstallOptions {
            purge: false,
            dry_run: false,
            home: self.home.clone(),
            launchd: true,
            applications: self.layout.applications.clone(),
            lease_wait: Duration::from_millis(300),
            real_home: None,
        }
    }

    fn install(&mut self, opts: &Options) -> Result<String, String> {
        let mut out = Vec::new();
        install(opts, &mut self.fake, &mut out).map(|()| String::from_utf8(out).unwrap())
    }

    fn uninstall(&mut self, opts: &UninstallOptions) -> Result<String, String> {
        let mut out = Vec::new();
        uninstall(opts, &mut self.fake, &mut out).map(|()| String::from_utf8(out).unwrap())
    }

    fn status(&mut self) -> String {
        let mut out = Vec::new();
        status(
            &self.home,
            true,
            &self.layout.applications,
            &mut self.fake,
            &mut out,
        );
        String::from_utf8(out).unwrap()
    }

    fn installed_text(&self) -> String {
        fs::read_to_string(self.layout.service()).unwrap()
    }

    fn spool(&self) -> PathBuf {
        self.layout.support.join("spool")
    }

    /// A new build of `scand`.
    fn rebuild(&self, text: &str) {
        executable(&self.build.join("scand"), text);
    }

    /// What is in the Applications folder (none if it is not there): only
    /// `Scand.app`, no staged or kept copy.
    fn applications(&self) -> Vec<String> {
        if self.layout.applications.exists() {
            self.scratch.names_in(&self.layout.applications)
        } else {
            Vec::new()
        }
    }

    fn log_file(&self) -> PathBuf {
        fs::create_dir_all(&self.layout.log_dir).unwrap();
        self.layout.log_file()
    }
}

// ---- install --------------------------------------------------------------------------------------

#[test]
fn a_first_install_makes_the_app_links_the_command_and_opens_it_once() {
    let mut r = rig();
    let out = r.install(&r.options()).unwrap();
    let l = &r.layout;
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    // Every member, with its mode, and nothing else.
    let app = &l.bundle;
    for (rel, mode) in [
        ("Contents/MacOS/scand-app", 0o755),
        ("Contents/MacOS/scand", 0o755),
        ("Contents/MacOS/scand-apple-name", 0o755),
        ("Contents/Info.plist", 0o644),
        ("Contents/PkgInfo", 0o644),
        ("Contents/Resources/Scand.icns", 0o644),
        (
            "Contents/Library/LaunchAgents/com.rungie.scand.plist",
            0o644,
        ),
        (
            "Contents/Helpers/scand Progress.app/Contents/MacOS/scand-progress",
            0o755,
        ),
        (
            "Contents/Helpers/scand Progress.app/Contents/Info.plist",
            0o644,
        ),
    ] {
        let meta = fs::symlink_metadata(app.join(rel)).unwrap();
        assert!(meta.is_file(), "{rel}");
        assert_eq!(meta.mode() & 0o777, mode, "{rel}");
    }
    assert!(bundle::check(app).unwrap().is_empty());
    // The command link, into the app.
    assert!(
        fs::symlink_metadata(&l.link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read_link(&l.link).unwrap(), l.service());
    assert_eq!(r.applications(), ["Scand.app"], "no staged copy is left");
    assert_eq!(r.scratch.names_in(&l.bin), ["scand"]);
    assert_eq!(
        fs::metadata(&l.support).unwrap().permissions().mode() & 0o777,
        0o700
    );
    // A configuration: no engines installed, so no readers and no address.
    assert_eq!(fs::read_to_string(&l.config).unwrap().trim(), "{}");
    assert_eq!(
        fs::metadata(&l.config).unwrap().permissions().mode() & 0o777,
        0o600
    );
    // Nothing in ~/Library/LaunchAgents: the job is in the app.
    assert!(!r.home.join("Library/LaunchAgents").exists());
    // Signed inside out, verified, then registered through the app, and its
    // window opened once (no window of an earlier version to close).
    assert_eq!(
        r.fake.service_events(),
        ["register scand one", "open scand one"]
    );
    assert_eq!(r.fake.events.last().unwrap(), "open scand one");
    let verify = r.fake.events.iter().position(|e| e == "verify").unwrap();
    assert_eq!(verify, r.fake.signs().len());
    assert!(out.contains("running, process 4242"), "{out}");
    assert!(out.contains(&l.log_file().display().to_string()), "{out}");
    assert!(out.contains("tail -f"), "{out}");
    assert!(out.contains("Local Network"), "{out}");
    assert!(out.contains("signed ad hoc"), "{out}");
    assert!(
        out.contains("delete Scand from the Applications folder"),
        "{out}"
    );
    // The manifest: a private regular file with the tree hash.
    let meta = fs::symlink_metadata(&l.manifest).unwrap();
    assert!(meta.is_file());
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&l.manifest).unwrap()).unwrap();
    assert_eq!(
        manifest["tree"],
        serde_json::json!(bundle::tree_hash(app).unwrap())
    );
    assert_eq!(manifest["bundle"], app.to_string_lossy().as_ref());
    assert!(
        manifest["made_from"]["Contents/MacOS/scand"].is_string(),
        "{manifest}"
    );
}

#[test]
fn installing_twice_changes_nothing_the_second_time() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let before = fs::metadata(r.layout.service()).unwrap().ino();
    r.fake.events.clear();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert_eq!(fs::metadata(r.layout.service()).unwrap().ino(), before);
}

#[test]
fn every_install_and_update_says_what_the_configuration_does_with_notices_and_progress() {
    let mut r = rig();
    // A first install writes `{}`: failure-only notices, progress on.
    let defaults = [
        "Notifications: failure notices only, without document names (\"notify\": false turns \
         them off)",
        "Progress:      on: an item in the menu bar while a scan runs (\"progress\": false turns \
         it off)",
    ];
    let out = r.install(&r.options()).unwrap();
    for line in defaults {
        assert!(out.contains(line), "{line}\n{out}");
    }
    // Up to date, and a real update: the same statement.
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
    for line in defaults {
        assert!(out.contains(line), "{line}\n{out}");
    }
    r.rebuild("#!/bin/sh\necho scand two\n");
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
    for line in defaults {
        assert!(out.contains(line), "{line}\n{out}");
    }
    // The owner's settings, read from the file and never rewritten.
    for (text, notices, progress) in [
        (
            r#"{"notify": false, "progress": false}"#,
            "Notifications: off (remove \"notify\", or set it to \"failures\", for failure \
             notices)",
            "Progress:      off (remove \"progress\" to turn it on)",
        ),
        (
            r#"{"notify": true}"#,
            "Notifications: the full notices, with document names, and a failure notice where \
             none of them tells (remove \"notify\", or set it to \"failures\", for failure \
             notices only)",
            "Progress:      on:",
        ),
        (
            r#"{"notify": "failures", "progress": true}"#,
            defaults[0],
            "Progress:      on:",
        ),
    ] {
        configuration(&r.layout, text);
        let out = r.install(&r.options()).unwrap();
        assert!(out.contains(notices), "{text}: {out}");
        assert!(out.contains(progress), "{text}: {out}");
        assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), text);
    }
    // A build without the menu bar helper: progress is on, and the
    // statement says that no item will show.
    fs::remove_file(r.build.join("scand-progress")).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("no menu bar item"), "{out}");
    assert!(
        out.contains("Progress:      on, but this build has no menu bar helper"),
        "{out}"
    );
    assert!(!r.layout.bundle.join(bundle::HELPER_APP).exists());
}

#[test]
fn up_to_date_needs_the_configuration_the_link_and_the_installed_tree_as_recorded() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    // The configuration was deleted: it is written again.
    fs::remove_file(&r.layout.config).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
    assert!(r.layout.config.is_file());
    assert!(out.contains("written now"), "{out}");
    // The installed service was changed: the app is no longer the one the
    // record holds, so it is neither replaced nor run, and stays as it is.
    fs::write(r.layout.service(), "#!/bin/sh\necho tampered\n").unwrap();
    r.fake.events.clear();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("differ from scand's install record"), "{err}");
    assert!(err.contains("nothing was changed"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho tampered\n");
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    fs::write(r.layout.service(), "#!/bin/sh\necho scand one\n").unwrap();
    // Not executable any more: the same.
    fs::set_permissions(r.layout.service(), fs::Permissions::from_mode(0o644)).unwrap();
    assert!(r.install(&r.options()).is_err());
    fs::set_permissions(r.layout.service(), fs::Permissions::from_mode(0o755)).unwrap();
    // The command link gone: installed again.
    fs::remove_file(&r.layout.link).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
    assert_eq!(fs::read_link(&r.layout.link).unwrap(), r.layout.service());
    // Now it is.
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
}

#[test]
fn an_unusable_configuration_is_refused_before_anything_changes() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.fake.events.clear();
    fs::write(&r.layout.config, "{\"dpi\": 123}").unwrap();
    // Even with nothing else to do.
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not usable") && err.contains("dpi"), "{err}");
    r.rebuild("#!/bin/sh\necho scand two\n");
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("nothing was changed"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
}

#[test]
fn an_update_stops_the_old_service_and_swaps_the_app_in_one_step() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let old_inode = fs::metadata(&r.layout.bundle).unwrap().ino();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.install(&r.options()).unwrap();
    assert_eq!(
        r.fake.service_events(),
        ["bootout", "quit", "register scand two", "open scand two"]
    );
    // While the old service stopped, the old program was still in place.
    assert_eq!(
        r.fake.at_bootout.as_deref(),
        Some(&b"#!/bin/sh\necho scand one\n"[..])
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    // A new folder took the old one's place; the old one is gone.
    assert_ne!(fs::metadata(&r.layout.bundle).unwrap().ino(), old_inode);
    assert_eq!(r.applications(), ["Scand.app"]);
    assert_eq!(r.scratch.names_in(&r.layout.bin), ["scand"]);
}

#[test]
fn a_service_that_cannot_be_stopped_leaves_the_old_app_in_place() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.fail_bootout = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be stopped"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(r.applications(), ["Scand.app"]);
}

#[test]
fn an_unknown_launchd_state_stops_every_command_before_it_changes_anything() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.unknown = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("cannot tell"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("cannot tell"), "{err}");
    assert!(r.layout.service().exists());
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    let text = r.status();
    assert!(text.contains("Service:       unknown"), "{text}");
}

#[test]
fn an_unclear_answer_after_the_stop_is_not_taken_for_stopped() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    // launchd cannot say, twice, after the stop: the install asks again
    // until it says the service is gone.
    r.fake.flaky_after_stop = 2;
    r.fake.queries = 0;
    let at_bootout = |events: &[String]| events.iter().filter(|e| *e == "bootout").count();
    r.install(&r.options()).unwrap();
    assert_eq!(at_bootout(&r.fake.events), 1);
    // One before the stop, two unclear, one clear, then the start's.
    assert!(r.fake.queries >= 4, "{}", r.fake.queries);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    // Never clear within the wait: nothing is replaced.
    r.rebuild("#!/bin/sh\necho scand three\n");
    r.fake.flaky_after_stop = 1000;
    let mut opts = r.options();
    opts.waits.stop = Some(Duration::from_millis(600));
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("not seen stopped"), "{err}");
    assert!(
        err.contains("the app, the configuration and the command link were not replaced"),
        "{err}"
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    assert_eq!(r.applications(), ["Scand.app"]);
}

#[test]
fn a_start_that_is_not_seen_running_swaps_the_old_app_back_and_opens_it() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let old_inode = fs::metadata(&r.layout.bundle).unwrap().ino();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.starts_dead = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not seen running"), "{err}");
    assert!(
        err.contains("put back") && err.contains("registered again"),
        "{err}"
    );
    // The new job (scand's label, the program in the bundle just
    // installed) is booted out before the old one is registered again.
    assert_eq!(
        r.fake.service_events(),
        [
            "bootout",
            "quit",
            "register scand two",
            "registration",
            "bootout",
            "register scand one"
        ]
    );
    // The very folder of the old app is back in place; the new one is gone.
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(fs::metadata(&r.layout.bundle).unwrap().ino(), old_inode);
    assert_eq!(r.applications(), ["Scand.app"]);
    assert_eq!(fs::read_link(&r.layout.link).unwrap(), r.layout.service());
    assert_eq!(r.scratch.names_in(&r.layout.bin), ["scand"]);
    // The manifest still records the previous app: the next install tries
    // again.
    r.fake.events.clear();
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
}

#[test]
fn a_window_that_cannot_be_opened_is_only_a_warning() {
    // The registration does not depend on `open`: the new version runs, and
    // the window's failure is said.
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.fail_open = true;
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("window could not be opened"), "{out}");
    assert!(out.contains("running, process 4242"), "{out}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    assert_eq!(
        r.fake.service_events(),
        ["bootout", "quit", "register scand two", "open scand two"]
    );
}

#[test]
fn a_registration_that_times_out_puts_the_previous_version_back() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let old_inode = fs::metadata(&r.layout.bundle).unwrap().ino();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.fail_register = Some(
        "scand-app --register-service did not end within 20 s (killed; taken as a failure)"
            .to_owned(),
    );
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be registered"), "{err}");
    assert!(err.contains("did not end within"), "{err}");
    assert!(
        err.contains("what was installed before was put back"),
        "{err}"
    );
    // Nothing of the new version's is booted out (it never registered), and
    // the old version is registered again.
    assert_eq!(
        r.fake.service_events(),
        [
            "bootout",
            "quit",
            "register scand two",
            "register scand one"
        ]
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(fs::metadata(&r.layout.bundle).unwrap().ino(), old_inode);
    assert_eq!(r.applications(), ["Scand.app"]);
}

#[test]
fn a_first_install_whose_start_fails_leaves_nothing_behind() {
    let mut r = rig();
    r.fake.starts_dead = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not seen running"), "{err}");
    // The job it registered is unregistered before the app goes.
    assert_eq!(
        r.fake.service_events(),
        [
            "register scand one",
            "registration",
            "bootout",
            "unregister"
        ]
    );
    assert!(!r.layout.bundle.exists());
    assert!(r.applications().is_empty());
    assert!(fs::symlink_metadata(&r.layout.link).is_err());
    assert!(!r.layout.config.exists());
    assert!(!r.layout.manifest.exists());
}

#[test]
fn a_registration_waiting_for_approval_keeps_the_new_version_and_says_what_to_turn_on() {
    let mut r = rig();
    r.fake.approval = true;
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("waits for your approval"), "{out}");
    assert!(out.contains("Login Items"), "{out}");
    assert!(out.contains("registered, not running yet"), "{out}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert!(r.layout.manifest.is_file());
    assert!(!r.fake.events.iter().any(|e| e == "unregister"));
}

#[test]
fn a_failed_start_never_boots_out_a_service_this_install_did_not_start() {
    // The registration fails because a service is loaded by then (not by
    // this install): the error handler leaves it alone.
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.other_loads_at_open = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be registered"), "{err}");
    assert_eq!(
        r.fake.events.iter().filter(|e| *e == "bootout").count(),
        1,
        "only the stop of the old service: {:?}",
        r.fake.events
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    // Registered, but the job that runs under scand's label is another
    // program (not the one in the bundle just installed): never taken for
    // started, never booted out.
    r.fake.events.clear();
    r.fake.loaded = Agent::Running(4242);
    r.fake.program = Some(r.layout.service());
    r.fake.register_foreign = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not seen running"), "{err}");
    assert!(err.contains("runs under scand's label, but not"), "{err}");
    assert_eq!(
        r.fake.events.iter().filter(|e| *e == "bootout").count(),
        1,
        "only the stop of the old service: {:?}",
        r.fake.events
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
}

#[test]
fn a_bundle_that_does_not_verify_is_never_put_in_place() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.fail_verify = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("does not verify"), "{err}");
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(r.applications(), ["Scand.app"]);
}

#[test]
fn a_record_that_cannot_be_written_after_the_start_leaves_the_new_version_running() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    // Once the new version is registered, the manifest's name is taken by a
    // folder that is not empty: the record cannot be renamed into place.
    r.fake.manifest_dir_at_register = Some(r.layout.manifest.clone());
    r.fake.events.clear();
    let err = r.install(&r.options()).unwrap_err();
    assert!(
        err.contains("the new version runs (process 4242)")
            && err.contains("run the install again"),
        "{err}"
    );
    assert_eq!(
        r.fake.service_events(),
        ["bootout", "quit", "register scand two", "open scand two"],
        "not rolled back"
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    assert_eq!(r.applications(), ["Scand.app"], "no old copy is left");
}

#[test]
fn a_second_install_or_uninstall_is_refused_while_one_runs() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    // Another install or uninstall holds the command lock.
    let held = crate::models::command_lock(&r.home).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(
        err.contains("another scand install or uninstall is running"),
        "{err}"
    );
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(
        err.contains("another scand install or uninstall is running"),
        "{err}"
    );
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    // A dry run takes no lock.
    let mut opts = r.options();
    opts.dry_run = true;
    r.install(&opts).unwrap();
    drop(held);
    r.install(&r.options()).unwrap();
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
}

#[test]
fn an_uninstall_with_no_support_folder_still_takes_the_model_lock() {
    // An install may be about to make the folder: the uninstall waits for
    // nobody and removes nothing it would make.
    let mut r = rig();
    assert!(!r.layout.support.exists());
    let model_lock = crate::models::begin_uninstall(&r.home, false)
        .unwrap()
        .unwrap();
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(
        err.contains("another scand install or uninstall is running"),
        "{err}"
    );
    drop(model_lock);
    r.uninstall(&r.uninstall_options()).unwrap();
}

#[test]
fn an_applications_folder_that_cannot_be_written_stops_the_install_with_no_fallback() {
    let mut r = rig();
    fs::create_dir(&r.layout.applications).unwrap();
    fs::set_permissions(&r.layout.applications, fs::Permissions::from_mode(0o555)).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    fs::set_permissions(&r.layout.applications, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(err.contains("cannot be written"), "{err}");
    assert!(err.contains("never asks for administrator"), "{err}");
    assert!(err.contains("nothing was changed"), "{err}");
    assert!(r.applications().is_empty());
    assert!(!r.layout.support.exists(), "no other place is used");
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    // A dry run only reads it.
    fs::set_permissions(&r.layout.applications, fs::Permissions::from_mode(0o555)).unwrap();
    let mut opts = r.options();
    opts.dry_run = true;
    let out = r.install(&opts);
    fs::set_permissions(&r.layout.applications, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(out.unwrap().contains("Dry run"));
}

#[test]
fn an_installed_app_that_is_a_link_or_holds_what_scand_did_not_make_is_refused() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    // A file of someone else's inside the app.
    let stray = r.layout.bundle.join("Contents/Resources/notes.txt");
    fs::write(&stray, "mine").unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(
        err.contains("did not make") && err.contains("notes.txt"),
        "{err}"
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    // The uninstall keeps the whole app (it is no longer the one the record
    // holds), and says so; its window is not closed (not proven the one
    // installed), the job is still unregistered through it (proven scand's).
    r.fake.events.clear();
    let out = r.uninstall(&r.uninstall_options()).unwrap();
    assert!(out.contains("not removed"), "{out}");
    assert!(out.contains("differ from scand's install record"), "{out}");
    assert_eq!(fs::read_to_string(&stray).unwrap(), "mine");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(r.fake.events, ["bootout", "unregister"]);
    fs::remove_file(&stray).unwrap();
    // An app that is a link to another folder: refused, the other folder
    // untouched.
    fs::remove_dir_all(&r.layout.bundle).unwrap();
    let elsewhere = r.scratch.path("elsewhere.app");
    fs::create_dir(&elsewhere).unwrap();
    fs::write(elsewhere.join("keep"), "keep").unwrap();
    std::os::unix::fs::symlink(&elsewhere, &r.layout.bundle).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not a folder"), "{err}");
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("not a folder"), "{err}");
    assert_eq!(fs::read_to_string(elsewhere.join("keep")).unwrap(), "keep");
}

/// Two made-up models named as the engines, with the files their readers
/// check (not the pinned ones), in a manifest of their own: what a fake
/// local source (LM Studio's folder below the test's home) provides.
fn engine_models() -> &'static [crate::models::manifest::PinnedModel] {
    let mut weights = 2u64.to_le_bytes().to_vec();
    weights.extend_from_slice(b"{}weights");
    let file = |path: &str, bytes: &[u8]| {
        let mut h = crate::models::Hasher::new();
        h.update(bytes);
        let sha = h.hex();
        serde_json::json!({"path": path, "size": bytes.len(), "sha256": sha, "blob": sha})
    };
    let model = |name: &str, n: u8, files: &[&str]| {
        let mut list: Vec<serde_json::Value> = files.iter().map(|f| file(f, b"{}")).collect();
        list.push(file("model.safetensors", &weights));
        serde_json::json!({
            "name": name,
            "repo": format!("test/{name}-model"),
            "revision": format!("{n}").repeat(40),
            "licence": "Apache-2.0",
            "files": list,
        })
    };
    let text = serde_json::json!({ "models": [
        model("paddle", 1, &["config.json", "preprocessor_config.json", "tokenizer.json"]),
        model("ovis", 2, &["config.json", "tokenizer.json"]),
    ]})
    .to_string();
    Box::leak(
        crate::models::manifest::parse(&text)
            .unwrap()
            .into_boxed_slice(),
    )
}

/// The configuration the installed daemon loads: the engine servers beside
/// itself in the app.
fn installed_daemon_config(r: &Rig) -> Result<crate::config::Config, String> {
    let mut flags = super::no_flags();
    flags.flags.engine_dir = Some(r.layout.engine_dir());
    crate::config::load(&flags, Some(&r.home)).map_err(|e| e.to_string())
}

#[test]
fn a_first_install_writes_the_default_configuration_and_provides_its_models() {
    // No configuration: the install writes one with both engine readers (no
    // engine folder: the servers are beside the service in the app; no
    // scanner address), and provides their models from a copy found on this
    // Mac, as `./install.sh --home DIR --no-download` would.
    let mut r = rig();
    let models = engine_models();
    for m in models {
        in_lm_studio(&r.home, m);
    }
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    opts.models = Some(crate::models::Download::No);
    opts.pinned = models;
    opts.launchd = false;
    opts.sign = Sign::Off;
    let out = r.install(&opts).unwrap();
    assert!(out.contains("written now with the engine readers"), "{out}");
    let config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&r.layout.config).unwrap()).unwrap();
    assert_eq!(
        config,
        serde_json::json!({ "readers": ["engine:paddle", "engine:ovis"] })
    );
    for name in ["paddle-serve", "ovis-serve"] {
        assert!(r.layout.engine_dir().join(name).is_file(), "{name}");
    }
    for m in models {
        let dir = crate::models::models_dir(&r.home).join(&m.name);
        assert!(dir.join(crate::models::RECORD).is_file(), "{out}");
    }
    assert!(!r.home.join(".cache").exists(), "nothing downloaded");
    // The installed daemon loads it below the home: the engines in the app,
    // the models in their default folders.
    installed_daemon_config(&r).unwrap();
    // Again: nothing changed, models included.
    let again = r.install(&opts).unwrap();
    assert!(again.contains("up to date: nothing changed"), "{again}");
}

#[test]
fn an_earlier_versions_folder_with_no_service_installs_and_keeps_its_configuration() {
    // The first install on a Mac that ran `scand daemon` by hand: no agent,
    // a configuration, a certificate pin and a spool with an unpublished
    // job from earlier versions, engine servers named in a build folder.
    let mut r = rig();
    let old_engines = r.scratch.path("checkout-engines");
    fs::create_dir(&old_engines).unwrap();
    executable(&old_engines.join("paddle-serve"), "#!/bin/sh\n");
    let model = r.scratch.path("lm-studio-paddle");
    paddle_model(&model);
    let config = serde_json::json!({
        "readers": [format!("engine:paddle#{}", model.display())],
        "engine_dir": old_engines,
        "dpi": 300,
    })
    .to_string();
    configuration(&r.layout, &config);
    let spool = r.layout.support.join("spool");
    let job = spool.join("20250101-120000-1");
    fs::create_dir_all(&job).unwrap();
    fs::set_permissions(&spool, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(job.join("side-0001.jpg"), b"pages").unwrap();
    let pin = r.layout.support.join("escl-pin.json");
    fs::write(&pin, "{}").unwrap();
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    // The model step runs as in the real command: the configured readers
    // name their own folders, so none of scand's is needed.
    opts.models = Some(crate::models::Download::No);

    let out = r.install(&opts).unwrap();
    assert!(out.contains("Models (pinned"), "{out}");
    assert_eq!(
        r.fake.service_events(),
        ["register scand one", "open scand one"],
        "nothing was stopped"
    );
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), config);
    assert!(out.contains("yours, unchanged"), "{out}");
    assert!(job.join("side-0001.jpg").is_file() && pin.is_file());
    assert!(out.contains("ran `scand daemon` by hand"), "{out}");
    let again = r.install(&opts).unwrap();
    assert!(again.contains("up to date: nothing changed"), "{again}");
    assert!(!again.contains("by hand"), "{again}");

    // The configuration an earlier version's install wrote names its engine
    // folder: refused before anything changes, saying to remove the key.
    let mut r = rig();
    let old = serde_json::json!({
        "readers": [format!("engine:paddle#{}", model.display())],
        "engine_dir": r.layout.support.join("engines"),
    })
    .to_string();
    configuration(&r.layout, &old);
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("remove \"engine_dir\""), "{err}");
    assert!(err.contains("inside Scand.app"), "{err}");
    assert!(r.fake.service_events().is_empty() && !r.layout.bundle.exists());
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), old);
    // With the model step: refused before it, which changes nothing.
    let mut stepped = opts.clone();
    stepped.models = Some(crate::models::Download::No);
    let mut out = Vec::new();
    let err = install(&stepped, &mut r.fake, &mut out).unwrap_err();
    assert!(err.contains("remove \"engine_dir\""), "{err}");
    assert!(err.contains("nothing was changed"), "{err}");
    let out = String::from_utf8(out).unwrap();
    assert!(
        !out.contains("Models (pinned"),
        "the model step did not run: {out}"
    );
    assert!(!crate::models::models_dir(&r.home).exists());
    // One with engine readers and no engine_dir is fine: the installed
    // daemon finds the servers beside itself in the app.
    let none = serde_json::json!({
        "readers": [format!("engine:paddle#{}", model.display())],
    })
    .to_string();
    configuration(&r.layout, &none);
    r.install(&opts).unwrap();
    installed_daemon_config(&r).unwrap();
}

#[test]
fn a_scan_in_progress_is_waited_for_and_never_cut_off() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    // A worker holds the lease the whole time: the service is not even
    // stopped, and nothing changes.
    let held = lease::try_take(&lease::worker_lease(&r.spool()))
        .unwrap()
        .unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("still in progress"), "{err}");
    assert!(
        err.contains("it runs on") && err.contains("the service were not changed"),
        "{err}"
    );
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(r.applications(), ["Scand.app"], "the staged copy went");
    // It ends during the wait: the install goes on.
    let mut opts = r.options();
    opts.waits.lease = Duration::from_secs(10);
    let letting_go = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(1500));
        drop(held);
    });
    let out = r.install(&opts).unwrap();
    letting_go.join().unwrap();
    assert!(out.contains("waiting for it to end"), "{out}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
}

#[test]
fn a_scan_still_running_after_the_stop_keeps_the_old_app_and_opens_it_again() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    // The daemon's wait ran out: its worker still scans after the stop.
    r.fake.lease_at_bootout = Some(lease::worker_lease(&r.spool()));
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("still in progress"), "{err}");
    assert!(err.contains("the command link were not replaced"), "{err}");
    assert!(err.contains("registered again"), "{err}");
    assert_eq!(r.fake.service_events(), ["bootout", "register scand one"]);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(r.applications(), ["Scand.app"]);
}

#[test]
fn a_scan_in_the_spool_folder_the_service_started_with_is_waited_for_after_spool_dir_changed() {
    let mut r = rig();
    let first = r.scratch.path("spool-a");
    configuration(
        &r.layout,
        &serde_json::json!({ "spool_dir": first }).to_string(),
    );
    r.install(&r.options()).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&r.layout.manifest).unwrap()).unwrap();
    assert_eq!(manifest["spool"], first.to_string_lossy().as_ref());
    // spool_dir changed while the service runs with the first folder, whose
    // worker scans: install and uninstall wait for it all the same.
    fs::write(
        &r.layout.config,
        serde_json::json!({ "spool_dir": r.scratch.path("spool-b") }).to_string(),
    )
    .unwrap();
    let held = lease::try_take(&lease::worker_lease(&first))
        .unwrap()
        .unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("still in progress"), "{err}");
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("still in progress"), "{err}");
    assert!(r.layout.service().exists());
    // A configuration that does not load is said, and the recorded folder
    // is still looked at.
    fs::write(&r.layout.config, "{ not json").unwrap();
    let mut out = Vec::new();
    let err = super::uninstall(&r.uninstall_options(), &mut r.fake, &mut out).unwrap_err();
    let out = String::from_utf8(out).unwrap();
    assert!(err.contains("still in progress"), "{err}");
    assert!(out.contains("cannot be used"), "{out}");
    assert!(r.layout.service().exists());
    drop(held);
    // The kept report covers the recorded folder too, with its jobs.
    fs::create_dir(first.join("20261206-143012-ab12")).unwrap();
    let out = r.uninstall(&r.uninstall_options()).unwrap();
    assert!(
        out.contains(&format!("{} (1 job(s) not yet published", first.display())),
        "{out}"
    );
}

#[test]
fn another_daemon_on_the_spool_is_refused_before_anything_changes() {
    let mut r = rig();
    // A `scand daemon` run by hand (this process stands in for it).
    let _other = lease::try_take(&lease::daemon_lock(&r.spool()))
        .unwrap()
        .unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("another `scand daemon`"), "{err}");
    assert!(
        err.contains(&format!("process {}", std::process::id())),
        "{err}"
    );
    assert!(!r.layout.bundle.exists());
    assert!(r.applications().is_empty(), "the staged copy went");
    assert!(r.fake.service_events().is_empty());
}

#[test]
fn the_service_s_own_daemon_holding_the_lock_is_not_another() {
    /// The fake, with a daemon whose lock goes when the service stops.
    struct Ending<'a>(&'a mut Fake, Option<lease::Held>);
    impl System for Ending<'_> {
        fn loaded(&mut self) -> Result<Agent, String> {
            self.0.loaded()
        }
        fn bootout(&mut self) -> Result<(), String> {
            self.1 = None;
            self.0.bootout()
        }
        fn quit_app(&mut self, app: &Path) -> Result<(), String> {
            self.0.quit_app(app)
        }
        fn open_app(&mut self, app: &Path) -> Result<(), String> {
            self.0.open_app(app)
        }
        fn register(&mut self, app: &Path) -> Result<String, String> {
            self.0.register(app)
        }
        fn registration(&mut self, app: &Path) -> Result<String, String> {
            self.0.registration(app)
        }
        fn unregister(&mut self, app: &Path) -> Result<(), String> {
            self.0.unregister(app)
        }
        fn job_program(&mut self) -> Result<Option<PathBuf>, String> {
            self.0.job_program()
        }
        fn forget_preferences(&mut self, domain: &str) -> Result<(), String> {
            self.0.forget_preferences(domain)
        }
        fn identities(&mut self) -> Result<Vec<Identity>, String> {
            self.0.identities()
        }
        fn sign(&mut self, f: &Path, i: Option<&str>, n: &str) -> Result<(), String> {
            self.0.sign(f, i, n)
        }
        fn verify(&mut self, app: &Path) -> Result<(), String> {
            self.0.verify(app)
        }
    }
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    let pid = std::process::id();
    r.fake.loaded = Agent::Running(pid);
    let held = lease::try_take(&lease::daemon_lock(&r.spool()))
        .unwrap()
        .unwrap();
    let opts = r.options();
    let mut ending = Ending(&mut r.fake, Some(held));
    install(&opts, &mut ending, &mut Vec::new()).unwrap();
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
}

#[test]
fn a_daemon_started_by_hand_stops_install_and_uninstall_before_anything_is_replaced() {
    // With --home and with --no-start too.
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    let hand = lease::try_take(&lease::daemon_lock(&r.spool()))
        .unwrap()
        .unwrap();
    r.fake.events.clear();
    for (launchd, start) in [(false, true), (true, false)] {
        let mut opts = r.options();
        opts.launchd = launchd;
        opts.start = start;
        let err = r.install(&opts).unwrap_err();
        assert!(err.contains("another `scand daemon`"), "{err}");
        assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    }
    // The uninstall, with --purge: nothing is removed, and the held lock
    // file stays.
    let mut opts = r.uninstall_options();
    opts.purge = true;
    let err = r.uninstall(&opts).unwrap_err();
    assert!(err.contains("another `scand daemon`"), "{err}");
    assert!(r.layout.service().exists() && r.layout.config.exists());
    assert!(lease::daemon_lock(&r.spool()).is_file());
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    drop(hand);

    // One that starts while the service is stopped: nothing is replaced or
    // removed, and the old version is opened again by the install.
    r.fake.loaded = Agent::Running(4242);
    r.fake.daemon_at_bootout = Some(lease::daemon_lock(&r.spool()));
    let err = r.install(&r.options()).unwrap_err();
    assert!(
        err.contains("another `scand daemon`") && err.contains("command link were not replaced"),
        "{err}"
    );
    assert!(err.contains("registered again"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    r.fake.daemon_held = None;
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(
        err.contains("another `scand daemon`") && err.contains("nothing was removed"),
        "{err}"
    );
    assert!(r.layout.service().exists());
    r.fake.daemon_at_bootout = None;
    r.fake.daemon_held = None;

    // The service's own daemon holding the lock is not another: it goes
    // with the service.
    r.fake.loaded = Agent::Running(std::process::id());
    r.fake.agents_daemon = lease::try_take(&lease::daemon_lock(&r.spool())).unwrap();
    r.uninstall(&r.uninstall_options()).unwrap();
    assert!(!r.layout.service().exists());
}

#[test]
fn an_existing_configuration_is_never_overwritten() {
    let mut r = rig();
    let mine = "{\"dpi\": 600}\n";
    configuration(&r.layout, mine);
    let out = r.install(&r.options()).unwrap();
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), mine);
    assert!(out.contains("yours, unchanged"), "{out}");
}

#[test]
fn a_manifest_that_is_a_link_to_the_configuration_never_overwrites_it() {
    let mut r = rig();
    let mine = "{\"dpi\": 600}\n";
    configuration(&r.layout, mine);
    std::os::unix::fs::symlink(&r.layout.config, &r.layout.manifest).unwrap();
    r.install(&r.options()).unwrap();
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), mine);
    let meta = fs::symlink_metadata(&r.layout.manifest).unwrap();
    assert!(
        meta.is_file(),
        "the link was replaced by the manifest itself"
    );
    // A hard link to the configuration in the record's place: it names no
    // app, so the installed one is not proven scand's and is not replaced;
    // the configuration is not written through it either.
    fs::remove_file(&r.layout.manifest).unwrap();
    fs::hard_link(&r.layout.config, &r.layout.manifest).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("no install record"), "{err}");
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), mine);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
}

#[test]
fn the_default_configuration_names_the_installed_engines_and_no_folder() {
    let both = ["paddle-serve".to_owned(), "ovis-serve".to_owned()];
    let config = default_config(&both);
    assert_eq!(
        config,
        serde_json::json!({ "readers": ["engine:paddle", "engine:ovis"] })
    );
    assert!(config.get("scanner_address").is_none());
    assert!(config.get("engine_dir").is_none());
    assert_eq!(
        default_config(&["ovis-serve".to_owned()])["readers"],
        serde_json::json!(["engine:ovis"])
    );
    assert_eq!(default_config(&[]), serde_json::json!({}));
}

#[test]
fn engine_servers_go_into_the_app_are_kept_when_not_given_and_other_names_are_refused() {
    let mut r = rig();
    configuration(&r.layout, "{}\n");
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    r.install(&opts).unwrap();
    let paddle = r.layout.engine_dir().join("paddle-serve");
    assert!(paddle.is_file());
    // An update that names no engine keeps the installed one (signed again
    // in the new app).
    opts.engines.clear();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.install(&opts).unwrap();
    assert!(paddle.is_file());
    assert!(!r.layout.engine_dir().join("ovis-serve").exists());
    executable(&r.engines.join("evil-serve"), "#!/bin/sh\n");
    opts.engines = vec![r.engines.join("evil-serve")];
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("paddle-serve or ovis-serve"), "{err}");
}

#[test]
fn the_model_step_runs_first_and_without_consent_downloads_nothing() {
    let mut r = rig();
    let mut opts = r.options();
    opts.models = Some(crate::models::Download::No);
    opts.launchd = false;
    let out = r.install(&opts).unwrap();
    let models = out.find("Models (pinned").expect(&out);
    assert!(models < out.find("Installed").expect(&out), "{out}");
    assert!(
        out.contains("not found") && out.contains("--no-download"),
        "{out}"
    );
    assert!(r.layout.support.join("models").is_dir());
    assert!(!r.home.join(".cache").exists(), "nothing downloaded");
    // The app up to date: the model step still runs.
    let again = r.install(&opts).unwrap();
    assert!(
        again.contains("Models (pinned") && again.contains("up to date"),
        "{again}"
    );
    let mut opts = r.uninstall_options();
    opts.launchd = false;
    let out = r.uninstall(&opts).unwrap();
    assert!(!r.layout.support.join("models").exists());
    assert!(out.contains("never touched"), "{out}");
}

#[test]
fn engine_readers_without_their_models_stop_the_install_before_the_app() {
    let mut r = rig();
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    opts.models = Some(crate::models::Download::No);
    opts.launchd = false;
    let why = r.install(&opts).unwrap_err();
    assert!(
        why.contains("engine:paddle and engine:ovis need their model"),
        "{why}"
    );
    assert!(!r.layout.bundle.exists() && !r.layout.config.exists());
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    // A configuration whose readers name folders of their own needs none.
    fs::create_dir_all(&r.layout.support).unwrap();
    fs::set_permissions(&r.layout.support, fs::Permissions::from_mode(0o700)).unwrap();
    let own = r.scratch.path("own-model");
    fs::write(
        &r.layout.config,
        format!(r#"{{"readers": ["engine:ovis#{}"]}}"#, own.display()),
    )
    .unwrap();
    let readers = configured_readers(&r.layout, &[]).unwrap();
    assert!(crate::reader::engine::default_model_engines(&readers).is_empty());
    assert_eq!(
        crate::reader::engine::default_model_engines(&[
            "page=engine:ovis".to_owned(),
            "engine:paddle".to_owned(),
            "engine:ovis".to_owned(),
            "lmstudio:x".to_owned(),
        ]),
        ["ovis", "paddle"]
    );
}

#[test]
fn launchd_that_cannot_say_or_a_broken_configuration_stops_before_the_model_step() {
    let mut r = rig();
    r.fake.unknown = true;
    let mut opts = r.options();
    opts.models = Some(crate::models::Download::No);
    let why = r.install(&opts).unwrap_err();
    assert!(
        why.contains("cannot tell") && why.contains("nothing was changed"),
        "{why}"
    );
    assert!(!r.layout.support.exists(), "the model step did not run");
    // A configuration that is not JSON: refused before the models are
    // looked for (a dry run says so and goes on).
    r.fake.unknown = false;
    opts.launchd = false;
    configuration(&r.layout, "{ not json");
    let why = r.install(&opts).unwrap_err();
    assert!(
        why.contains("not usable") && why.contains("nothing was changed"),
        "{why}"
    );
    assert!(!crate::models::models_dir(&r.home).exists());
    opts.dry_run = true;
    let out = r.install(&opts).unwrap();
    assert!(out.contains("would refuse the configuration"), "{out}");
    assert!(out.contains("refuse: the configuration"), "{out}");
    assert!(!crate::models::models_dir(&r.home).exists());
}

#[test]
fn a_configuration_the_load_refuses_is_refused_before_the_model_step() {
    // Invalid UTF-8 inside a JSON string, and a configuration others may
    // write: the load refuses both, so the read before the model step does.
    let mut r = rig();
    let mut opts = r.options();
    opts.models = Some(crate::models::Download::No);
    opts.launchd = false;
    configuration(&r.layout, "");
    fs::write(&r.layout.config, b"{\"scanner_name\": \"\xff\"}").unwrap();
    let why = r.install(&opts).unwrap_err();
    assert!(why.contains("not UTF-8"), "{why}");
    assert!(!crate::models::models_dir(&r.home).exists(), "{why}");
    fs::write(&r.layout.config, "{}").unwrap();
    fs::set_permissions(&r.layout.config, fs::Permissions::from_mode(0o666)).unwrap();
    let why = r.install(&opts).unwrap_err();
    assert!(why.contains("writable by group or others"), "{why}");
    assert!(!crate::models::models_dir(&r.home).exists(), "{why}");
}

#[test]
fn a_failure_after_the_model_step_says_what_it_did_not_change() {
    // The model step ran (and made scand's model folder): the error does
    // not claim that nothing was changed.
    let mut r = rig();
    let mut opts = r.options();
    opts.models = Some(crate::models::Download::No);
    opts.launchd = false;
    configuration(
        &r.layout,
        &serde_json::json!({ "readers": [format!("engine:paddle#{}", r.scratch.path("none").display())] })
            .to_string(),
    );
    let why = r.install(&opts).unwrap_err();
    assert!(!why.contains("nothing was changed"), "{why}");
    assert!(
        why.contains(
            "the app, the configuration and the service were not changed; the models were \
             provided"
        ),
        "{why}"
    );
    // Again, with the model folder there: the models were only checked.
    let why = r.install(&opts).unwrap_err();
    assert!(why.contains("the models were checked"), "{why}");
}

#[test]
fn the_model_lock_comes_before_the_service_s_locks() {
    // The install lets go of it before it stages, signs and looks at the
    // service; the uninstall holds it while it stops the service.
    let mut r = rig();
    r.fake.identities = vec![identity('A', DEFAULT_IDENTITY)];
    r.fake.model_lock_home = Some(r.home.clone());
    let mut opts = r.options();
    opts.models = Some(crate::models::Download::No);
    opts.launchd = false;
    r.install(&opts).unwrap();
    assert!(!r.fake.model_lock_free.is_empty());
    assert!(
        r.fake
            .model_lock_free
            .iter()
            .all(|&(at, free)| at == "sign" && free),
        "{:?}",
        r.fake.model_lock_free
    );
    r.fake.model_lock_free.clear();
    r.fake.loaded = Agent::Running(77);
    r.uninstall(&r.uninstall_options()).unwrap();
    assert_eq!(r.fake.model_lock_free, [("bootout", false)]);
    assert!(crate::models::model_lock_free(&r.home), "let go at the end");
}

#[test]
fn with_home_the_configurations_engine_readers_are_checked_below_that_folder() {
    // The default model folder and `~/` are below the install's home, not
    // below `$HOME` (which the tests never change; the scratch home may be
    // anywhere, below `$HOME` too, and is never `$HOME` itself).
    let mut r = rig();
    let default = crate::models::models_dir(&r.home).join("paddle");
    configuration(
        &r.layout,
        &serde_json::json!({ "readers": ["engine:paddle", "engine:ovis#~/own-ovis"] }).to_string(),
    );
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    opts.launchd = false;
    // Neither model there: refused before anything is changed, naming the
    // folders below the install's home (paddle's, the first reader).
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains(&default.display().to_string()), "{err}");
    assert!(!r.layout.bundle.exists(), "nothing was installed");
    paddle_model(&default);
    // Then ovis's, `~/` below the install's home.
    let err = r.install(&opts).unwrap_err();
    assert!(
        err.contains(&r.home.join("own-ovis").display().to_string()),
        "{err}"
    );
    let own = r.home.join("own-ovis");
    paddle_model(&own);
    let out = r.install(&opts).unwrap();
    assert!(out.contains("yours, unchanged"), "{out}");
    assert!(r.layout.engine_dir().join("ovis-serve").is_file());
    // The commands it names act on that folder too.
    assert!(
        out.contains("status --home") && out.contains("uninstall --home"),
        "{out}"
    );
    let loaded = installed_daemon_config(&r).unwrap();
    assert_eq!(loaded.home.as_deref(), Some(r.home.as_path()));
}

#[test]
fn with_home_every_hint_names_home() {
    let mut r = rig();
    let home = format!(
        " --home {}",
        crate::agent::shell_quote(&r.home.to_string_lossy())
    );
    let mut opts = r.options();
    opts.launchd = false;
    // The models declined: the warning's fix.
    opts.models = Some(crate::models::Download::No);
    let out = r.install(&opts).unwrap();
    assert!(
        out.contains(&format!("./install.sh{home} in the scand checkout again")),
        "{out}"
    );
    // An engine reader's model missing from its default folder.
    opts.models = None;
    fs::write(
        &r.layout.config,
        serde_json::json!({ "readers": ["engine:paddle"], "engine_dir": r.engines }).to_string(),
    )
    .unwrap();
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains(&format!("./install.sh{home} in")), "{err}");
    // A build that is not an executable.
    fs::set_permissions(r.build.join("scand"), fs::Permissions::from_mode(0o644)).unwrap();
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains(&format!("./install.sh{home})")), "{err}");
    // status: not installed, a model missing, a record never checked.
    fs::remove_file(&r.layout.manifest).unwrap();
    let mut out = Vec::new();
    status(
        &r.home,
        false,
        &r.layout.applications,
        &mut r.fake,
        &mut out,
    );
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains(&format!("./install.sh{home} in")), "{text}");
    let model = &crate::models::manifest::pinned()[0];
    let line = crate::models::model_status(&r.home, model, false, &home);
    assert!(line.contains(&format!("./install.sh{home} in")), "{line}");
    // Without --home, none of it.
    let line = crate::models::model_status(&r.home, model, false, "");
    assert!(line.contains("./install.sh in"), "{line}");
}

#[test]
fn an_empty_or_relative_home_is_no_home_and_tilde_slashes_stay_below_the_home() {
    let r = rig();
    for home in ["", "relative/home"] {
        let config = crate::config::Config::resolve(
            crate::config::Raw::from_json(
                r#"{"spool_dir": "/s", "out_dir": "/o", "pin_file": "/p"}"#,
            )
            .unwrap(),
            Some(Path::new(home)),
        )
        .unwrap();
        assert_eq!(config.home, None, "{home:?}");
    }
    // `~//own` is below the home, not `/own`.
    let json = serde_json::json!({
        "readers": ["engine:paddle#~//own"],
        "engine_dir": r.engines,
    })
    .to_string();
    let resolve = || {
        crate::config::Config::resolve(crate::config::Raw::from_json(&json).unwrap(), Some(&r.home))
    };
    let err = resolve().unwrap_err().to_string();
    assert!(
        err.contains(&r.home.join("own").display().to_string()),
        "{err}"
    );
    paddle_model(&r.home.join("own"));
    resolve().unwrap();
}

#[test]
fn a_kept_configuration_naming_the_app_s_engine_folder_is_checked_with_the_staged_ones() {
    // After an uninstall the configuration stays and names the app's engine
    // folder, which is gone: the install puts the engines back.
    let mut r = rig();
    let model = r.scratch.path("paddle-model");
    paddle_model(&model);
    configuration(
        &r.layout,
        &serde_json::json!({
            "readers": [format!("engine:paddle#{}", model.display())],
            "engine_dir": r.layout.engine_dir(),
        })
        .to_string(),
    );
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    r.install(&opts).unwrap();
    r.uninstall(&r.uninstall_options()).unwrap();
    assert!(r.layout.config.exists() && !r.layout.bundle.exists());
    r.install(&opts).unwrap();
    assert!(r.layout.engine_dir().join("paddle-serve").is_file());
    // An engine the configuration names but this install neither brings
    // nor keeps is refused, naming the app's engine folder.
    r.uninstall(&r.uninstall_options()).unwrap();
    opts.engines.clear();
    let err = r.install(&opts).unwrap_err();
    assert!(
        err.contains(
            &r.layout
                .engine_dir()
                .join("paddle-serve")
                .display()
                .to_string()
        ),
        "{err}"
    );
    assert!(!err.contains("scand-engine-check"), "{err}");
    assert!(!err.contains(".new-"), "{err}");
}

#[test]
fn a_dry_run_checks_the_configuration_with_the_engines_it_would_install() {
    // A kept configuration naming the app's engine folder, before the
    // engines are there: a dry run checks it with the ones it would
    // install, and creates nothing below the home.
    let mut r = rig();
    let model = r.scratch.path("paddle-model");
    paddle_model(&model);
    configuration(
        &r.layout,
        &serde_json::json!({
            "readers": [format!("engine:paddle#{}", model.display())],
            "engine_dir": r.layout.engine_dir(),
        })
        .to_string(),
    );
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    opts.dry_run = true;
    let before = r.scratch.names_in(&r.home);
    let out = r.install(&opts).unwrap();
    assert!(!out.contains("refuse"), "{out}");
    assert_eq!(r.scratch.names_in(&r.home), before);
    // Without the engine it names, it would refuse, naming the app's engine
    // folder (not the temporary one).
    opts.engines.clear();
    let out = r.install(&opts).unwrap();
    assert!(out.contains("refuse"), "{out}");
    assert!(
        out.contains(
            &r.layout
                .engine_dir()
                .join("paddle-serve")
                .display()
                .to_string()
        ),
        "{out}"
    );
    assert!(!out.contains("scand-engine-check"), "{out}");
}

#[test]
fn the_same_engine_given_twice_is_refused_before_anything_is_staged() {
    let mut r = rig();
    let mut opts = r.options();
    let other = r.scratch.path("other");
    fs::create_dir(&other).unwrap();
    executable(&other.join("paddle-serve"), "#!/bin/sh\n");
    opts.engines = vec![r.engines.join("paddle-serve"), other.join("paddle-serve")];
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("given twice"), "{err}");
    assert!(!r.layout.support.exists());
    assert!(r.fake.events.is_empty());
}

#[test]
fn a_managed_folder_that_is_a_link_is_refused_by_install_and_uninstall() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    // `bin` made a link to another program folder.
    let other = r.scratch.path("other-bin");
    fs::create_dir(&other).unwrap();
    executable(&other.join("scand"), "#!/bin/sh\necho another scand\n");
    for name in r.scratch.names_in(&r.layout.bin) {
        fs::remove_file(r.layout.bin.join(name)).unwrap();
    }
    fs::remove_dir(&r.layout.bin).unwrap();
    std::os::unix::fs::symlink(&other, &r.layout.bin).unwrap();
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("symbolic link"), "{err}");
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("symbolic link"), "{err}");
    assert!(
        other.join("scand").exists(),
        "the other folder is untouched"
    );
    // The log folder too, for a purge.
    fs::remove_file(&r.layout.bin).unwrap();
    let logs_elsewhere = r.scratch.path("logs-elsewhere");
    fs::create_dir(&logs_elsewhere).unwrap();
    fs::write(logs_elsewhere.join("scand.log"), "not ours\n").unwrap();
    let _ = fs::remove_dir_all(&r.layout.log_dir);
    fs::create_dir_all(r.layout.log_dir.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&logs_elsewhere, &r.layout.log_dir).unwrap();
    let mut opts = r.uninstall_options();
    opts.purge = true;
    assert!(r.uninstall(&opts).unwrap_err().contains("symbolic link"));
    assert!(logs_elsewhere.join("scand.log").exists());
}

#[test]
fn scands_own_folders_writable_by_others_are_refused_by_install_and_uninstall() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let models = crate::models::models_dir(&r.home);
    for dir in [r.layout.bin.clone(), models, r.layout.log_dir.clone()] {
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o777)).unwrap();
        let err = r.uninstall(&r.uninstall_options()).unwrap_err();
        assert!(err.contains("writable by group or others"), "{err}");
        r.rebuild("#!/bin/sh\necho scand again\n");
        let err = r.install(&r.options()).unwrap_err();
        assert!(err.contains("writable by group or others"), "{err}");
        assert!(r.layout.service().is_file(), "nothing was removed");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
    }
    r.install(&r.options()).unwrap();
}

#[test]
fn a_build_without_the_name_helper_makes_an_app_without_it() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    fs::remove_file(r.build.join("scand-apple-name")).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("default name"), "{out}");
    assert!(
        !r.layout
            .bundle
            .join("Contents/MacOS/scand-apple-name")
            .exists()
    );
    // Then nothing to do.
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
}

#[test]
fn a_missing_build_is_refused_before_anything_is_touched() {
    for missing in ["scand", "scand-app", "Scand.icns"] {
        let mut r = rig();
        fs::remove_file(r.build.join(missing)).unwrap();
        let err = r.install(&r.options()).unwrap_err();
        assert!(err.contains(missing), "{err}");
        assert!(!r.layout.support.exists());
        assert!(r.applications().is_empty());
        assert!(r.fake.events.is_empty());
    }
    let mut r = rig();
    fs::remove_file(r.build.join("scand-app")).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("main program"), "{err}");
}

#[test]
fn the_default_signing_identity_signs_inside_out_with_the_hardened_runtime() {
    let mut r = rig();
    r.fake.identities = vec![
        identity('A', "Apple Development: x"),
        identity('B', DEFAULT_IDENTITY),
    ];
    configuration(&r.layout, "{}\n");
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    let out = r.install(&opts).unwrap();
    let hash = "B".repeat(40);
    let signs = r.fake.signs();
    assert_eq!(
        signs[..4],
        [
            format!("sign scand Progress.app as com.rungie.scand.progress with {hash}"),
            format!("sign scand as com.rungie.scand.service with {hash}"),
            format!("sign scand-apple-name as com.rungie.scand.scand-apple-name with {hash}"),
            format!("sign paddle-serve as com.rungie.scand.paddle-serve with {hash}"),
        ]
    );
    // The bundle last, staged under a name no other process can predict.
    assert_eq!(signs.len(), 5);
    let staged = format!("sign .Scand.app.new-{}-", std::process::id());
    assert!(
        signs[4].starts_with(&staged)
            && signs[4].ends_with(&format!(" as com.rungie.scand with {hash}")),
        "{}",
        signs[4]
    );
    assert!(out.contains("signed with \"scand local signing\""), "{out}");
    // A new identity is a change: the next install signs again, ad hoc.
    r.fake.events.clear();
    opts.sign = Sign::Off;
    r.install(&opts).unwrap();
    assert!(
        r.fake.signs().iter().all(|s| s.ends_with("with adhoc")),
        "{:?}",
        r.fake.events
    );
    assert!(r.fake.events.iter().any(|e| e == "bootout"));
}

#[test]
fn automatic_signing_says_why_it_falls_back_to_ad_hoc() {
    let mut r = rig();
    r.fake.keychain_fails = true;
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("could not be asked"), "{out}");
    assert!(out.contains("signed ad hoc"), "{out}");
    assert!(!r.fake.signs().is_empty());
    assert!(r.fake.signs().iter().all(|s| s.ends_with("with adhoc")));
    // Two identities of the default name: neither is picked.
    let mut r = rig();
    r.fake.identities = vec![
        identity('B', DEFAULT_IDENTITY),
        identity('C', DEFAULT_IDENTITY),
    ];
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("2 code-signing identities"), "{out}");
    assert!(r.fake.signs().iter().all(|s| s.ends_with("with adhoc")));
}

#[test]
fn a_named_identity_must_match_exactly_one_and_the_keychain_must_answer() {
    let mut r = rig();
    let mut opts = r.options();
    opts.sign = Sign::Identity("Nobody".to_owned());
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("Nobody"), "{err}");
    assert!(!r.layout.support.exists());
    // Two by that name: refused, with their hashes.
    r.fake.identities = vec![identity('B', "Dev"), identity('C', "Dev")];
    opts.sign = Sign::Identity("Dev".to_owned());
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains(&"C".repeat(40)), "{err}");
    // By its hash: the one.
    opts.sign = Sign::Identity("c".repeat(40));
    r.install(&opts).unwrap();
    assert!(
        r.fake.events.iter().any(|e| e.contains(&"C".repeat(40))),
        "{:?}",
        r.fake.events
    );
    // A keychain that cannot be asked is an error when signing was asked.
    let mut r = rig();
    r.fake.keychain_fails = true;
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("could not be asked"), "{err}");
}

#[test]
fn the_keychain_s_and_launchd_s_answers_are_read_strictly() {
    let listed = "  1) 0123456789ABCDEF0123456789ABCDEF01234567 \"Apple Development: A (T1)\"\n\
                  \x20 2) 89abcdef0123456789abcdef0123456789abcdef \"scand local signing\"\n\
                  \x20    2 valid identities found\n";
    assert_eq!(
        parse_identities(listed),
        vec![
            Identity {
                hash: "0123456789ABCDEF0123456789ABCDEF01234567".to_owned(),
                name: "Apple Development: A (T1)".to_owned(),
            },
            Identity {
                hash: "89ABCDEF0123456789ABCDEF0123456789ABCDEF".to_owned(),
                name: "scand local signing".to_owned(),
            },
        ]
    );
    assert!(parse_identities("     0 valid identities found\n").is_empty());
    assert_eq!(
        parse_print(Some(0), "\tstate = running\n\tpid = 501\n", ""),
        Ok(Agent::Running(501))
    );
    assert_eq!(
        parse_print(Some(0), "\tstate = waiting\n", ""),
        Ok(Agent::Loaded)
    );
    assert_eq!(
        parse_print(
            Some(113),
            "",
            "Could not find service \"com.rungie.scand\" in domain for user gui: 501"
        ),
        Ok(Agent::Absent)
    );
    assert!(parse_print(Some(5), "", "Input/output error").is_err());
    assert!(parse_print(None, "", "").is_err());
}

#[test]
fn a_home_that_is_empty_or_relative_is_refused() {
    let env = |home: Option<&str>| crate::daemon::cli::Env {
        home: home.map(PathBuf::from),
        exe: PathBuf::from("/x/scand"),
        uid: 501,
    };
    assert!(home_of(None, &env(None)).is_err());
    assert!(home_of(None, &env(Some(""))).unwrap_err().contains("empty"));
    assert!(
        home_of(None, &env(Some("relative/home")))
            .unwrap_err()
            .contains("not an absolute path")
    );
    assert_eq!(
        home_of(None, &env(Some("/Users/someone"))).unwrap(),
        (PathBuf::from("/Users/someone"), true)
    );
    // --home is resolved once, when given (links on its way followed), and
    // must exist.
    let scratch = Scratch::new("home-of");
    let real = scratch.path("real-home");
    fs::create_dir(&real).unwrap();
    std::os::unix::fs::symlink(&real, scratch.path("via-link")).unwrap();
    assert_eq!(
        home_of(Some(scratch.path("via-link")), &env(Some(""))).unwrap(),
        (real.clone(), false)
    );
    assert!(
        home_of(Some(scratch.path("missing")), &env(Some("")))
            .unwrap_err()
            .contains("must exist")
    );
    // The real installation's bundle goes to /Applications; --home's below
    // that folder.
    assert_eq!(
        super::applications_dir(Path::new("/Users/someone"), true),
        PathBuf::from("/Applications")
    );
    assert_eq!(
        super::applications_dir(Path::new("/tmp/h"), false),
        PathBuf::from("/tmp/h/Applications")
    );
}

#[test]
fn a_dry_run_changes_nothing() {
    let mut r = rig();
    let mut opts = r.options();
    opts.dry_run = true;
    let out = r.install(&opts).unwrap();
    assert!(out.contains("Dry run"), "{out}");
    assert!(
        out.contains("register the login job through Scand (scand-app --register-service)"),
        "{out}"
    );
    assert!(out.contains("sign it ad hoc"), "{out}");
    assert!(r.scratch.names_in(&r.home).is_empty());
    assert!(r.fake.events.is_empty());
}

/// The files of `model` (one of [`engine_models`]) in LM Studio's folder
/// below `home`, where the model step finds them.
fn in_lm_studio(home: &Path, model: &crate::models::manifest::PinnedModel) {
    let dir = home.join(".lmstudio/models").join(&model.repo);
    fs::create_dir_all(&dir).unwrap();
    for f in &model.files {
        let bytes = if f.path == "model.safetensors" {
            let mut w = 2u64.to_le_bytes().to_vec();
            w.extend_from_slice(b"{}weights");
            w
        } else {
            b"{}".to_vec()
        };
        fs::write(dir.join(&f.path), bytes).unwrap();
    }
}

#[test]
fn a_dry_run_on_a_fresh_mac_counts_the_models_it_would_provide() {
    // No installation and no configuration: the configuration an install
    // would write names both engine readers, whose models are not in
    // scand's folder yet. The model step finds and verifies both in LM
    // Studio's folder: the dry run does not refuse, and creates nothing.
    let mut r = rig();
    let models = engine_models();
    for m in models {
        in_lm_studio(&r.home, m);
    }
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    opts.models = Some(crate::models::Download::No);
    opts.pinned = models;
    opts.launchd = false;
    opts.sign = Sign::Off;
    opts.dry_run = true;
    let before = r.scratch.names_in(&r.home);
    let out = r.install(&opts).unwrap();
    assert!(out.contains("found in LM Studio"), "{out}");
    assert!(!out.contains("refuse"), "{out}");
    assert!(out.contains("\"engine:paddle\""), "{out}");
    assert_eq!(r.scratch.names_in(&r.home), before, "nothing created");
    assert!(!r.layout.support.exists());

    // A needed model found nowhere, with no download allowed: an install
    // would refuse the configuration, and the dry run says so, naming the
    // missing model's folder.
    let mut r = rig();
    in_lm_studio(&r.home, &models[0]);
    let out = r.install(&opts.clone_for(&r)).unwrap();
    assert!(out.contains("refuse: "), "{out}");
    let ovis = crate::models::models_dir(&r.home).join("ovis");
    assert!(out.contains(&ovis.display().to_string()), "{out}");
    assert!(
        !out.contains(
            &crate::models::models_dir(&r.home)
                .join("paddle")
                .display()
                .to_string()
        ),
        "{out}"
    );
    assert!(!r.layout.support.exists());

    // Found nowhere, but the download is agreed to (`--yes`): an install
    // would provide both, and the dry run does not refuse.
    let mut r = rig();
    let mut yes = opts.clone_for(&r);
    yes.models = Some(crate::models::Download::Yes);
    let out = r.install(&yes).unwrap();
    assert!(out.contains("dry run: not done"), "{out}");
    assert!(!out.contains("refuse"), "{out}");
    assert!(!r.layout.support.exists() && !r.home.join(".cache").exists());
}

impl Options {
    /// These options for the rig `r` (its home and build folders).
    fn clone_for(&self, r: &Rig) -> Self {
        Self {
            from: r.build.clone(),
            engines: vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")],
            home: r.home.clone(),
            applications: r.layout.applications.clone(),
            ..self.clone()
        }
    }
}

#[test]
fn with_another_home_launchd_the_registration_and_the_window_are_never_asked() {
    let mut r = rig();
    r.fake.loaded = Agent::Running(1);
    let mut opts = r.options();
    opts.launchd = false;
    let out = r.install(&opts).unwrap();
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.fake.queries, 0);
    assert!(out.contains("launchd is not used"), "{out}");
    assert!(r.layout.bundle.join("Contents/MacOS/scand").is_file());
    let mut opts = r.uninstall_options();
    opts.launchd = false;
    opts.purge = true;
    r.uninstall(&opts).unwrap();
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    assert!(!r.layout.bundle.exists());
}

// ---- uninstall --------------------------------------------------------------------------------------

#[test]
fn uninstall_unregisters_removes_the_app_and_the_link_and_keeps_the_owners_data() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let pin = r.layout.support.join("escl-pin.json");
    fs::write(&pin, "{}").unwrap();
    fs::create_dir_all(r.layout.support.join("spool/20261206-143012-ab12")).unwrap();
    fs::write(r.log_file(), "a line\n").unwrap();
    r.fake.events.clear();
    let out = r.uninstall(&r.uninstall_options()).unwrap();
    // The service stops first (a scan finishes), then the window closes and
    // the job is unregistered while the app is still there.
    assert_eq!(r.fake.events, ["bootout", "quit", "unregister"]);
    assert!(!r.layout.bundle.exists());
    assert!(r.applications().is_empty());
    assert!(fs::symlink_metadata(&r.layout.link).is_err());
    assert!(!r.layout.bin.exists());
    assert!(!r.layout.manifest.exists());
    assert!(r.layout.config.exists() && pin.exists());
    assert!(r.layout.log_file().exists());
    assert!(out.contains("not yet published"), "{out}");

    // --purge: the configuration, the pin, the logs and the preferences go;
    // a spool that holds a job stays.
    let mut opts = r.uninstall_options();
    opts.purge = true;
    r.fake.events.clear();
    r.uninstall(&opts).unwrap();
    assert_eq!(
        r.fake.events,
        [
            "forget com.rungie.scand",
            "forget com.rungie.scand.progress"
        ]
    );
    assert!(!r.layout.config.exists() && !pin.exists());
    assert!(!r.layout.log_dir.exists());
    assert!(r.layout.support.join("spool/20261206-143012-ab12").is_dir());
    // Again: nothing left to remove, still fine.
    r.uninstall(&opts).unwrap();
    // An empty spool with only its locks goes with --purge.
    fs::remove_dir(r.layout.support.join("spool/20261206-143012-ab12")).unwrap();
    drop(lease::try_take(&lease::worker_lease(&r.spool())).unwrap());
    r.uninstall(&opts).unwrap();
    assert!(!r.layout.support.exists());
}

#[test]
fn a_dry_run_uninstall_changes_nothing() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.fake.events.clear();
    let mut opts = r.uninstall_options();
    opts.dry_run = true;
    opts.purge = true;
    let out = r.uninstall(&opts).unwrap();
    assert!(out.contains("Dry run"), "{out}");
    assert!(
        out.contains(&format!("removed {}", r.layout.bundle.display())),
        "{out}"
    );
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert!(r.layout.service().is_file() && r.layout.config.is_file());
    assert_eq!(fs::read_link(&r.layout.link).unwrap(), r.layout.service());
}

#[test]
fn uninstall_waits_for_a_scan_in_progress_and_removes_nothing_while_it_runs() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.fake.events.clear();
    let held = lease::try_take(&lease::worker_lease(&r.spool()))
        .unwrap()
        .unwrap();
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("still in progress"), "{err}");
    assert!(r.fake.events.is_empty(), "the service was not stopped");
    assert!(r.layout.service().exists());
    // Still held after the stop (a worker whose daemon's wait ran out).
    drop(held);
    r.fake.lease_at_bootout = Some(lease::worker_lease(&r.spool()));
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("nothing was removed"), "{err}");
    assert!(r.layout.service().exists());
    assert!(!r.fake.events.iter().any(|e| e == "unregister"));
}

// ---- the self-uninstall's files ------------------------------------------------------------------

#[test]
fn the_self_uninstall_removes_the_link_and_record_of_its_own_app_only() {
    let mut r = rig();
    let mut opts = r.options();
    opts.models = Some(crate::models::Download::No);
    r.install(&opts).unwrap();
    let config = fs::read(&r.layout.config).unwrap();
    // Another app's path: neither the link nor the record is touched.
    let other = r.scratch.path("Other.app");
    let said = super::remove_after_self_uninstall_with(&r.home, &other, &[], true).unwrap();
    assert!(said.contains("kept"), "{said}");
    assert!(fs::symlink_metadata(&r.layout.link).is_ok());
    assert!(r.layout.manifest.is_file());
    // A managed folder that fails the uninstall's checks: nothing removed.
    fs::set_permissions(&r.layout.bin, fs::Permissions::from_mode(0o777)).unwrap();
    let why =
        super::remove_after_self_uninstall_with(&r.home, &r.layout.bundle, &[], true).unwrap_err();
    assert!(why.contains("nothing was removed"), "{why}");
    assert!(fs::symlink_metadata(&r.layout.link).is_ok());
    assert!(r.layout.manifest.is_file());
    fs::set_permissions(&r.layout.bin, fs::Permissions::from_mode(0o755)).unwrap();
    // A file of the owner's where the command link was: kept and said.
    let record = fs::read(&r.layout.manifest).unwrap();
    fs::remove_file(&r.layout.link).unwrap();
    fs::write(&r.layout.link, "my own scand").unwrap();
    let said =
        super::remove_after_self_uninstall_with(&r.home, &r.layout.bundle, &[], true).unwrap();
    assert!(said.contains("kept"), "{said}");
    assert_eq!(fs::read(&r.layout.link).unwrap(), b"my own scand");
    fs::remove_file(&r.layout.link).unwrap();
    std::os::unix::fs::symlink(r.layout.service(), &r.layout.link).unwrap();
    // The record again (the step above removed it, as it names this app).
    fs::write(&r.layout.manifest, record).unwrap();
    // Its own app: the link and the record go; the configuration stays.
    let said =
        super::remove_after_self_uninstall_with(&r.home, &r.layout.bundle, &[], false).unwrap();
    assert!(said.contains("removed"), "{said}");
    assert!(said.contains("the model files are kept"), "{said}");
    assert!(fs::symlink_metadata(&r.layout.link).is_err());
    assert!(!r.layout.manifest.exists());
    assert_eq!(fs::read(&r.layout.config).unwrap(), config);
    // The app itself is the Trash's or the Finder's business: still there.
    assert!(r.layout.service().is_file());
}

// ---- status -------------------------------------------------------------------------------------------

#[test]
fn status_says_what_is_installed_and_shows_the_logs_last_lines() {
    let mut r = rig();
    let text = r.status();
    assert!(text.contains("Installed:     no"), "{text}");
    assert!(text.contains("not loaded"), "{text}");
    r.install(&r.options()).unwrap();
    let lines = (0..15).fold(String::new(), |mut text, n| {
        use std::fmt::Write as _;
        let _ = writeln!(text, "line {n}");
        text
    });
    fs::write(r.log_file(), lines).unwrap();
    let text = r.status();
    assert!(
        text.contains(&format!("scand {}", env!("CARGO_PKG_VERSION"))),
        "{text}"
    );
    assert!(
        text.contains(&r.layout.bundle.display().to_string()),
        "{text}"
    );
    assert!(text.contains("running, process 4242"), "{text}");
    assert!(
        text.contains("line 14") && !text.contains("line 4\n"),
        "{text}"
    );
    assert!(!text.contains("changed after"), "{text}");
}

#[test]
fn status_says_when_the_configuration_changed_after_the_daemon_started() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    // The running daemon's lock, taken before the configuration changed.
    let _daemon = lease::try_take(&lease::daemon_lock(&r.spool()))
        .unwrap()
        .unwrap();
    std::thread::sleep(Duration::from_millis(1100));
    fs::write(&r.layout.config, "{\"dpi\": 600}\n").unwrap();
    let text = r.status();
    assert!(
        text.contains("changed after the running daemon started"),
        "{text}"
    );
}

#[test]
fn status_never_follows_a_log_that_is_a_link() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let elsewhere = r.scratch.path("private-notes");
    fs::write(&elsewhere, "not a log line\n").unwrap();
    let log = r.log_file();
    let _ = fs::remove_file(&log);
    std::os::unix::fs::symlink(&elsewhere, &log).unwrap();
    let text = r.status();
    assert!(!text.contains("not a log line"), "{text}");
    assert!(text.contains("not shown"), "{text}");
}

// ---- only what is proven scand's is replaced, removed or run ---------------------------------

/// Every entry below `dir` with its kind, mode and bytes: to show that a
/// tree is byte for byte as it was.
fn snapshot(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(here) = stack.pop() {
        for entry in fs::read_dir(&here).unwrap() {
            let path = entry.unwrap().path();
            let meta = fs::symlink_metadata(&path).unwrap();
            let what = if meta.file_type().is_symlink() {
                format!("link {}", fs::read_link(&path).unwrap().display())
            } else if meta.is_dir() {
                stack.push(path.clone());
                format!("dir {:o}", meta.mode() & 0o7777)
            } else {
                format!(
                    "file {:o} {:?}",
                    meta.mode() & 0o7777,
                    fs::read(&path).unwrap()
                )
            };
            out.push((path, what));
        }
    }
    out.sort();
    out
}

/// A bundle of someone else's at `app`: the same members as Scand.app (a
/// main program called scand-app among them), another identifier.
fn foreign_app(app: &Path) {
    for (rel, text) in [
        (
            "Contents/MacOS/scand-app",
            "#!/bin/sh\necho someone else's app\n",
        ),
        (
            "Contents/MacOS/scand",
            "#!/bin/sh\necho someone else's service\n",
        ),
    ] {
        fs::create_dir_all(app.join(rel).parent().unwrap()).unwrap();
        executable(&app.join(rel), text);
    }
    fs::write(
        app.join("Contents/Info.plist"),
        bundle::info_plist("9.9").replace(bundle::BUNDLE_ID, "com.example.scand"),
    )
    .unwrap();
}

#[test]
fn a_symlinked_or_escaping_fixture_folder_is_refused_before_anything_changes() {
    // HOME/Applications a link: to another folder, and to the real
    // /Applications. Install and uninstall refuse; nothing is written
    // through it (the sandbox of the tests would refuse a write to the real
    // one anyway: the refusal comes first).
    for target in [None, Some(PathBuf::from("/Applications"))] {
        let mut r = rig();
        let elsewhere = r.scratch.path("elsewhere-apps");
        fs::create_dir(&elsewhere).unwrap();
        let to = target.unwrap_or_else(|| elsewhere.clone());
        std::os::unix::fs::symlink(&to, &r.layout.applications).unwrap();
        for launchd in [false, true] {
            let mut opts = r.options();
            opts.launchd = launchd;
            let err = r.install(&opts).unwrap_err();
            assert!(err.contains("symbolic link"), "{err}");
            assert!(err.contains("nothing was changed"), "{err}");
            let mut opts = r.uninstall_options();
            opts.launchd = launchd;
            let err = r.uninstall(&opts).unwrap_err();
            assert!(err.contains("symbolic link"), "{err}");
        }
        assert!(r.scratch.names_in(&elsewhere).is_empty());
        assert!(!r.layout.support.exists());
        assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    }
    // A link further up a managed root's path (HOME/Library): refused too.
    let mut r = rig();
    let library = r.scratch.path("library-elsewhere");
    fs::create_dir(&library).unwrap();
    std::os::unix::fs::symlink(&library, r.home.join("Library")).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(
        err.contains("symlink") || err.contains("symbolic link"),
        "{err}"
    );
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(
        err.contains("symlink") || err.contains("symbolic link"),
        "{err}"
    );
    // The checks themselves, past the command lock's own refusal.
    let err = super::check_roots(&r.layout, true, None).unwrap_err();
    assert!(err.contains("symbolic link"), "{err}");
    assert!(r.scratch.names_in(&library).is_empty());
    // --home whose folders resolve to the real ones: --home / (its
    // Applications folder is the real /Applications), and --home naming the
    // real home (its scand folder is the real one).
    let root = Layout::new(
        Path::new("/"),
        &super::applications_dir(Path::new("/"), false),
    );
    let err = super::check_roots(&root, false, None).unwrap_err();
    assert!(err.contains("real /Applications"), "{err}");
    let mut r = rig();
    let mut opts = r.options();
    opts.launchd = false;
    opts.real_home = Some(r.home.clone());
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("real scand folder"), "{err}");
    let mut opts = r.uninstall_options();
    opts.launchd = false;
    opts.real_home = Some(r.home.clone());
    let err = r.uninstall(&opts).unwrap_err();
    assert!(err.contains("real scand folder"), "{err}");
    assert!(r.applications().is_empty() && !r.layout.support.exists());
    // Another real home: fine.
    let mut opts = r.options();
    opts.launchd = false;
    opts.real_home = Some(r.scratch.path("the-real-home"));
    r.install(&opts).unwrap();
}

#[test]
fn another_app_with_scands_name_is_never_replaced_removed_or_run() {
    // First install over it: refused, untouched, never run (the fake fails
    // the test if asked to run, close or open it).
    let mut r = rig();
    foreign_app(&r.layout.bundle);
    let before = snapshot(&r.layout.bundle);
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("com.example.scand"), "{err}");
    assert!(err.contains("nothing was changed"), "{err}");
    assert_eq!(snapshot(&r.layout.bundle), before);
    assert_eq!(r.applications(), ["Scand.app"]);
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    // An update, after someone else's app took the installed one's place
    // (the record still names the path): refused, untouched, never run.
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    fs::remove_dir_all(&r.layout.bundle).unwrap();
    foreign_app(&r.layout.bundle);
    let before = snapshot(&r.layout.bundle);
    r.fake.events.clear();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("com.example.scand"), "{err}");
    assert_eq!(snapshot(&r.layout.bundle), before);
    assert!(r.fake.service_events().is_empty(), "{:?}", r.fake.events);
    // The uninstall: the service is stopped (scand's label), the rest of
    // scand's files go, and the other app is kept whole, said, never run.
    r.fake.loaded = Agent::Running(4242);
    let out = r.uninstall(&r.uninstall_options()).unwrap();
    assert_eq!(snapshot(&r.layout.bundle), before);
    assert_eq!(r.fake.service_events(), ["bootout"]);
    assert!(out.contains("not proven to be scand's app"), "{out}");
    assert!(out.contains("not removed"), "{out}");
    assert!(fs::symlink_metadata(&r.layout.link).is_err());
    assert!(!r.layout.manifest.exists());
}

#[test]
fn a_staging_name_already_there_is_never_touched_and_leftovers_are_removed_only_when_proven() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    // Something at a predictable staging name (the install's own names carry
    // a random part too): kept as it is, through an update and through an
    // "up to date" run.
    let predictable = r
        .layout
        .applications
        .join(format!(".Scand.app.new-{}", std::process::id()));
    fs::create_dir(&predictable).unwrap();
    fs::write(predictable.join("mine.txt"), "mine").unwrap();
    let before = snapshot(&predictable);
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.install(&r.options()).unwrap();
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
    assert_eq!(snapshot(&predictable), before);
    fs::remove_dir_all(&predictable).unwrap();
    // An interrupted install's staged copy, named by the journal with its
    // folder: removed on the next run, the "up to date" one included.
    let staged = r
        .layout
        .applications
        .join(".Scand.app.new-1-0123456789abcdef");
    fs::create_dir(&staged).unwrap();
    for entry in snapshot(&r.layout.bundle) {
        let rel = entry
            .0
            .strip_prefix(&r.layout.bundle)
            .unwrap()
            .to_path_buf();
        let meta = fs::symlink_metadata(&entry.0).unwrap();
        if meta.is_dir() {
            fs::create_dir_all(staged.join(&rel)).unwrap();
        }
    }
    for entry in snapshot(&r.layout.bundle) {
        let rel = entry
            .0
            .strip_prefix(&r.layout.bundle)
            .unwrap()
            .to_path_buf();
        if fs::symlink_metadata(&entry.0).unwrap().is_file() {
            fs::copy(&entry.0, staged.join(&rel)).unwrap();
        }
    }
    super::write_journal(
        &r.layout,
        &staged,
        &[crate::fsguard::identity(&staged).unwrap()],
    )
    .unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
    assert!(out.contains("left by an earlier install"), "{out}");
    assert!(!staged.exists());
    assert!(!r.layout.journal().exists());
    // A journal naming a folder it does not prove (another folder now at
    // that name): kept, said, and forgotten.
    fs::create_dir(&staged).unwrap();
    fs::write(staged.join("mine.txt"), "mine").unwrap();
    super::write_journal(&r.layout, &staged, &[(1, 2)]).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("Kept"), "{out}");
    assert_eq!(fs::read_to_string(staged.join("mine.txt")).unwrap(), "mine");
    assert!(!r.layout.journal().exists());
    // A dry run removes nothing (and takes no journal for its own).
    super::write_journal(
        &r.layout,
        &staged,
        &[crate::fsguard::identity(&staged).unwrap()],
    )
    .unwrap();
    let mut opts = r.options();
    opts.dry_run = true;
    r.install(&opts).unwrap();
    assert!(staged.join("mine.txt").exists() && r.layout.journal().exists());
}

#[test]
fn a_failed_reverse_exchange_keeps_the_old_app_and_says_where() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    // The registration fails, and by then the new app has been moved away
    // from its place: the old one cannot be exchanged back.
    let moved = r.scratch.path("moved.app");
    r.fake.fail_register = Some("ServiceManagement refused".to_owned());
    r.fake.move_bundle_at_register = Some((r.layout.bundle.clone(), moved.clone()));
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("NOT put back"), "{err}");
    assert!(err.contains("kept, unchanged, at"), "{err}");
    assert!(err.contains("stays stopped"), "{err}");
    // The old app is still there, under the staged name the message names.
    let staged: Vec<String> = r
        .applications()
        .into_iter()
        .filter(|n| n.starts_with(".Scand.app.new-"))
        .collect();
    assert_eq!(staged.len(), 1, "{:?}", r.applications());
    let kept = r.layout.applications.join(&staged[0]);
    assert!(err.contains(&kept.display().to_string()), "{err}");
    assert_eq!(
        fs::read_to_string(kept.join("Contents/MacOS/scand")).unwrap(),
        "#!/bin/sh\necho scand one\n"
    );
    assert!(bundle::prove_ours(&kept).is_ok());
    // No later run removes it: the journal names nothing.
    assert!(!r.layout.journal().exists());
    assert_eq!(
        r.fake.service_events(),
        ["bootout", "quit", "register scand two"]
    );
}

#[test]
fn a_command_place_that_is_not_scands_is_refused_by_install_and_kept_by_uninstall() {
    // A file of the owner's, and a link to something else.
    for kind in ["file", "link"] {
        let mut r = rig();
        fs::create_dir_all(&r.layout.bin).unwrap();
        fs::set_permissions(&r.layout.support, fs::Permissions::from_mode(0o700)).unwrap();
        let other = r.scratch.path("my-scand");
        executable(&other, "#!/bin/sh\necho mine\n");
        if kind == "file" {
            fs::copy(&other, &r.layout.link).unwrap();
        } else {
            std::os::unix::fs::symlink(&other, &r.layout.link).unwrap();
        }
        let before = snapshot(&r.layout.bin);
        let err = r.install(&r.options()).unwrap_err();
        assert!(
            err.contains("scand replaces only its own command link"),
            "{err}"
        );
        assert!(err.contains("nothing was changed"), "{err}");
        assert_eq!(snapshot(&r.layout.bin), before, "{kind}");
        assert!(r.applications().is_empty());
        let out = r.uninstall(&r.uninstall_options()).unwrap();
        assert!(out.contains("not scand's command link"), "{out}");
        assert_eq!(snapshot(&r.layout.bin), before, "{kind}");
    }
    // The program the previous version's record says it put there: replaced
    // by the link (and the old file is not kept).
    let mut r = rig();
    fs::create_dir_all(&r.layout.bin).unwrap();
    fs::set_permissions(&r.layout.support, fs::Permissions::from_mode(0o700)).unwrap();
    executable(&r.layout.link, "#!/bin/sh\necho scand 1.0.1\n");
    let sum = crate::models::sha256_file(&r.layout.link).unwrap();
    fs::write(
        &r.layout.manifest,
        serde_json::json!({"files": {"bin/scand": {"source": "x", "installed": sum}}}).to_string(),
    )
    .unwrap();
    r.install(&r.options()).unwrap();
    assert_eq!(fs::read_link(&r.layout.link).unwrap(), r.layout.service());
    assert_eq!(r.scratch.names_in(&r.layout.bin), ["scand"]);
}

#[test]
fn the_registration_verb_s_answer_and_its_time_limit() {
    assert_eq!(
        super::parse_register("some line\nresult=repaired\n").unwrap(),
        "repaired"
    );
    assert!(super::parse_register("error=Operation not permitted\n").is_err());
    assert!(super::parse_register("").is_err());
    // A program that does not end within the limit is killed and counts as
    // failed, promptly.
    let started = std::time::Instant::now();
    let err = super::run_tool_within(Path::new("/bin/sleep"), &["5"], Duration::from_millis(300))
        .unwrap_err();
    assert!(err.contains("did not end within"), "{err}");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    // One that ends: its output; one that fails: its status.
    assert_eq!(
        super::run_tool_within(
            Path::new("/bin/echo"),
            &["result=registered"],
            Duration::from_secs(5)
        )
        .unwrap()
        .trim(),
        "result=registered"
    );
    assert!(
        super::run_tool_within(Path::new("/usr/bin/false"), &[], Duration::from_secs(5)).is_err()
    );
    // launchctl print's program line, top level only.
    assert_eq!(
        super::parse_program(
            "gui/501/x = {\n\tprogram = /A.app/Contents/MacOS/scand\n\t\tprogram = /nested\n"
        ),
        Some(PathBuf::from("/A.app/Contents/MacOS/scand"))
    );
    assert_eq!(
        super::parse_program("gui/501/x = {\n\t\tprogram = /nested\n"),
        None
    );
}

#[test]
fn closing_the_window_ends_only_the_exact_main_program_of_that_app() {
    // Two copies of a program that waits (compiled here: a copy of a system
    // program is not allowed to run elsewhere), at the main program's place
    // in two app folders; only the one of the app being replaced is ended.
    let scratch = Scratch::new("quit");
    let source = scratch.path("wait.c");
    fs::write(
        &source,
        "#include <unistd.h>\nint main(void) { sleep(30); return 0; }\n",
    )
    .unwrap();
    let built = scratch.path("wait");
    let compiled = std::process::Command::new("/usr/bin/cc")
        .arg("-o")
        .arg(&built)
        .arg(&source)
        .output();
    if !compiled.is_ok_and(|o| o.status.success()) {
        eprintln!("skipped: no C compiler to build the waiting program");
        return;
    }
    let mut children = Vec::new();
    for name in ["Scand.app", "Other.app"] {
        let exe = scratch.path(name).join("Contents/MacOS/scand-app");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::copy(&built, &exe).unwrap();
        children.push(std::process::Command::new(&exe).spawn().unwrap());
    }
    // Both run (the kernel names their executables).
    for child in &children {
        for _ in 0..50 {
            if crate::procinfo::executable_of(child.id()).is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    let mut sys = super::MacSystem {
        uid: crate::publish::current_uid(),
    };
    sys.quit_app(&scratch.path("Scand.app")).unwrap();
    let ended = children[0].wait().unwrap();
    assert!(!ended.success(), "ended by a signal");
    assert!(
        children[1].try_wait().unwrap().is_none(),
        "the other runs on"
    );
    children[1].kill().unwrap();
    children[1].wait().unwrap();
    // No process at that path: nothing to do, fine.
    sys.quit_app(&scratch.path("Scand.app")).unwrap();
}
