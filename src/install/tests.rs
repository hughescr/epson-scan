//! `scand install`, `uninstall` and `status` below a temporary home, with a
//! fake launchd, keychain and `codesign`: nothing here loads an agent, signs
//! a file or touches the real home folder.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{
    Agent, DEFAULT_IDENTITY, Identity, Layout, Options, Sign, System, UninstallOptions, Waits,
    configured_readers, default_config, home_of, install, parse_identities, parse_print, status,
    uninstall,
};
use crate::daemon::lease;
use crate::testdir::Scratch;

/// A launchd, keychain and `codesign` that only remember.
// Each flag is one way it can misbehave.
#[allow(clippy::struct_excessive_bools)]
struct Fake {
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
    /// The installed `scand`'s bytes when the service was stopped.
    at_bootout: Option<Vec<u8>>,
    scand: PathBuf,
    fail_bootout: bool,
    fail_bootstrap: bool,
    /// The next bootstrap fails because another service was loaded just
    /// before it (by someone else).
    other_loads_at_bootstrap: bool,
    /// A started service shows no process (it ends at once).
    starts_dead: bool,
    /// The worker lease to take when the service is stopped (a worker
    /// whose daemon's wait ran out, still scanning).
    lease_at_bootout: Option<PathBuf>,
    held: Option<lease::Held>,
    /// The agent's daemon's lock: let go when the service is stopped.
    agents_daemon: Option<lease::Held>,
    /// The daemon lock that a daemon started by hand takes when the
    /// service is stopped.
    daemon_at_bootout: Option<PathBuf>,
    daemon_held: Option<lease::Held>,
    /// The home whose model lock is tried when a program is signed and when
    /// the service is stopped.
    model_lock_home: Option<PathBuf>,
    /// Whether that lock was free then, and when.
    model_lock_free: Vec<(&'static str, bool)>,
}

impl Fake {
    fn new(scand: PathBuf) -> Self {
        Self {
            events: Vec::new(),
            loaded: Agent::Absent,
            identities: Vec::new(),
            keychain_fails: false,
            unknown: false,
            flaky_after_stop: 0,
            unknown_after_bootout: 0,
            queries: 0,
            at_bootout: None,
            scand,
            fail_bootout: false,
            fail_bootstrap: false,
            other_loads_at_bootstrap: false,
            starts_dead: false,
            lease_at_bootout: None,
            held: None,
            agents_daemon: None,
            daemon_at_bootout: None,
            daemon_held: None,
            model_lock_home: None,
            model_lock_free: Vec::new(),
        }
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
        self.at_bootout = fs::read(&self.scand).ok();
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

    fn bootstrap(&mut self, plist: &Path) -> Result<(), String> {
        let text = fs::read_to_string(plist).unwrap_or_default();
        let program = if text.contains("/old/") { "old" } else { "new" };
        self.events.push(format!("bootstrap {program}"));
        if self.fail_bootstrap {
            self.fail_bootstrap = false;
            return Err("Bootstrap failed: 5: Input/output error".to_owned());
        }
        if self.other_loads_at_bootstrap {
            self.other_loads_at_bootstrap = false;
            self.loaded = Agent::Running(999);
            return Err("Bootstrap failed: 37: Operation already in progress".to_owned());
        }
        self.loaded = if self.starts_dead {
            self.starts_dead = false;
            Agent::Loaded
        } else {
            Agent::Running(4242)
        };
        Ok(())
    }

    fn identities(&mut self) -> Result<Vec<Identity>, String> {
        if self.keychain_fails {
            return Err("security: SecKeychainSearchCopyNext: keychain locked".to_owned());
        }
        Ok(self.identities.clone())
    }

    fn sign(&mut self, file: &Path, identity: &str, identifier: &str) -> Result<(), String> {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        self.events
            .push(format!("sign {name} as {identifier} with {identity}"));
        if let Some(home) = &self.model_lock_home {
            self.model_lock_free
                .push(("sign", crate::models::model_lock_free(home)));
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
    let engines = scratch.path("engines-build");
    fs::create_dir(&engines).unwrap();
    executable(&engines.join("paddle-serve"), "#!/bin/sh\n");
    executable(&engines.join("ovis-serve"), "#!/bin/sh\n");
    let layout = Layout::below(&home);
    let fake = Fake::new(layout.scand());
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
    /// Install options: the programs without the engines, launchd used,
    /// short waits.
    fn options(&self) -> Options {
        Options {
            from: self.build.clone(),
            engines: Vec::new(),
            sign: Sign::Auto,
            start: true,
            dry_run: false,
            home: self.home.clone(),
            launchd: true,
            models: None,
            pinned: crate::models::manifest::pinned(),
            model_env: false,
            waits: Waits {
                lease: Duration::from_millis(300),
                start: Duration::from_millis(300),
                settle: Duration::from_millis(5),
                stop: Some(Duration::from_secs(2)),
            },
        }
    }

    fn uninstall_options(&self) -> UninstallOptions {
        UninstallOptions {
            purge: false,
            dry_run: false,
            home: self.home.clone(),
            launchd: true,
            lease_wait: Duration::from_millis(300),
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

    fn installed_text(&self) -> String {
        fs::read_to_string(self.layout.scand()).unwrap()
    }

    fn spool(&self) -> PathBuf {
        self.layout.support.join("spool")
    }

    /// A new build of `scand`.
    fn rebuild(&self, text: &str) {
        executable(&self.build.join("scand"), text);
    }
}

#[test]
fn a_first_install_puts_everything_in_place_and_starts_the_service() {
    let mut r = rig();
    let out = r.install(&r.options()).unwrap();
    let l = &r.layout;
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert!(l.bin.join("scand-apple-name").is_file());
    assert_eq!(
        fs::metadata(l.scand()).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert_eq!(
        fs::metadata(&l.support).unwrap().permissions().mode() & 0o777,
        0o700
    );
    // No staged or kept copy is left behind.
    assert_eq!(r.scratch.names_in(&l.bin), ["scand", "scand-apple-name"]);
    // A configuration: no engines installed, so no readers and no address.
    assert_eq!(fs::read_to_string(&l.config).unwrap().trim(), "{}");
    assert_eq!(
        fs::metadata(&l.config).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let plist = fs::read_to_string(&l.agent.plist_path).unwrap();
    assert!(
        plist.contains(&l.scand().to_string_lossy().into_owned()),
        "{plist}"
    );
    assert!(plist.contains("--log-file"), "{plist}");
    assert_eq!(r.fake.events, ["bootstrap new"]);
    assert!(out.contains("running, process 4242"), "{out}");
    assert!(
        out.contains(&l.agent.log_file().display().to_string()),
        "{out}"
    );
    assert!(out.contains("tail -f"), "{out}");
    assert!(out.contains("Local Network"), "{out}");
    assert!(out.contains("signed ad hoc"), "{out}");
    // The manifest: a private regular file with the installed hashes.
    let meta = fs::symlink_metadata(&l.manifest).unwrap();
    assert!(meta.is_file());
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&l.manifest).unwrap()).unwrap();
    assert!(
        manifest["files"]["bin/scand"]["installed"].is_string(),
        "{manifest}"
    );
}

#[test]
fn installing_twice_changes_nothing_the_second_time() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let before = fs::metadata(r.layout.scand()).unwrap().modified().unwrap();
    r.fake.events.clear();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert_eq!(
        fs::metadata(r.layout.scand()).unwrap().modified().unwrap(),
        before
    );
}

#[test]
fn up_to_date_needs_the_configuration_and_the_installed_bytes_as_recorded() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    // The configuration was deleted: it is written again.
    fs::remove_file(&r.layout.config).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
    assert!(r.layout.config.is_file());
    assert!(out.contains("written now"), "{out}");
    // The installed program was changed: it is installed again.
    fs::write(r.layout.scand(), "#!/bin/sh\necho tampered\n").unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    // Not executable any more: again.
    fs::set_permissions(r.layout.scand(), fs::Permissions::from_mode(0o644)).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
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
fn an_update_stops_the_old_service_before_the_programs_are_replaced() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.install(&r.options()).unwrap();
    assert_eq!(r.fake.events, ["bootout", "bootstrap new"]);
    // While the old service stopped, the old program was still in place.
    assert_eq!(
        r.fake.at_bootout.as_deref(),
        Some(&b"#!/bin/sh\necho scand one\n"[..])
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    assert_eq!(
        r.scratch.names_in(&r.layout.bin),
        ["scand", "scand-apple-name"]
    );
}

#[test]
fn a_service_that_cannot_be_stopped_leaves_the_old_programs_in_place() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.fail_bootout = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be stopped"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(
        r.scratch.names_in(&r.layout.bin),
        ["scand", "scand-apple-name"]
    );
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
    assert!(r.layout.scand().exists());
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    let mut out = Vec::new();
    status(&r.home, true, &mut r.fake, &mut out);
    let text = String::from_utf8(out).unwrap();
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
        err.contains("the programs, the configuration and the plist were not replaced"),
        "{err}"
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
}

#[test]
fn a_start_that_is_not_seen_running_puts_the_previous_version_back_and_restarts_it() {
    let mut r = rig();
    // The previous version: an older plist naming /old/ is enough to tell
    // which one is started.
    r.install(&r.options()).unwrap();
    let old_plist = fs::read_to_string(&r.layout.agent.plist_path)
        .unwrap()
        .replace(
            &r.layout.scand().to_string_lossy().into_owned(),
            "/old/scand",
        );
    fs::write(&r.layout.agent.plist_path, &old_plist).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.starts_dead = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not seen running"), "{err}");
    assert!(
        err.contains("put back") && err.contains("started again"),
        "{err}"
    );
    assert_eq!(
        r.fake.events,
        ["bootout", "bootstrap new", "bootout", "bootstrap old"]
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(
        fs::read_to_string(&r.layout.agent.plist_path).unwrap(),
        old_plist
    );
    assert_eq!(
        r.scratch.names_in(&r.layout.bin),
        ["scand", "scand-apple-name"]
    );
    // The manifest still records the previous set: the next install tries
    // again.
    r.fake.events.clear();
    let out = r.install(&r.options()).unwrap();
    assert!(!out.contains("up to date"), "{out}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
}

#[test]
fn a_failed_bootstrap_puts_the_previous_version_back() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.fail_bootstrap = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be started"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    // Its own failed start, then the old service again.
    assert_eq!(r.fake.events, ["bootout", "bootstrap new", "bootstrap new"]);
}

#[test]
fn a_first_install_whose_start_fails_leaves_nothing_behind() {
    let mut r = rig();
    r.fake.fail_bootstrap = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be started"), "{err}");
    assert!(!r.layout.scand().exists());
    assert!(!r.layout.agent.plist_path.exists());
    assert!(!r.layout.config.exists());
    assert!(!r.layout.manifest.exists());
}

#[test]
fn a_failed_start_never_boots_out_a_service_this_install_did_not_bootstrap() {
    // The bootstrap fails because a service is loaded by then (not by this
    // install): the error handler leaves it alone.
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.fake.other_loads_at_bootstrap = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be started"), "{err}");
    assert_eq!(
        r.fake.events.iter().filter(|e| *e == "bootout").count(),
        1,
        "only the stop of the old service: {:?}",
        r.fake.events
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
}

#[test]
fn a_record_that_cannot_be_written_after_the_start_leaves_the_new_version_running() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    // The manifest's name is taken by a folder that is not empty: the
    // record cannot be renamed into place.
    fs::remove_file(&r.layout.manifest).unwrap();
    fs::create_dir(&r.layout.manifest).unwrap();
    fs::write(r.layout.manifest.join("x"), "").unwrap();
    r.fake.events.clear();
    let err = r.install(&r.options()).unwrap_err();
    assert!(
        err.contains("the new version runs (process 4242)")
            && err.contains("run the install again"),
        "{err}"
    );
    assert_eq!(
        r.fake.events,
        ["bootout", "bootstrap new"],
        "not rolled back"
    );
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
    assert_eq!(
        r.scratch.names_in(&r.layout.bin),
        ["scand", "scand-apple-name"],
        "no previous copy is left aside"
    );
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

#[test]
fn a_first_install_writes_the_default_configuration_and_provides_its_models() {
    // No configuration: the install writes one with both engine readers and
    // their folder (no scanner address), and provides their models from a
    // copy found on this Mac, as `./install.sh --home DIR --no-download`
    // would.
    let mut r = rig();
    let models = engine_models();
    for m in models {
        let dir = r.home.join(".lmstudio/models").join(&m.repo);
        fs::create_dir_all(&dir).unwrap();
        for f in &m.files {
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
        serde_json::json!({
            "readers": ["engine:paddle", "engine:ovis"],
            "engine_dir": r.layout.engines.to_string_lossy(),
        })
    );
    for m in models {
        let dir = crate::models::models_dir(&r.home).join(&m.name);
        assert!(dir.join(crate::models::RECORD).is_file(), "{out}");
    }
    assert!(!r.home.join(".cache").exists(), "nothing downloaded");
    // The installed daemon loads it below the home: the installed engines,
    // the models in their default folders.
    let loaded = crate::config::load(&super::no_flags(), Some(&r.home)).unwrap();
    assert_eq!(
        loaded.engine_dir.as_deref(),
        Some(r.layout.engines.as_path())
    );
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
    assert_eq!(r.fake.events, ["bootstrap new"], "nothing was stopped");
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), config);
    assert!(out.contains("yours, unchanged"), "{out}");
    assert!(job.join("side-0001.jpg").is_file() && pin.is_file());
    assert!(out.contains("ran `scand daemon` by hand"), "{out}");
    let again = r.install(&opts).unwrap();
    assert!(again.contains("up to date: nothing changed"), "{again}");
    assert!(!again.contains("by hand"), "{again}");

    // A configuration of an earlier version that names engine readers but
    // no engine_dir: the installed daemon would look beside itself, in
    // `bin`, so it is refused before anything changes, saying what to add.
    let mut r = rig();
    let old = serde_json::json!({
        "readers": [format!("engine:paddle#{}", model.display())],
    })
    .to_string();
    configuration(&r.layout, &old);
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("add \"engine_dir\""), "{err}");
    assert!(
        err.contains(&r.layout.engines.display().to_string()),
        "{err}"
    );
    assert!(r.fake.events.is_empty() && !r.layout.scand().exists());
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), old);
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
        err.contains("the service were not changed (it runs on)"),
        "{err}"
    );
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(
        r.scratch.names_in(&r.layout.bin),
        ["scand", "scand-apple-name"]
    );
    // It ends during the wait: the install goes on.
    let mut opts = r.options();
    opts.waits.lease = Duration::from_secs(5);
    let letting_go = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        drop(held);
    });
    let out = r.install(&opts).unwrap();
    letting_go.join().unwrap();
    assert!(out.contains("waiting for it to end"), "{out}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand two\n");
}

#[test]
fn a_scan_still_running_after_the_stop_keeps_the_old_programs_and_restarts_the_old_service() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    // The daemon's wait ran out: its worker still scans after the stop.
    r.fake.lease_at_bootout = Some(lease::worker_lease(&r.spool()));
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("still in progress"), "{err}");
    assert!(err.contains("the plist were not replaced"), "{err}");
    assert!(err.contains("started again"), "{err}");
    assert_eq!(r.fake.events, ["bootout", "bootstrap new"]);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    assert_eq!(
        r.scratch.names_in(&r.layout.bin),
        ["scand", "scand-apple-name"]
    );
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
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("still in progress"), "{err}");
    assert!(r.layout.scand().exists());
    // A configuration that does not load is said, and the recorded folder
    // is still looked at.
    fs::write(&r.layout.config, "{ not json").unwrap();
    let mut out = Vec::new();
    let err = super::uninstall(&r.uninstall_options(), &mut r.fake, &mut out).unwrap_err();
    let out = String::from_utf8(out).unwrap();
    assert!(err.contains("still in progress"), "{err}");
    assert!(out.contains("cannot be used"), "{out}");
    assert!(r.layout.scand().exists());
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
    assert!(!r.layout.scand().exists());
    assert!(r.fake.events.is_empty());
}

#[test]
fn the_agent_s_own_daemon_holding_the_lock_is_not_another() {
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
        fn bootstrap(&mut self, plist: &Path) -> Result<(), String> {
            self.0.bootstrap(plist)
        }
        fn identities(&mut self) -> Result<Vec<Identity>, String> {
            self.0.identities()
        }
        fn sign(&mut self, f: &Path, i: &str, n: &str) -> Result<(), String> {
            self.0.sign(f, i, n)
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
    assert!(r.layout.scand().exists() && r.layout.config.exists());
    assert!(lease::daemon_lock(&r.spool()).is_file());
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    drop(hand);

    // One that starts while the service is stopped: nothing is replaced or
    // removed, and the old service is started again by the install.
    r.fake.loaded = Agent::Running(4242);
    r.fake.daemon_at_bootout = Some(lease::daemon_lock(&r.spool()));
    let err = r.install(&r.options()).unwrap_err();
    assert!(
        err.contains("another `scand daemon`") && err.contains("the plist were not replaced"),
        "{err}"
    );
    assert!(err.contains("started again"), "{err}");
    assert_eq!(r.installed_text(), "#!/bin/sh\necho scand one\n");
    r.fake.daemon_held = None;
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(
        err.contains("another `scand daemon`") && err.contains("nothing was removed"),
        "{err}"
    );
    assert!(r.layout.scand().exists());
    r.fake.daemon_at_bootout = None;
    r.fake.daemon_held = None;

    // The agent's own daemon holding the lock is not another: it goes with
    // the service.
    r.fake.loaded = Agent::Running(std::process::id());
    r.fake.agents_daemon = lease::try_take(&lease::daemon_lock(&r.spool())).unwrap();
    r.uninstall(&r.uninstall_options()).unwrap();
    assert!(!r.layout.scand().exists());
}

#[test]
fn an_existing_configuration_is_never_overwritten() {
    let mut r = rig();
    fs::create_dir_all(&r.layout.support).unwrap();
    fs::set_permissions(&r.layout.support, fs::Permissions::from_mode(0o700)).unwrap();
    let mine = "{\"dpi\": 600}\n";
    fs::write(&r.layout.config, mine).unwrap();
    fs::set_permissions(&r.layout.config, fs::Permissions::from_mode(0o600)).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), mine);
    assert!(out.contains("yours, unchanged"), "{out}");
}

#[test]
fn a_manifest_that_is_a_link_to_the_configuration_never_overwrites_it() {
    let mut r = rig();
    fs::create_dir_all(&r.layout.support).unwrap();
    fs::set_permissions(&r.layout.support, fs::Permissions::from_mode(0o700)).unwrap();
    let mine = "{\"dpi\": 600}\n";
    fs::write(&r.layout.config, mine).unwrap();
    fs::set_permissions(&r.layout.config, fs::Permissions::from_mode(0o600)).unwrap();
    std::os::unix::fs::symlink(&r.layout.config, &r.layout.manifest).unwrap();
    r.install(&r.options()).unwrap();
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), mine);
    let meta = fs::symlink_metadata(&r.layout.manifest).unwrap();
    assert!(
        meta.is_file(),
        "the link was replaced by the manifest itself"
    );
    // A hard link to the configuration: the same.
    fs::remove_file(&r.layout.manifest).unwrap();
    fs::hard_link(&r.layout.config, &r.layout.manifest).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    r.install(&r.options()).unwrap();
    assert_eq!(fs::read_to_string(&r.layout.config).unwrap(), mine);
}

#[test]
fn the_default_configuration_names_the_installed_engines_and_their_folder() {
    let r = rig();
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    let programs = super::programs(&opts, &r.layout, &mut Vec::new()).unwrap();
    let config = default_config(&programs, &r.layout);
    assert_eq!(
        config,
        serde_json::json!({
            "readers": ["engine:paddle", "engine:ovis"],
            "engine_dir": r.layout.engines.to_string_lossy(),
        })
    );
    assert!(config.get("scanner_address").is_none());
    opts.engines = vec![r.engines.join("ovis-serve")];
    let programs = super::programs(&opts, &r.layout, &mut Vec::new()).unwrap();
    assert_eq!(
        default_config(&programs, &r.layout)["readers"],
        serde_json::json!(["engine:ovis"])
    );
}

#[test]
fn engine_servers_go_to_their_own_folder_and_other_names_are_refused() {
    let mut r = rig();
    configuration(&r.layout, "{}\n");
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    r.install(&opts).unwrap();
    assert!(r.layout.engines.join("paddle-serve").is_file());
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
    // Programs up to date: the model step still runs.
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
fn engine_readers_without_their_models_stop_the_install_before_the_programs() {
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
    assert!(!r.layout.bin.exists() && !r.layout.config.exists());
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
            "the programs, the configuration and the service were not changed; the models were \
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
        &serde_json::json!({
            "readers": ["engine:paddle", "engine:ovis#~/own-ovis"],
            "engine_dir": r.layout.engines,
        })
        .to_string(),
    );
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve"), r.engines.join("ovis-serve")];
    opts.launchd = false;
    // Neither model there: refused before anything is changed, naming the
    // folders below the install's home (paddle's, the first reader).
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains(&default.display().to_string()), "{err}");
    assert!(!r.layout.scand().exists(), "nothing was installed");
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
    assert!(r.layout.engines.join("ovis-serve").is_file());
    // The commands it names act on that folder too.
    assert!(
        out.contains("status --home") && out.contains("uninstall --home"),
        "{out}"
    );
    let loaded = crate::config::load(&super::no_flags(), Some(&r.home)).unwrap();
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
    status(&r.home, false, &mut r.fake, &mut out);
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
fn a_kept_configuration_naming_the_installed_engines_is_checked_with_the_staged_ones() {
    // After an uninstall the configuration stays and names the engine
    // folder, which is gone: the install puts the engines back.
    let mut r = rig();
    let model = r.scratch.path("paddle-model");
    paddle_model(&model);
    configuration(
        &r.layout,
        &serde_json::json!({
            "readers": [format!("engine:paddle#{}", model.display())],
            "engine_dir": r.layout.engines,
        })
        .to_string(),
    );
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    r.install(&opts).unwrap();
    r.uninstall(&r.uninstall_options()).unwrap();
    assert!(r.layout.config.exists() && !r.layout.engines.exists());
    r.install(&opts).unwrap();
    assert!(r.layout.engines.join("paddle-serve").is_file());
    // An engine the configuration names but this install does not bring
    // is refused, naming the engine folder.
    fs::remove_file(r.layout.engines.join("paddle-serve")).unwrap();
    opts.engines.clear();
    let err = r.install(&opts).unwrap_err();
    assert!(
        err.contains(&r.layout.engines.join("paddle-serve").display().to_string()),
        "{err}"
    );
    assert!(!err.contains(".check-"), "{err}");
}

#[test]
fn the_up_to_date_answer_checks_the_configuration_as_the_installed_daemon_loads_it() {
    // A configuration with no engine_dir: the installed daemon looks for
    // the engine servers beside itself, in `bin` (here put there by hand),
    // never beside the program running the install.
    let mut r = rig();
    let model = r.scratch.path("paddle-model");
    paddle_model(&model);
    configuration(
        &r.layout,
        &serde_json::json!({ "readers": [format!("engine:paddle#{}", model.display())] })
            .to_string(),
    );
    fs::create_dir_all(&r.layout.bin).unwrap();
    executable(&r.layout.bin.join("paddle-serve"), "#!/bin/sh\n");
    r.install(&r.options()).unwrap();
    r.fake.events.clear();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date: nothing changed"), "{out}");
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    // Gone from `bin`: the installed daemon could not load it, and the up
    // to date install says so, changing nothing.
    fs::remove_file(r.layout.bin.join("paddle-serve")).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("add \"engine_dir\""), "{err}");
    assert!(err.contains("nothing was changed"), "{err}");
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
}

#[test]
fn a_dry_run_checks_the_configuration_with_the_engines_it_would_install() {
    // A kept configuration naming the engine folder, before the engines
    // are there: a dry run checks it with the ones it would install, and
    // creates nothing below the home.
    let mut r = rig();
    let model = r.scratch.path("paddle-model");
    paddle_model(&model);
    configuration(
        &r.layout,
        &serde_json::json!({
            "readers": [format!("engine:paddle#{}", model.display())],
            "engine_dir": r.layout.engines,
        })
        .to_string(),
    );
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    opts.dry_run = true;
    let before = r.scratch.names_in(&r.layout.support);
    let out = r.install(&opts).unwrap();
    assert!(!out.contains("refuse"), "{out}");
    assert_eq!(r.scratch.names_in(&r.layout.support), before);
    // Without the engine it names, it would refuse, naming the engine
    // folder (not the temporary one).
    opts.engines.clear();
    let out = r.install(&opts).unwrap();
    assert!(out.contains("refuse"), "{out}");
    assert!(
        out.contains(&r.layout.engines.join("paddle-serve").display().to_string()),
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
fn a_destination_that_is_a_link_or_a_folder_is_refused() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let elsewhere = r.scratch.path("elsewhere");
    executable(&elsewhere, "#!/bin/sh\necho not ours\n");
    fs::remove_file(r.layout.scand()).unwrap();
    std::os::unix::fs::symlink(&elsewhere, r.layout.scand()).unwrap();
    r.rebuild("#!/bin/sh\necho scand two\n");
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not a regular file"), "{err}");
    assert_eq!(
        fs::read_to_string(&elsewhere).unwrap(),
        "#!/bin/sh\necho not ours\n"
    );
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
    fs::remove_dir_all(&r.layout.agent.log_dir).unwrap();
    std::os::unix::fs::symlink(&logs_elsewhere, &r.layout.agent.log_dir).unwrap();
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
    let agents = r.layout.agent.plist_path.parent().unwrap().to_path_buf();
    for dir in [
        r.layout.bin.clone(),
        models,
        r.layout.agent.log_dir.clone(),
        agents,
    ] {
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o777)).unwrap();
        let err = r.uninstall(&r.uninstall_options()).unwrap_err();
        assert!(err.contains("writable by group or others"), "{err}");
        r.rebuild("#!/bin/sh\necho scand again\n");
        let err = r.install(&r.options()).unwrap_err();
        assert!(err.contains("writable by group or others"), "{err}");
        assert!(r.layout.scand().is_file(), "nothing was removed");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
    }
    r.install(&r.options()).unwrap();
}

#[test]
fn a_build_without_the_name_helper_removes_the_installed_one() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    fs::remove_file(r.build.join("scand-apple-name")).unwrap();
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("default name"), "{out}");
    assert!(!r.layout.bin.join("scand-apple-name").exists());
    assert_eq!(r.scratch.names_in(&r.layout.bin), ["scand"]);
    // Then nothing to do.
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("up to date"), "{out}");
}

#[test]
fn a_missing_build_is_refused_before_anything_is_touched() {
    let mut r = rig();
    fs::remove_file(r.build.join("scand")).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("scand"), "{err}");
    assert!(!r.layout.support.exists());
    assert!(r.fake.events.is_empty());
}

#[test]
fn the_default_signing_identity_is_used_by_its_hash_when_the_keychain_has_one() {
    let mut r = rig();
    r.fake.identities = vec![
        identity('A', "Apple Development: x"),
        identity('B', DEFAULT_IDENTITY),
    ];
    let out = r.install(&r.options()).unwrap();
    let signs: Vec<&String> = r
        .fake
        .events
        .iter()
        .filter(|e| e.starts_with("sign"))
        .collect();
    assert_eq!(signs.len(), 2, "{:?}", r.fake.events);
    let hash = "B".repeat(40);
    assert!(
        signs[0].contains(&format!("as com.hughescr.scand with {hash}")),
        "{signs:?}"
    );
    assert!(
        signs[1].contains("as com.hughescr.scand.apple-name"),
        "{signs:?}"
    );
    // Signed while staged, before they are put in place.
    assert!(signs.iter().all(|s| s.contains(".new-")), "{signs:?}");
    assert!(out.contains("signed with \"scand local signing\""), "{out}");
    // A new identity is a change: the next install signs again.
    r.fake.events.clear();
    let mut opts = r.options();
    opts.sign = Sign::Off;
    r.install(&opts).unwrap();
    assert!(r.fake.events.iter().all(|e| !e.starts_with("sign")));
    assert!(r.fake.events.iter().any(|e| e == "bootout"));
}

#[test]
fn automatic_signing_says_why_it_falls_back_to_the_linker_s_signature() {
    let mut r = rig();
    r.fake.keychain_fails = true;
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("could not be asked"), "{out}");
    assert!(out.contains("signed ad hoc"), "{out}");
    assert!(r.fake.events.iter().all(|e| !e.starts_with("sign")));
    // Two identities of the default name: neither is picked.
    let mut r = rig();
    r.fake.identities = vec![
        identity('B', DEFAULT_IDENTITY),
        identity('C', DEFAULT_IDENTITY),
    ];
    let out = r.install(&r.options()).unwrap();
    assert!(out.contains("2 code-signing identities"), "{out}");
    assert!(r.fake.events.iter().all(|e| !e.starts_with("sign")));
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
            "Could not find service \"com.hughescr.scand\" in domain for user gui: 501"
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
    assert_eq!(
        home_of(Some(PathBuf::from("/tmp/h")), &env(Some(""))).unwrap(),
        (PathBuf::from("/tmp/h"), false)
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
        out.contains("launchctl bootstrap") || out.contains("start the service"),
        "{out}"
    );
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
            ..self.clone()
        }
    }
}

#[test]
fn with_another_home_launchd_is_never_asked() {
    let mut r = rig();
    r.fake.loaded = Agent::Running(1);
    let mut opts = r.options();
    opts.launchd = false;
    let out = r.install(&opts).unwrap();
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert_eq!(r.fake.queries, 0);
    assert!(out.contains("launchd is not used"), "{out}");
}

#[test]
fn uninstall_removes_the_agent_and_programs_and_keeps_the_owners_data() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    let pin = r.layout.support.join("escl-pin.json");
    fs::write(&pin, "{}").unwrap();
    fs::create_dir_all(r.layout.support.join("spool/20261206-143012-ab12")).unwrap();
    fs::write(r.layout.agent.log_file(), "a line\n").unwrap();
    r.fake.events.clear();
    let out = r.uninstall(&r.uninstall_options()).unwrap();
    assert_eq!(r.fake.events, ["bootout"]);
    assert!(!r.layout.agent.plist_path.exists());
    assert!(!r.layout.bin.exists());
    assert!(r.layout.config.exists() && pin.exists());
    assert!(r.layout.agent.log_file().exists());
    assert!(out.contains("not yet published"), "{out}");

    // --purge: the configuration, the pin and the logs go; a spool that holds
    // a job stays.
    let mut opts = r.uninstall_options();
    opts.purge = true;
    r.uninstall(&opts).unwrap();
    assert!(!r.layout.config.exists() && !pin.exists());
    assert!(!r.layout.agent.log_dir.exists());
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
    assert!(r.layout.scand().exists());
    // Still held after the stop (a worker whose daemon's wait ran out).
    drop(held);
    r.fake.lease_at_bootout = Some(lease::worker_lease(&r.spool()));
    let err = r.uninstall(&r.uninstall_options()).unwrap_err();
    assert!(err.contains("nothing was removed"), "{err}");
    assert!(r.layout.scand().exists());
}

#[test]
fn status_says_what_is_installed_and_shows_the_logs_last_lines() {
    let mut r = rig();
    let mut out = Vec::new();
    status(&r.home, true, &mut r.fake, &mut out);
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("Installed:     no"), "{text}");
    assert!(text.contains("not loaded"), "{text}");
    r.install(&r.options()).unwrap();
    let lines = (0..15).fold(String::new(), |mut text, n| {
        use std::fmt::Write as _;
        let _ = writeln!(text, "line {n}");
        text
    });
    fs::write(r.layout.agent.log_file(), lines).unwrap();
    let mut out = Vec::new();
    status(&r.home, true, &mut r.fake, &mut out);
    let text = String::from_utf8(out).unwrap();
    assert!(
        text.contains(&format!("scand {}", env!("CARGO_PKG_VERSION"))),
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
    let mut out = Vec::new();
    status(&r.home, true, &mut r.fake, &mut out);
    let text = String::from_utf8(out).unwrap();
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
    let _ = fs::remove_file(r.layout.agent.log_file());
    std::os::unix::fs::symlink(&elsewhere, r.layout.agent.log_file()).unwrap();
    let mut out = Vec::new();
    status(&r.home, true, &mut r.fake, &mut out);
    let text = String::from_utf8(out).unwrap();
    assert!(!text.contains("not a log line"), "{text}");
    assert!(text.contains("not shown"), "{text}");
}
