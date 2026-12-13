//! `scand install`, `uninstall` and `status` below a temporary home, with a
//! fake launchd, keychain and `codesign`: nothing here loads an agent, signs
//! a file or touches the real home folder.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use super::{
    Agent, DEFAULT_IDENTITY, Layout, Options, Sign, System, UninstallOptions, configured_readers,
    default_config, install, status, uninstall,
};
use crate::testdir::Scratch;

/// A launchd, keychain and `codesign` that only remember.
struct Fake {
    events: Vec<String>,
    loaded: Agent,
    identities: Vec<String>,
    /// The installed `scand`'s bytes when the service was stopped.
    at_bootout: Option<Vec<u8>>,
    scand: PathBuf,
    fail_bootout: bool,
    others: Vec<u32>,
}

impl Fake {
    fn new(scand: PathBuf) -> Self {
        Self {
            events: Vec::new(),
            loaded: Agent::Unloaded,
            identities: Vec::new(),
            at_bootout: None,
            scand,
            fail_bootout: false,
            others: Vec::new(),
        }
    }
}

impl System for Fake {
    fn loaded(&mut self) -> Agent {
        self.loaded
    }

    fn bootout(&mut self) -> Result<(), String> {
        self.events.push("bootout".to_owned());
        if self.fail_bootout {
            return Err("Boot-out failed: 5: Input/output error".to_owned());
        }
        self.at_bootout = fs::read(&self.scand).ok();
        self.loaded = Agent::Unloaded;
        Ok(())
    }

    fn bootstrap(&mut self, plist: &Path) -> Result<(), String> {
        self.events.push(format!("bootstrap {}", plist.display()));
        self.loaded = Agent::Running(4242);
        Ok(())
    }

    fn identities(&mut self) -> Vec<String> {
        self.identities.clone()
    }

    fn sign(&mut self, file: &Path, identity: &str, identifier: &str) -> Result<(), String> {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        self.events
            .push(format!("sign {name} as {identifier} with {identity}"));
        Ok(())
    }

    fn other_daemons(&mut self, _agent: Option<u32>) -> Vec<u32> {
        self.others.clone()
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
    /// Install options: the programs without the engines (a configuration
    /// with engine readers would look for their models below the real
    /// home), launchd used.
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
        }
    }

    fn install(&mut self, opts: &Options) -> Result<String, String> {
        let mut out = Vec::new();
        install(opts, &mut self.fake, &mut out).map(|()| String::from_utf8(out).unwrap())
    }
}

#[test]
fn a_first_install_puts_everything_in_place_and_starts_the_service() {
    let mut r = rig();
    let out = r.install(&r.options()).unwrap();
    let l = &r.layout;
    assert_eq!(
        fs::read_to_string(l.scand()).unwrap(),
        "#!/bin/sh\necho scand one\n"
    );
    assert!(l.bin.join("scand-apple-name").is_file());
    assert_eq!(
        fs::metadata(l.scand()).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert_eq!(
        fs::metadata(&l.support).unwrap().permissions().mode() & 0o777,
        0o700
    );
    // No staged copy is left behind.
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
    assert_eq!(
        r.fake.events,
        [format!("bootstrap {}", l.agent.plist_path.display())]
    );
    assert!(out.contains("running, process 4242"), "{out}");
    assert!(
        out.contains(&l.agent.log_file().display().to_string()),
        "{out}"
    );
    assert!(out.contains("tail -f"), "{out}");
    assert!(out.contains("Local Network"), "{out}");
    assert!(out.contains("signed ad hoc"), "{out}");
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
fn an_update_stops_the_old_service_before_the_programs_are_replaced() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    executable(&r.build.join("scand"), "#!/bin/sh\necho scand two\n");
    r.fake.events.clear();
    r.install(&r.options()).unwrap();
    assert_eq!(r.fake.events.len(), 2, "{:?}", r.fake.events);
    assert_eq!(r.fake.events[0], "bootout");
    assert!(r.fake.events[1].starts_with("bootstrap"));
    // While the old service stopped, the old program was still in place.
    assert_eq!(
        r.fake.at_bootout.as_deref(),
        Some(&b"#!/bin/sh\necho scand one\n"[..])
    );
    assert_eq!(
        fs::read_to_string(r.layout.scand()).unwrap(),
        "#!/bin/sh\necho scand two\n"
    );
}

#[test]
fn a_service_that_cannot_be_stopped_leaves_the_old_programs_in_place() {
    let mut r = rig();
    r.install(&r.options()).unwrap();
    executable(&r.build.join("scand"), "#!/bin/sh\necho scand two\n");
    r.fake.fail_bootout = true;
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("could not be stopped"), "{err}");
    assert_eq!(
        fs::read_to_string(r.layout.scand()).unwrap(),
        "#!/bin/sh\necho scand one\n"
    );
    assert_eq!(
        r.scratch.names_in(&r.layout.bin),
        ["scand", "scand-apple-name"]
    );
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
fn a_configuration_that_does_not_load_installs_the_programs_but_starts_nothing() {
    let mut r = rig();
    fs::create_dir_all(&r.layout.support).unwrap();
    fs::set_permissions(&r.layout.support, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(&r.layout.config, "{\"dpi\": 123}").unwrap();
    fs::set_permissions(&r.layout.config, fs::Permissions::from_mode(0o600)).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("not usable") && err.contains("dpi"), "{err}");
    assert!(r.layout.scand().is_file());
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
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
    let mut opts = r.options();
    opts.engines = vec![r.engines.join("paddle-serve")];
    opts.start = false;
    // The configuration with engine readers is checked against the models
    // below the real home; this test only looks at where the files go.
    let _ = r.install(&opts);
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
    let opts = UninstallOptions {
        purge: false,
        dry_run: false,
        home: r.home.clone(),
        launchd: false,
    };
    let mut out = Vec::new();
    uninstall(&opts, &mut r.fake, &mut out).unwrap();
    assert!(!r.layout.support.join("models").exists());
    assert!(String::from_utf8(out).unwrap().contains("never touched"));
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
    let readers = configured_readers(&r.layout, &[]);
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
fn a_missing_build_is_refused_before_anything_is_touched() {
    let mut r = rig();
    fs::remove_file(r.build.join("scand")).unwrap();
    let err = r.install(&r.options()).unwrap_err();
    assert!(err.contains("scand"), "{err}");
    assert!(!r.layout.support.exists());
    assert!(r.fake.events.is_empty());
}

#[test]
fn the_default_signing_identity_is_used_when_the_keychain_has_it() {
    let mut r = rig();
    r.fake.identities = vec![
        "Apple Development: x".to_owned(),
        DEFAULT_IDENTITY.to_owned(),
    ];
    let out = r.install(&r.options()).unwrap();
    let signs: Vec<&String> = r
        .fake
        .events
        .iter()
        .filter(|e| e.starts_with("sign"))
        .collect();
    assert_eq!(signs.len(), 2, "{:?}", r.fake.events);
    assert!(
        signs[0].contains("as com.hughescr.scand with scand local signing"),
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
fn a_named_identity_that_is_not_in_the_keychain_is_refused() {
    let mut r = rig();
    let mut opts = r.options();
    opts.sign = Sign::Identity("Nobody".to_owned());
    let err = r.install(&opts).unwrap_err();
    assert!(err.contains("Nobody"), "{err}");
    assert!(!r.layout.support.exists());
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

#[test]
fn with_another_home_launchd_is_never_asked() {
    let mut r = rig();
    r.fake.loaded = Agent::Running(1);
    let mut opts = r.options();
    opts.launchd = false;
    let out = r.install(&opts).unwrap();
    assert!(r.fake.events.is_empty(), "{:?}", r.fake.events);
    assert!(out.contains("launchd is not used"), "{out}");
}

#[test]
fn another_daemon_not_started_by_the_agent_is_pointed_out() {
    let mut r = rig();
    r.fake.others = vec![777];
    let out = r.install(&r.options()).unwrap();
    assert!(
        out.contains("another `scand daemon` is running (process 777)"),
        "{out}"
    );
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
    let mut out = Vec::new();
    let opts = UninstallOptions {
        purge: false,
        dry_run: false,
        home: r.home.clone(),
        launchd: true,
    };
    uninstall(&opts, &mut r.fake, &mut out).unwrap();
    let out = String::from_utf8(out).unwrap();
    assert_eq!(r.fake.events, ["bootout"]);
    assert!(!r.layout.agent.plist_path.exists());
    assert!(!r.layout.bin.exists());
    assert!(r.layout.config.exists() && pin.exists());
    assert!(r.layout.agent.log_file().exists());
    assert!(out.contains("not yet published"), "{out}");

    // --purge: the configuration, the pin and the logs go; a spool that holds
    // a job stays.
    let opts = UninstallOptions {
        purge: true,
        ..opts
    };
    let mut out = Vec::new();
    uninstall(&opts, &mut r.fake, &mut out).unwrap();
    assert!(!r.layout.config.exists() && !pin.exists());
    assert!(!r.layout.agent.log_dir.exists());
    assert!(r.layout.support.join("spool/20261206-143012-ab12").is_dir());
    // Again: nothing left to remove, still fine.
    uninstall(&opts, &mut r.fake, &mut Vec::new()).unwrap();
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
}
