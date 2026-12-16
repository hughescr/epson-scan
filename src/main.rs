use std::any::Any;
use std::ffi::{OsStr, OsString};
use std::io::{self, Write};
use std::panic;
use std::path::PathBuf;
use std::process::ExitCode;

use scand::daemon;
use scand::esci2::probe;
use scand::pipeline::cli;
use scand::scan;

/// What the panic hook prints for one panic: the place (file and line) and
/// the words "internal error", never the payload. The payload is whatever the
/// panicking code formatted into its message, and in this program that can be
/// a word of a private page or a model's reply; the library catches a
/// reader's panic and reports only that it panicked, and this keeps the
/// default hook from printing the message before it does. With `show_text`
/// (the user asked to see document text) the payload is printed as well.
///
/// The hook is installed here, in the binary, and nowhere in the library: a
/// program that uses the `scand` library owns its own panic hook, and should
/// make it as careful about payloads as this one.
fn panic_report(
    location: Option<(&str, u32)>,
    payload: &(dyn Any + Send),
    show_text: bool,
) -> String {
    let place = location.map_or_else(
        || "an unknown place".to_owned(),
        |(file, line)| format!("{file}:{line}"),
    );
    let mut text = format!("scand: internal error at {place}");
    if show_text {
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned());
        if let Some(message) = message {
            text.push_str(": ");
            text.push_str(&message);
        }
    }
    text
}

/// Install the process-wide panic hook of the binary (the library never
/// installs one: a program that calls the library owns its own hook and its
/// own decision about what a panic may print).
fn install_panic_hook(show_text: bool) {
    panic::set_hook(Box::new(move |info| {
        let location = info.location().map(|l| (l.file(), l.line()));
        // Never `eprintln!`: standard error may be a pipe nobody reads any
        // more (a job worker whose daemon is gone), and a failed print would
        // panic inside the panic hook.
        let _ = writeln!(
            io::stderr(),
            "{}",
            panic_report(location, info.payload(), show_text)
        );
    }));
}

/// The background-service commands (`daemon`, its job `worker`, `install`,
/// `uninstall`, `status`, `bundle`); `None` for any other command.
fn agent_command(args: &[OsString]) -> Option<u8> {
    let command = args.first()?.to_str()?;
    let run: fn(&[OsString], &daemon::cli::Env, &mut dyn io::Write, &mut dyn io::Write) -> u8 =
        match command {
            "daemon" => daemon::cli::run_daemon,
            daemon::worker::COMMAND => daemon::worker::run_process,
            "install" => scand::install::run_install,
            "uninstall" => scand::install::run_uninstall,
            "status" => scand::install::run_status,
            "bundle" => scand::install::run_bundle,
            _ => return None,
        };
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            eprintln!("scand {command}: cannot find this program's own path: {e}");
            return Some(1);
        }
    };
    let env = daemon::cli::Env {
        home: std::env::var_os("HOME").map(PathBuf::from),
        exe,
        uid: rustix::process::getuid().as_raw(),
    };
    Some(run(&args[1..], &env, &mut io::stdout(), &mut io::stderr()))
}

/// The program's shutdown of the engine servers: when `main` ends, however
/// it ends (a return, or a panic that unwinds through it), every engine
/// server this process started is killed and reaped, and none starts after
/// it. This covers the daemon whose wait for a running scan ran out: the
/// job thread may still be in a batch, and its server must not outlive the
/// daemon.
struct StopEngineServers;

impl Drop for StopEngineServers {
    fn drop(&mut self) {
        let _ = scand::reader::engine::stop_servers();
    }
}

fn main() -> ExitCode {
    let _servers = StopEngineServers;
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    install_panic_hook(
        args.iter()
            .any(|a| a.as_os_str() == OsStr::new("--show-text")),
    );
    if args.is_empty() {
        println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    if args[0].as_os_str() == OsStr::new("doctor") {
        return ExitCode::from(scand::vision::doctor::run(&args[1..], &mut io::stdout()));
    }
    if args[0].as_os_str() == OsStr::new("process") {
        return ExitCode::from(cli::run(&args[1..], &mut io::stderr()));
    }
    if args[0].as_os_str() == OsStr::new("scan") {
        return ExitCode::from(scan::cli::run(
            &args[1..],
            &mut io::stdout(),
            &mut io::stderr(),
        ));
    }
    if let Some(code) = agent_command(&args) {
        return ExitCode::from(code);
    }
    ExitCode::from(probe::run(
        &args,
        &mut io::stdout(),
        &mut io::stderr(),
        probe::connect_tcp,
    ))
}

#[cfg(test)]
mod tests {
    use super::panic_report;

    const SENTINEL: &str = "ZEBRAFISH private page text";

    #[test]
    fn the_panic_report_names_the_place_and_never_the_payload() {
        let payloads: [Box<dyn std::any::Any + Send>; 3] = [
            Box::new(SENTINEL),
            Box::new(SENTINEL.to_owned()),
            Box::new(format!(
                "called `Result::unwrap()` on an `Err` value: {SENTINEL}"
            )),
        ];
        for payload in &payloads {
            let text = panic_report(Some(("src/tiebreak/run.rs", 123)), payload.as_ref(), false);
            assert!(!text.contains("ZEBRAFISH"), "{text}");
            assert!(text.contains("src/tiebreak/run.rs:123"), "{text}");
            assert!(text.contains("internal error"), "{text}");
        }
    }

    #[test]
    fn a_panic_with_no_location_still_says_nothing_of_the_payload() {
        let payload: Box<dyn std::any::Any + Send> = Box::new(SENTINEL);
        let text = panic_report(None, payload.as_ref(), false);
        assert!(!text.contains("ZEBRAFISH"), "{text}");
        assert!(text.contains("internal error"), "{text}");
    }

    #[test]
    fn with_show_text_the_message_is_printed_too() {
        let payload: Box<dyn std::any::Any + Send> = Box::new(SENTINEL);
        let text = panic_report(Some(("src/x.rs", 7)), payload.as_ref(), true);
        assert!(text.contains(SENTINEL), "{text}");
        assert!(text.contains("src/x.rs:7"), "{text}");
        let odd: Box<dyn std::any::Any + Send> = Box::new(42_u8);
        let text = panic_report(Some(("src/x.rs", 7)), odd.as_ref(), true);
        assert!(
            text.contains("src/x.rs:7") && !text.contains("42"),
            "{text}"
        );
    }
}
