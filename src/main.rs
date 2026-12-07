use std::ffi::{OsStr, OsString};
use std::io;
use std::process::ExitCode;

use scand::esci2::probe;
use scand::pipeline::cli;
use scand::scan;

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.is_empty() {
        println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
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
    ExitCode::from(probe::run(
        &args,
        &mut io::stdout(),
        &mut io::stderr(),
        probe::connect_tcp,
    ))
}
