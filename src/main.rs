use std::ffi::OsString;
use std::io;
use std::process::ExitCode;

use scand::esci2::probe;

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.is_empty() {
        println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    ExitCode::from(probe::run(
        &args,
        &mut io::stdout(),
        &mut io::stderr(),
        probe::connect_tcp,
    ))
}
