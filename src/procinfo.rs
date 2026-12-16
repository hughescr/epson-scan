//! Which programs run: the process identifiers of this Mac and the
//! executable each runs (`proc_listallpids`, `proc_pidpath` of libproc);
//! and a user's real home folder (`getpwuid_r`). Read-only. The install
//! closes the window of the app it replaces or removes, and confirms the
//! service it started, by an exact executable path, never by a process
//! name; a `--home` run is compared with the real home.

#![allow(unsafe_code)]

use std::ffi::OsString;
use std::io;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};

/// The executable that the process `pid` runs, as the kernel resolves it;
/// `None` if the process is gone or cannot be looked at.
#[must_use]
pub fn executable_of(pid: u32) -> Option<PathBuf> {
    let pid = libc::c_int::try_from(pid).ok()?;
    let size = usize::try_from(libc::PROC_PIDPATHINFO_MAXSIZE).ok()?;
    let mut buf = vec![0_u8; size];
    let len = u32::try_from(buf.len()).ok()?;
    // SAFETY: `buf` is valid for writes of `len` bytes for the whole call,
    // and `proc_pidpath` writes at most that many.
    let n = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), len) };
    let n = usize::try_from(n)
        .ok()
        .filter(|&n| n > 0 && n <= buf.len())?;
    buf.truncate(n);
    Some(PathBuf::from(OsString::from_vec(buf)))
}

/// The home folder the user database gives the user `uid` (`getpwuid_r`),
/// whatever `HOME` says: the real home, which a `--home` run must not
/// reach. `None` if there is no such user or no home.
#[must_use]
pub fn user_home(uid: u32) -> Option<PathBuf> {
    use std::ffi::CStr;
    let mut buf = vec![0 as libc::c_char; 16 * 1024];
    // SAFETY: an all-zero `passwd` is a valid value of the plain C struct
    // (null pointers and zero numbers), filled in by `getpwuid_r`.
    let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
    let mut found: *mut libc::passwd = std::ptr::null_mut();
    // SAFETY: every pointer is valid for the whole call: `entry` and
    // `found` are locals, `buf` is valid for writes of its length, and the
    // strings `entry` points to after the call live in `buf`.
    let status = unsafe {
        libc::getpwuid_r(
            uid,
            &raw mut entry,
            buf.as_mut_ptr(),
            buf.len(),
            &raw mut found,
        )
    };
    if status != 0 || found.is_null() || entry.pw_dir.is_null() {
        return None;
    }
    // SAFETY: `pw_dir` is a NUL-terminated string inside `buf`, which is
    // still alive here.
    let dir = unsafe { CStr::from_ptr(entry.pw_dir) };
    let dir = PathBuf::from(OsString::from_vec(dir.to_bytes().to_vec()));
    dir.is_absolute().then_some(dir)
}

/// Every process identifier on this Mac now.
///
/// # Errors
/// The kernel's list could not be read.
pub fn all_pids() -> io::Result<Vec<u32>> {
    // SAFETY: a null buffer of size 0 only asks for the count.
    let count = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
    let count = usize::try_from(count).map_err(|_| io::Error::last_os_error())?;
    // Room for processes started meanwhile.
    let mut buf: Vec<libc::pid_t> = vec![0; count + 256];
    let bytes = libc::c_int::try_from(buf.len() * std::mem::size_of::<libc::pid_t>())
        .map_err(io::Error::other)?;
    // SAFETY: `buf` is valid for writes of `bytes` bytes for the whole call.
    let got = unsafe { libc::proc_listallpids(buf.as_mut_ptr().cast(), bytes) };
    let got = usize::try_from(got).map_err(|_| io::Error::last_os_error())?;
    buf.truncate(got.min(buf.len()));
    Ok(buf
        .into_iter()
        .filter_map(|p| u32::try_from(p).ok())
        .filter(|&p| p > 0)
        .collect())
}

/// Of `running` (process identifier, executable), those whose executable
/// is exactly `exe`, or `canonical` (the same file as the kernel spells it).
#[must_use]
pub fn matching(running: &[(u32, PathBuf)], exe: &Path, canonical: Option<&Path>) -> Vec<u32> {
    running
        .iter()
        .filter(|(_, path)| path == exe || canonical.is_some_and(|c| path == c))
        .map(|(pid, _)| *pid)
        .collect()
}

/// The processes that run exactly the executable `exe` now.
///
/// # Errors
/// The kernel's list could not be read.
pub fn running(exe: &Path) -> io::Result<Vec<u32>> {
    let canonical = std::fs::canonicalize(exe).ok();
    let me = std::process::id();
    let listed: Vec<(u32, PathBuf)> = all_pids()?
        .into_iter()
        .filter(|&pid| pid != me)
        .filter_map(|pid| executable_of(pid).map(|path| (pid, path)))
        .collect();
    Ok(matching(&listed, exe, canonical.as_deref()))
}

#[cfg(test)]
mod tests {
    use super::{executable_of, matching, running};
    use std::path::{Path, PathBuf};

    #[test]
    fn only_the_exact_executable_matches() {
        let listed = vec![
            (
                10,
                PathBuf::from("/Applications/Scand.app/Contents/MacOS/scand-app"),
            ),
            (
                11,
                PathBuf::from("/Elsewhere/Scand.app/Contents/MacOS/scand-app"),
            ),
            (
                12,
                PathBuf::from("/Applications/Scand.app/Contents/MacOS/scand"),
            ),
            (
                13,
                PathBuf::from("/private/x/Scand.app/Contents/MacOS/scand-app"),
            ),
        ];
        let exe = Path::new("/Applications/Scand.app/Contents/MacOS/scand-app");
        assert_eq!(matching(&listed, exe, None), [10]);
        assert_eq!(
            matching(
                &listed,
                Path::new("/x/Scand.app/Contents/MacOS/scand-app"),
                Some(Path::new("/private/x/Scand.app/Contents/MacOS/scand-app"))
            ),
            [13]
        );
    }

    #[test]
    fn the_real_home_comes_from_the_user_database() {
        let home = super::user_home(crate::publish::current_uid()).unwrap();
        assert!(home.is_absolute(), "{}", home.display());
        assert_eq!(super::user_home(3_999_999_999), None);
    }

    #[test]
    fn this_process_s_executable_is_read_and_a_missing_one_matches_nothing() {
        let me = std::env::current_exe().unwrap().canonicalize().unwrap();
        assert_eq!(executable_of(std::process::id()), Some(me));
        assert!(
            running(Path::new("/nonexistent/Scand.app/Contents/MacOS/scand-app"))
                .unwrap()
                .is_empty()
        );
    }
}
