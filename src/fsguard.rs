//! File operations that act only on what is proven to be scand's: paths
//! checked component by component for symbolic links, folders opened
//! without following a link anywhere on their path, removal through those
//! folder handles (a folder replaced by a link after it was looked at does
//! not redirect a removal), and names that no other process can predict.

use std::io;
use std::os::fd::OwnedFd;
use std::path::{Component, Path, PathBuf};

use rustix::fs::{Mode, OFlags};

/// Every component of the absolute path `path` that exists, from the root
/// down, is not a symbolic link (the last one included). A component that
/// does not exist yet ends the check: nothing below it can be a link.
///
/// # Errors
/// A component is a link, `path` is not absolute or has a `.` or `..`
/// component, or a component cannot be looked at: why, in words.
pub fn no_link_components(path: &Path) -> Result<(), String> {
    if !path.is_absolute() {
        return Err(format!("{}: not an absolute path", path.display()));
    }
    let mut at = PathBuf::from("/");
    for component in path.components() {
        match component {
            Component::RootDir => continue,
            Component::Normal(name) => at.push(name),
            _ => {
                return Err(format!(
                    "{}: has a `.` or `..` component; refused",
                    path.display()
                ));
            }
        }
        match std::fs::symlink_metadata(&at) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "{} is a symbolic link (on the path {}); refused: scand does not follow a \
                     link in a folder it manages (nothing was changed)",
                    at.display(),
                    path.display()
                ));
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("{}: {e}", at.display())),
        }
    }
    Ok(())
}

/// The flags of a folder opened as a handle: never through a link.
fn dir_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

/// Open the folder `path` from the root down, one component at a time,
/// never following a link (a link anywhere on the path fails with `ELOOP`
/// or `ENOTDIR`).
///
/// # Errors
/// A component is missing, a link or not a folder, or cannot be opened.
pub fn open_dir_nofollow(path: &Path) -> io::Result<OwnedFd> {
    if !path.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{}: not an absolute path", path.display()),
        ));
    }
    let mut fd = rustix::fs::open("/", dir_flags(), Mode::empty())?;
    for component in path.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => {
                fd = rustix::fs::openat(&fd, name, dir_flags(), Mode::empty())?;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{}: has a `.` or `..` component", path.display()),
                ));
            }
        }
    }
    Ok(fd)
}

/// Open the folder `name` in the open folder `dir`, never through a link.
///
/// # Errors
/// It is missing, a link or not a folder, or cannot be opened.
pub fn open_child_dir(dir: &OwnedFd, name: &std::ffi::OsStr) -> io::Result<OwnedFd> {
    Ok(rustix::fs::openat(dir, name, dir_flags(), Mode::empty())?)
}

/// Sixteen hexadecimal digits from the system's random source: a name part
/// that no other process can predict (with exclusive creation, nothing that
/// is already there is ever taken for scand's).
///
/// # Errors
/// The random source failed.
pub fn unpredictable() -> Result<String, String> {
    use ring::rand::SecureRandom;
    let mut bytes = [0_u8; 8];
    ring::rand::SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| "the system's random source failed".to_owned())?;
    Ok(bytes.iter().fold(String::with_capacity(16), |mut hex, b| {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
        hex
    }))
}

/// The device and inode of `path` itself (never through a link at the last
/// component); `None` if it cannot be looked at.
#[must_use]
pub fn identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::symlink_metadata(path)
        .ok()
        .map(|m| (m.dev(), m.ino()))
}

#[cfg(test)]
mod tests {
    use super::{no_link_components, open_dir_nofollow, unpredictable};
    use crate::testdir::Scratch;
    use std::fs;

    #[test]
    fn a_link_anywhere_on_the_path_is_found_and_never_followed() {
        let scratch = Scratch::new("fsguard");
        let real = scratch.path("real");
        fs::create_dir_all(real.join("inner")).unwrap();
        std::os::unix::fs::symlink(&real, scratch.path("link")).unwrap();
        assert!(no_link_components(&real.join("inner")).is_ok());
        // Missing components below are fine.
        assert!(no_link_components(&real.join("inner/missing/deeper")).is_ok());
        for path in [
            scratch.path("link"),
            scratch.path("link/inner"),
            scratch.path("link/inner/missing"),
        ] {
            let why = no_link_components(&path).unwrap_err();
            assert!(why.contains("symbolic link"), "{why}");
            assert!(open_dir_nofollow(&path).is_err(), "{}", path.display());
        }
        assert!(open_dir_nofollow(&real.join("inner")).is_ok());
        assert!(no_link_components(std::path::Path::new("relative")).is_err());
        assert!(no_link_components(&real.join("../real")).is_err());
    }

    #[test]
    fn unpredictable_names_differ() {
        let a = unpredictable().unwrap();
        assert_eq!(a.len(), 16);
        assert_ne!(a, unpredictable().unwrap());
    }
}
