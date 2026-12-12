//! A scratch directory for unit tests that removes itself.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// A fresh directory under the system temporary directory, removed (with
/// whatever a test left in it, unwritable directories included) on drop.
pub(crate) struct Scratch(PathBuf);

impl Scratch {
    pub(crate) fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "scand-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir.canonicalize().unwrap())
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// The names in `dir` (relative to the scratch directory), sorted.
    #[allow(clippy::unused_self)] // a method reads naturally at the call sites
    pub(crate) fn names_in(&self, dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // Directories a test made unwritable must be removable again.
        let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The permission bits of `path`.
pub(crate) fn mode(path: &Path) -> u32 {
    fs::metadata(path).unwrap().permissions().mode() & 0o777
}

/// A JPEG-shaped stream (not decodable): the start marker, a baseline frame
/// header declaring `width` x `height` with three components, `filler`
/// bytes of 0x11, and the end marker. 23 bytes plus the filler.
pub(crate) fn frame_jpeg(width: u16, height: u16, filler: usize) -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08];
    v.extend(height.to_be_bytes());
    v.extend(width.to_be_bytes());
    v.extend([3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    v.extend(std::iter::repeat_n(0x11, filler));
    v.extend([0xFF, 0xD9]);
    v
}
