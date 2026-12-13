//! The two `unsafe` calls of model provisioning: an APFS clone
//! (`clonefile(2)`), and the check that a clone shares its source's storage
//! (`fcntl(F_LOG2PHYS_EXT)`).
//!
//! `clonefile` makes a new file whose data blocks are the source's own,
//! copied only when one of the two is written to; it never falls back to
//! copying the bytes: on a volume that cannot clone it fails (`ENOTSUP`),
//! and across volumes too (`EXDEV`). The check then asks the file system
//! where each file's bytes are on the device, at the start, the middle and
//! the last byte: a clone answers with the source's places. A model file is
//! about 1 GB, so a clone that did not share its storage would double what
//! the model takes on disk without saying so; provisioning keeps a clone
//! only if this check passes, and links to the source otherwise.
#![allow(unsafe_code)]

use std::ffi::{CString, c_char, c_int};
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// `<sys/clonefile.h>`: do not follow a symbolic link at the source.
const CLONE_NOFOLLOW: u32 = 0x0001;
/// `<sys/clonefile.h>`: the clone is owned by the caller, not the source's
/// owner.
const CLONE_NOOWNERCOPY: u32 = 0x0002;
/// `<sys/fcntl.h>`: file offset to device offset.
const F_LOG2PHYS_EXT: c_int = 65;

/// `struct log2phys` of `<sys/fcntl.h>`, which is declared under
/// `#pragma pack(4)`.
#[repr(C, packed(4))]
struct Log2Phys {
    flags: u32,
    /// In: the bytes asked about; out: how many are contiguous there.
    contigbytes: i64,
    /// In: the file offset; out: the device offset.
    devoffset: i64,
}

unsafe extern "C" {
    fn clonefile(src: *const c_char, dst: *const c_char, flags: u32) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

fn c_path(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(io::Error::from)
}

/// Clone the regular file `src` (not a link: a link fails) to `dst`, which
/// must not exist.
///
/// # Errors
/// What `clonefile` said: `EXDEV` across volumes, `ENOTSUP` on a volume
/// without clones, `EEXIST` if `dst` is there.
pub(super) fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    let (src, dst) = (c_path(src)?, c_path(dst)?);
    // SAFETY: both pointers are NUL-terminated strings that live until the
    // call returns; `clonefile` only reads them.
    let rc = unsafe {
        clonefile(
            src.as_ptr(),
            dst.as_ptr(),
            CLONE_NOFOLLOW | CLONE_NOOWNERCOPY,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Where the byte at `offset` of `file` is on its device.
fn device_offset(file: &File, offset: u64) -> io::Result<i64> {
    let mut l2p = Log2Phys {
        flags: 0,
        contigbytes: 1,
        devoffset: i64::try_from(offset).map_err(io::Error::other)?,
    };
    // SAFETY: the descriptor is open for the call's length (`file` is
    // borrowed), and the third argument points to a `struct log2phys` with
    // the C layout, which the call reads and writes and keeps no pointer to.
    let rc = unsafe { fcntl(file.as_raw_fd(), F_LOG2PHYS_EXT, &raw mut l2p) };
    if rc == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(l2p.devoffset)
}

/// Whether `a` and `b` (two files of `size` bytes on one volume) keep their
/// first, middle and last bytes in the same places on the device: whether
/// one is a clone of the other that shares its storage.
///
/// # Errors
/// A file could not be opened, or the file system does not say where its
/// bytes are.
pub(super) fn shares_storage(a: &Path, b: &Path, size: u64) -> io::Result<bool> {
    if size == 0 {
        return Ok(true);
    }
    let (a, b) = (File::open(a)?, File::open(b)?);
    for offset in [0, size / 2, size - 1] {
        if device_offset(&a, offset)? != device_offset(&b, offset)? {
            return Ok(false);
        }
    }
    Ok(true)
}
