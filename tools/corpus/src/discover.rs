//! Finding PDFs (and scanner images) under a home folder without opening any
//! of them: Spotlight plus a direct walk of the usual folders, then `stat`.
//! `stat` never downloads a cloud placeholder; opening one would.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::os::macos::fs::MetadataExt;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// `SF_DATALESS`: the file's data is not on this Mac (a cloud placeholder).
pub const SF_DATALESS: u32 = 0x4000_0000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileStat {
    pub path: PathBuf,
    pub size: u64,
    pub mtime: i64,
    /// A placeholder whose bytes are not on disk: never open it.
    pub not_downloaded: bool,
    pub dev: u64,
    pub ino: u64,
}

/// Folder levels kept below the root of a `folder_group`.
pub const GROUP_LEVELS: usize = 3;

fn lossy(c: std::path::Component<'_>) -> String {
    c.as_os_str().to_string_lossy().into_owned()
}

pub struct Roots {
    pub home: PathBuf,
    /// Extra folders to leave out (this repository).
    pub exclude: Vec<PathBuf>,
}

impl Roots {
    /// True for paths the survey must not look at: this repository, build and dependency folders,
    /// app bundles, the Trash, and `~/Library` apart from `CloudStorage`.
    pub fn excluded(&self, path: &Path) -> bool {
        if self.exclude.iter().any(|e| path.starts_with(e)) {
            return true;
        }
        if path.starts_with(self.home.join(".Trash")) {
            return true;
        }
        let lib = self.home.join("Library");
        if path.starts_with(&lib) && !path.starts_with(lib.join("CloudStorage")) {
            return true;
        }
        path.components().any(|c| {
            let n = c.as_os_str().as_bytes();
            n == b"target" || n == b"node_modules" || n.ends_with(b".app")
        })
    }

    /// The folder holding `path`, for grouping files that are kept or dropped together: a root
    /// name followed by at most [`GROUP_LEVELS`] folder levels below it. The root is the cloud
    /// account folder under `Library/CloudStorage`, `Desktop`, `Documents` or `Downloads`, or
    /// `Home` for any other place under the home folder.
    pub fn folder_group(&self, path: &Path) -> String {
        let Ok(rel) = path.strip_prefix(&self.home) else { return "Elsewhere".into() };
        let mut parts: Vec<String> = rel.parent().into_iter().flat_map(Path::components).map(lossy).collect();
        let root = match parts.first().map(String::as_str) {
            Some("Library") if parts.get(1).map(String::as_str) == Some("CloudStorage") && parts.len() > 2 => {
                parts.drain(..3).next_back()
            }
            Some("Desktop" | "Documents" | "Downloads") => Some(parts.remove(0)),
            _ => None,
        };
        let mut label = root.unwrap_or_else(|| "Home".into());
        for level in parts.iter().take(GROUP_LEVELS) {
            label.push('/');
            label.push_str(level);
        }
        label
    }

    /// `Desktop`, `Documents`, `Downloads`, `CloudStorage` or `OtherHome`.
    pub fn location_kind(&self, path: &Path) -> &'static str {
        let Ok(rel) = path.strip_prefix(&self.home) else { return "OtherHome" };
        let mut comps = rel.components();
        match comps.next().map(|c| c.as_os_str().as_bytes()) {
            Some(b"Desktop") => "Desktop",
            Some(b"Documents") => "Documents",
            Some(b"Downloads") => "Downloads",
            Some(b"Library") => "CloudStorage",
            _ => "OtherHome",
        }
    }
}

fn is_pdf_name(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.as_bytes().eq_ignore_ascii_case(b"pdf"))
}

/// Recursive walk for `*.pdf`; symlinks are not followed, excluded folders are not entered.
pub fn walk_pdfs(dir: &Path, roots: &Roots, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else { continue };
        if roots.excluded(&path) {
            continue;
        }
        if ft.is_dir() {
            walk_pdfs(&path, roots, out);
        } else if ft.is_file() && is_pdf_name(&path) {
            out.push(path);
        }
    }
}

/// Paths matching a Spotlight query under `home` (`mdfind -0`).
pub fn spotlight(home: &Path, query: &str) -> Vec<PathBuf> {
    let Ok(out) = Command::new("mdfind").arg("-0").arg("-onlyin").arg(home).arg(query).output() else {
        return Vec::new();
    };
    out.stdout.split(|b| *b == 0).filter(|s| !s.is_empty()).map(|s| PathBuf::from(OsStr::from_bytes(s))).collect()
}

/// `stat` without following links. `None` for anything that is not a plain file.
pub fn stat_file(path: &Path, in_cloud_storage: bool) -> Option<FileStat> {
    let m = std::fs::symlink_metadata(path).ok()?;
    if !m.is_file() {
        return None;
    }
    let size = m.len();
    // Another provider's placeholder may not carry the flag: no blocks on disk for a sizeable file.
    let sparse = in_cloud_storage && size > 4096 && m.st_blocks() == 0;
    Some(FileStat {
        path: path.to_path_buf(),
        size,
        mtime: m.st_mtime(),
        not_downloaded: m.st_flags() & SF_DATALESS != 0 || sparse,
        dev: m.st_dev() as u64,
        ino: m.st_ino(),
    })
}

/// Every PDF the survey covers, once each (same file reached by two paths counts once).
pub fn find_pdfs(roots: &Roots) -> Vec<FileStat> {
    let mut paths = spotlight(&roots.home, "kMDItemContentType == 'com.adobe.pdf'");
    for d in ["Desktop", "Documents", "Downloads", "Library/CloudStorage"] {
        walk_pdfs(&roots.home.join(d), roots, &mut paths);
    }
    let mut seen_path = HashSet::new();
    let mut seen_file = HashSet::new();
    let mut out = Vec::new();
    for p in paths {
        if roots.excluded(&p) || !seen_path.insert(p.clone()) {
            continue;
        }
        let cloud = roots.location_kind(&p) == "CloudStorage";
        if let Some(st) = stat_file(&p, cloud)
            && seen_file.insert((st.dev, st.ino))
        {
            out.push(st);
        }
    }
    out
}

/// Days since 1970-01-01 to a civil date (proleptic Gregorian).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `YYYY-MM-DD` (UTC).
pub fn iso_date(epoch: i64) -> String {
    let (y, m, d) = civil(epoch.div_euclid(86_400));
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roots() -> Roots {
        Roots { home: PathBuf::from("/Users/Shared"), exclude: vec![PathBuf::from("/Users/Shared/code/repo")] }
    }

    #[test]
    fn exclusions() {
        let r = roots();
        assert!(r.excluded(Path::new("/Users/Shared/code/repo/a.pdf")));
        assert!(r.excluded(Path::new("/Users/Shared/proj/target/doc/a.pdf")));
        assert!(r.excluded(Path::new("/Users/Shared/proj/node_modules/p/a.pdf")));
        assert!(r.excluded(Path::new("/Users/Shared/Applications/Foo.app/Contents/a.pdf")));
        assert!(r.excluded(Path::new("/Users/Shared/Library/Mail/a.pdf")));
        assert!(r.excluded(Path::new("/Users/Shared/.Trash/a.pdf")));
        assert!(!r.excluded(Path::new("/Users/Shared/Library/CloudStorage/Box-Box/a.pdf")));
        assert!(!r.excluded(Path::new("/Users/Shared/Desktop/a.pdf")));
    }

    #[test]
    fn location_kinds() {
        let r = roots();
        assert_eq!(r.location_kind(Path::new("/Users/Shared/Desktop/a/b.pdf")), "Desktop");
        assert_eq!(r.location_kind(Path::new("/Users/Shared/Library/CloudStorage/Box/b.pdf")), "CloudStorage");
        assert_eq!(r.location_kind(Path::new("/Users/Shared/code/b.pdf")), "OtherHome");
    }

    #[test]
    fn folder_groups_keep_three_levels_below_the_root() {
        let r = roots();
        let g = |p: &str| r.folder_group(Path::new(p));
        assert_eq!(g("/Users/Shared/Library/CloudStorage/Box-Box/a/b/c/d/e/f.pdf"), "Box-Box/a/b/c");
        assert_eq!(g("/Users/Shared/Library/CloudStorage/Box-Box/a/f.pdf"), "Box-Box/a");
        assert_eq!(g("/Users/Shared/Library/CloudStorage/Box-Box/f.pdf"), "Box-Box");
        assert_eq!(g("/Users/Shared/Library/CloudStorage/f.pdf"), "Home/Library/CloudStorage");
        assert_eq!(g("/Users/Shared/Documents/f.pdf"), "Documents");
        assert_eq!(g("/Users/Shared/Documents/a/b/c/d/f.pdf"), "Documents/a/b/c");
        assert_eq!(g("/Users/Shared/Desktop/s/f.pdf"), "Desktop/s");
        assert_eq!(g("/Users/Shared/code/p/q/r/s/f.pdf"), "Home/code/p/q");
        assert_eq!(g("/Users/Shared/f.pdf"), "Home");
        assert_eq!(g("/elsewhere/f.pdf"), "Elsewhere");
    }

    #[test]
    fn dates() {
        assert_eq!(iso_date(0), "1970-01-01");
        assert_eq!(iso_date(1_700_000_000), "2023-11-14");
        assert_eq!(iso_date(951_782_400), "2000-02-29");
    }
}
