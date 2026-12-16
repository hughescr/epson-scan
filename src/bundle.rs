//! `Scand.app`, the one application bundle everything ships in: what it
//! holds, how it is made from a build, checked, hashed and removed, and how
//! a program finds the bundle it runs from.
//!
//! ```text
//! Scand.app/Contents/
//!   Info.plist                       com.rungie.scand, main program scand-app
//!   PkgInfo
//!   MacOS/scand-app                  the window; registers the login job
//!   MacOS/scand                      the service, the job worker and the command
//!   MacOS/scand-apple-name           the name model program (if built)
//!   MacOS/paddle-serve, ovis-serve   the engine servers (those given)
//!   Resources/Scand.icns
//!   Library/LaunchAgents/com.rungie.scand.plist   the login job (BundleProgram)
//!   Helpers/scand Progress.app/Contents/          the menu bar helper (if built)
//!     Info.plist, MacOS/scand-progress, Resources/Scand.icns
//!   _CodeSignature/CodeResources     written by codesign (and the helper's own)
//! ```
//!
//! The main program is `scand-app`, not `Scand`: on a case-insensitive
//! volume `Scand` and `scand` are one name, and the service keeps its name,
//! `scand`, which Apple Vision's compiled model cache is kept under, which
//! `ps` shows, and which the command link in a terminal is called. The
//! service sits directly in `Contents/MacOS/`, where the worker resolves the
//! progress helper and the name model program relative to it
//! ([`crate::progress::display::helper_for`],
//! [`crate::namegen::apple`]) and the engine servers beside it.
//!
//! A bundle holds only the members above: no symbolic link, nothing else
//! ([`check`]). Its identity for "up to date" is a hash of the whole tree,
//! names, modes and bytes ([`tree_hash`]). Removal takes only those members
//! and leaves anything else, reporting it ([`remove`]).

use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, File};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use crate::agent;

/// The bundle's folder name.
pub const APP_NAME: &str = "Scand.app";

/// The bundle's identifier, also the outer code-signing identifier.
pub const BUNDLE_ID: &str = "com.rungie.scand";

/// The name Finder, the Dock and System Settings show.
pub const DISPLAY_NAME: &str = "Scand";

/// The main program's file name (`CFBundleExecutable`).
pub const MAIN_EXE: &str = "scand-app";

/// The service's file name: the same executable as the command and the job
/// worker.
pub const SERVICE_EXE: &str = "scand";

/// The name model program's file name.
pub const NAME_HELPER_EXE: &str = crate::namegen::apple::HELPER_NAME;

/// The progress helper's file name.
pub const PROGRESS_EXE: &str = crate::progress::display::HELPER_NAME;

/// The icon's file name (`CFBundleIconFile` names it without `.icns`).
pub const ICON_FILE: &str = "Scand.icns";

/// The progress helper's bundle identifier and code-signing identifier.
pub const HELPER_ID: &str = "com.rungie.scand.progress";

/// The progress helper's name in the menu bar settings.
pub const HELPER_DISPLAY_NAME: &str = "scand";

/// The oldest macOS the bundle runs on.
pub const MIN_MACOS: &str = "14.0";

/// The engine servers that may be in the bundle.
pub const ENGINE_EXES: [&str; 2] = ["paddle-serve", "ovis-serve"];

/// Members, relative to the bundle.
pub const INFO: &str = "Contents/Info.plist";
pub const PKGINFO: &str = "Contents/PkgInfo";
pub const MACOS: &str = "Contents/MacOS";
pub const ICON: &str = "Contents/Resources/Scand.icns";
pub const JOB_PLIST: &str = "Contents/Library/LaunchAgents/com.rungie.scand.plist";
pub const HELPER_APP: &str = "Contents/Helpers/scand Progress.app";
const SIGNATURE: &str = "Contents/_CodeSignature/CodeResources";

/// `PkgInfo`'s fixed text: an application, no creator code.
const PKGINFO_TEXT: &str = "APPL????";

/// The code-signing identifier of a program in `Contents/MacOS` other than
/// the main program: `com.rungie.scand.service` for the service,
/// `com.rungie.scand.<name>` for the others.
#[must_use]
pub fn signing_id(exe: &str) -> String {
    if exe == SERVICE_EXE {
        format!("{BUNDLE_ID}.service")
    } else {
        format!("{BUNDLE_ID}.{exe}")
    }
}

/// The built files a bundle is made from.
#[derive(Debug, Clone)]
pub struct Sources {
    /// `scand-app`.
    pub app: PathBuf,
    /// `scand`.
    pub service: PathBuf,
    /// `scand-apple-name`, if built.
    pub name_helper: Option<PathBuf>,
    /// `scand-progress`, if built.
    pub progress: Option<PathBuf>,
    /// `Scand.icns`.
    pub icon: PathBuf,
    /// The engine servers, each under its file name (one of
    /// [`ENGINE_EXES`]).
    pub engines: Vec<PathBuf>,
    /// The version the property lists carry.
    pub version: String,
}

/// What one member is made of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Content {
    Dir,
    /// A copy of a built file, with its mode.
    Copy(PathBuf, u32),
    /// A file whose text is made here (a property list, `PkgInfo`), mode
    /// 0644.
    Text(String),
}

/// One member of a bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Member {
    pub rel: String,
    pub content: Content,
}

fn dir(rel: &str) -> Member {
    Member {
        rel: rel.to_owned(),
        content: Content::Dir,
    }
}

fn copy(rel: String, from: &Path, mode: u32) -> Member {
    Member {
        rel,
        content: Content::Copy(from.to_path_buf(), mode),
    }
}

fn text(rel: &str, text: String) -> Member {
    Member {
        rel: rel.to_owned(),
        content: Content::Text(text),
    }
}

/// The text of `Contents/Info.plist`.
#[must_use]
pub fn info_plist(version: &str) -> String {
    app_plist(&[
        ("CFBundleIdentifier", BUNDLE_ID),
        ("CFBundleName", DISPLAY_NAME),
        ("CFBundleDisplayName", DISPLAY_NAME),
        ("CFBundleExecutable", MAIN_EXE),
        ("CFBundleIconFile", "Scand"),
        ("CFBundleShortVersionString", version),
        ("CFBundleVersion", version),
        ("LSMinimumSystemVersion", MIN_MACOS),
        ("LSApplicationCategoryType", "public.app-category.utilities"),
        ("NSPrincipalClass", "NSApplication"),
    ])
    .replace("</dict>", "    <key>LSUIElement</key>\n    <false/>\n    <key>NSHighResolutionCapable</key>\n    <true/>\n</dict>")
}

/// The text of the progress helper's `Info.plist`: an accessory program (no
/// Dock icon), whose name in the menu bar settings is "scand".
#[must_use]
pub fn helper_info_plist(version: &str) -> String {
    app_plist(&[
        ("CFBundleIdentifier", HELPER_ID),
        ("CFBundleName", HELPER_DISPLAY_NAME),
        ("CFBundleDisplayName", HELPER_DISPLAY_NAME),
        ("CFBundleExecutable", PROGRESS_EXE),
        ("CFBundleIconFile", "Scand"),
        ("CFBundleShortVersionString", version),
        ("CFBundleVersion", version),
        ("LSMinimumSystemVersion", MIN_MACOS),
    ])
    .replace(
        "</dict>",
        "    <key>LSUIElement</key>\n    <true/>\n</dict>",
    )
}

/// An application's property list with `strings`, plus the package type and
/// dictionary version every bundle has. The values are fixed names and a
/// version of digits and dots: nothing XML escapes.
fn app_plist(strings: &[(&str, &str)]) -> String {
    let mut out = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n<dict>\n",
    );
    for (key, value) in strings.iter().copied().chain([
        ("CFBundlePackageType", "APPL"),
        ("CFBundleInfoDictionaryVersion", "6.0"),
    ]) {
        use std::fmt::Write as _;
        let _ = write!(
            out,
            "    <key>{key}</key>\n    <string>{}</string>\n",
            escape(value)
        );
    }
    out.push_str("</dict>\n</plist>\n");
    out
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The string value of `key` in an XML property list's text (the first
/// `<key>` of that name, followed by a `<string>`). For the identifier of
/// a bundle written by [`assemble`]; `None` for anything else.
#[must_use]
pub fn plist_string(text: &str, key: &str) -> Option<String> {
    let at = text.find(&format!("<key>{key}</key>"))?;
    let rest = text[at..].split_once("</key>")?.1.trim_start();
    let value = rest.strip_prefix("<string>")?.split_once("</string>")?.0;
    Some(
        value
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&"),
    )
}

/// The members of the bundle made from `sources`, folders before what is in
/// them.
#[must_use]
pub fn members(sources: &Sources) -> Vec<Member> {
    let mut list = vec![
        dir("Contents"),
        text(INFO, info_plist(&sources.version)),
        text(PKGINFO, PKGINFO_TEXT.to_owned()),
        dir(MACOS),
        copy(format!("{MACOS}/{MAIN_EXE}"), &sources.app, 0o755),
        copy(format!("{MACOS}/{SERVICE_EXE}"), &sources.service, 0o755),
    ];
    if let Some(helper) = &sources.name_helper {
        list.push(copy(format!("{MACOS}/{NAME_HELPER_EXE}"), helper, 0o755));
    }
    for engine in &sources.engines {
        let name = engine
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        list.push(copy(format!("{MACOS}/{name}"), engine, 0o755));
    }
    list.extend([
        dir("Contents/Resources"),
        copy(ICON.to_owned(), &sources.icon, 0o644),
        dir("Contents/Library"),
        dir("Contents/Library/LaunchAgents"),
        text(
            JOB_PLIST,
            agent::plist_xml(&format!("{MACOS}/{SERVICE_EXE}"), BUNDLE_ID),
        ),
    ]);
    if let Some(progress) = &sources.progress {
        list.extend([
            dir("Contents/Helpers"),
            dir(HELPER_APP),
            dir(&format!("{HELPER_APP}/Contents")),
            text(
                &format!("{HELPER_APP}/Contents/Info.plist"),
                helper_info_plist(&sources.version),
            ),
            dir(&format!("{HELPER_APP}/Contents/MacOS")),
            copy(
                format!("{HELPER_APP}/Contents/MacOS/{PROGRESS_EXE}"),
                progress,
                0o755,
            ),
            dir(&format!("{HELPER_APP}/Contents/Resources")),
            copy(
                format!("{HELPER_APP}/Contents/Resources/{ICON_FILE}"),
                &sources.icon,
                0o644,
            ),
        ]);
    }
    list
}

/// Whether `rel` may be in a bundle: a member that some build makes, or a
/// code signature `codesign` writes.
#[must_use]
pub fn allowed(rel: &Path) -> bool {
    let Some(rel) = rel.to_str() else {
        return false;
    };
    let helper = |tail: &str| format!("{HELPER_APP}/{tail}");
    let fixed = [
        "Contents".to_owned(),
        INFO.to_owned(),
        PKGINFO.to_owned(),
        MACOS.to_owned(),
        format!("{MACOS}/{MAIN_EXE}"),
        format!("{MACOS}/{SERVICE_EXE}"),
        format!("{MACOS}/{NAME_HELPER_EXE}"),
        "Contents/Resources".to_owned(),
        ICON.to_owned(),
        "Contents/Library".to_owned(),
        "Contents/Library/LaunchAgents".to_owned(),
        JOB_PLIST.to_owned(),
        "Contents/_CodeSignature".to_owned(),
        SIGNATURE.to_owned(),
        "Contents/Helpers".to_owned(),
        HELPER_APP.to_owned(),
        helper("Contents"),
        helper("Contents/Info.plist"),
        helper("Contents/MacOS"),
        helper(&format!("Contents/MacOS/{PROGRESS_EXE}")),
        helper("Contents/Resources"),
        helper(&format!("Contents/Resources/{ICON_FILE}")),
        helper("Contents/_CodeSignature"),
        helper("Contents/_CodeSignature/CodeResources"),
    ];
    fixed.iter().any(|m| m == rel)
        || ENGINE_EXES
            .iter()
            .any(|engine| rel == format!("{MACOS}/{engine}"))
}

/// The code to sign, inside out: the progress helper application, then each
/// program in `Contents/MacOS` but the main one, each with its identifier;
/// the outer bundle (which signs the main program and seals the rest) comes
/// last, as [`BUNDLE_ID`].
#[must_use]
pub fn signing_order(sources: &Sources) -> Vec<(String, String)> {
    let mut order = Vec::new();
    if sources.progress.is_some() {
        order.push((HELPER_APP.to_owned(), HELPER_ID.to_owned()));
    }
    let mut exes = vec![SERVICE_EXE.to_owned()];
    if sources.name_helper.is_some() {
        exes.push(NAME_HELPER_EXE.to_owned());
    }
    exes.extend(
        sources
            .engines
            .iter()
            .filter_map(|e| e.file_name().and_then(|n| n.to_str()).map(str::to_owned)),
    );
    for exe in exes {
        order.push((format!("{MACOS}/{exe}"), signing_id(&exe)));
    }
    order.push((String::new(), BUNDLE_ID.to_owned()));
    order
}

/// Make the bundle `dest` (which must not exist; its parent must) from
/// `members`: folders 0755, each copy with its mode, each text 0644, every
/// file synced. On failure what was made is removed.
///
/// # Errors
/// What failed, naming the path.
pub fn assemble(members: &[Member], dest: &Path) -> Result<(), String> {
    // Made here, so removed on failure; an existing folder is never touched.
    DirBuilder::new()
        .mode(0o755)
        .create(dest)
        .map_err(|e| format!("{}: {e}", dest.display()))?;
    let made = make(members, dest);
    if made.is_err() {
        let _ = fs::remove_dir_all(dest);
    }
    made
}

fn make(members: &[Member], dest: &Path) -> Result<(), String> {
    let at = |p: &Path, e: io::Error| format!("{}: {e}", p.display());
    fs::set_permissions(dest, fs::Permissions::from_mode(0o755)).map_err(|e| at(dest, e))?;
    for member in members {
        let path = dest.join(&member.rel);
        match &member.content {
            Content::Dir => {
                DirBuilder::new()
                    .mode(0o755)
                    .create(&path)
                    .map_err(|e| at(&path, e))?;
                fs::set_permissions(&path, fs::Permissions::from_mode(0o755))
                    .map_err(|e| at(&path, e))?;
            }
            Content::Copy(from, mode) => {
                let mut source = File::open(from).map_err(|e| at(from, e))?;
                let mut file = new_file(&path, *mode)?;
                io::copy(&mut source, &mut file)
                    .and_then(|_| file.sync_all())
                    .map_err(|e| at(&path, e))?;
            }
            Content::Text(text) => {
                let mut file = new_file(&path, 0o644)?;
                file.write_all(text.as_bytes())
                    .and_then(|()| file.sync_all())
                    .map_err(|e| at(&path, e))?;
            }
        }
    }
    Ok(())
}

/// A new file at `path` with exactly `mode` (whatever the umask).
fn new_file(path: &Path, mode: u32) -> Result<File, String> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.set_permissions(fs::Permissions::from_mode(mode))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(file)
}

/// Every entry below `bundle`, relative to it, sorted, with its metadata
/// (never following a link).
fn walk(bundle: &Path) -> Result<Vec<(PathBuf, fs::Metadata)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![bundle.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            let path = entry.path();
            let meta =
                fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let rel = path.strip_prefix(bundle).unwrap_or(&path).to_path_buf();
            if meta.is_dir() {
                stack.push(path);
            }
            out.push((rel, meta));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// The entries of the bundle `bundle` that it may not hold: anything not
/// [`allowed`], a symbolic link, or a member of the wrong kind (a folder
/// where a file belongs). Empty: the bundle holds only what scand makes.
///
/// # Errors
/// The bundle cannot be read, or is not a real folder.
pub fn check(bundle: &Path) -> Result<Vec<String>, String> {
    let meta = fs::symlink_metadata(bundle).map_err(|e| format!("{}: {e}", bundle.display()))?;
    if !meta.is_dir() {
        return Err(format!(
            "{}: not a folder (a link or a file)",
            bundle.display()
        ));
    }
    let mut wrong = Vec::new();
    for (rel, meta) in walk(bundle)? {
        let kind_ok = !meta.file_type().is_symlink()
            && (meta.is_dir() == is_dir_member(&rel))
            && (meta.is_dir() || meta.is_file());
        if !allowed(&rel) || !kind_ok {
            wrong.push(rel.to_string_lossy().into_owned());
        }
    }
    Ok(wrong)
}

/// Whether the member `rel` is a folder.
fn is_dir_member(rel: &Path) -> bool {
    let rel = rel.to_string_lossy();
    let files_end = [
        "Info.plist",
        "PkgInfo",
        "CodeResources",
        ICON_FILE,
        agent::PLIST_NAME,
    ];
    if files_end.iter().any(|f| rel.ends_with(f)) {
        return false;
    }
    let in_macos = rel.starts_with(&format!("{MACOS}/"))
        || rel.starts_with(&format!("{HELPER_APP}/Contents/MacOS/"));
    !in_macos
}

/// The SHA-256 of the bundle's tree: each entry's relative name, kind, mode
/// and (for a file) the SHA-256 of its bytes, in name order. Any change to
/// a member, its mode, or what is there changes it.
///
/// # Errors
/// The bundle cannot be read, or holds a symbolic link.
pub fn tree_hash(bundle: &Path) -> Result<String, String> {
    let mut hasher = crate::models::Hasher::new();
    for (rel, meta) in walk(bundle)? {
        let mode = meta.mode() & 0o7777;
        let line = if meta.is_dir() {
            format!("d {} {mode:o}\n", rel.display())
        } else if meta.is_file() {
            let path = bundle.join(&rel);
            let sum = crate::models::sha256_file(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            format!("f {} {mode:o} {sum}\n", rel.display())
        } else {
            return Err(format!(
                "{}: not a file or a folder (a link?)",
                bundle.join(&rel).display()
            ));
        };
        hasher.update(line.as_bytes());
    }
    Ok(hasher.hex())
}

/// The SHA-256 of what each member is made of, by its relative name: a
/// copy's source bytes, a text's bytes. What an install compares with its
/// record (signing changes the installed bytes, not these).
///
/// # Errors
/// A source cannot be read.
pub fn source_hashes(members: &[Member]) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for member in members {
        let hash = match &member.content {
            Content::Dir => continue,
            Content::Copy(from, mode) => format!(
                "{} {mode:o}",
                crate::models::sha256_file(from).map_err(|e| format!("{}: {e}", from.display()))?
            ),
            Content::Text(text) => {
                let mut hasher = crate::models::Hasher::new();
                hasher.update(text.as_bytes());
                hasher.hex()
            }
        };
        map.insert(member.rel.clone(), hash);
    }
    Ok(map)
}

/// The identifier (`CFBundleIdentifier`) in the bundle's `Info.plist`, read
/// without following a link at the file; `None` if it has none.
#[must_use]
pub fn identifier(bundle: &Path) -> Option<String> {
    crate::publish::read_regular_nofollow(&bundle.join(INFO), 1 << 20)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .and_then(|text| plist_string(&text, "CFBundleIdentifier"))
}

/// Whether the bundle at `bundle` is proven to be a `Scand.app`, before scand
/// runs its main program, replaces it or removes anything in it: no link
/// anywhere on its path or at `Contents`, `Contents/MacOS` or the main
/// program; those are real folders and a regular file, owned by this user;
/// and its `Info.plist` (a regular file) names scand's identifier
/// ([`BUNDLE_ID`]) and main program ([`MAIN_EXE`]). Removal asks more: the
/// install record must name this bundle and its tree (see `crate::install`).
///
/// # Errors
/// Why it is not proven, naming the bundle.
pub fn prove_ours(bundle: &Path) -> Result<(), String> {
    let refused = |why: String| {
        Err(format!(
            "{}: {why}; it is not proven to be scand's app, so scand does not run, replace or \
             remove it",
            bundle.display()
        ))
    };
    if let Err(why) = crate::fsguard::no_link_components(bundle) {
        return refused(why);
    }
    let uid = crate::publish::current_uid();
    let main = format!("{MACOS}/{MAIN_EXE}");
    for (rel, folder) in [
        ("", true),
        ("Contents", true),
        (MACOS, true),
        (main.as_str(), false),
        (INFO, false),
    ] {
        let path = if rel.is_empty() {
            bundle.to_path_buf()
        } else {
            bundle.join(rel)
        };
        let what = if rel.is_empty() { "it" } else { rel };
        match fs::symlink_metadata(&path) {
            Err(e) => return refused(format!("{what}: {e}")),
            Ok(m) if m.file_type().is_symlink() => {
                return refused(format!("{what} is a symbolic link"));
            }
            Ok(m) if folder && !m.is_dir() => return refused(format!("{what} is not a folder")),
            Ok(m) if !folder && !m.is_file() => {
                return refused(format!("{what} is not a regular file"));
            }
            Ok(m) if m.uid() != uid => {
                return refused(format!(
                    "{what} is owned by user id {}, not by you",
                    m.uid()
                ));
            }
            Ok(_) => {}
        }
    }
    let text = crate::publish::read_regular_nofollow(&bundle.join(INFO), 1 << 20)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_default();
    match plist_string(&text, "CFBundleIdentifier") {
        Some(id) if id == BUNDLE_ID => {}
        Some(id) => return refused(format!("its identifier is {id:?}, not {BUNDLE_ID:?}")),
        None => return refused(format!("its {INFO} names no identifier")),
    }
    if plist_string(&text, "CFBundleExecutable").as_deref() != Some(MAIN_EXE) {
        return refused(format!("its main program is not {MAIN_EXE}"));
    }
    Ok(())
}

/// Remove the bundle `bundle`: its allowed members (a link is never
/// followed and never counts as a member), then each folder that is then
/// empty, the bundle last. Returns what was left (relative names), which
/// keeps the bundle folder. A bundle that is not there is nothing to do.
///
/// The removal works through folder handles: the bundle's parent is opened
/// from the root without following a link anywhere, each folder below is
/// opened without following a link and checked to be the folder that was
/// listed, and each member is unlinked by name inside its open folder. A
/// folder replaced by a link meanwhile is never followed, and the bundle
/// folder itself is removed only if its name still holds the folder that
/// was emptied. Call [`prove_ours`] (and check the install record) first.
///
/// # Errors
/// A removal failed, or the bundle's parent cannot be opened that way.
pub fn remove(bundle: &Path) -> Result<Vec<String>, String> {
    use rustix::fs::{AtFlags, statat, unlinkat};
    use rustix::io::Errno;
    let (Some(parent), Some(name)) = (bundle.parent(), bundle.file_name()) else {
        return Err(format!("{}: not a bundle's path", bundle.display()));
    };
    let parent_fd = crate::fsguard::open_dir_nofollow(parent)
        .map_err(|e| format!("{}: {e}; nothing was removed", parent.display()))?;
    let dir = match crate::fsguard::open_child_dir(&parent_fd, name) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(format!(
                "{}: {e} (not a folder, or a link); not removed",
                bundle.display()
            ));
        }
        Ok(fd) => fd,
    };
    let mut left = Vec::new();
    remove_in(&dir, Path::new(""), bundle, &mut left)?;
    let held = rustix::fs::fstat(&dir).map_err(|e| format!("{}: {e}", bundle.display()))?;
    match statat(&parent_fd, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(st) if st.st_dev == held.st_dev && st.st_ino == held.st_ino => {
            match unlinkat(&parent_fd, name, AtFlags::REMOVEDIR) {
                Ok(()) | Err(Errno::NOTEMPTY | Errno::NOENT) => {}
                Err(e) => return Err(format!("{}: {e}", bundle.display())),
            }
        }
        // Moved or replaced meanwhile: whatever holds the name now is not
        // the folder that was emptied.
        _ => {}
    }
    left.sort();
    Ok(left)
}

/// [`remove`]'s work in the open folder `dir` (`rel` below the bundle).
fn remove_in(
    dir: &std::os::fd::OwnedFd,
    rel: &Path,
    bundle: &Path,
    left: &mut Vec<String>,
) -> Result<(), String> {
    use rustix::fs::{AtFlags, FileType, statat, unlinkat};
    use rustix::io::Errno;
    use std::os::unix::ffi::OsStrExt;
    let here = bundle.join(rel);
    let listing =
        rustix::fs::Dir::read_from(dir).map_err(|e| format!("{}: {e}", here.display()))?;
    let mut names = Vec::new();
    for entry in listing {
        let entry = entry.map_err(|e| format!("{}: {e}", here.display()))?;
        let bytes = entry.file_name().to_bytes();
        if bytes != b"." && bytes != b".." {
            names.push(std::ffi::OsStr::from_bytes(bytes).to_os_string());
        }
    }
    for name in names {
        let child = rel.join(&name);
        let shown = || child.to_string_lossy().into_owned();
        let st = match statat(dir, &name, AtFlags::SYMLINK_NOFOLLOW) {
            Err(Errno::NOENT) => continue,
            Err(e) => return Err(format!("{}: {e}", bundle.join(&child).display())),
            Ok(st) => st,
        };
        let kind = FileType::from_raw_mode(st.st_mode);
        if kind == FileType::Symlink || !allowed(&child) {
            left.push(shown());
            continue;
        }
        if kind == FileType::Directory && is_dir_member(&child) {
            let Ok(sub) = crate::fsguard::open_child_dir(dir, &name) else {
                left.push(shown());
                continue;
            };
            let opened = rustix::fs::fstat(&sub)
                .map_err(|e| format!("{}: {e}", bundle.join(&child).display()))?;
            if (opened.st_dev, opened.st_ino) != (st.st_dev, st.st_ino) {
                left.push(shown());
                continue;
            }
            remove_in(&sub, &child, bundle, left)?;
            match unlinkat(dir, &name, AtFlags::REMOVEDIR) {
                Ok(()) | Err(Errno::NOTEMPTY | Errno::NOENT | Errno::NOTDIR) => {}
                Err(e) => return Err(format!("{}: {e}", bundle.join(&child).display())),
            }
        } else if kind == FileType::RegularFile && !is_dir_member(&child) {
            match unlinkat(dir, &name, AtFlags::empty()) {
                Ok(()) | Err(Errno::NOENT) => {}
                Err(e) => return Err(format!("{}: {e}", bundle.join(&child).display())),
            }
        } else {
            left.push(shown());
        }
    }
    Ok(())
}

/// The application bundle `exe` runs from: `X.app` when `exe` is
/// `…/X.app/Contents/MacOS/<name>`; `None` otherwise (a development build in
/// `target/`, a copy elsewhere). `exe` is taken as given: canonicalise it
/// first to see through the command link.
#[must_use]
pub fn bundle_of(exe: &Path) -> Option<PathBuf> {
    Some(exe.parent()?)
        .filter(|dir| dir.file_name().is_some_and(|name| name == "MacOS"))
        .and_then(Path::parent)
        .filter(|contents| contents.file_name().is_some_and(|name| name == "Contents"))
        .and_then(Path::parent)
        .filter(|app| app.extension().is_some_and(|ext| ext == "app"))
        .map(Path::to_path_buf)
}

#[cfg(test)]
mod tests;
