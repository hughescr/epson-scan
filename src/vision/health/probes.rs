//! The self-check's built-in probe images and the exact text a sound model
//! reads from each.
//!
//! Each is one line of ordinary words, black on white, 8-bit grayscale
//! (`ImageMagick`, a system font, whole words only): small PNGs kept
//! in this directory and compiled into the binary. They were picked from a
//! pool of 171 candidate lines because a sound model reads each exactly as
//! written, and every damaged compile seen in the measurements (DESIGN.md,
//! "Vision model self-check") changes the reading of every probe of its
//! width group: a line whose width falls in the damaged group is dropped or
//! turned into fragments.
//!
//! - `w1280`: lines of 64 to 96 characters, which Vision runs through its
//!   1280-wide model variant;
//! - `w2560`: lines of 176 to 192 characters, through the 2560-wide one.

/// One probe: a picture of one line and its text.
#[derive(Debug, Clone, Copy)]
pub struct Probe {
    /// Short name: font, pixel size, characters.
    pub name: &'static str,
    /// The model width group the line exercises.
    pub group: &'static str,
    /// The PNG.
    pub image: &'static [u8],
    /// What a sound model reads, exactly.
    pub text: &'static str,
}

/// Every probe, the 1280 group first.
pub const PROBES: [Probe; 6] = [
    Probe {
        name: "arial-30px-72",
        group: "w1280",
        image: include_bytes!("probes/arial-30px-72.png"),
        text: "made clear open less thus never high act taken college put old like program",
    },
    Probe {
        name: "verdana-30px-64",
        group: "w1280",
        image: include_bytes!("probes/verdana-30px-64.png"),
        text: "told since because often business used really later first another",
    },
    Probe {
        name: "times-60px-96",
        group: "w1280",
        image: include_bytes!("probes/times-60px-96.png"),
        text: "got anything public turned witness world whether anything think law so own in better \
               went probably",
    },
    Probe {
        name: "arial-30px-192",
        group: "w2560",
        image: include_bytes!("probes/arial-30px-192.png"),
        text: "social or shall time college too place room new among government because night here \
               is got certain at second open called perhaps shall by going quite experience of \
               against time over local from",
    },
    Probe {
        name: "verdana-45px-176",
        group: "w2560",
        image: include_bytes!("probes/verdana-45px-176.png"),
        text: "small something while notice due each thus general best better amount which far \
               around form way little human face young going line any form today three far \
               account light each both",
    },
    Probe {
        name: "arial-45px-192",
        group: "w2560",
        image: include_bytes!("probes/arial-45px-192.png"),
        text: "second certain seems the could name why section little sure show every long shall \
               face form law having going public with up past find next until payment country up \
               give face here second rather",
    },
];

#[cfg(test)]
mod tests {
    use super::PROBES;

    #[test]
    fn every_probe_is_a_png_with_one_line_of_plain_words() {
        for p in PROBES {
            assert_eq!(&p.image[..8], b"\x89PNG\r\n\x1a\n", "{}", p.name);
            assert!(
                !p.text.contains('\n') && !p.text.contains("  "),
                "{}",
                p.name
            );
            assert!(
                p.text.chars().all(|c| c.is_ascii_lowercase() || c == ' '),
                "{}",
                p.name
            );
            let chars: usize = p.name.rsplit('-').next().unwrap().parse().unwrap();
            assert!(
                p.text.len() >= chars && p.text.len() < chars + 12,
                "{}",
                p.name
            );
        }
        for group in ["w1280", "w2560"] {
            assert_eq!(PROBES.iter().filter(|p| p.group == group).count(), 3);
        }
    }
}
