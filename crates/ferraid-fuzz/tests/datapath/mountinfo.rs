use std::collections::BTreeSet;

use arbitrary::Unstructured;
use ferraid_datapath::disk::mountinfo::{
    parse_mountinfo_for_dev, parse_mountinfo_for_devs, unescape_mountinfo,
};

pub fn fuzz_mountinfo_bytes(data: &[u8]) {
    let text = String::from_utf8_lossy(data);
    let _ = unescape_mountinfo(&text);

    let mut u = Unstructured::new(data);
    let major: u32 = u.int_in_range(0..=259u32).unwrap_or(8);
    let minor: u32 = u.int_in_range(0..=64u32).unwrap_or(0);

    let _ = parse_mountinfo_for_dev(&text, major, minor);

    let mut devs = BTreeSet::new();
    devs.insert((major, minor));
    devs.insert((0, minor));
    let _ = parse_mountinfo_for_devs(&text, &devs, |src| {
        src.contains("sda").then_some((major, minor))
    });

    // Synthetic well-formed mountinfo line carrying fuzzed mountpoint & fstype.
    let mp_take = u.int_in_range(0..=32usize.min(u.len())).unwrap_or(0);
    let mp_raw = u.bytes(mp_take).unwrap_or(&[]);
    let mp_esc: String = mp_raw
        .iter()
        .map(|&b| {
            if b.is_ascii_alphanumeric() || b == b'/' || b == b'_' || b == b'-' {
                char::from(b).to_string()
            } else {
                format!("\\{b:03o}")
            }
        })
        .collect();
    let (mp_field, expected_mp) = if mp_esc.is_empty() {
        ("/mnt", "/mnt".to_string())
    } else {
        (
            mp_esc.as_str(),
            String::from_utf8_lossy(mp_raw).into_owned(),
        )
    };
    let ro = if u.arbitrary().unwrap_or(false) {
        "ro"
    } else {
        "rw"
    };
    let line =
        format!("42 1 {major}:{minor} / {mp_field} {ro},relatime shared:1 - ext4 /dev/sda rw\n");
    let found = parse_mountinfo_for_dev(&line, major, minor);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].mountpoint, expected_mp);
    assert_eq!(found[0].read_only, ro == "ro");
    assert_eq!(found[0].fstype, "ext4");
    assert_eq!(found[0].source, "/dev/sda");
}
