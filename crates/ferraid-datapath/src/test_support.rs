use std::fs::OpenOptions;
use std::path::Path;
use tempfile::{NamedTempFile, TempDir};

pub(crate) fn tempdir() -> TempDir {
    tempfile::tempdir().unwrap()
}

pub(crate) fn make_sparse(path: &Path, len: u64) {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .unwrap();
    f.set_len(len).unwrap();
}

pub(crate) fn temp_disk(len: u64) -> NamedTempFile {
    let f = NamedTempFile::new().unwrap();
    f.as_file().set_len(len).unwrap();
    f
}
