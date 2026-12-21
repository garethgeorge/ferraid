#[cfg(test)]
use std::fs::OpenOptions;
#[cfg(test)]
use std::path::Path;
#[cfg(test)]
use tempfile::{NamedTempFile, TempDir};

#[cfg(test)]
pub(crate) fn tempdir() -> TempDir {
    tempfile::tempdir().unwrap()
}

#[cfg(test)]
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

#[cfg(test)]
pub(crate) fn temp_disk(len: u64) -> NamedTempFile {
    let f = NamedTempFile::new().unwrap();
    f.as_file().set_len(len).unwrap();
    f
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SkipState {
    None,
    /// Saw `#[cfg(test)]`, skipping stacked attrs/comments/header until
    /// either `;` (statement item) or `{` (braced block).
    AwaitItemBody,
    /// Inside a `#[cfg(test)]` braced item (`depth > 0`).
    InBraces(usize),
}

/// Extract non-`#[cfg(test)]` production `(1_based_lineno, line)` slices from a
/// Rust source file. Strips ONLY the single item or braced block annotated by
/// each `#[cfg(test)]` attribute (never truncating subsequent production code
/// in the file).
pub fn extract_production_lines(src: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut state = SkipState::None;
    let mut in_block_comment = 0usize;

    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        if state == SkipState::None {
            if in_block_comment == 0 && trimmed.starts_with("#[cfg(test)]") {
                state = SkipState::AwaitItemBody;
                // Handle inline single-line `#[cfg(test)] use foo;` or `#[cfg(test)] fn x() {}`.
                let rest = trimmed["#[cfg(test)]".len()..].trim();
                if !rest.is_empty() {
                    advance_skip_state(rest, &mut state, &mut in_block_comment);
                }
                continue;
            }
            // Track block comments even in production code so `/* #[cfg(test)] */`
            // cannot trigger a false skip.
            update_block_comment_depth(line, &mut in_block_comment);
            out.push((idx + 1, line));
        } else {
            advance_skip_state(line, &mut state, &mut in_block_comment);
        }
    }
    out
}

fn update_block_comment_depth(line: &str, block_depth: &mut usize) {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if *block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                *block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_str {
            if bytes[i] == b'\\' {
                i += 2;
            } else if bytes[i] == b'"' {
                in_str = false;
                i += 1;
            } else {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            *block_depth += 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            in_str = true;
        }
        i += 1;
    }
}

fn advance_skip_state(line: &str, state: &mut SkipState, block_depth: &mut usize) {
    let trimmed = line.trim();
    if *state == SkipState::AwaitItemBody
        && *block_depth == 0
        && (trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("#["))
    {
        return;
    }
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    let mut in_char = false;
    while i < bytes.len() {
        if *block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                *block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if in_str {
            if bytes[i] == b'\\' {
                i += 2;
            } else if bytes[i] == b'"' {
                in_str = false;
                i += 1;
            } else {
                i += 1;
            }
            continue;
        }
        if in_char {
            if bytes[i] == b'\\' {
                i += 2;
            } else if bytes[i] == b'\'' {
                in_char = false;
                i += 1;
            } else {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            *block_depth += 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        // Distinguish char literals (`'a'`, `'\''`) from lifetimes (`'a`, `'static`).
        if bytes[i] == b'\'' {
            if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'' {
                i += 3;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                in_char = true;
                i += 1;
                continue;
            }
            i += 1;
            continue;
        }
        match (*state, bytes[i]) {
            (SkipState::AwaitItemBody, b';') => {
                *state = SkipState::None;
                return;
            }
            (SkipState::AwaitItemBody, b'{') => {
                *state = SkipState::InBraces(1);
            }
            (SkipState::InBraces(d), b'{') => {
                *state = SkipState::InBraces(d + 1);
            }
            (SkipState::InBraces(1), b'}') => {
                *state = SkipState::None;
                return;
            }
            (SkipState::InBraces(d), b'}') if d > 1 => {
                *state = SkipState::InBraces(d - 1);
            }
            _ => {}
        }
        i += 1;
    }
}
