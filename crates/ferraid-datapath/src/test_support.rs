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

/// Isolated temporary scan directory populated with symlinks to an exact
/// attached subset of test backing files, paired with `ScanConfig::only_dir`.
#[cfg(test)]
pub(crate) struct AttachedSet {
    _dir: TempDir,
    pub(crate) scan: crate::disk::probe::ScanConfig,
}

#[cfg(test)]
impl AttachedSet {
    pub(crate) fn new<P: AsRef<Path>>(paths: &[P]) -> Self {
        let owned: Vec<std::path::PathBuf> =
            paths.iter().map(|p| p.as_ref().to_path_buf()).collect();
        Self::from_paths(&owned)
    }

    pub(crate) fn from_paths(paths: &[std::path::PathBuf]) -> Self {
        let dir = tempdir();
        let mut used_names = std::collections::BTreeSet::new();
        for (i, p) in paths.iter().enumerate() {
            let base = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("dev_{i:02}.img"));
            let name = if used_names.insert(base.clone()) {
                base
            } else {
                let unique = format!("{i:02}_{base}");
                used_names.insert(unique.clone());
                unique
            };
            std::os::unix::fs::symlink(p, dir.path().join(name)).expect("symlink attached device");
        }
        let scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
        Self { _dir: dir, scan }
    }

    pub(crate) fn scan(&self) -> crate::disk::probe::ScanConfig {
        self.scan.clone()
    }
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

#[derive(Default)]
struct LexState {
    block_depth: usize,
    in_str: bool,
    raw_str_hashes: Option<usize>,
}

impl LexState {
    fn is_code(&self) -> bool {
        self.block_depth == 0 && !self.in_str && self.raw_str_hashes.is_none()
    }
}

/// Extract non-`#[cfg(test)]` production `(1_based_lineno, line)` slices from a
/// Rust source file. Strips ONLY the single item or braced block annotated by
/// each `#[cfg(test)]` attribute (never truncating subsequent production code
/// in the file).
pub fn extract_production_lines(src: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut state = SkipState::None;
    let mut lex = LexState::default();

    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        if state == SkipState::None {
            if lex.is_code() && trimmed.starts_with("#[cfg(test)]") {
                state = SkipState::AwaitItemBody;
                // Handle inline single-line `#[cfg(test)] use foo;` or `#[cfg(test)] fn x() {}`.
                let rest = trimmed["#[cfg(test)]".len()..].trim();
                if !rest.is_empty() {
                    scan_line(rest, Some(&mut state), &mut lex);
                }
                continue;
            }
            // Track block comments and multi-line strings even in production code
            // so `/* #[cfg(test)] */` or raw strings cannot trigger a false skip.
            scan_line(line, None, &mut lex);
            out.push((idx + 1, line));
        } else {
            scan_line(line, Some(&mut state), &mut lex);
        }
    }
    out
}

fn try_raw_string_start(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    if bytes[i] != b'r' {
        return None;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let preceded_by_ident = i > 0
        && is_ident(bytes[i - 1])
        && !((bytes[i - 1] == b'b' || bytes[i - 1] == b'c') && (i == 1 || !is_ident(bytes[i - 2])));
    if preceded_by_ident {
        return None;
    }
    let mut j = i + 1;
    while j < bytes.len() && bytes[j] == b'#' {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'"' {
        Some((j - (i + 1), j + 1))
    } else {
        None
    }
}

fn scan_line(line: &str, mut state: Option<&mut SkipState>, lex: &mut LexState) {
    if let Some(st) = state.as_deref() {
        let trimmed = line.trim();
        if *st == SkipState::AwaitItemBody
            && lex.is_code()
            && (trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("#["))
        {
            return;
        }
    }
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_char = false;
    while i < bytes.len() {
        if lex.block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                lex.block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                lex.block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(hashes) = lex.raw_str_hashes {
            if bytes[i] == b'"'
                && i + hashes < bytes.len()
                && bytes[i + 1..=i + hashes].iter().all(|&b| b == b'#')
            {
                lex.raw_str_hashes = None;
                i += 1 + hashes;
            } else {
                i += 1;
            }
            continue;
        }
        if lex.in_str {
            if bytes[i] == b'\\' {
                i += 2;
            } else if bytes[i] == b'"' {
                lex.in_str = false;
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
            lex.block_depth += 1;
            i += 2;
            continue;
        }
        if let Some((hashes, next)) = try_raw_string_start(bytes, i) {
            lex.raw_str_hashes = Some(hashes);
            i = next;
            continue;
        }
        if bytes[i] == b'"' {
            lex.in_str = true;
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
        if let Some(st) = state.as_deref_mut() {
            match (*st, bytes[i]) {
                (SkipState::AwaitItemBody, b';') => {
                    *st = SkipState::None;
                    return;
                }
                (SkipState::AwaitItemBody, b'{') => {
                    *st = SkipState::InBraces(1);
                }
                (SkipState::InBraces(d), b'{') => {
                    *st = SkipState::InBraces(d + 1);
                }
                (SkipState::InBraces(1), b'}') => {
                    *st = SkipState::None;
                    return;
                }
                (SkipState::InBraces(d), b'}') if d > 1 => {
                    *st = SkipState::InBraces(d - 1);
                }
                _ => {}
            }
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::extract_production_lines;

    #[test]
    fn extract_production_lines_handles_raw_strings_with_braces_and_quotes() {
        let src = concat!(
            "fn prod_before() {}\n",
            "#[cfg(test)]\n",
            "mod tests {\n",
            "    #[test]\n",
            "    fn t() {\n",
            "        let a = r#\"metric{pool=\"tank \\\"main\\\"\\n\"} 1\"#;\n",
            "        let b = r##\"}}}\"##;\n",
            "        let c = br#\"}\"#;\n",
            "        assert!(a.contains(\"x\") && b.contains(\"}\") && !c.is_empty());\n",
            "    }\n",
            "}\n",
            "fn prod_after() {}\n",
        );
        let lines: Vec<&str> = extract_production_lines(src)
            .into_iter()
            .map(|(_, l)| l)
            .collect();
        assert_eq!(lines, vec!["fn prod_before() {}", "fn prod_after() {}"]);
    }
}
