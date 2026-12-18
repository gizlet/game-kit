//! Repository IP & asset hygiene test: fail if any copyrighted game file or
//! stray binary capture is accidentally placed inside the repository tree.

use std::fs;
use std::path::{Path, PathBuf};

const FORBIDDEN_EXTENSIONS: &[&str] = &[
    "esm", "esp", "bsa", "nif", "kf", "dds", "iso", "vol", "pak", "man", "mpq", "img", "exe",
    "dll", "so", "dylib", "wav", "mp3", "ogg", "bik", "pss", "lip", "ppm", "png", "gktex", "obtex",
    "og4tex", "obidx", "obcell", "obmsh", "obanim", "obvox", "oblip", "obvid", "oblod",
];

fn scan_dir(root: &Path, dir: &Path, violations: &mut Vec<String>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", dir.display()));

    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();

        if name_str == ".git" || name_str == "target" {
            continue;
        }

        if path.is_dir() {
            scan_dir(root, &path, violations);
        } else if path.is_file() {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let lower = ext.to_ascii_lowercase();
                if FORBIDDEN_EXTENSIONS.contains(&lower.as_str()) {
                    let rel = path.strip_prefix(root).unwrap_or(&path);
                    violations.push(format!(
                        "forbidden asset extension '.{lower}': {}",
                        rel.display()
                    ));
                }
            }
        }
    }
}

#[test]
fn repo_contains_no_copyrighted_game_assets() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root two levels above crates/game-kit");

    assert!(
        repo_root.join("Cargo.toml").is_file(),
        "expected workspace Cargo.toml at {}",
        repo_root.display()
    );

    let mut violations = Vec::new();
    scan_dir(repo_root, repo_root, &mut violations);

    assert!(
        violations.is_empty(),
        "Repository IP hygiene check failed:\n{}",
        violations.join("\n")
    );
}
