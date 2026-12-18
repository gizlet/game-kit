//! Thin, zero-proc-macro JSON helpers backed by [`serde_json`].
//!
//! Avoids duplicating hand-rolled JSON parsers across Gizlet game crates while staying strictly
//! RFC 8259 compliant (UTF-8, UTF-16 surrogate pairs, numbers, escapes) and keeping `syn`/`quote`
//! out of the dependency graph unless a caller explicitly enables `serde/derive`.

use std::fs;
use std::path::Path;

pub use serde_json::{self, Map, Number, Value};

use crate::{PackError, Result};

/// Parse a JSON document from a UTF-8 string into a [`Value`].
#[inline]
pub fn parse_str(text: &str) -> Result<Value> {
    serde_json::from_str(text).map_err(|e| PackError::InvalidData(format!("JSON parse error: {e}")))
}

/// Parse a JSON document from raw UTF-8 bytes into a [`Value`].
#[inline]
pub fn parse_slice(bytes: &[u8]) -> Result<Value> {
    serde_json::from_slice(bytes)
        .map_err(|e| PackError::InvalidData(format!("JSON parse error: {e}")))
}

/// Read and parse a UTF-8 JSON file from disk.
pub fn read_file<P: AsRef<Path>>(path: P) -> Result<Value> {
    let bytes = fs::read(path.as_ref())?;
    parse_slice(&bytes)
}

/// Serialize a [`Value`] as pretty-printed JSON (with trailing newline) to `path`.
pub fn write_file_pretty<P: AsRef<Path>>(path: P, value: &Value) -> Result<()> {
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|e| PackError::InvalidData(format!("JSON encode error: {e}")))?;
    text.push('\n');
    fs::write(path.as_ref(), text)?;
    Ok(())
}

/// Serialize a [`Value`] as compact JSON to `path`.
pub fn write_file_compact<P: AsRef<Path>>(path: P, value: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| PackError::InvalidData(format!("JSON encode error: {e}")))?;
    fs::write(path.as_ref(), bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cjk_surrogate_pairs_and_numbers() {
        let raw = r#"{"title":"辐射：新维加斯","emoji":"\uD83D\uDE00","version":19,"ratio":0.75,"ok":true,"none":null}"#;
        let val = parse_str(raw).unwrap();
        assert_eq!(val["title"].as_str(), Some("辐射：新维加斯"));
        assert_eq!(val["emoji"].as_str(), Some("😀"));
        assert_eq!(val["version"].as_u64(), Some(19));
        assert!((val["ratio"].as_f64().unwrap() - 0.75).abs() < 1e-9);
        assert_eq!(val["ok"].as_bool(), Some(true));
        assert!(val["none"].is_null());
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(parse_str("{\"broken\":").is_err());
    }
}
