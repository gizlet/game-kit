//! Zero-dependency pure-Rust offline asset-packing primitives.
//!
//! Coordinate-system agnostic: geometry helpers operate on plain `[f32; 3]`
//! coordinates and `[f32; 3]` axis-aligned bounding boxes rather than imposing
//! a Z-up or Y-up vector type on callers.

pub mod binio;
pub mod dds;
pub mod etc2;
#[cfg(feature = "gzla")]
pub mod gzla;
#[cfg(feature = "json")]
pub mod json;
pub mod meshopt;
pub mod texpack;

use std::fmt;

/// Error type shared across `game-kit-pack` encoders, decoders, and archives.
#[derive(Debug)]
pub enum PackError {
    Io(std::io::Error),
    InvalidData(String),
    NotFound(String),
    Unsupported(String),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidData(msg) => write!(f, "invalid data: {msg}"),
            Self::NotFound(msg) => write!(f, "not found: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
        }
    }
}

impl std::error::Error for PackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for PackError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, PackError>;

/// Coordinate-system-agnostic 3D axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min[0] <= self.max[0] && self.min[1] <= self.max[1] && self.min[2] <= self.max[2]
    }

    #[inline]
    pub fn expand(&mut self, p: [f32; 3]) {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return;
        }
        for i in 0..3 {
            if p[i] < self.min[i] {
                self.min[i] = p[i];
            }
            if p[i] > self.max[i] {
                self.max[i] = p[i];
            }
        }
    }

    #[inline]
    pub fn merge(&mut self, other: Self) {
        if other.is_valid() {
            self.expand(other.min);
            self.expand(other.max);
        }
    }

    #[inline]
    pub fn center(&self) -> [f32; 3] {
        if !self.is_valid() {
            return [0.0; 3];
        }
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    #[inline]
    pub fn size(&self) -> [f32; 3] {
        if !self.is_valid() {
            return [0.0; 3];
        }
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        let s = self.size();
        0.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt()
    }
}

/// Normalize a virtual asset path to lowercase forward-slash form with leading
/// slashes and `./` prefixes stripped.
pub fn normalize_asset_path(path: &str) -> String {
    let mut s: String = path
        .trim()
        .trim_end_matches('\0')
        .chars()
        .map(|c| match c {
            '\\' => '/',
            other => other.to_ascii_lowercase(),
        })
        .collect();
    while let Some(rest) = s.strip_prefix('/') {
        s = rest.to_string();
    }
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    s
}
