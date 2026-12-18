//! O(1) indexed mip-chained ETC2 texture archive.
//!
//! File layout (little-endian):
//! - Header (24 bytes):
//!   - `magic: [u8; 8]` (defaults to `b"GKTEX01\0"`, customizable via [`TexPackSpec`])
//!   - `version: u32`
//!   - `entry_count: u32`
//!   - `table_offset: u64` (offset of sorted key index table at end of file)
//! - Payload region: contiguous raw mip-chained ETC2 payloads (8-byte aligned)
//! - Sorted directory table at `table_offset`:
//!   - For each entry (sorted by normalized key):
//!     - `key: str` (`u32 len` + UTF-8 bytes)
//!     - `offset: u64`
//!     - `byte_len: u32`
//!     - `width: u32`
//!     - `height: u32`
//!     - `mip_count: u8`
//!     - `format: u8` (`0 = Rgb8`, `1 = Rgba8Eac`)

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::binio::{BinReader, BinWriter};
use crate::etc2::{EncodedEtc2Texture, Etc2Format};
use crate::{normalize_asset_path, PackError, Result};

const HEADER_SIZE: usize = 24;

/// Header magic and accepted schema version range for a texture archive.
///
/// Games with an existing on-disk archive header (for example `b"OBTEX01\0"`
/// in `openbryo`) can supply a custom spec to stay byte-for-byte compatible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexPackSpec {
    pub magic: [u8; 8],
    pub write_version: u32,
    pub min_read_version: u32,
    pub max_read_version: u32,
}

impl TexPackSpec {
    pub const DEFAULT: Self = Self {
        magic: *b"GKTEX01\0",
        write_version: 1,
        min_read_version: 1,
        max_read_version: 1,
    };

    #[inline]
    pub fn accepts_version(self, version: u32) -> bool {
        (self.min_read_version..=self.max_read_version).contains(&version)
    }
}

impl Default for TexPackSpec {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureEntryMeta {
    pub offset: u64,
    pub byte_len: u32,
    pub width: u32,
    pub height: u32,
    pub mip_count: u8,
    pub format: Etc2Format,
}

/// Write `(asset_path, EncodedEtc2Texture)` entries using [`TexPackSpec::DEFAULT`]
/// and forward-slash lowercase path normalization. Returns total bytes written.
pub fn write_texture_pack<P: AsRef<Path>>(
    path: P,
    entries: Vec<(String, EncodedEtc2Texture)>,
) -> Result<usize> {
    write_texture_pack_with_spec(path, entries, TexPackSpec::DEFAULT, normalize_asset_path)
}

/// Write a texture archive with a custom [`TexPackSpec`] and key normalizer.
/// Duplicate normalized keys are deterministically deduplicated after sorting.
pub fn write_texture_pack_with_spec<P, F>(
    path: P,
    mut entries: Vec<(String, EncodedEtc2Texture)>,
    spec: TexPackSpec,
    normalize_key: F,
) -> Result<usize>
where
    P: AsRef<Path>,
    F: Fn(&str) -> String,
{
    for (k, _) in &mut entries {
        *k = normalize_key(k);
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries.dedup_by(|a, b| a.0 == b.0);

    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut file = File::create(path.as_ref())?;
    file.write_all(&[0u8; HEADER_SIZE])?;

    let mut cur_offset = HEADER_SIZE as u64;
    let mut table = BinWriter::with_capacity(entries.len() * 64);

    for (norm_key, tex) in &entries {
        let pad = ((8 - (cur_offset % 8)) % 8) as usize;
        if pad > 0 {
            file.write_all(&[0u8; 8][..pad])?;
            cur_offset += pad as u64;
        }
        let payload_offset = cur_offset;
        let byte_len = u32::try_from(tex.data.len()).map_err(|_| {
            PackError::InvalidData(format!("texture payload exceeds 4 GiB: {norm_key}"))
        })?;
        file.write_all(&tex.data)?;
        cur_offset += tex.data.len() as u64;

        table.write_str(norm_key);
        table.write_u64(payload_offset);
        table.write_u32(byte_len);
        table.write_u32(tex.width);
        table.write_u32(tex.height);
        table.write_u8(tex.mip_count);
        table.write_u8(tex.format as u8);
    }

    let table_offset = cur_offset;
    let table_bytes = table.as_bytes();
    file.write_all(table_bytes)?;
    let total_size = table_offset as usize + table_bytes.len();

    let mut hdr = BinWriter::with_capacity(HEADER_SIZE);
    hdr.write_bytes(&spec.magic);
    hdr.write_u32(spec.write_version);
    hdr.write_u32(entries.len() as u32);
    hdr.write_u64(table_offset);
    write_all_at(&mut file, 0, hdr.as_bytes())?;

    Ok(total_size)
}

/// Thread-safe O(1) random-access reader for an ETC2 texture archive.
pub struct TexturePack {
    path: PathBuf,
    file: File,
    version: u32,
    entries: HashMap<String, TextureEntryMeta>,
}

impl TexturePack {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::open_with_spec(path, TexPackSpec::DEFAULT)
    }

    pub fn open_with_spec<P: AsRef<Path>>(path: P, spec: TexPackSpec) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len < HEADER_SIZE as u64 {
            return Err(PackError::InvalidData(
                "truncated texture pack header".into(),
            ));
        }

        let mut hdr = [0u8; HEADER_SIZE];
        read_exact_at(&file, 0, &mut hdr)?;
        let mut hr = BinReader::new(&hdr);
        let magic = hr.read_array::<8>()?;
        if magic != spec.magic {
            return Err(PackError::InvalidData("bad texture pack magic".into()));
        }
        let version = hr.read_u32()?;
        if !spec.accepts_version(version) {
            return Err(PackError::Unsupported(format!(
                "unsupported texture pack schema version {version}"
            )));
        }
        let entry_count = hr.read_u32()? as usize;
        let table_offset = hr.read_u64()?;
        if table_offset < HEADER_SIZE as u64 || table_offset > file_len {
            return Err(PackError::InvalidData(
                "invalid texture pack table offset".into(),
            ));
        }

        let table_len = (file_len - table_offset) as usize;
        // Each entry is at least 4 (str len) + 8 + 4 + 4 + 4 + 1 + 1 = 26 bytes.
        if entry_count.saturating_mul(26) > table_len {
            return Err(PackError::InvalidData(
                "texture pack entry_count exceeds table size".into(),
            ));
        }
        let mut table_buf = vec![0u8; table_len];
        read_exact_at(&file, table_offset, &mut table_buf)?;

        let mut tr = BinReader::new(&table_buf);
        let mut entries = HashMap::with_capacity(entry_count);
        for _ in 0..entry_count {
            let norm_key = tr.read_str()?;
            let offset = tr.read_u64()?;
            let byte_len = tr.read_u32()?;
            let width = tr.read_u32()?;
            let height = tr.read_u32()?;
            let mip_count = tr.read_u8()?;
            let fmt_raw = tr.read_u8()?;
            let format = Etc2Format::from_u8(fmt_raw).ok_or_else(|| {
                PackError::InvalidData(format!("invalid Etc2Format tag {fmt_raw}"))
            })?;
            let end = offset
                .checked_add(byte_len as u64)
                .ok_or_else(|| PackError::InvalidData("texture entry offset overflow".into()))?;
            if offset < HEADER_SIZE as u64 || end > table_offset {
                return Err(PackError::InvalidData(format!(
                    "texture entry out of bounds: {norm_key}"
                )));
            }
            entries.insert(
                norm_key,
                TextureEntryMeta {
                    offset,
                    byte_len,
                    width,
                    height,
                    mip_count,
                    format,
                },
            );
        }

        Ok(Self {
            path,
            file,
            version,
            entries,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter_meta(&self) -> impl Iterator<Item = (&str, TextureEntryMeta)> {
        self.entries.iter().map(|(k, &v)| (k.as_str(), v))
    }

    /// Look up metadata using the default forward-slash lowercase normalizer.
    pub fn get_meta(&self, asset_path: &str) -> Option<TextureEntryMeta> {
        let norm = normalize_asset_path(asset_path);
        self.get_meta_exact(&norm)
    }

    /// Look up metadata using an already-normalized key.
    pub fn get_meta_exact(&self, normalized_key: &str) -> Option<TextureEntryMeta> {
        self.entries.get(normalized_key).copied()
    }

    /// Read a texture using the default forward-slash lowercase normalizer.
    pub fn read(&self, asset_path: &str) -> Result<EncodedEtc2Texture> {
        let norm = normalize_asset_path(asset_path);
        self.read_exact(&norm)
    }

    /// Read a single mip-chained ETC2 texture in O(1) via pread using an exact key.
    pub fn read_exact(&self, normalized_key: &str) -> Result<EncodedEtc2Texture> {
        let meta =
            self.entries.get(normalized_key).copied().ok_or_else(|| {
                PackError::NotFound(format!("texture not in pack: {normalized_key}"))
            })?;
        let mut data = vec![0u8; meta.byte_len as usize];
        read_exact_at(&self.file, meta.offset, &mut data)?;
        Ok(EncodedEtc2Texture {
            width: meta.width,
            height: meta.height,
            mip_count: meta.mip_count,
            format: meta.format,
            data,
        })
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in texture pack read_at",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in texture pack seek_read",
                ));
            }
            offset += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(buf)
    }
}

fn write_all_at(file: &mut File, offset: u64, buf: &[u8]) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::etc2::{decode_etc2_rgba, encode_etc2_mipchain};

    #[test]
    fn texpack_roundtrip_and_custom_spec() {
        let dir =
            std::env::temp_dir().join(format!("game_kit_texpack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("textures.gktex");

        let rgba_a = [200, 120, 40, 255].repeat(16 * 16);
        let mut rgba_b = [40, 200, 90, 255].repeat(8 * 8);
        rgba_b[3] = 0;

        let enc_a = encode_etc2_mipchain(&rgba_a, 16, 16, false);
        let enc_b = encode_etc2_mipchain(&rgba_b, 8, 8, true);

        let written = write_texture_pack(
            &file_path,
            vec![
                ("TEXTURES/Landscape/Sand.DDS".into(), enc_a.clone()),
                ("textures\\plants\\bush.dds".into(), enc_b.clone()),
            ],
        )
        .unwrap();
        assert!(written > 100);

        let pack = TexturePack::open(&file_path).unwrap();
        assert_eq!(pack.len(), 2);
        assert_eq!(pack.version(), 1);
        let got_a = pack.read("textures\\landscape\\sand.dds").unwrap();
        assert_eq!(got_a.data, enc_a.data);
        let got_b = pack.read("./textures/plants/bush.dds").unwrap();
        assert_eq!(got_b.format, Etc2Format::Rgba8Eac);
        let (w, h, m0) = got_b.mip_slice(0).unwrap();
        let dec = decode_etc2_rgba(m0, w, h, got_b.format);
        assert_eq!(dec[3], 0);
        assert_eq!(dec[7], 255);

        let custom = TexPackSpec {
            magic: *b"OBTEX01\0",
            write_version: 16,
            min_read_version: 13,
            max_read_version: 16,
        };
        assert!(TexturePack::open_with_spec(&file_path, custom).is_err());

        let ob_path = dir.join("textures.obtex");
        write_texture_pack_with_spec(
            &ob_path,
            vec![("TEXTURES/Rock.DDS".into(), enc_a.clone())],
            custom,
            |s| s.replace('/', "\\").to_ascii_lowercase(),
        )
        .unwrap();
        let ob = TexturePack::open_with_spec(&ob_path, custom).unwrap();
        assert_eq!(ob.version(), 16);
        assert!(ob.read_exact("textures\\rock.dds").is_ok());

        let _ = fs::remove_dir_all(&dir);
    }
}
