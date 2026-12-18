//! Fast, bounds-checked little-endian binary writer and reader (zero external dependencies).

use crate::{Aabb, PackError, Result};

/// Little-endian binary encoder backed by a contiguous `Vec<u8>`.
#[derive(Clone, Debug, Default)]
pub struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn write_i8(&mut self, v: i8) {
        self.buf.push(v as u8);
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        self.write_u32(bytes.len() as u32);
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(text) => {
                self.write_u8(1);
                self.write_str(text);
            }
            None => self.write_u8(0),
        }
    }

    #[inline]
    pub fn write_opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(x) => {
                self.write_u8(1);
                self.write_u32(x);
            }
            None => self.write_u8(0),
        }
    }

    #[inline]
    pub fn write_opt_f32(&mut self, v: Option<f32>) {
        match v {
            Some(x) => {
                self.write_u8(1);
                self.write_f32(x);
            }
            None => self.write_u8(0),
        }
    }

    #[inline]
    pub fn write_f32_array<const N: usize>(&mut self, v: [f32; N]) {
        for x in v {
            self.write_f32(x);
        }
    }

    #[inline]
    pub fn write_f32x3(&mut self, v: [f32; 3]) {
        self.write_f32_array(v);
    }

    #[inline]
    pub fn write_aabb(&mut self, a: &Aabb) {
        self.write_f32x3(a.min);
        self.write_f32x3(a.max);
    }
}

/// Little-endian bounds-checked binary decoder over a byte slice.
#[derive(Clone, Copy, Debug)]
pub struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn read_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| PackError::InvalidData("binary read offset overflow".into()))?;
        if end > self.data.len() {
            return Err(PackError::InvalidData(format!(
                "unexpected EOF: need {len} bytes at {}, len {}",
                self.pos,
                self.data.len()
            )));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    pub fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(s);
        Ok(arr)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    #[inline]
    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    pub fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    pub fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    pub fn read_str(&mut self) -> Result<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_slice(len)?;
        std::str::from_utf8(bytes)
            .map(ToString::to_string)
            .map_err(|_| PackError::InvalidData("invalid UTF-8 string in binary pack".into()))
    }

    #[inline]
    pub fn read_opt_str(&mut self) -> Result<Option<String>> {
        if self.read_u8()? != 0 {
            Ok(Some(self.read_str()?))
        } else {
            Ok(None)
        }
    }

    #[inline]
    pub fn read_opt_u32(&mut self) -> Result<Option<u32>> {
        if self.read_u8()? != 0 {
            Ok(Some(self.read_u32()?))
        } else {
            Ok(None)
        }
    }

    #[inline]
    pub fn read_opt_f32(&mut self) -> Result<Option<f32>> {
        if self.read_u8()? != 0 {
            Ok(Some(self.read_f32()?))
        } else {
            Ok(None)
        }
    }

    #[inline]
    pub fn read_f32_array<const N: usize>(&mut self) -> Result<[f32; N]> {
        let mut out = [0.0f32; N];
        for slot in &mut out {
            *slot = self.read_f32()?;
        }
        Ok(out)
    }

    #[inline]
    pub fn read_f32x3(&mut self) -> Result<[f32; 3]> {
        self.read_f32_array()
    }

    #[inline]
    pub fn read_aabb(&mut self) -> Result<Aabb> {
        Ok(Aabb {
            min: self.read_f32x3()?,
            max: self.read_f32x3()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binio_roundtrip_and_eof_guard() {
        let mut w = BinWriter::new();
        w.write_u8(7);
        w.write_i16(-1234);
        w.write_u64(0x1122_3344_5566_7788);
        w.write_str("hello-汉字");
        w.write_opt_u32(Some(42));
        w.write_opt_str(None);
        w.write_f32x3([1.0, -2.5, 3.25]);

        let bytes = w.into_bytes();
        let mut r = BinReader::new(&bytes);
        assert_eq!(r.read_u8().unwrap(), 7);
        assert_eq!(r.read_i16().unwrap(), -1234);
        assert_eq!(r.read_u64().unwrap(), 0x1122_3344_5566_7788);
        assert_eq!(r.read_str().unwrap(), "hello-汉字");
        assert_eq!(r.read_opt_u32().unwrap(), Some(42));
        assert_eq!(r.read_opt_str().unwrap(), None);
        assert_eq!(r.read_f32x3().unwrap(), [1.0, -2.5, 3.25]);
        assert_eq!(r.remaining(), 0);
        assert!(r.read_u8().is_err());
    }
}
