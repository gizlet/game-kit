//! Pure-Rust, backend-agnostic dynamic TTF/OTF/TTC CJK + Latin glyph cache (`ab_glyph`)
//! with lazy zero-copy table parsing, single-atlas batching (`1024x512` `RGBA8`, solid white
//! corner block for UI quads), and automatic fallback to an embedded 8x8 ASCII bitmap font.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont};

pub use ab_glyph::FontVec;

pub const DYNAMIC_ATLAS_W: usize = 1024;
pub const DYNAMIC_ATLAS_H: usize = 512;

const BITMAP_ATLAS_W: usize = 128;
const BITMAP_ATLAS_H: usize = 48;

#[derive(Clone, Debug, Default)]
pub struct FontConfig {
    pub explicit_path: Option<PathBuf>,
    pub force_bitmap: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct CachedGlyph {
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    pub width: f32,
    pub height: f32,
    pub xmin: f32,
    pub ymin: f32,
    pub advance: f32,
}

struct DynamicTtfAtlas {
    font: FontVec,
    /// Ratio `(ascent - descent) / units_per_em` converting CSS/em `px` to `ab_glyph::PxScale`
    /// so visual sizing stays identical across fonts with differing vertical metrics.
    em_to_px_ratio: f32,
    font_name: String,
    rgba: Vec<u8>,
    cache: HashMap<(char, u16), CachedGlyph>,
    cursor_x: usize,
    cursor_y: usize,
    shelf_h: usize,
    dirty_y_min: usize,
    dirty_y_max: usize,
    full_dirty: bool,
}

impl DynamicTtfAtlas {
    fn new(font: FontVec, font_name: String) -> Self {
        let em_to_px_ratio = font
            .units_per_em()
            .filter(|&u| u > 0.0 && u.is_finite())
            .map(|u| {
                let h = font.height_unscaled();
                if h > 0.0 && h.is_finite() {
                    h / u
                } else {
                    1.0
                }
            })
            .unwrap_or(1.0);
        let mut rgba = vec![0u8; DYNAMIC_ATLAS_W * DYNAMIC_ATLAS_H * 4];
        write_white_corner(&mut rgba, DYNAMIC_ATLAS_W);
        Self {
            font,
            em_to_px_ratio,
            font_name,
            rgba,
            cache: HashMap::with_capacity(512),
            cursor_x: 0,
            cursor_y: 6,
            shelf_h: 0,
            dirty_y_min: 0,
            dirty_y_max: DYNAMIC_ATLAS_H,
            full_dirty: true,
        }
    }

    fn reset_if_nearly_full(&mut self) {
        if self.cursor_y + self.shelf_h + 36 >= DYNAMIC_ATLAS_H {
            self.cache.clear();
            let start = 6 * DYNAMIC_ATLAS_W * 4;
            self.rgba[start..].fill(0);
            self.cursor_x = 0;
            self.cursor_y = 6;
            self.shelf_h = 0;
            self.dirty_y_min = 6;
            self.dirty_y_max = DYNAMIC_ATLAS_H;
            self.full_dirty = true;
        }
    }

    fn px_for_scale(scale: f32) -> f32 {
        if scale >= 1.5 {
            (12.0 * scale).round()
        } else {
            (12.5 * scale).round().max(11.0)
        }
    }

    #[inline]
    fn ab_scale(&self, px: f32) -> PxScale {
        PxScale::from(px * self.em_to_px_ratio)
    }

    fn ascent(&self, scale: f32) -> f32 {
        let px = Self::px_for_scale(scale);
        let asc = self.font.as_scaled(self.ab_scale(px)).ascent();
        if asc > 0.0 && asc.is_finite() {
            asc
        } else {
            px * 0.82
        }
    }

    fn measure_char(&self, ch: char, px: f32) -> f32 {
        if let Some(&g) = self.cache.get(&(ch, px.round() as u16)) {
            return g.advance;
        }
        let scaled = self.font.as_scaled(self.ab_scale(px));
        scaled.h_advance(self.font.glyph_id(ch))
    }

    fn get_or_rasterize(&mut self, ch: char, scale: f32) -> CachedGlyph {
        let px = Self::px_for_scale(scale);
        let key = (ch, px.round() as u16);
        if let Some(&g) = self.cache.get(&key) {
            return g;
        }

        let px_scale = self.ab_scale(px);
        let gid = self.font.glyph_id(ch);
        let advance = self.font.as_scaled(px_scale).h_advance(gid);
        let glyph = gid.with_scale_and_position(px_scale, point(0.0, 0.0));
        let Some(outlined) = self.font.outline_glyph(glyph) else {
            let g = CachedGlyph {
                u0: 0.0,
                v0: 0.0,
                u1: 0.0,
                v1: 0.0,
                width: 0.0,
                height: 0.0,
                xmin: 0.0,
                ymin: 0.0,
                advance,
            };
            self.cache.insert(key, g);
            return g;
        };

        let bb = outlined.px_bounds();
        let gw = bb.width().ceil().max(0.0) as usize;
        let gh = bb.height().ceil().max(0.0) as usize;
        let xmin = bb.min.x;
        // Convert ab_glyph y-down baseline bounds to y-up `ymin` so `baseline - ymin - height == baseline + bb.min.y`.
        let ymin = -bb.max.y;
        if gw == 0 || gh == 0 {
            let g = CachedGlyph {
                u0: 0.0,
                v0: 0.0,
                u1: 0.0,
                v1: 0.0,
                width: 0.0,
                height: 0.0,
                xmin,
                ymin,
                advance,
            };
            self.cache.insert(key, g);
            return g;
        }

        if self.cursor_x + gw + 1 > DYNAMIC_ATLAS_W {
            self.cursor_x = 0;
            self.cursor_y += self.shelf_h + 1;
            self.shelf_h = 0;
        }
        if self.cursor_y + gh + 1 > DYNAMIC_ATLAS_H {
            // Emergency wrap if a single frame exhausts the whole atlas (very unlikely at 1024x512).
            return CachedGlyph {
                u0: 0.0,
                v0: 0.0,
                u1: 0.0,
                v1: 0.0,
                width: 0.0,
                height: 0.0,
                xmin,
                ymin,
                advance,
            };
        }

        let ox = self.cursor_x;
        let oy = self.cursor_y;
        self.cursor_x += gw + 1;
        if gh > self.shelf_h {
            self.shelf_h = gh;
        }

        // Rasterize analytical coverage directly into the RGBA8 atlas without an intermediate Vec.
        let rgba = &mut self.rgba;
        outlined.draw(|gx, gy, cov| {
            let x = gx as usize;
            let y = gy as usize;
            if x < gw && y < gh {
                let a = raster_coverage_alpha(cov, px);
                let o = ((oy + y) * DYNAMIC_ATLAS_W + ox + x) * 4;
                rgba[o] = 255;
                rgba[o + 1] = 255;
                rgba[o + 2] = 255;
                rgba[o + 3] = a;
            }
        });

        self.dirty_y_min = self.dirty_y_min.min(oy);
        self.dirty_y_max = self.dirty_y_max.max((oy + gh).min(DYNAMIC_ATLAS_H));

        let inv_w = 1.0 / (DYNAMIC_ATLAS_W as f32);
        let inv_h = 1.0 / (DYNAMIC_ATLAS_H as f32);
        let g = CachedGlyph {
            u0: (ox as f32) * inv_w,
            v0: (oy as f32) * inv_h,
            u1: ((ox + gw) as f32) * inv_w,
            v1: ((oy + gh) as f32) * inv_h,
            width: gw as f32,
            height: gh as f32,
            xmin,
            ymin,
            advance,
        };
        self.cache.insert(key, g);
        g
    }
}

/// Contiguous horizontal band of newly rasterized `RGBA8` atlas rows to upload
/// to whichever graphics backend is active (GL `glTexSubImage2D`, Vulkan staging copy, etc.).
#[derive(Clone, Copy, Debug)]
pub struct DirtyRows<'a> {
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub rgba: &'a [u8],
}

enum AtlasBackend {
    Ttf(Box<DynamicTtfAtlas>),
    Bitmap,
}

/// Unified HUD font atlas: dynamic TTF/CJK glyph cache when a system/user font is available,
/// falling back cleanly to the embedded 8x8 ASCII bitmap atlas otherwise.
pub struct FontAtlas {
    backend: AtlasBackend,
}

impl FontAtlas {
    /// Discover a Unicode/CJK system font (or load `--font`), falling back to 8x8 bitmap.
    pub fn from_config(cfg: &FontConfig) -> Self {
        if !cfg.force_bitmap {
            if let Some((font, name)) = discover_system_font(cfg.explicit_path.as_deref()) {
                return Self {
                    backend: AtlasBackend::Ttf(Box::new(DynamicTtfAtlas::new(font, name))),
                };
            }
        }
        Self {
            backend: AtlasBackend::Bitmap,
        }
    }

    pub fn bitmap_only() -> Self {
        Self {
            backend: AtlasBackend::Bitmap,
        }
    }

    pub fn is_ttf(&self) -> bool {
        matches!(self.backend, AtlasBackend::Ttf(_))
    }

    pub fn font_name(&self) -> &str {
        match &self.backend {
            AtlasBackend::Ttf(t) => &t.font_name,
            AtlasBackend::Bitmap => "embedded-8x8-bitmap",
        }
    }

    pub fn atlas_dims(&self) -> (usize, usize) {
        match &self.backend {
            AtlasBackend::Ttf(_) => (DYNAMIC_ATLAS_W, DYNAMIC_ATLAS_H),
            AtlasBackend::Bitmap => (BITMAP_ATLAS_W, BITMAP_ATLAS_H),
        }
    }

    /// UV coordinate pointing squarely inside the solid white `[255,255,255,255]` block
    /// so all UI rectangles, panels, bars, and lines share the exact same single draw call.
    pub fn white_uv(&self) -> (f32, f32) {
        match &self.backend {
            AtlasBackend::Ttf(_) => (1.5 / DYNAMIC_ATLAS_W as f32, 1.5 / DYNAMIC_ATLAS_H as f32),
            AtlasBackend::Bitmap => (124.0 / BITMAP_ATLAS_W as f32, 44.0 / BITMAP_ATLAS_H as f32),
        }
    }

    /// Visual glyph height in screen pixels for the given UI scale (`1.0` at 480p, `2.0` at 720p).
    pub fn text_height(&self, scale: f32) -> f32 {
        match &self.backend {
            AtlasBackend::Ttf(_) => DynamicTtfAtlas::px_for_scale(scale),
            AtlasBackend::Bitmap => 8.0 * scale,
        }
    }

    /// Initial RGBA buffer for uploading via `glTexImage2D`.
    pub fn initial_rgba(&self) -> Vec<u8> {
        match &self.backend {
            AtlasBackend::Ttf(t) => t.rgba.clone(),
            AtlasBackend::Bitmap => build_bitmap_atlas_rgba(),
        }
    }

    /// Call once at the start of each HUD frame so any atlas reset happens BEFORE vertices are built.
    pub fn begin_frame(&mut self) {
        if let AtlasBackend::Ttf(t) = &mut self.backend {
            t.reset_if_nearly_full();
        }
    }

    /// Return and clear the dirty row band of newly rasterized glyphs (if any) so the caller's
    /// graphics backend can upload only the updated `RGBA8` rows.
    pub fn take_dirty_rows(&mut self) -> Option<DirtyRows<'_>> {
        let AtlasBackend::Ttf(t) = &mut self.backend else {
            return None;
        };
        if !t.full_dirty && t.dirty_y_min >= t.dirty_y_max {
            return None;
        }
        let y0 = if t.full_dirty { 0 } else { t.dirty_y_min };
        let y1 = if t.full_dirty {
            DYNAMIC_ATLAS_H
        } else {
            t.dirty_y_max.min(DYNAMIC_ATLAS_H)
        };
        t.dirty_y_min = DYNAMIC_ATLAS_H;
        t.dirty_y_max = 0;
        t.full_dirty = false;
        let rows = y1.saturating_sub(y0);
        if rows == 0 {
            return None;
        }
        let start = y0 * DYNAMIC_ATLAS_W * 4;
        let end = y1 * DYNAMIC_ATLAS_W * 4;
        Some(DirtyRows {
            y: y0,
            width: DYNAMIC_ATLAS_W,
            height: rows,
            rgba: &t.rgba[start..end],
        })
    }

    /// Exact rendered width in screen pixels.
    pub fn measure_text(&self, text: &str, scale: f32) -> f32 {
        match &self.backend {
            AtlasBackend::Ttf(t) => {
                let px = DynamicTtfAtlas::px_for_scale(scale);
                let mut w = 0.0f32;
                for ch in text.chars() {
                    w += t.measure_char(ch, px);
                }
                w
            }
            AtlasBackend::Bitmap => (text.chars().count() as f32) * 8.0 * scale,
        }
    }

    /// Truncate `text` with `"..."` so its rendered width fits cleanly within `max_px`.
    pub fn truncate_to_width(&self, text: &str, scale: f32, max_px: f32) -> String {
        if max_px <= 1.0 || self.measure_text(text, scale) <= max_px {
            return text.to_string();
        }
        let ell = "...";
        let ell_w = self.measure_text(ell, scale);
        if max_px <= ell_w {
            let mut out = String::new();
            let mut acc = 0.0;
            for ch in text.chars() {
                let cw = self.char_advance(ch, scale);
                if acc + cw > max_px {
                    break;
                }
                out.push(ch);
                acc += cw;
            }
            return out;
        }
        let budget = max_px - ell_w;
        let mut out = String::new();
        let mut acc = 0.0;
        for ch in text.chars() {
            let cw = self.char_advance(ch, scale);
            if acc + cw > budget {
                break;
            }
            out.push(ch);
            acc += cw;
        }
        out.push_str(ell);
        out
    }

    /// Pixel-accurate word wrap supporting BOTH Latin spaces AND CJK character boundaries!
    pub fn wrap_text_px(&self, text: &str, scale: f32, max_px: f32) -> Vec<String> {
        let budget = max_px.max(32.0);
        let mut lines = Vec::new();
        let space_w = self.char_advance(' ', scale);

        for para in text.split('\n') {
            if para.trim().is_empty() {
                lines.push(String::new());
                continue;
            }

            let mut cur = String::new();
            let mut cur_w = 0.0f32;

            // Tokenize into CJK individual characters vs Latin/numeric runs vs whitespace.
            let mut chars = para.chars().peekable();
            while let Some(ch) = chars.next() {
                if ch.is_whitespace() {
                    if !cur.is_empty() && !cur.ends_with(' ') && cur_w + space_w <= budget {
                        cur.push(' ');
                        cur_w += space_w;
                    }
                    continue;
                }

                if is_cjk_breakable(ch) {
                    let cw = self.char_advance(ch, scale);
                    if !cur.is_empty() && cur_w + cw > budget {
                        lines.push(cur.trim_end().to_string());
                        cur.clear();
                        cur_w = 0.0;
                    }
                    cur.push(ch);
                    cur_w += cw;
                } else {
                    // Collect a full Latin/ASCII token until whitespace or CJK break
                    let mut word = String::new();
                    word.push(ch);
                    while let Some(&next) = chars.peek() {
                        if next.is_whitespace() || is_cjk_breakable(next) {
                            break;
                        }
                        word.push(chars.next().unwrap());
                    }
                    let ww = self.measure_text(&word, scale);
                    if !cur.is_empty() && cur_w + ww > budget {
                        lines.push(cur.trim_end().to_string());
                        cur.clear();
                        cur_w = 0.0;
                    }
                    if ww <= budget {
                        cur.push_str(&word);
                        cur_w += ww;
                    } else {
                        // Break overlong token character-by-character so it never overflows panel width.
                        for wch in word.chars() {
                            let cw = self.char_advance(wch, scale);
                            if !cur.is_empty() && cur_w + cw > budget {
                                lines.push(cur.trim_end().to_string());
                                cur.clear();
                                cur_w = 0.0;
                            }
                            cur.push(wch);
                            cur_w += cw;
                        }
                    }
                }
            }

            if !cur.trim_end().is_empty() {
                lines.push(cur.trim_end().to_string());
            }
        }

        if lines.is_empty() {
            lines.push(String::new());
        }
        lines
    }

    fn char_advance(&self, ch: char, scale: f32) -> f32 {
        match &self.backend {
            AtlasBackend::Ttf(t) => t.measure_char(ch, DynamicTtfAtlas::px_for_scale(scale)),
            AtlasBackend::Bitmap => 8.0 * scale,
        }
    }

    /// Emit positioned glyph quads via `emit(x0, y0, x1, y1, u0, v0, u1, v1)`.
    /// `y` is the top edge of the text line; TTF glyphs align cleanly along a shared baseline.
    pub fn layout_text<F>(&mut self, x: f32, y: f32, scale: f32, text: &str, mut emit: F)
    where
        F: FnMut(f32, f32, f32, f32, f32, f32, f32, f32),
    {
        match &mut self.backend {
            AtlasBackend::Ttf(t) => {
                let baseline = (y + t.ascent(scale)).round();
                let mut cx = x;
                for ch in text.chars() {
                    let g = t.get_or_rasterize(ch, scale);
                    if g.width > 0.0 && g.height > 0.0 {
                        let gx0 = (cx + g.xmin).round();
                        let gy0 = (baseline - g.ymin - g.height).round();
                        emit(
                            gx0,
                            gy0,
                            gx0 + g.width,
                            gy0 + g.height,
                            g.u0,
                            g.v0,
                            g.u1,
                            g.v1,
                        );
                    }
                    cx += g.advance;
                }
            }
            AtlasBackend::Bitmap => {
                let step = (8.0 * scale).round();
                let mut cx = x.round();
                let py = y.round();
                for ch in text.chars() {
                    let code = ch as u32;
                    let idx = if (0x20..=0x7E).contains(&code) {
                        (code - 0x20) as usize
                    } else {
                        (b'?' - 0x20) as usize
                    };
                    if idx != 0 {
                        let col = idx % 16;
                        let row = idx / 16;
                        let u0 = (col * 8) as f32 / BITMAP_ATLAS_W as f32;
                        let v0 = (row * 8) as f32 / BITMAP_ATLAS_H as f32;
                        let u1 = ((col + 1) * 8) as f32 / BITMAP_ATLAS_W as f32;
                        let v1 = ((row + 1) * 8) as f32 / BITMAP_ATLAS_H as f32;
                        emit(cx, py, cx + step, py + step, u0, v0, u1, v1);
                    }
                    cx += step;
                }
            }
        }
    }

    /// Rasterize a single glyph for diagnostics/testing; returns `(width, height, non_zero_pixels)`.
    pub fn probe_glyph(&mut self, ch: char, scale: f32) -> (usize, usize, usize) {
        match &mut self.backend {
            AtlasBackend::Ttf(t) => {
                let px = DynamicTtfAtlas::px_for_scale(scale);
                let glyph = t
                    .font
                    .glyph_id(ch)
                    .with_scale_and_position(t.ab_scale(px), point(0.0, 0.0));
                if let Some(outlined) = t.font.outline_glyph(glyph) {
                    let bb = outlined.px_bounds();
                    let gw = bb.width().ceil().max(0.0) as usize;
                    let gh = bb.height().ceil().max(0.0) as usize;
                    let mut nz = 0usize;
                    outlined.draw(|_, _, cov| {
                        if (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 > 0 {
                            nz += 1;
                        }
                    });
                    (gw, gh, nz)
                } else {
                    (0, 0, 0)
                }
            }
            AtlasBackend::Bitmap => {
                let code = ch as u32;
                if (0x20..=0x7E).contains(&code) {
                    let g = FONT_8X8[(code - 0x20) as usize];
                    let nz: usize = g.iter().map(|b| b.count_ones() as usize).sum();
                    (8, 8, nz)
                } else {
                    (8, 8, 0)
                }
            }
        }
    }
}

/// Convert analytical glyph coverage `cov` in `[0, 1]` to an 8-bit alpha value.
/// At small handheld pixel sizes (`px <= 22`), thin CJK and Latin strokes can read faint on
/// low-DPI LCD panels; a mild gamma-0.75 lift strengthens mid-gray stroke coverage while
/// preserving exact `0` and `255` endpoints and smooth anti-aliased edges.
#[inline]
fn raster_coverage_alpha(cov: f32, px: f32) -> u8 {
    let c = cov.clamp(0.0, 1.0);
    let lifted = if px <= 22.0 && c > 0.0 && c < 1.0 {
        c.powf(0.75)
    } else {
        c
    };
    (lifted * 255.0 + 0.5) as u8
}

fn write_white_corner(rgba: &mut [u8], stride_w: usize) {
    for py in 0..4usize {
        for px in 0..4usize {
            let o = (py * stride_w + px) * 4;
            rgba[o] = 255;
            rgba[o + 1] = 255;
            rgba[o + 2] = 255;
            rgba[o + 3] = 255;
        }
    }
}

#[inline]
pub fn is_cjk_breakable(ch: char) -> bool {
    let u = ch as u32;
    matches!(
        u,
        0x00B7
            | 0x2014
            | 0x2018..=0x201F
            | 0x2026
            | 0x2E80..=0x2FFF
            | 0x3000..=0x303F
            | 0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
    )
}

fn has_cjk_and_latin<F: Font>(font: &F) -> bool {
    font.glyph_id('A').0 != 0
        && font.glyph_id('0').0 != 0
        && font.glyph_id('汉').0 != 0
        && font.glyph_id('字').0 != 0
}

fn try_load_font_file(path: &Path, require_cjk: bool) -> Option<(FontVec, String)> {
    let bytes = fs::read(path).ok()?;
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("system.ttf")
        .to_string();

    // Probe collection indices 0..6 via zero-copy `FontRef` for `.ttc`/`.otc` collections
    // (or 0 for `.ttf`/`.otf`) so we never duplicate the font file buffer during selection.
    let is_ttc = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("ttc") || e.eq_ignore_ascii_case("otc"))
        .unwrap_or(false);
    let max_idx = if is_ttc { 6 } else { 1 };

    let mut fallback_latin_idx: Option<u32> = None;
    for idx in 0..max_idx {
        let Ok(face) = FontRef::try_from_slice_and_index(&bytes, idx) else {
            continue;
        };
        if has_cjk_and_latin(&face) {
            let font = FontVec::try_from_vec_and_index(bytes, idx).ok()?;
            return Some((font, format!("{fname}#{idx}")));
        }
        if !require_cjk && fallback_latin_idx.is_none() && face.glyph_id('A').0 != 0 {
            fallback_latin_idx = Some(idx);
        }
    }
    let idx = fallback_latin_idx?;
    let font = FontVec::try_from_vec_and_index(bytes, idx).ok()?;
    Some((font, fname))
}

fn collect_font_dir_candidates(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 3 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_font_dir_candidates(&p, out, depth + 1);
        } else if p.is_file() {
            let ext_ok = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| {
                    e.eq_ignore_ascii_case("ttf")
                        || e.eq_ignore_ascii_case("otf")
                        || e.eq_ignore_ascii_case("ttc")
                        || e.eq_ignore_ascii_case("otc")
                })
                .unwrap_or(false);
            if ext_ok {
                out.push(p);
            }
        }
    }
}

const GIZLET_RUNTIME_FONT_CANDIDATES: &[&str] = &[
    "/run/gizlet-ota-runtime/share/fonts/GizletSans-Bold.ttf",
    "/data/device/runtime/1-current/share/fonts/GizletSans-Bold.ttf",
    "/data/device/runtime/1/share/fonts/GizletSans-Bold.ttf",
    "/var/lib/gizlet/device/runtime/1/share/fonts/GizletSans-Bold.ttf",
    "/usr/share/fonts/gizlet/GizletSans-Bold.ttf",
    "/run/gizlet-ota-runtime/share/fonts/GizletSans-Regular.ttf",
    "/data/device/runtime/1-current/share/fonts/GizletSans-Regular.ttf",
    "/data/device/runtime/1/share/fonts/GizletSans-Regular.ttf",
    "/var/lib/gizlet/device/runtime/1/share/fonts/GizletSans-Regular.ttf",
    "/usr/share/fonts/gizlet/GizletSans.ttf",
    "/usr/share/fonts/gizlet/GizletSans-Regular.ttf",
    "/usr/share/fonts/truetype/gizlet/GizletSans.ttf",
];

fn gizlet_font_priority(path: &Path) -> (u8, String) {
    let low = path.to_string_lossy().to_ascii_lowercase();
    let prio = if low.contains("gizlet") && low.contains("bold") {
        0
    } else if low.contains("gizlet") {
        1
    } else if low.contains("cjk") || low.contains("sc") || low.contains("hans") {
        2
    } else if low.contains("sans") {
        3
    } else {
        4
    };
    (prio, low)
}

/// Discover a Gizlet OS Runtime font (preferring `GizletSans-Bold.ttf`, which combines
/// Atkinson Hyperlegible Next + Noto Sans CJK SC) from `$GIZLET_FONT_DIR` or standard
/// Gizlet OS Runtime 1 mount paths. Returns `None` on desktop hosts without Gizlet fonts.
pub fn discover_gizlet_font() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("GIZLET_FONT_DIR") {
        let dir_path = PathBuf::from(dir.trim());
        if dir_path.is_dir() {
            let mut cands = Vec::new();
            collect_font_dir_candidates(&dir_path, &mut cands, 0);
            cands.sort_by_key(|p| gizlet_font_priority(p));
            for p in &cands {
                if try_load_font_file(p, true).is_some() {
                    return Some(p.clone());
                }
            }
            for p in &cands {
                if try_load_font_file(p, false).is_some() {
                    return Some(p.clone());
                }
            }
        }
    }
    for p in GIZLET_RUNTIME_FONT_CANDIDATES {
        let path = Path::new(p);
        if path.is_file() {
            return Some(path.to_path_buf());
        }
    }
    None
}

/// Auto-discover a Unicode/CJK TTF/OTF/TTC font:
/// 1. `--font <path>` explicit override
/// 2. `$GIZLET_FONT_DIR` (Gizlet OS Runtime 1 ships Gizlet Sans CJK + Latin)
/// 3. Standard Gizlet OS / Linux / macOS / Windows system CJK fonts
pub fn discover_system_font(explicit: Option<&Path>) -> Option<(FontVec, String)> {
    // 1. Explicit CLI override
    if let Some(p) = explicit {
        if let Some(loaded) = try_load_font_file(p, false) {
            return Some(loaded);
        }
    }

    // 2. `$GIZLET_FONT_DIR`
    if let Ok(dir) = std::env::var("GIZLET_FONT_DIR") {
        let dir_path = PathBuf::from(dir.trim());
        if dir_path.is_dir() {
            let mut cands = Vec::new();
            collect_font_dir_candidates(&dir_path, &mut cands, 0);
            cands.sort_by_key(|p| gizlet_font_priority(p));
            for p in &cands {
                if let Some(loaded) = try_load_font_file(p, true) {
                    return Some(loaded);
                }
            }
            for p in &cands {
                if let Some(loaded) = try_load_font_file(p, false) {
                    return Some(loaded);
                }
            }
        }
    }

    // 3. Gizlet OS Runtime 1 fonts
    for p in GIZLET_RUNTIME_FONT_CANDIDATES {
        let path = Path::new(p);
        if path.is_file() {
            if let Some(loaded) = try_load_font_file(path, true) {
                return Some(loaded);
            }
        }
    }

    // 4. System CJK fonts (Linux / macOS / Windows)
    const SYSTEM_CJK_CANDIDATES: &[&str] = &[
        // Linux CJK fonts
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        // macOS CJK sans-serif fonts (ordered by compatibility & clarity)
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        // Windows CJK sans-serif fonts
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
    ];
    for p in SYSTEM_CJK_CANDIDATES {
        let path = Path::new(p);
        if path.is_file() {
            if let Some(loaded) = try_load_font_file(path, true) {
                return Some(loaded);
            }
        }
    }

    // 5. Fallback to any clean Latin sans TTF if no CJK font exists on host
    const SYSTEM_LATIN_CANDIDATES: &[&str] = &[
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ];
    for p in SYSTEM_LATIN_CANDIDATES {
        let path = Path::new(p);
        if path.is_file() {
            if let Some(loaded) = try_load_font_file(path, false) {
                return Some(loaded);
            }
        }
    }

    None
}

/// Build the 128x48 RGBA8 font atlas from the embedded 8x8 ASCII bitmap table.
pub fn build_bitmap_atlas_rgba() -> Vec<u8> {
    let mut rgba = vec![0u8; BITMAP_ATLAS_W * BITMAP_ATLAS_H * 4];
    for (idx, glyph) in FONT_8X8.iter().enumerate() {
        let col = idx % 16;
        let row = idx / 16;
        for (gy, &bits) in glyph.iter().enumerate() {
            for gx in 0..8usize {
                if (bits & (0x80 >> gx)) != 0 {
                    let px = col * 8 + gx;
                    let py = row * 8 + gy;
                    let o = (py * BITMAP_ATLAS_W + px) * 4;
                    rgba[o] = 255;
                    rgba[o + 1] = 255;
                    rgba[o + 2] = 255;
                    rgba[o + 3] = 255;
                }
            }
        }
    }
    // Cell 95 (col=15, row=5): solid white block for rectangles/reticle
    for py in 40..48usize {
        for px in 120..128usize {
            let o = (py * BITMAP_ATLAS_W + px) * 4;
            rgba[o] = 255;
            rgba[o + 1] = 255;
            rgba[o + 2] = 255;
            rgba[o + 3] = 255;
        }
    }
    rgba
}

/// Clean-room 8x8 monochrome ASCII bitmap font covering 0x20 (' ') through 0x7E ('~').
const FONT_8X8: [[u8; 8]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' ' 0x20
    [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00], // '!'
    [0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x24, 0x7E, 0x24, 0x24, 0x7E, 0x24, 0x00, 0x00], // '#'
    [0x18, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x18, 0x00], // '$'
    [0x62, 0x64, 0x08, 0x10, 0x26, 0x46, 0x00, 0x00], // '%'
    [0x30, 0x48, 0x30, 0x56, 0x44, 0x3A, 0x00, 0x00], // '&'
    [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00], // '''
    [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00], // '('
    [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00], // ')'
    [0x00, 0x44, 0x28, 0x7C, 0x28, 0x44, 0x00, 0x00], // '*'
    [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30], // ','
    [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00], // '.'
    [0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x00, 0x00], // '/'
    [0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00], // '0'
    [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00], // '1'
    [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00], // '2'
    [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00], // '3'
    [0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00], // '4'
    [0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00], // '5'
    [0x3C, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x3C, 0x00], // '6'
    [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00], // '7'
    [0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00], // '8'
    [0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00], // '9'
    [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00], // ':'
    [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00], // ';'
    [0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00], // '<'
    [0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00], // '='
    [0x30, 0x18, 0x0C, 0x06, 0x0C, 0x18, 0x30, 0x00], // '>'
    [0x3C, 0x66, 0x06, 0x1C, 0x18, 0x00, 0x18, 0x00], // '?'
    [0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x3C, 0x00], // '@'
    [0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00], // 'A'
    [0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00], // 'B'
    [0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00], // 'C'
    [0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00], // 'D'
    [0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x7E, 0x00], // 'E'
    [0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x60, 0x00], // 'F'
    [0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00], // 'G'
    [0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00], // 'H'
    [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'I'
    [0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00], // 'J'
    [0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00], // 'K'
    [0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00], // 'L'
    [0x63, 0x77, 0x7F, 0x6B, 0x63, 0x63, 0x63, 0x00], // 'M'
    [0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00], // 'N'
    [0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00], // 'O'
    [0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00], // 'P'
    [0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00], // 'Q'
    [0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00], // 'R'
    [0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00], // 'S'
    [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00], // 'T'
    [0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00], // 'U'
    [0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00], // 'V'
    [0x63, 0x63, 0x63, 0x6B, 0x7F, 0x77, 0x63, 0x00], // 'W'
    [0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00], // 'X'
    [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00], // 'Y'
    [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00], // 'Z'
    [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00], // '['
    [0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00], // '\'
    [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00], // ']'
    [0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00], // '_'
    [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x3C, 0x06, 0x3E, 0x66, 0x3E, 0x00], // 'a'
    [0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x00], // 'b'
    [0x00, 0x00, 0x3C, 0x66, 0x60, 0x66, 0x3C, 0x00], // 'c'
    [0x06, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x00], // 'd'
    [0x00, 0x00, 0x3C, 0x66, 0x7E, 0x60, 0x3C, 0x00], // 'e'
    [0x1C, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x00], // 'f'
    [0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x3C], // 'g'
    [0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00], // 'h'
    [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'i'
    [0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x0C, 0x6C, 0x38], // 'j'
    [0x60, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0x00], // 'k'
    [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'l'
    [0x00, 0x00, 0x66, 0x7F, 0x6B, 0x63, 0x63, 0x00], // 'm'
    [0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x00], // 'n'
    [0x00, 0x00, 0x3C, 0x66, 0x66, 0x66, 0x3C, 0x00], // 'o'
    [0x00, 0x00, 0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60], // 'p'
    [0x00, 0x00, 0x3E, 0x66, 0x66, 0x3E, 0x06, 0x06], // 'q'
    [0x00, 0x00, 0x7C, 0x66, 0x60, 0x60, 0x60, 0x00], // 'r'
    [0x00, 0x00, 0x3E, 0x60, 0x3C, 0x06, 0x7C, 0x00], // 's'
    [0x30, 0x30, 0x7C, 0x30, 0x30, 0x34, 0x18, 0x00], // 't'
    [0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00], // 'u'
    [0x00, 0x00, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00], // 'v'
    [0x00, 0x00, 0x63, 0x6B, 0x7F, 0x77, 0x63, 0x00], // 'w'
    [0x00, 0x00, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x00], // 'x'
    [0x00, 0x00, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x3C], // 'y'
    [0x00, 0x00, 0x7E, 0x0C, 0x18, 0x30, 0x7E, 0x00], // 'z'
    [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00], // '{'
    [0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00], // '|'
    [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00], // '}'
    [0x32, 0x4C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // '~'
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn font_atlas_bitmap_fallback_and_cjk_wrapping_work() {
        let bmp = FontAtlas::bitmap_only();
        assert!(!bmp.is_ttf());
        assert_eq!(bmp.measure_text("ABCD", 1.0), 32.0);
        let wrapped = bmp.wrap_text_px("Hello Handheld Toolkit", 1.0, 96.0);
        assert!(wrapped.len() >= 2);
        for line in &wrapped {
            assert!(bmp.measure_text(line, 1.0) <= 96.0 + 0.1);
        }

        // CJK line wrapping splits cleanly on character boundaries even with no spaces!
        let cjk_lines = bmp.wrap_text_px("测试中文自动换行与字体宽度测量", 1.0, 64.0);
        assert!(cjk_lines.len() >= 2);
        for line in &cjk_lines {
            assert!(bmp.measure_text(line, 1.0) <= 64.0 + 0.1);
        }
    }

    #[test]
    fn font_atlas_discovers_system_ttf_and_rasterizes_ascii_and_cjk() {
        let mut atlas = FontAtlas::from_config(&FontConfig::default());
        // On macOS/Linux with system fonts, TTF should auto-discover; verify both ASCII & CJK rasterize!
        if atlas.is_ttf() {
            let (aw, ah, anz) = atlas.probe_glyph('A', 1.0);
            assert!(aw > 0 && ah > 0 && anz > 0, "ASCII 'A' failed to rasterize");
            let (cw, ch, cnz) = atlas.probe_glyph('汉', 1.0);
            assert!(cw > 0 && ch > 0 && cnz > 0, "CJK '汉' failed to rasterize");

            let mut quads = 0usize;
            atlas.layout_text(
                10.0,
                10.0,
                1.0,
                "掌机工具包: ABC 123",
                |_, _, _, _, _, _, _, _| {
                    quads += 1;
                },
            );
            assert!(quads >= 10);
            let dirty = atlas.take_dirty_rows().expect("dirty rows after layout");
            assert!(dirty.height > 0 && dirty.width == DYNAMIC_ATLAS_W);
            assert!(atlas.take_dirty_rows().is_none());

            let wrapped = atlas.wrap_text_px(
                "欢迎使用质子掌机游戏底层工具包，用于跨平台文本排版测试。",
                1.0,
                150.0,
            );
            assert!(wrapped.len() >= 2);
            for line in &wrapped {
                assert!(
                    atlas.measure_text(line, 1.0) <= 155.0,
                    "wrapped line exceeded width: '{line}'"
                );
            }
        }
    }

    #[test]
    fn small_glyph_contrast_lift_preserves_endpoints_and_boosts_midtones() {
        assert_eq!(raster_coverage_alpha(0.0, 16.0), 0);
        assert_eq!(raster_coverage_alpha(1.0, 16.0), 255);
        assert_eq!(raster_coverage_alpha(-0.5, 16.0), 0);
        assert_eq!(raster_coverage_alpha(1.5, 16.0), 255);
        // Small handheld text (<= 22px) lifts mid-gray stroke coverage for crisp LCD legibility.
        let small_mid = raster_coverage_alpha(0.5, 16.0);
        let large_mid = raster_coverage_alpha(0.5, 28.0);
        assert!(
            small_mid > large_mid,
            "small_mid={small_mid} large_mid={large_mid}"
        );
        assert_eq!(large_mid, 128);
    }

    #[test]
    fn gizlet_font_priority_prefers_bold_over_regular() {
        let bold = gizlet_font_priority(Path::new(
            "/run/gizlet-ota-runtime/share/fonts/GizletSans-Bold.ttf",
        ));
        let reg = gizlet_font_priority(Path::new(
            "/run/gizlet-ota-runtime/share/fonts/GizletSans-Regular.ttf",
        ));
        let noto = gizlet_font_priority(Path::new("/usr/share/fonts/NotoSansCJK-Regular.ttc"));
        assert!(bold < reg);
        assert!(reg < noto);
    }
}
