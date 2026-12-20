//! Minimal `sokol_gfx`-style Rust RHI over OpenGL 3.3 Core / OpenGL ES 3.0 and Vulkan 1.3.
//!
//! # Coordinate & Resource Conventions
//! - **Clip space**: Y-up (`+1` at top), depth `Z` in `[0, 1]` (`0` near, `1` far) — matching
//!   WGSL, WebGPU, Vulkan, and Metal. Shaders compiled with `game-kit-shader` apply the exact
//!   per-backend adjustment automatically (SPIR-V flips `Y`; GLSL remaps `Z` to `[-1, 1]`).
//! - **Uploaded textures**: row `0` is `uv.y = 0` (top-left of top-down image buffers) on both GL
//!   and Vulkan.
//! - **Render targets**: check [`GfxCaps::origin_top_left`] when sampling a render target's color
//!   texture (`true` on Vulkan, `false` on GL). [`GfxDevice::read_target_rgba`] always returns
//!   top-to-bottom RGBA8 rows regardless of backend.
//! - **Viewport & scissor**: top-left pixel origin `(x, y)` on all backends.
//! - **WGSL binding slots**:
//!   - Uniform buffers (`set_uniforms(slot, ..)`): `@group(0) @binding(slot)` for `slot` in `0..4`.
//!   - Textures & samplers (`Bindings::textures[slot]`): `@group(1) @binding(slot * 2)` for
//!     `texture_2d<f32>` and `@group(1) @binding(slot * 2 + 1)` for `sampler` (`slot` in `0..4`).

mod pool;

#[cfg(feature = "gl")]
mod gl_backend;

#[cfg(feature = "vk")]
mod vk_backend;

use std::fs::File;
use std::io::Write;
use std::path::Path;

#[cfg(feature = "gl")]
use game_kit_host::gl::Gl;
#[cfg(feature = "sdl")]
use game_kit_host::sdl::{SdlWindow, WindowConfig};

/// Maximum simultaneously bound vertex buffer streams per draw call.
pub const MAX_VERTEX_BUFFERS: usize = 4;
/// Maximum vertex attributes per pipeline.
pub const MAX_VERTEX_ATTRS: usize = 12;
/// Maximum uniform buffer slots per draw call (`@group(0) @binding(0..4)`).
pub const MAX_UNIFORM_SLOTS: usize = 4;
/// Maximum texture+sampler slots per draw call (`@group(1) @binding(0..8)`).
pub const MAX_TEXTURE_SLOTS: usize = 4;

macro_rules! define_handle {
    ($name:ident) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        #[repr(transparent)]
        pub struct $name(pub(crate) u32);

        impl $name {
            pub const INVALID: Self = Self(0);

            #[inline]
            pub const fn is_valid(self) -> bool {
                self.0 != 0
            }

            #[inline]
            pub const fn raw(self) -> u32 {
                self.0
            }
        }
    };
}

define_handle!(BufferId);
define_handle!(TextureId);
define_handle!(ShaderId);
define_handle!(PipelineId);
define_handle!(RenderTargetId);

/// Marker trait for plain-old-data `#[repr(C)]` vertex/uniform structs safe to upload as raw bytes.
///
/// # Safety
/// Every byte of `Self` must be initialized (include explicit `_pad` fields for any alignment gaps
/// in `#[repr(C)]` structs) and `Self` must contain no pointers or interior mutability.
pub unsafe trait GfxPod: Copy + 'static {}

unsafe impl GfxPod for u8 {}
unsafe impl GfxPod for i8 {}
unsafe impl GfxPod for u16 {}
unsafe impl GfxPod for i16 {}
unsafe impl GfxPod for u32 {}
unsafe impl GfxPod for i32 {}
unsafe impl GfxPod for f32 {}
unsafe impl<T: GfxPod, const N: usize> GfxPod for [T; N] {}

/// Declare one or more `#[repr(C)]` structs (with no uninitialized padding bytes) as [`GfxPod`].
#[macro_export]
macro_rules! impl_gfx_pod {
    ($($ty:ty),+ $(,)?) => {
        $(
            unsafe impl $crate::GfxPod for $ty {}
        )+
    };
}

#[inline]
pub fn as_bytes<T: GfxPod>(value: &T) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts((value as *const T) as *const u8, std::mem::size_of::<T>())
    }
}

#[inline]
pub fn slice_as_bytes<T: GfxPod>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

/// Helper to convert an OpenGL `[-1, 1]` NDC depth value (or projection) note:
/// returns a 4×4 column-major matrix mapping Z from `[-1, 1]` to `[0, 1]`.
pub const GL_TO_RHI_DEPTH_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 0.5, 1.0],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Gl,
    Vulkan,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendPreference {
    /// Checks `GAME_KIT_GFX_BACKEND` (`"vk"` / `"vulkan"` / `"gl"`), defaulting to GL when
    /// enabled (or Vulkan when compiled without GL).
    #[default]
    Auto,
    /// Force OpenGL 3.3 Core / OpenGL ES 3.0.
    Gl,
    /// Force Vulkan 1.3 (fails if unavailable).
    Vulkan,
    /// Try Vulkan 1.3 first and fall back to GL on failure.
    VulkanOrGl,
}

#[derive(Clone, Debug)]
pub struct GfxCaps {
    pub backend: BackendKind,
    pub is_gles: bool,
    /// `true` when render target texture UV `(0, 0)` is top-left (Vulkan); `false` on GL.
    pub origin_top_left: bool,
    pub supports_etc2: bool,
    pub supports_wireframe: bool,
    pub max_texture_size: u32,
    pub uniform_buffer_alignment: u32,
    pub renderer_name: String,
    pub version_name: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferKind {
    Vertex,
    Index,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferUsage {
    /// Uploaded once at creation; never passed to [`GfxDevice::update_buffer`].
    Immutable,
    /// Updated occasionally via [`GfxDevice::update_buffer`].
    Dynamic,
    /// Updated once or more per frame (e.g. HUD/particle scratch buffers).
    Stream,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferDesc<'a> {
    pub kind: BufferKind,
    pub usage: BufferUsage,
    /// Capacity in bytes. Ignored when `data` is `Some` and larger.
    pub size: usize,
    pub data: Option<&'a [u8]>,
    pub label: &'a str,
}

impl<'a> Default for BufferDesc<'a> {
    fn default() -> Self {
        Self {
            kind: BufferKind::Vertex,
            usage: BufferUsage::Immutable,
            size: 0,
            data: None,
            label: "",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    Rgba8,
    Rgb565,
    R8,
    Etc2Rgb8,
    Etc2Rgba8,
}

impl TextureFormat {
    pub const fn is_compressed(self) -> bool {
        matches!(self, Self::Etc2Rgb8 | Self::Etc2Rgba8)
    }

    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 => 4,
            Self::Rgb565 => 2,
            Self::R8 => 1,
            Self::Etc2Rgb8 | Self::Etc2Rgba8 => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wrap {
    Repeat,
    ClampToEdge,
    MirroredRepeat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub min_filter: Filter,
    pub mag_filter: Filter,
    pub mip_filter: Option<Filter>,
    pub wrap_u: Wrap,
    pub wrap_v: Wrap,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            min_filter: Filter::Linear,
            mag_filter: Filter::Linear,
            mip_filter: None,
            wrap_u: Wrap::ClampToEdge,
            wrap_v: Wrap::ClampToEdge,
        }
    }
}

impl SamplerDesc {
    pub const fn linear_clamp() -> Self {
        Self {
            min_filter: Filter::Linear,
            mag_filter: Filter::Linear,
            mip_filter: None,
            wrap_u: Wrap::ClampToEdge,
            wrap_v: Wrap::ClampToEdge,
        }
    }

    pub const fn linear_repeat_mips() -> Self {
        Self {
            min_filter: Filter::Linear,
            mag_filter: Filter::Linear,
            mip_filter: Some(Filter::Linear),
            wrap_u: Wrap::Repeat,
            wrap_v: Wrap::Repeat,
        }
    }

    pub const fn nearest_clamp() -> Self {
        Self {
            min_filter: Filter::Nearest,
            mag_filter: Filter::Nearest,
            mip_filter: None,
            wrap_u: Wrap::ClampToEdge,
            wrap_v: Wrap::ClampToEdge,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TextureMip<'a> {
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
pub struct TextureDesc<'a> {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub sampler: SamplerDesc,
    /// Optional explicit mip chain starting at level 0. Empty allocates an uninitialized texture
    /// (zero-filled on uncompressed upload when updated later).
    pub mips: &'a [TextureMip<'a>],
    /// Generate mipmaps on the GPU from mip 0 (uncompressed textures only).
    pub generate_mipmaps: bool,
    pub label: &'a str,
}

impl<'a> Default for TextureDesc<'a> {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8,
            sampler: SamplerDesc::linear_clamp(),
            mips: &[],
            generate_mipmaps: false,
            label: "",
        }
    }
}

/// Precompiled per-backend shader bundle (typically generated offline by `game-kit-shader` from
/// a single `.wgsl` file, or hand-authored when overriding an individual shader).
#[derive(Clone, Copy, Debug)]
pub struct ShaderDesc<'a> {
    pub glsl330_vert: &'a str,
    pub glsl330_frag: &'a str,
    pub glsl300es_vert: &'a str,
    pub glsl300es_frag: &'a str,
    /// Little-endian SPIR-V bytecode words for Vulkan vertex entry point `vs_main` (or `main`).
    pub spirv_vert: &'a [u8],
    /// Little-endian SPIR-V bytecode words for Vulkan fragment entry point `fs_main` (or `main`).
    pub spirv_frag: &'a [u8],
    pub entry_vert: &'a str,
    pub entry_frag: &'a str,
    /// GLSL uniform block names belonging to each UBO binding slot (`0..4`).
    pub ubo_names_gl: [&'a [&'a str]; MAX_UNIFORM_SLOTS],
    /// GLSL combined `sampler2D` names belonging to each texture slot (`0..4`).
    pub sampler_names_gl: [&'a [&'a str]; MAX_TEXTURE_SLOTS],
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    Float,
    Float2,
    Float3,
    Float4,
    UByte4Norm,
    UByte4,
    Short2Norm,
    Short4Norm,
    Int,
    Int2,
    Int4,
    UInt,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VertexStep {
    #[default]
    PerVertex,
    PerInstance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttr {
    pub location: u32,
    pub offset: u32,
    pub format: VertexFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexBufferLayout<'a> {
    pub stride: u32,
    pub step: VertexStep,
    pub attrs: &'a [VertexAttr],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Primitive {
    #[default]
    Triangles,
    TriangleStrip,
    Lines,
    LineStrip,
    Points,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexType {
    U16,
    U32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CullMode {
    #[default]
    None,
    Front,
    Back,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FrontFace {
    #[default]
    Ccw,
    Cw,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillMode {
    #[default]
    Fill,
    Line,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Compare {
    Never,
    #[default]
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthState {
    pub test: bool,
    pub write: bool,
    pub compare: Compare,
}

impl Default for DepthState {
    fn default() -> Self {
        Self::DISABLED
    }
}

impl DepthState {
    pub const DISABLED: Self = Self {
        test: false,
        write: false,
        compare: Compare::Always,
    };

    pub const LESS_WRITE: Self = Self {
        test: true,
        write: true,
        compare: Compare::Less,
    };

    pub const LESS_READ: Self = Self {
        test: true,
        write: false,
        compare: Compare::Less,
    };

    pub const LEQUAL_WRITE: Self = Self {
        test: true,
        write: true,
        compare: Compare::LessEqual,
    };

    pub const LEQUAL_READ: Self = Self {
        test: true,
        write: false,
        compare: Compare::LessEqual,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    DstColor,
    OneMinusDstColor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendState {
    pub src_rgb: BlendFactor,
    pub dst_rgb: BlendFactor,
    pub op_rgb: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub op_alpha: BlendOp,
}

impl BlendState {
    pub const ALPHA: Self = Self {
        src_rgb: BlendFactor::SrcAlpha,
        dst_rgb: BlendFactor::OneMinusSrcAlpha,
        op_rgb: BlendOp::Add,
        src_alpha: BlendFactor::SrcAlpha,
        dst_alpha: BlendFactor::OneMinusSrcAlpha,
        op_alpha: BlendOp::Add,
    };

    pub const ADDITIVE: Self = Self {
        src_rgb: BlendFactor::SrcAlpha,
        dst_rgb: BlendFactor::One,
        op_rgb: BlendOp::Add,
        src_alpha: BlendFactor::SrcAlpha,
        dst_alpha: BlendFactor::One,
        op_alpha: BlendOp::Add,
    };
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolygonOffset {
    pub factor: f32,
    pub units: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PipelineDesc<'a> {
    pub shader: ShaderId,
    pub vertex_buffers: &'a [VertexBufferLayout<'a>],
    pub primitive: Primitive,
    pub cull: CullMode,
    pub front_face: FrontFace,
    pub fill: FillMode,
    pub depth: DepthState,
    pub blend: Option<BlendState>,
    pub polygon_offset: Option<PolygonOffset>,
    pub color_write: bool,
    /// Must match whether the target render pass has a depth attachment (required by Vulkan 1.3
    /// dynamic rendering).
    pub has_depth_attachment: bool,
    pub label: &'a str,
}

impl<'a> Default for PipelineDesc<'a> {
    fn default() -> Self {
        Self {
            shader: ShaderId::INVALID,
            vertex_buffers: &[],
            primitive: Primitive::Triangles,
            cull: CullMode::None,
            front_face: FrontFace::Ccw,
            fill: FillMode::Fill,
            depth: DepthState::DISABLED,
            blend: None,
            polygon_offset: None,
            color_write: true,
            has_depth_attachment: true,
            label: "",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RenderTargetDesc<'a> {
    pub width: u32,
    pub height: u32,
    pub with_depth: bool,
    pub sampler: SamplerDesc,
    pub label: &'a str,
}

impl<'a> Default for RenderTargetDesc<'a> {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            with_depth: true,
            sampler: SamplerDesc::linear_clamp(),
            label: "",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp<T> {
    Load,
    Clear(T),
    DontCare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOp {
    Store,
    DontCare,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassAction {
    pub color_load: LoadOp<[f32; 4]>,
    pub color_store: StoreOp,
    pub depth_load: LoadOp<f32>,
    pub depth_store: StoreOp,
}

impl PassAction {
    pub const fn clear(rgba: [f32; 4]) -> Self {
        Self {
            color_load: LoadOp::Clear(rgba),
            color_store: StoreOp::Store,
            depth_load: LoadOp::Clear(1.0),
            depth_store: StoreOp::DontCare,
        }
    }

    pub const fn clear_keep_depth(rgba: [f32; 4]) -> Self {
        Self {
            color_load: LoadOp::Clear(rgba),
            color_store: StoreOp::Store,
            depth_load: LoadOp::Clear(1.0),
            depth_store: StoreOp::Store,
        }
    }

    pub const fn load() -> Self {
        Self {
            color_load: LoadOp::Load,
            color_store: StoreOp::Store,
            depth_load: LoadOp::Load,
            depth_store: StoreOp::DontCare,
        }
    }

    pub const fn load_color_clear_depth() -> Self {
        Self {
            color_load: LoadOp::Load,
            color_store: StoreOp::Store,
            depth_load: LoadOp::Clear(1.0),
            depth_store: StoreOp::DontCare,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Bindings<'a> {
    pub vertex_buffers: &'a [BufferId],
    /// Optional byte offsets matching `vertex_buffers`; omitted entries default to `0`.
    pub vertex_offsets: &'a [u32],
    /// `(buffer, index_type, byte_offset)`.
    pub index_buffer: Option<(BufferId, IndexType, u32)>,
    pub textures: &'a [TextureId],
}

#[allow(clippy::large_enum_variant)]
enum Backend {
    #[cfg(feature = "gl")]
    Gl(gl_backend::GlBackend),
    #[cfg(feature = "vk")]
    Vk(vk_backend::VkBackend),
}

pub struct GfxDevice {
    caps: GfxCaps,
    backend: Backend,
}

impl GfxDevice {
    /// Create an OpenGL 3.3 Core / GLES 3.0 RHI device from an already-loaded [`Gl`] table.
    #[cfg(feature = "gl")]
    pub fn from_gl(gl: Gl, is_gles: bool, width: u32, height: u32) -> Self {
        let (backend, caps) = gl_backend::GlBackend::new(gl, is_gles, width, height);
        Self {
            caps,
            backend: Backend::Gl(backend),
        }
    }

    /// Create an RHI device attached to an existing [`SdlWindow`].
    #[cfg(feature = "sdl")]
    pub fn from_sdl_window(win: &SdlWindow) -> Result<Self, String> {
        let (w, h) = win.drawable_size();
        if win.is_vulkan() {
            #[cfg(feature = "vk")]
            {
                let (backend, caps) = vk_backend::VkBackend::new_with_sdl(win, w as u32, h as u32)?;
                Ok(Self {
                    caps,
                    backend: Backend::Vk(backend),
                })
            }
            #[cfg(not(feature = "vk"))]
            {
                let _ = (w, h);
                Err("SdlWindow was created with Vulkan, but game-kit-gfx/vk is disabled".into())
            }
        } else {
            #[cfg(feature = "gl")]
            {
                let gl = Gl::load(win)?;
                Ok(Self::from_gl(gl, win.is_gles, w as u32, h as u32))
            }
            #[cfg(not(feature = "gl"))]
            {
                let _ = (w, h);
                Err("SdlWindow was created with OpenGL, but game-kit-gfx/gl is disabled".into())
            }
        }
    }

    /// Create an [`SdlWindow`] and matching [`GfxDevice`] according to `pref` (and
    /// `GAME_KIT_GFX_BACKEND` when `pref == BackendPreference::Auto`).
    #[cfg(feature = "sdl")]
    pub fn create_window_and_device(
        cfg: &WindowConfig<'_>,
        pref: BackendPreference,
    ) -> Result<(SdlWindow, Self), String> {
        let resolved = resolve_preference(pref);
        match resolved {
            ResolvedPref::Gl => {
                let mut c = cfg.clone();
                c.vulkan = false;
                let win = SdlWindow::create_with_config(&c)?;
                let dev = Self::from_sdl_window(&win)?;
                Ok((win, dev))
            }
            ResolvedPref::Vulkan => {
                let mut c = cfg.clone();
                c.vulkan = true;
                let win = SdlWindow::create_with_config(&c)?;
                let dev = Self::from_sdl_window(&win)?;
                Ok((win, dev))
            }
            ResolvedPref::VulkanOrGl => {
                let mut c = cfg.clone();
                c.vulkan = true;
                if let Ok(win) = SdlWindow::create_with_config(&c) {
                    if let Ok(dev) = Self::from_sdl_window(&win) {
                        return Ok((win, dev));
                    }
                }
                c.vulkan = false;
                let win = SdlWindow::create_with_config(&c)?;
                let dev = Self::from_sdl_window(&win)?;
                Ok((win, dev))
            }
        }
    }

    /// Create a headless Vulkan 1.3 RHI device (offscreen render targets only; no window or
    /// swapchain required). Ideal for CI tests and offline screenshot capture.
    #[cfg(feature = "vk")]
    pub fn new_vulkan_headless() -> Result<Self, String> {
        let (backend, caps) = vk_backend::VkBackend::new_headless()?;
        Ok(Self {
            caps,
            backend: Backend::Vk(backend),
        })
    }

    #[inline]
    pub fn caps(&self) -> &GfxCaps {
        &self.caps
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.resize(w, h),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.resize(w, h),
        }
    }

    pub fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, String> {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.create_buffer(desc),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.create_buffer(desc),
        }
    }

    pub fn update_buffer(&mut self, id: BufferId, data: &[u8]) {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.update_buffer(id, data),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.update_buffer(id, data),
        }
    }

    pub fn destroy_buffer(&mut self, id: BufferId) {
        if !id.is_valid() {
            return;
        }
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.destroy_buffer(id),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.destroy_buffer(id),
        }
    }

    pub fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, String> {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.create_texture(desc),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.create_texture(desc),
        }
    }

    pub fn update_texture_region(
        &mut self,
        id: TextureId,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        data: &[u8],
    ) {
        if !id.is_valid() || width == 0 || height == 0 || data.is_empty() {
            return;
        }
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.update_texture_region(id, x, y, width, height, data),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.update_texture_region(id, x, y, width, height, data),
        }
    }

    pub fn destroy_texture(&mut self, id: TextureId) {
        if !id.is_valid() {
            return;
        }
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.destroy_texture(id),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.destroy_texture(id),
        }
    }

    pub fn create_shader(&mut self, desc: &ShaderDesc<'_>) -> Result<ShaderId, String> {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.create_shader(desc),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.create_shader(desc),
        }
    }

    pub fn destroy_shader(&mut self, id: ShaderId) {
        if !id.is_valid() {
            return;
        }
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.destroy_shader(id),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.destroy_shader(id),
        }
    }

    pub fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, String> {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.create_pipeline(desc),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.create_pipeline(desc),
        }
    }

    pub fn destroy_pipeline(&mut self, id: PipelineId) {
        if !id.is_valid() {
            return;
        }
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.destroy_pipeline(id),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.destroy_pipeline(id),
        }
    }

    pub fn create_render_target(
        &mut self,
        desc: &RenderTargetDesc<'_>,
    ) -> Result<RenderTargetId, String> {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.create_render_target(desc),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.create_render_target(desc),
        }
    }

    pub fn render_target_texture(&self, id: RenderTargetId) -> TextureId {
        match &self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.render_target_texture(id),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.render_target_texture(id),
        }
    }

    pub fn destroy_render_target(&mut self, id: RenderTargetId) {
        if !id.is_valid() {
            return;
        }
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.destroy_render_target(id),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.destroy_render_target(id),
        }
    }

    /// Begin a render pass targeting either an offscreen [`RenderTargetId`] or the default window
    /// framebuffer (`None`). Automatically ends when [`Pass::end`] is called or the `Pass` drops.
    pub fn begin_pass(&mut self, target: Option<RenderTargetId>, action: PassAction) -> Pass<'_> {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.begin_pass(target, action),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.begin_pass(target, action),
        }
        Pass {
            dev: self,
            ended: false,
        }
    }

    /// Read an offscreen render target's color buffer as top-to-bottom RGBA8 pixels.
    pub fn read_target_rgba(&mut self, target: RenderTargetId) -> Result<Vec<u8>, String> {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.read_target_rgba(target),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.read_target_rgba(target),
        }
    }

    /// Save an offscreen render target's color buffer as a binary `P6` PPM image.
    pub fn save_target_ppm<P: AsRef<Path>>(
        &mut self,
        target: RenderTargetId,
        width: u32,
        height: u32,
        out_path: P,
    ) -> Result<(), String> {
        let rgba = self.read_target_rgba(target)?;
        save_rgba_ppm(width, height, &rgba, out_path)
    }

    /// Hint that the driver can start processing completed passes while the CPU
    /// prepares the rest of this frame. This never presents, waits for completion,
    /// or advances the frame's upload rings. Call between passes, sparingly.
    /// GL and GLES issue `glFlush`. Vulkan keeps recording until [`Self::commit`].
    pub fn flush_hint(&mut self) {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.flush_hint(),
            #[cfg(feature = "vk")]
            Backend::Vk(_) => {}
        }
    }

    /// Finish the current frame: advance dynamic upload rings and present the Vulkan swapchain
    /// when rendering to a Vulkan window. On GL windows, follow with `win.swap()` (which is a
    /// no-op on Vulkan windows).
    pub fn commit(&mut self) {
        match &mut self.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.commit(),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.commit(),
        }
    }
}

pub struct Pass<'a> {
    dev: &'a mut GfxDevice,
    ended: bool,
}

impl Pass<'_> {
    pub fn set_viewport(&mut self, x: i32, y: i32, width: i32, height: i32) {
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.set_viewport(x, y, width, height),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.set_viewport(x, y, width, height),
        }
    }

    pub fn set_scissor(&mut self, x: i32, y: i32, width: i32, height: i32) {
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.set_scissor(x, y, width, height),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.set_scissor(x, y, width, height),
        }
    }

    /// Clear the active pass's depth attachment without ending the render pass (e.g. between
    /// far LOD, near world, and first-person viewmodel layers).
    pub fn clear_depth(&mut self, depth: f32) {
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.clear_depth(depth),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.clear_depth(depth),
        }
    }

    pub fn set_pipeline(&mut self, id: PipelineId) {
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.set_pipeline(id),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.set_pipeline(id),
        }
    }

    pub fn set_bindings(&mut self, bindings: &Bindings<'_>) {
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.set_bindings(bindings),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.set_bindings(bindings),
        }
    }

    pub fn set_uniforms(&mut self, slot: usize, bytes: &[u8]) {
        debug_assert!(slot < MAX_UNIFORM_SLOTS);
        if slot >= MAX_UNIFORM_SLOTS || bytes.is_empty() {
            return;
        }
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.set_uniforms(slot, bytes),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.set_uniforms(slot, bytes),
        }
    }

    #[inline]
    pub fn set_uniform<T: GfxPod>(&mut self, slot: usize, value: &T) {
        self.set_uniforms(slot, as_bytes(value));
    }

    pub fn draw(&mut self, first_vertex: u32, vertex_count: u32, instance_count: u32) {
        if vertex_count == 0 || instance_count == 0 {
            return;
        }
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.draw(first_vertex, vertex_count, instance_count),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.draw(first_vertex, vertex_count, instance_count),
        }
    }

    pub fn draw_indexed(&mut self, first_index: u32, index_count: u32, instance_count: u32) {
        if index_count == 0 || instance_count == 0 {
            return;
        }
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.draw_indexed(first_index, index_count, instance_count),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.draw_indexed(first_index, index_count, instance_count),
        }
    }

    pub fn end(mut self) {
        self.finish();
    }

    fn finish(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        match &mut self.dev.backend {
            #[cfg(feature = "gl")]
            Backend::Gl(b) => b.end_pass(),
            #[cfg(feature = "vk")]
            Backend::Vk(b) => b.end_pass(),
        }
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Upload any newly rasterized dirty row band from a [`game_kit_host::font::FontAtlas`] into an
/// `Rgba8` texture.
#[cfg(feature = "font")]
pub fn upload_font_atlas_dirty(
    gpu: &mut GfxDevice,
    atlas: &mut game_kit_host::font::FontAtlas,
    tex: TextureId,
) {
    let Some(dirty) = atlas.take_dirty_rows() else {
        return;
    };
    let y = dirty.y as u32;
    let w = dirty.width as u32;
    let h = dirty.height as u32;
    let bytes = dirty.rgba.to_vec();
    gpu.update_texture_region(tex, 0, y, w, h, &bytes);
}

/// Write a top-to-bottom RGBA8 image buffer as binary `P6` PPM.
pub fn save_rgba_ppm<P: AsRef<Path>>(
    width: u32,
    height: u32,
    rgba: &[u8],
    out_path: P,
) -> Result<(), String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "PPM image dimensions overflow".to_string())?;
    if rgba.len() < expected {
        return Err(format!(
            "RGBA buffer too small: got {}, expected {}",
            rgba.len(),
            expected
        ));
    }
    let path = out_path.as_ref();
    let mut file =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    write!(file, "P6\n{width} {height}\n255\n")
        .map_err(|e| format!("failed to write PPM header: {e}"))?;
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba[..expected].as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    file.write_all(&rgb)
        .map_err(|e| format!("failed to write PPM pixels: {e}"))
}

#[cfg(feature = "sdl")]
enum ResolvedPref {
    Gl,
    Vulkan,
    VulkanOrGl,
}

#[cfg(feature = "sdl")]
fn resolve_preference(pref: BackendPreference) -> ResolvedPref {
    match pref {
        BackendPreference::Gl => ResolvedPref::Gl,
        BackendPreference::Vulkan => ResolvedPref::Vulkan,
        BackendPreference::VulkanOrGl => ResolvedPref::VulkanOrGl,
        BackendPreference::Auto => {
            if let Ok(val) = std::env::var("GAME_KIT_GFX_BACKEND") {
                match val.to_ascii_lowercase().as_str() {
                    "vk" | "vulkan" => return ResolvedPref::Vulkan,
                    "gl" | "opengl" | "gles" => return ResolvedPref::Gl,
                    "auto" | "vk_or_gl" => return ResolvedPref::VulkanOrGl,
                    _ => {}
                }
            }
            if cfg!(feature = "gl") {
                ResolvedPref::Gl
            } else {
                ResolvedPref::Vulkan
            }
        }
    }
}

#[inline]
pub(crate) fn align_up(val: usize, align: usize) -> usize {
    if align <= 1 {
        return val;
    }
    (val + align - 1) & !(align - 1)
}

#[cfg(not(any(feature = "gl", feature = "vk")))]
compile_error!("game-kit-gfx requires at least one backend feature (`gl` or `vk`)");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::SlotPool;

    #[test]
    fn slot_pool_invalidates_stale_handles() {
        let mut pool = SlotPool::new();
        let a = pool.insert(10u32);
        let b = pool.insert(20u32);
        assert_eq!(pool.get(a), Some(&10));
        assert_eq!(pool.remove(a), Some(10));
        assert_eq!(pool.get(a), None);
        let c = pool.insert(30u32);
        assert_ne!(a, c);
        assert_eq!(pool.get(a), None);
        assert_eq!(pool.get(b), Some(&20));
        assert_eq!(pool.get(c), Some(&30));
    }

    #[test]
    fn align_up_rounds_to_power_of_two() {
        assert_eq!(align_up(0, 256), 0);
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
    }

    #[test]
    fn gfx_pod_roundtrips_bytes() {
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct Pair {
            a: u32,
            b: f32,
        }
        unsafe impl GfxPod for Pair {}
        let p = Pair { a: 0x1234, b: 1.5 };
        assert_eq!(as_bytes(&p).len(), 8);
        assert_eq!(slice_as_bytes(&[p, p]).len(), 16);
    }
}
