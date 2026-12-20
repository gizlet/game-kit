//! OpenGL 3.3 Core / OpenGL ES 3.0 backend for [`crate::GfxDevice`].
//!
//! Uses a single shared VAO, flat generational pools, state shadowing to skip redundant GL calls,
//! per-frame 4-ring transient UBO buffers (zero intra-frame `glBufferSubData` stalls on Panfrost
//! and Apple MetalGL), 4-slot rotating dynamic vertex/index buffers, and `glInvalidateFramebuffer`
//! for `StoreOp::DontCare` attachments on tile-based GPUs.

use std::ffi::CString;
use std::os::raw::{c_char, c_void};

use game_kit_host::gl::*;

use crate::pool::SlotPool;
use crate::{
    align_up, BackendKind, Bindings, BlendFactor, BlendOp, BlendState, BufferDesc, BufferId,
    BufferKind, BufferUsage, Compare, CullMode, DepthState, FillMode, Filter, FrontFace, GfxCaps,
    IndexType, LoadOp, PassAction, PipelineDesc, PipelineId, PolygonOffset, Primitive,
    RenderTargetDesc, RenderTargetId, SamplerDesc, ShaderDesc, ShaderId, StoreOp, TextureDesc,
    TextureFormat, TextureId, VertexAttr, VertexFormat, VertexStep, Wrap, MAX_TEXTURE_SLOTS,
    MAX_VERTEX_BUFFERS,
};

const FRAME_RING: usize = PANFROST_RING_SLOTS;

struct GlBuffer {
    kind: BufferKind,
    usage: BufferUsage,
    slots: Vec<GLuint>,
    slot_caps: Vec<usize>,
    cursor: usize,
}

impl GlBuffer {
    #[inline]
    fn current(&self) -> GLuint {
        self.slots[self.cursor]
    }
}

struct GlTexture {
    tex: GLuint,
    width: u32,
    height: u32,
    format: TextureFormat,
}

struct GlShader {
    program: GLuint,
}

#[derive(Clone, Debug)]
struct OwnedVertexLayout {
    stride: u32,
    step: VertexStep,
    attrs: Vec<VertexAttr>,
}

#[derive(Clone, Copy, PartialEq)]
struct RasterState {
    cull: CullMode,
    front_face: FrontFace,
    fill: FillMode,
    depth: DepthState,
    blend: Option<BlendState>,
    polygon_offset: Option<PolygonOffset>,
    color_write: bool,
}

struct GlPipeline {
    program: GLuint,
    vertex_buffers: Vec<OwnedVertexLayout>,
    primitive: Primitive,
    state: RasterState,
}

struct GlRenderTarget {
    fbo: GLuint,
    color_tex_id: TextureId,
    depth_rb: GLuint,
    width: u32,
    height: u32,
}

struct UboRing {
    buffers: [Vec<GLuint>; FRAME_RING],
    frame: usize,
    cursor: usize,
}

impl UboRing {
    fn new() -> Self {
        Self {
            buffers: std::array::from_fn(|_| Vec::new()),
            frame: 0,
            cursor: 0,
        }
    }

    fn upload(&mut self, gl: &Gl, align: usize, bytes: &[u8]) -> (GLuint, usize) {
        let pool = &mut self.buffers[self.frame];
        if self.cursor >= pool.len() {
            let mut buf = 0;
            unsafe {
                (gl.GenBuffers)(1, &mut buf);
            }
            pool.push(buf);
        }
        let buf = pool[self.cursor];
        self.cursor += 1;
        let len = align_up(bytes.len(), 16).max(align.min(16));
        unsafe {
            (gl.BindBuffer)(GL_UNIFORM_BUFFER, buf);
            if len == bytes.len() {
                (gl.BufferData)(
                    GL_UNIFORM_BUFFER,
                    len as GLsizeiptr,
                    bytes.as_ptr() as *const c_void,
                    GL_STREAM_DRAW,
                );
            } else {
                // Pad to 16-byte multiple so std140 tail loads stay in bounds.
                (gl.BufferData)(
                    GL_UNIFORM_BUFFER,
                    len as GLsizeiptr,
                    std::ptr::null(),
                    GL_STREAM_DRAW,
                );
                (gl.BufferSubData)(
                    GL_UNIFORM_BUFFER,
                    0,
                    bytes.len() as GLsizeiptr,
                    bytes.as_ptr() as *const c_void,
                );
            }
        }
        (buf, len)
    }

    fn advance(&mut self) {
        self.frame = (self.frame + 1) % FRAME_RING;
        self.cursor = 0;
    }

    fn destroy(&mut self, gl: &Gl) {
        unsafe {
            for pool in &mut self.buffers {
                if !pool.is_empty() {
                    (gl.DeleteBuffers)(pool.len() as GLsizei, pool.as_ptr());
                    pool.clear();
                }
            }
        }
    }
}

pub struct GlBackend {
    gl: Gl,
    is_gles: bool,
    supports_wireframe: bool,
    ubo_align: usize,
    default_width: u32,
    default_height: u32,
    shared_vao: GLuint,

    buffers: SlotPool<GlBuffer>,
    textures: SlotPool<GlTexture>,
    shaders: SlotPool<GlShader>,
    pipelines: SlotPool<GlPipeline>,
    targets: SlotPool<GlRenderTarget>,
    ubos: UboRing,

    // Active pass state
    active_fbo: GLuint,
    active_w: u32,
    active_h: u32,
    active_has_depth: bool,
    active_color_store: StoreOp,
    active_depth_store: StoreOp,
    active_pipeline: PipelineId,
    active_primitive: GLenum,
    active_index_type: Option<(GLenum, u32)>,

    // Shadowed GL state
    shadow_program: GLuint,
    shadow_state: Option<RasterState>,
    shadow_depth_mask: bool,
    shadow_color_mask: bool,
    shadow_scissor: bool,
    shadow_textures: [GLuint; MAX_TEXTURE_SLOTS],
    shadow_enabled_attrs: u16,
    shadow_vb_sig: (u32, [GLuint; MAX_VERTEX_BUFFERS], [u32; MAX_VERTEX_BUFFERS]),
}

impl GlBackend {
    pub fn new(gl: Gl, is_gles: bool, width: u32, height: u32) -> (Self, GfxCaps) {
        let mut shared_vao = 0;
        let mut max_tex: GLint = 4096;
        let mut ubo_align: GLint = 256;
        unsafe {
            (gl.GenVertexArrays)(1, &mut shared_vao);
            (gl.BindVertexArray)(shared_vao);
            (gl.PixelStorei)(GL_UNPACK_ALIGNMENT, 1);
            (gl.PixelStorei)(GL_PACK_ALIGNMENT, 1);
            (gl.GetIntegerv)(GL_MAX_TEXTURE_SIZE, &mut max_tex);
            (gl.GetIntegerv)(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &mut ubo_align);
            (gl.DepthMask)(GL_TRUE);
            (gl.ColorMask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (gl.Disable)(GL_SCISSOR_TEST);
        }
        let supports_wireframe = gl.PolygonMode.is_some();
        let ubo_align = (ubo_align.max(16)) as usize;
        let caps = GfxCaps {
            backend: BackendKind::Gl,
            is_gles,
            origin_top_left: false,
            supports_etc2: is_gles,
            supports_wireframe,
            max_texture_size: max_tex.max(256) as u32,
            uniform_buffer_alignment: ubo_align as u32,
            renderer_name: gl.info_string(GL_RENDERER),
            version_name: gl.info_string(GL_VERSION),
        };
        let me = Self {
            gl,
            is_gles,
            supports_wireframe,
            ubo_align,
            default_width: width.max(1),
            default_height: height.max(1),
            shared_vao,
            buffers: SlotPool::new(),
            textures: SlotPool::new(),
            shaders: SlotPool::new(),
            pipelines: SlotPool::new(),
            targets: SlotPool::new(),
            ubos: UboRing::new(),
            active_fbo: 0,
            active_w: width.max(1),
            active_h: height.max(1),
            active_has_depth: true,
            active_color_store: StoreOp::Store,
            active_depth_store: StoreOp::DontCare,
            active_pipeline: PipelineId::INVALID,
            active_primitive: GL_TRIANGLES,
            active_index_type: None,
            shadow_program: 0,
            shadow_state: None,
            shadow_depth_mask: true,
            shadow_color_mask: true,
            shadow_scissor: false,
            shadow_textures: [0; MAX_TEXTURE_SLOTS],
            shadow_enabled_attrs: 0,
            shadow_vb_sig: (0, [0; MAX_VERTEX_BUFFERS], [0; MAX_VERTEX_BUFFERS]),
        };
        (me, caps)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.default_width = width.max(1);
        self.default_height = height.max(1);
    }

    pub fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<BufferId, String> {
        let target = gl_buffer_target(desc.kind);
        let usage = gl_buffer_usage(desc.usage);
        let init_len = desc.data.map_or(desc.size, |d| d.len().max(desc.size));
        let slot_count = match desc.usage {
            BufferUsage::Immutable => 1,
            BufferUsage::Dynamic | BufferUsage::Stream => FRAME_RING,
        };
        let mut slots = vec![0u32; slot_count];
        let mut slot_caps = vec![0usize; slot_count];
        unsafe {
            (self.gl.GenBuffers)(slot_count as GLsizei, slots.as_mut_ptr());
            if init_len > 0 {
                (self.gl.BindBuffer)(target, slots[0]);
                if let Some(data) = desc.data {
                    if data.len() == init_len {
                        (self.gl.BufferData)(
                            target,
                            init_len as GLsizeiptr,
                            data.as_ptr() as *const c_void,
                            usage,
                        );
                    } else {
                        (self.gl.BufferData)(
                            target,
                            init_len as GLsizeiptr,
                            std::ptr::null(),
                            usage,
                        );
                        (self.gl.BufferSubData)(
                            target,
                            0,
                            data.len() as GLsizeiptr,
                            data.as_ptr() as *const c_void,
                        );
                    }
                } else {
                    (self.gl.BufferData)(target, init_len as GLsizeiptr, std::ptr::null(), usage);
                }
                slot_caps[0] = init_len;
            }
        }
        if desc.kind == BufferKind::Index {
            // Re-binding ELEMENT_ARRAY_BUFFER touches the shared VAO's IBO slot.
            self.active_index_type = None;
        }
        let raw = self.buffers.insert(GlBuffer {
            kind: desc.kind,
            usage: desc.usage,
            slots,
            slot_caps,
            cursor: 0,
        });
        Ok(BufferId(raw))
    }

    pub fn update_buffer(&mut self, id: BufferId, data: &[u8]) {
        let Some(buf) = self.buffers.get_mut(id.raw()) else {
            return;
        };
        if data.is_empty() {
            return;
        }
        if buf.slots.len() > 1 {
            buf.cursor = (buf.cursor + 1) % buf.slots.len();
        }
        let handle = buf.slots[buf.cursor];
        let target = gl_buffer_target(buf.kind);
        let usage = gl_buffer_usage(buf.usage);
        unsafe {
            (self.gl.BindBuffer)(target, handle);
            // Always orphan Stream buffers via BufferData so >4 updates within a single frame
            // never overwrite an earlier draw still queued in the driver.
            if buf.usage == BufferUsage::Stream || data.len() > buf.slot_caps[buf.cursor] {
                let alloc = if buf.usage == BufferUsage::Stream {
                    data.len()
                } else {
                    data.len().next_power_of_two().max(256)
                };
                if alloc == data.len() {
                    (self.gl.BufferData)(
                        target,
                        alloc as GLsizeiptr,
                        data.as_ptr() as *const c_void,
                        usage,
                    );
                } else {
                    (self.gl.BufferData)(target, alloc as GLsizeiptr, std::ptr::null(), usage);
                    (self.gl.BufferSubData)(
                        target,
                        0,
                        data.len() as GLsizeiptr,
                        data.as_ptr() as *const c_void,
                    );
                }
                buf.slot_caps[buf.cursor] = alloc;
            } else {
                (self.gl.BufferSubData)(
                    target,
                    0,
                    data.len() as GLsizeiptr,
                    data.as_ptr() as *const c_void,
                );
            }
        }
        self.shadow_vb_sig.0 = 0;
        if buf.kind == BufferKind::Index {
            self.active_index_type = None;
        }
    }

    pub fn destroy_buffer(&mut self, id: BufferId) {
        if let Some(buf) = self.buffers.remove(id.raw()) {
            unsafe {
                (self.gl.DeleteBuffers)(buf.slots.len() as GLsizei, buf.slots.as_ptr());
            }
            self.shadow_vb_sig.0 = 0;
        }
    }

    pub fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<TextureId, String> {
        let w = desc.width.max(1);
        let h = desc.height.max(1);
        if desc.format.is_compressed() && !self.is_gles {
            return Err(format!(
                "compressed texture {:?} requires OpenGL ES 3.0",
                desc.format
            ));
        }
        let mut tex = 0;
        unsafe {
            (self.gl.GenTextures)(1, &mut tex);
            (self.gl.ActiveTexture)(GL_TEXTURE0);
            (self.gl.BindTexture)(GL_TEXTURE_2D, tex);
            self.shadow_textures[0] = tex;

            apply_sampler(&self.gl, desc.sampler);

            if desc.mips.is_empty() {
                if desc.format.is_compressed() {
                    (self.gl.DeleteTextures)(1, &tex);
                    self.shadow_textures[0] = 0;
                    return Err("compressed texture requires at least mip level 0".into());
                }
                let (internal, fmt, ty) = gl_uncompressed_format(desc.format, self.is_gles);
                (self.gl.TexImage2D)(
                    GL_TEXTURE_2D,
                    0,
                    internal,
                    w as GLsizei,
                    h as GLsizei,
                    0,
                    fmt,
                    ty,
                    std::ptr::null(),
                );
                (self.gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
            } else {
                for (level, mip) in desc.mips.iter().enumerate() {
                    let mw = mip.width.max(1) as GLsizei;
                    let mh = mip.height.max(1) as GLsizei;
                    if desc.format.is_compressed() {
                        let internal = gl_compressed_format(desc.format);
                        (self.gl.CompressedTexImage2D)(
                            GL_TEXTURE_2D,
                            level as GLint,
                            internal,
                            mw,
                            mh,
                            0,
                            mip.data.len() as GLsizei,
                            mip.data.as_ptr() as *const c_void,
                        );
                    } else {
                        let (internal, fmt, ty) = gl_uncompressed_format(desc.format, self.is_gles);
                        (self.gl.TexImage2D)(
                            GL_TEXTURE_2D,
                            level as GLint,
                            internal,
                            mw,
                            mh,
                            0,
                            fmt,
                            ty,
                            mip.data.as_ptr() as *const c_void,
                        );
                    }
                }
                if desc.generate_mipmaps && !desc.format.is_compressed() && desc.mips.len() == 1 {
                    (self.gl.GenerateMipmap)(GL_TEXTURE_2D);
                } else {
                    (self.gl.TexParameteri)(
                        GL_TEXTURE_2D,
                        GL_TEXTURE_MAX_LEVEL,
                        (desc.mips.len().saturating_sub(1)) as GLint,
                    );
                }
            }
        }
        let raw = self.textures.insert(GlTexture {
            tex,
            width: w,
            height: h,
            format: desc.format,
        });
        Ok(TextureId(raw))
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
        let Some(t) = self.textures.get(id.raw()) else {
            return;
        };
        if t.format.is_compressed() || x + width > t.width || y + height > t.height {
            return;
        }
        let (_, fmt, ty) = gl_uncompressed_format(t.format, self.is_gles);
        unsafe {
            (self.gl.ActiveTexture)(GL_TEXTURE0);
            if self.shadow_textures[0] != t.tex {
                (self.gl.BindTexture)(GL_TEXTURE_2D, t.tex);
                self.shadow_textures[0] = t.tex;
            }
            (self.gl.TexSubImage2D)(
                GL_TEXTURE_2D,
                0,
                x as GLint,
                y as GLint,
                width as GLsizei,
                height as GLsizei,
                fmt,
                ty,
                data.as_ptr() as *const c_void,
            );
        }
    }

    pub fn destroy_texture(&mut self, id: TextureId) {
        if let Some(t) = self.textures.remove(id.raw()) {
            for slot in &mut self.shadow_textures {
                if *slot == t.tex {
                    *slot = 0;
                }
            }
            unsafe {
                (self.gl.DeleteTextures)(1, &t.tex);
            }
        }
    }

    pub fn create_shader(&mut self, desc: &ShaderDesc<'_>) -> Result<ShaderId, String> {
        let (vs_src, fs_src) = if self.is_gles {
            (desc.glsl300es_vert, desc.glsl300es_frag)
        } else {
            (desc.glsl330_vert, desc.glsl330_frag)
        };
        let label = if desc.label.is_empty() {
            "shader"
        } else {
            desc.label
        };
        let vs = compile_shader_stage(&self.gl, GL_VERTEX_SHADER, vs_src)
            .map_err(|e| format!("{label} vertex: {e}"))?;
        let fs = match compile_shader_stage(&self.gl, GL_FRAGMENT_SHADER, fs_src) {
            Ok(s) => s,
            Err(e) => {
                unsafe { (self.gl.DeleteShader)(vs) };
                return Err(format!("{label} fragment: {e}"));
            }
        };
        let program = unsafe {
            let prog = (self.gl.CreateProgram)();
            (self.gl.AttachShader)(prog, vs);
            (self.gl.AttachShader)(prog, fs);
            (self.gl.LinkProgram)(prog);
            (self.gl.DeleteShader)(vs);
            (self.gl.DeleteShader)(fs);
            let mut ok = 0;
            (self.gl.GetProgramiv)(prog, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                let mut log_len = 0;
                (self.gl.GetProgramiv)(prog, GL_INFO_LOG_LENGTH, &mut log_len);
                let mut buf = vec![0u8; log_len.max(1) as usize];
                let mut written = 0;
                (self.gl.GetProgramInfoLog)(
                    prog,
                    buf.len() as GLsizei,
                    &mut written,
                    buf.as_mut_ptr() as *mut c_char,
                );
                (self.gl.DeleteProgram)(prog);
                return Err(format!(
                    "{label} link: {}",
                    String::from_utf8_lossy(&buf[..written.max(0) as usize])
                ));
            }
            // Bind uniform blocks and sampler uniforms once at link time.
            for (slot, names) in desc.ubo_names_gl.iter().enumerate() {
                for &name in *names {
                    if let Ok(cname) = CString::new(name) {
                        let idx = (self.gl.GetUniformBlockIndex)(prog, cname.as_ptr());
                        if idx != GL_INVALID_INDEX {
                            (self.gl.UniformBlockBinding)(prog, idx, slot as GLuint);
                        }
                    }
                }
            }
            (self.gl.UseProgram)(prog);
            self.shadow_program = prog;
            for (slot, names) in desc.sampler_names_gl.iter().enumerate() {
                for &name in *names {
                    let loc = self.gl.uniform_location(prog, name);
                    if loc >= 0 {
                        (self.gl.Uniform1i)(loc, slot as GLint);
                    }
                }
            }
            prog
        };
        Ok(ShaderId(self.shaders.insert(GlShader { program })))
    }

    pub fn destroy_shader(&mut self, id: ShaderId) {
        if let Some(s) = self.shaders.remove(id.raw()) {
            if self.shadow_program == s.program {
                self.shadow_program = 0;
            }
            unsafe {
                (self.gl.DeleteProgram)(s.program);
            }
        }
    }

    pub fn create_pipeline(&mut self, desc: &PipelineDesc<'_>) -> Result<PipelineId, String> {
        let shader = self
            .shaders
            .get(desc.shader.raw())
            .ok_or_else(|| "invalid ShaderId in PipelineDesc".to_string())?;
        if desc.vertex_buffers.len() > MAX_VERTEX_BUFFERS {
            return Err("PipelineDesc exceeds MAX_VERTEX_BUFFERS".into());
        }
        let vertex_buffers = desc
            .vertex_buffers
            .iter()
            .map(|vb| OwnedVertexLayout {
                stride: vb.stride,
                step: vb.step,
                attrs: vb.attrs.to_vec(),
            })
            .collect();
        let state = RasterState {
            cull: desc.cull,
            front_face: desc.front_face,
            fill: desc.fill,
            depth: desc.depth,
            blend: desc.blend,
            polygon_offset: desc.polygon_offset,
            color_write: desc.color_write,
        };
        let raw = self.pipelines.insert(GlPipeline {
            program: shader.program,
            vertex_buffers,
            primitive: desc.primitive,
            state,
        });
        Ok(PipelineId(raw))
    }

    pub fn destroy_pipeline(&mut self, id: PipelineId) {
        if self.pipelines.remove(id.raw()).is_some() && self.active_pipeline == id {
            self.active_pipeline = PipelineId::INVALID;
            self.shadow_vb_sig.0 = 0;
        }
    }

    pub fn create_render_target(
        &mut self,
        desc: &RenderTargetDesc<'_>,
    ) -> Result<RenderTargetId, String> {
        let w = desc.width.max(1);
        let h = desc.height.max(1);
        let color_tex_id = self.create_texture(&TextureDesc {
            width: w,
            height: h,
            format: TextureFormat::Rgba8,
            sampler: desc.sampler,
            mips: &[],
            generate_mipmaps: false,
            label: desc.label,
        })?;
        let color_tex = self.textures.get(color_tex_id.raw()).unwrap().tex;
        let mut fbo = 0;
        let mut depth_rb = 0;
        unsafe {
            (self.gl.GenFramebuffers)(1, &mut fbo);
            (self.gl.BindFramebuffer)(GL_FRAMEBUFFER, fbo);
            (self.gl.FramebufferTexture2D)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                color_tex,
                0,
            );
            if desc.with_depth {
                (self.gl.GenRenderbuffers)(1, &mut depth_rb);
                (self.gl.BindRenderbuffer)(GL_RENDERBUFFER, depth_rb);
                (self.gl.RenderbufferStorage)(
                    GL_RENDERBUFFER,
                    GL_DEPTH_COMPONENT24,
                    w as GLsizei,
                    h as GLsizei,
                );
                (self.gl.FramebufferRenderbuffer)(
                    GL_FRAMEBUFFER,
                    GL_DEPTH_ATTACHMENT,
                    GL_RENDERBUFFER,
                    depth_rb,
                );
            }
            let status = (self.gl.CheckFramebufferStatus)(GL_FRAMEBUFFER);
            (self.gl.BindFramebuffer)(GL_FRAMEBUFFER, self.active_fbo);
            if status != GL_FRAMEBUFFER_COMPLETE {
                if depth_rb != 0 {
                    (self.gl.DeleteRenderbuffers)(1, &depth_rb);
                }
                (self.gl.DeleteFramebuffers)(1, &fbo);
                self.destroy_texture(color_tex_id);
                return Err(format!("GL framebuffer incomplete: {status:#x}"));
            }
        }
        let raw = self.targets.insert(GlRenderTarget {
            fbo,
            color_tex_id,
            depth_rb,
            width: w,
            height: h,
        });
        Ok(RenderTargetId(raw))
    }

    pub fn render_target_texture(&self, id: RenderTargetId) -> TextureId {
        self.targets
            .get(id.raw())
            .map_or(TextureId::INVALID, |rt| rt.color_tex_id)
    }

    pub fn destroy_render_target(&mut self, id: RenderTargetId) {
        if let Some(rt) = self.targets.remove(id.raw()) {
            unsafe {
                if self.active_fbo == rt.fbo {
                    (self.gl.BindFramebuffer)(GL_FRAMEBUFFER, 0);
                    self.active_fbo = 0;
                }
                if rt.depth_rb != 0 {
                    (self.gl.DeleteRenderbuffers)(1, &rt.depth_rb);
                }
                (self.gl.DeleteFramebuffers)(1, &rt.fbo);
            }
            self.destroy_texture(rt.color_tex_id);
        }
    }

    pub fn begin_pass(&mut self, target: Option<RenderTargetId>, action: PassAction) {
        let (fbo, w, h, has_depth) = if let Some(rt_id) = target {
            if let Some(rt) = self.targets.get(rt_id.raw()) {
                (rt.fbo, rt.width, rt.height, rt.depth_rb != 0)
            } else {
                (0, self.default_width, self.default_height, true)
            }
        } else {
            (0, self.default_width, self.default_height, true)
        };
        self.active_fbo = fbo;
        self.active_w = w;
        self.active_h = h;
        self.active_has_depth = has_depth;
        self.active_color_store = action.color_store;
        self.active_depth_store = action.depth_store;

        unsafe {
            (self.gl.BindFramebuffer)(GL_FRAMEBUFFER, fbo);
            (self.gl.BindVertexArray)(self.shared_vao);
            (self.gl.Viewport)(0, 0, w as GLsizei, h as GLsizei);
            if self.shadow_scissor {
                (self.gl.Disable)(GL_SCISSOR_TEST);
                self.shadow_scissor = false;
            }
            let mut clear_mask = 0;
            if let LoadOp::Clear(rgba) = action.color_load {
                if !self.shadow_color_mask {
                    (self.gl.ColorMask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    self.shadow_color_mask = true;
                    self.shadow_state = None;
                }
                (self.gl.ClearColor)(rgba[0], rgba[1], rgba[2], rgba[3]);
                clear_mask |= GL_COLOR_BUFFER_BIT;
            }
            if has_depth {
                if let LoadOp::Clear(_d) = action.depth_load {
                    if !self.shadow_depth_mask {
                        (self.gl.DepthMask)(GL_TRUE);
                        self.shadow_depth_mask = true;
                        self.shadow_state = None;
                    }
                    clear_mask |= GL_DEPTH_BUFFER_BIT;
                }
            }
            if clear_mask != 0 {
                (self.gl.Clear)(clear_mask);
            }
        }
    }

    pub fn set_viewport(&mut self, x: i32, y: i32, width: i32, height: i32) {
        let gl_y = (self.active_h as i32) - (y + height);
        unsafe {
            (self.gl.Viewport)(x, gl_y, width.max(0), height.max(0));
        }
    }

    pub fn set_scissor(&mut self, x: i32, y: i32, width: i32, height: i32) {
        let gl_y = (self.active_h as i32) - (y + height);
        unsafe {
            if !self.shadow_scissor {
                (self.gl.Enable)(GL_SCISSOR_TEST);
                self.shadow_scissor = true;
            }
            (self.gl.Scissor)(x, gl_y, width.max(0), height.max(0));
        }
    }

    pub fn clear_depth(&mut self, _depth: f32) {
        if !self.active_has_depth {
            return;
        }
        unsafe {
            if !self.shadow_depth_mask {
                (self.gl.DepthMask)(GL_TRUE);
                self.shadow_depth_mask = true;
                self.shadow_state = None;
            }
            (self.gl.Clear)(GL_DEPTH_BUFFER_BIT);
        }
    }

    pub fn set_pipeline(&mut self, id: PipelineId) {
        let Some(pipe) = self.pipelines.get(id.raw()) else {
            return;
        };
        let prog = pipe.program;
        let state = pipe.state;
        let prim = gl_primitive(pipe.primitive);
        self.active_pipeline = id;
        self.active_primitive = prim;

        unsafe {
            if self.shadow_program != prog {
                (self.gl.UseProgram)(prog);
                self.shadow_program = prog;
            }
            if self.shadow_state != Some(state) {
                self.apply_raster_state(state);
            }
        }
    }

    unsafe fn apply_raster_state(&mut self, s: RasterState) {
        match s.cull {
            CullMode::None => (self.gl.Disable)(GL_CULL_FACE),
            CullMode::Front => {
                (self.gl.Enable)(GL_CULL_FACE);
                (self.gl.CullFace)(GL_FRONT);
            }
            CullMode::Back => {
                (self.gl.Enable)(GL_CULL_FACE);
                (self.gl.CullFace)(GL_BACK);
            }
        }
        (self.gl.FrontFace)(match s.front_face {
            FrontFace::Ccw => GL_CCW,
            FrontFace::Cw => GL_CW,
        });
        if self.supports_wireframe {
            if let Some(pm) = self.gl.PolygonMode {
                pm(
                    GL_FRONT_AND_BACK,
                    match s.fill {
                        FillMode::Fill => GL_FILL,
                        FillMode::Line => GL_LINE,
                    },
                );
            }
        }
        if s.depth.test {
            (self.gl.Enable)(GL_DEPTH_TEST);
            (self.gl.DepthFunc)(gl_compare(s.depth.compare));
        } else {
            (self.gl.Disable)(GL_DEPTH_TEST);
        }
        let dm = if s.depth.write { GL_TRUE } else { GL_FALSE };
        (self.gl.DepthMask)(dm);
        self.shadow_depth_mask = s.depth.write;

        if let Some(b) = s.blend {
            (self.gl.Enable)(GL_BLEND);
            (self.gl.BlendFuncSeparate)(
                gl_blend_factor(b.src_rgb),
                gl_blend_factor(b.dst_rgb),
                gl_blend_factor(b.src_alpha),
                gl_blend_factor(b.dst_alpha),
            );
            (self.gl.BlendEquationSeparate)(gl_blend_op(b.op_rgb), gl_blend_op(b.op_alpha));
        } else {
            (self.gl.Disable)(GL_BLEND);
        }

        if let Some(po) = s.polygon_offset {
            (self.gl.Enable)(GL_POLYGON_OFFSET_FILL);
            (self.gl.PolygonOffset)(po.factor, po.units);
        } else {
            (self.gl.Disable)(GL_POLYGON_OFFSET_FILL);
        }

        let cm = if s.color_write { GL_TRUE } else { GL_FALSE };
        (self.gl.ColorMask)(cm, cm, cm, cm);
        self.shadow_color_mask = s.color_write;
        self.shadow_state = Some(s);
    }

    pub fn set_bindings(&mut self, bindings: &Bindings<'_>) {
        // Bind vertex buffers matching the currently bound pipeline layout.
        let mut vb_handles = [0u32; MAX_VERTEX_BUFFERS];
        let mut vb_offsets = [0u32; MAX_VERTEX_BUFFERS];
        for (i, &bid) in bindings
            .vertex_buffers
            .iter()
            .take(MAX_VERTEX_BUFFERS)
            .enumerate()
        {
            if let Some(buf) = self.buffers.get(bid.raw()) {
                vb_handles[i] = buf.current();
                vb_offsets[i] = bindings.vertex_offsets.get(i).copied().unwrap_or(0);
            }
        }
        let sig = (self.active_pipeline.raw(), vb_handles, vb_offsets);
        if sig != self.shadow_vb_sig {
            if let Some(pipe) = self.pipelines.get(self.active_pipeline.raw()) {
                let mut desired_mask: u16 = 0;
                unsafe {
                    for (slot, layout) in pipe.vertex_buffers.iter().enumerate() {
                        let vbo = vb_handles[slot];
                        if vbo == 0 {
                            continue;
                        }
                        (self.gl.BindBuffer)(GL_ARRAY_BUFFER, vbo);
                        let base_off = vb_offsets[slot] as usize;
                        let divisor = match layout.step {
                            VertexStep::PerVertex => 0,
                            VertexStep::PerInstance => 1,
                        };
                        for attr in &layout.attrs {
                            if attr.location < 16 {
                                desired_mask |= 1 << attr.location;
                                if (self.shadow_enabled_attrs & (1 << attr.location)) == 0 {
                                    (self.gl.EnableVertexAttribArray)(attr.location);
                                }
                            }
                            let ptr = (base_off + attr.offset as usize) as *const c_void;
                            let stride = layout.stride as GLsizei;
                            set_vertex_attrib(&self.gl, attr.location, attr.format, stride, ptr);
                            (self.gl.VertexAttribDivisor)(attr.location, divisor);
                        }
                    }
                    let disable_mask = self.shadow_enabled_attrs & !desired_mask;
                    if disable_mask != 0 {
                        for loc in 0..16u32 {
                            if (disable_mask & (1 << loc)) != 0 {
                                (self.gl.DisableVertexAttribArray)(loc);
                            }
                        }
                    }
                }
                self.shadow_enabled_attrs = desired_mask;
                self.shadow_vb_sig = sig;
            }
        }

        // Bind index buffer if supplied.
        if let Some((ibo_id, idx_ty, byte_off)) = bindings.index_buffer {
            if let Some(buf) = self.buffers.get(ibo_id.raw()) {
                unsafe {
                    (self.gl.BindBuffer)(GL_ELEMENT_ARRAY_BUFFER, buf.current());
                }
                self.active_index_type = Some((gl_index_type(idx_ty), byte_off));
            } else {
                self.active_index_type = None;
            }
        } else {
            self.active_index_type = None;
        }

        // Bind textures.
        for (slot, &tid) in bindings.textures.iter().take(MAX_TEXTURE_SLOTS).enumerate() {
            let gl_tex = self.textures.get(tid.raw()).map_or(0, |t| t.tex);
            if self.shadow_textures[slot] != gl_tex {
                unsafe {
                    (self.gl.ActiveTexture)(GL_TEXTURE0 + slot as GLenum);
                    (self.gl.BindTexture)(GL_TEXTURE_2D, gl_tex);
                }
                self.shadow_textures[slot] = gl_tex;
            }
        }
    }

    pub fn set_uniforms(&mut self, slot: usize, bytes: &[u8]) {
        let (buf, len) = self.ubos.upload(&self.gl, self.ubo_align, bytes);
        unsafe {
            (self.gl.BindBufferRange)(GL_UNIFORM_BUFFER, slot as GLuint, buf, 0, len as GLsizeiptr);
        }
    }

    pub fn draw(&mut self, first_vertex: u32, vertex_count: u32, instance_count: u32) {
        if !self.active_pipeline.is_valid() {
            return;
        }
        unsafe {
            if instance_count <= 1 {
                (self.gl.DrawArrays)(
                    self.active_primitive,
                    first_vertex as GLint,
                    vertex_count as GLsizei,
                );
            } else {
                (self.gl.DrawArraysInstanced)(
                    self.active_primitive,
                    first_vertex as GLint,
                    vertex_count as GLsizei,
                    instance_count as GLsizei,
                );
            }
        }
    }

    pub fn draw_indexed(&mut self, first_index: u32, index_count: u32, instance_count: u32) {
        let Some((idx_ty, base_off)) = self.active_index_type else {
            return;
        };
        if !self.active_pipeline.is_valid() {
            return;
        }
        let elem_size: usize = if idx_ty == GL_UNSIGNED_SHORT { 2 } else { 4 };
        let ptr = (base_off as usize + (first_index as usize) * elem_size) as *const c_void;
        unsafe {
            if instance_count <= 1 {
                (self.gl.DrawElements)(self.active_primitive, index_count as GLsizei, idx_ty, ptr);
            } else {
                (self.gl.DrawElementsInstanced)(
                    self.active_primitive,
                    index_count as GLsizei,
                    idx_ty,
                    ptr,
                    instance_count as GLsizei,
                );
            }
        }
    }

    pub fn end_pass(&mut self) {
        if let Some(inv) = self.gl.InvalidateFramebuffer {
            let mut atts = [0 as GLenum; 2];
            let mut n = 0;
            if self.active_color_store == StoreOp::DontCare {
                atts[n] = if self.active_fbo == 0 {
                    GL_COLOR
                } else {
                    GL_COLOR_ATTACHMENT0
                };
                n += 1;
            }
            if self.active_has_depth && self.active_depth_store == StoreOp::DontCare {
                atts[n] = if self.active_fbo == 0 {
                    GL_DEPTH
                } else {
                    GL_DEPTH_ATTACHMENT
                };
                n += 1;
            }
            if n > 0 {
                unsafe {
                    inv(GL_FRAMEBUFFER, n as GLsizei, atts.as_ptr());
                }
            }
        }
        if self.active_fbo != 0 {
            unsafe {
                (self.gl.BindFramebuffer)(GL_FRAMEBUFFER, 0);
            }
            self.active_fbo = 0;
        }
    }

    pub fn read_target_rgba(&mut self, target: RenderTargetId) -> Result<Vec<u8>, String> {
        let rt = self
            .targets
            .get(target.raw())
            .ok_or_else(|| "invalid RenderTargetId".to_string())?;
        let w = rt.width as usize;
        let h = rt.height as usize;
        let fbo = rt.fbo;
        let mut raw = vec![0u8; w * h * 4];
        unsafe {
            (self.gl.BindFramebuffer)(GL_FRAMEBUFFER, fbo);
            (self.gl.ReadPixels)(
                0,
                0,
                w as GLsizei,
                h as GLsizei,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                raw.as_mut_ptr() as *mut c_void,
            );
            (self.gl.BindFramebuffer)(GL_FRAMEBUFFER, self.active_fbo);
        }
        // Flip vertically so row 0 is top of image (matching Vulkan readback).
        let row_bytes = w * 4;
        let mut top_down = vec![0u8; raw.len()];
        for y in 0..h {
            let src = (h - 1 - y) * row_bytes;
            let dst = y * row_bytes;
            top_down[dst..dst + row_bytes].copy_from_slice(&raw[src..src + row_bytes]);
        }
        Ok(top_down)
    }

    pub fn flush_hint(&mut self) {
        // SAFETY: The backend's context is current on the rendering thread.
        // Flush is a required GL/GLES entry point loaded with this context.
        unsafe { (self.gl.Flush)() }
    }

    pub fn commit(&mut self) {
        self.ubos.advance();
    }
}

impl Drop for GlBackend {
    fn drop(&mut self) {
        self.ubos.destroy(&self.gl);
        for rt in self.targets.drain_all() {
            unsafe {
                if rt.depth_rb != 0 {
                    (self.gl.DeleteRenderbuffers)(1, &rt.depth_rb);
                }
                (self.gl.DeleteFramebuffers)(1, &rt.fbo);
            }
        }
        for s in self.shaders.drain_all() {
            unsafe {
                (self.gl.DeleteProgram)(s.program);
            }
        }
        for t in self.textures.drain_all() {
            unsafe {
                (self.gl.DeleteTextures)(1, &t.tex);
            }
        }
        for b in self.buffers.drain_all() {
            unsafe {
                (self.gl.DeleteBuffers)(b.slots.len() as GLsizei, b.slots.as_ptr());
            }
        }
        if self.shared_vao != 0 {
            unsafe {
                (self.gl.DeleteVertexArrays)(1, &self.shared_vao);
            }
        }
    }
}

unsafe fn set_vertex_attrib(
    gl: &Gl,
    loc: u32,
    fmt: VertexFormat,
    stride: GLsizei,
    ptr: *const c_void,
) {
    match fmt {
        VertexFormat::Float => (gl.VertexAttribPointer)(loc, 1, GL_FLOAT, GL_FALSE, stride, ptr),
        VertexFormat::Float2 => (gl.VertexAttribPointer)(loc, 2, GL_FLOAT, GL_FALSE, stride, ptr),
        VertexFormat::Float3 => (gl.VertexAttribPointer)(loc, 3, GL_FLOAT, GL_FALSE, stride, ptr),
        VertexFormat::Float4 => (gl.VertexAttribPointer)(loc, 4, GL_FLOAT, GL_FALSE, stride, ptr),
        VertexFormat::UByte4Norm => {
            (gl.VertexAttribPointer)(loc, 4, GL_UNSIGNED_BYTE, GL_TRUE, stride, ptr)
        }
        VertexFormat::Short2Norm => {
            (gl.VertexAttribPointer)(loc, 2, GL_SHORT, GL_TRUE, stride, ptr)
        }
        VertexFormat::Short4Norm => {
            (gl.VertexAttribPointer)(loc, 4, GL_SHORT, GL_TRUE, stride, ptr)
        }
        VertexFormat::UByte4 => (gl.VertexAttribIPointer)(loc, 4, GL_UNSIGNED_BYTE, stride, ptr),
        VertexFormat::Int => (gl.VertexAttribIPointer)(loc, 1, GL_INT, stride, ptr),
        VertexFormat::Int2 => (gl.VertexAttribIPointer)(loc, 2, GL_INT, stride, ptr),
        VertexFormat::Int4 => (gl.VertexAttribIPointer)(loc, 4, GL_INT, stride, ptr),
        VertexFormat::UInt => (gl.VertexAttribIPointer)(loc, 1, GL_UNSIGNED_INT, stride, ptr),
    }
}

unsafe fn apply_sampler(gl: &Gl, s: SamplerDesc) {
    let min = match (s.min_filter, s.mip_filter) {
        (Filter::Nearest, None) => GL_NEAREST,
        (Filter::Linear, None) => GL_LINEAR,
        (Filter::Nearest, Some(Filter::Nearest)) => GL_NEAREST_MIPMAP_NEAREST,
        (Filter::Linear, Some(Filter::Nearest)) => GL_LINEAR_MIPMAP_NEAREST,
        (Filter::Nearest, Some(Filter::Linear)) => GL_NEAREST_MIPMAP_LINEAR,
        (Filter::Linear, Some(Filter::Linear)) => GL_LINEAR_MIPMAP_LINEAR,
    };
    let mag = match s.mag_filter {
        Filter::Nearest => GL_NEAREST,
        Filter::Linear => GL_LINEAR,
    };
    (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min);
    (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, mag);
    (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, gl_wrap(s.wrap_u));
    (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, gl_wrap(s.wrap_v));
}

fn gl_wrap(w: Wrap) -> GLint {
    match w {
        Wrap::Repeat => GL_REPEAT,
        Wrap::ClampToEdge => GL_CLAMP_TO_EDGE,
        Wrap::MirroredRepeat => GL_MIRRORED_REPEAT,
    }
}

fn gl_buffer_target(kind: BufferKind) -> GLenum {
    match kind {
        BufferKind::Vertex => GL_ARRAY_BUFFER,
        BufferKind::Index => GL_ELEMENT_ARRAY_BUFFER,
    }
}

fn gl_buffer_usage(usage: BufferUsage) -> GLenum {
    match usage {
        BufferUsage::Immutable => GL_STATIC_DRAW,
        BufferUsage::Dynamic => GL_DYNAMIC_DRAW,
        BufferUsage::Stream => GL_STREAM_DRAW,
    }
}

fn gl_uncompressed_format(fmt: TextureFormat, is_gles: bool) -> (GLint, GLenum, GLenum) {
    match fmt {
        TextureFormat::Rgba8 => (GL_RGBA8 as GLint, GL_RGBA, GL_UNSIGNED_BYTE),
        TextureFormat::Rgb565 => (
            if is_gles {
                GL_RGB565 as GLint
            } else {
                // `GL_RGB565` was added in desktop OpenGL 4.1; use unsized `GL_RGB` on GL 3.3 Core.
                GL_RGB as GLint
            },
            GL_RGB,
            GL_UNSIGNED_SHORT_5_6_5,
        ),
        TextureFormat::R8 => (GL_R8 as GLint, GL_RED, GL_UNSIGNED_BYTE),
        TextureFormat::Etc2Rgb8 | TextureFormat::Etc2Rgba8 => {
            unreachable!("compressed format handled separately")
        }
    }
}

fn gl_compressed_format(fmt: TextureFormat) -> GLenum {
    match fmt {
        TextureFormat::Etc2Rgb8 => GL_COMPRESSED_RGB8_ETC2,
        TextureFormat::Etc2Rgba8 => GL_COMPRESSED_RGBA8_ETC2_EAC,
        _ => unreachable!(),
    }
}

fn gl_primitive(p: Primitive) -> GLenum {
    match p {
        Primitive::Triangles => GL_TRIANGLES,
        Primitive::TriangleStrip => GL_TRIANGLE_STRIP,
        Primitive::Lines => GL_LINES,
        Primitive::LineStrip => GL_LINE_STRIP,
        Primitive::Points => GL_POINTS,
    }
}

fn gl_index_type(t: IndexType) -> GLenum {
    match t {
        IndexType::U16 => GL_UNSIGNED_SHORT,
        IndexType::U32 => GL_UNSIGNED_INT,
    }
}

fn gl_compare(c: Compare) -> GLenum {
    match c {
        Compare::Never => GL_NEVER,
        Compare::Less => GL_LESS,
        Compare::Equal => GL_EQUAL,
        Compare::LessEqual => GL_LEQUAL,
        Compare::Greater => GL_GREATER,
        Compare::NotEqual => GL_NOTEQUAL,
        Compare::GreaterEqual => GL_GEQUAL,
        Compare::Always => GL_ALWAYS,
    }
}

fn gl_blend_factor(f: BlendFactor) -> GLenum {
    match f {
        BlendFactor::Zero => GL_ZERO,
        BlendFactor::One => GL_ONE,
        BlendFactor::SrcColor => GL_SRC_COLOR,
        BlendFactor::OneMinusSrcColor => GL_ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => GL_SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => GL_ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => GL_DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => GL_ONE_MINUS_DST_ALPHA,
        BlendFactor::DstColor => GL_DST_COLOR,
        BlendFactor::OneMinusDstColor => GL_ONE_MINUS_DST_COLOR,
    }
}

fn gl_blend_op(o: BlendOp) -> GLenum {
    match o {
        BlendOp::Add => GL_FUNC_ADD,
        BlendOp::Subtract => GL_FUNC_SUBTRACT,
        BlendOp::ReverseSubtract => GL_FUNC_REVERSE_SUBTRACT,
        BlendOp::Min => GL_MIN,
        BlendOp::Max => GL_MAX,
    }
}
