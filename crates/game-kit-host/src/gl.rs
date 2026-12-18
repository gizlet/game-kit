//! Common OpenGL 3.3 Core / OpenGL ES 3.0 function table plus practical helpers:
//! - [`shader_preamble`] / [`compile_program`] for dual GL 3.3 / GLES 3.0 shaders
//! - [`OffscreenTarget`] + [`write_rgba_to_ppm`] for 16px-aligned FBO rendering & screenshots
//! - [`RingVbo`] for multi-slot dynamic VBO rotation (avoiding Panfrost `glBufferSubData` stalls)
//!
//! Every non-`Option` function pointer on [`Gl`] lies strictly inside the intersection
//! of desktop OpenGL 3.3 Core and OpenGL ES 3.0. Profile-specific entry points
//! (`PolygonMode`, `TexStorage2D`, `InvalidateFramebuffer`) are loaded as `Option`.

use std::ffi::CString;
use std::fs::File;
use std::io::Write;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::Path;

#[cfg(feature = "sdl")]
use crate::sdl::SdlWindow;

pub type GLenum = c_uint;
pub type GLboolean = u8;
pub type GLbitfield = c_uint;
pub type GLint = c_int;
pub type GLuint = c_uint;
pub type GLsizei = c_int;
pub type GLfloat = f32;
pub type GLintptr = isize;
pub type GLsizeiptr = isize;

/// Recommended ring-buffer slot count for dynamic CPU-uploaded VBOs on Mali-G31 / Panfrost
/// under Gizlet OS Runtime 1's 8-buffer GBM pipeline (2–3 frames in flight).
pub const PANFROST_RING_SLOTS: usize = 4;

pub const GL_FALSE: GLboolean = 0;
pub const GL_TRUE: GLboolean = 1;
pub const GL_NO_ERROR: GLenum = 0;
pub const GL_NONE: GLenum = 0;

pub const GL_DEPTH_BUFFER_BIT: GLbitfield = 0x0000_0100;
pub const GL_STENCIL_BUFFER_BIT: GLbitfield = 0x0000_0400;
pub const GL_COLOR_BUFFER_BIT: GLbitfield = 0x0000_4000;

pub const GL_POINTS: GLenum = 0x0000;
pub const GL_LINES: GLenum = 0x0001;
pub const GL_LINE_STRIP: GLenum = 0x0003;
pub const GL_TRIANGLES: GLenum = 0x0004;
pub const GL_TRIANGLE_STRIP: GLenum = 0x0005;
pub const GL_TRIANGLE_FAN: GLenum = 0x0006;

pub const GL_NEVER: GLenum = 0x0200;
pub const GL_LESS: GLenum = 0x0201;
pub const GL_EQUAL: GLenum = 0x0202;
pub const GL_LEQUAL: GLenum = 0x0203;
pub const GL_GREATER: GLenum = 0x0204;
pub const GL_NOTEQUAL: GLenum = 0x0205;
pub const GL_GEQUAL: GLenum = 0x0206;
pub const GL_ALWAYS: GLenum = 0x0207;

pub const GL_ZERO: GLenum = 0;
pub const GL_ONE: GLenum = 1;
pub const GL_SRC_COLOR: GLenum = 0x0300;
pub const GL_ONE_MINUS_SRC_COLOR: GLenum = 0x0301;
pub const GL_SRC_ALPHA: GLenum = 0x0302;
pub const GL_ONE_MINUS_SRC_ALPHA: GLenum = 0x0303;
pub const GL_DST_ALPHA: GLenum = 0x0304;
pub const GL_ONE_MINUS_DST_ALPHA: GLenum = 0x0305;
pub const GL_DST_COLOR: GLenum = 0x0306;
pub const GL_ONE_MINUS_DST_COLOR: GLenum = 0x0307;

pub const GL_FUNC_ADD: GLenum = 0x8006;
pub const GL_MIN: GLenum = 0x8007;
pub const GL_MAX: GLenum = 0x8008;
pub const GL_FUNC_SUBTRACT: GLenum = 0x800A;
pub const GL_FUNC_REVERSE_SUBTRACT: GLenum = 0x800B;

pub const GL_FRONT: GLenum = 0x0404;
pub const GL_BACK: GLenum = 0x0405;
pub const GL_FRONT_AND_BACK: GLenum = 0x0408;
pub const GL_CW: GLenum = 0x0900;
pub const GL_CCW: GLenum = 0x0901;
pub const GL_LINE: GLenum = 0x1B01;
pub const GL_FILL: GLenum = 0x1B02;

pub const GL_CULL_FACE: GLenum = 0x0B44;
pub const GL_DEPTH_TEST: GLenum = 0x0B71;
pub const GL_STENCIL_TEST: GLenum = 0x0B90;
pub const GL_BLEND: GLenum = 0x0BE2;
pub const GL_SCISSOR_TEST: GLenum = 0x0C11;
pub const GL_UNPACK_ALIGNMENT: GLenum = 0x0CF5;
pub const GL_PACK_ALIGNMENT: GLenum = 0x0D05;
pub const GL_MAX_TEXTURE_SIZE: GLenum = 0x0D33;

pub const GL_TEXTURE_2D: GLenum = 0x0DE1;
pub const GL_TEXTURE_CUBE_MAP: GLenum = 0x8513;

pub const GL_BYTE: GLenum = 0x1400;
pub const GL_SHORT: GLenum = 0x1402;
pub const GL_UNSIGNED_BYTE: GLenum = 0x1401;
pub const GL_UNSIGNED_SHORT: GLenum = 0x1403;
pub const GL_INT: GLenum = 0x1404;
pub const GL_UNSIGNED_INT: GLenum = 0x1405;
pub const GL_FLOAT: GLenum = 0x1406;
pub const GL_HALF_FLOAT: GLenum = 0x140B;

pub const GL_RED: GLenum = 0x1903;
pub const GL_RGB: GLenum = 0x1907;
pub const GL_RGBA: GLenum = 0x1908;
pub const GL_RG: GLenum = 0x8227;
pub const GL_R8: GLenum = 0x8229;
pub const GL_RG8: GLenum = 0x822B;

pub const GL_NEAREST: GLint = 0x2600;
pub const GL_LINEAR: GLint = 0x2601;
pub const GL_NEAREST_MIPMAP_NEAREST: GLint = 0x2700;
pub const GL_LINEAR_MIPMAP_NEAREST: GLint = 0x2701;
pub const GL_NEAREST_MIPMAP_LINEAR: GLint = 0x2702;
pub const GL_LINEAR_MIPMAP_LINEAR: GLint = 0x2703;
pub const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
pub const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
pub const GL_TEXTURE_WRAP_S: GLenum = 0x2802;
pub const GL_TEXTURE_WRAP_T: GLenum = 0x2803;
pub const GL_REPEAT: GLint = 0x2901;
pub const GL_CLAMP_TO_EDGE: GLint = 0x812F;
pub const GL_MIRRORED_REPEAT: GLint = 0x8370;
pub const GL_TEXTURE_BASE_LEVEL: GLenum = 0x813C;
pub const GL_TEXTURE_MAX_LEVEL: GLenum = 0x813D;
pub const GL_POLYGON_OFFSET_FILL: GLenum = 0x8037;

pub const GL_RGB8: GLenum = 0x8051;
pub const GL_RGBA4: GLenum = 0x8056;
pub const GL_RGBA8: GLenum = 0x8058;
pub const GL_RGB565: GLenum = 0x8D62;
pub const GL_COMPRESSED_RGB8_ETC2: GLenum = 0x9274;
pub const GL_COMPRESSED_RGBA8_ETC2_EAC: GLenum = 0x9278;
pub const GL_UNSIGNED_SHORT_4_4_4_4: GLenum = 0x8033;
pub const GL_UNSIGNED_SHORT_5_6_5: GLenum = 0x8363;

pub const GL_TEXTURE0: GLenum = 0x84C0;
pub const GL_ARRAY_BUFFER: GLenum = 0x8892;
pub const GL_ELEMENT_ARRAY_BUFFER: GLenum = 0x8893;
pub const GL_UNIFORM_BUFFER: GLenum = 0x8A11;
pub const GL_MAX_UNIFORM_BLOCK_SIZE: GLenum = 0x8A30;
pub const GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT: GLenum = 0x8A34;
pub const GL_INVALID_INDEX: GLuint = 0xFFFF_FFFF;
pub const GL_STATIC_DRAW: GLenum = 0x88E4;
pub const GL_STREAM_DRAW: GLenum = 0x88E0;
pub const GL_DYNAMIC_DRAW: GLenum = 0x88E8;

pub const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
pub const GL_VERTEX_SHADER: GLenum = 0x8B31;
pub const GL_COMPILE_STATUS: GLenum = 0x8B81;
pub const GL_LINK_STATUS: GLenum = 0x8B82;
pub const GL_INFO_LOG_LENGTH: GLenum = 0x8B84;
pub const GL_SHADING_LANGUAGE_VERSION: GLenum = 0x8B8C;

pub const GL_FRAMEBUFFER: GLenum = 0x8D40;
pub const GL_READ_FRAMEBUFFER: GLenum = 0x8CA8;
pub const GL_DRAW_FRAMEBUFFER: GLenum = 0x8CA9;
pub const GL_RENDERBUFFER: GLenum = 0x8D41;
pub const GL_DEPTH_COMPONENT16: GLenum = 0x81A5;
pub const GL_DEPTH_COMPONENT24: GLenum = 0x81A6;
pub const GL_DEPTH24_STENCIL8: GLenum = 0x88F0;
pub const GL_COLOR: GLenum = 0x1800;
pub const GL_DEPTH: GLenum = 0x1801;
pub const GL_COLOR_ATTACHMENT0: GLenum = 0x8CE0;
pub const GL_DEPTH_ATTACHMENT: GLenum = 0x8D00;
pub const GL_DEPTH_STENCIL_ATTACHMENT: GLenum = 0x821A;
pub const GL_FRAMEBUFFER_COMPLETE: GLenum = 0x8CD5;

pub const GL_VENDOR: GLenum = 0x1F00;
pub const GL_RENDERER: GLenum = 0x1F01;
pub const GL_VERSION: GLenum = 0x1F02;

#[allow(non_snake_case)]
#[derive(Clone, Copy)]
pub struct Gl {
    pub GetError: unsafe extern "C" fn() -> GLenum,
    pub GetString: unsafe extern "C" fn(GLenum) -> *const u8,
    pub GetIntegerv: unsafe extern "C" fn(GLenum, *mut GLint),
    pub GetBooleanv: unsafe extern "C" fn(GLenum, *mut GLboolean),
    pub Flush: unsafe extern "C" fn(),
    pub Finish: unsafe extern "C" fn(),

    pub Viewport: unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei),
    pub Scissor: unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei),
    pub ClearColor: unsafe extern "C" fn(GLfloat, GLfloat, GLfloat, GLfloat),
    pub Clear: unsafe extern "C" fn(GLbitfield),
    pub Enable: unsafe extern "C" fn(GLenum),
    pub Disable: unsafe extern "C" fn(GLenum),
    pub ColorMask: unsafe extern "C" fn(GLboolean, GLboolean, GLboolean, GLboolean),
    pub DepthMask: unsafe extern "C" fn(GLboolean),
    pub DepthFunc: unsafe extern "C" fn(GLenum),
    pub StencilFunc: unsafe extern "C" fn(GLenum, GLint, GLuint),
    pub StencilOp: unsafe extern "C" fn(GLenum, GLenum, GLenum),
    pub StencilMask: unsafe extern "C" fn(GLuint),
    pub BlendFunc: unsafe extern "C" fn(GLenum, GLenum),
    pub BlendFuncSeparate: unsafe extern "C" fn(GLenum, GLenum, GLenum, GLenum),
    pub BlendEquation: unsafe extern "C" fn(GLenum),
    pub BlendEquationSeparate: unsafe extern "C" fn(GLenum, GLenum),
    pub CullFace: unsafe extern "C" fn(GLenum),
    pub FrontFace: unsafe extern "C" fn(GLenum),
    pub PolygonOffset: unsafe extern "C" fn(GLfloat, GLfloat),
    pub LineWidth: unsafe extern "C" fn(GLfloat),
    pub PolygonMode: Option<unsafe extern "C" fn(GLenum, GLenum)>,
    pub PixelStorei: unsafe extern "C" fn(GLenum, GLint),
    pub ReadPixels:
        unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *mut c_void),

    pub GenVertexArrays: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub BindVertexArray: unsafe extern "C" fn(GLuint),
    pub DeleteVertexArrays: unsafe extern "C" fn(GLsizei, *const GLuint),

    pub GenBuffers: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub BindBuffer: unsafe extern "C" fn(GLenum, GLuint),
    pub BindBufferBase: unsafe extern "C" fn(GLenum, GLuint, GLuint),
    pub BindBufferRange: unsafe extern "C" fn(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr),
    pub BufferData: unsafe extern "C" fn(GLenum, GLsizeiptr, *const c_void, GLenum),
    pub BufferSubData: unsafe extern "C" fn(GLenum, GLintptr, GLsizeiptr, *const c_void),
    pub DeleteBuffers: unsafe extern "C" fn(GLsizei, *const GLuint),
    pub EnableVertexAttribArray: unsafe extern "C" fn(GLuint),
    pub DisableVertexAttribArray: unsafe extern "C" fn(GLuint),
    pub VertexAttribPointer:
        unsafe extern "C" fn(GLuint, GLint, GLenum, GLboolean, GLsizei, *const c_void),
    pub VertexAttribIPointer: unsafe extern "C" fn(GLuint, GLint, GLenum, GLsizei, *const c_void),
    pub VertexAttribDivisor: unsafe extern "C" fn(GLuint, GLuint),

    pub DrawArrays: unsafe extern "C" fn(GLenum, GLint, GLsizei),
    pub DrawArraysInstanced: unsafe extern "C" fn(GLenum, GLint, GLsizei, GLsizei),
    pub DrawElements: unsafe extern "C" fn(GLenum, GLsizei, GLenum, *const c_void),
    pub DrawElementsInstanced:
        unsafe extern "C" fn(GLenum, GLsizei, GLenum, *const c_void, GLsizei),

    pub GenTextures: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub BindTexture: unsafe extern "C" fn(GLenum, GLuint),
    pub ActiveTexture: unsafe extern "C" fn(GLenum),
    pub TexParameteri: unsafe extern "C" fn(GLenum, GLenum, GLint),
    pub TexImage2D: unsafe extern "C" fn(
        GLenum,
        GLint,
        GLint,
        GLsizei,
        GLsizei,
        GLint,
        GLenum,
        GLenum,
        *const c_void,
    ),
    pub TexSubImage2D: unsafe extern "C" fn(
        GLenum,
        GLint,
        GLint,
        GLint,
        GLsizei,
        GLsizei,
        GLenum,
        GLenum,
        *const c_void,
    ),
    pub TexStorage2D: Option<unsafe extern "C" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei)>,
    pub CopyTexSubImage2D:
        unsafe extern "C" fn(GLenum, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei),
    pub CompressedTexImage2D: unsafe extern "C" fn(
        GLenum,
        GLint,
        GLenum,
        GLsizei,
        GLsizei,
        GLint,
        GLsizei,
        *const c_void,
    ),
    pub CompressedTexSubImage2D: unsafe extern "C" fn(
        GLenum,
        GLint,
        GLint,
        GLint,
        GLsizei,
        GLsizei,
        GLenum,
        GLsizei,
        *const c_void,
    ),
    pub GenerateMipmap: unsafe extern "C" fn(GLenum),
    pub DeleteTextures: unsafe extern "C" fn(GLsizei, *const GLuint),

    pub GenSamplers: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub DeleteSamplers: unsafe extern "C" fn(GLsizei, *const GLuint),
    pub BindSampler: unsafe extern "C" fn(GLuint, GLuint),
    pub SamplerParameteri: unsafe extern "C" fn(GLuint, GLenum, GLint),

    pub CreateShader: unsafe extern "C" fn(GLenum) -> GLuint,
    pub ShaderSource: unsafe extern "C" fn(GLuint, GLsizei, *const *const c_char, *const GLint),
    pub CompileShader: unsafe extern "C" fn(GLuint),
    pub GetShaderiv: unsafe extern "C" fn(GLuint, GLenum, *mut GLint),
    pub GetShaderInfoLog: unsafe extern "C" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub DeleteShader: unsafe extern "C" fn(GLuint),

    pub CreateProgram: unsafe extern "C" fn() -> GLuint,
    pub AttachShader: unsafe extern "C" fn(GLuint, GLuint),
    pub LinkProgram: unsafe extern "C" fn(GLuint),
    pub GetProgramiv: unsafe extern "C" fn(GLuint, GLenum, *mut GLint),
    pub GetProgramInfoLog: unsafe extern "C" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char),
    pub UseProgram: unsafe extern "C" fn(GLuint),
    pub DeleteProgram: unsafe extern "C" fn(GLuint),

    pub GetUniformLocation: unsafe extern "C" fn(GLuint, *const c_char) -> GLint,
    pub GetUniformBlockIndex: unsafe extern "C" fn(GLuint, *const c_char) -> GLuint,
    pub UniformBlockBinding: unsafe extern "C" fn(GLuint, GLuint, GLuint),
    pub Uniform1i: unsafe extern "C" fn(GLint, GLint),
    pub Uniform1iv: unsafe extern "C" fn(GLint, GLsizei, *const GLint),
    pub Uniform1f: unsafe extern "C" fn(GLint, GLfloat),
    pub Uniform1fv: unsafe extern "C" fn(GLint, GLsizei, *const GLfloat),
    pub Uniform2f: unsafe extern "C" fn(GLint, GLfloat, GLfloat),
    pub Uniform2fv: unsafe extern "C" fn(GLint, GLsizei, *const GLfloat),
    pub Uniform3f: unsafe extern "C" fn(GLint, GLfloat, GLfloat, GLfloat),
    pub Uniform3fv: unsafe extern "C" fn(GLint, GLsizei, *const GLfloat),
    pub Uniform4f: unsafe extern "C" fn(GLint, GLfloat, GLfloat, GLfloat, GLfloat),
    pub Uniform4fv: unsafe extern "C" fn(GLint, GLsizei, *const GLfloat),
    pub UniformMatrix3fv: unsafe extern "C" fn(GLint, GLsizei, GLboolean, *const GLfloat),
    pub UniformMatrix4fv: unsafe extern "C" fn(GLint, GLsizei, GLboolean, *const GLfloat),

    pub GenFramebuffers: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub BindFramebuffer: unsafe extern "C" fn(GLenum, GLuint),
    pub DeleteFramebuffers: unsafe extern "C" fn(GLsizei, *const GLuint),
    pub CheckFramebufferStatus: unsafe extern "C" fn(GLenum) -> GLenum,
    pub BlitFramebuffer: unsafe extern "C" fn(
        GLint,
        GLint,
        GLint,
        GLint,
        GLint,
        GLint,
        GLint,
        GLint,
        GLbitfield,
        GLenum,
    ),
    pub DrawBuffers: unsafe extern "C" fn(GLsizei, *const GLenum),
    pub ReadBuffer: unsafe extern "C" fn(GLenum),
    pub InvalidateFramebuffer: Option<unsafe extern "C" fn(GLenum, GLsizei, *const GLenum)>,
    pub GenRenderbuffers: unsafe extern "C" fn(GLsizei, *mut GLuint),
    pub BindRenderbuffer: unsafe extern "C" fn(GLenum, GLuint),
    pub RenderbufferStorage: unsafe extern "C" fn(GLenum, GLenum, GLsizei, GLsizei),
    pub FramebufferRenderbuffer: unsafe extern "C" fn(GLenum, GLenum, GLenum, GLuint),
    pub FramebufferTexture2D: unsafe extern "C" fn(GLenum, GLenum, GLenum, GLuint, GLint),
    pub DeleteRenderbuffers: unsafe extern "C" fn(GLsizei, *const GLuint),
}

impl Gl {
    #[cfg(feature = "sdl")]
    pub fn load(win: &SdlWindow) -> Result<Self, String> {
        Self::load_with(win.is_gles, |name| win.gl_get_proc_address(name))
    }

    pub fn load_with<F>(is_gles: bool, mut get_proc: F) -> Result<Self, String>
    where
        F: FnMut(&str) -> *const c_void,
    {
        macro_rules! load_fn {
            ($name:ident, $ty:ty) => {{
                let full = concat!("gl", stringify!($name));
                let ptr = get_proc(full);
                if ptr.is_null() {
                    return Err(format!("missing OpenGL symbol {full}"));
                }
                unsafe { std::mem::transmute::<*const c_void, $ty>(ptr) }
            }};
        }
        macro_rules! load_opt {
            ($name:ident, $ty:ty) => {{
                let full = concat!("gl", stringify!($name));
                let ptr = get_proc(full);
                if ptr.is_null() {
                    None
                } else {
                    Some(unsafe { std::mem::transmute::<*const c_void, $ty>(ptr) })
                }
            }};
        }

        let polygon_mode = if is_gles {
            None
        } else {
            load_opt!(PolygonMode, unsafe extern "C" fn(GLenum, GLenum))
        };

        Ok(Self {
            GetError: load_fn!(GetError, unsafe extern "C" fn() -> GLenum),
            GetString: load_fn!(GetString, unsafe extern "C" fn(GLenum) -> *const u8),
            GetIntegerv: load_fn!(GetIntegerv, unsafe extern "C" fn(GLenum, *mut GLint)),
            GetBooleanv: load_fn!(GetBooleanv, unsafe extern "C" fn(GLenum, *mut GLboolean)),
            Flush: load_fn!(Flush, unsafe extern "C" fn()),
            Finish: load_fn!(Finish, unsafe extern "C" fn()),

            Viewport: load_fn!(
                Viewport,
                unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei)
            ),
            Scissor: load_fn!(
                Scissor,
                unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei)
            ),
            ClearColor: load_fn!(
                ClearColor,
                unsafe extern "C" fn(GLfloat, GLfloat, GLfloat, GLfloat)
            ),
            Clear: load_fn!(Clear, unsafe extern "C" fn(GLbitfield)),
            Enable: load_fn!(Enable, unsafe extern "C" fn(GLenum)),
            Disable: load_fn!(Disable, unsafe extern "C" fn(GLenum)),
            ColorMask: load_fn!(
                ColorMask,
                unsafe extern "C" fn(GLboolean, GLboolean, GLboolean, GLboolean)
            ),
            DepthMask: load_fn!(DepthMask, unsafe extern "C" fn(GLboolean)),
            DepthFunc: load_fn!(DepthFunc, unsafe extern "C" fn(GLenum)),
            StencilFunc: load_fn!(StencilFunc, unsafe extern "C" fn(GLenum, GLint, GLuint)),
            StencilOp: load_fn!(StencilOp, unsafe extern "C" fn(GLenum, GLenum, GLenum)),
            StencilMask: load_fn!(StencilMask, unsafe extern "C" fn(GLuint)),
            BlendFunc: load_fn!(BlendFunc, unsafe extern "C" fn(GLenum, GLenum)),
            BlendFuncSeparate: load_fn!(
                BlendFuncSeparate,
                unsafe extern "C" fn(GLenum, GLenum, GLenum, GLenum)
            ),
            BlendEquation: load_fn!(BlendEquation, unsafe extern "C" fn(GLenum)),
            BlendEquationSeparate: load_fn!(
                BlendEquationSeparate,
                unsafe extern "C" fn(GLenum, GLenum)
            ),
            CullFace: load_fn!(CullFace, unsafe extern "C" fn(GLenum)),
            FrontFace: load_fn!(FrontFace, unsafe extern "C" fn(GLenum)),
            PolygonOffset: load_fn!(PolygonOffset, unsafe extern "C" fn(GLfloat, GLfloat)),
            LineWidth: load_fn!(LineWidth, unsafe extern "C" fn(GLfloat)),
            PolygonMode: polygon_mode,
            PixelStorei: load_fn!(PixelStorei, unsafe extern "C" fn(GLenum, GLint)),
            ReadPixels: load_fn!(
                ReadPixels,
                unsafe extern "C" fn(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, *mut c_void)
            ),

            GenVertexArrays: load_fn!(GenVertexArrays, unsafe extern "C" fn(GLsizei, *mut GLuint)),
            BindVertexArray: load_fn!(BindVertexArray, unsafe extern "C" fn(GLuint)),
            DeleteVertexArrays: load_fn!(
                DeleteVertexArrays,
                unsafe extern "C" fn(GLsizei, *const GLuint)
            ),

            GenBuffers: load_fn!(GenBuffers, unsafe extern "C" fn(GLsizei, *mut GLuint)),
            BindBuffer: load_fn!(BindBuffer, unsafe extern "C" fn(GLenum, GLuint)),
            BindBufferBase: load_fn!(BindBufferBase, unsafe extern "C" fn(GLenum, GLuint, GLuint)),
            BindBufferRange: load_fn!(
                BindBufferRange,
                unsafe extern "C" fn(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr)
            ),
            BufferData: load_fn!(
                BufferData,
                unsafe extern "C" fn(GLenum, GLsizeiptr, *const c_void, GLenum)
            ),
            BufferSubData: load_fn!(
                BufferSubData,
                unsafe extern "C" fn(GLenum, GLintptr, GLsizeiptr, *const c_void)
            ),
            DeleteBuffers: load_fn!(DeleteBuffers, unsafe extern "C" fn(GLsizei, *const GLuint)),
            EnableVertexAttribArray: load_fn!(
                EnableVertexAttribArray,
                unsafe extern "C" fn(GLuint)
            ),
            DisableVertexAttribArray: load_fn!(
                DisableVertexAttribArray,
                unsafe extern "C" fn(GLuint)
            ),
            VertexAttribPointer: load_fn!(
                VertexAttribPointer,
                unsafe extern "C" fn(GLuint, GLint, GLenum, GLboolean, GLsizei, *const c_void)
            ),
            VertexAttribIPointer: load_fn!(
                VertexAttribIPointer,
                unsafe extern "C" fn(GLuint, GLint, GLenum, GLsizei, *const c_void)
            ),
            VertexAttribDivisor: load_fn!(
                VertexAttribDivisor,
                unsafe extern "C" fn(GLuint, GLuint)
            ),

            DrawArrays: load_fn!(DrawArrays, unsafe extern "C" fn(GLenum, GLint, GLsizei)),
            DrawArraysInstanced: load_fn!(
                DrawArraysInstanced,
                unsafe extern "C" fn(GLenum, GLint, GLsizei, GLsizei)
            ),
            DrawElements: load_fn!(
                DrawElements,
                unsafe extern "C" fn(GLenum, GLsizei, GLenum, *const c_void)
            ),
            DrawElementsInstanced: load_fn!(
                DrawElementsInstanced,
                unsafe extern "C" fn(GLenum, GLsizei, GLenum, *const c_void, GLsizei)
            ),

            GenTextures: load_fn!(GenTextures, unsafe extern "C" fn(GLsizei, *mut GLuint)),
            BindTexture: load_fn!(BindTexture, unsafe extern "C" fn(GLenum, GLuint)),
            ActiveTexture: load_fn!(ActiveTexture, unsafe extern "C" fn(GLenum)),
            TexParameteri: load_fn!(TexParameteri, unsafe extern "C" fn(GLenum, GLenum, GLint)),
            TexImage2D: load_fn!(
                TexImage2D,
                unsafe extern "C" fn(
                    GLenum,
                    GLint,
                    GLint,
                    GLsizei,
                    GLsizei,
                    GLint,
                    GLenum,
                    GLenum,
                    *const c_void,
                )
            ),
            TexSubImage2D: load_fn!(
                TexSubImage2D,
                unsafe extern "C" fn(
                    GLenum,
                    GLint,
                    GLint,
                    GLint,
                    GLsizei,
                    GLsizei,
                    GLenum,
                    GLenum,
                    *const c_void,
                )
            ),
            TexStorage2D: load_opt!(
                TexStorage2D,
                unsafe extern "C" fn(GLenum, GLsizei, GLenum, GLsizei, GLsizei)
            ),
            CopyTexSubImage2D: load_fn!(
                CopyTexSubImage2D,
                unsafe extern "C" fn(GLenum, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei)
            ),
            CompressedTexImage2D: load_fn!(
                CompressedTexImage2D,
                unsafe extern "C" fn(
                    GLenum,
                    GLint,
                    GLenum,
                    GLsizei,
                    GLsizei,
                    GLint,
                    GLsizei,
                    *const c_void,
                )
            ),
            CompressedTexSubImage2D: load_fn!(
                CompressedTexSubImage2D,
                unsafe extern "C" fn(
                    GLenum,
                    GLint,
                    GLint,
                    GLint,
                    GLsizei,
                    GLsizei,
                    GLenum,
                    GLsizei,
                    *const c_void,
                )
            ),
            GenerateMipmap: load_fn!(GenerateMipmap, unsafe extern "C" fn(GLenum)),
            DeleteTextures: load_fn!(DeleteTextures, unsafe extern "C" fn(GLsizei, *const GLuint)),

            GenSamplers: load_fn!(GenSamplers, unsafe extern "C" fn(GLsizei, *mut GLuint)),
            DeleteSamplers: load_fn!(DeleteSamplers, unsafe extern "C" fn(GLsizei, *const GLuint)),
            BindSampler: load_fn!(BindSampler, unsafe extern "C" fn(GLuint, GLuint)),
            SamplerParameteri: load_fn!(
                SamplerParameteri,
                unsafe extern "C" fn(GLuint, GLenum, GLint)
            ),

            CreateShader: load_fn!(CreateShader, unsafe extern "C" fn(GLenum) -> GLuint),
            ShaderSource: load_fn!(
                ShaderSource,
                unsafe extern "C" fn(GLuint, GLsizei, *const *const c_char, *const GLint)
            ),
            CompileShader: load_fn!(CompileShader, unsafe extern "C" fn(GLuint)),
            GetShaderiv: load_fn!(
                GetShaderiv,
                unsafe extern "C" fn(GLuint, GLenum, *mut GLint)
            ),
            GetShaderInfoLog: load_fn!(
                GetShaderInfoLog,
                unsafe extern "C" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char)
            ),
            DeleteShader: load_fn!(DeleteShader, unsafe extern "C" fn(GLuint)),

            CreateProgram: load_fn!(CreateProgram, unsafe extern "C" fn() -> GLuint),
            AttachShader: load_fn!(AttachShader, unsafe extern "C" fn(GLuint, GLuint)),
            LinkProgram: load_fn!(LinkProgram, unsafe extern "C" fn(GLuint)),
            GetProgramiv: load_fn!(
                GetProgramiv,
                unsafe extern "C" fn(GLuint, GLenum, *mut GLint)
            ),
            GetProgramInfoLog: load_fn!(
                GetProgramInfoLog,
                unsafe extern "C" fn(GLuint, GLsizei, *mut GLsizei, *mut c_char)
            ),
            UseProgram: load_fn!(UseProgram, unsafe extern "C" fn(GLuint)),
            DeleteProgram: load_fn!(DeleteProgram, unsafe extern "C" fn(GLuint)),

            GetUniformLocation: load_fn!(
                GetUniformLocation,
                unsafe extern "C" fn(GLuint, *const c_char) -> GLint
            ),
            GetUniformBlockIndex: load_fn!(
                GetUniformBlockIndex,
                unsafe extern "C" fn(GLuint, *const c_char) -> GLuint
            ),
            UniformBlockBinding: load_fn!(
                UniformBlockBinding,
                unsafe extern "C" fn(GLuint, GLuint, GLuint)
            ),
            Uniform1i: load_fn!(Uniform1i, unsafe extern "C" fn(GLint, GLint)),
            Uniform1iv: load_fn!(
                Uniform1iv,
                unsafe extern "C" fn(GLint, GLsizei, *const GLint)
            ),
            Uniform1f: load_fn!(Uniform1f, unsafe extern "C" fn(GLint, GLfloat)),
            Uniform1fv: load_fn!(
                Uniform1fv,
                unsafe extern "C" fn(GLint, GLsizei, *const GLfloat)
            ),
            Uniform2f: load_fn!(Uniform2f, unsafe extern "C" fn(GLint, GLfloat, GLfloat)),
            Uniform2fv: load_fn!(
                Uniform2fv,
                unsafe extern "C" fn(GLint, GLsizei, *const GLfloat)
            ),
            Uniform3f: load_fn!(
                Uniform3f,
                unsafe extern "C" fn(GLint, GLfloat, GLfloat, GLfloat)
            ),
            Uniform3fv: load_fn!(
                Uniform3fv,
                unsafe extern "C" fn(GLint, GLsizei, *const GLfloat)
            ),
            Uniform4f: load_fn!(
                Uniform4f,
                unsafe extern "C" fn(GLint, GLfloat, GLfloat, GLfloat, GLfloat)
            ),
            Uniform4fv: load_fn!(
                Uniform4fv,
                unsafe extern "C" fn(GLint, GLsizei, *const GLfloat)
            ),
            UniformMatrix3fv: load_fn!(
                UniformMatrix3fv,
                unsafe extern "C" fn(GLint, GLsizei, GLboolean, *const GLfloat)
            ),
            UniformMatrix4fv: load_fn!(
                UniformMatrix4fv,
                unsafe extern "C" fn(GLint, GLsizei, GLboolean, *const GLfloat)
            ),

            GenFramebuffers: load_fn!(GenFramebuffers, unsafe extern "C" fn(GLsizei, *mut GLuint)),
            BindFramebuffer: load_fn!(BindFramebuffer, unsafe extern "C" fn(GLenum, GLuint)),
            DeleteFramebuffers: load_fn!(
                DeleteFramebuffers,
                unsafe extern "C" fn(GLsizei, *const GLuint)
            ),
            CheckFramebufferStatus: load_fn!(
                CheckFramebufferStatus,
                unsafe extern "C" fn(GLenum) -> GLenum
            ),
            BlitFramebuffer: load_fn!(
                BlitFramebuffer,
                unsafe extern "C" fn(
                    GLint,
                    GLint,
                    GLint,
                    GLint,
                    GLint,
                    GLint,
                    GLint,
                    GLint,
                    GLbitfield,
                    GLenum,
                )
            ),
            DrawBuffers: load_fn!(DrawBuffers, unsafe extern "C" fn(GLsizei, *const GLenum)),
            ReadBuffer: load_fn!(ReadBuffer, unsafe extern "C" fn(GLenum)),
            InvalidateFramebuffer: load_opt!(
                InvalidateFramebuffer,
                unsafe extern "C" fn(GLenum, GLsizei, *const GLenum)
            ),
            GenRenderbuffers: load_fn!(
                GenRenderbuffers,
                unsafe extern "C" fn(GLsizei, *mut GLuint)
            ),
            BindRenderbuffer: load_fn!(BindRenderbuffer, unsafe extern "C" fn(GLenum, GLuint)),
            RenderbufferStorage: load_fn!(
                RenderbufferStorage,
                unsafe extern "C" fn(GLenum, GLenum, GLsizei, GLsizei)
            ),
            FramebufferRenderbuffer: load_fn!(
                FramebufferRenderbuffer,
                unsafe extern "C" fn(GLenum, GLenum, GLenum, GLuint)
            ),
            FramebufferTexture2D: load_fn!(
                FramebufferTexture2D,
                unsafe extern "C" fn(GLenum, GLenum, GLenum, GLuint, GLint)
            ),
            DeleteRenderbuffers: load_fn!(
                DeleteRenderbuffers,
                unsafe extern "C" fn(GLsizei, *const GLuint)
            ),
        })
    }

    pub fn info_string(&self, name: GLenum) -> String {
        unsafe {
            let p = (self.GetString)(name);
            if p.is_null() {
                return "<unknown>".to_string();
            }
            std::ffi::CStr::from_ptr(p as *const c_char)
                .to_string_lossy()
                .into_owned()
        }
    }

    pub fn uniform_location(&self, prog: GLuint, name: &str) -> GLint {
        let Ok(c) = CString::new(name) else {
            return -1;
        };
        unsafe { (self.GetUniformLocation)(prog, c.as_ptr()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FragPrecision {
    /// `precision mediump float;` on GLES 3.0 (unlocks 2× FP16 ALU throughput on Mali-G31;
    /// beware the `65,504` FP16 ceiling—never square large sentinel distances).
    #[default]
    Medium,
    /// `precision highp float;` on GLES 3.0.
    High,
}

/// Return the version and precision header for a dual GL 3.3 Core / GLES 3.0 shader body.
pub const fn shader_preamble(
    is_gles: bool,
    stage: ShaderStage,
    frag_precision: FragPrecision,
) -> &'static str {
    if !is_gles {
        return "#version 330 core\n";
    }
    match (stage, frag_precision) {
        (ShaderStage::Vertex, _) => "#version 300 es\nprecision highp float;\n",
        (ShaderStage::Fragment, FragPrecision::Medium) => {
            "#version 300 es\nprecision mediump float;\n"
        }
        (ShaderStage::Fragment, FragPrecision::High) => "#version 300 es\nprecision highp float;\n",
    }
}

pub fn compile_shader_stage(gl: &Gl, stage: GLenum, src: &str) -> Result<GLuint, String> {
    unsafe {
        let sh = (gl.CreateShader)(stage);
        let ptr = src.as_ptr() as *const c_char;
        let len = src.len() as GLint;
        (gl.ShaderSource)(sh, 1, &ptr, &len);
        (gl.CompileShader)(sh);
        let mut ok = 0;
        (gl.GetShaderiv)(sh, GL_COMPILE_STATUS, &mut ok);
        if ok == 0 {
            let mut log_len = 0;
            (gl.GetShaderiv)(sh, GL_INFO_LOG_LENGTH, &mut log_len);
            let mut buf = vec![0u8; log_len.max(1) as usize];
            let mut written = 0;
            (gl.GetShaderInfoLog)(
                sh,
                buf.len() as GLsizei,
                &mut written,
                buf.as_mut_ptr() as *mut c_char,
            );
            (gl.DeleteShader)(sh);
            return Err(format!(
                "shader compile failed: {}",
                String::from_utf8_lossy(&buf[..written.max(0) as usize])
            ));
        }
        Ok(sh)
    }
}

pub fn compile_program(
    gl: &Gl,
    is_gles: bool,
    frag_precision: FragPrecision,
    vert_body: &str,
    frag_body: &str,
) -> Result<GLuint, String> {
    let vs_src = format!(
        "{}{vert_body}",
        shader_preamble(is_gles, ShaderStage::Vertex, frag_precision)
    );
    let fs_src = format!(
        "{}{frag_body}",
        shader_preamble(is_gles, ShaderStage::Fragment, frag_precision)
    );
    let vs = compile_shader_stage(gl, GL_VERTEX_SHADER, &vs_src)?;
    let fs = match compile_shader_stage(gl, GL_FRAGMENT_SHADER, &fs_src) {
        Ok(s) => s,
        Err(e) => {
            unsafe { (gl.DeleteShader)(vs) };
            return Err(e);
        }
    };
    unsafe {
        let prog = (gl.CreateProgram)();
        (gl.AttachShader)(prog, vs);
        (gl.AttachShader)(prog, fs);
        (gl.LinkProgram)(prog);
        (gl.DeleteShader)(vs);
        (gl.DeleteShader)(fs);
        let mut ok = 0;
        (gl.GetProgramiv)(prog, GL_LINK_STATUS, &mut ok);
        if ok == 0 {
            let mut log_len = 0;
            (gl.GetProgramiv)(prog, GL_INFO_LOG_LENGTH, &mut log_len);
            let mut buf = vec![0u8; log_len.max(1) as usize];
            let mut written = 0;
            (gl.GetProgramInfoLog)(
                prog,
                buf.len() as GLsizei,
                &mut written,
                buf.as_mut_ptr() as *mut c_char,
            );
            (gl.DeleteProgram)(prog);
            return Err(format!(
                "shader link failed: {}",
                String::from_utf8_lossy(&buf[..written.max(0) as usize])
            ));
        }
        Ok(prog)
    }
}

/// Round a pixel dimension up to the nearest multiple of 16 (minimum 16),
/// matching Mali-G31 / Panfrost tile alignment.
#[inline]
pub const fn align16(px: i32) -> i32 {
    if px <= 16 {
        16
    } else {
        (px + 15) & !15
    }
}

/// Offscreen `RGBA8` color + `DEPTH_COMPONENT24` renderbuffer framebuffer.
///
/// Call [`OffscreenTarget::destroy`] before dropping the GL context.
pub struct OffscreenTarget {
    pub width: i32,
    pub height: i32,
    pub fbo: GLuint,
    pub color_tex: GLuint,
    pub depth_rb: GLuint,
}

impl OffscreenTarget {
    pub fn create(gl: &Gl, width: i32, height: i32, filter: GLint) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);
        unsafe {
            let (mut fbo, mut color_tex, mut depth_rb) = (0, 0, 0);
            (gl.GenFramebuffers)(1, &mut fbo);
            (gl.BindFramebuffer)(GL_FRAMEBUFFER, fbo);

            (gl.GenTextures)(1, &mut color_tex);
            (gl.BindTexture)(GL_TEXTURE_2D, color_tex);
            (gl.TexImage2D)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8 as GLint,
                width,
                height,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                std::ptr::null(),
            );
            (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
            (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
            (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (gl.TexParameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (gl.FramebufferTexture2D)(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                color_tex,
                0,
            );

            (gl.GenRenderbuffers)(1, &mut depth_rb);
            (gl.BindRenderbuffer)(GL_RENDERBUFFER, depth_rb);
            (gl.RenderbufferStorage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
            (gl.FramebufferRenderbuffer)(
                GL_FRAMEBUFFER,
                GL_DEPTH_ATTACHMENT,
                GL_RENDERBUFFER,
                depth_rb,
            );

            let status = (gl.CheckFramebufferStatus)(GL_FRAMEBUFFER);
            (gl.BindFramebuffer)(GL_FRAMEBUFFER, 0);
            if status != GL_FRAMEBUFFER_COMPLETE {
                (gl.DeleteRenderbuffers)(1, &depth_rb);
                (gl.DeleteTextures)(1, &color_tex);
                (gl.DeleteFramebuffers)(1, &fbo);
                return Err(format!("offscreen framebuffer incomplete: {status:#x}"));
            }

            Ok(Self {
                width,
                height,
                fbo,
                color_tex,
                depth_rb,
            })
        }
    }

    pub fn bind(&self, gl: &Gl) {
        unsafe {
            (gl.BindFramebuffer)(GL_FRAMEBUFFER, self.fbo);
            (gl.Viewport)(0, 0, self.width, self.height);
        }
    }

    pub fn unbind(gl: &Gl) {
        unsafe {
            (gl.BindFramebuffer)(GL_FRAMEBUFFER, 0);
        }
    }

    /// Read bottom-up `RGBA8` pixels from this target.
    pub fn read_rgba(&self, gl: &Gl) -> Vec<u8> {
        let mut pixels = vec![0u8; (self.width as usize) * (self.height as usize) * 4];
        unsafe {
            (gl.BindFramebuffer)(GL_FRAMEBUFFER, self.fbo);
            (gl.PixelStorei)(GL_PACK_ALIGNMENT, 1);
            (gl.ReadPixels)(
                0,
                0,
                self.width,
                self.height,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                pixels.as_mut_ptr() as *mut c_void,
            );
            (gl.BindFramebuffer)(GL_FRAMEBUFFER, 0);
        }
        pixels
    }

    pub fn save_ppm<P: AsRef<Path>>(&self, gl: &Gl, out_path: P) -> Result<(), String> {
        let pixels = self.read_rgba(gl);
        write_rgba_to_ppm(
            out_path,
            self.width as usize,
            self.height as usize,
            &pixels,
            true,
        )
    }

    pub fn destroy(self, gl: &Gl) {
        unsafe {
            (gl.DeleteRenderbuffers)(1, &self.depth_rb);
            (gl.DeleteTextures)(1, &self.color_tex);
            (gl.DeleteFramebuffers)(1, &self.fbo);
        }
    }
}

/// Write `RGBA8` pixels to a binary `P6` PPM image. Set `flip_y = true` when
/// passing OpenGL's bottom-up `glReadPixels` buffer.
pub fn write_rgba_to_ppm<P: AsRef<Path>>(
    out_path: P,
    width: usize,
    height: usize,
    rgba: &[u8],
    flip_y: bool,
) -> Result<(), String> {
    let expected = width.saturating_mul(height).saturating_mul(4);
    if rgba.len() < expected {
        return Err(format!(
            "RGBA buffer too small for {width}x{height}: need {expected}, got {}",
            rgba.len()
        ));
    }
    let path = out_path.as_ref();
    let mut file =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    write!(file, "P6\n{width} {height}\n255\n")
        .map_err(|e| format!("failed to write PPM header: {e}"))?;
    let mut rgb_row = vec![0u8; width * 3];
    for row_idx in 0..height {
        let y = if flip_y {
            height - 1 - row_idx
        } else {
            row_idx
        };
        let row_start = y * width * 4;
        for x in 0..width {
            rgb_row[x * 3] = rgba[row_start + x * 4];
            rgb_row[x * 3 + 1] = rgba[row_start + x * 4 + 1];
            rgb_row[x * 3 + 2] = rgba[row_start + x * 4 + 2];
        }
        file.write_all(&rgb_row)
            .map_err(|e| format!("failed to write PPM row: {e}"))?;
    }
    Ok(())
}

/// Multi-slot rotating GPU buffer to avoid calling `glBufferSubData` on a buffer
/// currently referenced by an in-flight GPU frame (use [`PANFROST_RING_SLOTS`] on RK3326).
pub struct RingVbo {
    target: GLenum,
    buffers: Vec<GLuint>,
    capacities: Vec<usize>,
    cursor: usize,
}

impl RingVbo {
    pub fn create(gl: &Gl, slots: usize, target: GLenum) -> Self {
        let slots = slots.max(1);
        let mut buffers = vec![0u32; slots];
        unsafe {
            (gl.GenBuffers)(slots as GLsizei, buffers.as_mut_ptr());
        }
        Self {
            target,
            buffers,
            capacities: vec![0; slots],
            cursor: 0,
        }
    }

    pub fn current(&self) -> GLuint {
        self.buffers[self.cursor]
    }

    /// Advance to the next buffer slot, bind it, upload `bytes`, and return its GL handle.
    pub fn advance_and_upload(&mut self, gl: &Gl, bytes: &[u8], usage: GLenum) -> GLuint {
        self.cursor = (self.cursor + 1) % self.buffers.len();
        let buf = self.buffers[self.cursor];
        let cap = &mut self.capacities[self.cursor];
        unsafe {
            (gl.BindBuffer)(self.target, buf);
            if bytes.len() > *cap {
                (gl.BufferData)(
                    self.target,
                    bytes.len() as GLsizeiptr,
                    bytes.as_ptr() as *const c_void,
                    usage,
                );
                *cap = bytes.len();
            } else if !bytes.is_empty() {
                (gl.BufferSubData)(
                    self.target,
                    0,
                    bytes.len() as GLsizeiptr,
                    bytes.as_ptr() as *const c_void,
                );
            }
        }
        buf
    }

    pub fn destroy(self, gl: &Gl) {
        if !self.buffers.is_empty() {
            unsafe {
                (gl.DeleteBuffers)(self.buffers.len() as GLsizei, self.buffers.as_ptr());
            }
        }
    }
}

/// Upload newly rasterized rows from a pure-CPU [`crate::font::FontAtlas`] into a GL `RGBA8` texture.
#[cfg(feature = "font")]
pub fn upload_font_atlas_dirty(gl: &Gl, atlas: &mut crate::font::FontAtlas, atlas_tex: GLuint) {
    if let Some(dirty) = atlas.take_dirty_rows() {
        unsafe {
            (gl.BindTexture)(GL_TEXTURE_2D, atlas_tex);
            (gl.PixelStorei)(GL_UNPACK_ALIGNMENT, 1);
            (gl.TexSubImage2D)(
                GL_TEXTURE_2D,
                0,
                0,
                dirty.y as GLint,
                dirty.width as GLsizei,
                dirty.height as GLsizei,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                dirty.rgba.as_ptr() as *const c_void,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align16_and_shader_preamble_and_ppm_work() {
        assert_eq!(align16(448), 448);
        assert_eq!(align16(449), 464);
        assert_eq!(align16(1), 16);
        assert_eq!(
            shader_preamble(true, ShaderStage::Fragment, FragPrecision::Medium),
            "#version 300 es\nprecision mediump float;\n"
        );
        assert_eq!(
            shader_preamble(false, ShaderStage::Vertex, FragPrecision::Medium),
            "#version 330 core\n"
        );

        let path = std::env::temp_dir().join(format!("game_kit_ppm_{}.ppm", std::process::id()));
        // 2x1: bottom row has red then green.
        let rgba = [255u8, 0, 0, 255, 0, 255, 0, 255];
        write_rgba_to_ppm(&path, 2, 1, &rgba, true).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..9], b"P6\n2 1\n25");
        assert_eq!(&bytes[bytes.len() - 6..], &[255, 0, 0, 0, 255, 0]);
        let _ = std::fs::remove_file(&path);
    }
}
