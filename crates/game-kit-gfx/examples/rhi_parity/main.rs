//! Offscreen pixel-parity verifier for `game-kit-gfx` (OpenGL 3.3/GLES 3.0 vs Vulkan 1.3).
//!
//! Run with `--gl` or `--vk` (or both). Optionally pass `--dump <path.bin>` and `--compare <path.bin>`
//! to verify GL and Vulkan outputs match within tolerance across separate invocations.

#[rustfmt::skip]
mod parity_shaders;

use std::env;
use std::fs;
#[allow(unused_imports)]
use std::process;

use game_kit_gfx::*;

#[derive(Clone, Copy)]
#[repr(C)]
struct Params {
    tint: [f32; 4],
    flags: [f32; 4],
}
impl_gfx_pod!(Params);

#[derive(Clone, Copy)]
#[repr(C)]
struct Vertex {
    pos: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}
impl_gfx_pod!(Vertex);

const W: u32 = 64;
const H: u32 = 64;

fn px(buf: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * W + x) * 4) as usize;
    [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
}

fn assert_px_near(label: &str, got: [u8; 4], want: [u8; 4], tol: u8) {
    for c in 0..4 {
        let diff = got[c].abs_diff(want[c]);
        assert!(
            diff <= tol,
            "{label}: pixel mismatch at channel {c}: got {got:?}, want {want:?} (tol {tol})"
        );
    }
}

fn run_suite(gpu: &mut GfxDevice, tag: &str) -> Vec<u8> {
    let caps = gpu.caps().clone();
    println!(
        "[{tag}] backend={:?} is_gles={} origin_top_left={} etc2={} renderer=\"{}\" version=\"{}\"",
        caps.backend,
        caps.is_gles,
        caps.origin_top_left,
        caps.supports_etc2,
        caps.renderer_name,
        caps.version_name
    );

    let rt = gpu
        .create_render_target(&RenderTargetDesc {
            width: W,
            height: H,
            with_depth: true,
            sampler: SamplerDesc::nearest_clamp(),
            label: "rt_main",
        })
        .expect("create rt");
    let rt_blit = gpu
        .create_render_target(&RenderTargetDesc {
            width: W,
            height: H,
            with_depth: false,
            sampler: SamplerDesc::nearest_clamp(),
            label: "rt_blit",
        })
        .expect("create rt_blit");

    let sh_main = gpu
        .create_shader(&parity_shaders::MAIN)
        .expect("create main shader");
    let sh_blit = gpu
        .create_shader(&parity_shaders::BLIT)
        .expect("create blit shader");

    let layout = [VertexBufferLayout {
        stride: std::mem::size_of::<Vertex>() as u32,
        step: VertexStep::PerVertex,
        attrs: &[
            VertexAttr {
                location: 0,
                offset: 0,
                format: VertexFormat::Float3,
            },
            VertexAttr {
                location: 1,
                offset: 12,
                format: VertexFormat::Float2,
            },
            VertexAttr {
                location: 2,
                offset: 20,
                format: VertexFormat::Float4,
            },
        ],
    }];

    let pipe_opaque = gpu
        .create_pipeline(&PipelineDesc {
            shader: sh_main,
            vertex_buffers: &layout,
            cull: CullMode::Back,
            front_face: FrontFace::Ccw,
            depth: DepthState::LESS_WRITE,
            has_depth_attachment: true,
            label: "opaque",
            ..Default::default()
        })
        .expect("pipe opaque");
    let pipe_blend = gpu
        .create_pipeline(&PipelineDesc {
            shader: sh_main,
            vertex_buffers: &layout,
            cull: CullMode::None,
            depth: DepthState::DISABLED,
            blend: Some(BlendState::ALPHA),
            has_depth_attachment: true,
            label: "blend",
            ..Default::default()
        })
        .expect("pipe blend");
    let pipe_blit = gpu
        .create_pipeline(&PipelineDesc {
            shader: sh_blit,
            vertex_buffers: &[],
            cull: CullMode::None,
            depth: DepthState::DISABLED,
            has_depth_attachment: false,
            label: "blit",
            ..Default::default()
        })
        .expect("pipe blit");

    // 2x2 top-down RGBA texture: top-left=red, top-right=green, bottom-left=blue, bottom-right=yellow
    let tex_data: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, // row 0 (top)
        0, 0, 255, 255, 255, 255, 0, 255, // row 1 (bottom)
    ];
    let tex = gpu
        .create_texture(&TextureDesc {
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8,
            sampler: SamplerDesc::nearest_clamp(),
            mips: &[TextureMip {
                width: 2,
                height: 2,
                data: &tex_data,
            }],
            generate_mipmaps: false,
            label: "quad_tex",
        })
        .expect("create tex");

    let quad = |x0: f32, y0: f32, x1: f32, y1: f32, z: f32, c: [f32; 4]| -> [Vertex; 4] {
        [
            Vertex {
                pos: [x0, y1, z],
                uv: [0.0, 0.0],
                color: c,
            }, // top-left
            Vertex {
                pos: [x0, y0, z],
                uv: [0.0, 1.0],
                color: c,
            }, // bottom-left
            Vertex {
                pos: [x1, y0, z],
                uv: [1.0, 1.0],
                color: c,
            }, // bottom-right
            Vertex {
                pos: [x1, y1, z],
                uv: [1.0, 0.0],
                color: c,
            }, // top-right
        ]
    };

    // 0..4: top-left quadrant textured quad (CCW) at z=0.5
    // 4..8: top-right near green (z=0.2) + 8..12 far red (z=0.8) -> depth test keeps green
    // 12..16: bottom-left CW back-facing quad -> must be culled (shows clear blue)
    // 16..20: bottom-right alpha-blended 50% red over clear blue
    // 20..24: small center quad at z=0.9 drawn AFTER clear_depth -> overrides z=0.2
    let mut verts = Vec::new();
    verts.extend_from_slice(&quad(-0.9, 0.1, -0.1, 0.9, 0.5, [1.0; 4]));
    verts.extend_from_slice(&quad(0.1, 0.1, 0.9, 0.9, 0.2, [0.0, 1.0, 0.0, 1.0]));
    verts.extend_from_slice(&quad(0.1, 0.1, 0.9, 0.9, 0.8, [1.0, 0.0, 0.0, 1.0]));
    verts.extend_from_slice(&quad(-0.9, -0.9, -0.1, -0.1, 0.5, [1.0, 1.0, 0.0, 1.0]));
    verts.extend_from_slice(&quad(0.1, -0.9, 0.9, -0.1, 0.5, [1.0, 0.0, 0.0, 0.5]));
    verts.extend_from_slice(&quad(-0.2, -0.2, 0.2, 0.2, 0.9, [0.0, 1.0, 1.0, 1.0]));

    let mut indices: Vec<u16> = Vec::new();
    for q in 0..6u16 {
        let b = q * 4;
        if q == 3 {
            // CW winding so CullMode::Back drops it.
            indices.extend_from_slice(&[b, b + 2, b + 1, b, b + 3, b + 2]);
        } else {
            // CCW winding in Y-up NDC: TL -> BL -> BR, TL -> BR -> TR.
            indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
    }

    let vbo = gpu
        .create_buffer(&BufferDesc {
            kind: BufferKind::Vertex,
            usage: BufferUsage::Immutable,
            size: 0,
            data: Some(slice_as_bytes(&verts)),
            label: "vbo",
        })
        .expect("vbo");
    let ibo = gpu
        .create_buffer(&BufferDesc {
            kind: BufferKind::Index,
            usage: BufferUsage::Immutable,
            size: 0,
            data: Some(slice_as_bytes(&indices)),
            label: "ibo",
        })
        .expect("ibo");

    // Pass 1: render into offscreen RT with depth.
    {
        let mut pass = gpu.begin_pass(
            Some(rt),
            PassAction::clear([10.0 / 255.0, 20.0 / 255.0, 200.0 / 255.0, 1.0]),
        );
        pass.set_pipeline(pipe_opaque);
        pass.set_bindings(&Bindings {
            vertex_buffers: &[vbo],
            index_buffer: Some((ibo, IndexType::U16, 0)),
            textures: &[tex],
            ..Default::default()
        });
        // Textured quad (top-left)
        pass.set_uniform(
            0,
            &Params {
                tint: [1.0; 4],
                flags: [1.0, 0.0, 0.0, 0.0],
            },
        );
        pass.draw_indexed(0, 6, 1);

        // Depth test (top-right): near green (0.2), then far red (0.8)
        pass.set_uniform(
            0,
            &Params {
                tint: [1.0; 4],
                flags: [0.0; 4],
            },
        );
        pass.draw_indexed(6, 6, 1);
        pass.draw_indexed(12, 6, 1);

        // Back-face culled CW quad (bottom-left)
        pass.draw_indexed(18, 6, 1);

        // Clear depth mid-pass, then draw cyan at z=0.9 over the center (and overlapping z=0.2/0.5).
        pass.clear_depth(1.0);
        pass.draw_indexed(30, 6, 1);

        // Alpha-blended quad (bottom-right)
        pass.set_pipeline(pipe_blend);
        pass.set_bindings(&Bindings {
            vertex_buffers: &[vbo],
            index_buffer: Some((ibo, IndexType::U16, 0)),
            textures: &[tex],
            ..Default::default()
        });
        pass.set_uniform(
            0,
            &Params {
                tint: [1.0; 4],
                flags: [0.0; 4],
            },
        );
        pass.draw_indexed(24, 6, 1);
    }

    // Pass 2: blit `rt` into `rt_blit` using `origin_top_left`.
    let rt_tex = gpu.render_target_texture(rt);
    // A mid-frame submission hint must preserve the source render target for the blit.
    gpu.flush_hint();
    {
        let mut pass = gpu.begin_pass(Some(rt_blit), PassAction::clear([0.0, 0.0, 0.0, 1.0]));
        pass.set_pipeline(pipe_blit);
        pass.set_bindings(&Bindings {
            textures: &[rt_tex],
            ..Default::default()
        });
        pass.set_uniform(
            0,
            &Params {
                tint: [1.0; 4],
                flags: [0.0, if caps.origin_top_left { 1.0 } else { 0.0 }, 0.0, 0.0],
            },
        );
        pass.draw(0, 3, 1);
    }

    gpu.commit();

    let img = gpu.read_target_rgba(rt).expect("read rt");
    let blitted = gpu.read_target_rgba(rt_blit).expect("read rt_blit");

    // Verify key pixels (top-down coordinates, y=0 at top).
    assert_px_near("clear corner", px(&img, 1, 1), [10, 20, 200, 255], 2);
    // Textured quad occupies x in [3,28], y in [3,28]: TL=red, TR=green, BL=blue, BR=yellow
    assert_px_near("tex TL", px(&img, 10, 10), [255, 0, 0, 255], 2);
    assert_px_near("tex TR", px(&img, 22, 10), [0, 255, 0, 255], 2);
    assert_px_near("tex BL", px(&img, 10, 22), [0, 0, 255, 255], 2);
    assert_px_near("tex BR", px(&img, 22, 22), [255, 255, 0, 255], 2);
    // Depth test: top-right must stay near green (not far red)
    assert_px_near("depth TR", px(&img, 48, 16), [0, 255, 0, 255], 2);
    // Cull test: bottom-left must stay clear blue
    assert_px_near("cull BL", px(&img, 16, 48), [10, 20, 200, 255], 2);
    // Clear-depth mid-pass: center + overlap with z=0.2 quad at (37, 27) must be cyan
    assert_px_near(
        "clear_depth center",
        px(&img, 32, 32),
        [0, 255, 255, 255],
        2,
    );
    assert_px_near(
        "clear_depth overlap",
        px(&img, 36, 28),
        [0, 255, 255, 255],
        2,
    );
    // Blend test: 50% red (255,0,0,128) over (10,20,200,255) with SrcAlpha/OneMinusSrcAlpha -> ~(132, 10, 100, 191)
    assert_px_near("blend BR", px(&img, 48, 48), [132, 10, 100, 191], 4);

    // Blit orientation & equality check against source RT.
    assert_eq!(img.len(), blitted.len());
    for (i, (&a, &b)) in img.iter().zip(blitted.iter()).enumerate() {
        assert!(
            a.abs_diff(b) <= 2,
            "blit mismatch at byte {i}: src={a}, blit={b}"
        );
    }

    // Verify `BufferUsage::Dynamic` persists across multiple committed frames even when `Stream`
    // buffers churn the per-frame transient upload arena, and survives same-frame double updates.
    let green_q = quad(-0.8, -0.8, 0.8, 0.8, 0.5, [0.0, 1.0, 0.0, 1.0]);
    let red_q = quad(-0.8, -0.8, 0.8, 0.8, 0.5, [1.0, 0.0, 0.0, 1.0]);
    let magenta_q = quad(-0.8, -0.8, 0.8, 0.8, 0.5, [1.0, 0.0, 1.0, 1.0]);
    let dyn_vbo = gpu
        .create_buffer(&BufferDesc {
            kind: BufferKind::Vertex,
            usage: BufferUsage::Dynamic,
            size: 0,
            data: Some(slice_as_bytes(&green_q)),
            label: "dyn_vbo",
        })
        .expect("dyn_vbo");
    let stream_vbo = gpu
        .create_buffer(&BufferDesc {
            kind: BufferKind::Vertex,
            usage: BufferUsage::Stream,
            size: 0,
            data: None,
            label: "stream_vbo",
        })
        .expect("stream_vbo");
    let churn = vec![0xAAu8; 4096];
    let solid_params = Params {
        tint: [1.0; 4],
        flags: [0.0; 4],
    };
    for _ in 0..4 {
        gpu.update_buffer(stream_vbo, &churn);
        {
            let mut pass = gpu.begin_pass(Some(rt), PassAction::clear([0.0, 0.0, 0.0, 1.0]));
            pass.set_pipeline(pipe_opaque);
            pass.set_uniform(0, &solid_params);
            pass.set_bindings(&Bindings {
                vertex_buffers: &[dyn_vbo],
                index_buffer: Some((ibo, IndexType::U16, 0)),
                textures: &[tex],
                ..Default::default()
            });
            pass.draw_indexed(0, 6, 1);
        }
        gpu.commit();
    }
    let dyn_img1 = gpu.read_target_rgba(rt).expect("read dyn rt 1");
    assert_px_near(
        "dynamic persists green",
        px(&dyn_img1, 32, 32),
        [0, 255, 0, 255],
        2,
    );

    // Update twice within one frame, then churn 3 more frames untouched.
    gpu.update_buffer(dyn_vbo, slice_as_bytes(&red_q));
    gpu.update_buffer(dyn_vbo, slice_as_bytes(&magenta_q));
    for _ in 0..3 {
        gpu.update_buffer(stream_vbo, &churn);
        {
            let mut pass = gpu.begin_pass(Some(rt), PassAction::clear([0.0, 0.0, 0.0, 1.0]));
            pass.set_pipeline(pipe_opaque);
            pass.set_uniform(0, &solid_params);
            pass.set_bindings(&Bindings {
                vertex_buffers: &[dyn_vbo],
                index_buffer: Some((ibo, IndexType::U16, 0)),
                textures: &[tex],
                ..Default::default()
            });
            pass.draw_indexed(0, 6, 1);
        }
        gpu.commit();
    }
    let dyn_img2 = gpu.read_target_rgba(rt).expect("read dyn rt 2");
    assert_px_near(
        "dynamic double-update magenta",
        px(&dyn_img2, 32, 32),
        [255, 0, 255, 255],
        2,
    );
    gpu.destroy_buffer(dyn_vbo);
    gpu.destroy_buffer(stream_vbo);

    gpu.destroy_buffer(vbo);
    gpu.destroy_buffer(ibo);
    gpu.destroy_texture(tex);
    gpu.destroy_pipeline(pipe_opaque);
    gpu.destroy_pipeline(pipe_blend);
    gpu.destroy_pipeline(pipe_blit);
    gpu.destroy_shader(sh_main);
    gpu.destroy_shader(sh_blit);
    gpu.destroy_render_target(rt);
    gpu.destroy_render_target(rt_blit);
    println!("[{tag}] PARITY_OK");
    img
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let want_gl = args.iter().any(|a| a == "--gl") || args.is_empty();
    let want_vk = args.iter().any(|a| a == "--vk");
    let dump = args
        .windows(2)
        .find(|w| w[0] == "--dump")
        .map(|w| w[1].clone());
    let compare = args
        .windows(2)
        .find(|w| w[0] == "--compare")
        .map(|w| w[1].clone());

    #[allow(unused_mut)]
    let mut gl_img: Option<Vec<u8>> = None;
    #[allow(unused_mut)]
    let mut vk_img: Option<Vec<u8>> = None;

    if want_gl {
        #[cfg(all(feature = "gl", feature = "sdl"))]
        {
            let mut cfg = game_kit_host::sdl::WindowConfig::new("rhi-parity", W as i32, H as i32);
            cfg.hidden = true;
            cfg.high_dpi = false;
            let (_win, mut gpu) = GfxDevice::create_window_and_device(&cfg, BackendPreference::Gl)
                .expect("init GL device");
            gl_img = Some(run_suite(&mut gpu, "GL"));
        }
        #[cfg(not(all(feature = "gl", feature = "sdl")))]
        {
            eprintln!("--gl requested, but game-kit-gfx built without gl,sdl");
            process::exit(2);
        }
    }

    if want_vk {
        #[cfg(feature = "vk")]
        {
            let mut gpu = GfxDevice::new_vulkan_headless().expect("init headless Vulkan device");
            vk_img = Some(run_suite(&mut gpu, "VK"));
        }
        #[cfg(not(feature = "vk"))]
        {
            eprintln!("--vk requested, but game-kit-gfx built without vk");
            process::exit(2);
        }
    }

    if let (Some(g), Some(v)) = (&gl_img, &vk_img) {
        let mut max_diff = 0u8;
        for (&a, &b) in g.iter().zip(v.iter()) {
            max_diff = max_diff.max(a.abs_diff(b));
        }
        assert!(max_diff <= 2, "GL vs VK max pixel diff = {max_diff} > 2");
        println!("GL_VS_VK_MATCH max_diff={max_diff}");
    }

    if let Some(ref path) = dump {
        let bytes = vk_img
            .as_ref()
            .or(gl_img.as_ref())
            .expect("no image produced to dump");
        fs::write(path, bytes).expect("write dump");
    }
    if let Some(ref path) = compare {
        let other = fs::read(path).expect("read compare file");
        let cur = vk_img
            .as_ref()
            .or(gl_img.as_ref())
            .expect("no image produced to compare");
        assert_eq!(other.len(), cur.len());
        let mut max_diff = 0u8;
        for (&a, &b) in other.iter().zip(cur.iter()) {
            max_diff = max_diff.max(a.abs_diff(b));
        }
        assert!(max_diff <= 2, "compare max pixel diff = {max_diff} > 2");
        println!("COMPARE_MATCH max_diff={max_diff}");
    }
}
