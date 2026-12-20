use crate::{
    course::Course,
    mesh::{Mesh, Vertex},
    motion::Walker,
    scene,
};
use game_kit::gfx::*;

// Two reserved values in the fourth colour byte select the sky and HUD.
const VERT: &str = r#"
layout(location=0) in vec3 pos;
layout(location=1) in vec4 rgbKind;
layout(std140) uniform Camera { vec4 eye, rightAxis, upAxis, frontAxis, feet; };
out vec3 rgb;
out vec3 local;
flat out float kind;
void main() {
    float aspect = eye.w;
    kind = rgbKind.w * 255.0;
    rgb = rgbKind.xyz;
    local = vec3(0.0);
    if (kind < 0.5) {
        local = frontAxis.xyz + 0.56 * (pos.y * upAxis.xyz + pos.x * aspect * rightAxis.xyz);
        gl_Position = vec4(pos.xy, 0.99999, 1.0);
    } else if (kind < 1.5) {
        gl_Position = vec4(pos.x / aspect, pos.y, -0.999, 1.0);
    } else {
        vec3 rel = pos - eye.xyz;
        float d = dot(rel, frontAxis.xyz);
        gl_Position = vec4(dot(rel,rightAxis.xyz)/aspect/0.56, dot(rel,upAxis.xyz)/0.56,
                            1.001*d - 0.12, d);
        local = pos - feet.xyz;
        rgb = mix(rgb, vec3(0.77,0.90,0.96), smoothstep(10.0,65.0,d)*0.95);
    }
}
"#;
const FRAG: &str = r#"
in vec3 rgb;
in vec3 local;
flat in float kind;
out vec4 pixel;
void main() {
    vec3 color = rgb;
    if (kind < 0.5) {
        vec3 ray = normalize(local);
        vec3 haze = vec3(1.0,0.945,0.80);
        color = mix(haze, vec3(0.21,0.65,0.95), smoothstep(-0.08,0.35,ray.z));
        color = mix(color, vec3(0.38,0.76,0.88), smoothstep(0.03,0.6,-ray.z));
        float sun = dot(ray, normalize(vec3(1.0,0.49,0.109)));
        color = mix(color, vec3(1.0,0.995,0.83), 0.43*smoothstep(0.94,0.999,sun)+0.57*smoothstep(0.9978,0.9981,sun));
    } else if (kind > 1.5) {
        float shadow = (1.0 - smoothstep(0.03,0.32,dot(local.xy,local.xy))) *
                       (1.0 - smoothstep(0.04,1.95,abs(local.z)));
        color *= 1.0 - 0.42*shadow;
    }
    pixel = vec4(color,1.0);
}
"#;

pub struct Renderer {
    pipeline: PipelineId,
    fixed: BufferId,
    count: u32,
    moving: BufferId,
    mesh: Mesh,
}

impl Renderer {
    pub fn new(gpu: &mut GfxDevice, scenery: Mesh) -> Result<Self, String> {
        let prefix = if gpu.caps().is_gles {
            "#version 300 es\nprecision highp float;\n"
        } else {
            "#version 330 core\n"
        };
        let vs = format!("{prefix}{VERT}");
        let fs = format!("{prefix}{FRAG}");
        let shader = gpu.create_shader(&ShaderDesc {
            glsl330_vert: &vs,
            glsl330_frag: &fs,
            glsl300es_vert: &vs,
            glsl300es_frag: &fs,
            spirv_vert: &[],
            spirv_frag: &[],
            entry_vert: "main",
            entry_frag: "main",
            ubo_names_gl: [&["Camera"], &[], &[], &[]],
            sampler_names_gl: [&[]; 4],
            label: "skyway",
        })?;
        let pipeline = gpu.create_pipeline(&PipelineDesc {
            shader,
            vertex_buffers: &[VertexBufferLayout {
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
                        format: VertexFormat::UByte4Norm,
                    },
                ],
            }],
            // The flag and the pips paint over their backing at the same clip depth.
            depth: DepthState::LEQUAL_WRITE,
            has_depth_attachment: true,
            ..Default::default()
        })?;
        let fixed = gpu.create_buffer(&BufferDesc {
            kind: BufferKind::Vertex,
            usage: BufferUsage::Immutable,
            size: 0,
            data: Some(slice_as_bytes(&scenery.0)),
            label: "course",
        })?;
        let moving = gpu.create_buffer(&BufferDesc {
            kind: BufferKind::Vertex,
            usage: BufferUsage::Stream,
            size: 0,
            data: None,
            label: "courier",
        })?;
        Ok(Self {
            pipeline,
            fixed,
            count: scenery.0.len() as u32,
            moving,
            mesh: Mesh::default(),
        })
    }

    pub fn draw(
        &mut self,
        gpu: &mut GfxDevice,
        target: Option<RenderTargetId>,
        course: &Course,
        w: &Walker,
        time: f32,
        aspect: f32,
    ) {
        let (eye, right, up, front) = w.camera(course);
        let params = [eye, right, up, front, w.feet].map(|[x, y, z]| [x, y, z, aspect]);
        scene::moving(&mut self.mesh, course, w, eye, time, aspect);
        gpu.update_buffer(self.moving, slice_as_bytes(&self.mesh.0));
        let mut pass = gpu.begin_pass(target, PassAction::clear([0.4, 0.8, 1., 1.]));
        pass.set_pipeline(self.pipeline);
        pass.set_uniform(0, &params);
        for (buffer, count) in [
            (self.fixed, self.count),
            (self.moving, self.mesh.0.len() as u32),
        ] {
            pass.set_bindings(&Bindings {
                vertex_buffers: &[buffer],
                ..Default::default()
            });
            pass.draw(0, count, 1);
        }
    }

    pub fn triangles(&self) -> usize {
        (self.count as usize + self.mesh.0.len()) / 3
    }
}
