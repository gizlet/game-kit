struct Params {
    tint: vec4<f32>,
    flags: vec4<f32>, // x = use_tex, y = origin_top_left (for blit)
};
@group(0) @binding(0) var<uniform> params: Params;
@group(1) @binding(0) var tex0: texture_2d<f32>;
@group(1) @binding(1) var smp0: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    var c = in.color * params.tint;
    if (params.flags.x > 0.5) {
        c = c * textureSample(tex0, smp0, in.uv);
    }
    if (!ff) {
        c = vec4<f32>(1.0 - c.r, 1.0 - c.g, 1.0 - c.b, c.a);
    }
    return c;
}

struct BlitOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    var out: BlitOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    let u = x * 0.5 + 0.5;
    let v = select(y * 0.5 + 0.5, 0.5 - y * 0.5, params.flags.y > 0.5);
    out.uv = vec2<f32>(u, v);
    return out;
}

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
    return textureSample(tex0, smp0, in.uv);
}
