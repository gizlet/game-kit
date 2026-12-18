//! Offline WGSL → `(SPIR-V, GLSL 330 core, GLSL 300 es)` compiler for `game-kit-gfx`.
//!
//! `game-kit-gfx` intentionally does **not** depend on `naga` so game binaries stay small and fast
//! to compile with zero runtime shader-translation cost. Run `game-kit-shader` offline (or from a
//! developer `xtask`) to regenerate self-contained Rust modules defining `ShaderDesc<'static>`.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use naga::back::{glsl, spv};
use naga::front::wgsl;
use naga::proc::BoundsCheckPolicies;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Module, ShaderStage};

const MAX_UBOS: usize = 4;
const MAX_TEXTURES: usize = 4;

#[derive(Clone, Debug)]
pub struct CompileOptions {
    pub entry_vert: String,
    pub entry_frag: String,
    /// Lower GLSL ES 3.0 fragment default precision from `highp` to `mediump` (FP16-friendly on
    /// Mali-G31). Vertex shaders remain `highp`.
    pub es_frag_mediump: bool,
    pub label: String,
    /// Rust path to the `game-kit-gfx` crate in emitted `.rs` files (default `game_kit_gfx`).
    pub crate_path: String,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            entry_vert: "vs_main".to_string(),
            entry_frag: "fs_main".to_string(),
            es_frag_mediump: true,
            label: String::new(),
            crate_path: "game_kit_gfx".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompiledShader {
    pub glsl330_vert: String,
    pub glsl330_frag: String,
    pub glsl300es_vert: String,
    pub glsl300es_frag: String,
    pub spirv_vert: Vec<u8>,
    pub spirv_frag: Vec<u8>,
    pub entry_vert: String,
    pub entry_frag: String,
    pub ubo_names_gl: [Vec<String>; MAX_UBOS],
    pub sampler_names_gl: [Vec<String>; MAX_TEXTURES],
    pub label: String,
}

/// Compile a WGSL source string containing both vertex and fragment entry points into all three
/// `game-kit-gfx` backend targets plus GL reflection bindings.
pub fn compile_wgsl(source: &str, opts: &CompileOptions) -> Result<CompiledShader, String> {
    let module = wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;

    // Validate binding conventions (@group(0) @binding(0..4) UBOs, @group(1) @binding(0..8) tex/samp).
    validate_bindings(&module)?;

    // SPIR-V (Vulkan 1.0+ / 1.3): flip Y from WGSL Y-up to Vulkan Y-down; keep Z in [0, 1].
    let spv_opts = spv::Options {
        lang_version: (1, 0),
        flags: spv::WriterFlags::ADJUST_COORDINATE_SPACE
            | spv::WriterFlags::LABEL_VARYINGS
            | spv::WriterFlags::CLAMP_FRAG_DEPTH,
        ..spv::Options::default()
    };
    let spv_vert_words = spv::write_vec(
        &module,
        &info,
        &spv_opts,
        Some(&spv::PipelineOptions {
            shader_stage: ShaderStage::Vertex,
            entry_point: opts.entry_vert.clone(),
        }),
    )
    .map_err(|e| format!("SPIR-V vertex emit failed: {e:?}"))?;
    let spv_frag_words = spv::write_vec(
        &module,
        &info,
        &spv_opts,
        Some(&spv::PipelineOptions {
            shader_stage: ShaderStage::Fragment,
            entry_point: opts.entry_frag.clone(),
        }),
    )
    .map_err(|e| format!("SPIR-V fragment emit failed: {e:?}"))?;

    let mut ubo_sets: [BTreeSet<String>; MAX_UBOS] = std::array::from_fn(|_| BTreeSet::new());
    let mut samp_sets: [BTreeSet<String>; MAX_TEXTURES] = std::array::from_fn(|_| BTreeSet::new());

    let (glsl330_vert, r330_v) = emit_glsl(
        &module,
        &info,
        glsl::Version::Desktop(330),
        ShaderStage::Vertex,
        &opts.entry_vert,
        false,
    )?;
    let (glsl330_frag, r330_f) = emit_glsl(
        &module,
        &info,
        glsl::Version::Desktop(330),
        ShaderStage::Fragment,
        &opts.entry_frag,
        false,
    )?;
    let (glsl300es_vert, r300_v) = emit_glsl(
        &module,
        &info,
        glsl::Version::new_gles(300),
        ShaderStage::Vertex,
        &opts.entry_vert,
        false,
    )?;
    let (glsl300es_frag, r300_f) = emit_glsl(
        &module,
        &info,
        glsl::Version::new_gles(300),
        ShaderStage::Fragment,
        &opts.entry_frag,
        opts.es_frag_mediump,
    )?;

    for r in [&r330_v, &r330_f, &r300_v, &r300_f] {
        collect_reflection(&module, r, &mut ubo_sets, &mut samp_sets)?;
    }

    Ok(CompiledShader {
        glsl330_vert,
        glsl330_frag,
        glsl300es_vert,
        glsl300es_frag,
        spirv_vert: words_to_le_bytes(&spv_vert_words),
        spirv_frag: words_to_le_bytes(&spv_frag_words),
        entry_vert: opts.entry_vert.clone(),
        entry_frag: opts.entry_frag.clone(),
        ubo_names_gl: ubo_sets.map(|s| s.into_iter().collect()),
        sampler_names_gl: samp_sets.map(|s| s.into_iter().collect()),
        label: opts.label.clone(),
    })
}

/// Emit a Rust `pub const <const_name>: <crate_path>::ShaderDesc<'static> = ...;` snippet
/// (plus private helper slices for GLSL and SPIR-V bytes).
pub fn emit_rust_const(compiled: &CompiledShader, const_name: &str, crate_path: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "const {const_name}_GLSL330_VERT: &str = {};",
        rust_raw_str(&compiled.glsl330_vert)
    );
    let _ = writeln!(
        out,
        "const {const_name}_GLSL330_FRAG: &str = {};",
        rust_raw_str(&compiled.glsl330_frag)
    );
    let _ = writeln!(
        out,
        "const {const_name}_GLSL300ES_VERT: &str = {};",
        rust_raw_str(&compiled.glsl300es_vert)
    );
    let _ = writeln!(
        out,
        "const {const_name}_GLSL300ES_FRAG: &str = {};",
        rust_raw_str(&compiled.glsl300es_frag)
    );
    write_byte_slice(
        &mut out,
        &format!("{const_name}_SPV_VERT"),
        &compiled.spirv_vert,
    );
    write_byte_slice(
        &mut out,
        &format!("{const_name}_SPV_FRAG"),
        &compiled.spirv_frag,
    );
    let _ = writeln!(
        out,
        "pub const {const_name}: {crate_path}::ShaderDesc<'static> = {crate_path}::ShaderDesc {{"
    );
    let _ = writeln!(out, "    glsl330_vert: {const_name}_GLSL330_VERT,");
    let _ = writeln!(out, "    glsl330_frag: {const_name}_GLSL330_FRAG,");
    let _ = writeln!(out, "    glsl300es_vert: {const_name}_GLSL300ES_VERT,");
    let _ = writeln!(out, "    glsl300es_frag: {const_name}_GLSL300ES_FRAG,");
    let _ = writeln!(out, "    spirv_vert: {const_name}_SPV_VERT,");
    let _ = writeln!(out, "    spirv_frag: {const_name}_SPV_FRAG,");
    let _ = writeln!(out, "    entry_vert: {:?},", compiled.entry_vert);
    let _ = writeln!(out, "    entry_frag: {:?},", compiled.entry_frag);
    write_name_table(&mut out, "ubo_names_gl", &compiled.ubo_names_gl);
    write_name_table(&mut out, "sampler_names_gl", &compiled.sampler_names_gl);
    let label = if compiled.label.is_empty() {
        const_name
    } else {
        &compiled.label
    };
    let _ = writeln!(out, "    label: {label:?},");
    let _ = writeln!(out, "}};");
    out
}

fn emit_glsl(
    module: &Module,
    info: &naga::valid::ModuleInfo,
    version: glsl::Version,
    stage: ShaderStage,
    entry_point: &str,
    frag_mediump_es: bool,
) -> Result<(String, glsl::ReflectionInfo), String> {
    let opts = glsl::Options {
        version,
        writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
        ..glsl::Options::default()
    };
    let pipe = glsl::PipelineOptions {
        shader_stage: stage,
        entry_point: entry_point.to_string(),
        multiview: None,
    };
    let mut text = String::new();
    let mut writer = glsl::Writer::new(
        &mut text,
        module,
        info,
        &opts,
        &pipe,
        BoundsCheckPolicies::default(),
    )
    .map_err(|e| format!("GLSL({version:?}, {entry_point}) init failed: {e:?}"))?;
    let refl = writer
        .write()
        .map_err(|e| format!("GLSL({version:?}, {entry_point}) write failed: {e:?}"))?;

    if stage == ShaderStage::Vertex {
        // naga's GLSL ADJUST_COORDINATE_SPACE both flips Y and maps Z [0,1] -> [-1,1].
        // Keep Y-up on GL so both default framebuffer and CCW winding match SPIR-V (which flips Y
        // for Vulkan Y-down); only remap Z from [0,1] to [-1,1].
        const NAGA_YZ: &str =
            "gl_Position.yz = vec2(-gl_Position.y, gl_Position.z * 2.0 - gl_Position.w);";
        const Z_ONLY: &str = "gl_Position.z = gl_Position.z * 2.0 - gl_Position.w;";
        if text.contains(NAGA_YZ) {
            text = text.replace(NAGA_YZ, Z_ONLY);
        } else if text.contains("gl_Position") {
            return Err(format!(
                "GLSL({version:?}, {entry_point}): expected naga ADJUST_COORDINATE_SPACE line not found"
            ));
        }
    }
    if frag_mediump_es && stage == ShaderStage::Fragment && version.is_es() {
        text = text.replace(
            "precision highp float;\nprecision highp int;\n",
            "precision mediump float;\nprecision mediump int;\n",
        );
    }
    Ok((text, refl))
}

fn validate_bindings(module: &Module) -> Result<(), String> {
    for (_, var) in module.global_variables.iter() {
        let Some(rb) = &var.binding else {
            continue;
        };
        let name = var.name.as_deref().unwrap_or("<unnamed>");
        match rb.group {
            0 => {
                if (rb.binding as usize) >= MAX_UBOS {
                    return Err(format!(
                        "uniform `{name}` uses @group(0) @binding({}), max is {}",
                        rb.binding,
                        MAX_UBOS - 1
                    ));
                }
            }
            1 => {
                if (rb.binding as usize) >= MAX_TEXTURES * 2 {
                    return Err(format!(
                        "resource `{name}` uses @group(1) @binding({}), max is {}",
                        rb.binding,
                        MAX_TEXTURES * 2 - 1
                    ));
                }
            }
            other => {
                return Err(format!(
                    "resource `{name}` uses unsupported @group({other}); only 0 (UBOs) and 1 (textures/samplers) are supported"
                ));
            }
        }
    }
    Ok(())
}

fn collect_reflection(
    module: &Module,
    refl: &glsl::ReflectionInfo,
    ubos: &mut [BTreeSet<String>; MAX_UBOS],
    samplers: &mut [BTreeSet<String>; MAX_TEXTURES],
) -> Result<(), String> {
    for (&handle, gl_name) in &refl.uniforms {
        let var = &module.global_variables[handle];
        let Some(rb) = &var.binding else {
            continue;
        };
        if rb.group == 0 && (rb.binding as usize) < MAX_UBOS {
            ubos[rb.binding as usize].insert(gl_name.clone());
        }
    }
    for (gl_name, tm) in &refl.texture_mapping {
        let var = &module.global_variables[tm.texture];
        let Some(rb) = &var.binding else {
            continue;
        };
        if rb.group == 1 && (rb.binding & 1) == 0 && ((rb.binding / 2) as usize) < MAX_TEXTURES {
            samplers[(rb.binding / 2) as usize].insert(gl_name.clone());
        } else {
            return Err(format!(
                "texture `{}` must be bound at @group(1) @binding(2 * slot) with slot in 0..{MAX_TEXTURES}",
                var.name.as_deref().unwrap_or("<unnamed>")
            ));
        }
    }
    Ok(())
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn rust_raw_str(s: &str) -> String {
    let mut hashes = String::from("#");
    while s.contains(&format!("\"{hashes}")) {
        hashes.push('#');
    }
    format!("r{hashes}\"{s}\"{hashes}")
}

fn write_byte_slice(out: &mut String, name: &str, bytes: &[u8]) {
    let _ = writeln!(out, "const {name}: &[u8] = &[");
    for chunk in bytes.chunks(16) {
        out.push_str("    ");
        for b in chunk {
            let _ = write!(out, "0x{b:02x}, ");
        }
        out.push('\n');
    }
    let _ = writeln!(out, "];");
}

fn write_name_table<const N: usize>(out: &mut String, field: &str, table: &[Vec<String>; N]) {
    let _ = writeln!(out, "    {field}: [");
    for slot in table {
        if slot.is_empty() {
            let _ = writeln!(out, "        &[],");
        } else {
            let joined: Vec<String> = slot.iter().map(|s| format!("{s:?}")).collect();
            let _ = writeln!(out, "        &[{}],", joined.join(", "));
        }
    }
    let _ = writeln!(out, "    ],");
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_WGSL: &str = r#"
struct Frame {
    mvp: mat4x4<f32>,
    tint: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var albedo_smp: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
};
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.pos = frame.mvp * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(albedo_tex, albedo_smp, in.uv) * frame.tint;
}
"#;

    #[test]
    fn compiles_wgsl_to_all_three_targets() {
        let compiled = compile_wgsl(SAMPLE_WGSL, &CompileOptions::default()).unwrap();
        assert!(compiled.glsl330_vert.starts_with("#version 330 core"));
        assert!(compiled.glsl300es_vert.starts_with("#version 300 es"));
        assert!(compiled.glsl300es_frag.contains("precision mediump float;"));
        assert!(compiled
            .glsl330_vert
            .contains("gl_Position.z = gl_Position.z * 2.0 - gl_Position.w;"));
        assert!(!compiled.glsl330_vert.contains("-gl_Position.y"));
        assert!(compiled.spirv_vert.len() > 64 && (compiled.spirv_vert.len() & 3) == 0);
        assert!(compiled.spirv_frag.len() > 64 && (compiled.spirv_frag.len() & 3) == 0);
        assert!(!compiled.ubo_names_gl[0].is_empty());
        assert!(!compiled.sampler_names_gl[0].is_empty());
        // Deterministic SPIR-V magic (0x07230203 little-endian)
        assert_eq!(&compiled.spirv_vert[0..4], &[0x03, 0x02, 0x23, 0x07]);
    }
}
