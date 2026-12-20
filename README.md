# game-kit

Minimal, pure-Rust platform host and offline asset-packing toolkit shared by Gizlet clean-room games (such as [`openbryo`](https://github.com/gizlet/openbryo) and [`opengt4`](https://github.com/gizlet/opengt4)).

`game-kit` is intentionally **not** a game engine or a rendering engine: it owns no scene graph, ECS, physics, VFS, shaders, or UI framework. Each game repository owns its own asset parsers, shaders, renderer, and gameplay loop, while pinning `game-kit` to a Git tag.

## Crates

| Crate | Dependencies | Modules |
| --- | --- | --- |
| `game-kit-pack` | Zero external deps by default (`std` only); optional `json`, `gzla` | `etc2` (Khronos GLES 3.0 ETC2 RGB8 / RGBA8 EAC encoder/decoder + alpha-aware mipmap chain), `texpack` (O(1) `pread`-indexed ETC2 archive with customizable header magic/version), `dds` (DXT1/3/5 + uncompressed decoder + mip-skipping + RGB565/RGBA4444), `meshopt` (exact/smooth vertex welding, UV/seam/silhouette-preserving QEM half-edge decimation with optional bone-group seam protection, generic key re-batching), `binio` (bounds-checked little-endian reader/writer), `Aabb`, `normalize_asset_path`; optional `json` (RFC 8259 [`serde_json`] helpers without proc-macros) and `gzla` (Gizlet OS Schema 4 `.gzla` split-asset pack writer, verifier, and extractor backed by `sha2`, `crc32fast`, `flate2`, and `serde_json`) |
| `game-kit-host` | Optional per feature | `sdl` (raw C-ABI SDL2 bindings with optional Vulkan surface helpers; links `SDL2` on macOS/Windows, `dlopen("libSDL2-2.0.so.0")` on Linux for zero-sysroot ARM64 cross-builds), `gl` (OpenGL 3.3 Core ∩ OpenGL ES 3.0 function table + optional `PolygonMode`/`TexStorage2D`/`InvalidateFramebuffer`, shader preamble/compile helpers, `OffscreenTarget` + PPM export, `RingVbo` with `PANFROST_RING_SLOTS = 4`), `input` (delegates to [`gizlet-device-input`](https://github.com/gizlet/device-input) for `GIZLET_INPUT_CONFIG`, `GIZLET_SWAP_AB`, dead zones, optional Linux `evdev`, and rumble/LED feedback), `font` (backend-agnostic pure-CPU lazy `ab_glyph` CJK + Latin dynamic glyph atlas discovering `$GIZLET_FONT_DIR` first, with zero-copy table parsing and embedded 8×8 ASCII fallback), `audio` (non-blocking software PCM mixer, extensible `PcmSource` trait, WAV/Ogg Vorbis decoders, streaming MP3 playlists) |
| `game-kit-gfx` | Optional `gl` (via `game-kit-host`) / `vk` (via `ash`, `loaded`) | Minimal ~20-method `sokol_gfx`-style safe Rust RHI (`GfxDevice`, `Pass`, generational `u32` handles, zero runtime `naga`, zero per-draw heap allocation). Backends: OpenGL 3.3 Core / GLES 3.0 (state shadowing, 4-ring transient UBOs, `glInvalidateFramebuffer` on `StoreOp::DontCare`) and Vulkan 1.3 (dynamic rendering + synchronization2, dynamically loaded `libvulkan`, persistently mapped per-frame UBO & upload arenas, headless offscreen + SDL2 swapchain). |
| `game-kit-shader` | Offline CLI (`naga`) | Compiles single-source `.wgsl` shaders offline into self-contained Rust `ShaderDesc<'static>` bundles containing SPIR-V (Vulkan 1.0+/1.3), GLSL 330 core, GLSL 300 es (default `mediump` fragment precision), and GL UBO/sampler binding tables. Never linked into game binaries. |
| `game-kit` | Facade crate | Re-exports `pack`, `host`, and `gfx` behind optional features |

## Using it

`game-kit` is not published on crates.io (`publish = false`). Pin a release tag:

```toml
[dependencies]
game-kit-pack = { git = "https://github.com/gizlet/game-kit", tag = "v0.2.0" }
game-kit-host = { git = "https://github.com/gizlet/game-kit", tag = "v0.2.0", default-features = false, features = ["sdl", "gl", "input"] }
game-kit-gfx = { git = "https://github.com/gizlet/game-kit", tag = "v0.2.0", default-features = false, features = ["gl", "vk", "sdl"] }
```

On Gizlet OS (Linux AArch64), enable `game-kit-host/evdev` (alongside `input`) so handheld controls are read directly from `/dev/input` via `gizlet-device-input`.

## Skyway third-person example

[Skyway](crates/game-kit/examples/skyway/main.rs) is a small original obstacle course. It uses the host for input and two draw calls for the static scenery and moving geometry on GL 3.3 or GLES 3.0. All scene, camera and collision code lives in the example.

```bash
cargo run --locked --release -p game-kit --features gfx-gl --example skyway
cargo test --locked -p game-kit --features gfx-gl --example skyway
```

Move with WASD or the left stick, hold Shift or R1 to run, and press Space or A to jump. Drag the mouse, use the arrow keys or move the right stick to orbit the camera. Land on the three gold markers in order. Falling returns you to the last green marker. Press R or Y to restart and Esc or Start + Select to quit. For Gizlet OS builds, enable `gfx-gl,game-kit-host/evdev`.

Pass `-- --capture <new-directory>` to the run command for an eight-second scripted playthrough (240 PPM frames at 960 × 600, about 396 MiB). This requires a display with a GL context. The replay feeds the same movement and jump controller as interactive play.

Pass `-- --level <path>` to try your own blockout. Save the copied actor text as UTF-8. The [small parser](crates/game-kit/examples/skyway/course.rs) reads a subset of UE4 clipboard text for unattached `StaticMeshActor` cubes using `/Engine/BasicShapes/Cube.Cube`. It handles translation in centimetres, scale, and upright quarter turns around Z. The first cube's top centre is the spawn. Additional cubes with `ActorLabel` starting with `Gate` mark checkpoints in file order. See the [handwritten course](crates/game-kit/examples/skyway/islands.t3d). This example generates its own meshes and colours. It does not load cooked packages, materials, arbitrary meshes or Blueprints.

## Relationship with `rayui` and `g31`

- **`gizlet/device-input`**: reused directly by `game-kit-host::input`; do not duplicate dead zones or A/B-swap logic.
- **`gizlet/rayui`**: a separate declarative UI stack built on `raylib`. Do not mix `rayui` and `game-kit-host::sdl` in the same window/GL context; both share `gizlet-device-input` and `$GIZLET_FONT_DIR`.
- **`gizlet/g31`**: a lower-level GPU driver implementing public graphics APIs. `game-kit-gfx` targets strictly public OpenGL ES 3.0 / OpenGL 3.3 Core and Vulkan 1.3 (dynamic rendering + synchronization2) so games switch backends via `BackendPreference` (or `GAME_KIT_GFX_BACKEND=vk|gl`) without changing rendering code.

## Building & Testing

```bash
# macOS (requires `brew install sdl2` for `game-kit-host` with `sdl` feature)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Linux AArch64 (Gizlet OS Runtime 1, zero Linux SDL2 sysroot required)
cargo zigbuild --target aarch64-unknown-linux-gnu.2.38 --release --workspace
```

On Windows, set `SDL2_LIB_DIR` to the directory containing `SDL2.lib` when building with the `sdl` feature.
