# game-kit

Minimal, pure-Rust platform host and offline asset-packing toolkit shared by Gizlet clean-room games (such as [`openbryo`](https://github.com/gizlet/openbryo) and [`opengt4`](https://github.com/gizlet/opengt4)).

`game-kit` is intentionally **not** a game engine or a rendering engine: it owns no scene graph, ECS, physics, VFS, shaders, or UI framework. Each game repository owns its own asset parsers, shaders, renderer, and gameplay loop, while pinning `game-kit` to a Git tag.

## Crates

| Crate | Dependencies | Modules |
| --- | --- | --- |
| `game-kit-pack` | Zero external deps (`std` only) | `etc2` (Khronos GLES 3.0 ETC2 RGB8 / RGBA8 EAC encoder/decoder + alpha-aware mipmap chain), `texpack` (O(1) `pread`-indexed ETC2 archive with customizable header magic/version), `dds` (DXT1/3/5 + uncompressed decoder + mip-skipping + RGB565/RGBA4444), `meshopt` (exact/smooth vertex welding, UV/seam/silhouette-preserving QEM half-edge decimation with optional bone-group seam protection, generic key re-batching), `binio` (bounds-checked little-endian reader/writer), `Aabb`, `normalize_asset_path` |
| `game-kit-host` | Optional per feature | `sdl` (raw C-ABI SDL2 bindings; links `SDL2` on macOS/Windows, `dlopen("libSDL2-2.0.so.0")` on Linux for zero-sysroot ARM64 cross-builds), `gl` (OpenGL 3.3 Core ∩ OpenGL ES 3.0 function table + optional `PolygonMode`/`TexStorage2D`/`InvalidateFramebuffer`, shader preamble/compile helpers, `OffscreenTarget` + PPM export, `RingVbo` with `PANFROST_RING_SLOTS = 4`), `input` (delegates to [`gizlet-device-input`](https://github.com/gizlet/device-input) for `GIZLET_INPUT_CONFIG`, `GIZLET_SWAP_AB`, dead zones, optional Linux `evdev`, and rumble/LED feedback), `font` (backend-agnostic pure-CPU `fontdue` CJK + Latin dynamic glyph atlas discovering `$GIZLET_FONT_DIR` first, with embedded 8×8 ASCII fallback), `audio` (non-blocking software PCM mixer, extensible `PcmSource` trait, WAV/Ogg Vorbis decoders, streaming MP3 playlists) |
| `game-kit` | Facade crate | Re-exports `pack` and `host` behind optional features |

## Using it

`game-kit` is not published on crates.io (`publish = false`). Pin a release tag:

```toml
[dependencies]
game-kit-pack = { git = "https://github.com/gizlet/game-kit", tag = "v0.1.0" }
game-kit-host = { git = "https://github.com/gizlet/game-kit", tag = "v0.1.0", default-features = false, features = ["sdl", "gl", "input"] }
```

On Gizlet OS (Linux AArch64), enable `game-kit-host/evdev` (alongside `input`) so handheld controls are read directly from `/dev/input` via `gizlet-device-input`.

## Relationship with `rayui` and `g31`

- **`gizlet/device-input`**: reused directly by `game-kit-host::input`; do not duplicate dead zones or A/B-swap logic.
- **`gizlet/rayui`**: a separate declarative UI stack built on `raylib`. Do not mix `rayui` and `game-kit-host::sdl` in the same window/GL context; both share `gizlet-device-input` and `$GIZLET_FONT_DIR`.
- **`gizlet/g31`**: a lower-level GPU driver implementing public graphics APIs. `game-kit` targets strictly public OpenGL ES 3.0 / OpenGL 3.3 Core today (and can add an optional Vulkan backend later without changing game parsers or asset packs).

## Building & Testing

```bash
# macOS (requires `brew install sdl2` for `game-kit-host` with `sdl` feature)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Linux AArch64 (Gizlet OS Runtime 1, zero Linux SDL2 sysroot required)
cargo zigbuild --target aarch64-unknown-linux-gnu.2.38 --release --workspace
```

On Windows, set `SDL2_LIB_DIR` to the directory containing `SDL2.lib` when building with the `sdl` feature.
