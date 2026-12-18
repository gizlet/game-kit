//! Minimal cross-platform runtime host for Gizlet games.
//!
//! Each subsystem is gated by a Cargo feature (all enabled by default except
//! `evdev`, which opt-in enables direct Linux `/dev/input` reading via
//! `gizlet-device-input`):
//!
//! - [`sdl`]: raw C-ABI SDL2 window, GL context, event loop, and audio queue
//!   (`dlopen("libSDL2-2.0.so.0")` on Linux for zero-sysroot ARM64 cross-builds).
//! - [`gl`]: common OpenGL 3.3 Core / OpenGL ES 3.0 function table plus
//!   shader preamble/compile, `OffscreenTarget` (with PPM export), and `RingVbo`.
//! - [`input`]: bridge to `gizlet-device-input` (`GIZLET_INPUT_CONFIG`,
//!   `GIZLET_SWAP_AB`, dead zones, optional Linux `evdev` and feedback).
//! - [`font`]: backend-agnostic pure-CPU lazy `ab_glyph` CJK + Latin dynamic glyph
//!   atlas (discovering `$GIZLET_FONT_DIR` first) with embedded 8×8 fallback.
//! - [`audio`]: pure-Rust software PCM mixer with extensible [`audio::PcmSource`],
//!   WAV/Ogg Vorbis decoders, and streaming MP3 playlists.

#[cfg(feature = "audio-wav")]
pub mod audio;
#[cfg(feature = "font")]
pub mod font;
#[cfg(feature = "gl")]
pub mod gl;
#[cfg(feature = "input")]
pub mod input;
#[cfg(feature = "sdl")]
pub mod sdl;
