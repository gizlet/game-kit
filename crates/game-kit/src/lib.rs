//! Shared pure-Rust platform host and offline asset-packing toolkit for Gizlet games.
//!
//! Downstream repositories can depend on this facade crate or directly on
//! `game-kit-pack` (zero external dependencies) and `game-kit-host` with
//! granular Cargo features.

#[cfg(feature = "gfx")]
pub use game_kit_gfx as gfx;
#[cfg(feature = "host")]
pub use game_kit_host as host;
#[cfg(feature = "pack")]
pub use game_kit_pack as pack;
