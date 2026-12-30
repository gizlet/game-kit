//! Bridge between [`gizlet_device_input`] and the SDL2 window/controller layer.
//!
//! - On Linux with the `evdev` feature enabled (Gizlet OS handhelds), reads the
//!   handheld's `/dev/input` devices first via `gizlet_device_input` (preserving
//!   its mtime hotplug cache, quick-tap press latching, extras, rumble, and LEDs).
//! - When no `evdev` gamepad is present (macOS, Windows, or desktop Linux without
//!   `evdev`), snapshots connected SDL2 `GameController`s and the SDL2 keyboard
//!   state and runs them through `gizlet_device_input`'s mapping rules
//!   (`GIZLET_INPUT_CONFIG`, `GIZLET_SWAP_AB`, dead zones, reserved keys).

pub use gizlet_device_input as device_input;
pub use gizlet_device_input::{
    Button, Capabilities, Extras, Frame, Input, InputConfig, LedPosition, LedZone, Mapped, Pad,
    Raw, BUTTONS, GUIDE, KEYS, POSITIONS,
};

#[cfg(feature = "sdl")]
use crate::sdl::SdlWindow;

/// SDL2 USB-HID scancode corresponding to each index in [`KEYS`] (76 entries).
/// Order matches `gizlet_device_input::KEYS` verbatim; verified by unit test.
pub const KEY_INDEX_TO_SDL_SCANCODE: [usize; 76] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, // KeyA..KeyZ (0..26)
    39, 30, 31, 32, 33, 34, 35, 36, 37, 38, // Digit0..Digit9 (26..36)
    82, 81, 80, 79, // ArrowUp, ArrowDown, ArrowLeft, ArrowRight (36..40)
    40, 44, 41, 42, 43, // Enter, Space, Escape, Backspace, Tab (40..45)
    45, 46, 47, 48, 49, // Minus, Equal, BracketLeft, BracketRight, Backslash (45..50)
    51, 52, 53, 54, 55, 56, // Semicolon, Quote, Backquote, Comma, Period, Slash (50..56)
    225, 229, 224, 228, 226, 230, 227, 231, // ShiftL/R, CtrlL/R, AltL/R, MetaL/R (56..64)
    58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, // F1..F12 (64..76)
];

/// Convert an SDL2 USB-HID scancode into its bit index in [`Raw::keys`] / [`KEYS`].
pub fn sdl_scancode_to_key_index(scancode: usize) -> Option<usize> {
    match scancode {
        4..=29 => Some(scancode - 4),
        39 => Some(26),
        30..=38 => Some(27 + (scancode - 30)),
        82 => Some(36),
        81 => Some(37),
        80 => Some(38),
        79 => Some(39),
        40 => Some(40),
        44 => Some(41),
        41 => Some(42),
        42 => Some(43),
        43 => Some(44),
        45 => Some(45),
        46 => Some(46),
        47 => Some(47),
        48 => Some(48),
        49 => Some(49),
        51 => Some(50),
        52 => Some(51),
        53 => Some(52),
        54 => Some(53),
        55 => Some(54),
        56 => Some(55),
        225 => Some(56),
        229 => Some(57),
        224 => Some(58),
        228 => Some(59),
        226 => Some(60),
        230 => Some(61),
        227 => Some(62),
        231 => Some(63),
        58..=69 => Some(64 + (scancode - 58)),
        _ => None,
    }
}

/// Pack an SDL2 keyboard state slice (from `SDL_GetKeyboardState`) into a [`Raw::keys`] bitmask.
pub fn pack_sdl_keyboard_state(kb: &[u8]) -> u128 {
    let mut mask = 0u128;
    for (idx, &sc) in KEY_INDEX_TO_SDL_SCANCODE.iter().enumerate() {
        if kb.get(sc).copied().unwrap_or(0) != 0 {
            mask |= 1u128 << idx;
        }
    }
    mask
}

/// Stateful per-frame Gizlet input reader combining `gizlet-device-input` and SDL2.
pub struct InputHost {
    pub inner: Input,
    prev_mapped: [bool; BUTTONS],
}

impl Default for InputHost {
    fn default() -> Self {
        Self::new()
    }
}

impl InputHost {
    pub fn new() -> Self {
        Self::with_config(InputConfig::load())
    }

    pub fn with_config(config: InputConfig) -> Self {
        Self {
            inner: Input::new(config),
            prev_mapped: [false; BUTTONS],
        }
    }

    /// Read one frame of mapped Gizlet controls, merging Linux `evdev` (when enabled and
    /// a handheld gamepad is attached) with SDL2 gamepads and keyboard state.
    #[cfg(feature = "sdl")]
    pub fn read(&mut self, window: &SdlWindow, time_secs: f64) -> Frame {
        self.read_filtered(window, time_secs, |_| {})
    }

    /// Like [`InputHost::read`], letting `filter` clear bits of `Raw::keys` before mapping
    /// (for example while an in-game text box holds keyboard focus).
    #[cfg(feature = "sdl")]
    pub fn read_filtered(
        &mut self,
        window: &SdlWindow,
        time_secs: f64,
        filter: impl FnOnce(&mut u128),
    ) -> Frame {
        let mut frame = self.inner.read(time_secs);
        // Native controllers cover both Gizlet OS `evdev` pads and an active
        // `GIZLET_VIRTUAL_INPUT` virtual gamepad (which populates `controllers`).
        let has_native_pad = !frame.controllers.is_empty();

        if has_native_pad {
            frame.keyboard_is_gamepad = false;
        } else {
            let sdl_pads = window.read_pads();
            let mut raw = Raw::default();
            for sp in sdl_pads {
                let mut pad = Pad {
                    buttons: [false; 17],
                    axes: sp.axes,
                };
                pad.buttons[..15].copy_from_slice(&sp.buttons);
                raw.pads.push(pad);
                frame.controllers.push(sp.name);
            }
            frame.keyboard_is_gamepad = raw.pads.is_empty();
            if frame.keyboard_is_gamepad {
                raw.keys = pack_sdl_keyboard_state(window.keyboard_state());
                filter(&mut raw.keys);
            }
            frame.guide = raw.pads.iter().any(|p| p.buttons[GUIDE]);
            frame.mapped = self.inner.config.resolve(&raw);
            frame.keys = self.inner.config.resolve(&Raw {
                keys: raw.keys,
                pads: Vec::new(),
            });
            frame.pads = self.inner.config.resolve(&Raw {
                keys: 0,
                pads: raw.pads,
            });
            // Synthesize edge-triggered presses for SDL2 (which does not latch sub-frame taps).
            for i in 0..BUTTONS {
                if frame.mapped.buttons[i] && !self.prev_mapped[i] {
                    frame.presses[i] = true;
                }
            }
        }

        self.prev_mapped = frame.mapped.buttons;
        frame
    }

    pub fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    pub fn rumble(&mut self, strong: f32, weak: f32, duration_ms: u32) {
        self.inner.rumble(strong, weak, duration_ms);
    }

    pub fn stop_rumble(&mut self) {
        self.inner.stop_rumble();
    }

    pub fn set_led(&mut self, r: u8, g: u8, b: u8) {
        self.inner.set_led(r, g, b);
    }

    pub fn set_led_zone(&mut self, zone: usize, r: u8, g: u8, b: u8) {
        self.inner.set_led_zone(zone, r, g, b);
    }

    pub fn clear_leds(&mut self) {
        self.inner.clear_leds();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scancode_table_matches_device_input_keys_bijectively() {
        assert_eq!(KEY_INDEX_TO_SDL_SCANCODE.len(), KEYS.len());
        for (idx, &sc) in KEY_INDEX_TO_SDL_SCANCODE.iter().enumerate() {
            assert_eq!(
                sdl_scancode_to_key_index(sc),
                Some(idx),
                "mismatch at KEYS[{idx}] = {} (scancode {sc})",
                KEYS[idx]
            );
        }
        assert_eq!(
            sdl_scancode_to_key_index(4),
            gizlet_device_input::key_index("KeyA")
        );
        assert_eq!(
            sdl_scancode_to_key_index(26),
            gizlet_device_input::key_index("KeyW")
        );
        assert_eq!(
            sdl_scancode_to_key_index(44),
            gizlet_device_input::key_index("Space")
        );
        assert_eq!(
            sdl_scancode_to_key_index(40),
            gizlet_device_input::key_index("Enter")
        );
        assert_eq!(
            sdl_scancode_to_key_index(82),
            gizlet_device_input::key_index("ArrowUp")
        );
        assert_eq!(
            sdl_scancode_to_key_index(58),
            gizlet_device_input::key_index("F1")
        );
        assert_eq!(
            sdl_scancode_to_key_index(69),
            gizlet_device_input::key_index("F12")
        );
    }

    #[test]
    fn pack_keyboard_state_sets_expected_bits() {
        let mut kb = [0u8; 256];
        kb[44] = 1; // Space
        kb[82] = 1; // ArrowUp
        let mask = pack_sdl_keyboard_state(&kb);
        let cfg = InputConfig::default();
        let mapped = cfg.resolve(&Raw {
            keys: mask,
            pads: Vec::new(),
        });
        assert!(mapped.down(Button::A));
        assert!(mapped.down(Button::Up));
        assert!(!mapped.down(Button::B));
    }

    #[cfg(not(target_os = "emscripten"))]
    #[test]
    fn virtual_gamepad_populates_controllers_to_short_circuit_sdl2() {
        let path =
            std::env::temp_dir().join(format!("gizlet-gamekit-vpad-{}.bin", std::process::id()));
        let mut writer =
            gizlet_device_input::virtual_input::VirtualPadWriter::create(&path).unwrap();
        let mut host = InputHost {
            inner: Input::with_virtual_input(InputConfig::default(), Some(path.clone())),
            prev_mapped: [false; BUTTONS],
        };
        writer
            .publish(
                Button::A.bit() | Button::Right.bit(),
                0,
                [(0.5, -0.5), (0.0, 0.0)],
                [0.0; 2],
                0,
            )
            .unwrap();
        let frame = host.inner.read(0.0);
        assert!(!frame.controllers.is_empty());
        assert!(!frame.keyboard_is_gamepad);
        assert!(frame.mapped.down(Button::A));
        assert!(frame.mapped.down(Button::Right));
        let _ = std::fs::remove_file(&path);
    }
}
