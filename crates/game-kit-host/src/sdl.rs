//! Minimal raw C-ABI SDL2 bindings with zero-sysroot Linux cross-compilation.
//!
//! - macOS / Windows: linked against `SDL2` via `build.rs`.
//! - Linux / other Unix: loaded dynamically from `libSDL2-2.0.so.0` (falling back
//!   to `libSDL2.so`) via `dlopen`/`dlsym` at runtime.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};

pub const SDL_INIT_AUDIO: u32 = 0x0000_0010;
pub const SDL_INIT_VIDEO: u32 = 0x0000_0020;
pub const SDL_INIT_GAMECONTROLLER: u32 = 0x0000_2000;

pub const AUDIO_S16LSB: u16 = 0x8010;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SdlAudioSpec {
    pub freq: c_int,
    pub format: u16,
    pub channels: u8,
    pub silence: u8,
    pub samples: u16,
    pub padding: u16,
    pub size: u32,
    pub callback: *const c_void,
    pub userdata: *mut c_void,
}

impl Default for SdlAudioSpec {
    fn default() -> Self {
        Self {
            freq: 44_100,
            format: AUDIO_S16LSB,
            channels: 2,
            silence: 0,
            samples: 2048,
            padding: 0,
            size: 0,
            callback: std::ptr::null(),
            userdata: std::ptr::null_mut(),
        }
    }
}

pub const SDL_WINDOWPOS_CENTERED: c_int = 0x2FFF_0000u32 as c_int;
pub const SDL_WINDOW_FULLSCREEN: u32 = 0x0000_0001;
pub const SDL_WINDOW_OPENGL: u32 = 0x0000_0002;
pub const SDL_WINDOW_SHOWN: u32 = 0x0000_0004;
pub const SDL_WINDOW_HIDDEN: u32 = 0x0000_0008;
pub const SDL_WINDOW_BORDERLESS: u32 = 0x0000_0010;
pub const SDL_WINDOW_RESIZABLE: u32 = 0x0000_0020;
pub const SDL_WINDOW_FULLSCREEN_DESKTOP: u32 = SDL_WINDOW_FULLSCREEN | 0x0000_1000;
pub const SDL_WINDOW_ALLOW_HIGHDPI: u32 = 0x0000_2000;
pub const SDL_WINDOW_VULKAN: u32 = 0x1000_0000;

pub const SDL_GL_RED_SIZE: c_int = 0;
pub const SDL_GL_GREEN_SIZE: c_int = 1;
pub const SDL_GL_BLUE_SIZE: c_int = 2;
pub const SDL_GL_ALPHA_SIZE: c_int = 3;
pub const SDL_GL_DOUBLEBUFFER: c_int = 5;
pub const SDL_GL_DEPTH_SIZE: c_int = 6;
pub const SDL_GL_STENCIL_SIZE: c_int = 7;
pub const SDL_GL_CONTEXT_MAJOR_VERSION: c_int = 17;
pub const SDL_GL_CONTEXT_MINOR_VERSION: c_int = 18;
pub const SDL_GL_CONTEXT_FLAGS: c_int = 20;
pub const SDL_GL_CONTEXT_PROFILE_MASK: c_int = 21;

pub const SDL_GL_CONTEXT_PROFILE_CORE: c_int = 0x0001;
pub const SDL_GL_CONTEXT_PROFILE_ES: c_int = 0x0004;
pub const SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG: c_int = 0x0002;

pub const SDL_QUIT: u32 = 0x0100;
pub const SDL_WINDOWEVENT: u32 = 0x0200;
pub const SDL_KEYDOWN: u32 = 0x0300;
pub const SDL_KEYUP: u32 = 0x0301;
pub const SDL_MOUSEMOTION: u32 = 0x0400;
pub const SDL_MOUSEBUTTONDOWN: u32 = 0x0401;
pub const SDL_MOUSEBUTTONUP: u32 = 0x0402;
pub const SDL_MOUSEWHEEL: u32 = 0x0403;
pub const SDL_CONTROLLERBUTTONDOWN: u32 = 0x0651;
pub const SDL_CONTROLLERBUTTONUP: u32 = 0x0652;
pub const SDL_CONTROLLERDEVICEADDED: u32 = 0x0653;
pub const SDL_CONTROLLERDEVICEREMOVED: u32 = 0x0654;

pub const SDL_WINDOWEVENT_RESIZED: u8 = 5;
pub const SDL_WINDOWEVENT_SIZE_CHANGED: u8 = 6;

// Complete standard SDL2 USB-HID scancodes.
pub const SCANCODE_A: usize = 4;
pub const SCANCODE_B: usize = 5;
pub const SCANCODE_C: usize = 6;
pub const SCANCODE_D: usize = 7;
pub const SCANCODE_E: usize = 8;
pub const SCANCODE_F: usize = 9;
pub const SCANCODE_G: usize = 10;
pub const SCANCODE_H: usize = 11;
pub const SCANCODE_I: usize = 12;
pub const SCANCODE_J: usize = 13;
pub const SCANCODE_K: usize = 14;
pub const SCANCODE_L: usize = 15;
pub const SCANCODE_M: usize = 16;
pub const SCANCODE_N: usize = 17;
pub const SCANCODE_O: usize = 18;
pub const SCANCODE_P: usize = 19;
pub const SCANCODE_Q: usize = 20;
pub const SCANCODE_R: usize = 21;
pub const SCANCODE_S: usize = 22;
pub const SCANCODE_T: usize = 23;
pub const SCANCODE_U: usize = 24;
pub const SCANCODE_V: usize = 25;
pub const SCANCODE_W: usize = 26;
pub const SCANCODE_X: usize = 27;
pub const SCANCODE_Y: usize = 28;
pub const SCANCODE_Z: usize = 29;
pub const SCANCODE_1: usize = 30;
pub const SCANCODE_2: usize = 31;
pub const SCANCODE_3: usize = 32;
pub const SCANCODE_4: usize = 33;
pub const SCANCODE_5: usize = 34;
pub const SCANCODE_6: usize = 35;
pub const SCANCODE_7: usize = 36;
pub const SCANCODE_8: usize = 37;
pub const SCANCODE_9: usize = 38;
pub const SCANCODE_0: usize = 39;
pub const SCANCODE_RETURN: usize = 40;
pub const SCANCODE_ESCAPE: usize = 41;
pub const SCANCODE_BACKSPACE: usize = 42;
pub const SCANCODE_TAB: usize = 43;
pub const SCANCODE_SPACE: usize = 44;
pub const SCANCODE_MINUS: usize = 45;
pub const SCANCODE_EQUALS: usize = 46;
pub const SCANCODE_LEFTBRACKET: usize = 47;
pub const SCANCODE_RIGHTBRACKET: usize = 48;
pub const SCANCODE_BACKSLASH: usize = 49;
pub const SCANCODE_SEMICOLON: usize = 51;
pub const SCANCODE_APOSTROPHE: usize = 52;
pub const SCANCODE_GRAVE: usize = 53;
pub const SCANCODE_COMMA: usize = 54;
pub const SCANCODE_PERIOD: usize = 55;
pub const SCANCODE_SLASH: usize = 56;
pub const SCANCODE_CAPSLOCK: usize = 57;
pub const SCANCODE_F1: usize = 58;
pub const SCANCODE_F2: usize = 59;
pub const SCANCODE_F3: usize = 60;
pub const SCANCODE_F4: usize = 61;
pub const SCANCODE_F5: usize = 62;
pub const SCANCODE_F6: usize = 63;
pub const SCANCODE_F7: usize = 64;
pub const SCANCODE_F8: usize = 65;
pub const SCANCODE_F9: usize = 66;
pub const SCANCODE_F10: usize = 67;
pub const SCANCODE_F11: usize = 68;
pub const SCANCODE_F12: usize = 69;
pub const SCANCODE_PRINTSCREEN: usize = 70;
pub const SCANCODE_INSERT: usize = 73;
pub const SCANCODE_HOME: usize = 74;
pub const SCANCODE_PAGEUP: usize = 75;
pub const SCANCODE_DELETE: usize = 76;
pub const SCANCODE_END: usize = 77;
pub const SCANCODE_PAGEDOWN: usize = 78;
pub const SCANCODE_RIGHT: usize = 79;
pub const SCANCODE_LEFT: usize = 80;
pub const SCANCODE_DOWN: usize = 81;
pub const SCANCODE_UP: usize = 82;
pub const SCANCODE_LCTRL: usize = 224;
pub const SCANCODE_LSHIFT: usize = 225;
pub const SCANCODE_LALT: usize = 226;
pub const SCANCODE_LGUI: usize = 227;
pub const SCANCODE_RCTRL: usize = 228;
pub const SCANCODE_RSHIFT: usize = 229;
pub const SCANCODE_RALT: usize = 230;
pub const SCANCODE_RGUI: usize = 231;

/// Map an SDL2 USB-HID scancode and shift flag to a printable ASCII character
/// for simple text entry without requiring extra SDL text-input symbols.
pub fn scancode_to_ascii(scancode: usize, shift: bool) -> Option<char> {
    match scancode {
        4..=29 => {
            let base = if shift { b'A' } else { b'a' };
            Some((base + (scancode as u8 - 4)) as char)
        }
        30..=38 => Some((b'1' + (scancode as u8 - 30)) as char),
        39 => Some('0'),
        44 => Some(' '),
        45 => Some(if shift { '_' } else { '-' }),
        52 => Some('\''),
        55 => Some('.'),
        _ => None,
    }
}

// GameController axes & buttons (matches SDL2 `SDL_GameControllerAxis` / `Button`).
pub const CONTROLLER_AXIS_LEFTX: c_int = 0;
pub const CONTROLLER_AXIS_LEFTY: c_int = 1;
pub const CONTROLLER_AXIS_RIGHTX: c_int = 2;
pub const CONTROLLER_AXIS_RIGHTY: c_int = 3;
pub const CONTROLLER_AXIS_TRIGGERLEFT: c_int = 4;
pub const CONTROLLER_AXIS_TRIGGERRIGHT: c_int = 5;

pub const CONTROLLER_BUTTON_A: c_int = 0;
pub const CONTROLLER_BUTTON_B: c_int = 1;
pub const CONTROLLER_BUTTON_X: c_int = 2;
pub const CONTROLLER_BUTTON_Y: c_int = 3;
pub const CONTROLLER_BUTTON_BACK: c_int = 4;
pub const CONTROLLER_BUTTON_GUIDE: c_int = 5;
pub const CONTROLLER_BUTTON_START: c_int = 6;
pub const CONTROLLER_BUTTON_LEFTSTICK: c_int = 7;
pub const CONTROLLER_BUTTON_RIGHTSTICK: c_int = 8;
pub const CONTROLLER_BUTTON_LEFTSHOULDER: c_int = 9;
pub const CONTROLLER_BUTTON_RIGHTSHOULDER: c_int = 10;
pub const CONTROLLER_BUTTON_DPAD_UP: c_int = 11;
pub const CONTROLLER_BUTTON_DPAD_DOWN: c_int = 12;
pub const CONTROLLER_BUTTON_DPAD_LEFT: c_int = 13;
pub const CONTROLLER_BUTTON_DPAD_RIGHT: c_int = 14;

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct SdlEventRaw {
    pub bytes: [u8; 64],
}

impl Default for SdlEventRaw {
    fn default() -> Self {
        Self { bytes: [0u8; 64] }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdlEvent {
    Quit,
    WindowResized(i32, i32),
    KeyDown {
        scancode: usize,
        repeat: bool,
    },
    KeyUp {
        scancode: usize,
    },
    MouseMotion {
        x: i32,
        y: i32,
        xrel: i32,
        yrel: i32,
        state: u32,
    },
    MouseButtonDown {
        button: u8,
        x: i32,
        y: i32,
    },
    MouseButtonUp {
        button: u8,
        x: i32,
        y: i32,
    },
    MouseWheel {
        x: i32,
        y: i32,
    },
    ControllerButtonDown {
        button: u8,
    },
    ControllerButtonUp {
        button: u8,
    },
    ControllerAdded {
        index: i32,
    },
    ControllerRemoved {
        instance_id: i32,
    },
    Other,
}

impl SdlEventRaw {
    pub fn decode(&self) -> SdlEvent {
        let b = &self.bytes;
        let ty = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
        match ty {
            SDL_QUIT => SdlEvent::Quit,
            SDL_WINDOWEVENT => {
                let ev = b[12];
                if ev == SDL_WINDOWEVENT_RESIZED || ev == SDL_WINDOWEVENT_SIZE_CHANGED {
                    let w = i32::from_ne_bytes([b[16], b[17], b[18], b[19]]);
                    let h = i32::from_ne_bytes([b[20], b[21], b[22], b[23]]);
                    SdlEvent::WindowResized(w, h)
                } else {
                    SdlEvent::Other
                }
            }
            SDL_KEYDOWN => {
                let repeat = b[13] != 0;
                let scancode = u32::from_ne_bytes([b[16], b[17], b[18], b[19]]) as usize;
                SdlEvent::KeyDown { scancode, repeat }
            }
            SDL_KEYUP => {
                let scancode = u32::from_ne_bytes([b[16], b[17], b[18], b[19]]) as usize;
                SdlEvent::KeyUp { scancode }
            }
            SDL_MOUSEMOTION => {
                let state = u32::from_ne_bytes([b[16], b[17], b[18], b[19]]);
                let x = i32::from_ne_bytes([b[20], b[21], b[22], b[23]]);
                let y = i32::from_ne_bytes([b[24], b[25], b[26], b[27]]);
                let xrel = i32::from_ne_bytes([b[28], b[29], b[30], b[31]]);
                let yrel = i32::from_ne_bytes([b[32], b[33], b[34], b[35]]);
                SdlEvent::MouseMotion {
                    x,
                    y,
                    xrel,
                    yrel,
                    state,
                }
            }
            SDL_MOUSEBUTTONDOWN => SdlEvent::MouseButtonDown {
                button: b[16],
                x: i32::from_ne_bytes([b[20], b[21], b[22], b[23]]),
                y: i32::from_ne_bytes([b[24], b[25], b[26], b[27]]),
            },
            SDL_MOUSEBUTTONUP => SdlEvent::MouseButtonUp {
                button: b[16],
                x: i32::from_ne_bytes([b[20], b[21], b[22], b[23]]),
                y: i32::from_ne_bytes([b[24], b[25], b[26], b[27]]),
            },
            SDL_MOUSEWHEEL => SdlEvent::MouseWheel {
                x: i32::from_ne_bytes([b[16], b[17], b[18], b[19]]),
                y: i32::from_ne_bytes([b[20], b[21], b[22], b[23]]),
            },
            SDL_CONTROLLERBUTTONDOWN => SdlEvent::ControllerButtonDown { button: b[12] },
            SDL_CONTROLLERBUTTONUP => SdlEvent::ControllerButtonUp { button: b[12] },
            SDL_CONTROLLERDEVICEADDED => SdlEvent::ControllerAdded {
                index: i32::from_ne_bytes([b[8], b[9], b[10], b[11]]),
            },
            SDL_CONTROLLERDEVICEREMOVED => SdlEvent::ControllerRemoved {
                instance_id: i32::from_ne_bytes([b[8], b[9], b[10], b[11]]),
            },
            _ => SdlEvent::Other,
        }
    }
}

/// Requested OpenGL context profile for [`WindowConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GlProfile {
    /// OpenGL 3.3 Core on macOS/Windows; OpenGL ES 3.0 on Linux/other Unix.
    #[default]
    Auto,
    Core33,
    Es30,
}

/// Options for creating an [`SdlWindow`].
#[derive(Clone, Debug)]
pub struct WindowConfig<'a> {
    pub title: &'a str,
    pub width: i32,
    pub height: i32,
    pub hidden: bool,
    pub resizable: bool,
    pub high_dpi: bool,
    pub fullscreen_desktop: bool,
    pub depth_bits: i32,
    pub stencil_bits: i32,
    /// `None` enables vsync for visible windows and disables it for hidden windows.
    pub vsync: Option<bool>,
    pub gl_profile: GlProfile,
    /// Create a Vulkan-capable window (without an OpenGL context) instead of an OpenGL window.
    pub vulkan: bool,
    /// Hide the OS cursor automatically on non-macOS Unix (e.g. KMSDRM handhelds).
    pub hide_cursor_on_linux: bool,
}

impl<'a> WindowConfig<'a> {
    pub fn new(title: &'a str, width: i32, height: i32) -> Self {
        Self {
            title,
            width,
            height,
            hidden: false,
            resizable: true,
            high_dpi: true,
            fullscreen_desktop: false,
            depth_bits: 24,
            stencil_bits: 0,
            vsync: None,
            gl_profile: GlProfile::Auto,
            vulkan: false,
            hide_cursor_on_linux: true,
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
mod sys {
    use super::*;
    extern "C" {
        pub fn SDL_Init(flags: u32) -> c_int;
        pub fn SDL_InitSubSystem(flags: u32) -> c_int;
        pub fn SDL_Quit();
        pub fn SDL_GetError() -> *const c_char;
        pub fn SDL_SetHint(name: *const c_char, value: *const c_char) -> c_int;
        pub fn SDL_Delay(ms: u32);
        pub fn SDL_GL_SetAttribute(attr: c_int, value: c_int) -> c_int;
        pub fn SDL_CreateWindow(
            title: *const c_char,
            x: c_int,
            y: c_int,
            w: c_int,
            h: c_int,
            flags: u32,
        ) -> *mut c_void;
        pub fn SDL_DestroyWindow(window: *mut c_void);
        pub fn SDL_SetWindowTitle(window: *mut c_void, title: *const c_char);
        pub fn SDL_GL_CreateContext(window: *mut c_void) -> *mut c_void;
        pub fn SDL_GL_DeleteContext(context: *mut c_void);
        pub fn SDL_GL_MakeCurrent(window: *mut c_void, context: *mut c_void) -> c_int;
        pub fn SDL_GL_SetSwapInterval(interval: c_int) -> c_int;
        pub fn SDL_GL_SwapWindow(window: *mut c_void);
        pub fn SDL_GL_GetDrawableSize(window: *mut c_void, w: *mut c_int, h: *mut c_int);
        pub fn SDL_GL_GetProcAddress(proc_name: *const c_char) -> *const c_void;
        pub fn SDL_PollEvent(event: *mut SdlEventRaw) -> c_int;
        pub fn SDL_GetKeyboardState(numkeys: *mut c_int) -> *const u8;
        pub fn SDL_SetRelativeMouseMode(enabled: c_int) -> c_int;
        pub fn SDL_ShowCursor(toggle: c_int) -> c_int;
        pub fn SDL_GetPerformanceCounter() -> u64;
        pub fn SDL_GetPerformanceFrequency() -> u64;
        pub fn SDL_NumJoysticks() -> c_int;
        pub fn SDL_IsGameController(idx: c_int) -> c_int;
        pub fn SDL_GameControllerOpen(idx: c_int) -> *mut c_void;
        pub fn SDL_GameControllerClose(ctrl: *mut c_void);
        pub fn SDL_GameControllerGetAttached(ctrl: *mut c_void) -> c_int;
        pub fn SDL_GameControllerName(ctrl: *mut c_void) -> *const c_char;
        pub fn SDL_GameControllerGetAxis(ctrl: *mut c_void, axis: c_int) -> i16;
        pub fn SDL_GameControllerGetButton(ctrl: *mut c_void, button: c_int) -> u8;
        pub fn SDL_OpenAudioDevice(
            device: *const c_char,
            iscapture: c_int,
            desired: *const SdlAudioSpec,
            obtained: *mut SdlAudioSpec,
            allowed_changes: c_int,
        ) -> u32;
        pub fn SDL_PauseAudioDevice(dev: u32, pause_on: c_int);
        pub fn SDL_QueueAudio(dev: u32, data: *const c_void, len: u32) -> c_int;
        pub fn SDL_GetQueuedAudioSize(dev: u32) -> u32;
        pub fn SDL_ClearQueuedAudio(dev: u32);
        pub fn SDL_CloseAudioDevice(dev: u32);
        pub fn SDL_Vulkan_GetInstanceExtensions(
            window: *mut c_void,
            count: *mut std::os::raw::c_uint,
            names: *mut *const c_char,
        ) -> c_int;
        pub fn SDL_Vulkan_CreateSurface(
            window: *mut c_void,
            instance: *mut c_void,
            surface: *mut u64,
        ) -> c_int;
        pub fn SDL_Vulkan_GetDrawableSize(window: *mut c_void, w: *mut c_int, h: *mut c_int);
    }
}

#[allow(non_snake_case)]
struct SdlTable {
    #[cfg(all(unix, not(target_os = "macos")))]
    _lib_handle: *mut c_void,
    SDL_Init: unsafe extern "C" fn(u32) -> c_int,
    SDL_InitSubSystem: unsafe extern "C" fn(u32) -> c_int,
    SDL_Quit: unsafe extern "C" fn(),
    SDL_GetError: unsafe extern "C" fn() -> *const c_char,
    SDL_SetHint: unsafe extern "C" fn(*const c_char, *const c_char) -> c_int,
    SDL_Delay: unsafe extern "C" fn(u32),
    SDL_GL_SetAttribute: unsafe extern "C" fn(c_int, c_int) -> c_int,
    SDL_CreateWindow:
        unsafe extern "C" fn(*const c_char, c_int, c_int, c_int, c_int, u32) -> *mut c_void,
    SDL_DestroyWindow: unsafe extern "C" fn(*mut c_void),
    SDL_SetWindowTitle: unsafe extern "C" fn(*mut c_void, *const c_char),
    SDL_GL_CreateContext: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    SDL_GL_DeleteContext: unsafe extern "C" fn(*mut c_void),
    SDL_GL_MakeCurrent: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    SDL_GL_SetSwapInterval: unsafe extern "C" fn(c_int) -> c_int,
    SDL_GL_SwapWindow: unsafe extern "C" fn(*mut c_void),
    SDL_GL_GetDrawableSize: unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int),
    SDL_GL_GetProcAddress: unsafe extern "C" fn(*const c_char) -> *const c_void,
    SDL_PollEvent: unsafe extern "C" fn(*mut SdlEventRaw) -> c_int,
    SDL_GetKeyboardState: unsafe extern "C" fn(*mut c_int) -> *const u8,
    SDL_SetRelativeMouseMode: unsafe extern "C" fn(c_int) -> c_int,
    SDL_ShowCursor: unsafe extern "C" fn(c_int) -> c_int,
    SDL_GetPerformanceCounter: unsafe extern "C" fn() -> u64,
    SDL_GetPerformanceFrequency: unsafe extern "C" fn() -> u64,
    SDL_NumJoysticks: unsafe extern "C" fn() -> c_int,
    SDL_IsGameController: unsafe extern "C" fn(c_int) -> c_int,
    SDL_GameControllerOpen: unsafe extern "C" fn(c_int) -> *mut c_void,
    SDL_GameControllerClose: unsafe extern "C" fn(*mut c_void),
    SDL_GameControllerGetAttached: unsafe extern "C" fn(*mut c_void) -> c_int,
    SDL_GameControllerName: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    SDL_GameControllerGetAxis: unsafe extern "C" fn(*mut c_void, c_int) -> i16,
    SDL_GameControllerGetButton: unsafe extern "C" fn(*mut c_void, c_int) -> u8,
    SDL_OpenAudioDevice: unsafe extern "C" fn(
        *const c_char,
        c_int,
        *const SdlAudioSpec,
        *mut SdlAudioSpec,
        c_int,
    ) -> u32,
    SDL_PauseAudioDevice: unsafe extern "C" fn(u32, c_int),
    SDL_QueueAudio: unsafe extern "C" fn(u32, *const c_void, u32) -> c_int,
    SDL_GetQueuedAudioSize: unsafe extern "C" fn(u32) -> u32,
    SDL_ClearQueuedAudio: unsafe extern "C" fn(u32),
    SDL_CloseAudioDevice: unsafe extern "C" fn(u32),
    SDL_Vulkan_GetInstanceExtensions: Option<
        unsafe extern "C" fn(*mut c_void, *mut std::os::raw::c_uint, *mut *const c_char) -> c_int,
    >,
    SDL_Vulkan_CreateSurface:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut u64) -> c_int>,
    SDL_Vulkan_GetDrawableSize: Option<unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int)>,
}

impl SdlTable {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    fn load() -> Result<Self, String> {
        Ok(Self {
            SDL_Init: sys::SDL_Init,
            SDL_InitSubSystem: sys::SDL_InitSubSystem,
            SDL_Quit: sys::SDL_Quit,
            SDL_GetError: sys::SDL_GetError,
            SDL_SetHint: sys::SDL_SetHint,
            SDL_Delay: sys::SDL_Delay,
            SDL_GL_SetAttribute: sys::SDL_GL_SetAttribute,
            SDL_CreateWindow: sys::SDL_CreateWindow,
            SDL_DestroyWindow: sys::SDL_DestroyWindow,
            SDL_SetWindowTitle: sys::SDL_SetWindowTitle,
            SDL_GL_CreateContext: sys::SDL_GL_CreateContext,
            SDL_GL_DeleteContext: sys::SDL_GL_DeleteContext,
            SDL_GL_MakeCurrent: sys::SDL_GL_MakeCurrent,
            SDL_GL_SetSwapInterval: sys::SDL_GL_SetSwapInterval,
            SDL_GL_SwapWindow: sys::SDL_GL_SwapWindow,
            SDL_GL_GetDrawableSize: sys::SDL_GL_GetDrawableSize,
            SDL_GL_GetProcAddress: sys::SDL_GL_GetProcAddress,
            SDL_PollEvent: sys::SDL_PollEvent,
            SDL_GetKeyboardState: sys::SDL_GetKeyboardState,
            SDL_SetRelativeMouseMode: sys::SDL_SetRelativeMouseMode,
            SDL_ShowCursor: sys::SDL_ShowCursor,
            SDL_GetPerformanceCounter: sys::SDL_GetPerformanceCounter,
            SDL_GetPerformanceFrequency: sys::SDL_GetPerformanceFrequency,
            SDL_NumJoysticks: sys::SDL_NumJoysticks,
            SDL_IsGameController: sys::SDL_IsGameController,
            SDL_GameControllerOpen: sys::SDL_GameControllerOpen,
            SDL_GameControllerClose: sys::SDL_GameControllerClose,
            SDL_GameControllerGetAttached: sys::SDL_GameControllerGetAttached,
            SDL_GameControllerName: sys::SDL_GameControllerName,
            SDL_GameControllerGetAxis: sys::SDL_GameControllerGetAxis,
            SDL_GameControllerGetButton: sys::SDL_GameControllerGetButton,
            SDL_OpenAudioDevice: sys::SDL_OpenAudioDevice,
            SDL_PauseAudioDevice: sys::SDL_PauseAudioDevice,
            SDL_QueueAudio: sys::SDL_QueueAudio,
            SDL_GetQueuedAudioSize: sys::SDL_GetQueuedAudioSize,
            SDL_ClearQueuedAudio: sys::SDL_ClearQueuedAudio,
            SDL_CloseAudioDevice: sys::SDL_CloseAudioDevice,
            SDL_Vulkan_GetInstanceExtensions: Some(sys::SDL_Vulkan_GetInstanceExtensions),
            SDL_Vulkan_CreateSurface: Some(sys::SDL_Vulkan_CreateSurface),
            SDL_Vulkan_GetDrawableSize: Some(sys::SDL_Vulkan_GetDrawableSize),
        })
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    fn load() -> Result<Self, String> {
        unsafe {
            let candidates = [b"libSDL2-2.0.so.0\0".as_slice(), b"libSDL2.so\0".as_slice()];
            let mut handle = std::ptr::null_mut();
            for cand in candidates {
                handle = libc::dlopen(
                    cand.as_ptr() as *const c_char,
                    libc::RTLD_NOW | libc::RTLD_LOCAL,
                );
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                let err = libc::dlerror();
                let msg = if err.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                };
                return Err(format!("failed to dlopen libSDL2-2.0.so.0: {msg}"));
            }

            macro_rules! sym {
                ($name:ident, $ty:ty) => {{
                    let cname = concat!(stringify!($name), "\0");
                    let p = libc::dlsym(handle, cname.as_ptr() as *const c_char);
                    if p.is_null() {
                        return Err(format!("missing SDL2 symbol {}", stringify!($name)));
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }

            macro_rules! sym_opt {
                ($name:ident, $ty:ty) => {{
                    let cname = concat!(stringify!($name), "\0");
                    let p = libc::dlsym(handle, cname.as_ptr() as *const c_char);
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute::<*mut c_void, $ty>(p))
                    }
                }};
            }

            Ok(Self {
                _lib_handle: handle,
                SDL_Init: sym!(SDL_Init, unsafe extern "C" fn(u32) -> c_int),
                SDL_InitSubSystem: sym!(SDL_InitSubSystem, unsafe extern "C" fn(u32) -> c_int),
                SDL_Quit: sym!(SDL_Quit, unsafe extern "C" fn()),
                SDL_GetError: sym!(SDL_GetError, unsafe extern "C" fn() -> *const c_char),
                SDL_SetHint: sym!(
                    SDL_SetHint,
                    unsafe extern "C" fn(*const c_char, *const c_char) -> c_int
                ),
                SDL_Delay: sym!(SDL_Delay, unsafe extern "C" fn(u32)),
                SDL_GL_SetAttribute: sym!(
                    SDL_GL_SetAttribute,
                    unsafe extern "C" fn(c_int, c_int) -> c_int
                ),
                SDL_CreateWindow: sym!(
                    SDL_CreateWindow,
                    unsafe extern "C" fn(
                        *const c_char,
                        c_int,
                        c_int,
                        c_int,
                        c_int,
                        u32,
                    ) -> *mut c_void
                ),
                SDL_DestroyWindow: sym!(SDL_DestroyWindow, unsafe extern "C" fn(*mut c_void)),
                SDL_SetWindowTitle: sym!(
                    SDL_SetWindowTitle,
                    unsafe extern "C" fn(*mut c_void, *const c_char)
                ),
                SDL_GL_CreateContext: sym!(
                    SDL_GL_CreateContext,
                    unsafe extern "C" fn(*mut c_void) -> *mut c_void
                ),
                SDL_GL_DeleteContext: sym!(SDL_GL_DeleteContext, unsafe extern "C" fn(*mut c_void)),
                SDL_GL_MakeCurrent: sym!(
                    SDL_GL_MakeCurrent,
                    unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int
                ),
                SDL_GL_SetSwapInterval: sym!(
                    SDL_GL_SetSwapInterval,
                    unsafe extern "C" fn(c_int) -> c_int
                ),
                SDL_GL_SwapWindow: sym!(SDL_GL_SwapWindow, unsafe extern "C" fn(*mut c_void)),
                SDL_GL_GetDrawableSize: sym!(
                    SDL_GL_GetDrawableSize,
                    unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int)
                ),
                SDL_GL_GetProcAddress: sym!(
                    SDL_GL_GetProcAddress,
                    unsafe extern "C" fn(*const c_char) -> *const c_void
                ),
                SDL_PollEvent: sym!(
                    SDL_PollEvent,
                    unsafe extern "C" fn(*mut SdlEventRaw) -> c_int
                ),
                SDL_GetKeyboardState: sym!(
                    SDL_GetKeyboardState,
                    unsafe extern "C" fn(*mut c_int) -> *const u8
                ),
                SDL_SetRelativeMouseMode: sym!(
                    SDL_SetRelativeMouseMode,
                    unsafe extern "C" fn(c_int) -> c_int
                ),
                SDL_ShowCursor: sym!(SDL_ShowCursor, unsafe extern "C" fn(c_int) -> c_int),
                SDL_GetPerformanceCounter: sym!(
                    SDL_GetPerformanceCounter,
                    unsafe extern "C" fn() -> u64
                ),
                SDL_GetPerformanceFrequency: sym!(
                    SDL_GetPerformanceFrequency,
                    unsafe extern "C" fn() -> u64
                ),
                SDL_NumJoysticks: sym!(SDL_NumJoysticks, unsafe extern "C" fn() -> c_int),
                SDL_IsGameController: sym!(
                    SDL_IsGameController,
                    unsafe extern "C" fn(c_int) -> c_int
                ),
                SDL_GameControllerOpen: sym!(
                    SDL_GameControllerOpen,
                    unsafe extern "C" fn(c_int) -> *mut c_void
                ),
                SDL_GameControllerClose: sym!(
                    SDL_GameControllerClose,
                    unsafe extern "C" fn(*mut c_void)
                ),
                SDL_GameControllerGetAttached: sym!(
                    SDL_GameControllerGetAttached,
                    unsafe extern "C" fn(*mut c_void) -> c_int
                ),
                SDL_GameControllerName: sym!(
                    SDL_GameControllerName,
                    unsafe extern "C" fn(*mut c_void) -> *const c_char
                ),
                SDL_GameControllerGetAxis: sym!(
                    SDL_GameControllerGetAxis,
                    unsafe extern "C" fn(*mut c_void, c_int) -> i16
                ),
                SDL_GameControllerGetButton: sym!(
                    SDL_GameControllerGetButton,
                    unsafe extern "C" fn(*mut c_void, c_int) -> u8
                ),
                SDL_OpenAudioDevice: sym!(
                    SDL_OpenAudioDevice,
                    unsafe extern "C" fn(
                        *const c_char,
                        c_int,
                        *const SdlAudioSpec,
                        *mut SdlAudioSpec,
                        c_int,
                    ) -> u32
                ),
                SDL_PauseAudioDevice: sym!(SDL_PauseAudioDevice, unsafe extern "C" fn(u32, c_int)),
                SDL_QueueAudio: sym!(
                    SDL_QueueAudio,
                    unsafe extern "C" fn(u32, *const c_void, u32) -> c_int
                ),
                SDL_GetQueuedAudioSize: sym!(
                    SDL_GetQueuedAudioSize,
                    unsafe extern "C" fn(u32) -> u32
                ),
                SDL_ClearQueuedAudio: sym!(SDL_ClearQueuedAudio, unsafe extern "C" fn(u32)),
                SDL_CloseAudioDevice: sym!(SDL_CloseAudioDevice, unsafe extern "C" fn(u32)),
                SDL_Vulkan_GetInstanceExtensions: sym_opt!(
                    SDL_Vulkan_GetInstanceExtensions,
                    unsafe extern "C" fn(
                        *mut c_void,
                        *mut std::os::raw::c_uint,
                        *mut *const c_char,
                    ) -> c_int
                ),
                SDL_Vulkan_CreateSurface: sym_opt!(
                    SDL_Vulkan_CreateSurface,
                    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut u64) -> c_int
                ),
                SDL_Vulkan_GetDrawableSize: sym_opt!(
                    SDL_Vulkan_GetDrawableSize,
                    unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int)
                ),
            })
        }
    }
}

/// Snapshot of a single connected SDL2 `GameController`.
#[derive(Clone, Debug, Default)]
pub struct SdlPadSnapshot {
    pub name: String,
    pub buttons: [bool; 15],
    /// `[left_x, left_y, right_x, right_y]` in `-1..=1`, then `[left_trigger, right_trigger]` in `0..=1`.
    pub axes: [f32; 6],
}

fn is_background_mode() -> bool {
    std::env::var_os("GIZLET_BACKGROUND_MODE").is_some_and(|v| v == "1")
        || std::env::var_os("GIZLET_VIRTUAL_INPUT").is_some_and(|v| !v.is_empty())
}

#[cfg(target_os = "macos")]
mod macos_bg {
    use std::ffi::{c_char, c_void};

    // NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
    const ACTIVITY_OPTIONS: u64 = 0x00FF_FFFF | 0xFF_0000_0000;

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    pub struct ActivityGuard {
        process_info: *mut c_void,
        activity: *mut c_void,
    }

    impl ActivityGuard {
        pub fn begin() -> Self {
            unsafe {
                let msg0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(objc_msgSend as *const ());
                let msg_str: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_char,
                ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const ());
                let msg_begin: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    u64,
                    *mut c_void,
                ) -> *mut c_void = std::mem::transmute(objc_msgSend as *const ());

                let cls = objc_getClass(c"NSProcessInfo".as_ptr());
                let process_info = msg0(cls, sel_registerName(c"processInfo".as_ptr()));
                let str_cls = objc_getClass(c"NSString".as_ptr());
                let reason = msg_str(
                    str_cls,
                    sel_registerName(c"stringWithUTF8String:".as_ptr()),
                    c"Gizlet background game rendering".as_ptr(),
                );
                let activity = if !process_info.is_null() && !reason.is_null() {
                    msg_begin(
                        process_info,
                        sel_registerName(c"beginActivityWithOptions:reason:".as_ptr()),
                        ACTIVITY_OPTIONS,
                        reason,
                    )
                } else {
                    std::ptr::null_mut()
                };
                Self {
                    process_info,
                    activity,
                }
            }
        }
    }

    impl Drop for ActivityGuard {
        fn drop(&mut self) {
            if self.process_info.is_null() || self.activity.is_null() {
                return;
            }
            unsafe {
                let msg_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(objc_msgSend as *const ());
                msg_ptr(
                    self.process_info,
                    sel_registerName(c"endActivity:".as_ptr()),
                    self.activity,
                );
            }
        }
    }

    pub fn order_windows_back() {
        unsafe {
            let msg0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let msg_count: unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize =
                std::mem::transmute(objc_msgSend as *const ());
            let msg_at: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void =
                std::mem::transmute(objc_msgSend as *const ());
            let msg_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc_msgSend as *const ());

            let app_cls = objc_getClass(c"NSApplication".as_ptr());
            let app = msg0(app_cls, sel_registerName(c"sharedApplication".as_ptr()));
            if app.is_null() {
                return;
            }
            let windows = msg0(app, sel_registerName(c"windows".as_ptr()));
            if windows.is_null() {
                return;
            }
            let count = msg_count(windows, sel_registerName(c"count".as_ptr()));
            let sel_at = sel_registerName(c"objectAtIndex:".as_ptr());
            let sel_back = sel_registerName(c"orderBack:".as_ptr());
            for i in 0..count {
                let win = msg_at(windows, sel_at, i);
                if !win.is_null() {
                    msg_ptr(win, sel_back, std::ptr::null_mut());
                }
            }
        }
    }
}

pub struct SdlWindow {
    sdl: SdlTable,
    window: *mut c_void,
    gl_ctx: *mut c_void,
    controllers: Vec<*mut c_void>,
    /// `true` when an OpenGL ES 3.0 context was created; `false` for desktop OpenGL 3.3 Core.
    pub is_gles: bool,
    #[cfg(target_os = "macos")]
    _bg_activity: Option<macos_bg::ActivityGuard>,
}

impl SdlWindow {
    /// Convenience constructor matching `WindowConfig::new` defaults.
    pub fn create(title: &str, width: i32, height: i32, hidden: bool) -> Result<Self, String> {
        let mut cfg = WindowConfig::new(title, width, height);
        cfg.hidden = hidden;
        Self::create_with_config(&cfg)
    }

    pub fn create_with_config(cfg: &WindowConfig<'_>) -> Result<Self, String> {
        let sdl = SdlTable::load()?;
        let background = is_background_mode();
        let is_gles = match cfg.gl_profile {
            GlProfile::Auto => cfg!(all(unix, not(target_os = "macos"))),
            GlProfile::Core33 => false,
            GlProfile::Es30 => true,
        };
        unsafe {
            if background {
                let _ = (sdl.SDL_SetHint)(c"SDL_MAC_BACKGROUND_APP".as_ptr(), c"1".as_ptr());
            }
            if (sdl.SDL_Init)(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER) != 0 {
                return Err(format!("SDL_Init failed: {}", get_error(&sdl)));
            }

            if !cfg.vulkan {
                if is_gles {
                    (sdl.SDL_GL_SetAttribute)(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
                    (sdl.SDL_GL_SetAttribute)(SDL_GL_CONTEXT_MINOR_VERSION, 0);
                    (sdl.SDL_GL_SetAttribute)(
                        SDL_GL_CONTEXT_PROFILE_MASK,
                        SDL_GL_CONTEXT_PROFILE_ES,
                    );
                } else {
                    (sdl.SDL_GL_SetAttribute)(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
                    (sdl.SDL_GL_SetAttribute)(SDL_GL_CONTEXT_MINOR_VERSION, 3);
                    (sdl.SDL_GL_SetAttribute)(
                        SDL_GL_CONTEXT_PROFILE_MASK,
                        SDL_GL_CONTEXT_PROFILE_CORE,
                    );
                    #[cfg(target_os = "macos")]
                    (sdl.SDL_GL_SetAttribute)(
                        SDL_GL_CONTEXT_FLAGS,
                        SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG,
                    );
                }

                (sdl.SDL_GL_SetAttribute)(SDL_GL_RED_SIZE, 8);
                (sdl.SDL_GL_SetAttribute)(SDL_GL_GREEN_SIZE, 8);
                (sdl.SDL_GL_SetAttribute)(SDL_GL_BLUE_SIZE, 8);
                (sdl.SDL_GL_SetAttribute)(SDL_GL_ALPHA_SIZE, 8);
                (sdl.SDL_GL_SetAttribute)(SDL_GL_DEPTH_SIZE, cfg.depth_bits);
                if cfg.stencil_bits > 0 {
                    (sdl.SDL_GL_SetAttribute)(SDL_GL_STENCIL_SIZE, cfg.stencil_bits);
                }
                (sdl.SDL_GL_SetAttribute)(SDL_GL_DOUBLEBUFFER, 1);
            }

            let c_title =
                CString::new(cfg.title).unwrap_or_else(|_| CString::new("game-kit").unwrap());
            let mut flags = if cfg.vulkan {
                SDL_WINDOW_VULKAN
            } else {
                SDL_WINDOW_OPENGL
            };
            if cfg.hidden {
                flags |= SDL_WINDOW_HIDDEN;
            } else {
                flags |= SDL_WINDOW_SHOWN;
            }
            if cfg.resizable && !cfg.hidden {
                flags |= SDL_WINDOW_RESIZABLE;
            }
            if cfg.high_dpi {
                flags |= SDL_WINDOW_ALLOW_HIGHDPI;
            }
            if cfg.fullscreen_desktop && !cfg.hidden {
                flags |= SDL_WINDOW_FULLSCREEN_DESKTOP;
            }

            let window = (sdl.SDL_CreateWindow)(
                c_title.as_ptr(),
                SDL_WINDOWPOS_CENTERED,
                SDL_WINDOWPOS_CENTERED,
                cfg.width,
                cfg.height,
                flags,
            );
            if window.is_null() {
                let err = get_error(&sdl);
                (sdl.SDL_Quit)();
                return Err(format!("SDL_CreateWindow failed: {err}"));
            }

            let gl_ctx = if cfg.vulkan {
                std::ptr::null_mut()
            } else {
                let ctx = (sdl.SDL_GL_CreateContext)(window);
                if ctx.is_null() {
                    let err = get_error(&sdl);
                    (sdl.SDL_DestroyWindow)(window);
                    (sdl.SDL_Quit)();
                    return Err(format!("SDL_GL_CreateContext failed: {err}"));
                }
                (sdl.SDL_GL_MakeCurrent)(window, ctx);
                let vsync = cfg.vsync.unwrap_or(!cfg.hidden && !background);
                let _ = (sdl.SDL_GL_SetSwapInterval)(if vsync { 1 } else { 0 });
                ctx
            };

            #[cfg(target_os = "macos")]
            let bg_activity = if background {
                if !cfg.hidden {
                    macos_bg::order_windows_back();
                }
                Some(macos_bg::ActivityGuard::begin())
            } else {
                None
            };

            #[cfg(all(unix, not(target_os = "macos")))]
            if cfg.hide_cursor_on_linux {
                let _ = (sdl.SDL_ShowCursor)(0);
            }

            let mut me = Self {
                sdl,
                window,
                gl_ctx,
                controllers: Vec::new(),
                is_gles,
                #[cfg(target_os = "macos")]
                _bg_activity: bg_activity,
            };
            me.scan_controllers();
            Ok(me)
        }
    }

    pub fn scan_controllers(&mut self) {
        unsafe {
            let n = (self.sdl.SDL_NumJoysticks)();
            for i in 0..n {
                if (self.sdl.SDL_IsGameController)(i) != 0 {
                    let ctrl = (self.sdl.SDL_GameControllerOpen)(i);
                    if !ctrl.is_null() && !self.controllers.contains(&ctrl) {
                        self.controllers.push(ctrl);
                    }
                }
            }
        }
    }

    pub fn open_controller(&mut self, index: i32) {
        unsafe {
            if (self.sdl.SDL_IsGameController)(index) != 0 {
                let ctrl = (self.sdl.SDL_GameControllerOpen)(index);
                if !ctrl.is_null() && !self.controllers.contains(&ctrl) {
                    self.controllers.push(ctrl);
                }
            }
        }
    }

    /// Close and drop any previously opened controller that is no longer attached.
    pub fn prune_detached_controllers(&mut self) {
        let close = self.sdl.SDL_GameControllerClose;
        let attached = self.sdl.SDL_GameControllerGetAttached;
        self.controllers.retain(|&ctrl| unsafe {
            if attached(ctrl) != 0 {
                true
            } else {
                close(ctrl);
                false
            }
        });
    }

    pub fn controller_count(&self) -> usize {
        self.controllers.len()
    }

    /// Read raw, un-deadzoned snapshots of every connected SDL2 game controller.
    pub fn read_pads(&self) -> Vec<SdlPadSnapshot> {
        let mut out = Vec::with_capacity(self.controllers.len());
        unsafe {
            for &ctrl in &self.controllers {
                let name_ptr = (self.sdl.SDL_GameControllerName)(ctrl);
                let name = if name_ptr.is_null() {
                    "SDL GameController".to_string()
                } else {
                    CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
                };
                let mut buttons = [false; 15];
                for (i, slot) in buttons.iter_mut().enumerate() {
                    *slot = (self.sdl.SDL_GameControllerGetButton)(ctrl, i as c_int) != 0;
                }
                let mut axes = [0.0f32; 6];
                for (i, slot) in axes.iter_mut().enumerate() {
                    let raw = (self.sdl.SDL_GameControllerGetAxis)(ctrl, i as c_int) as f32;
                    *slot = if i >= 4 {
                        (raw / 32767.0).clamp(0.0, 1.0)
                    } else if raw < 0.0 {
                        (raw / 32768.0).clamp(-1.0, 0.0)
                    } else {
                        (raw / 32767.0).clamp(0.0, 1.0)
                    };
                }
                out.push(SdlPadSnapshot {
                    name,
                    buttons,
                    axes,
                });
            }
        }
        out
    }

    pub fn gl_get_proc_address(&self, name: &str) -> *const c_void {
        let Ok(cname) = CString::new(name) else {
            return std::ptr::null();
        };
        unsafe { (self.sdl.SDL_GL_GetProcAddress)(cname.as_ptr()) }
    }

    pub fn is_vulkan(&self) -> bool {
        self.gl_ctx.is_null()
    }

    pub fn vulkan_instance_extensions(&self) -> Result<Vec<CString>, String> {
        let f = self.sdl.SDL_Vulkan_GetInstanceExtensions.ok_or_else(|| {
            "SDL2 build does not export SDL_Vulkan_GetInstanceExtensions".to_string()
        })?;
        let mut count: std::os::raw::c_uint = 0;
        unsafe {
            if f(self.window, &mut count, std::ptr::null_mut()) == 0 {
                return Err(format!(
                    "SDL_Vulkan_GetInstanceExtensions(count) failed: {}",
                    get_error(&self.sdl)
                ));
            }
            let mut ptrs = vec![std::ptr::null::<c_char>(); count as usize];
            if count > 0 && f(self.window, &mut count, ptrs.as_mut_ptr()) == 0 {
                return Err(format!(
                    "SDL_Vulkan_GetInstanceExtensions(names) failed: {}",
                    get_error(&self.sdl)
                ));
            }
            Ok(ptrs
                .into_iter()
                .filter(|p| !p.is_null())
                .map(|p| CStr::from_ptr(p).to_owned())
                .collect())
        }
    }

    /// Create a `VkSurfaceKHR` (returned as raw `u64` handle) for a Vulkan instance pointer.
    ///
    /// # Safety
    /// `instance` must be a valid `VkInstance` created with the extensions returned by
    /// [`Self::vulkan_instance_extensions`].
    pub unsafe fn create_vulkan_surface(&self, instance: *mut c_void) -> Result<u64, String> {
        let f = self
            .sdl
            .SDL_Vulkan_CreateSurface
            .ok_or_else(|| "SDL2 build does not export SDL_Vulkan_CreateSurface".to_string())?;
        let mut surface: u64 = 0;
        if f(self.window, instance, &mut surface) == 0 || surface == 0 {
            return Err(format!(
                "SDL_Vulkan_CreateSurface failed: {}",
                get_error(&self.sdl)
            ));
        }
        Ok(surface)
    }

    pub fn drawable_size(&self) -> (i32, i32) {
        let mut w = 0;
        let mut h = 0;
        unsafe {
            if self.gl_ctx.is_null() {
                if let Some(f) = self.sdl.SDL_Vulkan_GetDrawableSize {
                    f(self.window, &mut w, &mut h);
                }
            } else {
                (self.sdl.SDL_GL_GetDrawableSize)(self.window, &mut w, &mut h);
            }
        }
        (w.max(1), h.max(1))
    }

    pub fn set_title(&self, title: &str) {
        if let Ok(c) = CString::new(title) {
            unsafe {
                (self.sdl.SDL_SetWindowTitle)(self.window, c.as_ptr());
            }
        }
    }

    pub fn set_relative_mouse(&self, enabled: bool) {
        unsafe {
            let _ = (self.sdl.SDL_SetRelativeMouseMode)(i32::from(enabled));
        }
    }

    pub fn show_cursor(&self, show: bool) {
        unsafe {
            let _ = (self.sdl.SDL_ShowCursor)(i32::from(show));
        }
    }

    pub fn swap(&self) {
        if !self.gl_ctx.is_null() {
            unsafe {
                (self.sdl.SDL_GL_SwapWindow)(self.window);
            }
        }
    }

    pub fn poll_event(&self) -> Option<SdlEvent> {
        let mut raw = SdlEventRaw::default();
        let has = unsafe { (self.sdl.SDL_PollEvent)(&mut raw) };
        if has != 0 {
            Some(raw.decode())
        } else {
            None
        }
    }

    pub fn key_down(&self, scancode: usize) -> bool {
        let mut num = 0;
        unsafe {
            let ptr = (self.sdl.SDL_GetKeyboardState)(&mut num);
            if ptr.is_null() || scancode >= num as usize {
                return false;
            }
            *ptr.add(scancode) != 0
        }
    }

    /// Borrow SDL's current keyboard state slice (indexed by `SCANCODE_*`).
    pub fn keyboard_state(&self) -> &[u8] {
        let mut num = 0;
        unsafe {
            let ptr = (self.sdl.SDL_GetKeyboardState)(&mut num);
            if ptr.is_null() || num <= 0 {
                &[]
            } else {
                std::slice::from_raw_parts(ptr, num as usize)
            }
        }
    }

    /// Combined stick axis across all connected controllers with a `0.15` dead zone.
    pub fn controller_axis(&self, axis: c_int) -> f32 {
        let best = self.controller_axis_raw(axis);
        if best.abs() < 0.15 {
            0.0
        } else {
            best
        }
    }

    /// Combined stick axis across all connected controllers without applying a dead zone.
    pub fn controller_axis_raw(&self, axis: c_int) -> f32 {
        let mut best = 0.0f32;
        unsafe {
            for &ctrl in &self.controllers {
                let raw = (self.sdl.SDL_GameControllerGetAxis)(ctrl, axis) as f32 / 32767.0;
                if raw.abs() > best.abs() {
                    best = raw;
                }
            }
        }
        best.clamp(-1.0, 1.0)
    }

    /// Read analog trigger axis normalized to `0.0..=1.0` with a `0.15` dead zone.
    pub fn controller_trigger(&self, axis: c_int) -> f32 {
        let mut best = 0.0f32;
        unsafe {
            for &ctrl in &self.controllers {
                let raw =
                    ((self.sdl.SDL_GameControllerGetAxis)(ctrl, axis) as f32 / 32767.0).max(0.0);
                if raw > best {
                    best = raw;
                }
            }
        }
        if best < 0.15 {
            0.0
        } else {
            best.clamp(0.0, 1.0)
        }
    }

    pub fn controller_button(&self, button: c_int) -> bool {
        unsafe {
            for &ctrl in &self.controllers {
                if (self.sdl.SDL_GameControllerGetButton)(ctrl, button) != 0 {
                    return true;
                }
            }
        }
        false
    }

    pub fn now_seconds(&self) -> f64 {
        unsafe {
            let cnt = (self.sdl.SDL_GetPerformanceCounter)() as f64;
            let freq = (self.sdl.SDL_GetPerformanceFrequency)().max(1) as f64;
            cnt / freq
        }
    }

    pub fn delay_ms(&self, ms: u32) {
        unsafe {
            (self.sdl.SDL_Delay)(ms);
        }
    }

    /// Initialize SDL's audio subsystem and open a stereo S16 output device.
    /// Returns `None` gracefully if no audio backend is available.
    pub fn open_audio_device(&self, freq: i32, channels: u8, samples: u16) -> Option<u32> {
        unsafe {
            if (self.sdl.SDL_InitSubSystem)(SDL_INIT_AUDIO) != 0 {
                return None;
            }
            let desired = SdlAudioSpec {
                freq,
                format: AUDIO_S16LSB,
                channels,
                samples,
                ..Default::default()
            };
            let mut obtained = SdlAudioSpec::default();
            let dev =
                (self.sdl.SDL_OpenAudioDevice)(std::ptr::null(), 0, &desired, &mut obtained, 0);
            if dev == 0 {
                return None;
            }
            (self.sdl.SDL_PauseAudioDevice)(dev, 0);
            Some(dev)
        }
    }

    pub fn queue_audio(&self, dev: u32, pcm_i16: &[i16]) {
        if dev == 0 || pcm_i16.is_empty() {
            return;
        }
        unsafe {
            let _ = (self.sdl.SDL_QueueAudio)(
                dev,
                pcm_i16.as_ptr() as *const c_void,
                std::mem::size_of_val(pcm_i16) as u32,
            );
        }
    }

    pub fn queued_audio_bytes(&self, dev: u32) -> u32 {
        if dev == 0 {
            return 0;
        }
        unsafe { (self.sdl.SDL_GetQueuedAudioSize)(dev) }
    }

    pub fn clear_queued_audio(&self, dev: u32) {
        if dev != 0 {
            unsafe {
                (self.sdl.SDL_ClearQueuedAudio)(dev);
            }
        }
    }

    pub fn close_audio_device(&self, dev: u32) {
        if dev != 0 {
            unsafe {
                (self.sdl.SDL_CloseAudioDevice)(dev);
            }
        }
    }
}

impl Drop for SdlWindow {
    fn drop(&mut self) {
        unsafe {
            for ctrl in self.controllers.drain(..) {
                (self.sdl.SDL_GameControllerClose)(ctrl);
            }
            if !self.gl_ctx.is_null() {
                (self.sdl.SDL_GL_DeleteContext)(self.gl_ctx);
            }
            if !self.window.is_null() {
                (self.sdl.SDL_DestroyWindow)(self.window);
            }
            (self.sdl.SDL_Quit)();
        }
    }
}

unsafe fn get_error(sdl: &SdlTable) -> String {
    let p = (sdl.SDL_GetError)();
    if p.is_null() {
        "unknown SDL error".to_string()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scancode_to_ascii_maps_letters_and_digits() {
        assert_eq!(scancode_to_ascii(SCANCODE_A, false), Some('a'));
        assert_eq!(scancode_to_ascii(SCANCODE_Z, true), Some('Z'));
        assert_eq!(scancode_to_ascii(SCANCODE_0, false), Some('0'));
        assert_eq!(scancode_to_ascii(SCANCODE_MINUS, true), Some('_'));
        assert_eq!(scancode_to_ascii(SCANCODE_ESCAPE, false), None);
    }

    #[test]
    fn decode_raw_mouse_wheel_and_key_events() {
        let mut raw = SdlEventRaw::default();
        raw.bytes[0..4].copy_from_slice(&SDL_MOUSEWHEEL.to_ne_bytes());
        raw.bytes[16..20].copy_from_slice(&(-1i32).to_ne_bytes());
        raw.bytes[20..24].copy_from_slice(&3i32.to_ne_bytes());
        assert_eq!(raw.decode(), SdlEvent::MouseWheel { x: -1, y: 3 });

        let mut key = SdlEventRaw::default();
        key.bytes[0..4].copy_from_slice(&SDL_KEYDOWN.to_ne_bytes());
        key.bytes[13] = 1;
        key.bytes[16..20].copy_from_slice(&(SCANCODE_W as u32).to_ne_bytes());
        assert_eq!(
            key.decode(),
            SdlEvent::KeyDown {
                scancode: SCANCODE_W,
                repeat: true
            }
        );
    }
}
