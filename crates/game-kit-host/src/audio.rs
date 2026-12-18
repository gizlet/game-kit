//! Pure-Rust software PCM audio mixer with zero-dependency WAV PCM decoding,
//! optional Ogg Vorbis (`lewton`), optional streaming MP3 (`nanomp3`), and an
//! extensible [`PcmSource`] trait so games can plug in custom codecs (such as
//! PS2 ADPCM) without modifying `game-kit`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};

#[cfg(feature = "sdl")]
use crate::sdl::SdlWindow;

pub const OUTPUT_SAMPLE_RATE: u32 = 44_100;
pub const OUTPUT_CHANNELS: usize = 2;
/// Target queued audio cushion (~166 ms of 44.1 kHz stereo S16 ≈ 29 KiB).
#[cfg(feature = "sdl")]
const TARGET_QUEUED_BYTES: u32 = OUTPUT_SAMPLE_RATE * (OUTPUT_CHANNELS as u32) * 2 / 6;
#[cfg(feature = "sdl")]
const MIX_FRAMES_PER_CHUNK: usize = 1024;

/// Decoded PCM clip normalized to `OUTPUT_SAMPLE_RATE` stereo `i16`.
#[derive(Clone, Debug)]
pub struct AudioClip {
    pub samples: Vec<i16>,
}

impl AudioClip {
    /// Duration of this stereo 44.1 kHz clip in seconds.
    pub fn duration_secs(&self) -> f32 {
        (self.samples.len() / OUTPUT_CHANNELS) as f32 / (OUTPUT_SAMPLE_RATE as f32)
    }
}

/// Extensible streaming PCM source producing interleaved `OUTPUT_SAMPLE_RATE` stereo `i16`.
///
/// Games with proprietary codecs (e.g. PS2 ADPCM, FMOD banks, streaming archives)
/// implement this trait and pass `Box<dyn PcmSource + Send>` to [`AudioMixer::play_music_source`].
pub trait PcmSource: Send {
    /// Fill `out` with interleaved stereo `i16` samples (`out.len()` is even).
    /// Returns the number of `i16` samples written (always even). `0` signals EOF or underrun.
    fn read_stereo_i16(&mut self, out: &mut [i16]) -> usize;

    /// Returns `true` once the stream has permanently ended.
    fn is_finished(&self) -> bool;

    /// Optional human-readable label (e.g. file stem of the active track).
    fn current_label(&self) -> Option<String> {
        None
    }

    /// Optional hook to update looping flag on an in-flight stream.
    fn set_looping(&mut self, _looping: bool) {}
}

/// Equal-power cosine crossfade gains `(outgoing_gain, incoming_gain)` for `t in [0, 1]`.
pub fn compute_crossfade_gains(t: f32) -> (f32, f32) {
    let u = t.clamp(0.0, 1.0);
    let angle = u * std::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

/// Pure-Rust RIFF/WAVE PCM decoder (8/16/24-bit uncompressed PCM, 1 or 2 channels),
/// resampled to 44.1 kHz stereo `i16`.
pub fn decode_wav_pcm(bytes: &[u8]) -> Result<AudioClip, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid WAV header".into());
    }

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm_data: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_len).min(bytes.len());
        let chunk = &bytes[pos..end];

        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
        } else if id == b"data" {
            pcm_data = Some(chunk);
        }

        pos = end + (chunk_len & 1);
    }

    if audio_format != 1 {
        return Err(format!(
            "unsupported WAV format tag {audio_format} (expected PCM=1)"
        ));
    }
    if channels == 0 || channels > 2 || sample_rate == 0 {
        return Err(format!(
            "unsupported WAV channels={channels} sample_rate={sample_rate}"
        ));
    }
    let data = pcm_data.ok_or_else(|| "WAV missing data chunk".to_string())?;

    let mut src_stereo: Vec<i16> = Vec::new();
    match bits_per_sample {
        8 => {
            let step = channels as usize;
            let frames = data.len() / step;
            src_stereo.reserve(frames * 2);
            for f in 0..frames {
                let l = ((data[f * step] as i16) - 128) << 8;
                let r = if channels == 2 {
                    ((data[f * step + 1] as i16) - 128) << 8
                } else {
                    l
                };
                src_stereo.push(l);
                src_stereo.push(r);
            }
        }
        16 => {
            let step = (channels as usize) * 2;
            let frames = data.len() / step;
            src_stereo.reserve(frames * 2);
            for f in 0..frames {
                let o = f * step;
                let l = i16::from_le_bytes([data[o], data[o + 1]]);
                let r = if channels == 2 {
                    i16::from_le_bytes([data[o + 2], data[o + 3]])
                } else {
                    l
                };
                src_stereo.push(l);
                src_stereo.push(r);
            }
        }
        24 => {
            let step = (channels as usize) * 3;
            let frames = data.len() / step;
            src_stereo.reserve(frames * 2);
            for f in 0..frames {
                let o = f * step;
                let l = i16::from_le_bytes([data[o + 1], data[o + 2]]);
                let r = if channels == 2 {
                    i16::from_le_bytes([data[o + 4], data[o + 5]])
                } else {
                    l
                };
                src_stereo.push(l);
                src_stereo.push(r);
            }
        }
        _ => return Err(format!("unsupported WAV bit depth {bits_per_sample}")),
    }

    let samples = resample_stereo(&src_stereo, sample_rate, OUTPUT_SAMPLE_RATE);
    Ok(AudioClip { samples })
}

/// Pure-Rust Ogg Vorbis decoder (`lewton`) normalizing `.ogg` clips to 44.1 kHz stereo `i16`.
#[cfg(feature = "audio-ogg")]
pub fn decode_ogg_vorbis(bytes: &[u8]) -> Result<AudioClip, String> {
    if bytes.len() < 4 || &bytes[0..4] != b"OggS" {
        return Err("invalid OggS header".into());
    }
    let mut reader = lewton::inside_ogg::OggStreamReader::new(std::io::Cursor::new(bytes))
        .map_err(|e| format!("ogg vorbis header error: {e}"))?;
    let sample_rate = reader.ident_hdr.audio_sample_rate.max(8000);
    let channels = (reader.ident_hdr.audio_channels as usize).max(1);

    let mut src_stereo: Vec<i16> = Vec::new();
    while let Some(pck) = reader
        .read_dec_packet_itl()
        .map_err(|e| format!("ogg vorbis decode error: {e}"))?
    {
        if pck.is_empty() {
            continue;
        }
        if channels == 1 {
            src_stereo.reserve(pck.len() * 2);
            for s in pck {
                src_stereo.push(s);
                src_stereo.push(s);
            }
        } else {
            let frames = pck.len() / channels;
            src_stereo.reserve(frames * 2);
            for f in 0..frames {
                let o = f * channels;
                src_stereo.push(pck[o]);
                src_stereo.push(pck[o + 1]);
            }
        }
    }

    let samples = resample_stereo(&src_stereo, sample_rate, OUTPUT_SAMPLE_RATE);
    Ok(AudioClip { samples })
}

/// Auto-detect and decode Ogg Vorbis (`OggS`) or WAV (`RIFF`) bytes into 44.1 kHz stereo PCM.
pub fn decode_audio_auto(bytes: &[u8]) -> Result<AudioClip, String> {
    #[cfg(feature = "audio-ogg")]
    if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        return decode_ogg_vorbis(bytes);
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"RIFF" {
        return decode_wav_pcm(bytes);
    }
    Err("unrecognized audio header (expected OggS or RIFF)".into())
}

/// Linear-interpolation stereo resampler (`interleaved [L, R, L, R, ...]`).
pub fn resample_stereo(src: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    let src_frames = src.len() / 2;
    if src_frames == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return src.to_vec();
    }
    let dst_frames =
        (((src_frames as u64) * (dst_rate as u64)) / (src_rate as u64)).max(1) as usize;
    let ratio = (src_rate as f64) / (dst_rate as f64);
    let mut out = Vec::with_capacity(dst_frames * 2);
    for i in 0..dst_frames {
        let pos = (i as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(src_frames - 1);
        let idx1 = (idx0 + 1).min(src_frames - 1);
        let frac = (pos - idx0 as f64) as f32;
        let l0 = src[idx0 * 2] as f32;
        let r0 = src[idx0 * 2 + 1] as f32;
        let l1 = src[idx1 * 2] as f32;
        let r1 = src[idx1 * 2 + 1] as f32;
        out.push((l0 + (l1 - l0) * frac).round().clamp(-32768.0, 32767.0) as i16);
        out.push((r0 + (r1 - r0) * frac).round().clamp(-32768.0, 32767.0) as i16);
    }
    out
}

/// Probe an MP3 file using pure-Rust `nanomp3`, verifying that it opens and decodes PCM samples.
/// Returns `(sample_rate, channels, initial_pcm_samples)`.
#[cfg(feature = "audio-mp3")]
pub fn probe_mp3_file(path: &Path) -> Result<(u32, usize, usize), String> {
    let file = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut reader = nanomp3::Reader::<_, i16>::new(std::io::BufReader::new(file))
        .map_err(|e| format!("nanomp3 open {}: {e:?}", path.display()))?;
    let sr = reader.sample_rate().max(8000);
    let ch = reader
        .channels()
        .map(|c| c.num() as usize)
        .unwrap_or(2)
        .clamp(1, 2);
    let mut buf = [0i16; 2048];
    let n = reader
        .read(&mut buf)
        .map_err(|e| format!("nanomp3 read {}: {e:?}", path.display()))?;
    Ok((sr, ch, n))
}

/// Streaming MP3 playlist backed by `nanomp3`.
#[cfg(feature = "audio-mp3")]
pub struct Mp3PlaylistSource {
    tracks: Vec<PathBuf>,
    track_idx: usize,
    reader: nanomp3::Reader<std::io::BufReader<std::fs::File>, i16>,
    sample_rate: u32,
    channels: usize,
    pending: Vec<i16>,
    pending_pos: usize,
    looping: bool,
    finished: bool,
}

#[cfg(feature = "audio-mp3")]
impl Mp3PlaylistSource {
    fn open_single(
        path: &Path,
    ) -> Option<(
        nanomp3::Reader<std::io::BufReader<std::fs::File>, i16>,
        u32,
        usize,
    )> {
        let file = std::fs::File::open(path).ok()?;
        let reader = nanomp3::Reader::<_, i16>::new(std::io::BufReader::new(file)).ok()?;
        let sample_rate = reader.sample_rate().max(8000);
        let channels = reader.channels()?.num() as usize;
        Some((reader, sample_rate, channels.clamp(1, 2)))
    }

    pub fn open(tracks: Vec<PathBuf>, looping: bool) -> Option<Self> {
        let tracks: Vec<PathBuf> = tracks.into_iter().filter(|p| p.is_file()).collect();
        if tracks.is_empty() {
            return None;
        }
        for (idx, p) in tracks.iter().enumerate() {
            if let Some((reader, sample_rate, channels)) = Self::open_single(p) {
                return Some(Self {
                    tracks,
                    track_idx: idx,
                    reader,
                    sample_rate,
                    channels,
                    pending: Vec::new(),
                    pending_pos: 0,
                    looping,
                    finished: false,
                });
            }
        }
        None
    }

    fn advance_track(&mut self) -> bool {
        if !self.looping && self.track_idx + 1 >= self.tracks.len() {
            self.finished = true;
            return false;
        }
        if self.tracks.len() <= 1 {
            return self.reader.seek(0).is_ok();
        }
        for step in 1..=self.tracks.len() {
            let next_idx = (self.track_idx + step) % self.tracks.len();
            if !self.looping && next_idx <= self.track_idx {
                self.finished = true;
                return false;
            }
            if let Some((reader, sr, ch)) = Self::open_single(&self.tracks[next_idx]) {
                self.track_idx = next_idx;
                self.reader = reader;
                self.sample_rate = sr;
                self.channels = ch;
                return true;
            }
        }
        self.finished = true;
        false
    }
}

#[cfg(feature = "audio-mp3")]
impl PcmSource for Mp3PlaylistSource {
    fn read_stereo_i16(&mut self, out: &mut [i16]) -> usize {
        if self.finished {
            return 0;
        }
        let target = out.len() & !1;
        let mut out_idx = 0usize;
        while out_idx < target {
            if self.pending_pos >= self.pending.len() {
                let mut raw = [0i16; 4096];
                let n = match self.reader.read(&mut raw) {
                    Ok(0) => {
                        if !self.advance_track() {
                            break;
                        }
                        match self.reader.read(&mut raw) {
                            Ok(m) if m > 0 => m,
                            _ => break,
                        }
                    }
                    Ok(n) => n,
                    Err(_) => break,
                };
                let stereo = if self.channels == 1 {
                    let mut st = Vec::with_capacity(n * 2);
                    for &s in &raw[..n] {
                        st.push(s);
                        st.push(s);
                    }
                    st
                } else {
                    raw[..n].to_vec()
                };
                self.pending = resample_stereo(&stereo, self.sample_rate, OUTPUT_SAMPLE_RATE);
                self.pending_pos = 0;
                if self.pending.is_empty() {
                    break;
                }
            }
            let avail = (self.pending.len() - self.pending_pos).min(target - out_idx);
            out[out_idx..out_idx + avail]
                .copy_from_slice(&self.pending[self.pending_pos..self.pending_pos + avail]);
            self.pending_pos += avail;
            out_idx += avail;
        }
        out_idx
    }

    fn is_finished(&self) -> bool {
        self.finished
    }

    fn current_label(&self) -> Option<String> {
        self.tracks
            .get(self.track_idx)?
            .file_stem()?
            .to_str()
            .map(ToString::to_string)
    }

    fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }
}

struct ActiveVoice {
    samples: Vec<i16>,
    cursor: usize,
    gain: f32,
}

struct MusicSlot {
    source: Box<dyn PcmSource + Send>,
    gain: f32,
    fade_in: f32,
    fade_in_secs: f32,
    scratch: Vec<i16>,
}

impl MusicSlot {
    fn new(source: Box<dyn PcmSource + Send>, gain: f32, fade_in_secs: f32) -> Self {
        Self {
            source,
            gain: gain.clamp(0.0, 1.0),
            fade_in: if fade_in_secs <= 0.001 { 1.0 } else { 0.0 },
            fade_in_secs: fade_in_secs.max(0.01),
            scratch: Vec::new(),
        }
    }

    fn is_finished(&self) -> bool {
        self.source.is_finished()
    }

    fn mix_into(&mut self, accum: &mut [i32], extra_gain: f32) {
        if self.source.is_finished() || accum.is_empty() {
            return;
        }
        if self.scratch.len() < accum.len() {
            self.scratch.resize(accum.len(), 0);
        }
        let n = self
            .source
            .read_stereo_i16(&mut self.scratch[..accum.len()]);
        let fade_step = 1.0
            / (OUTPUT_SAMPLE_RATE as f32 * self.fade_in_secs.max(0.01) * OUTPUT_CHANNELS as f32);
        let base_gain = self.gain * extra_gain;
        for (dst, &sample) in accum[..n].iter_mut().zip(&self.scratch[..n]) {
            self.fade_in = (self.fade_in + fade_step).min(1.0);
            *dst += (sample as f32 * base_gain * self.fade_in) as i32;
        }
    }
}

/// Non-blocking software audio mixer supporting up to 8 concurrent SFX voices,
/// one exclusive voice/dialogue channel (with automatic music ducking), and
/// smooth dual-stream equal-power music crossfading.
///
/// Gracefully acts as a headless no-op when created with [`AudioMixer::disabled`].
pub struct AudioMixer {
    device: Option<u32>,
    muted: bool,
    master_volume: f32,
    music_volume: f32,
    music_ducking: f32,
    music_target_ducking: f32,
    crossfade_secs: f32,
    max_sfx_voices: usize,
    clip_cache: HashMap<String, Option<AudioClip>>,
    voices: Vec<ActiveVoice>,
    dialogue_voice: Option<ActiveVoice>,
    music: Option<MusicSlot>,
    fading_music: Option<(MusicSlot, f32, f32)>,
    pending_music: Option<Receiver<Option<MusicSlot>>>,
    active_music_path: Option<PathBuf>,
}

impl AudioMixer {
    pub fn disabled() -> Self {
        Self::with_device(None)
    }

    #[cfg(feature = "sdl")]
    pub fn try_open(window: &SdlWindow) -> Self {
        let dev = window.open_audio_device(OUTPUT_SAMPLE_RATE as i32, OUTPUT_CHANNELS as u8, 2048);
        Self::with_device(dev)
    }

    fn with_device(device: Option<u32>) -> Self {
        Self {
            device,
            muted: false,
            master_volume: 1.0,
            music_volume: 0.8,
            music_ducking: 1.0,
            music_target_ducking: 1.0,
            crossfade_secs: 1.2,
            max_sfx_voices: 8,
            clip_cache: HashMap::new(),
            voices: Vec::new(),
            dialogue_voice: None,
            music: None,
            fading_music: None,
            pending_music: None,
            active_music_path: None,
        }
    }

    pub fn set_master_volume(&mut self, vol: f32) {
        self.master_volume = vol.clamp(0.0, 1.0);
    }

    pub fn master_volume(&self) -> f32 {
        self.master_volume
    }

    pub fn set_music_volume(&mut self, vol: f32) {
        self.music_volume = vol.clamp(0.0, 1.0);
    }

    pub fn music_volume(&self) -> f32 {
        self.music_volume
    }

    pub fn set_music_ducking(&mut self, duck: f32) {
        self.music_target_ducking = duck.clamp(0.0, 1.0);
    }

    pub fn music_ducking(&self) -> f32 {
        self.music_ducking
    }

    pub fn set_crossfade_secs(&mut self, secs: f32) {
        self.crossfade_secs = secs.clamp(0.0, 8.0);
    }

    pub fn crossfade_secs(&self) -> f32 {
        self.crossfade_secs
    }

    pub fn set_max_sfx_voices(&mut self, max: usize) {
        self.max_sfx_voices = max.max(1);
    }

    pub fn is_active(&self) -> bool {
        self.device.is_some()
    }

    pub fn is_muted(&self) -> bool {
        self.muted
    }

    #[cfg(feature = "sdl")]
    pub fn toggle_mute(&mut self, window: &SdlWindow) {
        self.muted = !self.muted;
        if self.muted {
            if let Some(dev) = self.device {
                window.clear_queued_audio(dev);
            }
        }
    }

    /// Begin crossfading to an arbitrary caller-provided [`PcmSource`].
    pub fn play_music_source(
        &mut self,
        source: Box<dyn PcmSource + Send>,
        gain: f32,
        crossfade_secs: f32,
        tag_path: Option<PathBuf>,
    ) {
        let fade = crossfade_secs.clamp(0.0, 8.0);
        self.active_music_path = tag_path;
        self.pending_music = None;
        if let Some(prev) = self.music.take() {
            if fade > 0.02 && !prev.is_finished() {
                self.fading_music = Some((prev, 0.0, fade));
            }
        }
        self.music = Some(MusicSlot::new(source, gain, fade.max(0.01)));
    }

    /// Open a streaming MP3 track on a background thread and equal-power crossfade into it.
    /// Skips reopening if `path` is already playing or opening.
    #[cfg(feature = "audio-mp3")]
    pub fn play_music_file(&mut self, path: &Path, gain: f32, crossfade_secs: f32, looping: bool) {
        let gain = gain.clamp(0.0, 1.0);
        let fade = crossfade_secs.clamp(0.0, 8.0);
        if self.active_music_path.as_deref() == Some(path)
            && (self.music.as_ref().is_some_and(|m| !m.is_finished())
                || self.pending_music.is_some())
        {
            if let Some(m) = &mut self.music {
                m.gain = gain;
                m.source.set_looping(looping);
            }
            return;
        }
        self.active_music_path = Some(path.to_path_buf());
        self.pending_music = None;
        if let Some(prev) = self.music.take() {
            if fade > 0.02 && !prev.is_finished() {
                self.fading_music = Some((prev, 0.0, fade));
            }
        }
        if self.device.is_none() || !path.is_file() {
            return;
        }
        let owned = path.to_path_buf();
        let (tx, rx) = mpsc::channel();
        self.pending_music = Some(rx);
        let _ = std::thread::Builder::new()
            .name("game-kit-music-open".into())
            .spawn(move || {
                let slot = Mp3PlaylistSource::open(vec![owned], looping)
                    .map(|src| MusicSlot::new(Box::new(src), gain, fade.max(0.15)));
                let _ = tx.send(slot);
            });
    }

    #[cfg(feature = "audio-mp3")]
    pub fn start_music_playlist(&mut self, paths: Vec<PathBuf>, gain: f32) {
        self.active_music_path = None;
        self.pending_music = None;
        if let Some(prev) = self.music.take() {
            if self.crossfade_secs > 0.02 && !prev.is_finished() {
                self.fading_music = Some((prev, 0.0, self.crossfade_secs.min(0.8)));
            }
        }
        if self.device.is_none() {
            return;
        }
        if let Some(src) = Mp3PlaylistSource::open(paths, true) {
            self.music = Some(MusicSlot::new(Box::new(src), gain, 0.55));
        }
    }

    pub fn fade_out_music(&mut self, crossfade_secs: f32) {
        self.active_music_path = None;
        self.pending_music = None;
        let fade = crossfade_secs.clamp(0.0, 8.0);
        if let Some(prev) = self.music.take() {
            if fade > 0.02 && !prev.is_finished() {
                self.fading_music = Some((prev, 0.0, fade));
            }
        }
    }

    pub fn stop_music(&mut self) {
        self.music = None;
        self.fading_music = None;
        self.pending_music = None;
        self.active_music_path = None;
    }

    pub fn current_music_path(&self) -> Option<&Path> {
        self.active_music_path.as_deref()
    }

    pub fn current_music_label(&self) -> Option<String> {
        self.music.as_ref().and_then(|m| m.source.current_label())
    }

    pub fn is_music_finished(&self) -> bool {
        if self.pending_music.is_some() {
            return false;
        }
        self.music.as_ref().is_some_and(MusicSlot::is_finished)
    }

    /// Play a decoded clip on the exclusive voice/dialogue channel (replaces any previous line).
    pub fn play_voice_clip(&mut self, clip: AudioClip, gain: f32) {
        if self.device.is_none() || self.muted || clip.samples.is_empty() {
            return;
        }
        self.dialogue_voice = Some(ActiveVoice {
            samples: clip.samples,
            cursor: 0,
            gain: gain.clamp(0.0, 1.5),
        });
    }

    /// Queue a decoded clip on the voice channel even when headless (useful for tests/offline mixing).
    pub fn push_voice_clip_unchecked(&mut self, clip: AudioClip, gain: f32) {
        if clip.samples.is_empty() {
            return;
        }
        self.dialogue_voice = Some(ActiveVoice {
            samples: clip.samples,
            cursor: 0,
            gain: gain.clamp(0.0, 1.5),
        });
    }

    pub fn stop_voice(&mut self) {
        self.dialogue_voice = None;
    }

    pub fn is_voice_playing(&self) -> bool {
        self.dialogue_voice.is_some()
    }

    pub fn voice_elapsed_secs(&self) -> Option<f32> {
        let dv = self.dialogue_voice.as_ref()?;
        Some((dv.cursor / OUTPUT_CHANNELS) as f32 / (OUTPUT_SAMPLE_RATE as f32))
    }

    pub fn voice_duration_secs(&self) -> Option<f32> {
        let dv = self.dialogue_voice.as_ref()?;
        Some((dv.samples.len() / OUTPUT_CHANNELS) as f32 / (OUTPUT_SAMPLE_RATE as f32))
    }

    /// Play a one-shot decoded clip on the SFX pool when an audio device is open and unmuted.
    pub fn play_clip(&mut self, clip: AudioClip, gain: f32) {
        if self.device.is_none() || self.muted || clip.samples.is_empty() {
            return;
        }
        self.push_clip_unchecked(clip, gain);
    }

    /// Queue a one-shot clip onto the SFX pool even when headless (useful for tests/offline mixing).
    pub fn push_clip_unchecked(&mut self, clip: AudioClip, gain: f32) {
        if clip.samples.is_empty() || self.voices.len() >= self.max_sfx_voices {
            return;
        }
        self.voices.push(ActiveVoice {
            samples: clip.samples,
            cursor: 0,
            gain: gain.clamp(0.0, 1.5),
        });
    }

    pub fn active_sfx_count(&self) -> usize {
        self.voices.len()
    }

    /// Play a cached one-shot clip keyed by `cache_key`, calling `loader` on cache miss.
    pub fn play_cached_with<F>(&mut self, cache_key: &str, gain: f32, loader: F)
    where
        F: FnOnce() -> Option<AudioClip>,
    {
        if self.device.is_none() || self.muted {
            return;
        }
        if !self.clip_cache.contains_key(cache_key) {
            self.clip_cache.insert(cache_key.to_string(), loader());
        }
        if let Some(Some(clip)) = self.clip_cache.get(cache_key) {
            if self.voices.len() < self.max_sfx_voices {
                self.voices.push(ActiveVoice {
                    samples: clip.samples.clone(),
                    cursor: 0,
                    gain: gain.clamp(0.0, 1.5),
                });
            }
        }
    }

    /// Pump mixed audio into SDL2's playback queue (call once per frame).
    #[cfg(feature = "sdl")]
    pub fn pump(&mut self, window: &SdlWindow) {
        let Some(dev) = self.device else {
            return;
        };
        if self.muted {
            self.voices.clear();
            self.dialogue_voice = None;
            return;
        }

        self.poll_pending_music();
        while window.queued_audio_bytes(dev) < TARGET_QUEUED_BYTES {
            if self.voices.is_empty()
                && self.dialogue_voice.is_none()
                && self.music.is_none()
                && self.fading_music.is_none()
            {
                break;
            }
            let buf = self.mix_chunk(MIX_FRAMES_PER_CHUNK);
            if buf.is_empty() {
                break;
            }
            window.queue_audio(dev, &buf);
        }
    }

    pub fn poll_pending_music(&mut self) {
        if let Some(rx) = &self.pending_music {
            match rx.try_recv() {
                Ok(slot) => {
                    self.music = slot;
                    self.pending_music = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending_music = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    /// Mix `frames` stereo frames (`frames * 2` interleaved `i16` samples) and advance all voices.
    pub fn mix_chunk(&mut self, frames: usize) -> Vec<i16> {
        let total = frames * OUTPUT_CHANNELS;
        let mut accum = vec![0i32; total];
        let master = self.master_volume.clamp(0.0, 1.0);
        let chunk_secs = (frames as f32) / (OUTPUT_SAMPLE_RATE as f32);

        let slew = (chunk_secs * 6.0).clamp(0.0, 1.0);
        self.music_ducking += (self.music_target_ducking - self.music_ducking) * slew;
        let voice_duck = if self.dialogue_voice.is_some() {
            0.35
        } else {
            1.0
        };
        let eff_duck = self.music_ducking.clamp(0.0, 1.0).min(voice_duck);
        let music_scale = master * self.music_volume.clamp(0.0, 1.0) * eff_duck;

        if let Some((mut out_slot, mut elapsed, dur)) = self.fading_music.take() {
            let t = (elapsed / dur.max(0.01)).clamp(0.0, 1.0);
            let (out_gain, _) = compute_crossfade_gains(t);
            if out_gain > 0.004 && !out_slot.is_finished() {
                out_slot.mix_into(&mut accum, music_scale * out_gain);
                elapsed += chunk_secs;
                if elapsed < dur && !out_slot.is_finished() {
                    self.fading_music = Some((out_slot, elapsed, dur));
                }
            }
        }
        if let Some(music) = &mut self.music {
            music.mix_into(&mut accum, music_scale);
        }

        if let Some(dv) = &mut self.dialogue_voice {
            let avail = dv.samples.len().saturating_sub(dv.cursor).min(total);
            let gain = dv.gain * master;
            for (dst, &sample) in accum[..avail]
                .iter_mut()
                .zip(&dv.samples[dv.cursor..dv.cursor + avail])
            {
                *dst += (sample as f32 * gain) as i32;
            }
            dv.cursor += avail;
            if dv.cursor >= dv.samples.len() {
                self.dialogue_voice = None;
            }
        }

        self.voices.retain_mut(|v| {
            let avail = v.samples.len().saturating_sub(v.cursor).min(total);
            let gain = v.gain * master;
            for (dst, &sample) in accum[..avail]
                .iter_mut()
                .zip(&v.samples[v.cursor..v.cursor + avail])
            {
                *dst += (sample as f32 * gain) as i32;
            }
            v.cursor += avail;
            v.cursor < v.samples.len()
        });

        accum
            .into_iter()
            .map(|s| s.clamp(i16::MIN as i32, i16::MAX as i32) as i16)
            .collect()
    }

    #[cfg(feature = "sdl")]
    pub fn shutdown(&mut self, window: &SdlWindow) {
        if let Some(dev) = self.device.take() {
            window.close_audio_device(dev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ConstSource {
        value: i16,
        remaining: usize,
    }

    impl PcmSource for ConstSource {
        fn read_stereo_i16(&mut self, out: &mut [i16]) -> usize {
            let n = out.len().min(self.remaining);
            out[..n].fill(self.value);
            self.remaining -= n;
            n
        }

        fn is_finished(&self) -> bool {
            self.remaining == 0
        }

        fn current_label(&self) -> Option<String> {
            Some("test-tone".into())
        }
    }

    fn make_pcm16_wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * (channels as u32) * 2;
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&(channels * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_pcm16_mono_decodes_and_resamples() {
        let wav = make_pcm16_wav(16_000, 1, &vec![10_000i16; 160]);
        let clip = decode_wav_pcm(&wav).unwrap();
        assert!((860..=900).contains(&clip.samples.len()));
        assert_eq!(clip.samples[0], 10_000);
        assert_eq!(clip.samples[1], 10_000);
    }

    #[test]
    fn mixer_clamps_and_supports_custom_pcm_source() {
        let mut mixer = AudioMixer::disabled();
        mixer.push_clip_unchecked(
            AudioClip {
                samples: vec![25_000; 16],
            },
            1.0,
        );
        mixer.push_clip_unchecked(
            AudioClip {
                samples: vec![25_000; 16],
            },
            1.0,
        );
        let mixed = mixer.mix_chunk(8);
        assert_eq!(mixed[0], i16::MAX);
        assert_eq!(mixer.active_sfx_count(), 0);

        mixer.set_music_volume(1.0);
        mixer.play_music_source(
            Box::new(ConstSource {
                value: 1000,
                remaining: 16,
            }),
            0.5,
            0.0,
            None,
        );
        assert_eq!(mixer.current_music_label().as_deref(), Some("test-tone"));
        let buf = mixer.mix_chunk(8);
        assert!(buf.iter().any(|&s| s > 0));
        assert!(mixer.is_music_finished());
    }
}
