//! Highlight series kept in the media cache (`<media cache>/Highlights/`), so the same file
//! imported into another project is not analysed twice. Same rules as `transcript_cache`: the whole
//! key is stored in the entry and compared on read; entries are written to a temporary file and
//! renamed; an entry that is too large, unreadable, of another version or key, or not sound
//! (non-finite numbers, too many samples, samples out of order) is a miss.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use filmcraft_cut_to_music::highlights::{ClipSeries, MAX_SAMPLES, Sample};
use filmcraft_project::MediaIdentity;
use serde::{Deserialize, Serialize};

/// The media cache subfolder that holds highlight features.
pub const FOLDER: &str = "Highlights";
/// Largest entry written and read back.
pub const MAX_ENTRY_BYTES: u64 = 64 << 20;
/// Format of an entry; an entry with another version is a miss.
const VERSION: u32 = 2;

/// What a cached analysis must match to be reused.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Key {
    /// The file's size and content fingerprint when it was analysed.
    pub identity: MediaIdentity,
    /// The item's duration in ticks.
    pub duration: i64,
    /// Frame sampling rate in thousandths of a frame per second.
    pub fps_milli: u32,
}

/// Private serde mirror of [`Sample`] (the maths crate stays serde-free): residual, residual share,
/// concentration, centre share, global motion, shift x and y, brightness, sharpness, audio dB,
/// onset, mean R, G and B. The time of sample `k` is `k / fps`.
type Stored = [f32; 14];

#[derive(Serialize)]
struct Entry<'a> {
    version: u32,
    key: &'a Key,
    duration_s: f64,
    samples: Vec<Stored>,
}

#[derive(Deserialize)]
struct StoredEntry {
    version: u32,
    key: Key,
    duration_s: f64,
    samples: Vec<Stored>,
}

/// `<media cache>/Highlights`.
pub fn dir(cache: &Path) -> PathBuf {
    cache.join(FOLDER)
}

fn file_name(key: &Key) -> Option<String> {
    let bytes = serde_json::to_vec(key).ok()?;
    let hash = crate::relink::fingerprint(bytes.len() as u64, &bytes, &[]);
    Some(format!("{:016x}-{hash:016x}.json", key.identity.fingerprint))
}

fn real_dir(dir: &Path) -> bool {
    std::fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_dir())
}

fn sound(w: &Stored) -> bool {
    w.iter().all(|x| x.is_finite())
}

fn fps_of(key: &Key) -> f64 {
    f64::from(key.fps_milli) / 1000.0
}

fn to_stored(s: &Sample) -> Stored {
    [
        s.residual,
        s.residual_share,
        s.concentration,
        s.center_share,
        s.global_motion,
        s.shift_x,
        s.shift_y,
        s.brightness,
        s.sharpness,
        s.audio_db,
        s.onset,
        s.rgb[0],
        s.rgb[1],
        s.rgb[2],
    ]
}

fn from_stored(k: usize, fps: f64, w: &Stored) -> Sample {
    Sample {
        t: k as f64 / fps,
        residual: w[0],
        residual_share: w[1],
        concentration: w[2],
        center_share: w[3],
        global_motion: w[4],
        shift_x: w[5],
        shift_y: w[6],
        brightness: w[7],
        sharpness: w[8],
        audio_db: w[9],
        onset: w[10],
        rgb: [w[11], w[12], w[13]],
    }
}

/// The cached features for `key`, if there is a sound entry.
pub fn load(cache: &Path, key: &Key) -> Option<ClipSeries> {
    let dir = dir(cache);
    if !real_dir(&dir) {
        return None;
    }
    let path = dir.join(file_name(key)?);
    if !std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file()) {
        return None;
    }
    let file = std::fs::File::open(&path).ok()?;
    if !file.metadata().is_ok_and(|m| m.is_file() && m.len() <= MAX_ENTRY_BYTES) {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_ENTRY_BYTES + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_ENTRY_BYTES {
        return None;
    }
    let entry: StoredEntry = serde_json::from_slice(&bytes).ok()?;
    if entry.version != VERSION || entry.key != *key || entry.samples.is_empty() || entry.samples.len() > MAX_SAMPLES {
        return None;
    }
    let fps = fps_of(key);
    if !entry.samples.iter().all(sound) || !entry.duration_s.is_finite() || entry.duration_s <= 0.0 || fps <= 0.0 {
        return None;
    }
    let samples = entry.samples.iter().enumerate().map(|(k, w)| from_stored(k, fps, w)).collect();
    Some(ClipSeries { fps, duration_s: entry.duration_s, samples })
}

/// Store `series` for `key`, replacing any entry of the same name. Nothing is left behind on failure.
pub fn store(cache: &Path, key: &Key, series: &ClipSeries) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let name = file_name(key).ok_or_else(|| std::io::Error::other("the cache key cannot be encoded"))?;
    // sample k is at k / fps: a series with gaps or another rate cannot be stored
    let regular = (fps_of(key) - series.fps).abs() < 1e-3
        && series.samples.len() <= MAX_SAMPLES
        && series.samples.iter().enumerate().all(|(k, s)| (s.t - k as f64 / series.fps).abs() < 1e-6);
    if !regular {
        return Err(std::io::Error::other("the samples are not evenly spaced"));
    }
    let stored: Vec<Stored> = series.samples.iter().map(to_stored).collect();
    if !stored.iter().all(sound) {
        return Err(std::io::Error::other("the features are not finite"));
    }
    let bytes = serde_json::to_vec(&Entry { version: VERSION, key, duration_s: series.duration_s, samples: stored }).map_err(std::io::Error::other)?;
    if bytes.len() as u64 > MAX_ENTRY_BYTES {
        return Err(std::io::Error::other(format!("the entry is {} bytes, over the {MAX_ENTRY_BYTES}-byte limit", bytes.len())));
    }
    let dir = dir(cache);
    std::fs::create_dir_all(&dir)?;
    if !real_dir(&dir) {
        return Err(std::io::Error::other(format!("{} is not a folder", dir.display())));
    }
    let tmp = dir.join(format!(".{name}.{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let written = std::fs::File::create_new(&tmp).and_then(|mut f| f.write_all(&bytes)).and_then(|()| std::fs::rename(&tmp, dir.join(&name)));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}
