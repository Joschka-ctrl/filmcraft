//! Highlights of video clips: events (a jump, a wiggling eyebrow) instead of window averages.
//!
//! ```text
//! frames (RGBA) ─► FrameReducer ─► FrameStats {camera shift, residual motion after removing it,
//!                                   concentration of the residual, brightness, sharpness, mean RGB}
//! (time, stats) + audio dB at 10 Hz ─► build_series ─► ClipSeries (one Sample per frame sampled,
//!                                   with the audio onset: sudden rises of the level)
//! all clips' series ─► action curve a(t) (robust shared normalisation, light smoothing)
//!                    ─► events: peaks of a(t), span where a(t) > 40 % of the peak, kind, score
//!                    ─► scenic stretches: calm, sharp, well exposed
//! segments ─► select (per-clip cap, best first)
//! ```
//!
//! * **Camera against subject.** The footage is filmed from outside, so a fast-moving picture is
//!   mostly camera wobble. Each frame's 64×36 block-luma grid is aligned to the previous one by an
//!   exhaustive integer shift search (±[`MAX_SHIFT`] blocks, parabola refinement, a small bias towards
//!   no shift). `global_motion` is the shift, `residual` the mean block change left after aligning.
//!   `concentration` is the share of the residual energy in the 10 % strongest blocks: a rider
//!   crossing the frame or a wiggling eyebrow is concentrated, wind in leaves or noise is diffuse.
//!   `center_share` is the share of that energy in the central quarter of the picture.
//! * **Action curve.** `subject = residual × weight(concentration)` and the audio *onset* (steady
//!   wind is loud but has no onsets, so the plain level is not used) are normalised against the
//!   median and 90th percentile of all samples of all clips, then shake (variation of the shift
//!   within ±0.5 s), large pans, dark and blurry samples are subtracted. The first
//!   [`EDGE_START_S`] and last [`EDGE_END_S`] of a file (hand on the camera) are penalised.
//! * **Events.** Peaks of the curve above the run's 75th percentile, spans around them, padded
//!   [`PAD_BEFORE_S`] before and [`PAD_AFTER_S`] after: the detected peak is usually the landing, the
//!   flight comes before it. `peak_s` is the key time.
//! * **Kinds.** `Action`, `Face` (concentrated motion in the centre, static camera, no onset) and
//!   `Scenic` (a stable, sharp, well exposed stretch without subject motion). Dark, blurry or
//!   strongly shaking events are dropped.
//!
//! Pure and bounded: no I/O, threads or clocks (`wasm32` clean), at most [`MAX_SAMPLES`] samples per
//! clip. A frame buffer of the wrong length counts as an empty frame; non-finite values count as 0.

use std::cmp::Ordering;

/// Columns of the block grid.
const GRID_W: usize = 64;
/// Rows of the block grid.
const GRID_H: usize = 36;
/// Widest luma image the sharpness is measured on (pixels).
const SHARP_W: usize = 160;
/// Tallest luma image the sharpness is measured on (pixels).
const SHARP_H: usize = 360;
/// Block luma change (0..1) below which a block counts as unchanged (sensor and codec noise).
pub const NOISE: f32 = 0.02;
/// Largest camera shift searched, in blocks, in each direction.
pub const MAX_SHIFT: i32 = 6;
const SEARCH: usize = 2 * MAX_SHIFT as usize + 1;
/// Cost added per block of shift, so noise does not invent a shift.
const SHIFT_BIAS: f32 = 0.0004;
/// Mean block change under which the frame counts as static and no shift is searched.
const STATIC_COST: f32 = 0.002;
/// Central region of the grid (columns, rows).
const CENTER_X: std::ops::Range<usize> = 16..48;
const CENTER_Y: std::ops::Range<usize> = 9..27;
/// Most samples one clip may have (10 per second for 6 hours).
pub const MAX_SAMPLES: usize = 216_000;
/// Rate of the audio level series (Hz).
pub const AUDIO_HZ: f64 = 10.0;
/// Level reported for silence and for samples without audio (dB).
pub const SILENCE_DB: f32 = -120.0;
const FLOOR_DB: f32 = -90.0;
/// Levels before a sample that its onset is measured against.
const ONSET_BACK: usize = 5;
/// Largest onset (dB).
const ONSET_CAP_DB: f32 = 30.0;

/// Weight of the subject motion in [`ScoreOptions::default`].
pub const W_SUBJECT: f32 = 1.0;
/// Weight of the audio onset.
pub const W_ONSET: f32 = 0.5;
/// Subtracted for shake.
pub const W_SHAKE: f32 = 0.6;
/// Subtracted for large pans.
pub const W_PAN: f32 = 0.4;
/// Subtracted from almost black samples.
pub const DARK_PENALTY: f32 = 1.0;
/// Subtracted from samples blurrier than the 10th percentile.
pub const BLUR_PENALTY: f32 = 0.5;
/// Brightness (mean luma) under which a sample is dark.
pub const DARK_LUMA: f32 = 0.08;
/// Seconds before an event's detected span that are kept (the take-off and the flight).
pub const PAD_BEFORE_S: f64 = 1.0;
/// Seconds after the span that are kept.
pub const PAD_AFTER_S: f64 = 0.3;
/// Longest event span (seconds).
pub const MAX_SPAN_S: f64 = 6.0;
/// Peaks closer than this belong to one event (seconds).
pub const MERGE_S: f64 = 0.5;
/// Share of the peak height that bounds the span.
pub const SPAN_FRACTION: f32 = 0.4;
/// Smoothing window of the curve (seconds).
pub const SMOOTH_S: f64 = 0.3;
/// Quantile of the run's curve that peaks must exceed.
pub const THRESHOLD_QUANTILE: f32 = 0.75;
/// Smallest peak height.
pub const MIN_PEAK: f32 = 0.3;
/// Start of a file that is the camera being handled (seconds).
pub const EDGE_START_S: f64 = 1.5;
/// End of a file that is the camera being handled (seconds).
pub const EDGE_END_S: f64 = 1.0;
/// Subtracted from the curve inside those edges.
pub const EDGE_PENALTY: f32 = 1.5;
/// Most mean shake (normalised) an action shot may have unless it is among the strongest events.
pub const ACTION_MAX_SHAKE: f32 = 0.5;
/// Shortest and longest scenic stretch (seconds).
pub const SCENIC_MIN_S: f64 = 2.5;
pub const SCENIC_MAX_S: f64 = 5.0;
/// Score of a full-length scenic stretch (events score from about 0.3 to 3).
pub const SCENIC_SCORE: f32 = 0.6;

/// What one frame says.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStats {
    /// Mean absolute block luma change against the previous frame without aligning, 0..1.
    pub motion: f32,
    /// Share of blocks that changed by more than [`NOISE`] without aligning, 0..1.
    pub moving_share: f32,
    /// Variance of the Laplacian of the luma (higher = sharper).
    pub sharpness: f32,
    /// Mean luma, 0..1.
    pub brightness: f32,
    /// Mean colour (R, G, B), 0..1.
    pub rgb: [f32; 3],
    /// Length of the camera shift in grid widths (a shift of the whole picture).
    pub global_motion: f32,
    /// Camera shift in blocks.
    pub shift_x: f32,
    pub shift_y: f32,
    /// Mean block change left after removing the shift, 0..1.
    pub residual: f32,
    /// Share of aligned blocks that still changed by more than [`NOISE`].
    pub residual_share: f32,
    /// Share of the residual energy in the 10 % strongest blocks (0.1 = diffuse, 1 = one spot).
    pub concentration: f32,
    /// Share of the residual energy in the central quarter of the picture.
    pub center_share: f32,
}

/// The result of aligning two block grids.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Alignment {
    pub raw: f32,
    pub shift_x: f32,
    pub shift_y: f32,
    pub residual: f32,
    pub residual_share: f32,
    pub concentration: f32,
    pub center_share: f32,
}

fn cost(cur: &[f32], prev: &[f32], dx: i32, dy: i32) -> f32 {
    let (w, h) = (GRID_W as i32, GRID_H as i32);
    let (x0, x1) = ((-dx).max(0), w - dx.max(0));
    let (y0, y1) = ((-dy).max(0), h - dy.max(0));
    let (mut sum, mut n) = (0.0f32, 0usize);
    for y in y0..y1 {
        let a = &cur[(y * w + x0) as usize..(y * w + x1) as usize];
        let b = &prev[((y + dy) * w + x0 + dx) as usize..((y + dy) * w + x1 + dx) as usize];
        sum += a.iter().zip(b).map(|(p, q)| (p - q).abs()).sum::<f32>();
        n += a.len();
    }
    if n == 0 { f32::INFINITY } else { sum / n as f32 }
}

fn parabola(cm: f32, c0: f32, cp: f32) -> f32 {
    let denom = cm - 2.0 * c0 + cp;
    if denom > 1e-9 && denom.is_finite() { (0.5 * (cm - cp) / denom).clamp(-0.5, 0.5) } else { 0.0 }
}

/// Align the current block grid to the previous one (both `GRID_W`×`GRID_H`, luma 0..1): the best
/// integer shift, refined below a block, and the motion left after it. Other lengths give zeros.
pub fn align(cur: &[f32], prev: &[f32]) -> Alignment {
    if cur.len() != GRID_W * GRID_H || prev.len() != cur.len() {
        return Alignment::default();
    }
    let c00 = cost(cur, prev, 0, 0);
    let (mut bx, mut by) = (0i32, 0i32);
    let (mut sx, mut sy) = (0.0f32, 0.0f32);
    if c00 > STATIC_COST {
        let mut costs = [[f32::INFINITY; SEARCH]; SEARCH];
        let mut best = c00;
        for dy in -MAX_SHIFT..=MAX_SHIFT {
            for dx in -MAX_SHIFT..=MAX_SHIFT {
                let c = cost(cur, prev, dx, dy);
                costs[(dy + MAX_SHIFT) as usize][(dx + MAX_SHIFT) as usize] = c;
                let score = c + SHIFT_BIAS * ((dx * dx + dy * dy) as f32).sqrt();
                if score < best {
                    best = score;
                    (bx, by) = (dx, dy);
                }
            }
        }
        let (ix, iy) = ((bx + MAX_SHIFT) as usize, (by + MAX_SHIFT) as usize);
        let c0 = costs[iy][ix];
        sx = bx as f32;
        sy = by as f32;
        if ix > 0 && ix + 1 < SEARCH {
            sx += parabola(costs[iy][ix - 1], c0, costs[iy][ix + 1]);
        }
        if iy > 0 && iy + 1 < SEARCH {
            sy += parabola(costs[iy - 1][ix], c0, costs[iy + 1][ix]);
        }
    }
    // what is left after the integer shift
    let (w, h) = (GRID_W as i32, GRID_H as i32);
    let mut d: Vec<f32> = Vec::with_capacity(GRID_W * GRID_H);
    let (mut centre, mut total) = (0.0f32, 0.0f32);
    for y in (-by).max(0)..h - by.max(0) {
        for x in (-bx).max(0)..w - bx.max(0) {
            let v = (cur[(y * w + x) as usize] - prev[((y + by) * w + x + bx) as usize]).abs();
            total += v;
            if CENTER_X.contains(&(x as usize)) && CENTER_Y.contains(&(y as usize)) {
                centre += v;
            }
            d.push(v);
        }
    }
    let n = d.len().max(1) as f32;
    let share = d.iter().filter(|&&v| v > NOISE).count() as f32 / n;
    let k = (d.len() / 10).max(1);
    let concentration = if total > 1e-6 && !d.is_empty() {
        d.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        d[..k].iter().sum::<f32>() / total
    } else {
        0.0
    };
    let center_share = if total > 1e-6 { centre / total } else { 0.0 };
    Alignment { raw: c00, shift_x: sx, shift_y: sy, residual: total / n, residual_share: share, concentration, center_share }
}

/// Reduces frames one after the other and keeps the previous one for the motion.
#[derive(Clone, Debug, Default)]
pub struct FrameReducer {
    prev: Option<Vec<f32>>,
}

fn luma(p: &[u8]) -> f32 {
    (0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])) / 255.0
}

impl FrameReducer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget the previous frame (the next push has no motion), e.g. after a seek.
    pub fn reset(&mut self) {
        self.prev = None;
    }

    /// Reduce one RGBA8 frame of `w`×`h` pixels. A zero size or a buffer of another length is an
    /// empty frame: all zeros, and the previous frame is kept.
    pub fn push_rgba(&mut self, rgba: &[u8], w: usize, h: usize) -> FrameStats {
        let need = w.checked_mul(h).and_then(|n| n.checked_mul(4));
        if w == 0 || h == 0 || need != Some(rgba.len()) {
            return FrameStats::default();
        }
        let mut grid = vec![0.0f32; GRID_W * GRID_H];
        let (mut sr, mut sg, mut sb, mut count) = (0.0f64, 0.0f64, 0.0f64, 0u64);
        for by in 0..GRID_H {
            let y0 = by * h / GRID_H;
            let y1 = ((by + 1) * h / GRID_H).max(y0 + 1).min(h);
            for bx in 0..GRID_W {
                let x0 = bx * w / GRID_W;
                let x1 = ((bx + 1) * w / GRID_W).max(x0 + 1).min(w);
                let mut sum = 0.0f32;
                for y in y0..y1 {
                    let row = &rgba[(y * w + x0) * 4..(y * w + x1) * 4];
                    for p in row.as_chunks::<4>().0 {
                        sum += luma(p);
                        sr += f64::from(p[0]);
                        sg += f64::from(p[1]);
                        sb += f64::from(p[2]);
                    }
                    count += (x1 - x0) as u64;
                }
                grid[by * GRID_W + bx] = sum / ((y1 - y0) * (x1 - x0)) as f32;
            }
        }
        let brightness = grid.iter().sum::<f32>() / grid.len() as f32;
        let norm = 255.0 * count.max(1) as f64;
        let rgb = [(sr / norm) as f32, (sg / norm) as f32, (sb / norm) as f32];
        let mut st = FrameStats { brightness, rgb, sharpness: laplacian_variance(rgba, w, h), ..FrameStats::default() };
        if let Some(prev) = &self.prev {
            let a = align(&grid, prev);
            st.motion = a.raw.clamp(0.0, 1.0);
            st.moving_share = grid.iter().zip(prev).filter(|(p, q)| (*p - *q).abs() > NOISE).count() as f32 / grid.len() as f32;
            st.global_motion = a.shift_x.hypot(a.shift_y) / GRID_W as f32;
            (st.shift_x, st.shift_y) = (a.shift_x, a.shift_y);
            st.residual = a.residual.clamp(0.0, 1.0);
            (st.residual_share, st.concentration, st.center_share) = (a.residual_share, a.concentration, a.center_share);
        }
        self.prev = Some(grid);
        st
    }
}

/// Variance of the 3×3 Laplacian of the luma, point-sampled to at most `SHARP_W`×`SHARP_H`.
fn laplacian_variance(rgba: &[u8], w: usize, h: usize) -> f32 {
    let dw = w.min(SHARP_W);
    let dh = (h * dw / w).clamp(1, SHARP_H.min(h));
    if dw < 3 || dh < 3 {
        return 0.0;
    }
    let mut img = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy = (y * 2 + 1) * h / (2 * dh);
        for x in 0..dw {
            let sx = (x * 2 + 1) * w / (2 * dw);
            let i = (sy.min(h - 1) * w + sx.min(w - 1)) * 4;
            img[y * dw + x] = luma(&rgba[i..i + 4]);
        }
    }
    let (mut sum, mut sum2, mut n) = (0.0f64, 0.0f64, 0usize);
    for y in 1..dh - 1 {
        for x in 1..dw - 1 {
            let c = img[y * dw + x];
            let l = 4.0 * c - img[y * dw + x - 1] - img[y * dw + x + 1] - img[(y - 1) * dw + x] - img[(y + 1) * dw + x];
            sum += f64::from(l);
            sum2 += f64::from(l) * f64::from(l);
            n += 1;
        }
    }
    let mean = sum / n as f64;
    ((sum2 / n as f64) - mean * mean).max(0.0) as f32
}

/// Everything known about one sampled frame of a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    /// Time in the clip (seconds).
    pub t: f64,
    pub residual: f32,
    pub residual_share: f32,
    pub concentration: f32,
    pub center_share: f32,
    pub global_motion: f32,
    pub shift_x: f32,
    pub shift_y: f32,
    pub brightness: f32,
    pub sharpness: f32,
    /// RMS level of the audio around the sample (dB, [`SILENCE_DB`] when there is none).
    pub audio_db: f32,
    /// Sudden rise of the audio level (dB, 0 when steady or falling).
    pub onset: f32,
    pub rgb: [f32; 3],
}

/// The samples of one clip, in time order.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipSeries {
    /// Samples per second.
    pub fps: f64,
    pub duration_s: f64,
    pub samples: Vec<Sample>,
}

/// Why a series was not built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeriesError {
    /// The duration or rate is not a positive finite number.
    BadLength,
    /// More than [`MAX_SAMPLES`] samples would be needed.
    TooManySamples,
}

impl std::fmt::Display for SeriesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SeriesError::BadLength => f.write_str("the clip length or sampling rate is not a positive number"),
            SeriesError::TooManySamples => write!(f, "more than {MAX_SAMPLES} samples"),
        }
    }
}

impl std::error::Error for SeriesError {}

/// Number of audio levels (at [`AUDIO_HZ`]) that cover `duration_s`.
pub fn audio_count(duration_s: f64) -> Result<usize, SeriesError> {
    if !(duration_s.is_finite() && duration_s > 0.0) {
        return Err(SeriesError::BadLength);
    }
    let n = (duration_s * AUDIO_HZ).ceil();
    if n > MAX_SAMPLES as f64 {
        return Err(SeriesError::TooManySamples);
    }
    Ok((n as usize).max(1))
}

/// Sudden rises of a level series: the level minus the mean of the [`ONSET_BACK`] levels before it,
/// when positive (dB, capped). A loud but steady sound (wind) has none; a landing has one.
pub fn audio_onsets(db: &[f32]) -> Vec<f32> {
    let clean: Vec<f32> = db.iter().map(|&d| if d.is_finite() { d.max(FLOOR_DB) } else { FLOOR_DB }).collect();
    (0..clean.len())
        .map(|i| {
            if i == 0 {
                return 0.0;
            }
            let from = i.saturating_sub(ONSET_BACK);
            let base = clean[from..i].iter().sum::<f32>() / (i - from) as f32;
            (clean[i] - base).clamp(0.0, ONSET_CAP_DB)
        })
        .collect()
}

fn fin(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Build the series of a clip from its sampled frames (time in seconds, any order) and its audio
/// levels (dB per 1/[`AUDIO_HZ`] s; missing or non-finite levels are silence).
pub fn build_series(frames: &[(f64, FrameStats)], audio_db: &[f32], fps: f64, duration_s: f64) -> Result<ClipSeries, SeriesError> {
    if !(fps.is_finite() && fps > 0.0) {
        return Err(SeriesError::BadLength);
    }
    audio_count(duration_s)?;
    if (duration_s * fps).ceil() > MAX_SAMPLES as f64 {
        return Err(SeriesError::TooManySamples);
    }
    let onsets = audio_onsets(audio_db);
    let mut f: Vec<&(f64, FrameStats)> = frames.iter().filter(|(t, _)| t.is_finite() && *t >= 0.0).collect();
    f.sort_by(|a, b| a.0.total_cmp(&b.0));
    f.truncate(MAX_SAMPLES);
    let samples = f
        .into_iter()
        .map(|(t, s)| {
            let ai = ((*t * AUDIO_HZ) as usize).min(audio_db.len().saturating_sub(1));
            let has = !audio_db.is_empty();
            Sample {
                t: *t,
                residual: fin(s.residual).max(0.0),
                residual_share: fin(s.residual_share),
                concentration: fin(s.concentration),
                center_share: fin(s.center_share),
                global_motion: fin(s.global_motion),
                shift_x: fin(s.shift_x),
                shift_y: fin(s.shift_y),
                brightness: fin(s.brightness),
                sharpness: fin(s.sharpness).max(0.0),
                audio_db: if has { audio_db.get(ai).copied().filter(|d| d.is_finite()).unwrap_or(SILENCE_DB) } else { SILENCE_DB },
                onset: if has { onsets.get(ai).copied().unwrap_or(0.0) } else { 0.0 },
                rgb: [fin(s.rgb[0]), fin(s.rgb[1]), fin(s.rgb[2])],
            }
        })
        .collect();
    Ok(ClipSeries { fps, duration_s, samples })
}

/// The kind of shot a segment is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Kind {
    /// Concentrated subject motion and/or an audio onset, steady camera.
    #[default]
    Action,
    /// Concentrated motion in the centre of a static picture (a face).
    Face,
    /// A calm, sharp, well exposed stretch.
    Scenic,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Action => "action",
            Kind::Face => "face",
            Kind::Scenic => "scenic",
        }
    }
}

/// Weights of the action curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreOptions {
    pub w_subject: f32,
    pub w_onset: f32,
    pub w_shake: f32,
    pub w_pan: f32,
}

impl Default for ScoreOptions {
    fn default() -> Self {
        Self { w_subject: W_SUBJECT, w_onset: W_ONSET, w_shake: W_SHAKE, w_pan: W_PAN }
    }
}

/// The `q` quantile (0..1) of `v` (sorted in place; non-finite values are expected to be removed).
fn quantile(v: &mut [f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f32;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f32)
}

/// Median and spread (90th percentile − median, at least `floor`) of a feature.
struct Spread {
    median: f32,
    scale: f32,
}

impl Spread {
    fn of(mut v: Vec<f32>, floor: f32) -> Self {
        let median = quantile(&mut v, 0.5);
        let p90 = quantile(&mut v, 0.9);
        Self { median, scale: (p90 - median).max(floor) }
    }
    /// `clamp((x − median)/scale, −1, 2)`
    fn norm(&self, x: f32) -> f32 {
        ((x - self.median) / self.scale).clamp(-1.0, 2.0)
    }
}

/// Features of a clip derived from its samples.
struct Derived {
    subject: Vec<f32>,
    shake: Vec<f32>,
    pan: Vec<f32>,
}

/// Weight of a residual by how concentrated it is: diffuse (≤ 0.3) counts 0, a spot (≥ 0.8) counts 1.
fn concentration_weight(c: f32) -> f32 {
    ((c - 0.3) / 0.5).clamp(0.0, 1.0)
}

fn derive(c: &ClipSeries) -> Derived {
    let s = &c.samples;
    let n = s.len();
    let subject = s.iter().map(|x| x.residual * concentration_weight(x.concentration)).collect();
    let pan = s.iter().map(|x| x.shift_x.hypot(x.shift_y)).collect();
    let half = ((0.5 * c.fps).round() as usize).max(1);
    let shake = (0..n)
        .map(|i| {
            let w = &s[i.saturating_sub(half)..(i + half + 1).min(n)];
            let m = w.len() as f32;
            let (mx, my) = (w.iter().map(|x| x.shift_x).sum::<f32>() / m, w.iter().map(|x| x.shift_y).sum::<f32>() / m);
            let var = w.iter().map(|x| (x.shift_x - mx).powi(2) + (x.shift_y - my).powi(2)).sum::<f32>() / m;
            var.sqrt()
        })
        .collect();
    Derived { subject, shake, pan }
}

struct Norms {
    subject: Spread,
    onset: Spread,
    shake: Spread,
    pan: Spread,
    blur_below: f32,
    sharp_median: f32,
}

fn norms(clips: &[&ClipSeries], ds: &[Derived]) -> Norms {
    let all = |f: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
        clips.iter().enumerate().flat_map(|(ci, c)| (0..c.samples.len()).map(move |i| (ci, i))).map(|(ci, i)| f(ci, i)).collect()
    };
    let mut sharp = all(&|ci, i| clips[ci].samples[i].sharpness);
    Norms {
        subject: Spread::of(all(&|ci, i| ds[ci].subject[i]), 0.004),
        onset: Spread::of(all(&|ci, i| clips[ci].samples[i].onset), 1.0),
        shake: Spread::of(all(&|ci, i| ds[ci].shake[i]), 0.25),
        pan: Spread::of(all(&|ci, i| ds[ci].pan[i]), 1.0),
        blur_below: quantile(&mut sharp, 0.10),
        sharp_median: quantile(&mut sharp, 0.5),
    }
}

fn pos(x: f32) -> f32 {
    x.max(0.0)
}

fn curve_of(c: &ClipSeries, d: &Derived, nm: &Norms, opt: &ScoreOptions) -> Vec<f32> {
    let (ws, wo, wh, wp) = (fin(opt.w_subject), fin(opt.w_onset), fin(opt.w_shake), fin(opt.w_pan));
    let raw: Vec<f32> = c
        .samples
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let mut a =
                ws * nm.subject.norm(d.subject[i]) + wo * pos(nm.onset.norm(x.onset)) - wh * pos(nm.shake.norm(d.shake[i])) - wp * pos(nm.pan.norm(d.pan[i]));
            if x.brightness < DARK_LUMA {
                a -= DARK_PENALTY;
            }
            if x.sharpness < nm.blur_below {
                a -= BLUR_PENALTY;
            }
            a
        })
        .collect();
    let n = raw.len();
    let half = ((SMOOTH_S / 2.0 * c.fps).round() as usize).max(1);
    (0..n)
        .map(|i| {
            let w = &raw[i.saturating_sub(half)..(i + half + 1).min(n)];
            let mut a = w.iter().sum::<f32>() / w.len() as f32;
            let t = c.samples[i].t;
            if t < EDGE_START_S || t > c.duration_s - EDGE_END_S {
                a -= EDGE_PENALTY;
            }
            a
        })
        .collect()
}

/// The action curve of every clip (one value per sample), normalised over all clips together.
pub fn action_curves(clips: &[&ClipSeries], opt: &ScoreOptions) -> Vec<Vec<f32>> {
    let ds: Vec<Derived> = clips.iter().map(|c| derive(c)).collect();
    let nm = norms(clips, &ds);
    clips.iter().zip(&ds).map(|(c, d)| curve_of(c, d, &nm, opt)).collect()
}

/// A stretch of one clip worth using.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub clip: usize,
    /// Start of the stretch, padded [`PAD_BEFORE_S`] before the event.
    pub start_s: f64,
    /// End of the stretch, padded [`PAD_AFTER_S`] after the event.
    pub end_s: f64,
    /// The key time: the landing or the peak of the motion.
    pub peak_s: f64,
    pub score: f32,
    pub kind: Kind,
    /// Mean colour around the key time.
    pub signature: [f32; 3],
    /// Mean camera shake over the stretch, normalised over the run (0 = typical, above 0.5 shaky).
    pub shake: f32,
}

fn signature_at(c: &ClipSeries, i: usize) -> [f32; 3] {
    let s = &c.samples[i.saturating_sub(1)..(i + 2).min(c.samples.len())];
    let m = s.len().max(1) as f32;
    [0, 1, 2].map(|k| s.iter().map(|x| x.rgb[k]).sum::<f32>() / m)
}

fn events_of(ci: usize, c: &ClipSeries, d: &Derived, a: &[f32], nm: &Norms, thr: f32) -> Vec<Segment> {
    let n = a.len();
    let fps = c.fps;
    let dt = 1.0 / fps;
    let mut peaks: Vec<usize> = (0..n).filter(|&i| a[i] > thr && (i == 0 || a[i] > a[i - 1]) && (i + 1 == n || a[i] >= a[i + 1])).collect();
    peaks.sort_by(|&x, &y| a[y].total_cmp(&a[x]).then(x.cmp(&y)));
    let merge = ((MERGE_S * fps).ceil() as usize).max(1);
    let cap = ((MAX_SPAN_S * fps) as usize).max(1);
    let mut taken = vec![false; n];
    let mut out = Vec::new();
    for p in peaks {
        if (p.saturating_sub(merge)..(p + merge + 1).min(n)).any(|j| taken[j]) {
            continue;
        }
        let level = SPAN_FRACTION * a[p];
        let (mut lo, mut hi) = (p, p);
        loop {
            let mut moved = false;
            if hi - lo + 1 < cap && lo > 0 && a[lo - 1] > level && !taken[lo - 1] {
                lo -= 1;
                moved = true;
            }
            if hi - lo + 1 < cap && hi + 1 < n && a[hi + 1] > level && !taken[hi + 1] {
                hi += 1;
                moved = true;
            }
            if !moved {
                break;
            }
        }
        taken[lo..=hi].iter_mut().for_each(|t| *t = true);
        let span = &c.samples[lo..=hi];
        let m = span.len() as f32;
        let mean = |f: &dyn Fn(usize) -> f32| (lo..=hi).map(f).sum::<f32>() / m;
        let bright = mean(&|j| c.samples[j].brightness);
        let sharp = c.samples[p].sharpness;
        let shake_n = mean(&|j| nm.shake.norm(d.shake[j]));
        let pan_n = mean(&|j| nm.pan.norm(d.pan[j]));
        let onset_max = span.iter().map(|x| nm.onset.norm(x.onset)).fold(-1.0, f32::max);
        let res_sum: f32 = span.iter().map(|x| x.residual).sum();
        let centre = if res_sum > 1e-6 { span.iter().map(|x| x.residual * x.center_share).sum::<f32>() / res_sum } else { 0.0 };
        // dark, blurry or shaking footage is not used
        if bright < DARK_LUMA || sharp < nm.blur_below || shake_n >= 1.5 {
            continue;
        }
        let kind =
            if centre >= 0.6 && shake_n <= 0.5 && pan_n <= 0.5 && onset_max < 0.8 && (0.12..=0.92).contains(&bright) { Kind::Face } else { Kind::Action };
        let area: f32 = a[lo..=hi].iter().map(|&v| pos(v)).sum::<f32>() / fps as f32;
        let area_norm = (area / (a[p] * 2.0)).clamp(0.0, 1.0);
        out.push(Segment {
            clip: ci,
            start_s: (c.samples[lo].t - dt - PAD_BEFORE_S).max(0.0),
            end_s: (c.samples[hi].t + PAD_AFTER_S).min(c.duration_s.max(c.samples[hi].t)),
            peak_s: (c.samples[p].t - 0.5 * dt).max(0.0),
            score: a[p] * (0.5 + 0.5 * area_norm),
            kind,
            signature: signature_at(c, p),
            shake: shake_n,
        });
    }
    out
}

/// The longest calm, sharp, well exposed stretch of a clip (at most one).
fn scenic_of(ci: usize, c: &ClipSeries, d: &Derived, nm: &Norms) -> Option<Segment> {
    let n = c.samples.len();
    let calm = |i: usize| {
        let x = &c.samples[i];
        x.t >= EDGE_START_S
            && x.t <= c.duration_s - EDGE_END_S
            && nm.shake.norm(d.shake[i]) <= 0.3
            && nm.pan.norm(d.pan[i]) <= 0.3
            && nm.subject.norm(d.subject[i]) <= 0.3
            && (0.12..=0.92).contains(&x.brightness)
            && x.sharpness >= nm.sharp_median
    };
    let min_n = ((SCENIC_MIN_S * c.fps).ceil() as usize).max(2);
    let mut best: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < n {
        if !calm(i) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j + 1 < n && calm(j + 1) {
            j += 1;
        }
        if j + 1 - i >= min_n && best.is_none_or(|(a, b)| j - i > b - a) {
            best = Some((i, j));
        }
        i = j + 1;
    }
    let (a, b) = best?;
    let len_s = ((b + 1 - a) as f64 / c.fps).min(SCENIC_MAX_S);
    let mid = (c.samples[a].t + c.samples[b].t) / 2.0;
    let mid_i = (a + b) / 2;
    Some(Segment {
        clip: ci,
        start_s: (mid - len_s / 2.0).max(0.0),
        end_s: (mid + len_s / 2.0).min(c.duration_s),
        peak_s: mid,
        score: SCENIC_SCORE * (0.5 + 0.5 * (len_s / SCENIC_MAX_S).min(1.0) as f32),
        kind: Kind::Scenic,
        signature: signature_at(c, mid_i),
        shake: 0.0,
    })
}

/// Every event and scenic stretch of every clip (`clip` is the index into `clips`), unselected.
pub fn find_segments(clips: &[&ClipSeries], opt: &ScoreOptions) -> Vec<Segment> {
    let ds: Vec<Derived> = clips.iter().map(|c| derive(c)).collect();
    let nm = norms(clips, &ds);
    let curves: Vec<Vec<f32>> = clips.iter().zip(&ds).map(|(c, d)| curve_of(c, d, &nm, opt)).collect();
    let mut all: Vec<f32> = curves.iter().flatten().copied().filter(|x| x.is_finite()).collect();
    let thr = quantile(&mut all, THRESHOLD_QUANTILE).max(MIN_PEAK);
    let (mut events, mut calm) = (Vec::new(), Vec::new());
    for (ci, ((c, d), a)) in clips.iter().zip(&ds).zip(&curves).enumerate() {
        if c.samples.is_empty() {
            continue;
        }
        events.extend(events_of(ci, c, d, a, &nm, thr));
        calm.extend(scenic_of(ci, c, d, &nm));
    }
    // kinds are relative within the run: action is the stronger half of the events with a steady
    // camera (or a strong one that shakes); the weaker steady ones are calm shots; weak shaky ones go
    let mut scores: Vec<f32> = events.iter().filter(|e| e.kind == Kind::Action).map(|e| e.score).collect();
    let median = quantile(&mut scores, 0.5);
    events.retain_mut(|e| {
        if e.kind != Kind::Action {
            return true;
        }
        let (strong, steady) = (e.score >= median, e.shake <= ACTION_MAX_SHAKE);
        if strong && steady {
            true
        } else if steady {
            e.kind = Kind::Scenic;
            true
        } else {
            strong
        }
    });
    let mut out = events;
    out.extend(calm);
    out.retain(|s| s.score.is_finite() && s.start_s.is_finite() && s.end_s.is_finite() && s.end_s > s.start_s);
    out
}

/// The `n` best segments, best first; at most `per_clip` of one clip; ties go to the earlier clip,
/// then the earlier start. A segment whose key time is inside a better one of the same clip (or the
/// other way round) is skipped.
pub fn top_n(mut segs: Vec<Segment>, n: usize, per_clip: usize) -> Vec<Segment> {
    segs.retain(|s| s.score.is_finite() && s.start_s.is_finite() && s.end_s.is_finite() && s.peak_s.is_finite());
    segs.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.clip.cmp(&b.clip)).then(a.start_s.partial_cmp(&b.start_s).unwrap_or(Ordering::Equal)));
    let mut out: Vec<Segment> = Vec::new();
    for s in segs {
        if out.len() >= n {
            break;
        }
        let same = || out.iter().filter(|o| o.clip == s.clip);
        if same().count() >= per_clip || same().any(|o| (s.peak_s >= o.start_s && s.peak_s <= o.end_s) || (o.peak_s >= s.start_s && o.peak_s <= s.end_s)) {
            continue;
        }
        out.push(s);
    }
    out
}

/// The events (`top` best, at most `per_clip` per clip) plus the best scenic stretches (one per
/// clip, at most `max(4, top / 4)`), events first.
pub fn select(segs: Vec<Segment>, top: usize, per_clip: usize) -> Vec<Segment> {
    let (scenic, events): (Vec<Segment>, Vec<Segment>) = segs.into_iter().partition(|s| s.kind == Kind::Scenic);
    let mut out = top_n(events, top, per_clip);
    out.extend(top_n(scenic, (top / 4).max(4), 1));
    out
}

/// The calmest sharp, well exposed stretch of `seconds` of every clip (at most one per clip, scenic),
/// for a reviewer who should see quiet moments (people, landscape) too.
pub fn find_calm(clips: &[&ClipSeries], seconds: f64) -> Vec<Segment> {
    let ds: Vec<Derived> = clips.iter().map(|c| derive(c)).collect();
    let nm = norms(clips, &ds);
    let mut out = Vec::new();
    for (ci, (c, d)) in clips.iter().zip(&ds).enumerate() {
        let n = c.samples.len();
        if c.fps.is_nan() || c.fps <= 0.0 || !seconds.is_finite() || seconds <= 0.0 {
            continue;
        }
        let w = ((seconds * c.fps).ceil() as usize).max(2);
        if n < w {
            continue;
        }
        let ok = |i: usize| {
            let x = &c.samples[i];
            x.t >= EDGE_START_S && x.t <= c.duration_s - EDGE_END_S && (0.12..=0.92).contains(&x.brightness) && x.sharpness >= nm.sharp_median
        };
        let cost = |i: usize| nm.shake.norm(d.shake[i]).max(0.0) + nm.pan.norm(d.pan[i]).max(0.0) + nm.subject.norm(d.subject[i]).max(0.0);
        // prefix sums of the cost and of the samples that do not qualify
        let mut sum = vec![0.0f32; n + 1];
        let mut bad = vec![0usize; n + 1];
        for i in 0..n {
            sum[i + 1] = sum[i] + cost(i);
            bad[i + 1] = bad[i] + usize::from(!ok(i));
        }
        let best = (0..=n - w).filter(|&a| bad[a + w] == bad[a]).min_by(|&x, &y| (sum[x + w] - sum[x]).total_cmp(&(sum[y + w] - sum[y])).then(x.cmp(&y)));
        let Some(a) = best else { continue };
        let b = a + w - 1;
        let mid = (c.samples[a].t + c.samples[b].t) / 2.0;
        out.push(Segment {
            clip: ci,
            start_s: c.samples[a].t.max(0.0),
            end_s: (c.samples[b].t + 1.0 / c.fps).min(c.duration_s),
            peak_s: mid,
            score: SCENIC_SCORE,
            kind: Kind::Scenic,
            signature: signature_at(c, (a + b) / 2),
            shake: 0.0,
        });
    }
    out.retain(|s| s.end_s > s.start_s);
    out
}

/// For a reviewer: the events and stretches as [`top_n`] picks them (`per_clip` per clip), plus the
/// calm stretch of each clip unless a chosen segment of the clip already holds its middle.
pub fn select_for_review(segs: Vec<Segment>, calm: Vec<Segment>, top: usize, per_clip: usize) -> Vec<Segment> {
    let mut out = top_n(segs, top, per_clip);
    for c in calm {
        let holds = |o: &Segment| o.clip == c.clip && c.peak_s >= o.start_s && c.peak_s <= o.end_s;
        // a calm stretch the selection has already (a shorter one) is replaced by the full one
        if let Some(k) = out.iter().position(|o| holds(o) && o.kind == Kind::Scenic) {
            out[k] = c;
        } else if !out.iter().any(holds) {
            out.push(c);
        }
    }
    out
}

/// The key time of a reviewed moment moved to the strongest subject motion or sound onset within
/// `radius_s` of it; `key_s` itself when the series is flat there.
pub fn refine_key(c: &ClipSeries, key_s: f64, radius_s: f64) -> f64 {
    if !key_s.is_finite() || !radius_s.is_finite() || c.samples.is_empty() || c.fps.is_nan() || c.fps <= 0.0 {
        return key_s;
    }
    let lo = ((key_s - radius_s) * c.fps).floor().max(0.0) as usize;
    let hi = (((key_s + radius_s) * c.fps).ceil().max(0.0) as usize).min(c.samples.len() - 1);
    if lo > hi {
        return key_s;
    }
    let w = &c.samples[lo..=hi];
    let max_sub = w.iter().map(|x| x.residual * x.concentration).fold(0.0f32, f32::max);
    let max_on = w.iter().map(|x| x.onset).fold(0.0f32, f32::max);
    if max_sub < NOISE && max_on < 3.0 {
        return key_s;
    }
    let strength = |x: &Sample| x.residual * x.concentration / max_sub.max(NOISE) + x.onset.max(0.0) / max_on.max(3.0);
    w.iter().max_by(|a, b| strength(a).total_cmp(&strength(b)).then(b.t.total_cmp(&a.t))).map_or(key_s, |x| x.t)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 128;
    const H: usize = 72;

    fn frame(f: impl Fn(usize, usize) -> u8) -> Vec<u8> {
        let mut v = Vec::with_capacity(W * H * 4);
        for y in 0..H {
            for x in 0..W {
                let g = f(x, y);
                v.extend_from_slice(&[g, g, g, 255]);
            }
        }
        v
    }

    /// A fixed random texture, one value per 2×2 pixels (= one grid block).
    fn tex(bx: usize, by: usize) -> u8 {
        let mut h = (bx as u32).wrapping_mul(0x9E37_79B1) ^ (by as u32).wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 13;
        (h >> 8) as u8
    }

    /// The texture seen through a camera that moved by (`dx`, `dy`) blocks.
    fn panned(dx: usize, dy: usize) -> Vec<u8> {
        frame(|x, y| tex(x / 2 + dx, y / 2 + dy))
    }

    /// A weakly textured background with a bright 3×3-block object at pixel column `x0`.
    fn with_object(x0: usize) -> Vec<u8> {
        frame(|x, y| if (x0..x0 + 6).contains(&x) && (30..36).contains(&y) { 255 } else { 100 + tex(x / 2, y / 2) / 16 })
    }

    #[test]
    fn a_camera_pan_is_global_motion_with_no_residual() {
        let mut r = FrameReducer::new();
        r.push_rgba(&panned(0, 0), W, H);
        let st = r.push_rgba(&panned(4, 1), W, H);
        assert!(st.global_motion > 3.0 / GRID_W as f32 && st.global_motion < 6.0 / GRID_W as f32, "{st:?}");
        assert!(st.residual < 0.01, "{st:?}");
        assert!(st.motion > 5.0 * st.residual, "unaligned change is large, aligned small");
    }

    #[test]
    fn a_small_moving_object_is_concentrated_residual_without_global_motion() {
        let mut r = FrameReducer::new();
        r.push_rgba(&with_object(20), W, H);
        let st = r.push_rgba(&with_object(26), W, H);
        assert!(st.global_motion < 0.5 / GRID_W as f32, "{st:?}");
        assert!(st.residual > 0.001, "{st:?}");
        assert!(st.concentration > 0.8, "{st:?}");
        let still = r.push_rgba(&with_object(26), W, H);
        assert!(st.residual > still.residual);
    }

    #[test]
    fn diffuse_change_is_less_concentrated_than_a_moving_object() {
        let mut r = FrameReducer::new();
        r.push_rgba(&frame(|x, y| 100 + tex(x / 2, y / 2) / 16), W, H);
        let diffuse = r.push_rgba(&frame(|x, y| 100 + tex(x / 2 + 500, y / 2) / 16), W, H);
        let mut r = FrameReducer::new();
        r.push_rgba(&with_object(20), W, H);
        let spot = r.push_rgba(&with_object(26), W, H);
        assert!(spot.concentration > diffuse.concentration + 0.3, "{spot:?} {diffuse:?}");
    }

    #[test]
    fn dark_and_blurry_frames_are_told_apart() {
        let mut r = FrameReducer::new();
        let dark = r.push_rgba(&frame(|_, _| 5), W, H);
        let sharp = r.push_rgba(&panned(0, 0), W, H);
        let smooth = r.push_rgba(&frame(|x, _| (x * 2) as u8), W, H);
        assert!(dark.brightness < DARK_LUMA);
        assert!(sharp.brightness > DARK_LUMA);
        assert!(sharp.sharpness > smooth.sharpness);
    }

    fn smp(i: usize, fps: f64) -> Sample {
        Sample {
            t: i as f64 / fps,
            concentration: 0.25,
            center_share: 0.2,
            brightness: 0.5,
            sharpness: 0.01,
            audio_db: -40.0,
            rgb: [0.4, 0.4, 0.4],
            ..Sample::default()
        }
    }

    fn series(n: usize, fps: f64, f: impl Fn(&mut Sample, usize)) -> ClipSeries {
        let samples = (0..n)
            .map(|i| {
                let mut s = smp(i, fps);
                f(&mut s, i);
                s
            })
            .collect();
        ClipSeries { fps, duration_s: n as f64 / fps, samples }
    }

    fn mean(v: &[f32]) -> f32 {
        v.iter().sum::<f32>() / v.len() as f32
    }

    #[test]
    fn shake_is_penalised_against_a_steady_camera() {
        let shaky = series(100, 10.0, |s, i| {
            s.shift_x = ((i * 7) % 5) as f32 - 2.0;
            s.shift_y = ((i * 3) % 4) as f32 - 1.5;
        });
        let steady = series(100, 10.0, |_, _| {});
        let c = action_curves(&[&shaky, &steady], &ScoreOptions::default());
        assert!(mean(&c[0][20..80]) < mean(&c[1][20..80]));
    }

    #[test]
    fn a_pan_is_penalised_against_a_static_camera() {
        let pan = series(100, 10.0, |s, _| s.shift_x = 5.0);
        let still = series(100, 10.0, |_, _| {});
        let c = action_curves(&[&pan, &still], &ScoreOptions::default());
        assert!(mean(&c[0][20..80]) < mean(&c[1][20..80]));
    }

    /// 20 s at 10 Hz: a concentrated burst 8.0–9.5 s with an audio onset at 9.0 s (the landing),
    /// diffuse leaf motion 14–16 s and loud steady wind throughout.
    fn burst_clip() -> ClipSeries {
        series(200, 10.0, |s, i| {
            s.audio_db = -20.0;
            if (80..95).contains(&i) {
                s.residual = 0.02;
                s.concentration = 0.9;
            }
            if i == 90 {
                s.onset = 15.0;
            }
            if (140..160).contains(&i) {
                s.residual = 0.05;
                s.concentration = 0.15;
            }
        })
    }

    #[test]
    fn the_best_event_is_the_concentrated_burst_not_diffuse_motion_or_steady_noise() {
        let clip = burst_clip();
        let segs = top_n(find_segments(&[&clip], &ScoreOptions::default()), 5, 3);
        let best = &segs[0];
        assert!(best.peak_s > 8.0 - 0.3 && best.peak_s < 9.5 + 0.3, "{best:?}");
        assert!(best.start_s < 8.0 && best.end_s > 9.5, "the stretch holds the whole burst: {best:?}");
        // the run-in is padded more than the run-out
        assert!(best.peak_s - best.start_s > best.end_s - best.peak_s);
        assert!(segs.iter().all(|s| !(14.0..16.0).contains(&s.peak_s) || s.kind == Kind::Scenic || s.score < best.score));
    }

    #[test]
    fn events_inside_the_first_and_last_seconds_of_a_file_lose() {
        let burst = |at: usize| {
            series(200, 10.0, move |s, i| {
                if (at..at + 10).contains(&i) {
                    s.residual = 0.02;
                    s.concentration = 0.9;
                }
            })
        };
        let (edge, middle) = (burst(2), burst(100));
        let segs = find_segments(&[&edge, &middle], &ScoreOptions::default());
        let best = |clip: usize| segs.iter().filter(|s| s.clip == clip && s.kind != Kind::Scenic).map(|s| s.score).fold(0.0, f32::max);
        assert!(best(1) > best(0));
    }

    #[test]
    fn a_centred_static_wiggle_is_a_face_and_a_calm_sharp_stretch_is_scenic() {
        let face = series(200, 10.0, |s, i| {
            s.sharpness = 0.02;
            if (80..95).contains(&i) {
                s.residual = 0.02;
                s.concentration = 0.8;
                s.center_share = 0.9;
            }
        });
        let segs = find_segments(&[&face], &ScoreOptions::default());
        assert!(segs.iter().any(|s| s.kind == Kind::Face), "{segs:?}");
        assert!(segs.iter().any(|s| s.kind == Kind::Scenic));
        let action = burst_clip();
        assert!(find_segments(&[&action], &ScoreOptions::default()).iter().any(|s| s.kind == Kind::Action));
    }

    #[test]
    fn kinds_are_relative_within_the_run() {
        // eight clips, each with one burst of a different strength, half of them with a shaky camera
        let clips: Vec<ClipSeries> = (0..8)
            .map(|k| {
                series(200, 10.0, move |s, i| {
                    if (80..95).contains(&i) {
                        s.residual = 0.01 + 0.004 * k as f32;
                        s.concentration = 0.9;
                        s.center_share = 0.2;
                    }
                    if k % 4 == 3 {
                        s.shift_x = ((i * 7) % 5) as f32 - 2.0;
                    }
                })
            })
            .collect();
        let refs: Vec<&ClipSeries> = clips.iter().collect();
        let segs = find_segments(&refs, &ScoreOptions::default());
        let count = |k: Kind| segs.iter().filter(|s| s.kind == k).count();
        eprintln!("kind mix: action {} face {} scenic {} of 8 clips", count(Kind::Action), count(Kind::Face), count(Kind::Scenic));
        assert!(count(Kind::Action) >= 1);
        assert!(count(Kind::Scenic) >= 1, "weaker events and calm stretches are calm shots");
        assert!(count(Kind::Action) < 8, "action is not everything");
    }

    #[test]
    fn the_key_moves_to_the_nearby_motion_and_stays_when_nothing_moves() {
        let c = series(100, 10.0, |s, i| {
            if i == 53 {
                s.residual = 0.2;
                s.concentration = 0.9;
            }
        });
        let k = refine_key(&c, 5.2, 0.4);
        assert!((k - 5.3).abs() < 0.11, "{k}");
        assert_eq!(refine_key(&c, 8.0, 0.4), 8.0, "no motion near: unchanged");
        assert!(refine_key(&c, f64::NAN, 0.4).is_nan());
        assert_eq!(refine_key(&c, 5.2, f64::NAN), 5.2);
    }

    #[test]
    fn the_calm_stretch_avoids_the_motion_and_the_edges() {
        let c = series(200, 10.0, |s, i| {
            if (30..110).contains(&i) {
                s.residual = 0.1;
                s.concentration = 0.9;
            }
        });
        let calm = find_calm(&[&c], 4.0);
        assert_eq!(calm.len(), 1);
        let g = &calm[0];
        assert!(g.kind == Kind::Scenic && g.end_s - g.start_s >= 3.9);
        assert!(g.start_s >= 10.5, "{g:?}");
        assert!(find_calm(&[&c], f64::NAN).is_empty() && find_calm(&[&c], 1000.0).is_empty());
    }

    #[test]
    fn steady_audio_has_no_onset_and_a_jump_has() {
        let mut db = vec![-20.0f32; 40];
        db[25..].iter_mut().for_each(|d| *d = -5.0);
        let on = audio_onsets(&db);
        assert!(on[..25].iter().all(|&o| o == 0.0));
        assert!(on[25] > 10.0);
        assert!(on[35] < on[25]);
    }

    #[test]
    fn selection_caps_events_per_clip_and_is_sorted() {
        let mk = |clip, p: f64, score, kind| Segment { clip, start_s: p - 1.0, end_s: p + 0.3, peak_s: p, score, kind, signature: [0.0; 3], shake: 0.0 };
        let segs = vec![
            mk(0, 5.0, 3.0, Kind::Action),
            mk(0, 15.0, 2.0, Kind::Action),
            mk(0, 25.0, 1.0, Kind::Action),
            mk(0, 5.2, 0.5, Kind::Action),
            mk(1, 9.0, 1.5, Kind::Face),
            mk(1, 30.0, 0.6, Kind::Scenic),
        ];
        let top = top_n(segs.clone(), 10, 2);
        assert_eq!(top.iter().filter(|s| s.clip == 0).count(), 2);
        assert!(top.windows(2).all(|w| w[0].score >= w[1].score));
        assert!(!top.iter().any(|s| s.peak_s == 5.2), "an overlapping event is skipped");
        assert_eq!(top_n(segs.clone(), 1, 3).len(), 1);
        let sel = select(segs, 10, 3);
        assert!(sel.iter().any(|s| s.kind == Kind::Scenic));
        assert!(top_n(Vec::new(), 3, 3).is_empty());
    }

    #[test]
    fn series_follow_the_frames_and_the_audio() {
        let st = |r| FrameStats { residual: r, brightness: 0.5, sharpness: 1.0, ..FrameStats::default() };
        let s = build_series(&[(0.5, st(0.2)), (0.1, st(0.1)), (f64::NAN, st(9.0))], &[-10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0], 10.0, 1.0).unwrap();
        assert_eq!(s.samples.len(), 2);
        assert!(s.samples[0].t < s.samples[1].t);
        assert!(s.samples[1].residual > s.samples[0].residual);
        assert_eq!(s.samples[0].audio_db, -10.0);
        let none = build_series(&[(0.0, st(0.1))], &[], 10.0, 1.0).unwrap();
        assert_eq!(none.samples[0].audio_db, SILENCE_DB);
    }

    #[test]
    fn hostile_inputs_do_not_panic() {
        let mut r = FrameReducer::new();
        for (len, w, h) in [(0, 0, 0), (4, 0, 1), (3, 1, 1), (4, 1, 1), (100, 7, 3), (4 * 5, 1, 5), (8, 2, 1)] {
            let st = r.push_rgba(&vec![200; len], w, h);
            assert!(st.residual.is_finite() && st.sharpness.is_finite());
        }
        let _ = r.push_rgba(&[1, 2, 3, 4], usize::MAX, 2);
        let tall = vec![9u8; 4 * 1000];
        assert!(r.push_rgba(&tall, 1, 1000).sharpness.is_finite());
        assert_eq!(align(&[0.0; 3], &[0.0; 3]), Alignment::default());
        assert!(build_series(&[], &[], 10.0, f64::NAN).is_err());
        assert!(build_series(&[], &[], 0.0, 10.0).is_err());
        assert!(build_series(&[], &[], -1.0, 10.0).is_err());
        assert_eq!(build_series(&[], &[], 10.0, 1e12), Err(SeriesError::TooManySamples));
        let nan =
            FrameStats { residual: f32::NAN, concentration: f32::NAN, brightness: f32::NAN, sharpness: f32::NAN, rgb: [f32::NAN; 3], ..FrameStats::default() };
        let s = build_series(&[(f64::NAN, nan), (0.5, nan), (-1.0, nan)], &[f32::NAN, f32::INFINITY], 10.0, 2.0).unwrap();
        let sc =
            action_curves(&[&s, &ClipSeries { fps: 10.0, duration_s: 1.0, samples: Vec::new() }], &ScoreOptions { w_subject: f32::NAN, ..Default::default() });
        assert_eq!(sc.len(), 2);
        assert!(sc[1].is_empty());
        assert!(action_curves(&[], &ScoreOptions::default()).is_empty());
        let _ = find_segments(&[&s], &ScoreOptions::default());
        assert!(find_segments(&[], &ScoreOptions::default()).is_empty());
        let bad = Segment { clip: 0, start_s: 0.0, end_s: 1.0, peak_s: 0.5, score: f32::NAN, kind: Kind::Action, signature: [0.0; 3], shake: 0.0 };
        assert!(top_n(vec![bad], 5, 5).is_empty());
        let big = series(MAX_SAMPLES, 10.0, |s, i| s.residual = (i % 7) as f32 * 0.003);
        let _ = select(find_segments(&[&big], &ScoreOptions::default()), 5, 3);
    }
}
