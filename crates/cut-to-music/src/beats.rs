//! Beats, bars and energy sections of a song.
//!
//! ```text
//! mono mix ─► remix::analyze ─► beats (samples), bpm, period
//!          ─► beat energy: RMS in dB of each beat interval [beats[i], beats[i+1]) (last: to the end)
//!          ─► bar phase (4/4): per phase p in 0..4, score(p) = mean over beats i ≡ p (mod 4) of
//!             onset strength near the beat + low-band (≈150 Hz one-pole) energy of the first quarter
//!             of the beat, each normalised by its mean over all beats; the best phase wins when it
//!             beats the runner-up by 5 %, otherwise no downbeats are reported
//!          ─► sections: beat energy smoothed over 4 beats, a boundary where consecutive 4-beat
//!             blocks differ by ≥ 3 dB (on the bar grid), sections under 8 beats merged into a
//!             neighbour; level = third of the range of section energies
//!          ─► drop: the section start with the largest rise (≥ 4 dB) after a section of ≥ 8 beats
//! ```
//!
//! Pure and bounded: everything is O(n) on top of the analysis in `filmcraft_audio_dsp::remix`,
//! whose limits (10 minutes, sample rate) apply.

use filmcraft_audio_dsp::remix as dsp;

/// Smallest a section may be, in beats.
const MIN_SECTION_BEATS: usize = 8;
/// Energy step between consecutive 4-beat blocks that starts a new section (dB).
const BOUNDARY_DB: f32 = 3.0;
/// Smallest rise that counts as a drop (dB).
const DROP_DB: f32 = 4.0;
/// Quietest level reported (dB).
const FLOOR_DB: f32 = -120.0;
/// Best bar phase must beat the runner-up by this factor.
const PHASE_MARGIN: f64 = 1.05;
/// Corner of the low-band filter used for downbeat scoring (Hz).
const LOW_HZ: f64 = 150.0;

/// Loudness class of a section, relative to the other sections of the song.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Quiet,
    Medium,
    Loud,
}

impl Level {
    /// Lower-case name used in replies.
    pub fn as_str(self) -> &'static str {
        match self {
            Level::Quiet => "quiet",
            Level::Medium => "medium",
            Level::Loud => "loud",
        }
    }
}

/// A stretch of the song with similar loudness: beats `start_beat..end_beat`.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub start_beat: usize,
    /// Exclusive.
    pub end_beat: usize,
    /// Mean beat energy of the section (dB).
    pub energy_db: f32,
    pub level: Level,
}

/// Beats, bars and sections of a song. Positions are samples at `sample_rate`.
#[derive(Clone, Debug, PartialEq)]
pub struct MusicAnalysis {
    pub sample_rate: u32,
    pub len: i64,
    pub bpm: f64,
    /// The tempo and, when the beat envelope is about as regular at half the period, the double
    /// tempo (reporting only: the cuts follow `beats`).
    pub tempo_candidates: Vec<f64>,
    /// Beat period (samples).
    pub period: f64,
    /// Beat positions (samples), increasing; they sit 10 ms before the attack.
    pub beats: Vec<i64>,
    /// Indices into `beats`; empty when the bar phase is uncertain.
    pub downbeats: Vec<usize>,
    /// RMS level of each beat interval (dB).
    pub beat_energy: Vec<f32>,
    /// Cover all beats, contiguous, in order.
    pub sections: Vec<Section>,
    /// Beat index where the biggest energy rise starts.
    pub drop: Option<usize>,
    pub warnings: Vec<String>,
}

/// Why a song cannot be analysed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MusicError {
    InvalidSampleRate,
    TooLong,
    NoBeat,
    TooShort,
    Other(String),
}

impl std::fmt::Display for MusicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MusicError::InvalidSampleRate => f.write_str("the audio sample rate is not supported"),
            MusicError::TooLong => f.write_str("the song is too long: songs up to 10 minutes can be analysed"),
            MusicError::NoBeat => f.write_str("no beat found in the audio"),
            MusicError::TooShort => f.write_str("the song is too short to analyse"),
            MusicError::Other(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for MusicError {}

impl From<dsp::RemixError> for MusicError {
    fn from(e: dsp::RemixError) -> Self {
        match e {
            dsp::RemixError::InvalidSampleRate => MusicError::InvalidSampleRate,
            dsp::RemixError::TooLong => MusicError::TooLong,
            dsp::RemixError::NoBeat => MusicError::NoBeat,
            dsp::RemixError::TooShort => MusicError::TooShort,
            other => MusicError::Other(other.to_string()),
        }
    }
}

/// Analyse planar audio (channels are averaged to mono).
pub fn analyze_music(channels: &[&[f32]], sample_rate: u32) -> Result<MusicAnalysis, MusicError> {
    if sample_rate == 0 || sample_rate > dsp::MAX_ANALYSIS_SAMPLE_RATE {
        return Err(MusicError::InvalidSampleRate);
    }
    let len = channels.iter().map(|c| c.len()).max().unwrap_or(0);
    if len == 0 {
        return Err(MusicError::TooShort);
    }
    if (len as u64) > u64::from(sample_rate).saturating_mul(dsp::MAX_ANALYSIS_SECONDS) {
        return Err(MusicError::TooLong);
    }
    if channels.iter().any(|c| c.iter().any(|v| !v.is_finite())) {
        return Err(MusicError::Other("the audio contains invalid samples".into()));
    }
    let a = dsp::analyze(channels, sample_rate)?;
    let k = 1.0 / channels.len().max(1) as f32;
    let mono: Vec<f32> = (0..len).map(|i| channels.iter().map(|c| c.get(i).copied().unwrap_or(0.0)).sum::<f32>() * k).collect();

    let beat_energy = beat_energy(&mono, &a.beats);
    let mut warnings = Vec::new();
    let downbeats = match downbeats(&mono, sample_rate, &a.beats, a.period) {
        Some(d) => d,
        None => {
            warnings.push("bar phase uncertain; downbeats not reported".to_string());
            Vec::new()
        }
    };
    let grid = downbeats.first().map_or(0, |d| d % 4);
    let sections = sections(&beat_energy, grid);
    let drop = find_drop(&sections);
    let tempo_candidates = tempo_candidates(&mono, sample_rate, a.period, a.bpm);
    Ok(MusicAnalysis {
        sample_rate,
        len: a.len,
        bpm: a.bpm,
        tempo_candidates,
        period: a.period,
        beats: a.beats,
        downbeats,
        beat_energy,
        sections,
        drop,
        warnings,
    })
}

/// How regular the onset envelope must be at half the beat period, relative to the period, for the
/// double tempo to be reported as a candidate.
const HALF_PERIOD_RATIO: f64 = 0.8;

/// `[bpm]`, plus `2·bpm` when the autocorrelation of the onset envelope at half the beat period is
/// at least [`HALF_PERIOD_RATIO`] of that at the period (a fast song may be tracked at half time).
fn tempo_candidates(mono: &[f32], sample_rate: u32, period: f64, bpm: f64) -> Vec<f64> {
    let (env, _, hop) = dsp::onset_envelope(mono, sample_rate);
    let lag = period / hop as f64;
    let mean = env.iter().sum::<f32>() / env.len().max(1) as f32;
    let e: Vec<f64> = env.iter().map(|v| f64::from(v - mean)).collect();
    let ac = |l: usize| -> f64 {
        if l < 1 || l >= e.len() {
            return 0.0;
        }
        e.iter().zip(&e[l..]).map(|(a, b)| a * b).sum::<f64>() / (e.len() - l) as f64
    };
    let near = |l: f64| (l.round() as i64 - 1..=l.round() as i64 + 1).filter(|&k| k >= 1).map(|k| ac(k as usize)).fold(f64::MIN, f64::max);
    let mut out = vec![bpm];
    if lag >= 4.0 && e.len() > 4 * lag as usize && near(lag) > 0.0 && near(lag / 2.0) >= HALF_PERIOD_RATIO * near(lag) {
        out.push(2.0 * bpm);
    }
    out
}

fn db(rms: f64) -> f32 {
    if rms > 0.0 { (20.0 * rms.log10()).max(f64::from(FLOOR_DB)) as f32 } else { FLOOR_DB }
}

fn rms(x: &[f32]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64).sqrt()
}

fn interval(x: &[f32], a: i64, b: i64) -> &[f32] {
    let a = (a.max(0) as usize).min(x.len());
    let b = (b.max(0) as usize).min(x.len()).max(a);
    &x[a..b]
}

/// Level of each beat interval (dB).
fn beat_energy(mono: &[f32], beats: &[i64]) -> Vec<f32> {
    let end = mono.len() as i64;
    (0..beats.len()).map(|i| db(rms(interval(mono, beats[i], beats.get(i + 1).copied().unwrap_or(end))))).collect()
}

/// Downbeats of a 4/4 song, or `None` when the bar phase is not clear.
fn downbeats(mono: &[f32], sr: u32, beats: &[i64], period: f64) -> Option<Vec<usize>> {
    if beats.len() < 8 {
        return None;
    }
    let (env, n, hop) = dsp::onset_envelope(mono, sr);
    if env.is_empty() {
        return None;
    }
    let lead = dsp::beat_lead(sr);
    let offset = 3 * hop as i64 / 4 - n as i64;
    let onset: Vec<f64> = beats
        .iter()
        .map(|&b| {
            let t = ((b + lead + offset) / hop as i64).clamp(0, env.len() as i64 - 1) as usize;
            let (a, z) = (t.saturating_sub(2), (t + 3).min(env.len()));
            f64::from(env[a..z].iter().copied().fold(0.0, f32::max))
        })
        .collect();
    // one-pole low-pass
    let alpha = 1.0 - (-std::f64::consts::TAU * LOW_HZ / f64::from(sr)).exp();
    let mut y = 0.0f64;
    let lp: Vec<f32> = mono
        .iter()
        .map(|&v| {
            y += alpha * (f64::from(v) - y);
            y as f32
        })
        .collect();
    let quarter = (period / 4.0).max(1.0) as i64;
    let low: Vec<f64> = beats.iter().map(|&b| rms(interval(&lp, b, b + quarter))).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (mo, ml) = (mean(&onset), mean(&low));
    if mo <= 0.0 {
        return None;
    }
    let mut score = [0.0f64; 4];
    let mut count = [0usize; 4];
    for i in 0..beats.len() {
        score[i % 4] += onset[i] / mo + if ml > 0.0 { low[i] / ml } else { 0.0 };
        count[i % 4] += 1;
    }
    for p in 0..4 {
        score[p] /= count[p].max(1) as f64;
    }
    let best = (0..4).max_by(|&a, &b| score[a].total_cmp(&score[b]))?;
    let second = (0..4).filter(|&p| p != best).map(|p| score[p]).fold(f64::MIN, f64::max);
    if score[best] <= 0.0 || score[best] < PHASE_MARGIN * second {
        return None;
    }
    Some((best..beats.len()).step_by(4).collect())
}

fn mean_f32(x: &[f32]) -> f32 {
    if x.is_empty() { 0.0 } else { x.iter().sum::<f32>() / x.len() as f32 }
}

/// Sections of the song from the beat energy; `grid` is the beat index (mod 4) bars start at.
fn sections(energy: &[f32], grid: usize) -> Vec<Section> {
    let n = energy.len();
    if n == 0 {
        return Vec::new();
    }
    // centred moving average over 4 beats (i-2 ..= i+1)
    let smooth: Vec<f32> = (0..n).map(|i| mean_f32(&energy[i.saturating_sub(2)..(i + 2).min(n)])).collect();
    let mut starts = vec![0usize];
    let mut prev: Option<f32> = None;
    // blocks: [0, grid + 4·j) for the first, then 4 beats each
    let mut block_start = 0usize;
    let mut bounds: Vec<usize> = Vec::new();
    while block_start < n {
        let end = if bounds.is_empty() && !grid.is_multiple_of(4) { grid % 4 } else { block_start + 4 };
        let end = end.min(n);
        bounds.push(block_start);
        let e = mean_f32(&smooth[block_start..end]);
        if let Some(p) = prev
            && (e - p).abs() >= BOUNDARY_DB
        {
            starts.push(block_start);
        }
        prev = Some(e);
        block_start = end;
    }
    // runs → sections, then merge short ones
    let mut secs: Vec<(usize, usize)> = starts.iter().enumerate().map(|(i, &s)| (s, starts.get(i + 1).copied().unwrap_or(n))).collect();
    let sec_energy = |s: (usize, usize)| mean_f32(&energy[s.0..s.1]);
    while secs.len() > 1 {
        let Some(i) = (0..secs.len()).filter(|&i| secs[i].1 - secs[i].0 < MIN_SECTION_BEATS).min_by_key(|&i| secs[i].1 - secs[i].0) else {
            break;
        };
        let into_prev = if i == 0 {
            false
        } else if i + 1 == secs.len() {
            true
        } else {
            let e = sec_energy(secs[i]);
            (e - sec_energy(secs[i - 1])).abs() <= (e - sec_energy(secs[i + 1])).abs()
        };
        if into_prev {
            secs[i - 1].1 = secs[i].1;
            secs.remove(i);
        } else {
            secs[i + 1].0 = secs[i].0;
            secs.remove(i);
        }
    }
    let energies: Vec<f32> = secs.iter().map(|&s| sec_energy(s)).collect();
    let lo = energies.iter().copied().fold(f32::MAX, f32::min);
    let hi = energies.iter().copied().fold(f32::MIN, f32::max);
    let third = (hi - lo) / 3.0;
    secs.iter()
        .zip(&energies)
        .map(|(&(a, b), &e)| {
            let level = if third < 0.5 {
                Level::Medium
            } else if e < lo + third {
                Level::Quiet
            } else if e < lo + 2.0 * third {
                Level::Medium
            } else {
                Level::Loud
            };
            Section { start_beat: a, end_beat: b, energy_db: e, level }
        })
        .collect()
}

/// The section start with the largest rise over a previous section of at least 8 beats.
fn find_drop(sections: &[Section]) -> Option<usize> {
    let mut best: Option<(f32, usize)> = None;
    for w in sections.windows(2) {
        let rise = w[1].energy_db - w[0].energy_db;
        if w[0].end_beat - w[0].start_beat >= MIN_SECTION_BEATS && rise >= DROP_DB && best.is_none_or(|(r, _)| rise > r) {
            best = Some((rise, w[1].start_beat));
        }
    }
    best.map(|(_, b)| b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refs(m: &[Vec<f32>]) -> Vec<&[f32]> {
        m.iter().map(Vec::as_slice).collect()
    }

    fn near(beats: &[i64], t: i64, tol: i64) -> bool {
        beats.iter().any(|&b| (b - t).abs() <= tol)
    }

    #[test]
    fn tempo_and_beats_of_generated_music() {
        let sr = 22_050;
        for bpm in [90.0, 120.0, 128.0] {
            let (m, truth) = dsp::test_music(sr, bpm, 16, 1);
            let a = analyze_music(&refs(&m), sr).unwrap();
            let err = (a.bpm - bpm).abs() / bpm;
            assert!(err < 0.01, "bpm {bpm}: got {}", a.bpm);
            let tol = i64::from(sr) * 30 / 1000;
            let lead = dsp::beat_lead(sr);
            let missing = truth.iter().filter(|&&t| t > 2 * tol && t < a.len - 2 * tol && !near(&a.beats, t - lead, tol) && !near(&a.beats, t, tol)).count();
            assert_eq!(missing, 0, "bpm {bpm}: true beats without a detected beat");
            assert!(a.beats.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn accented_clicks_give_downbeats() {
        let sr = 22_050u32;
        let bpm = 120.0;
        let period = f64::from(sr) * 60.0 / bpm;
        let n = 30 * sr as usize;
        let mut x = vec![0f32; n];
        let mut accents = Vec::new();
        let mut k = 0usize;
        loop {
            let start = (k as f64 * period).round() as usize;
            if start >= n {
                break;
            }
            let gain = if k.is_multiple_of(4) {
                accents.push(start as i64);
                0.8
            } else {
                0.4
            };
            for j in 0..(0.03 * f64::from(sr)) as usize {
                if start + j < n {
                    let t = j as f64 / f64::from(sr);
                    x[start + j] += gain * (-t * 150.0).exp() as f32 * (std::f64::consts::TAU * 1000.0 * t).sin() as f32;
                }
            }
            k += 1;
        }
        let a = analyze_music(&[&x], sr).unwrap();
        assert!(!a.downbeats.is_empty(), "warnings: {:?}", a.warnings);
        let tol = i64::from(sr) * 30 / 1000;
        for &d in &a.downbeats {
            assert!(near(&accents, a.beats[d], tol), "downbeat {d} at {} is not an accent", a.beats[d]);
        }
    }

    #[test]
    fn louder_second_half_is_a_drop() {
        let sr = 22_050;
        let (mut m, _) = dsp::test_music(sr, 120.0, 16, 2);
        let half = m[0].len() / 2;
        for ch in &mut m {
            ch[half..].iter_mut().for_each(|v| *v *= 4.0);
        }
        let a = analyze_music(&refs(&m), sr).unwrap();
        let (first, last) = (a.sections.first().unwrap(), a.sections.last().unwrap());
        assert!(last.energy_db > first.energy_db + 6.0);
        assert!(last.level > first.level);
        let d = a.drop.expect("a drop");
        let change = a.beats.iter().position(|&b| b >= half as i64).unwrap();
        assert!(d.abs_diff(change) <= 8, "drop at beat {d}, change at {change}");
        assert_eq!(a.sections.first().unwrap().start_beat, 0);
        assert_eq!(a.sections.last().unwrap().end_beat, a.beats.len());
        assert!(a.sections.windows(2).all(|w| w[0].end_beat == w[1].start_beat));
    }

    #[test]
    fn hostile_inputs_are_errors() {
        let sr = 22_050;
        let silence = vec![0f32; 10 * sr as usize];
        assert!(analyze_music(&[&silence], sr).is_err());
        assert!(analyze_music(&[], sr).is_err());
        assert!(analyze_music(&[&[]], sr).is_err());
        let (m, _) = dsp::test_music(sr, 120.0, 8, 1);
        assert_eq!(analyze_music(&refs(&m), 0), Err(MusicError::InvalidSampleRate));
        let mut nan = m[0].clone();
        nan[1000] = f32::NAN;
        assert!(analyze_music(&[&nan], sr).is_err());
        assert!(analyze_music(&[&[0.5f32]], sr).is_err());
    }
}
