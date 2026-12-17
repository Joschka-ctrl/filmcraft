//! Snap Cuts to the Beat: takes the user's own timeline (clips in order, own cuts) as a guide and
//! moves every cut onto a beat of a song. Order and content stay; a clip gets at most `max_shift`
//! longer or shorter (one beat), later clips move up, the total length is free.
//!
//! Walking the clips in order, clip k starts on beat `p` and ends on the beat whose distance to
//! `p` is closest to the clip's own length (within `max_shift`, never under two beats). Among the
//! choices it prefers (a) no cut of the footage inside a flight (someone in the air) and (b) the
//! landing of a jump (the clip's key) on a beat, then the smallest change.

use filmcraft_time::{FrameRate, Tick};

use crate::plan::Flight;

/// One clip of the user's timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapClip {
    pub media: u64,
    pub src_in: Tick,
    pub src_out: Tick,
    pub media_duration: Tick,
    /// Landing time of a jump in the source, when the clip holds one.
    pub key: Option<Tick>,
}

/// A clip as placed on the beats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapPlaced {
    pub media: u64,
    pub src_in: Tick,
    pub src_out: Tick,
    /// Start on the timeline (a beat).
    pub at: Tick,
    pub dur: Tick,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapPlan {
    pub clips: Vec<SnapPlaced>,
    pub length: Tick,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SnapError {
    NoClips,
    NoBeats,
    BadBeats,
    BadShift,
    /// The clip (0-based) has an empty or impossible range.
    BadClip(usize),
    /// The song has no room left for the clip (0-based).
    SongTooShort(usize),
}

impl std::fmt::Display for SnapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoClips => write!(f, "there are no clips to snap"),
            Self::NoBeats => write!(f, "the song has too few beats"),
            Self::BadBeats => write!(f, "the beats are not in order"),
            Self::BadShift => write!(f, "the largest change must be more than zero"),
            Self::BadClip(i) => write!(f, "clip {} has an empty or impossible range", i + 1),
            Self::SongTooShort(i) => write!(f, "the song is too short: no beats left for clip {}", i + 1),
        }
    }
}

impl std::error::Error for SnapError {}

fn inside(flights: &[Flight], media: u64, t: Tick) -> bool {
    flights.iter().any(|f| f.media == media && f.from < t && t < f.to)
}

/// Snap the cuts of `clips` to `beats`; see the module docs.
pub fn snap_cuts(beats: &[Tick], clips: &[SnapClip], flights: &[Flight], max_shift: Tick, fr: FrameRate) -> Result<SnapPlan, SnapError> {
    if clips.is_empty() {
        return Err(SnapError::NoClips);
    }
    if max_shift <= Tick::ZERO {
        return Err(SnapError::BadShift);
    }
    if beats.len() < 3 {
        return Err(SnapError::NoBeats);
    }
    let first = fr.snap(beats[0]);
    let mut b: Vec<Tick> = Vec::with_capacity(beats.len());
    for &t in beats {
        let v = fr.snap(t) - first;
        if t < Tick::ZERO || b.last().is_some_and(|&p| v <= p) {
            return Err(SnapError::BadBeats);
        }
        b.push(v);
    }
    let frame = Tick::from_seconds_f64(1.0 / fr.as_f64().max(1.0));
    let mut out: Vec<SnapPlaced> = Vec::with_capacity(clips.len());
    let mut warnings: Vec<String> = Vec::new();
    let mut p = 0usize;
    for (k, c) in clips.iter().enumerate() {
        let d = c.src_out - c.src_in;
        if c.src_in < Tick::ZERO || d <= Tick::ZERO || c.src_out > c.media_duration {
            return Err(SnapError::BadClip(k));
        }
        // end beats: close to the clip's own length, at least two beats, inside the footage
        let fits = |e: usize| b[e] - b[p] <= c.media_duration;
        let mut ends: Vec<usize> = ((p + 2)..b.len()).filter(|&e| fits(e) && ((b[e] - b[p]) - d).0.abs() <= max_shift.0).collect();
        if ends.is_empty() {
            let near = ((p + 2)..b.len()).filter(|&e| fits(e)).min_by_key(|&e| ((b[e] - b[p]) - d).0.abs());
            let near = near.or_else(|| ((p + 1)..b.len()).filter(|&e| fits(e)).min_by_key(|&e| ((b[e] - b[p]) - d).0.abs()));
            let Some(e) = near else { return Err(SnapError::SongTooShort(k)) };
            warnings.push(format!("clip {} could not stay within one beat of its length", k + 1));
            ends.push(e);
        }
        let mut best: Option<((usize, usize, i64), usize, Tick)> = None;
        for &e in &ends {
            let dur = b[e] - b[p];
            let mut starts: Vec<Tick> = vec![c.src_in];
            if let Some(key) = c.key {
                for &bj in &b[p + 1..e] {
                    starts.push(key - (bj - b[p]));
                }
            }
            for f in flights.iter().filter(|f| f.media == c.media) {
                for t in [f.from, f.to, f.to + frame, f.from - frame] {
                    starts.push(t);
                    starts.push(t - dur);
                }
            }
            for s0 in starts {
                let s1 = fr.snap(s0).max(Tick::ZERO).min(c.media_duration - dur);
                if s1 < Tick::ZERO || (s1 - c.src_in).0.abs() > max_shift.0 {
                    continue;
                }
                let s2 = s1 + dur;
                let hits = usize::from(inside(flights, c.media, s1)) + usize::from(inside(flights, c.media, s2));
                let key_miss = c.key.is_some_and(|key| {
                    let at = b[p] + (key - s1);
                    !(s1 < key && key < s2) || !b[p..=e].iter().any(|&x| (x - at).0.abs() <= frame.0 / 2)
                });
                let cost = (dur - d).0.abs() + (s1 - c.src_in).0.abs();
                let score = (hits, usize::from(key_miss), cost);
                if best.as_ref().is_none_or(|(bs, _, _)| score < *bs) {
                    best = Some((score, e, s1));
                }
            }
        }
        let Some((score, e, s1)) = best else { return Err(SnapError::BadClip(k)) };
        if score.0 > 0 {
            warnings.push(format!("clip {} starts or ends in the air; no beat avoids it", k + 1));
        }
        let dur = b[e] - b[p];
        out.push(SnapPlaced { media: c.media, src_in: s1, src_out: s1 + dur, at: b[p], dur });
        p = e;
    }
    Ok(SnapPlan { length: b[p], clips: out, warnings })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FR: FrameRate = FrameRate::FPS_25;
    const S: i64 = 254_016_000_000;

    fn secs(x: f64) -> Tick {
        Tick((x * S as f64) as i64)
    }

    fn beats(n: usize) -> Vec<Tick> {
        (0..n).map(|i| secs(0.4 * i as f64)).collect()
    }

    fn clip(media: u64, a: f64, b: f64) -> SnapClip {
        SnapClip { media, src_in: secs(a), src_out: secs(b), media_duration: secs(60.0), key: None }
    }

    fn clips() -> Vec<SnapClip> {
        vec![clip(1, 1.0, 3.3), clip(2, 5.0, 6.9), clip(1, 10.0, 12.7), clip(3, 0.0, 2.0)]
    }

    #[test]
    fn every_cut_is_on_a_beat_and_each_clip_changes_by_at_most_a_beat() {
        let bt = beats(80);
        let max = secs(0.4);
        let p = snap_cuts(&bt, &clips(), &[], max, FR).unwrap();
        let grid: Vec<Tick> = bt.iter().map(|&t| FR.snap(t) - FR.snap(bt[0])).collect();
        assert_eq!(p.clips.len(), 4);
        let mut end = Tick::ZERO;
        for (c, o) in p.clips.iter().zip(clips()) {
            assert_eq!(c.at, end, "no gap");
            assert!(grid.contains(&c.at) && grid.contains(&(c.at + c.dur)));
            assert!(((c.dur - (o.src_out - o.src_in)).0).abs() <= max.0);
            assert_eq!(c.src_out - c.src_in, c.dur);
            assert!(c.src_in >= Tick::ZERO && c.src_out <= o.media_duration);
            assert_eq!(c.media, o.media);
            end = c.at + c.dur;
        }
        assert_eq!(p.length, end);
    }

    #[test]
    fn a_flight_at_the_natural_out_point_is_avoided() {
        let bt = beats(80);
        let cl = vec![clip(1, 1.0, 3.3)];
        // the clip would end at 3.3 s, in the air from 3.0 s to 3.6 s
        let fl = [Flight { media: 1, from: secs(3.0), to: secs(3.6) }];
        let p = snap_cuts(&bt, &cl, &fl, secs(0.4), FR).unwrap();
        let c = &p.clips[0];
        assert!(!(fl[0].from < c.src_out && c.src_out < fl[0].to), "out {}", c.src_out.seconds());
        assert!(!(fl[0].from < c.src_in && c.src_in < fl[0].to));
        assert!(p.warnings.is_empty());
    }

    #[test]
    fn the_landing_goes_on_a_beat() {
        let bt = beats(80);
        let mut c = clip(1, 1.0, 3.2);
        c.key = Some(secs(2.1));
        let p = snap_cuts(&bt, &[c], &[], secs(0.4), FR).unwrap();
        let c = &p.clips[0];
        let at = c.at + (secs(2.1) - c.src_in);
        let grid: Vec<Tick> = bt.iter().map(|&t| FR.snap(t) - FR.snap(bt[0])).collect();
        let frame = secs(1.0 / 25.0);
        assert!(grid.iter().any(|&g| (g - at).0.abs() <= frame.0 / 2), "landing at {}", at.seconds());
    }

    #[test]
    fn hostile_input_is_an_error() {
        let bt = beats(10);
        let cl = clips();
        assert_eq!(snap_cuts(&bt, &[], &[], secs(0.4), FR), Err(SnapError::NoClips));
        assert_eq!(snap_cuts(&[], &cl, &[], secs(0.4), FR), Err(SnapError::NoBeats));
        assert_eq!(snap_cuts(&[Tick::ZERO; 5], &cl, &[], secs(0.4), FR), Err(SnapError::BadBeats));
        assert_eq!(snap_cuts(&[Tick(5), Tick(3), Tick(1)], &cl, &[], secs(0.4), FR), Err(SnapError::BadBeats));
        assert_eq!(snap_cuts(&bt, &cl, &[], Tick::ZERO, FR), Err(SnapError::BadShift));
        let mut empty = clip(1, 2.0, 2.0);
        assert_eq!(snap_cuts(&bt, &[empty.clone()], &[], secs(0.4), FR), Err(SnapError::BadClip(0)));
        empty.src_out = secs(99.0);
        assert_eq!(snap_cuts(&bt, &[empty], &[], secs(0.4), FR), Err(SnapError::BadClip(0)));
        assert!(matches!(snap_cuts(&bt, &cl, &[], secs(0.4), FR), Err(SnapError::SongTooShort(_))));
    }
}
