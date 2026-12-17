//! Where the rider is along one axis, over time: the track a crop window follows (pure, `wasm32` clean).
//!
//! Frames come as small luma images. Every frame is reduced to a coarse grid and compared with the one before;
//! the cells that changed more than the rest of the picture (so a shaking camera or a flicker does not count) form
//! a motion-weighted centroid along the axis. Too little motion holds the last position (0.5 at the start),
//! outliers are dropped, and a critically damped follower glides the window so it never jitters. The result is
//! clamped so a window of the given size stays inside the frame.

/// The axis the window moves along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
}

/// A small luma image, row by row, values 0 to 1.
#[derive(Clone, Debug)]
pub struct LumaFrame {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<f32>,
}

/// Cells per side of the comparison grid.
const GRID: usize = 24;
/// Luma change below this is noise.
const NOISE: f32 = 0.05;
/// Least summed motion (in cells) that counts as a subject.
const MIN_MOTION: f64 = 0.075;
/// Observations further than this from the median of their neighbours are dropped.
const OUTLIER: f64 = 0.3;
/// Follow speed of the damped window (1 / s): the window settles in about a second.
const OMEGA: f64 = 2.2;
/// Time step assumed when no times are given (seconds).
const DEFAULT_DT: f64 = 0.25;

fn reduce(f: &LumaFrame) -> Option<Vec<f32>> {
    if f.width == 0 || f.height == 0 || f.luma.len() != f.width.checked_mul(f.height)? {
        return None;
    }
    let mut sum = vec![0.0f32; GRID * GRID];
    let mut n = vec![0u32; GRID * GRID];
    for y in 0..f.height {
        let gy = y * GRID / f.height;
        for x in 0..f.width {
            let gx = x * GRID / f.width;
            let v = f.luma[y * f.width + x];
            let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
            sum[gy * GRID + gx] += v;
            n[gy * GRID + gx] += 1;
        }
    }
    Some(sum.iter().zip(&n).map(|(s, &c)| if c == 0 { 0.0 } else { s / c as f32 }).collect())
}

/// The centre of the motion between two reduced frames along `axis` (0 to 1), or `None` when nothing moved.
fn centroid(prev: &[f32], cur: &[f32], axis: Axis) -> Option<f64> {
    let diff: Vec<f32> = prev.iter().zip(cur).map(|(a, b)| (a - b).abs()).collect();
    let mut sorted = diff.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    let (mut total, mut moment) = (0.0f64, 0.0f64);
    for (i, d) in diff.iter().enumerate() {
        let w = f64::from((d - median - NOISE).max(0.0));
        if w <= 0.0 {
            continue;
        }
        let pos = match axis {
            Axis::X => i % GRID,
            Axis::Y => i / GRID,
        };
        total += w;
        moment += w * (pos as f64 + 0.5) / GRID as f64;
    }
    (total >= MIN_MOTION).then(|| moment / total)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    match v.len() {
        0 => 0.5,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

/// The centre of the window (0 to 1 of the frame's extent along `axis`) for every frame. `times` are the sample
/// times in seconds (same length as `frames`; else a step of 0.25 s is assumed). `window` is the share of the
/// extent the window shows (0 to 1): the centre stays within `window / 2 ..= 1 - window / 2`.
pub fn follow_track(frames: &[LumaFrame], times: &[f64], axis: Axis, window: f64) -> Vec<f64> {
    let window = if window.is_finite() { window.clamp(0.0, 1.0) } else { 1.0 };
    let (lo, hi) = (window / 2.0, 1.0 - window / 2.0);
    let n = frames.len();
    if n == 0 {
        return Vec::new();
    }
    let reduced: Vec<Option<Vec<f32>>> = frames.iter().map(reduce).collect();
    let mut obs: Vec<Option<f64>> = vec![None; n];
    for i in 1..n {
        if let (Some(a), Some(b)) = (&reduced[i - 1], &reduced[i]) {
            obs[i] = centroid(a, b, axis);
        }
    }
    // drop outliers against the median of the observations around
    let kept: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let v = obs[i]?;
            let mut near: Vec<f64> = (i.saturating_sub(3)..(i + 4).min(n)).filter(|&j| j != i).filter_map(|j| obs[j]).collect();
            if near.len() < 2 {
                return Some(v);
            }
            ((v - median(&mut near)).abs() <= OUTLIER).then_some(v)
        })
        .collect();
    // hold the last position; 0.5 before the first
    let mut held = 0.5;
    let target: Vec<f64> = kept
        .iter()
        .map(|o| {
            if let Some(v) = o {
                held = *v;
            }
            held
        })
        .collect();
    let target: Vec<f64> = (0..n)
        .map(|i| {
            let mut w: Vec<f64> = target[i.saturating_sub(1)..(i + 2).min(n)].to_vec();
            median(&mut w)
        })
        .collect();
    // critically damped follower
    let mut out = Vec::with_capacity(n);
    let (mut x, mut v) = (kept.iter().flatten().next().copied().unwrap_or(0.5), 0.0f64);
    for (i, &goal) in target.iter().enumerate() {
        let dt = if times.len() == n && i > 0 { times[i] - times[i - 1] } else { DEFAULT_DT };
        let dt = if dt.is_finite() { dt.clamp(0.0, 2.0) } else { DEFAULT_DT };
        let d = x - goal;
        let e = (-OMEGA * dt).exp();
        let t = v + OMEGA * d;
        x = goal + (d + t * dt) * e;
        v = (v - t * OMEGA * dt) * e;
        if !x.is_finite() || !v.is_finite() {
            x = 0.5;
            v = 0.0;
        }
        out.push(if lo <= hi { x.clamp(lo, hi) } else { 0.5 });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(blob_x: Option<f64>, noise: u32) -> LumaFrame {
        let (w, h) = (64usize, 36usize);
        let mut luma = vec![0.2f32; w * h];
        if let Some(bx) = blob_x {
            let c = (bx * w as f64) as usize;
            for y in 12..24 {
                for x in c.saturating_sub(5)..(c + 5).min(w) {
                    luma[y * w + x] = 0.9;
                }
            }
        }
        let mut s = noise.wrapping_mul(2_654_435_761).wrapping_add(7);
        if noise > 0 {
            for p in &mut luma {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *p += ((s >> 16) % 100) as f32 / 100.0 * 0.04 - 0.02;
            }
        }
        LumaFrame { width: w, height: h, luma }
    }

    fn times(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 * 0.25).collect()
    }

    #[test]
    fn a_moving_blob_is_followed() {
        let frames: Vec<LumaFrame> = (0..40).map(|i| frame(Some(0.15 + 0.7 * i as f64 / 39.0), 0)).collect();
        let t = follow_track(&frames, &times(40), Axis::X, 0.3);
        assert_eq!(t.len(), 40);
        assert!(t[39] > t[2] + 0.3, "{t:?}");
        assert!(t.windows(2).all(|w| w[1] >= w[0] - 0.02), "no jumping back: {t:?}");
    }

    #[test]
    fn a_static_picture_stays_centred() {
        let frames: Vec<LumaFrame> = (0..20).map(|_| frame(Some(0.7), 0)).collect();
        assert!(follow_track(&frames, &times(20), Axis::X, 0.4).iter().all(|&x| (x - 0.5).abs() < 1e-9));
    }

    #[test]
    fn noise_does_not_jitter() {
        let frames: Vec<LumaFrame> = (0..60).map(|i| frame(None, i + 1)).collect();
        let t = follow_track(&frames, &times(60), Axis::X, 0.4);
        assert!(t.iter().all(|&x| (x - 0.5).abs() < 0.05), "{t:?}");
    }

    #[test]
    fn the_window_stays_inside_the_frame() {
        let frames: Vec<LumaFrame> = (0..40).map(|i| frame(Some(if i % 2 == 0 { 0.02 } else { 0.98 }), 0)).collect();
        for window in [0.0, 0.3, 0.5, 1.0, 7.0, f64::NAN] {
            let w = if window.is_finite() { window.clamp(0.0, 1.0) } else { 1.0 };
            for x in follow_track(&frames, &times(40), Axis::X, window) {
                assert!(x >= w / 2.0 - 1e-12 && x <= 1.0 - w / 2.0 + 1e-12, "window {window}: {x}");
            }
        }
    }

    #[test]
    fn hostile_input_does_not_panic() {
        assert!(follow_track(&[], &[], Axis::Y, 0.5).is_empty());
        let bad = vec![
            LumaFrame { width: 0, height: 0, luma: vec![] },
            LumaFrame { width: 4, height: 4, luma: vec![f32::NAN; 16] },
            LumaFrame { width: 4, height: 4, luma: vec![1.0; 3] },
            LumaFrame { width: usize::MAX, height: 2, luma: vec![] },
            LumaFrame { width: 2, height: 2, luma: vec![f32::INFINITY; 4] },
        ];
        let t = follow_track(&bad, &[f64::NAN, 0.0, f64::INFINITY, -1.0, 1.0], Axis::Y, f64::NAN);
        assert_eq!(t.len(), 5);
        assert!(t.iter().all(|x| x.is_finite()));
    }
}
