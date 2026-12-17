//! What the picture shows: the fixed list of things the footage is checked for, the scores of one
//! frame, and how a run of tagged frames becomes reviewed moments. Pure maths on embeddings and
//! numbers, no model in here.
//!
//! A frame's score for a tag is the SigLIP probability `sigmoid(scale * cos + bias)` of its best
//! prompt. A tag is active in a frame when the probability is over the tag's threshold and over half
//! of the best frame of the same clip (relative normalisation: a clip is judged against itself). The
//! strongest active tag labels the frame; neighbouring frames with one label form a moment.

/// One thing to look for.
#[derive(Debug, Clone, Copy)]
pub struct TagDef {
    /// The tag as stored on a moment (lowercase letters and spaces).
    pub name: &'static str,
    /// Sentences the picture is compared with; the best one counts.
    pub prompts: &'static [&'static str],
    /// The moment kind this tag makes: `jump riding crash face people scenic wide other`.
    pub kind: &'static str,
    /// Least probability for the tag to count.
    pub threshold: f32,
    /// 1: the tag is what the user wants to see (rating +1, wins ties against others).
    pub boost: u8,
    /// A frame to avoid: blurry, dark, empty, the camera being handled.
    pub junk: bool,
    /// Short description for the moment.
    pub desc: &'static str,
}

const fn t(name: &'static str, prompts: &'static [&'static str], kind: &'static str, threshold: f32, boost: u8, desc: &'static str) -> TagDef {
    TagDef { name, prompts, kind, threshold, boost, junk: false, desc }
}

const fn junk(name: &'static str, prompts: &'static [&'static str], threshold: f32, desc: &'static str) -> TagDef {
    TagDef { name, prompts, kind: "other", threshold, boost: 0, junk: true, desc }
}

/// The tags, in a fixed order (the order is part of the embedding cache's meaning only through
/// [`PROMPT_VERSION`]: the cache holds image embeddings, never scores).
pub const TAGS: &[TagDef] = &[
    t(
        "jump",
        &["a photo of a mountain biker in the air jumping", "a photo of a mountain biker high in the air above a dirt jump"],
        "jump",
        0.08,
        1,
        "bike jump",
    ),
    t("riding", &["a photo of a person riding a mountain bike on a trail"], "riding", 0.10, 0, "riding"),
    t("crash", &["a photo of a cyclist crashing or falling off a bike"], "crash", 0.06, 1, "crash"),
    t("funny face", &["a close-up photo of a person's face making a funny face", "a close-up photo of a smiling face"], "face", 0.0015, 1, "face"),
    t("group", &["a photo of a group of friends standing and talking"], "people", 0.0001, 0, "friends"),
    t("spectators", &["a photo of spectators watching and cheering"], "people", 0.0005, 0, "spectators"),
    t("bathing", &["a photo of a person swimming in a lake", "a photo of people bathing in water"], "people", 0.01, 1, "bathing"),
    t("beach", &["a photo of people at the beach by a lake"], "people", 0.005, 0, "at the shore"),
    t("lake", &["a photo of a lake landscape with water"], "scenic", 0.01, 0, "lake"),
    t("forest", &["a photo of a forest landscape"], "scenic", 0.005, 0, "forest"),
    t("mountain", &["a photo of a mountain view"], "wide", 0.005, 0, "mountain view"),
    t("town", &["a photo of a town street with buildings"], "scenic", 0.01, 0, "town"),
    t("campfire", &["a photo of a campfire in the evening"], "people", 0.01, 0, "campfire"),
    t("food", &["a photo of people eating food"], "people", 0.005, 0, "eating"),
    t("bike closeup", &["a close-up photo of a bicycle"], "other", 0.12, 0, "bike close-up"),
    junk("blurry", &["a blurry out of focus photo"], 0.20, "blurry"),
    junk("dark", &["a very dark almost black photo"], 0.20, "dark"),
    junk("empty", &["a photo of an empty floor or ceiling with nothing in it"], 0.20, "empty frame"),
    junk("camera handling", &["a photo taken while the camera is being handled, pointing at the ground or at a hand"], 0.20, "camera handling"),
    junk("camera carried", &["a first-person view from a helmet camera showing the handlebars and the ground"], 0.30, "camera carried past a bike"),
];

/// Bump when [`TAGS`] prompts change: derived results are recomputed, embeddings stay valid.
pub const PROMPT_VERSION: u32 = 6;

/// The tag by name.
pub fn tag_index(name: &str) -> Option<usize> {
    TAGS.iter().position(|t| t.name == name)
}

/// A frame's tag probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameScores {
    /// Seconds of the file (the middle of the frame's interval).
    pub t: f64,
    /// One probability per entry of [`TAGS`].
    pub p: Vec<f32>,
}

/// `sigmoid(scale * cos + bias)` of two vectors (normalised here).
pub fn probability(image: &[f32], text: &[f32], scale: f32, bias: f32) -> f32 {
    let dot: f32 = image.iter().zip(text).map(|(a, b)| a * b).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let d = norm(image) * norm(text);
    if !(d.is_finite() && d > 0.0) {
        return 0.0;
    }
    let z = scale * (dot / d) + bias;
    1.0 / (1.0 + (-z.clamp(-60.0, 60.0)).exp())
}

/// Per-tag probabilities of every frame, from the frame embeddings (`dim` numbers each) and the
/// prompt embeddings (`prompt_embeddings[tag][prompt]`).
pub fn score_frames(times: &[f64], embeddings: &[f32], dim: usize, prompt_embeddings: &[Vec<Vec<f32>>], scale: f32, bias: f32) -> Vec<FrameScores> {
    if dim == 0 {
        return Vec::new();
    }
    times
        .iter()
        .zip(embeddings.chunks_exact(dim))
        .map(|(&t, e)| FrameScores {
            t,
            p: prompt_embeddings.iter().map(|prompts| prompts.iter().map(|q| probability(e, q, scale, bias)).fold(0.0f32, f32::max)).collect(),
        })
        .collect()
}

/// A tag counts in a frame when it is at least this share of the clip's best frame for that tag.
const RELATIVE: f32 = 0.5;
/// Decades over the threshold at which a tag's strength is full.
const FULL_DECADES: f32 = 1.5;
/// A moment is at least this long (seconds), and at most [`MAX_MOMENT_S`].
pub const MIN_MOMENT_S: f64 = 2.5;
pub const MAX_MOMENT_S: f64 = 8.0;
/// A frame is still in the air while its jump probability is at least this share of the best one.
const AIR_SHARE: f32 = 0.3;
/// Air that resumes this soon (seconds) after the last frame in the air is the same train of riders.
const TRAIN_GAP_S: f64 = 4.5;
/// Longest train (first frame in the air to the last, seconds); also the longest jump moment.
pub const MAX_TRAIN_S: f64 = 16.0;
/// From the last frame in the air to the landing (seconds).
const LANDING_AFTER_AIR_S: f64 = 0.4;
/// Run-in kept before the first frame in the air (seconds).
const BEFORE_TAKEOFF_S: f64 = 1.0;
/// Ride-out kept after the landing (seconds).
const AFTER_LANDING_S: f64 = 0.7;
/// Runs of one label this close (seconds) are one moment.
pub const MERGE_GAP_S: f64 = 1.0;
/// A cheer or onset this close to the key (seconds) raises the rating.
pub const CHEER_S: f64 = 2.0;
/// Most moments one clip gets.
pub const MAX_MOMENTS: usize = 400;

/// What one frame shows: its strongest tag and how strongly (0..1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Label {
    pub tag: usize,
    pub strength: f32,
}

fn strength(tag: usize, p: f32) -> f32 {
    // SigLIP probabilities differ by orders of magnitude between prompts, so strength is measured in
    // decades over the tag's own threshold: FULL_DECADES above it is full strength.
    let thr = TAGS[tag].threshold.max(1e-9);
    if p.is_nan() || p <= thr {
        return 0.0;
    }
    // a tag whose threshold is high can't climb FULL_DECADES before the probability ends at 1: its
    // full strength is a probability of 0.9, so a clear jump rates as high as a clear swim
    let reach = FULL_DECADES.min((0.9 / thr).log10()).max(0.1);
    ((p / thr).log10() / reach).clamp(0.0, 1.0)
}

/// The label of every frame (`None`: nothing in the list is visible).
pub fn label_frames(frames: &[FrameScores]) -> Vec<Option<Label>> {
    let mut best = vec![0.0f32; TAGS.len()];
    for f in frames {
        for (b, &p) in best.iter_mut().zip(&f.p) {
            *b = b.max(p);
        }
    }
    frames
        .iter()
        .map(|f| {
            let mut top: Option<(f32, Label)> = None;
            for (tag, &p) in f.p.iter().enumerate().take(TAGS.len()) {
                if !p.is_finite() || p < TAGS[tag].threshold || p < RELATIVE * best[tag] {
                    continue;
                }
                let s = strength(tag, p);
                let rank = s * (1.0 + 0.25 * f32::from(TAGS[tag].boost));
                if top.is_none_or(|(r, _)| rank > r) {
                    top = Some((rank, Label { tag, strength: s }));
                }
            }
            top.map(|x| x.1)
        })
        .collect()
}

/// A moment found by looking.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    pub in_s: f64,
    pub key_s: f64,
    pub out_s: f64,
    pub rating: u8,
    pub keep: bool,
    pub kind: &'static str,
    pub desc: String,
    pub tags: Vec<String>,
}

struct Run {
    tag: Option<usize>,
    from: usize,
    to: usize,
}

fn runs_of(labels: &[Option<Label>], times: &[f64]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (i, l) in labels.iter().enumerate() {
        let tag = l.map(|l| l.tag);
        match runs.last_mut() {
            Some(r) if r.tag == tag => r.to = i,
            _ => runs.push(Run { tag, from: i, to: i }),
        }
    }
    // a short interruption between two runs of one label is part of them
    loop {
        let merge = (1..runs.len().saturating_sub(1)).find(|&k| {
            let (a, x, b) = (&runs[k - 1], &runs[k], &runs[k + 1]);
            a.tag.is_some() && a.tag == b.tag && times[x.to] - times[x.from] + dt_at(times, x.from) <= MERGE_GAP_S
        });
        let Some(k) = merge else { break };
        let to = runs[k + 1].to;
        runs[k - 1].to = to;
        runs.drain(k..=k + 1);
    }
    runs
}

fn dt_at(times: &[f64], i: usize) -> f64 {
    let a = i.checked_sub(1).map(|j| times[i] - times[j]);
    let b = times.get(i + 1).map(|n| n - times[i]);
    a.or(b).filter(|d| d.is_finite() && *d > 0.0).unwrap_or(1.0)
}

/// Moments of one clip from its frames: runs of one label (gaps up to [`MERGE_GAP_S`] merged), at
/// least [`MIN_MOMENT_S`] and at most [`MAX_MOMENT_S`] long (a longer run is split at its best
/// frame), keyed on the frame where the main tag peaks. A moment is rated by the main tag's
/// strength, +1 for the tags the user cares about (jump, crash, face, bathing), +1 when a cheer or
/// sudden sound in `cheers` (seconds) is within [`CHEER_S`] of the key; blurry, dark and empty
/// frames are rejected (rating 0, not kept).
pub fn moments_from_frames(frames: &[FrameScores], duration_s: f64, cheers: &[f64]) -> Vec<Found> {
    let times: Vec<f64> = frames.iter().map(|f| f.t).collect();
    if frames.is_empty()
        || frames.iter().any(|f| f.p.len() != TAGS.len())
        || !duration_s.is_finite()
        || duration_s <= 0.0
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|w| w[1] <= w[0])
    {
        return Vec::new();
    }
    let labels = label_frames(frames);
    let clip = Clip { frames, duration_s, cheers };
    let mut out: Vec<Found> = Vec::new();
    for run in runs_of(&labels, &times) {
        let Some(tag) = run.tag else { continue };
        let mut stack = vec![(run.from, run.to)];
        let mut guard = 0usize;
        while let Some((a, z)) = stack.pop() {
            guard += 1;
            if guard > 4 * frames.len() + 8 || out.len() >= MAX_MOMENTS {
                break;
            }
            let kind = TAGS[tag].kind;
            // a run inside a train already found is part of it
            if kind == "jump" && out.iter().any(|m| m.kind == kind && times[a] >= m.in_s && times[z] <= m.out_s) {
                continue;
            }
            let dt = dt_at(&times, a);
            let (lo, hi) = ((times[a] - dt / 2.0).max(0.0), (times[z] + dt / 2.0).min(duration_s));
            let best = (a..=z).max_by(|&x, &y| frames[x].p[tag].total_cmp(&frames[y].p[tag]).then(y.cmp(&x))).unwrap_or(a);
            // a train of jumps is never split below MAX_TRAIN_S
            let longest = if kind == "jump" { MAX_TRAIN_S } else { MAX_MOMENT_S };
            if hi - lo > longest {
                // the moment around the best frame, the rest on both sides
                let start = (times[best] - longest / 2.0).max(lo).min(hi - longest);
                let end = start + longest;
                out.push(found(&clip, tag, (a, z), best, (start, end)));
                let left: Vec<usize> = (a..=z).filter(|&i| times[i] + dt_at(&times, i) / 2.0 <= start).collect();
                let right: Vec<usize> = (a..=z).filter(|&i| times[i] - dt_at(&times, i) / 2.0 >= end).collect();
                if let (Some(&f), Some(&l)) = (left.first(), left.last()) {
                    stack.push((f, l));
                }
                if let (Some(&f), Some(&l)) = (right.first(), right.last()) {
                    stack.push((f, l));
                }
            } else {
                out.push(found(&clip, tag, (a, z), best, (lo, hi)));
            }
        }
    }
    // riding into a jump is its run-in, already part of the jump moment: on its own it would compete
    // with the jump and, rated as high, cut the edit right before the take-off. Riding that also
    // reaches past the jump keeps its longest part outside it, if that still makes a moment.
    let flights: Vec<(f64, f64)> = out.iter().filter(|m| matches!(m.kind, "jump" | "crash")).map(|m| (m.in_s, m.out_s)).collect();
    out.retain_mut(|m| {
        if m.kind != "riding" {
            return true;
        }
        for &(a, z) in &flights {
            if m.in_s < z && m.out_s > a {
                let (before, after) = (a - m.in_s, m.out_s - z);
                if before >= after {
                    m.out_s = a;
                } else {
                    m.in_s = z;
                }
            }
        }
        // riding inside a jump leaves nothing (or less than nothing)
        let len = m.out_s - m.in_s;
        if len.is_nan() || len < MIN_MOMENT_S {
            return false;
        }
        m.key_s = m.key_s.max(m.in_s).min(m.out_s);
        true
    });
    out.sort_by(|a, b| a.in_s.total_cmp(&b.in_s));
    out
}

/// What [`found`] reads besides the run itself.
struct Clip<'a> {
    frames: &'a [FrameScores],
    duration_s: f64,
    cheers: &'a [f64],
}

fn found(c: &Clip, tag: usize, (a, z): (usize, usize), best: usize, span: (f64, f64)) -> Found {
    let Clip { frames, duration_s, cheers } = *c;
    let def = &TAGS[tag];
    let mut key = frames[best].t.clamp(span.0, span.1);
    // at least MIN_MOMENT_S, around the key, inside the file
    let (mut lo, mut hi) = span;
    if hi - lo < MIN_MOMENT_S {
        lo = (key - MIN_MOMENT_S / 2.0).max(0.0);
        hi = (lo + MIN_MOMENT_S).min(duration_s);
        lo = (hi - MIN_MOMENT_S).max(0.0);
    }
    // a jump is its whole flight, never cut in the air: from a little before the first frame of
    // the flight to a little after the landing, keyed on the landing (the cut puts that on a beat).
    // The most jump-like frame is often the take-off, with the air still to come.
    if matches!(def.kind, "jump" | "crash") {
        let floor = def.threshold.max(AIR_SHARE * frames[best].p[tag]);
        let air = |i: usize| frames[i].p[tag] >= floor;
        // riders who jump the same line one after another (a train) are one flight: air that
        // resumes within TRAIN_GAP_S of the last air frame belongs to it, forwards and backwards
        let (mut f, mut l) = (best, best);
        while let Some(n) = (l + 1..frames.len()).take_while(|&i| frames[i].t - frames[l].t <= TRAIN_GAP_S).find(|&i| air(i)) {
            if frames[n].t - frames[f].t > MAX_TRAIN_S {
                break;
            }
            l = n;
        }
        while let Some(n) = (0..f).rev().take_while(|&i| frames[f].t - frames[i].t <= TRAIN_GAP_S).find(|&i| air(i)) {
            if frames[l].t - frames[n].t > MAX_TRAIN_S {
                break;
            }
            f = n;
        }
        let landing = (frames[l].t + LANDING_AFTER_AIR_S).min(duration_s);
        lo = lo.min((frames[f].t - BEFORE_TAKEOFF_S).max(0.0));
        hi = hi.max((landing + AFTER_LANDING_S).min(duration_s));
        key = landing.clamp(lo, hi);
    }
    let s = strength(tag, frames[best].p[tag]);
    // other tags that hold in a third of the frames
    let n = (z - a + 1) as f32;
    let mut tags = vec![def.name.to_string()];
    for (k, d) in TAGS.iter().enumerate().filter(|(k, _)| *k != tag) {
        let hits = (a..=z).filter(|&i| frames[i].p.get(k).is_some_and(|&p| p >= d.threshold)).count() as f32;
        if hits >= n / 3.0 && hits > 0.0 {
            tags.push(d.name.to_string());
        }
    }
    tags.truncate(6);
    let cheered = cheers.iter().any(|&c| (c - key).abs() <= CHEER_S);
    let (rating, keep) = if def.junk {
        (0, false)
    } else {
        let base = 1 + (3.0 * s).round() as u8;
        // plain scenery is a breather, never the star: capped below people and action
        let r = base + def.boost + u8::from(cheered);
        (if matches!(def.kind, "scenic" | "wide") { r.min(3) } else { r }, true)
    };
    Found { in_s: lo, key_s: key, out_s: hi.max(lo + 0.2), rating: rating.min(5), keep, kind: def.kind, desc: def.desc.to_string(), tags }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clear_jump_is_as_strong_as_a_clear_swim() {
        // the jump threshold is high, so its probability ends near 1 long before swims run out of decades
        let (jump, bathing) = (tag_index("jump").unwrap(), tag_index("bathing").unwrap());
        assert!(strength(jump, 0.9) >= strength(bathing, 0.9) - 1e-3);
        assert!(strength(jump, 0.9) > strength(jump, 0.3));
    }

    #[test]
    fn a_jump_moment_holds_the_whole_flight_and_is_keyed_on_the_landing() {
        // the take-off looks most like a jump (frame 10), the rider stays in the air to frame 16
        let j = idx("jump");
        let mut spec = vec![(usize::MAX, 0.0f32); 30];
        for (i, p) in [(10, 0.9), (11, 0.5), (12, 0.45), (13, 0.4), (14, 0.4), (15, 0.35), (16, 0.3)] {
            spec[i] = (j, p);
        }
        let f = frames(&spec, 0.25);
        let m = moments_from_frames(&f, 7.5, &[]);
        let jump = m.iter().find(|m| m.kind == "jump").unwrap();
        let last_air = f[16].t;
        assert!(jump.out_s > last_air + 0.3, "ends at {} before the landing after {last_air}", jump.out_s);
        assert!(jump.key_s > last_air, "keyed at {} in the air", jump.key_s);
        assert!(jump.in_s < f[10].t, "starts at {} after the take-off", jump.in_s);
    }

    #[test]
    fn riding_into_a_jump_is_not_a_moment_of_its_own() {
        // riding up to the lip (frames 0-11), the flight right after (12-15), riding away later
        let (r, j) = (idx("riding"), idx("jump"));
        let mut spec = vec![(r, 0.6f32); 40];
        for (i, p) in [(12, 0.9), (13, 0.6), (14, 0.5), (15, 0.4)] {
            spec[i] = (j, p);
        }
        let m = moments_from_frames(&frames(&spec, 0.25), 10.0, &[]);
        let jump = m.iter().find(|m| m.kind == "jump").unwrap();
        assert!(m.iter().filter(|x| x.kind == "riding").all(|x| x.out_s <= jump.in_s || x.in_s >= jump.out_s), "{m:?}");
        assert!(m.iter().any(|x| x.kind == "riding"), "riding away from it is still a moment: {m:?}");
    }

    #[test]
    fn riding_seen_inside_a_jump_does_not_break_the_moments() {
        // a riding frame in the middle of the flight, and the flight longer than the riding around it
        let (r, j) = (idx("riding"), idx("jump"));
        let mut spec = vec![(usize::MAX, 0.0f32); 40];
        for i in 8..30 {
            spec[i] = (j, 0.8);
        }
        for i in 17..21 {
            spec[i] = (r, 0.9);
        }
        let m = moments_from_frames(&frames(&spec, 0.25), 10.0, &[]);
        assert!(m.iter().all(|x| x.in_s <= x.key_s && x.key_s <= x.out_s), "{m:?}");
        assert!(m.iter().any(|x| x.kind == "jump"), "{m:?}");
    }

    #[test]
    fn riders_jumping_one_after_another_are_one_moment_keyed_after_the_last_landing() {
        let j = idx("jump");
        let mut spec = vec![(usize::MAX, 0.0f32); 60];
        for start in [5, 16, 27] {
            for k in 0..5 {
                spec[start + k] = (j, if start == 5 && k == 0 { 0.9 } else { 0.6 });
            }
        }
        let f = frames(&spec, 0.2);
        let m = moments_from_frames(&f, 12.0, &[]);
        let jumps: Vec<&Found> = m.iter().filter(|m| m.kind == "jump").collect();
        assert_eq!(jumps.len(), 1, "{jumps:?}");
        let train = jumps[0];
        assert!(train.in_s < f[5].t, "starts at {} after the first take-off", train.in_s);
        assert!(train.key_s > f[31].t, "keyed at {} before the last rider lands", train.key_s);
        assert!(train.out_s > f[31].t + 0.3);
    }

    fn frames(spec: &[(usize, f32)], dt: f64) -> Vec<FrameScores> {
        spec.iter()
            .enumerate()
            .map(|(i, &(tag, p))| {
                let mut v = vec![0.0f32; TAGS.len()];
                if tag < TAGS.len() {
                    v[tag] = p;
                }
                FrameScores { t: (i as f64 + 0.5) * dt, p: v }
            })
            .collect()
    }

    fn idx(n: &str) -> usize {
        tag_index(n).unwrap()
    }

    #[test]
    fn a_probability_follows_the_angle_and_survives_bad_input() {
        let a = [1.0, 0.0];
        assert!(probability(&a, &[1.0, 0.0], 10.0, -5.0) > probability(&a, &[0.0, 1.0], 10.0, -5.0));
        assert_eq!(probability(&a, &[0.0, 0.0], 10.0, -5.0), 0.0);
        assert!(probability(&a, &[f32::NAN, 1.0], 10.0, -5.0).is_finite());
    }

    #[test]
    fn gaps_up_to_a_second_merge_and_longer_ones_split() {
        // (jumps merge over longer gaps: a train of riders, see the train test)
        let j = idx("funny face");
        let mut spec = vec![(j, 0.8); 3];
        spec.push((99, 0.0));
        spec.extend(vec![(j, 0.8); 3]);
        let one = moments_from_frames(&frames(&spec, 1.0), 30.0, &[]);
        assert_eq!(one.len(), 1, "{one:?}");
        let mut spec = vec![(j, 0.8); 3];
        spec.extend(vec![(99, 0.0); 3]);
        spec.extend(vec![(j, 0.8); 3]);
        let two = moments_from_frames(&frames(&spec, 1.0), 30.0, &[]);
        assert_eq!(two.len(), 2, "{two:?}");
        assert!(two[0].out_s <= two[1].in_s + 1e-9);
    }

    #[test]
    fn moments_are_between_the_minimum_and_the_maximum_and_keyed_on_the_peak() {
        let f = idx("forest");
        let mut spec = vec![(f, 0.6); 30];
        spec[17].1 = 0.9;
        let ms = moments_from_frames(&frames(&spec, 1.0), 30.0, &[]);
        assert!(ms.len() >= 4, "a long run is split: {ms:?}");
        for m in &ms {
            assert!(m.out_s - m.in_s <= MAX_MOMENT_S + 1e-9 && m.out_s - m.in_s >= MIN_MOMENT_S - 1e-9, "{m:?}");
            assert!(m.in_s >= 0.0 && m.out_s <= 30.0 && m.in_s <= m.key_s && m.key_s <= m.out_s);
        }
        let main = ms.iter().find(|m| m.in_s <= 17.5 && m.out_s >= 17.5).unwrap();
        assert!((main.key_s - 17.5).abs() < 1e-9, "key at the best frame, got {}", main.key_s);
        // one lonely frame still makes a clip of the minimum length
        let one = moments_from_frames(&frames(&[(99, 0.0), (idx("jump"), 0.7), (99, 0.0), (99, 0.0)], 1.0), 4.0, &[]);
        assert_eq!(one.len(), 1);
        assert!(one[0].out_s - one[0].in_s >= MIN_MOMENT_S - 1e-9);
    }

    #[test]
    fn what_the_user_cares_about_and_cheers_rate_higher_and_blur_is_rejected() {
        let (j, fo, bl) = (idx("jump"), idx("forest"), idx("blurry"));
        // equally clear in every tag: the same factor over each tag's own threshold
        let run = |tag: usize, cheers: &[f64]| moments_from_frames(&frames(&[(tag, TAGS[tag].threshold * 4.0); 4], 1.0), 20.0, cheers);
        let jump = run(j, &[]);
        let forest = run(fo, &[]);
        assert!(jump[0].rating > forest[0].rating, "jump {} forest {}", jump[0].rating, forest[0].rating);
        let cheered = run(fo, &[2.0]);
        assert!(cheered[0].rating > forest[0].rating);
        let far = run(fo, &[15.0]);
        assert_eq!(far[0].rating, forest[0].rating);
        let blurry = run(bl, &[2.0]);
        assert_eq!((blurry[0].rating, blurry[0].keep), (0, false));
        assert!(forest[0].keep && jump[0].rating <= 5);
        assert_eq!(jump[0].kind, "jump");
    }

    #[test]
    fn a_tag_is_judged_against_the_best_frame_of_its_clip() {
        let fo = idx("forest");
        // the weak frames are over the absolute threshold but far below the clip's best one
        let mut spec = vec![(fo, 0.15); 6];
        spec.push((fo, 0.9));
        let labels = label_frames(&frames(&spec, 1.0));
        assert!(labels[0].is_none() && labels[6].is_some());
    }

    #[test]
    fn hostile_input_gives_nothing_or_stays_bounded() {
        assert!(moments_from_frames(&[], 10.0, &[]).is_empty());
        let f = frames(&[(idx("jump"), 0.9); 3], 1.0);
        assert!(moments_from_frames(&f, f64::NAN, &[]).is_empty());
        assert!(moments_from_frames(&f, 10.0, &[f64::NAN, f64::INFINITY]).len() == 1);
        let mut bad = f.clone();
        bad[1].t = bad[0].t;
        assert!(moments_from_frames(&bad, 10.0, &[]).is_empty());
        let long = frames(&vec![(idx("forest"), 0.8); 20_000], 0.25);
        assert!(moments_from_frames(&long, 5_000.0, &[]).len() <= MAX_MOMENTS);
        let short = FrameScores { t: 1.0, p: vec![0.9] };
        assert!(moments_from_frames(&[short], 5.0, &[]).is_empty());
    }
}
