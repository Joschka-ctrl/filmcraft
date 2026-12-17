//! Beat-aligned cut planning: which highlight goes where on the song.
//!
//! ```text
//! beats ─► snap to the frame grid, shift so beat 0 is time 0:  b[i] = snap(beat i) − snap(beat 0)
//! slots ─► the song is tiled into clips of 2, 4, 6, 8, 12 or 16 beats by dynamic programming over
//!          (position, last length): cuts on beats and, where possible, on 8-beat phrase boundaries;
//!          longer clips in quiet parts, shorter in loud ones, the last 8 beats before the drop speed
//!          up (2 to 4 beats, down to 1 s), a hero shot of at least 8 beats starts at the drop, no
//!          three equal lengths in a row, a deterministic variety, the pace option scales the
//!          favoured length (slow ×1.5, fast ×0.66) without forcing it; no clip under 2 s outside
//!          the build-up (1 s inside), at most max_beats, ending at the last beat edge ≤ target
//! rank  ─► Energy: slots by class (drop > Loud > Medium > Quiet), sources by score;
//!          Chronological: slots in time, the same best sources in recorded order
//! fill  ─► per slot, in that order, an unused source with enough media:
//!            * Energy: of the kind the slot wants (drop: action; first, last and quiet slots:
//!              scenic, then face; others: action, then face, then scenic), the best one that is
//!              not from the file of a neighbouring clip and does not look like a neighbour
//!              (mean colour) when another one of the first few candidates does;
//!            * a source with a bounded event span makes the slot grow (taking over the pending
//!              slots after it, up to max_beats, never into the build-up and never to a third equal
//!              length) so the whole padded event fits; face and scenic shots grow it to 8 beats;
//!            * Story: after six action shots the next one is a scenic or face shot;
//!          else the best sources again (another sub-range when possible, with a warning); else the
//!          slot is split and the part that fits gets the best source (≥ min_beats); else the edit ends
//! cut   ─► the key time of the shot (the landing) goes on a beat inside the slot, 50–85 % of the way
//!          (nearest to 70 %), src_in = key − (beat − slot start), kept ≥ 0.5 s into the file and
//!          inside the media, snapped to the frame grid
//! ```
//!
//! Pure and bounded: at most [`MAX_PLACEMENTS`] placements, [`MAX_BEATS`] beats and [`MAX_SOURCES`]
//! sources; hostile inputs are errors or warnings, never panics.

use std::collections::{BTreeMap, HashMap, VecDeque};

use filmcraft_time::{FrameRate, Tick};

use crate::beats::Level;
use crate::highlights::Kind;

/// Most placements one plan holds.
pub const MAX_PLACEMENTS: usize = 10_000;
/// Most beats looked at.
pub const MAX_BEATS: usize = 200_000;
/// Most sources looked at.
pub const MAX_SOURCES: usize = 2_000;
/// Most beats `max_beats` may name.
pub const MAX_CLIP_BEATS: u32 = 1_024;
/// Sources tried when the material is reused.
const REUSE_POOL: usize = 32;
/// Earlier uses of a source looked at when reusing it.
const REUSE_LOOKBACK: usize = 16;
/// Sources looked at for a slot when choosing one that looks different from its neighbours.
const LOOK_AHEAD: usize = 16;
/// Longest padded event span (seconds) a slot is grown for; longer segments are plain ranges.
const MAX_EVENT_SPAN_S: f64 = 8.0;
/// The key time sits this far into the slot at the earliest, at the latest and by preference.
const KEY_MIN: f64 = 0.5;
const KEY_MAX: f64 = 0.85;
const KEY_PREFERRED: f64 = 0.7;
/// A cut starts at least this far into the file (seconds): the first moments are the camera being handled.
const FILE_EDGE_S: f64 = 0.5;
/// Colours (each channel) closer than this look alike; such shots are not put next to each other when there is a choice.
const SIMILAR_COLOUR: f32 = 0.04;
/// Colours (each channel) closer than this are taken to be one place (a run of shots).
const LOCATION_COLOUR: f32 = 0.15;
/// Longest run of shots from one place in the story order.
const MAX_RUN: usize = 4;
/// Unused shots (in recorded order) the story order chooses among for a slot.
pub const STORY_WINDOW: usize = 6;
/// Action shots in a row after which the next shot is a calm or face one.
const BREATHER_AFTER: usize = 6;

/// How fast the cuts follow each other: the length the tiling favours (never forces). The medium
/// base is the smallest power-of-two number of beats that lasts at least [`MIN_CLIP_S`], doubled
/// below 100 BPM when that stays within [`MEDIUM_MAX_S`]; slow is ×1.5 of it, fast ×0.66.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pace {
    Slow,
    Medium,
    Fast,
}

/// Shortest clip of the medium pace (seconds).
pub const MIN_CLIP_S: f64 = 2.5;
/// Longest clip the medium pace doubles to below 100 BPM (seconds).
const MEDIUM_MAX_S: f64 = 5.6;
/// Shortest clip of the fast pace (seconds).
const FAST_MIN_S: f64 = 1.5;

/// Beats of a clip of `pace` at a beat period of `period_s` seconds.
fn pace_beats(pace: Pace, period_s: f64) -> usize {
    let p = if period_s.is_finite() { period_s.max(1e-3) } else { 0.5 };
    let mut base = 1usize;
    while (base as f64) * p < MIN_CLIP_S && base < MAX_CLIP_BEATS as usize {
        base *= 2;
    }
    if p > 0.6 && (base * 2) as f64 * p <= MEDIUM_MAX_S {
        base *= 2;
    }
    match pace {
        Pace::Medium => base,
        Pace::Slow => base * 2,
        Pace::Fast => {
            let half = base / 2;
            if half >= 1 && half as f64 * p >= FAST_MIN_S { half } else { base }
        }
    }
}

/// Beats of a face or scenic clip at least (8 to 16).
const SLOW_BEATS: usize = 8;

/// Beats a clip needs for `src`: the padded event with the key time 50 to 85 % in, on the ladder.
fn needed_beats(src: &Source, period_s: f64) -> usize {
    let secs = |t: Tick| t.seconds().max(0.0);
    let (pre, post) = (secs(src.peak - src.start), secs(src.end - src.peak));
    let need = (pre + post).max(pre / KEY_MAX).max(post * 2.0);
    let beats = (need / period_s.max(1e-3)).ceil() as usize;
    let n = LADDER.iter().copied().find(|&l| l >= beats).unwrap_or(16);
    if src.kind == Kind::Action { n } else { n.max(SLOW_BEATS) }
}

/// Clip lengths the music-driven tiling chooses from (beats).
const LADDER: [usize; 6] = [2, 4, 6, 8, 12, 16];
/// Index of "no size yet" and of a size off the ladder in the tiling state.
const NO_SIZE: usize = 7;
const OFF_LADDER: usize = 6;
/// Shortest clip outside the build-up (seconds) and inside it.
pub const MIN_SLOT_S: f64 = 2.0;
pub const MIN_BUILDUP_S: f64 = 1.0;
/// Beats before the drop in which the cuts speed up.
pub const BUILDUP_BEATS: usize = 8;
/// Beats of a phrase: cuts should fall on its boundaries.
pub const PHRASE_BEATS: usize = 8;
/// Beats of the hero shot after the drop.
const HERO_BEATS: usize = 8;

fn ladder_index(s: usize) -> usize {
    LADDER.iter().position(|&l| l == s).unwrap_or(OFF_LADDER)
}

/// What the tiling of the song into clips needs.
struct Tiling<'a> {
    period_s: f64,
    limit: usize,
    min_beats: usize,
    max_beats: usize,
    pace: Pace,
    levels: &'a [Level],
    /// Section edges (without the drop), sorted.
    bounds: &'a [usize],
    drop: Option<usize>,
    /// Cost of a clip that crosses an 8-beat phrase boundary.
    phrase_miss: f32,
}

/// Cheap deterministic variety, 0..1.
fn jitter(p: usize, s: usize) -> f32 {
    let h = (p as u64).wrapping_mul(2_654_435_761).wrapping_add((s as u64).wrapping_mul(40_503));
    ((h >> 7) % 100) as f32 / 100.0
}

/// The clip lengths that may start at beat `p`.
fn sizes_at(t: &Tiling, p: usize) -> Vec<usize> {
    let build = t.drop.is_some_and(|d| p < d && p + BUILDUP_BEATS >= d);
    let min_s = if build { MIN_BUILDUP_S } else { MIN_SLOT_S };
    let lo = ((min_s / t.period_s).ceil() as usize).max(t.min_beats).max(1);
    let mut hi = if build { 4 } else { t.max_beats }.min(t.limit - p);
    // a cut at the start of the build-up and at the drop
    let start_build = t.drop.map(|d| d.saturating_sub(BUILDUP_BEATS)).filter(|&x| x > p);
    if let Some(d) = t.drop.filter(|&d| d > p) {
        hi = hi.min(d - p);
    }
    if let Some(x) = start_build {
        hi = hi.min(x - p);
    }
    let mut v: Vec<usize> = LADDER.iter().copied().filter(|&s| s >= lo && s <= hi).collect();
    // lengths that end on the next phrase boundary, the drop or the end
    let mut ends = vec![t.limit, (p / PHRASE_BEATS + 1) * PHRASE_BEATS];
    ends.extend(t.drop.filter(|&d| d > p));
    ends.extend(start_build);
    for e in ends {
        let s = e.saturating_sub(p);
        if s >= lo && s <= hi && !v.contains(&s) {
            v.push(s);
        }
    }
    v
}

/// Tile beats `0..=limit` into clips: lengths from the ladder that fit the song's structure (longer
/// in quiet parts, quicker before the drop, a long hero shot right after it, cuts on phrase
/// boundaries) and vary (no three equal in a row). Returns `(first beat, beats)` of every clip.
fn tile(t: &Tiling) -> Option<Vec<(usize, usize)>> {
    const STATES: usize = 16;
    let n = t.limit + 1;
    if t.limit == 0 {
        return None;
    }
    let base = pace_beats(Pace::Medium, t.period_s) as f64
        * match t.pace {
            Pace::Slow => 1.5,
            Pace::Medium => 1.0,
            Pace::Fast => 0.66,
        };
    let mut cost = vec![f32::INFINITY; n * STATES];
    let mut size = vec![0u16; n * STATES];
    let mut prev = vec![0u8; n * STATES];
    cost[NO_SIZE * 2] = 0.0;
    for p in 0..t.limit {
        let sizes = sizes_at(t, p);
        let level = t.levels.get(p).copied().unwrap_or(Level::Medium);
        let build = t.drop.is_some_and(|d| p < d && p + BUILDUP_BEATS >= d);
        for st in 0..STATES {
            let here = cost[p * STATES + st];
            if !here.is_finite() {
                continue;
            }
            let (li, eq) = (st / 2, st % 2 == 1);
            let last = LADDER.get(li).copied().unwrap_or(0);
            for &s in &sizes {
                let end = p + s;
                let mut c = 0.0f32;
                if !build {
                    c += 3.0 * ((s as f64 / base.max(1.0)).ln().abs()) as f32;
                } else {
                    c += 0.15 * s as f32;
                }
                match level {
                    Level::Quiet if s < 12 => c += (12 - s) as f32 * 0.12,
                    Level::Loud if s > 8 => c += (s - 8) as f32 * 0.08,
                    _ => {}
                }
                if t.drop == Some(p) && s < HERO_BEATS.min(t.max_beats) {
                    c += 50.0;
                }
                let inside = |x: usize| x > p && x < end;
                if t.drop.is_some_and(inside) {
                    c += 1000.0;
                }
                let lo = t.bounds.partition_point(|&x| x <= p);
                let hi = t.bounds.partition_point(|&x| x < end);
                c += hi.saturating_sub(lo) as f32;
                c += t.phrase_miss * ((end - 1) / PHRASE_BEATS - p / PHRASE_BEATS) as f32;
                if end.is_multiple_of(PHRASE_BEATS) {
                    c -= 0.5;
                    if end.is_multiple_of(2 * PHRASE_BEATS) {
                        c -= 0.25;
                    }
                } else if !end.is_multiple_of(4) {
                    c += 0.6;
                }
                if s == last {
                    c += 1.0;
                    if eq && !build && sizes.len() > 1 {
                        c += 3.0;
                    }
                }
                c += 0.9 * jitter(p, s);
                let ns = ladder_index(s) * 2 + usize::from(s == last);
                let at = end * STATES + ns;
                if here + c < cost[at] {
                    cost[at] = here + c;
                    size[at] = s as u16;
                    prev[at] = st as u8;
                }
            }
        }
    }
    // the end: within a phrase of the limit, the last clip long
    let mut best: Option<(f32, usize, usize)> = None;
    for p in t.limit.saturating_sub(PHRASE_BEATS - 1).max(1)..=t.limit {
        for st in 0..STATES {
            let c = cost[p * STATES + st];
            if !c.is_finite() {
                continue;
            }
            let last = usize::from(size[p * STATES + st]);
            let total = c + 2.0 * (t.limit - p) as f32 + if last < 12 { (12 - last) as f32 * 0.1 } else { 0.0 };
            if best.is_none_or(|(b, _, _)| total < b) {
                best = Some((total, p, st));
            }
        }
    }
    let (_, mut p, mut st) = best?;
    let mut out = Vec::new();
    while p > 0 {
        let s = usize::from(size[p * STATES + st]);
        let from = st;
        st = usize::from(prev[p * STATES + from]);
        p = p.checked_sub(s)?;
        out.push((p, s));
        if s == 0 {
            return None;
        }
    }
    out.reverse();
    Some(out)
}

/// Where the best highlights go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Order {
    /// In the order they were recorded.
    Chronological,
    /// The strongest in the loudest parts of the song.
    Energy,
    /// The trip in the order it was recorded, shots of one place together in runs of 2 to 4; the
    /// song only decides the best action on the drop and, among the next [`STORY_WINDOW`] shots, an
    /// action shot in loud parts and a scenic or face shot in quiet ones.
    #[default]
    Story,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Length of the edit, counted from the first beat.
    pub target: Tick,
    pub pace: Pace,
    pub min_beats: u32,
    pub max_beats: u32,
    pub order: Order,
    pub frame_rate: FrameRate,
    /// `true`: fill the target (lengthen clips, reuse material when there is too little). `false`:
    /// the material decides the length: no lengthening, no reuse, the edit ends when the shots run
    /// out and at the last [`PHRASE_BEATS`] boundary it reaches.
    pub fill: bool,
}

/// One highlight segment of a media item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    pub media: u64,
    pub media_duration: Tick,
    pub start: Tick,
    pub end: Tick,
    pub peak: Tick,
    pub score: f32,
    pub recorded_order: u32,
    /// What kind of shot it is (decides where in the song it goes).
    pub kind: Kind,
    /// Mean colour of the key frame, 0..1.
    pub signature: [f32; 3],
    /// The part of the media a clip may be cut from (a reviewed moment and a little around it);
    /// `None`: the whole media.
    pub window: Option<(Tick, Tick)>,
    /// An establishing shot: preferred as the first shot of the edit.
    pub opener: bool,
    /// A moment the user marked: never left out for length, and the best one takes the drop.
    pub favourite: bool,
}

impl Source {
    fn lo(&self) -> Tick {
        self.window.map_or(Tick::ZERO, |w| w.0.max(Tick::ZERO))
    }

    fn hi(&self) -> Tick {
        self.window.map_or(self.media_duration, |w| w.1.min(self.media_duration))
    }

    /// How much of the media a clip of this source can be cut from.
    fn room(&self) -> Tick {
        (self.hi() - self.lo()).max(Tick::ZERO)
    }
}

/// A clip on the edit: `dur` of `media` from `src_in`, placed at `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub media: u64,
    pub src_in: Tick,
    pub at: Tick,
    pub dur: Tick,
    /// Index into the `sources` slice of [`plan`].
    pub source_index: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Contiguous, in time order, starting at `Tick::ZERO`.
    pub placements: Vec<Placement>,
    /// End of the last placement.
    pub length: Tick,
    pub warnings: Vec<String>,
    /// Clips dropped from the end to finish on a phrase boundary (only when not filling).
    pub trimmed: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    TooFewBeats,
    TooMany(&'static str),
    BadBeats,
    NoSources,
    BadTarget,
    BadOptions(&'static str),
    /// The target is shorter than one clip.
    TargetTooShort,
    /// No source holds a clip of the shortest length.
    NothingFits,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::TooFewBeats => f.write_str("the song needs at least two beats to cut to"),
            PlanError::TooMany(what) => write!(f, "too many {what}"),
            PlanError::BadBeats => f.write_str("the beats are not increasing positions on the frame grid"),
            PlanError::NoSources => f.write_str("there are no usable highlights to cut"),
            PlanError::BadTarget => f.write_str("the target length must be positive"),
            PlanError::BadOptions(why) => write!(f, "invalid options: {why}"),
            PlanError::TargetTooShort => f.write_str("the target length is shorter than one clip; raise the target or lower minBeats"),
            PlanError::NothingFits => f.write_str("no highlight is long enough for a clip of the shortest length"),
        }
    }
}

impl std::error::Error for PlanError {}

#[derive(Clone, Copy)]
struct Slot {
    /// First beat.
    i: usize,
    /// Beats.
    n: usize,
    /// 0 quiet, 1 medium, 2 loud, 3 drop.
    class: u8,
    /// `SLOT_PENDING`, `SLOT_DONE`, `SLOT_ABSORBED` or `SLOT_UNFILLED`.
    state: u8,
}

fn class_of(l: Level) -> u8 {
    match l {
        Level::Quiet => 0,
        Level::Medium => 1,
        Level::Loud => 2,
    }
}

/// What the clips of an edit are cut from: the song's beats, structure and the options.
struct SlotCtx<'a> {
    b: &'a [Tick],
    target: Tick,
    pace: Pace,
    period_s: f64,
    min_beats: usize,
    max_beats: usize,
    levels: &'a [Level],
    /// Section edges and the drop, sorted.
    bounds: &'a [usize],
    drop: Option<usize>,
    drop_end: Option<usize>,
}

impl SlotCtx<'_> {
    fn class(&self, i: usize) -> u8 {
        match (self.drop, self.drop_end) {
            (Some(d), Some(e)) if i >= d && i < e => 3,
            _ => class_of(self.levels[i]),
        }
    }

    /// The slots, in time order, and whether the song ran out before the target. The tiling by
    /// music structure; the same length everywhere when that finds no way.
    fn slots(&self, warnings: &mut Vec<String>) -> (Vec<Slot>, bool) {
        let nb = self.b.len();
        let limit = self.b.partition_point(|&x| x <= self.target).saturating_sub(1);
        let plain: Vec<usize> = self.bounds.iter().copied().filter(|&x| Some(x) != self.drop).collect();
        let tiling = Tiling {
            period_s: self.period_s,
            limit,
            min_beats: self.min_beats,
            max_beats: self.max_beats,
            pace: self.pace,
            levels: self.levels,
            bounds: &plain,
            drop: self.drop,
            phrase_miss: 0.8,
        };
        let mut slots: Vec<Slot> = Vec::new();
        if let Some(tiles) = tile(&tiling) {
            for (i, n) in tiles {
                if slots.len() >= MAX_PLACEMENTS {
                    warnings.push(format!("the edit is capped at {MAX_PLACEMENTS} clips"));
                    break;
                }
                slots.push(Slot { i, n, class: self.class(i), state: SLOT_PENDING });
            }
            return (slots, limit == nb - 1);
        }
        self.uniform(warnings)
    }

    /// Slots of one length ([`pace_beats`]), cut short at section edges and the end.
    fn uniform(&self, warnings: &mut Vec<String>) -> (Vec<Slot>, bool) {
        let (b, nb) = (self.b, self.b.len());
        let mut slots: Vec<Slot> = Vec::new();
        let (mut i, mut bp) = (0usize, 0usize);
        loop {
            if slots.len() >= MAX_PLACEMENTS {
                warnings.push(format!("the edit is capped at {MAX_PLACEMENTS} clips"));
                return (slots, false);
            }
            if i + 1 >= nb {
                return (slots, true);
            }
            let mut n = pace_beats(self.pace, self.period_s).clamp(self.min_beats, self.max_beats).min(nb - 1 - i);
            while n > 0 && b[i + n] > self.target {
                n -= 1;
            }
            if n < self.min_beats {
                return (slots, i + self.min_beats > nb - 1);
            }
            while bp < self.bounds.len() && self.bounds[bp] <= i {
                bp += 1;
            }
            if let Some(&next) = self.bounds.get(bp) {
                let d = next - i;
                if d < n && d >= self.min_beats && (b[i + d] - b[i]).seconds() >= MIN_CLIP_S.min(b[i + n].seconds() - b[i].seconds()) {
                    n = d;
                }
            }
            slots.push(Slot { i, n, class: self.class(i), state: SLOT_PENDING });
            i += n;
        }
    }
}

/// Shortest clip of a material-driven edit (seconds).
pub const MATERIAL_MIN_S: f64 = 1.5;
/// Clip lengths of a material-driven edit (beats).
const MATERIAL_LADDER: [usize; 5] = [4, 6, 8, 12, 16];
/// Clip lengths (beats) of an action moment longer than the ladder's 16 beats (a train of riders).
const MATERIAL_LONG_LADDER: [usize; 2] = [24, 32];

/// How many beats the clip of `src` starting at beat `p` lasts: the smallest of 4, 6, 8, 12 and 16
/// (8 or more for calm and face shots) that holds the whole moment, never past the handles of the
/// moment, a little longer when that lands on a phrase boundary or avoids a third equal length.
/// `None`: the moment cannot make a clip (under 4 beats or [`MATERIAL_MIN_S`] within its handles).
fn material_beats(src: &Source, b: &[Tick], p: usize, max_beats: usize, lens: &[usize]) -> Option<usize> {
    let room = src.room();
    let moment = src.end - src.start;
    // an action moment that the longest ordinary clip cannot hold (a train of riders) may take 24 or
    // 32 beats, unless the caller capped clips below 16
    let top = max_beats.min(MATERIAL_LADDER[MATERIAL_LADDER.len() - 1]);
    let long = src.kind == Kind::Action && max_beats >= MATERIAL_LADDER[MATERIAL_LADDER.len() - 1] && p + top < b.len() && b[p + top] - b[p] < moment;
    let longest = MATERIAL_LONG_LADDER[MATERIAL_LONG_LADDER.len() - 1];
    let max_beats = if long { longest } else { max_beats };
    let reach = b[p + 1..].partition_point(|&x| x - b[p] <= room).min(max_beats);
    let floor = if src.kind == Kind::Action || src.favourite { 4 } else { 8 };
    let ladder: &[usize] = if long { &MATERIAL_LONG_LADDER } else { &MATERIAL_LADDER };
    // the clip holds the moment and a beat that puts the key far enough in for the run-in before the take-off
    let want = ladder
        .iter()
        .copied()
        .find(|&n| n >= floor && p + n < b.len() && b[p + n] - b[p] >= moment && holds_run_in(src, b, p, n))
        .unwrap_or(max_beats.min(if long { longest } else { top }));
    let n = want.min(reach);
    if n < 4 || p + n >= b.len() || b[p + n] - b[p] < Tick::from_seconds_f64(MATERIAL_MIN_S) {
        return None;
    }
    let cost = |c: usize| {
        let triple = lens.len() >= 2 && lens[lens.len() - 1] == c && lens[lens.len() - 2] == c;
        (u8::from(triple) * 4 + u8::from(!(p + c).is_multiple_of(PHRASE_BEATS)), c)
    };
    (n..=(n + 2).min(reach)).filter(|&c| p + c < b.len() && (c == n || holds_run_in(src, b, p, c))).min_by_key(|&c| cost(c))
}

/// The edit when the material decides its length: every shot gets a clip sized from its own moment
/// (see [`material_beats`]), in recorded order (best first for [`Order::Energy`]), an establishing
/// shot first, never two clips of one file in a row, no shot twice. It ends when the shots run out
/// (on the last phrase boundary when that drops at most two clips) or the song does.
/// Beats of a typical clip in material mode, when a moment's own size can't be worked out.
const MATERIAL_TYPICAL_BEATS: usize = 6;
/// Most moments one file gives to a material-mode edit (favourites don't count).
const MATERIAL_PER_FILE: usize = 2;
/// Most of the song (percent of its beats) one kind of shot fills while other kinds are left.
const MATERIAL_KIND_SHARE_PCT: usize = 45;
/// Most of the song the action fills: it is what the film is about, but calm shots and faces get a word in.
const MATERIAL_ACTION_SHARE_PCT: usize = 65;
/// Scores this close count as equally good when the material edit picks its moments.
const MATERIAL_TIE: f32 = 0.01;

/// The time a rider is in the air in a file: from a little before take-off to the landing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flight {
    pub media: u64,
    pub from: Tick,
    pub to: Tick,
}

/// Whether some beat of the `n`-beat clip from beat `p` can carry the key time so that the run-in
/// (start of the moment to the key) and the run-out (key to its end) both fit and the key is not
/// past [`KEY_MAX`] of the clip.
fn holds_run_in(src: &Source, b: &[Tick], p: usize, n: usize) -> bool {
    if src.kind == Kind::Scenic || p + n >= b.len() {
        return true;
    }
    let dur = b[p + n] - b[p];
    let peak = src.peak.max(src.start).min(src.end);
    let (pre, post) = (peak - src.start, src.end - peak);
    (1..n).any(|j| {
        let o = b[p + j] - b[p];
        o >= pre && o.0 as f64 >= KEY_MIN * dur.0 as f64 && o.0 as f64 <= KEY_MAX * dur.0 as f64 && dur - o >= post
    })
}

/// The clip of `n` beats from beat `p` and where it starts in the file; when its start or end is in
/// a flight of the file, the nearest length (up to `limit` beats) whose start and end are not.
fn flight_clear(src: &Source, b: &[Tick], p: usize, n: usize, limit: usize, flights: &[Flight], fr: FrameRate) -> (usize, Tick) {
    let at0 = cut_in(src, &b[p..=p + n], &[], fr).0;
    let clear =
        |at: Tick, dur: Tick| flights.iter().filter(|f| f.media == src.media).all(|f| !(at > f.from && at < f.to) && !(at + dur > f.from && at + dur < f.to));
    if clear(at0, b[p + n] - b[p]) {
        return (n, at0);
    }
    let (room, moment) = (src.room(), src.end - src.start);
    let mut cands: Vec<usize> = (4..=limit).filter(|&c| c != n && p + c < b.len()).collect();
    cands.sort_by_key(|&c| (c.abs_diff(n), c));
    for c in cands {
        let dur = b[p + c] - b[p];
        if dur < Tick::from_seconds_f64(MATERIAL_MIN_S) || dur > room || dur < moment || !holds_run_in(src, b, p, c) {
            continue;
        }
        let at = cut_in(src, &b[p..=p + c], &[], fr).0;
        if clear(at, dur) {
            return (c, at);
        }
    }
    (n, at0)
}

fn plan_material(
    b: &[Tick],
    drop: Option<usize>,
    sources: &[Source],
    valid: &[usize],
    flights: &[Flight],
    opt: &Options,
    mut warnings: Vec<String>,
) -> Result<Plan, PlanError> {
    let fr = opt.frame_rate;
    let mut order: Vec<usize> = valid.to_vec();
    if opt.order == Order::Energy {
        order.sort_by(|&x, &y| sources[y].score.total_cmp(&sources[x].score).then(x.cmp(&y)));
    } else {
        order.sort_by_key(|&k| (sources[k].recorded_order, sources[k].start, k));
    }
    // More material than the song holds: keep the best moments (favourites always), then tell them in
    // the order above. Otherwise the song would only ever reach the first files of the day.
    // Best first, at most MATERIAL_PER_FILE moments of one file (no back-and-forth between two
    // files), until the chosen clips fill the song with about two clips to spare.
    let song_beats = b.len().saturating_sub(1);
    let mut best = order.clone();
    best.sort_by(|&x, &y| sources[y].favourite.cmp(&sources[x].favourite).then(sources[y].score.total_cmp(&sources[x].score)).then(x.cmp(&y)));
    let (mut chosen, mut beats) = (Vec::new(), 0usize);
    let mut per_file: Vec<(u64, usize)> = Vec::new();
    // with enough files, one moment each: two of one file end up alternating with a neighbour
    let mut files: Vec<u64> = order.iter().map(|&k| sources[k].media).collect();
    files.sort_unstable();
    files.dedup();
    let per_file_cap = if files.len() * MATERIAL_TYPICAL_BEATS >= song_beats { 1 } else { MATERIAL_PER_FILE };
    // a mix: no kind of shot takes more than its share of the song while other kinds wait (a lake
    // afternoon full of swims must not push every ride out); a second pass fills what is left
    let kind_cap =
        |k: Kind| (song_beats * if k == Kind::Action { MATERIAL_ACTION_SHARE_PCT } else { MATERIAL_KIND_SHARE_PCT } / 100).max(MATERIAL_TYPICAL_BEATS);
    // files whose better moment waits for the second pass: a weaker moment of theirs must not take its place
    let mut held: Vec<u64> = Vec::new();
    let mut kind_beats = [0usize; 3];
    let kind_ix = |k: Kind| match k {
        Kind::Action => 0,
        Kind::Face => 1,
        Kind::Scenic => 2,
    };
    let mut passed_over = Vec::new();
    // where in the day each moment is, to spread equal ratings over all of it
    let mut chrono: Vec<usize> = order.clone();
    chrono.sort_by_key(|&k| (sources[k].recorded_order, sources[k].start, k));
    let mut rank = vec![0usize; sources.len()];
    for (i, &k) in chrono.iter().enumerate() {
        rank[k] = i;
    }
    let mut pool = best;
    loop {
        if beats >= song_beats + 2 * MATERIAL_TYPICAL_BEATS {
            break;
        }
        let allowed = |k: usize| sources[k].favourite || per_file.iter().find(|e| e.0 == sources[k].media).map_or(0, |e| e.1) < per_file_cap;
        let Some(first) = pool.iter().position(|&k| allowed(k)) else { break };
        // the best still allowed; among moments rated as high, the one furthest in the day from
        // those chosen, so ties don't all go to the morning and the evening session is not lost
        let top = pool[first];
        let pick = if sources[top].favourite {
            first
        } else {
            pool.iter()
                .enumerate()
                .filter(|&(_, &k)| !sources[k].favourite && sources[top].score - sources[k].score <= MATERIAL_TIE && allowed(k))
                .max_by_key(|&(i, &k)| (chosen.iter().map(|&c: &usize| rank[c].abs_diff(rank[k])).min().unwrap_or(usize::MAX), std::cmp::Reverse(i)))
                .map_or(first, |(i, _)| i)
        };
        let k = pool.remove(pick);
        let m = sources[k].media;
        if !sources[k].favourite && (held.contains(&m) || kind_beats[kind_ix(sources[k].kind)] >= kind_cap(sources[k].kind)) {
            held.push(m);
            passed_over.push(k);
            continue;
        }
        let n = material_beats(&sources[k], b, 0, opt.max_beats.max(1) as usize, &[]).unwrap_or(MATERIAL_TYPICAL_BEATS);
        kind_beats[kind_ix(sources[k].kind)] += n;
        match per_file.iter_mut().find(|e| e.0 == m) {
            Some(e) => e.1 += 1,
            None => per_file.push((m, 1)),
        }
        beats += n;
        chosen.push(k);
    }
    // the song still has room: the best of what the mix passed over, one per file as before
    for k in passed_over {
        if beats >= song_beats + 2 * MATERIAL_TYPICAL_BEATS {
            break;
        }
        let m = sources[k].media;
        if per_file.iter().find(|e| e.0 == m).map_or(0, |e| e.1) >= per_file_cap {
            continue;
        }
        match per_file.iter_mut().find(|e| e.0 == m) {
            Some(e) => e.1 += 1,
            None => per_file.push((m, 1)),
        }
        beats += material_beats(&sources[k], b, 0, opt.max_beats.max(1) as usize, &[]).unwrap_or(MATERIAL_TYPICAL_BEATS);
        chosen.push(k);
    }
    order.retain(|k| chosen.contains(k));
    let opener = order.iter().copied().filter(|&k| sources[k].opener).max_by(|&x, &y| sources[x].score.total_cmp(&sources[y].score).then(y.cmp(&x)));
    if let Some(k) = opener {
        order.retain(|&x| x != k);
        order.insert(0, k);
    }
    let mut remaining: VecDeque<usize> = order.into();
    // the stretches of the files already used: (media, from, to)
    let mut used: Vec<(u64, Tick, Tick)> = Vec::new();
    let mut done: Vec<(usize, usize, usize, Tick)> = Vec::new();
    let (mut p, mut skipped, mut lens) = (0usize, 0usize, Vec::<usize>::new());
    let mut drop_done = !sources.iter().any(|s| s.favourite);
    // what each queued moment will roughly take, to thin the queue when the song can't hold it all
    let est: Vec<usize> =
        sources.iter().map(|s| material_beats(s, b, 0, opt.max_beats.max(1) as usize, &[]).unwrap_or(0).max(MATERIAL_TYPICAL_BEATS) + 1).collect();
    while p + 1 < b.len() && done.len() < MAX_PLACEMENTS {
        // the day must reach its end: drop the weakest queued moments (never favourites) that don't fit
        let left = b.len().saturating_sub(1).saturating_sub(p);
        // enough other shots stay queued to reach the drop, which the best favourite takes
        let keep_before_drop = match drop {
            Some(d) if !drop_done && d > p => (d - p) / MATERIAL_TYPICAL_BEATS + 1,
            _ => 0,
        };
        while remaining.iter().map(|&k| est[k]).sum::<usize>() > left + MATERIAL_TYPICAL_BEATS
            && remaining.iter().filter(|&&k| !sources[k].favourite).count() > keep_before_drop
        {
            let weakest = remaining
                .iter()
                .enumerate()
                .filter(|e| !sources[*e.1].favourite)
                .min_by(|x, y| sources[*x.1].score.total_cmp(&sources[*y.1].score).then(y.0.cmp(&x.0)))
                .map(|e| e.0);
            let Some(w) = weakest else { break };
            remaining.remove(w);
        }
        let last = done.last().map(|d| sources[d.2].media);
        let elsewhere = |k: usize| Some(sources[k].media) != last;
        let favourites: usize = remaining.iter().filter(|&&k| sources[k].favourite).map(|&k| est[k]).sum();
        // the favourites are not left out when the song is running out of beats, and the best one takes the drop
        let urgent = favourites > 0 && b.len() - 1 - p <= favourites + MATERIAL_TYPICAL_BEATS;
        let at_drop = drop.is_some_and(|d| p >= d) && !drop_done;
        let want_favourite = urgent || at_drop;
        // while the drop is still ahead the best favourite is kept for it; the others come in when urgent
        let for_drop = match drop {
            Some(d) if !drop_done && !at_drop && d > p => {
                remaining.iter().copied().filter(|&k| sources[k].favourite).max_by(|&x, &y| sources[x].score.total_cmp(&sources[y].score).then(y.cmp(&x)))
            }
            _ => None,
        };
        let pos = if want_favourite {
            // the drop belongs to the best favourite even when its file came just before
            let best = |&&k: &&usize| (sources[k].favourite && Some(k) != for_drop && (at_drop || elsewhere(k))).then_some(k);
            remaining
                .iter()
                .filter_map(|k| best(&k))
                .max_by(|&x, &y| sources[x].score.total_cmp(&sources[y].score).then(y.cmp(&x)))
                .and_then(|k| remaining.iter().position(|&r| r == k))
        } else {
            None
        };
        // favourites wait for the drop while it is still ahead, if anything else can fill the slot
        let drop_ahead = drop.is_some() && !drop_done;
        let Some(pos) = pos
            .or_else(|| remaining.iter().position(|&k| elsewhere(k) && !(drop_ahead && sources[k].favourite)))
            .or_else(|| remaining.iter().position(|&k| elsewhere(k)))
        else {
            break;
        };
        let Some(k) = remaining.remove(pos) else { break };
        if at_drop && sources[k].favourite {
            drop_done = true;
        }
        // the handles stop where an earlier clip of the same file already used the footage
        let mut src = sources[k];
        let (mut lo, mut hi) = (src.lo(), src.hi());
        for &(_, a, z) in used.iter().filter(|u| u.0 == src.media) {
            if z <= src.peak {
                lo = lo.max(z);
            } else if a >= src.peak {
                hi = hi.min(a);
            }
        }
        src.window = Some((lo, hi));
        let Some(n) = material_beats(&src, b, p, opt.max_beats as usize, &lens) else {
            skipped += 1;
            continue;
        };
        // a clip that would run over the drop ends on it when it is still a clip (the favourite starts there)
        let (n, limit) = match drop {
            Some(d) if !drop_done && !src.favourite && p < d && d < p + n && d - p >= 4 && b[d] - b[p] >= Tick::from_seconds_f64(MATERIAL_MIN_S) => {
                (d - p, d - p)
            }
            _ => {
                let cap = opt.max_beats.max(1) as usize;
                (
                    n,
                    if src.kind == Kind::Action && cap >= MATERIAL_LADDER[MATERIAL_LADDER.len() - 1] {
                        MATERIAL_LONG_LADDER[MATERIAL_LONG_LADDER.len() - 1]
                    } else {
                        cap
                    },
                )
            }
        };
        let (n, at) = flight_clear(&src, b, p, n, limit, flights, fr);
        used.push((src.media, at, at + (b[p + n] - b[p])));
        done.push((p, n, k, at));
        lens.push(n);
        p += n;
    }
    if done.is_empty() {
        return Err(PlanError::NothingFits);
    }
    let before = done.len();
    if before > 2
        && let Some(k) = done.iter().rposition(|&(i, n, ..)| (i + n).is_multiple_of(PHRASE_BEATS))
        && before - (k + 1) <= 2
        && !done[k + 1..].iter().any(|d| sources[d.2].favourite)
    {
        done.truncate(k + 1);
    }
    let trimmed = before - done.len();
    let unused = remaining.len() + (before - done.len());
    if skipped > 0 {
        warnings.push(format!("{skipped} moment(s) skipped: too short for a clip within their handles, or the file of the clip before"));
    }
    if p + 1 >= b.len() && !remaining.is_empty() {
        warnings.push(format!("the song ended: {unused} moment(s) unused"));
    }
    let placements: Vec<Placement> =
        done.iter().map(|&(i, n, s, src_in)| Placement { media: sources[s].media, src_in, at: b[i], dur: b[i + n] - b[i], source_index: s }).collect();
    let length = placements.last().map_or(Tick::ZERO, |l| l.at + l.dur);
    Ok(Plan { placements, length, warnings, trimmed })
}

/// Plan the edit. `beats` are positions on the song, `sections` are `(start beat, end beat, level)`
/// and `drop` a beat index.
pub fn plan(beats: &[Tick], sections: &[(usize, usize, Level)], drop: Option<usize>, sources: &[Source], opt: &Options) -> Result<Plan, PlanError> {
    plan_with_flights(beats, sections, drop, sources, &[], opt)
}

/// [`plan`] that also knows the flights of the files (every jump or crash, chosen or not): in
/// material mode no clip starts or ends in the air of one of them.
pub fn plan_with_flights(
    beats: &[Tick],
    sections: &[(usize, usize, Level)],
    drop: Option<usize>,
    sources: &[Source],
    flights: &[Flight],
    opt: &Options,
) -> Result<Plan, PlanError> {
    let fr = opt.frame_rate;
    if fr.num <= 0 || fr.den <= 0 {
        return Err(PlanError::BadOptions("the frame rate must be positive"));
    }
    if opt.min_beats == 0 || opt.max_beats < opt.min_beats || opt.max_beats > MAX_CLIP_BEATS {
        return Err(PlanError::BadOptions("minBeats must be at least 1 and at most maxBeats (up to 1024)"));
    }
    if beats.len() < 2 {
        return Err(PlanError::TooFewBeats);
    }
    if beats.len() > MAX_BEATS || sections.len() > MAX_BEATS {
        return Err(PlanError::TooMany("beats"));
    }
    if sources.len() > MAX_SOURCES {
        return Err(PlanError::TooMany("highlights"));
    }
    if sources.is_empty() {
        return Err(PlanError::NoSources);
    }
    if opt.target <= Tick::ZERO {
        return Err(PlanError::BadTarget);
    }
    let (min_beats, max_beats) = (opt.min_beats as usize, opt.max_beats as usize);
    let mut warnings: Vec<String> = Vec::new();

    // the cut points
    let first = fr.snap(beats[0]);
    let mut b: Vec<Tick> = Vec::with_capacity(beats.len());
    for &t in beats {
        let v = fr.snap(t) - first;
        if t < Tick::ZERO || b.last().is_some_and(|&p| v <= p) {
            return Err(PlanError::BadBeats);
        }
        b.push(v);
    }
    let nb = b.len();
    let last_beat = b[nb - 1];
    let period_s = last_beat.seconds() / (nb - 1) as f64;

    // usable sources
    let mut skipped = 0usize;
    let valid: Vec<usize> = (0..sources.len())
        .filter(|&k| {
            let s = &sources[k];
            let ok = s.media_duration > Tick::ZERO && s.room() > Tick::ZERO && s.start >= Tick::ZERO && s.end >= s.start;
            skipped += usize::from(!ok);
            ok
        })
        .collect();
    if valid.is_empty() {
        return Err(PlanError::NoSources);
    }
    if skipped > 0 {
        warnings.push(format!("{skipped} highlight(s) skipped: empty or invalid ranges"));
    }
    if !opt.fill {
        return plan_material(&b, drop.filter(|&d| d < b.len()), sources, &valid, flights, opt, warnings);
    }
    let score = |k: usize| if sources[k].score.is_finite() { sources[k].score } else { 0.0 };
    let mut by_score = valid.clone();
    by_score.sort_by(|&x, &y| sources[y].favourite.cmp(&sources[x].favourite).then(score(y).total_cmp(&score(x))).then(x.cmp(&y)));

    // level of every beat (sections may overlap or run past the end: first come, first served)
    let mut levels = vec![Level::Medium; nb];
    let mut bounds: Vec<usize> = Vec::new();
    let mut filled = 0usize;
    for &(s, e, l) in sections {
        let (s, e) = (s.max(filled).min(nb), e.min(nb));
        for lv in levels.iter_mut().take(e).skip(s) {
            *lv = l;
        }
        filled = filled.max(e);
        bounds.push(s);
        bounds.push(e);
    }
    let drop = drop.filter(|&d| d < nb);
    bounds.extend(drop);
    bounds.retain(|&x| x > 0 && x < nb);
    bounds.sort_unstable();
    bounds.dedup();
    let drop_end = drop.map(|d| sections.iter().find(|&&(s, e, _)| s <= d && d < e).map_or(nb, |&(_, e, _)| e.min(nb)));

    // the slots
    let ctx = SlotCtx { b: &b, target: opt.target, pace: opt.pace, period_s, min_beats, max_beats, levels: &levels, bounds: &bounds, drop, drop_end };
    let (mut slots, song_ran_out) = ctx.slots(&mut warnings);
    if slots.is_empty() {
        return Err(PlanError::TargetTooShort);
    }
    if song_ran_out && last_beat < opt.target {
        warnings.push(format!("the song ends at {:.1}s, before the target of {:.1}s", last_beat.seconds(), opt.target.seconds()));
    }
    // fewer shots than slots: lengthen the clips (up to max_beats) before any shot is used twice
    while opt.fill && slots.len() > valid.len() {
        let pair = (0..slots.len() - 1).filter(|&k| slots[k].n + slots[k + 1].n <= max_beats).min_by_key(|&k| slots[k].n + slots[k + 1].n);
        let Some(k) = pair else { break };
        let next = slots.remove(k + 1);
        slots[k].n += next.n;
        slots[k].class = slots[k].class.max(next.class);
    }

    // slot and source order
    let mut slot_order: Vec<usize> = (0..slots.len()).collect();
    let chrono = opt.order == Order::Chronological;
    let story = opt.order == Order::Story;
    let source_order: Vec<usize> = match opt.order {
        Order::Story => {
            // the best shots for the slots (a few more, and some calm ones), in recorded order
            let (calm, busy): (Vec<usize>, Vec<usize>) = by_score.iter().copied().partition(|&k| sources[k].kind == Kind::Scenic);
            let want = slots.len() + slots.len() / 4 + STORY_WINDOW;
            let mut chosen: Vec<usize> = busy.into_iter().take(want).chain(calm.into_iter().take((slots.len() / 4).max(2))).collect();
            chosen.sort_by_key(|&k| (sources[k].recorded_order, sources[k].start, k));
            chosen
        }
        Order::Energy => {
            slot_order.sort_by_key(|&k| (std::cmp::Reverse(slots[k].class), slots[k].i));
            by_score.clone()
        }
        Order::Chronological => {
            let mut chosen: Vec<usize> = by_score.iter().copied().take(slots.len()).collect();
            chosen.sort_by_key(|&k| (sources[k].recorded_order, sources[k].start, k));
            chosen
        }
    };
    let mut by_start: HashMap<usize, usize> = slots.iter().enumerate().map(|(k, s)| (s.i, k)).collect();
    let last_i = slots.iter().map(|s| s.i).max().unwrap_or(0);
    let slow = SLOW_BEATS.min(max_beats);
    let mut action_run = 0usize;
    let mut run = 1usize;

    // fill
    let mut ranges: Vec<Vec<(Tick, Tick)>> = vec![Vec::new(); sources.len()];
    let mut done: Vec<(usize, usize, usize, Tick)> = Vec::new();
    let mut placed: Placed = BTreeMap::new();
    let mut queue: VecDeque<usize> = slot_order.into();
    let (mut reused, mut shortened, mut unfilled) = (0usize, 0usize, 0usize);
    while let Some(si) = queue.pop_front() {
        if slots[si].state != SLOT_PENDING {
            continue;
        }
        let Slot { i, n: n0, class, .. } = slots[si];
        let dur0 = b[i + n0] - b[i];
        let nbrs = neighbours(&placed, i, i + n0);
        let mut prefs = preference(class, i, last_i);
        // a breather: after a run of action shots one calm or face shot
        if story && action_run >= BREATHER_AFTER && class != 3 {
            prefs = [Kind::Scenic, Kind::Face, Kind::Action];
        }
        let kinds: Vec<Option<Kind>> = if chrono || story { vec![None] } else { prefs.iter().map(|&k| Some(k)).collect() };
        // 1. an unused source with enough media: the preferred kind first, not from the file of a
        //    neighbour, and not looking like a neighbour when there is a choice
        let find = |strict: bool| -> Option<usize> {
            // the first shot: an establishing one when there is one
            if i == 0
                && let Some(&s) = by_score.iter().find(|&&s| {
                    sources[s].opener
                        && ranges[s].is_empty()
                        && sources[s].room() >= dur0
                        && !(strict && nbrs.iter().flatten().any(|(m, _)| *m == sources[s].media))
                })
            {
                return Some(s);
            }
            // the drop: the best favourite
            if (class == 3 || drop == Some(i))
                && let Some(&s) = by_score.iter().find(|&&s| {
                    sources[s].favourite
                        && ranges[s].is_empty()
                        && sources[s].room() >= dur0
                        && !(strict && nbrs.iter().flatten().any(|(m, _)| *m == sources[s].media))
                })
            {
                return Some(s);
            }
            if story {
                let free =
                    |s: usize| ranges[s].is_empty() && sources[s].room() >= dur0 && !(strict && nbrs.iter().flatten().any(|(m, _)| *m == sources[s].media));
                // the drop: the best action shot of the whole trip
                if drop == Some(i)
                    && let Some(&s) = by_score.iter().find(|&&s| sources[s].kind == Kind::Action && free(s))
                {
                    return Some(s);
                }
                // otherwise one of the next few shots in recorded order: the kind the slot wants,
                // a place that continues the run (or a new place after four shots), a look unlike the last
                let rank = |s: usize| {
                    let want = prefs.iter().position(|&k| k == sources[s].kind).unwrap_or(prefs.len());
                    let prev = nbrs[0].map(|(_, c)| colour_gap(&c, &sources[s].signature));
                    let same_place = prev.is_some_and(|g| g < LOCATION_COLOUR);
                    let place = u8::from(if run < MAX_RUN { prev.is_some() && !same_place } else { same_place });
                    let alike = u8::from(prev.is_some_and(|g| g < SIMILAR_COLOUR));
                    (alike, want, place)
                };
                // cost: a look like the last shot is out; each step of the wanted kind is worth 2 places
                // in the recorded order, continuing or leaving a place one
                let cost = |s: usize, pos: usize| {
                    let (alike, want, place) = rank(s);
                    // growing a slot disturbs the rhythm the music chose: prefer shots that fit it
                    let need = needed_beats(&sources[s], period_s);
                    let fit = if need > n0 { (need - n0) as u32 / 2 } else { ((n0 - need) / 4) as u32 };
                    u32::from(alike) * 100 + want as u32 + u32::from(place) + pos as u32 + fit
                };
                let window: Vec<usize> = source_order.iter().copied().filter(|&s| free(s)).take(STORY_WINDOW).collect();
                // earlier in recorded order wins ties
                return window.iter().enumerate().min_by_key(|&(pos, &s)| (cost(s, pos), pos)).map(|(_, &s)| s);
            }
            for kind in &kinds {
                let (mut first, mut varied) = (None, None);
                let usable = source_order.iter().copied().filter(|&s| {
                    kind.is_none_or(|k| sources[s].kind == k)
                        && ranges[s].is_empty()
                        && sources[s].room() >= dur0
                        && !(strict && nbrs.iter().flatten().any(|(m, _)| *m == sources[s].media))
                });
                for s in usable.take(LOOK_AHEAD) {
                    first.get_or_insert(s);
                    if nbrs.iter().flatten().all(|(_, c)| colour_gap(c, &sources[s].signature) >= SIMILAR_COLOUR) {
                        varied = Some(s);
                        break;
                    }
                }
                if let Some(s) = varied.or(first) {
                    return Some(s);
                }
            }
            None
        };
        if let Some(s) = find(true) {
            let n = grow_for(&mut slots, &Layout { by_start: &by_start, b: &b, max_beats, target: opt.target, placed: &placed, drop }, si, &sources[s], slow);
            let at = cut_in(&sources[s], &b[i..=i + n], &[], fr).0;
            ranges[s].push((at, at + (b[i + n] - b[i])));
            done.push((i, n, s, at));
            run = if nbrs[0].is_some_and(|(_, c)| colour_gap(&c, &sources[s].signature) < LOCATION_COLOUR) { run + 1 } else { 1 };
            action_run = if sources[s].kind == Kind::Action { action_run + 1 } else { 0 };
            placed.insert(i, (i + n, sources[s].media, sources[s].signature));
            slots[si].state = SLOT_DONE;
            continue;
        }
        // 2. the best sources again, from another sub-range when there is one
        let reuse = |strict: bool| -> Option<(usize, bool)> {
            let mut overlapping: Option<usize> = None;
            for &s in by_score
                .iter()
                .take(REUSE_POOL)
                .filter(|&&s| sources[s].room() >= dur0 && !(strict && nbrs.iter().flatten().any(|(m, _)| *m == sources[s].media)))
            {
                let (_, clash) = cut_in(&sources[s], &b[i..=i + n0], &ranges[s], fr);
                if !clash {
                    return Some((s, false));
                }
                overlapping.get_or_insert(s);
            }
            overlapping.map(|s| (s, true))
        };
        if opt.fill
            && let Some((s, _)) = reuse(true)
        {
            let n = grow_for(&mut slots, &Layout { by_start: &by_start, b: &b, max_beats, target: opt.target, placed: &placed, drop }, si, &sources[s], slow);
            let at = cut_in(&sources[s], &b[i..=i + n], &ranges[s], fr).0;
            ranges[s].push((at, at + (b[i + n] - b[i])));
            done.push((i, n, s, at));
            placed.insert(i, (i + n, sources[s].media, sources[s].signature));
            slots[si].state = SLOT_DONE;
            reused += 1;
            continue;
        }
        // 3. split the slot: the part that fits goes to the best source that holds at least min_beats
        let n = n0;
        let fit = |s: usize| {
            if nbrs.iter().flatten().any(|(m, _)| *m == sources[s].media) {
                return None;
            }
            let room = sources[s].room();
            let m = b[i + 1..i + n].partition_point(|&x| x - b[i] <= room);
            (m >= min_beats && b[i + m] - b[i] >= Tick::from_seconds_f64(MIN_BUILDUP_S)).then_some(m)
        };
        let pick = by_score
            .iter()
            .find_map(|&s| if ranges[s].is_empty() { fit(s).map(|m| (s, m)) } else { None })
            .or_else(|| if opt.fill { by_score.iter().find_map(|&s| fit(s).map(|m| (s, m))) } else { None });
        match pick {
            Some((s, m)) if slots.len() < MAX_PLACEMENTS => {
                slots[si].n = m;
                slots[si].state = SLOT_DONE;
                slots.push(Slot { i: i + m, n: n - m, class, state: SLOT_PENDING });
                by_start.insert(i + m, slots.len() - 1);
                queue.push_front(slots.len() - 1);
                let d = b[i + m] - b[i];
                let at = cut_in(&sources[s], &b[i..=i + m], &ranges[s], fr).0;
                ranges[s].push((at, at + d));
                done.push((i, m, s, at));
                placed.insert(i, (i + m, sources[s].media, sources[s].signature));
                shortened += 1;
            }
            _ => {
                slots[si].state = SLOT_UNFILLED;
                unfilled += 1;
            }
        }
    }

    // time order, contiguous from 0
    done.sort_by_key(|d| d.0);
    let mut contiguous: Vec<(usize, usize, usize, Tick)> = Vec::with_capacity(done.len());
    let mut expect = 0usize;
    for &d in &done {
        if d.0 != expect {
            break;
        }
        contiguous.push(d);
        expect = d.0 + d.1;
    }
    let placements: Vec<Placement> =
        contiguous.iter().map(|&(i, n, s, src_in)| Placement { media: sources[s].media, src_in, at: b[i], dur: b[i + n] - b[i], source_index: s }).collect();
    let Some(last) = placements.last() else {
        return Err(PlanError::NothingFits);
    };
    let length = last.at + last.dur;
    if reused > 0 {
        warnings.push(format!("not enough highlights: {reused} clip(s) reuse material"));
    }
    if shortened > 0 {
        warnings.push(format!("{shortened} clip(s) are shorter than planned: the highlight is shorter than the slot"));
    }
    if opt.fill && (unfilled > 0 || placements.len() < done.len()) {
        warnings.push(format!("the footage cannot fill the target: the edit ends at {:.1}s", length.seconds()));
    }
    Ok(Plan { placements, length, warnings, trimmed: 0 })
}

/// The slots' state: waiting for a source, filled, taken over by the slot before it, left empty.
const SLOT_PENDING: u8 = 0;
const SLOT_DONE: u8 = 1;
const SLOT_ABSORBED: u8 = 2;
const SLOT_UNFILLED: u8 = 3;

/// Placed slots by first beat: (end beat, media, colour signature).
type Placed = BTreeMap<usize, (usize, u64, [f32; 3])>;

/// The pictures just before (ending at beat `i`) and after (starting at `end`) a slot.
fn neighbours(placed: &Placed, i: usize, end: usize) -> [Option<(u64, [f32; 3])>; 2] {
    let prev = placed.range(..i).next_back().filter(|(_, v)| v.0 == i).map(|(_, v)| (v.1, v.2));
    [prev, placed.get(&end).map(|v| (v.1, v.2))]
}

/// Largest difference between two colours' channels.
fn colour_gap(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// Kinds of shot a slot wants, best first: the drop wants action; the first and last slot and the
/// quiet sections want scenic or face; the rest action.
fn preference(class: u8, i: usize, last_i: usize) -> [Kind; 3] {
    if class == 3 {
        [Kind::Action, Kind::Face, Kind::Scenic]
    } else if class == 0 || i == 0 || i == last_i {
        [Kind::Scenic, Kind::Face, Kind::Action]
    } else {
        [Kind::Action, Kind::Face, Kind::Scenic]
    }
}

/// Fewest beats (from beat `i`) that last at least `span`.
fn beats_for(b: &[Tick], i: usize, span: Tick) -> Option<usize> {
    let m = b[i..].partition_point(|&x| x - b[i] < span);
    (i + m < b.len()).then_some(m)
}

/// Make slot `si` `want` beats long by taking over the pending slots that follow it. All or nothing:
/// not beyond `max_beats`, the target or the song, and not unless the media is long enough.
/// What growing a slot needs to know about the song.
struct Layout<'a> {
    /// Slot of each first beat.
    by_start: &'a HashMap<usize, usize>,
    b: &'a [Tick],
    max_beats: usize,
    target: Tick,
    /// The clips already placed.
    placed: &'a Placed,
    /// The drop: the build-up before it keeps its short clips.
    drop: Option<usize>,
}

/// Whether a clip of `n` beats from beat `i` would be the third of the same length in a row.
fn third_equal(placed: &Placed, i: usize, n: usize) -> bool {
    let before = |end: usize| placed.range(..end).next_back().filter(|(_, v)| v.0 == end).map(|(&s, _)| s);
    let Some(s1) = before(i) else { return false };
    let Some(s2) = before(s1) else { return false };
    i - s1 == n && s1 - s2 == n
}

fn grow(slots: &mut [Slot], lay: &Layout, si: usize, want: usize, media: Tick) -> bool {
    let Layout { by_start, b, max_beats, target, placed, drop } = *lay;
    let Slot { i, n, .. } = slots[si];
    if want <= n {
        return true;
    }
    if want > max_beats || i + want >= b.len() || drop.is_some_and(|d| i < d && i + want > d.saturating_sub(BUILDUP_BEATS)) {
        return false;
    }
    let (mut total, mut end, mut taken) = (n, i + n, Vec::new());
    while total < want {
        let Some(&k) = by_start.get(&end) else { return false };
        if k == si || slots[k].state != SLOT_PENDING {
            return false;
        }
        total += slots[k].n;
        end += slots[k].n;
        taken.push(k);
    }
    if total > max_beats || i + total >= b.len() || b[i + total] > target || b[i + total] - b[i] > media || third_equal(placed, i, total) {
        return false;
    }
    // nor the middle or the first of three equal ones with the slots that follow
    let len_at = |e: usize| by_start.get(&e).filter(|&&k| slots[k].state == SLOT_PENDING).map(|&k| slots[k].n);
    let (n1, prev1) = (len_at(i + total), placed.range(..i).next_back().filter(|(_, v)| v.0 == i).map(|(&s, _)| i - s));
    if n1 == Some(total) && (prev1 == Some(total) || len_at(i + total + total) == Some(total)) {
        return false;
    }
    slots[si].n = total;
    for k in taken {
        slots[k].state = SLOT_ABSORBED;
    }
    true
}

/// Grow slot `si` for the source it got: to hold the whole event (a bounded span), and to
/// the slow length (5 to 8 s) for face and scenic shots. Returns the slot's beats afterwards.
fn grow_for(slots: &mut [Slot], lay: &Layout, si: usize, src: &Source, slow: usize) -> usize {
    let b = lay.b;
    let i = slots[si].i;
    let span = src.end - src.start;
    if span > Tick::ZERO && span <= Tick::from_seconds_f64(MAX_EVENT_SPAN_S) {
        // long enough for the padded event, for the run-in before a key time at most 85 % in, and for
        // a run-out of at most half the clip
        let pre = Tick((((src.peak - src.start).0.max(0)) as f64 / KEY_MAX) as i64);
        let post = Tick((src.end - src.peak).0.max(0).saturating_mul(2));
        let span = span.max(pre).max(post);
        if let Some(m) = beats_for(b, i, span) {
            grow(slots, lay, si, m, src.room());
        }
    }
    if src.kind != Kind::Action {
        grow(slots, lay, si, slow, src.room());
    }
    slots[si].n
}

/// Source position for the slot whose beat times are `slot` (first and last are its edges) and
/// whether it overlaps an earlier use. The key time of the shot (the landing) is put on a beat
/// inside the slot, between [`KEY_MIN`] and [`KEY_MAX`] of the way (nearest to [`KEY_PREFERRED`]),
/// so the viewer sees the run-in, the jump and the landing on the beat; a beat is chosen that keeps
/// the padded event inside the clip and inside the media when there is one. Without such a beat
/// the key time sits at [`KEY_PREFERRED`]. The start avoids the first [`FILE_EDGE_S`] of the file
/// and is snapped to the frame grid. When the cut was used already, the stretch before or after an
/// earlier use is tried. The slot must be at most the media duration.
fn cut_in(src: &Source, slot: &[Tick], used: &[(Tick, Tick)], fr: FrameRate) -> (Tick, bool) {
    let (Some(&s0), Some(&s1)) = (slot.first(), slot.last()) else { return (Tick::ZERO, false) };
    let dur = s1 - s0;
    if dur <= Tick::ZERO {
        return (Tick::ZERO, false);
    }
    let lo0 = src.lo();
    let max_in = (src.hi() - dur).max(lo0);
    let edge = Tick::from_seconds_f64(FILE_EDGE_S).max(lo0).min(max_in);
    let fix = |t: Tick| fr.snap(t.max(edge).min(max_in)).max(Tick::ZERO);
    let peak = src.peak.max(src.start).min(src.end);
    let span_fits = src.end - src.start <= dur;
    let frac = |f: f64| Tick((dur.0 as f64 * f) as i64);
    let plain = frac(KEY_PREFERRED);
    let mut offsets: Vec<(Tick, bool)> = vec![(plain, false)];
    if src.kind != Kind::Scenic {
        offsets.extend(slot[1..slot.len() - 1].iter().map(|&t| (t - s0, true)).filter(|&(o, _)| {
            let f = o.0 as f64 / dur.0 as f64;
            (KEY_MIN..=KEY_MAX).contains(&f)
        }));
    } else {
        offsets = vec![(dur / 2, false)];
    }
    let rank = |&(o, on_beat): &(Tick, bool)| {
        let t = peak - o;
        let media_ok = t >= edge && t <= max_in;
        let cover_ok = !span_fits || (t <= src.start && t + dur >= src.end);
        let dist = ((o.0 as f64 / dur.0 as f64 - KEY_PREFERRED).abs() * 1e6) as i64;
        // the run-in before the take-off comes before the beat: a clip never opens with the rider already in the air
        let start_ok = t <= src.start.max(edge);
        (media_ok, start_ok, on_beat, cover_ok, std::cmp::Reverse(dist))
    };
    let offset = offsets.iter().max_by_key(|o| rank(o)).map_or(plain, |&(o, _)| o);
    let first = fix(peak - offset);
    let recent: Vec<(Tick, Tick)> = used.iter().rev().take(REUSE_LOOKBACK).copied().collect();
    let clash = |at: Tick| recent.iter().any(|&(a, z)| at < z && a < at + dur);
    if !clash(first) {
        return (first, false);
    }
    let mut candidates = Vec::new();
    for &(a, z) in recent.iter().take(4) {
        candidates.push(fix(z));
        candidates.push(fix(a - dur));
    }
    match candidates.into_iter().find(|&c| !clash(c)) {
        Some(c) => (c, false),
        None => (first, true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const FR: FrameRate = FrameRate::FPS_25;

    fn secs(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    fn grid(n: usize, bpm: f64, offset: f64) -> Vec<Tick> {
        (0..n).map(|k| secs(offset + k as f64 * 60.0 / bpm)).collect()
    }

    fn src(media: u64, score: f32, order: u32, start: f64, end: f64) -> Source {
        Source {
            media,
            media_duration: secs(60.0),
            start: secs(start),
            end: secs(end),
            peak: secs((start + end) / 2.0),
            score,
            recorded_order: order,
            kind: Kind::Action,
            signature: [0.0; 3],
            window: None,
            opener: false,
            favourite: false,
        }
    }

    fn opts(target: f64, pace: Pace, order: Order) -> Options {
        Options { target: secs(target), pace, min_beats: 1, max_beats: 16, order, frame_rate: FR, fill: true }
    }

    /// The invariants every plan keeps.
    fn check(beats: &[Tick], sources: &[Source], o: &Options, p: &Plan) {
        let first = o.frame_rate.snap(beats[0]);
        let edges: Vec<Tick> = beats.iter().map(|&t| o.frame_rate.snap(t) - first).collect();
        assert!(!p.placements.is_empty());
        assert_eq!(p.placements[0].at, Tick::ZERO);
        let mut end = Tick::ZERO;
        for pl in &p.placements {
            assert_eq!(pl.at, end, "gap or overlap");
            assert!(pl.dur > Tick::ZERO);
            assert!(edges.binary_search(&pl.at).is_ok() && edges.binary_search(&(pl.at + pl.dur)).is_ok(), "edge off the beats");
            let s = &sources[pl.source_index];
            assert_eq!(pl.media, s.media);
            assert!(pl.src_in >= Tick::ZERO && pl.src_in + pl.dur <= s.media_duration, "outside the media");
            assert_eq!(o.frame_rate.snap(pl.src_in), pl.src_in, "src_in off the frame grid");
            end = pl.at + pl.dur;
        }
        assert_eq!(p.length, end);
        assert!(p.length <= o.target);
    }

    fn pace() -> impl Strategy<Value = Pace> {
        prop_oneof![Just(Pace::Slow), Just(Pace::Medium), Just(Pace::Fast)]
    }

    fn order() -> impl Strategy<Value = Order> {
        prop_oneof![Just(Order::Energy), Just(Order::Chronological), Just(Order::Story)]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn plans_are_contiguous_on_the_beats_and_inside_the_media(
            bpm in 60.0f64..180.0,
            jitter in proptest::collection::vec(-0.08f64..0.08, 200),
            offset in 0.5f64..2.5,
            target in 4.0f64..60.0,
            pace in pace(),
            order in order(),
            min_beats in 1u32..4,
            extra in 0u32..14,
            srcs in proptest::collection::vec((20.0f64..90.0, 0.0f64..1.0, 0.0f64..1.0, 0.1f32..1.0, 0u32..50), 2..12),
            fps in prop_oneof![Just(FrameRate::FPS_24), Just(FrameRate::FPS_25), Just(FrameRate::FPS_29_97), Just(FrameRate::FPS_60)],
        ) {
            let period = 60.0 / bpm;
            let beats: Vec<Tick> = (0..200).map(|k| secs(offset + (k as f64 + jitter[k]) * period)).collect();
            let sources: Vec<Source> = srcs
                .iter()
                .enumerate()
                .map(|(k, &(md, a, z, score, ord))| {
                    let (a, z) = (a.min(z) * md, a.max(z) * md);
                    Source { media: k as u64, media_duration: secs(md), start: secs(a), end: secs(z), peak: secs((a + z) / 2.0), score, recorded_order: ord, kind: Kind::Action, signature: [0.0; 3], window: None, opener: false, favourite: false }
                })
                .collect();
            let o = Options { target: secs(target), pace, min_beats, max_beats: min_beats + extra, order, frame_rate: fps, fill: true };
            let p = plan(&beats, &[], None, &sources, &o).unwrap();
            check(&beats, &sources, &o, &p);
            // material suffices (every source is longer than the longest slot): the target is filled
            let slack = f64::from(o.max_beats) * period * 1.2;
            prop_assert!(p.length.seconds() > target - slack, "length {} of {target}", p.length.seconds());
        }

        #[test]
        fn hostile_inputs_never_panic(
            beats in proptest::collection::vec(-1_000_000_000_000i64..1_000_000_000_000_000, 0..40),
            target in -10i64..1_000_000_000_000_000_000,
            md in -5i64..1_000_000_000_000,
            a in -5i64..1_000_000_000_000,
            z in -5i64..1_000_000_000_000,
            min_beats in 0u32..20,
            max_beats in 0u32..3000,
        ) {
            let beats: Vec<Tick> = beats.into_iter().map(Tick).collect();
            let s = Source { media: 1, media_duration: Tick(md), start: Tick(a), end: Tick(z), peak: Tick(a), score: f32::INFINITY, recorded_order: 0, kind: Kind::Action, signature: [0.0; 3], window: None, opener: false, favourite: false };
            let o = Options { target: Tick(target), pace: Pace::Fast, min_beats, max_beats, order: Order::Energy, frame_rate: FR, fill: true };
            let r = plan(&beats, &[(0, usize::MAX, Level::Loud)], Some(usize::MAX), &[s, s], &o);
            if let Ok(p) = r {
                prop_assert!(p.length <= o.target);
            }
        }
    }

    #[test]
    fn the_strongest_clip_lands_on_the_drop() {
        let beats = grid(64, 120.0, 0.3);
        let sections = [(0, 16, Level::Quiet), (16, 40, Level::Loud), (40, 64, Level::Medium)];
        let sources: Vec<Source> = (0..24).map(|k| src(k, 0.1 + 0.05 * k as f32, k as u32, 1.0, 40.0)).collect();
        let strongest = 23usize;
        let o = opts(30.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &sections, Some(16), &sources, &o).unwrap();
        check(&beats, &sources, &o, &p);
        let drop_at = secs(8.0);
        let at = p.placements.iter().find(|pl| pl.source_index == strongest).expect("the strongest source is used");
        assert!(at.at >= drop_at && at.at < drop_at + secs(2.0), "strongest clip at {}", at.at.seconds());
        // the weakest used clip sits in the quiet intro
        let weakest = p.placements.iter().min_by(|x, y| sources[x.source_index].score.total_cmp(&sources[y.source_index].score)).unwrap();
        assert!(weakest.at < drop_at);
        // loud sections are not cut faster than the rest, and no clip (but the last) is under 2.5 s
        let loud: Vec<&Placement> = p.placements.iter().filter(|pl| pl.at >= drop_at && pl.at < secs(20.0)).collect();
        let quiet: Vec<&Placement> = p.placements.iter().filter(|pl| pl.at < drop_at).collect();
        assert!(!loud.is_empty() && !quiet.is_empty());
        assert!(
            p.placements.iter().rev().skip(1).all(|pl| pl.dur >= secs(MIN_SLOT_S) || pl.at + pl.dur <= drop_at + secs(0.01) && pl.at + secs(4.0) >= drop_at)
        );
    }

    #[test]
    fn chronological_keeps_the_recorded_order() {
        let beats = grid(64, 120.0, 0.0);
        let scores = [0.9, 0.2, 0.7, 0.5, 0.8, 0.6];
        let orders = [5, 3, 0, 4, 1, 2];
        let sources: Vec<Source> = (0..6).map(|k| src(k as u64, scores[k], orders[k], 1.0, 30.0)).collect();
        let o = opts(8.0, Pace::Medium, Order::Chronological);
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        check(&beats, &sources, &o, &p);
        assert_eq!(p.placements.len(), 2, "two clips of 4 s");
        let keys: Vec<u32> = p.placements.iter().map(|pl| sources[pl.source_index].recorded_order).collect();
        assert!(keys.windows(2).all(|w| w[0] < w[1]), "{keys:?}");
        // the weaker ones were left out
        assert!(p.placements.iter().all(|pl| pl.source_index != 1 && pl.source_index != 3));
        assert!(p.warnings.is_empty(), "{:?}", p.warnings);
    }

    #[test]
    fn short_material_is_reused_never_next_to_itself_and_with_a_warning() {
        let beats = grid(64, 120.0, 0.0);
        let sources = [src(7, 0.5, 0, 2.0, 12.0), src(8, 0.4, 1, 2.0, 12.0)];
        // clips cannot be lengthened any more (max_beats = one slot), so material is reused
        let o = Options { max_beats: 8, ..opts(16.0, Pace::Medium, Order::Energy) };
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        check(&beats, &sources, &o, &p);
        assert_eq!(p.placements.len(), 4);
        assert!(p.warnings.iter().any(|w| w.contains("reuse")));
        assert!(p.placements.windows(2).all(|w| w[0].media != w[1].media));
        // the reuses come from different stretches
        let mut ins: Vec<Tick> = p.placements.iter().map(|pl| pl.src_in).collect();
        ins.sort();
        ins.dedup();
        assert!(ins.len() > 1);
    }

    #[test]
    fn one_source_cannot_fill_the_edit_without_repeating_itself() {
        let beats = grid(64, 120.0, 0.0);
        let sources = [src(7, 0.5, 0, 2.0, 12.0)];
        let o = opts(12.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        assert_eq!(p.placements.len(), 1);
        assert!(p.warnings.iter().any(|w| w.contains("cannot fill")), "{:?}", p.warnings);
    }

    #[test]
    fn clips_are_not_short_and_pace_scales_them() {
        for bpm in [87.0, 120.0, 174.0] {
            let beats = grid(400, bpm, 0.0);
            let sources: Vec<Source> =
                (0..40).map(|k| event(k, 1.0 - 0.01 * k as f32, k as u32, 5.0 + 1.3 * k as f64, Kind::Action, 0.03 * k as f32)).collect();
            let mut means = Vec::new();
            for pace in [Pace::Slow, Pace::Medium, Pace::Fast] {
                let o = opts(60.0, pace, Order::Story);
                let p = plan(&beats, &[], None, &sources, &o).unwrap();
                check(&beats, &sources, &o, &p);
                // no clip under 2 s (the last may be cut by the target), none under 1 s ever
                assert!(p.placements.iter().rev().skip(1).all(|pl| pl.dur >= secs(MIN_SLOT_S)), "{bpm} BPM {pace:?}");
                assert!(p.placements.iter().all(|pl| pl.dur >= secs(MIN_BUILDUP_S)));
                means.push(p.placements.iter().map(|pl| pl.dur.seconds()).sum::<f64>() / p.placements.len() as f64);
            }
            assert!(means[0] > means[2], "{bpm} BPM: slow {:?} fast {:?}", means[0], means[2]);
        }
    }

    /// A long song with a quiet intro, a drop and a loud part, and varied footage.
    fn rhythm_fixture(bpm: f64) -> (Vec<Tick>, Vec<(usize, usize, Level)>, Vec<Source>) {
        let beats = grid(640, bpm, 0.0);
        let sections = vec![(0, 64, Level::Quiet), (64, 192, Level::Medium), (192, 448, Level::Loud), (448, 640, Level::Medium)];
        let sources: Vec<Source> = (0..140)
            .map(|k| {
                let kind = match k % 9 {
                    3 | 7 => Kind::Scenic,
                    5 => Kind::Face,
                    _ => Kind::Action,
                };
                let mut s = event(k % 60, 0.4 + ((k * 37) % 17) as f32 * 0.1, k as u32, 6.0 + (k % 11) as f64 * 3.0, kind, ((k * 5) % 9) as f32 * 0.11);
                // events of 1 to 3.5 s of run-in
                s.start = s.peak - secs(1.0 + (k % 6) as f64 * 0.5);
                s
            })
            .collect();
        (beats, sections, sources)
    }

    fn beat_index(edges: &[Tick], t: Tick) -> usize {
        edges.binary_search(&t).unwrap()
    }

    #[test]
    fn the_cuts_have_a_rhythm_of_phrases_a_build_up_and_a_hero_shot() {
        for bpm in [87.0, 125.0] {
            let (beats, sections, sources) = rhythm_fixture(bpm);
            let o = opts(f64::from(600_u32) * 60.0 / bpm, Pace::Medium, Order::Story);
            let p = plan(&beats, &sections, Some(192), &sources, &o).unwrap();
            check(&beats, &sources, &o, &p);
            let first = FR.snap(beats[0]);
            let edges: Vec<Tick> = beats.iter().map(|&t| FR.snap(t) - first).collect();
            let lens: Vec<usize> = p.placements.iter().map(|pl| beat_index(&edges, pl.at + pl.dur) - beat_index(&edges, pl.at)).collect();
            let starts: Vec<usize> = p.placements.iter().map(|pl| beat_index(&edges, pl.at)).collect();
            let in_build = |k: usize| starts[k] + lens[k] <= 192 && starts[k] + 8 >= 192;
            // never under 1 s; under 2 s only in the build-up (the last clip may be cut by the target)
            for (k, pl) in p.placements.iter().enumerate() {
                assert!(pl.dur >= secs(MIN_BUILDUP_S), "{bpm} BPM: clip {k} is {} s", pl.dur.seconds());
                if k + 1 < p.placements.len() && !in_build(k) {
                    assert!(pl.dur >= secs(MIN_SLOT_S), "{bpm} BPM: clip {k} is {} s", pl.dur.seconds());
                }
            }
            // lengths vary, never three equal ones in a row outside the build-up
            let mut distinct = lens.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert!(distinct.len() >= 3, "{bpm} BPM: {lens:?}");
            for k in 2..lens.len() {
                if !in_build(k) {
                    assert!(!(lens[k] == lens[k - 1] && lens[k] == lens[k - 2]), "{bpm} BPM: three equal clips at {k}: {lens:?}");
                }
            }
            // the cuts sit on phrase boundaries (a clip of two phrases covers the boundary inside it)
            let on_phrase = starts.iter().filter(|s| *s % PHRASE_BEATS == 0).count();
            assert!(on_phrase * 4 >= starts.len() * 3, "{bpm} BPM: {on_phrase} of {} cuts on a phrase boundary", starts.len());
            // the build-up speeds up, the clip after the drop is a hero shot
            let mut sorted = lens.clone();
            sorted.sort_unstable();
            let median = sorted[sorted.len() / 2];
            let build: Vec<usize> = (0..lens.len()).filter(|&k| in_build(k)).map(|k| lens[k]).collect();
            assert!(!build.is_empty() && build.iter().all(|&n| n < median), "{bpm} BPM: build-up {build:?}, median {median}");
            let after = starts.iter().position(|&s| s == 192).unwrap();
            assert!(lens[after] >= 8, "{bpm} BPM: the clip at the drop is {} beats", lens[after]);
            // calm shots are used
            assert!(p.placements.iter().any(|pl| sources[pl.source_index].kind == Kind::Scenic), "{bpm} BPM: no scenic shot");
            // roughly one calm or face shot in every 5 to 8 shots
            let calm: Vec<usize> = (0..lens.len()).filter(|&k| sources[p.placements[k].source_index].kind != Kind::Action).collect();
            assert!(calm.len() * 10 >= lens.len(), "{bpm} BPM: {} calm of {}", calm.len(), lens.len());
        }
    }

    fn material_sources(n: usize) -> Vec<Source> {
        (0..n)
            .map(|k| {
                let a = 10.0 + k as f64 * 12.0;
                Source {
                    media_duration: secs(900.0),
                    window: Some((secs(a - 0.5), secs(a + 3.5))),
                    peak: secs(a + 2.0),
                    ..src(k as u64, 2.0, k as u32, a, a + 3.0)
                }
            })
            .collect()
    }

    #[test]
    fn a_favourite_is_never_left_out_for_length_and_the_best_one_takes_the_drop() {
        // 41 beats at 120 BPM hold about ten 2-second clips; 30 stronger moments compete
        let beats = grid(41, 120.0, 0.0);
        let mut sources = material_sources(30);
        sources[28].favourite = true;
        sources[28].score = 0.1;
        sources[29].favourite = true;
        sources[29].score = 0.3;
        let o = Options { fill: false, ..opts(300.0, Pace::Medium, Order::Energy) };
        let p = plan(&beats, &[], Some(24), &sources, &o).unwrap();
        let used: Vec<usize> = p.placements.iter().map(|pl| pl.source_index).collect();
        assert!(used.contains(&28) && used.contains(&29), "favourites left out: {used:?}");
        let at_drop = p.placements.iter().find(|pl| pl.at >= secs(12.0)).unwrap();
        assert_eq!(at_drop.source_index, 29, "the best favourite starts on the drop, not {}", at_drop.source_index);
        // without the flag the weak moments are the ones the song has no room for
        sources[28].favourite = false;
        sources[29].favourite = false;
        let q = plan(&beats, &[], Some(24), &sources, &o).unwrap();
        assert!(!q.placements.iter().any(|pl| pl.source_index == 28));
    }

    #[test]
    fn with_more_material_than_song_the_best_moments_are_used_from_the_whole_day() {
        let beats = grid(160, 120.0, 0.0);
        // 60 moments over the day; the strong ones sit in the second half
        let sources: Vec<Source> = (0..60)
            .map(|k| {
                let a = 10.0 + k as f64 * 6.0;
                Source {
                    media: (k % 7) as u64,
                    media_duration: secs(400.0),
                    start: secs(a),
                    end: secs(a + 2.5),
                    peak: secs(a + 1.5),
                    score: if k >= 30 { 3.0 } else { 1.0 },
                    recorded_order: k as u32,
                    kind: Kind::Action,
                    signature: [(k % 7) as f32 * 0.1; 3],
                    window: Some((secs(a - 0.5), secs(a + 3.0))),
                    opener: false,
                    favourite: false,
                }
            })
            .collect();
        let o = Options { fill: false, ..opts(80.0, Pace::Medium, Order::Story) };
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        let strong = p.placements.iter().filter(|pl| pl.src_in >= secs(10.0 + 30.0 * 6.0 - 0.6)).count();
        assert!(strong * 2 > p.placements.len(), "{strong} of {}", p.placements.len());
        // and no file gives more than two moments
        for m in 0..7u64 {
            assert!(p.placements.iter().filter(|pl| pl.media == m).count() <= MATERIAL_PER_FILE, "file {m}");
        }
    }

    #[test]
    fn one_kind_of_shot_rated_higher_does_not_push_out_every_other() {
        // a lake afternoon: 40 swims rated higher than the 40 rides of the morning
        let beats = grid(160, 120.0, 0.0);
        let sources: Vec<Source> = (0..80)
            .map(|k| {
                let a = 10.0 + k as f64 * 6.0;
                let swim = k >= 40;
                Source {
                    media: k as u64,
                    media_duration: secs(900.0),
                    window: Some((secs(a - 0.5), secs(a + 3.0))),
                    peak: secs(a + 1.5),
                    kind: if swim { Kind::Face } else { Kind::Action },
                    ..src(k as u64, if swim { 3.0 } else { 2.0 }, k as u32, a, a + 2.5)
                }
            })
            .collect();
        let o = Options { fill: false, ..opts(80.0, Pace::Medium, Order::Story) };
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        let rides = p.placements.iter().filter(|pl| sources[pl.source_index].kind == Kind::Action).count();
        assert!(rides * 3 >= p.placements.len(), "{rides} rides of {}", p.placements.len());
    }

    #[test]
    fn in_a_riding_film_views_do_not_push_out_better_rides() {
        // 40 rides and 40 forest views, the rides rated higher; the song holds far fewer clips
        let beats = grid(160, 120.0, 0.0);
        let sources: Vec<Source> = (0..80)
            .map(|k| {
                let a = 10.0 + k as f64 * 6.0;
                let view = k % 2 == 1;
                Source {
                    media: k as u64,
                    media_duration: secs(900.0),
                    window: Some((secs(a - 0.5), secs(a + 3.0))),
                    peak: secs(a + 1.5),
                    kind: if view { Kind::Scenic } else { Kind::Action },
                    ..src(k as u64, if view { 1.5 } else { 2.0 }, k as u32, a, a + 2.5)
                }
            })
            .collect();
        let o = Options { fill: false, ..opts(80.0, Pace::Medium, Order::Story) };
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        let rides = p.placements.iter().filter(|pl| sources[pl.source_index].kind == Kind::Action).count();
        assert!(rides * 3 >= p.placements.len() * 2, "{rides} rides of {}", p.placements.len());
    }

    #[test]
    fn a_train_of_riders_gets_a_clip_that_holds_all_of_it() {
        let beats = grid(400, 147.0, 0.0);
        let train = Source { window: Some((secs(8.0), secs(26.0))), ..src(0, 2.0, 0, 10.0, 20.0) };
        let o = Options { fill: false, ..opts(120.0, Pace::Medium, Order::Story) };
        let p = plan(&beats, &[], None, &[train], &o).unwrap();
        let clip = p.placements[0];
        assert!(clip.dur >= secs(10.0), "a clip of {} s cuts the train", clip.dur.seconds());
        // an ordinary moment keeps the ordinary ladder
        let short = Source { window: Some((secs(8.0), secs(26.0))), ..src(0, 2.0, 0, 10.0, 14.0) };
        let p = plan(&beats, &[], None, &[short], &o).unwrap();
        assert!(p.placements[0].dur < secs(8.0));
    }

    #[test]
    fn the_material_sizes_each_clip_from_its_own_moment() {
        let beats = grid(640, 120.0, 0.0);
        let lens = [1.2, 3.0, 5.0, 2.2, 7.0, 4.0, 2.8, 6.0, 3.6];
        let sources: Vec<Source> = (0..27)
            .map(|k| {
                let (a, len) = (10.0 + k as f64 * 12.0, lens[k % lens.len()]);
                Source {
                    media: (k % 5) as u64,
                    media_duration: secs(400.0),
                    start: secs(a),
                    end: secs(a + len),
                    peak: secs(a + len * 0.6),
                    score: 1.0 + (k % 4) as f32 * 0.2,
                    recorded_order: (k / 5) as u32,
                    kind: if k % 6 == 5 { Kind::Scenic } else { Kind::Action },
                    signature: [(k % 5) as f32 * 0.2; 3],
                    window: Some((secs(a - 0.5), secs(a + len + 0.5))),
                    opener: false,
                    favourite: false,
                }
            })
            .collect();
        let o = Options { fill: false, ..opts(300.0, Pace::Medium, Order::Story) };
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        let n: Vec<usize> = p.placements.iter().map(|pl| (pl.dur.seconds() / 0.5).round() as usize).collect();
        let mut distinct = n.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(p.placements.len() >= 10 && distinct.len() >= 3, "{n:?}");
        let tol = secs(0.05);
        for pl in &p.placements {
            let s = &sources[pl.source_index];
            let (lo, hi) = s.window.unwrap();
            assert!(pl.dur >= secs(MATERIAL_MIN_S), "a clip of {} s", pl.dur.seconds());
            assert!(pl.src_in + tol >= lo && pl.src_in + pl.dur <= hi + tol, "outside the moment's handles");
            assert!(pl.dur + tol >= s.end - s.start, "shorter than its moment");
        }
        assert!(p.placements.windows(2).all(|w| w[0].media != w[1].media), "same file twice in a row");
        assert!(n.windows(3).all(|w| !(w[0] == w[1] && w[1] == w[2])), "three equal lengths in a row: {n:?}");
        let mut used: Vec<usize> = p.placements.iter().map(|pl| pl.source_index).collect();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used.len(), p.placements.len(), "no shot twice");
        assert!(p.warnings.iter().all(|w| !w.contains("shorter than planned") && !w.contains("before the target")), "{:?}", p.warnings);
        assert!(p.length < secs(300.0));
    }

    #[test]
    fn the_story_follows_the_recording_with_few_inversions() {
        let beats = grid(400, 120.0, 0.0);
        let sources: Vec<Source> = (0..60)
            .map(|k| {
                let kind = if k % 9 == 3 {
                    Kind::Scenic
                } else if k % 11 == 2 {
                    Kind::Face
                } else {
                    Kind::Action
                };
                event(k % 20, 0.5 + ((k * 37) % 11) as f32 * 0.1, k as u32, 5.0 + (k % 9) as f64 * 4.0, kind, (k % 5) as f32 * 0.1)
            })
            .collect();
        let sections = [(0, 80, Level::Quiet), (80, 240, Level::Loud), (240, 400, Level::Medium)];
        let o = opts(100.0, Pace::Medium, Order::Story);
        let p = plan(&beats, &sections, Some(80), &sources, &o).unwrap();
        check(&beats, &sources, &o, &p);
        let keys: Vec<u32> = p.placements.iter().map(|pl| sources[pl.source_index].recorded_order).collect();
        let inversions = keys.windows(2).filter(|w| w[0] > w[1]).count();
        assert!(inversions <= keys.len() / 4, "{inversions} inversions in {keys:?}");
        // never the same file or the same look twice in a row, and no shot twice
        assert!(p.placements.windows(2).all(|w| w[0].media != w[1].media));
        assert!(p.placements.windows(2).all(|w| colour_gap(&sources[w[0].source_index].signature, &sources[w[1].source_index].signature) >= SIMILAR_COLOUR));
        let mut used: Vec<usize> = p.placements.iter().map(|x| x.source_index).collect();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used.len(), p.placements.len());
    }
    #[test]
    fn a_short_media_shortens_the_slot_and_the_rest_is_filled() {
        let beats = grid(64, 120.0, 0.0);
        let mut s = src(1, 0.5, 0, 0.0, 3.0);
        s.media_duration = secs(3.0);
        let mut t = src(2, 0.4, 1, 0.0, 3.0);
        t.media_duration = secs(3.0);
        let o = Options { min_beats: 2, ..opts(8.0, Pace::Slow, Order::Energy) };
        let p = plan(&beats, &[], None, &[s, t], &o).unwrap();
        check(&beats, &[s, t], &o, &p);
        assert!(p.placements.iter().all(|pl| pl.dur <= secs(3.0)));
        assert!(p.length > secs(8.0 - 2.0));
        assert!(!p.warnings.is_empty());
    }

    #[test]
    fn the_song_ending_early_ends_the_edit_with_a_warning() {
        let beats = grid(9, 120.0, 0.0);
        let sources = [src(1, 0.5, 0, 0.0, 30.0), src(2, 0.4, 1, 0.0, 30.0)];
        let o = opts(30.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        check(&beats, &sources, &o, &p);
        assert_eq!(p.length, secs(4.0));
        assert!(p.warnings.iter().any(|w| w.contains("song ends")));
    }

    /// An event of `kind` on media `media`: the key time `peak`, padded like the highlights do.
    fn event(media: u64, score: f32, order: u32, peak: f64, kind: Kind, colour: f32) -> Source {
        Source {
            media,
            media_duration: secs(60.0),
            start: secs(peak - 1.5),
            end: secs(peak + 0.4),
            peak: secs(peak),
            score,
            recorded_order: order,
            kind,
            signature: [colour; 3],
            window: None,
            opener: false,
            favourite: false,
        }
    }

    /// Where the key time of a placement is on the edit.
    fn key_on_edit(pl: &Placement, s: &Source) -> Tick {
        pl.at + (s.peak - pl.src_in)
    }

    #[test]
    fn the_key_time_lands_on_a_beat_late_in_the_clip() {
        let beats = grid(64, 120.0, 0.3);
        let sources: Vec<Source> = (0..12).map(|k| event(k, 1.0 - 0.05 * k as f32, k as u32, 5.0 + 3.7 * k as f64, Kind::Action, 0.0)).collect();
        for pace in [Pace::Slow, Pace::Medium, Pace::Fast] {
            let o = opts(16.0, pace, Order::Energy);
            let p = plan(&beats, &[], None, &sources, &o).unwrap();
            check(&beats, &sources, &o, &p);
            let first = FR.snap(beats[0]);
            let edges: Vec<Tick> = beats.iter().map(|&t| FR.snap(t) - first).collect();
            for pl in &p.placements {
                let s = &sources[pl.source_index];
                let at = (s.peak - pl.src_in).0 as f64 / pl.dur.0 as f64;
                let tol = FR.frame_duration().0 as f64 / pl.dur.0 as f64;
                if pl.dur >= secs(1.0) {
                    assert!(at >= 0.5 - tol && at <= 0.85 + tol, "{pace:?}: key at {at:.2} of the clip");
                    let k = key_on_edit(pl, s);
                    assert!(edges.iter().any(|&e| (e - k).0.abs() <= FR.frame_duration().0), "{pace:?}: key {} is off the beats", k.seconds());
                }
            }
        }
    }

    #[test]
    fn the_whole_padded_event_is_in_the_clip_and_a_long_one_grows_the_slot() {
        let beats = grid(64, 120.0, 0.0);
        let mut s = event(1, 0.5, 0, 19.0, Kind::Action, 0.0);
        s.start = secs(16.6);
        s.end = secs(19.4); // 2.8 s with 2.4 s of run-in: longer than a 2 s slot
        let o = opts(12.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &[], None, &[s], &o).unwrap();
        let pl = p.placements[0];
        assert!(pl.dur >= secs(2.8), "the slot grew to hold the event: {}", pl.dur.seconds());
        assert!(pl.src_in <= s.start + FR.frame_duration() && pl.src_in + pl.dur + FR.frame_duration() >= s.end);
        check(&beats, &[s], &o, &p);
    }

    #[test]
    fn a_cut_stays_out_of_the_first_half_second_of_the_file() {
        let beats = grid(32, 120.0, 0.0);
        let s = event(1, 0.5, 0, 1.6, Kind::Action, 0.0);
        let o = opts(2.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &[], None, &[s], &o).unwrap();
        assert!(p.placements[0].src_in >= secs(0.5) - FR.frame_duration());
    }

    fn material(target: f64) -> Options {
        Options { fill: false, ..opts(target, Pace::Medium, Order::Energy) }
    }

    #[test]
    fn a_jump_clip_starts_with_the_run_in_before_the_take_off() {
        // 90 BPM: no beat of a four-beat clip carries the key 2.2 s in, so the clip must grow
        let beats = grid(48, 90.0, 0.0);
        let mut s = event(1, 0.5, 0, 20.0, Kind::Action, 0.0);
        s.start = secs(17.8);
        s.end = secs(20.05);
        let p = plan(&beats, &[], None, &[s], &material(30.0)).unwrap();
        let pl = p.placements[0];
        assert!(pl.src_in <= s.start + FR.frame_duration(), "the clip opens at {} s, after the run-in at {} s", pl.src_in.seconds(), s.start.seconds());
        assert!(pl.src_in + pl.dur >= s.end);
    }

    #[test]
    fn a_clip_does_not_start_or_end_in_the_air_of_another_jump_of_its_file() {
        let beats = grid(64, 120.0, 0.0);
        let mut s = event(1, 0.5, 0, 20.0, Kind::Action, 0.0);
        s.start = secs(18.4);
        s.end = secs(20.4);
        let second = Flight { media: 1, from: secs(20.45), to: secs(21.8) };
        let o = material(30.0);
        let free = plan(&beats, &[], None, &[s], &o).unwrap().placements[0];
        let out = free.src_in + free.dur;
        assert!(out > second.from && out < second.to, "the natural end {} s must fall in the second flight", out.seconds());
        let pl = plan_with_flights(&beats, &[], None, &[s], &[second], &o).unwrap().placements[0];
        let (a, z) = (pl.src_in, pl.src_in + pl.dur);
        assert!(!(a > second.from && a < second.to) && !(z > second.from && z < second.to), "clip {}..{} s is in the air", a.seconds(), z.seconds());
        assert!(a <= s.start + FR.frame_duration() && z >= s.end);
    }

    #[test]
    fn the_same_file_is_not_used_twice_in_a_row() {
        let beats = grid(64, 120.0, 0.0);
        let sources: Vec<Source> =
            (0..6).map(|k| event(1 + k / 3, 1.0 - 0.1 * k as f32, k as u32, 10.0 + 5.0 * k as f64, Kind::Action, 0.1 * k as f32)).collect();
        let sources: Vec<Source> =
            sources.into_iter().chain((6..12).map(|k| event(1 + k / 3, 0.2, k as u32, 80.0 + 5.0 * k as f64, Kind::Action, 0.1 * k as f32))).collect();
        let o = opts(24.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        assert!(p.placements.len() >= 3);
        assert!(p.placements.windows(2).all(|w| w[0].media != w[1].media), "{:?}", p.placements.iter().map(|x| x.media).collect::<Vec<_>>());
        // every event is used once while unused ones exist
        let mut used: Vec<usize> = p.placements.iter().map(|x| x.source_index).collect();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used.len(), p.placements.len());
    }

    #[test]
    fn neighbours_that_look_alike_are_told_apart_when_there_is_a_choice() {
        let beats = grid(64, 120.0, 0.0);
        // two near-identical shots score best; a different one follows in score
        let sources = [event(1, 0.9, 0, 10.0, Kind::Action, 0.30), event(2, 0.8, 1, 10.0, Kind::Action, 0.31), event(3, 0.7, 2, 10.0, Kind::Action, 0.80)];
        let o = opts(8.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &[], None, &sources, &o).unwrap();
        assert_eq!(p.placements.len(), 2);
        let gap = |a: usize, b: usize| (sources[a].signature[0] - sources[b].signature[0]).abs();
        assert!(gap(p.placements[0].source_index, p.placements[1].source_index) >= SIMILAR_COLOUR);
    }

    #[test]
    fn scenic_opens_the_edit_slowly_and_action_takes_the_drop() {
        let beats = grid(96, 120.0, 0.3);
        let sections = [(0, 16, Level::Quiet), (16, 48, Level::Loud), (48, 96, Level::Medium)];
        let mut sources: Vec<Source> =
            (0..16).map(|k| event(k, 1.0 + 0.1 * k as f32, k as u32, 10.0 + 3.0 * k as f64, Kind::Action, 0.05 * k as f32)).collect();
        sources.extend((0..4).map(|k| event(20 + k, 0.3, 20 + k as u32, 20.0 + 3.0 * k as f64, Kind::Scenic, 0.3 + 0.1 * k as f32)));
        sources.push(event(30, 0.5, 30, 30.0, Kind::Face, 0.9));
        let o = opts(40.0, Pace::Medium, Order::Energy);
        let p = plan(&beats, &sections, Some(16), &sources, &o).unwrap();
        check(&beats, &sources, &o, &p);
        let first = &p.placements[0];
        assert_eq!(sources[first.source_index].kind, Kind::Scenic);
        assert!(first.dur >= secs(4.0), "scenic uses the slow pace: {}", first.dur.seconds());
        let at_drop = p.placements.iter().find(|pl| pl.at == secs(8.0)).unwrap();
        assert_eq!(sources[at_drop.source_index].kind, Kind::Action);
        let best_action = (0..16).max_by(|&a, &b| sources[a].score.total_cmp(&sources[b].score)).unwrap();
        assert_eq!(at_drop.source_index, best_action);
        // the closing shot is scenic or face
        let last = p.placements.last().unwrap();
        assert_ne!(sources[last.source_index].kind, Kind::Action);
    }

    #[test]
    fn hostile_inputs_are_errors() {
        let beats = grid(16, 120.0, 0.0);
        let s = [src(1, 0.5, 0, 0.0, 10.0)];
        let ok = opts(4.0, Pace::Medium, Order::Energy);
        assert_eq!(plan(&[], &[], None, &s, &ok), Err(PlanError::TooFewBeats));
        assert_eq!(plan(&beats[..1], &[], None, &s, &ok), Err(PlanError::TooFewBeats));
        assert_eq!(plan(&beats, &[], None, &[], &ok), Err(PlanError::NoSources));
        assert_eq!(plan(&beats, &[], None, &s, &Options { target: Tick::ZERO, ..ok }), Err(PlanError::BadTarget));
        assert_eq!(plan(&beats, &[], None, &s, &Options { target: Tick(-5), ..ok }), Err(PlanError::BadTarget));
        assert!(plan(&beats, &[], None, &s, &Options { min_beats: 0, ..ok }).is_err());
        assert!(plan(&beats, &[], None, &s, &Options { min_beats: 5, max_beats: 2, ..ok }).is_err());
        assert!(plan(&beats, &[], None, &s, &Options { max_beats: u32::MAX, ..ok }).is_err());
        assert!(plan(&beats, &[], None, &s, &Options { frame_rate: FrameRate { num: 0, den: 0 }, ..ok }).is_err());
        let mut dead = s[0];
        dead.media_duration = Tick::ZERO;
        assert_eq!(plan(&beats, &[], None, &[dead], &ok), Err(PlanError::NoSources));
        let mut backwards = beats.clone();
        backwards.swap(3, 4);
        assert_eq!(plan(&backwards, &[], None, &s, &ok), Err(PlanError::BadBeats));
        let negative = [Tick(-1), Tick(100)];
        assert_eq!(plan(&negative, &[], None, &s, &ok), Err(PlanError::BadBeats));
        // a target shorter than one clip
        assert_eq!(plan(&beats, &[], None, &s, &Options { min_beats: 4, ..opts(1.0, Pace::Medium, Order::Energy) }), Err(PlanError::TargetTooShort));
        // huge counts
        let many: Vec<Tick> = (0..=MAX_BEATS as i64).map(|k| Tick(k * 1_000_000_000)).collect();
        assert!(plan(&many, &[], None, &s, &ok).is_err());
        let sources = vec![s[0]; MAX_SOURCES + 1];
        assert!(plan(&beats, &[], None, &sources, &ok).is_err());
    }

    #[test]
    fn a_huge_edit_is_capped() {
        let beats: Vec<Tick> = (0..60_000).map(|k| secs(f64::from(k) * 0.5)).collect();
        let s = [src(1, 0.5, 0, 0.0, 30.0), src(2, 0.5, 1, 0.0, 30.0), src(3, 0.5, 2, 0.0, 30.0)];
        let o = Options { max_beats: 4, min_beats: 1, ..opts(1.0e6, Pace::Fast, Order::Energy) };
        let p = plan(&beats, &[], None, &s, &o).unwrap();
        check(&beats, &s, &o, &p);
        assert!(p.placements.len() <= MAX_PLACEMENTS && p.placements.len() > 1000);
        assert!(p.warnings.iter().any(|w| w.contains("capped")));
    }
}
