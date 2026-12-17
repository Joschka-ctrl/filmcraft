//! `sequence.cutHighlightsToMusic`: cut the best moments of some clips to the beat of a song.
//!
//! `{"items":[id],"music":id,"targetSeconds":f64?,"pace":"slow"|"medium"|"fast"="medium","minBeats":n=1,
//! "maxBeats":n=16,"order":"story"|"energy"|"chronological"="story","clipAudio":"quiet"|"mute"|"off"="quiet",
//! "clipAudioDb":f64=-12,"endFade":bool=true,"duck":bool=true,"slowMotion":0..3=0,"reviews":bool=true,"name":str?,"top":n?,
//! "perClip":n=3,"wait":bool=false}`
//!
//! ```text
//! music analysis (beats, sections, drop) ─┐
//! highlights of the items (job when a clip has none yet) ─┴─► plan::plan ─► one undo step:
//!     new sequence (settings of the first item, V1, A1 = song, A2 = the clips' own sound)
//! ```
//!
//! * **Song alignment.** The song is placed on A1 from the beat grid's first beat, snapped down to
//!   the frame grid, so the first cut is at sequence time 0 on the song's first beat. Every cut is
//!   `snap(beat) - snap(beat 0)`, so picture and beat are at most one frame apart. The song runs for
//!   the length of the edit.
//! * Without `wait` and with clips still to analyse the reply is `{job, pending: true}`; the edit is
//!   made by `poll` when the job has finished (nothing happens when it was stopped, failed or the
//!   project was replaced meanwhile; an error toast says so).
//! * **Highlights.** Events (a jump, a wiggling eyebrow) with a key time (the landing): `perClip`
//!   (default 3) events per clip at most, the best `top` of them (default: twice the expected number
//!   of slots, at least 60) plus calm `scenic` stretches. Each cut is padded 1 s before and 0.3 s after
//!   the event, the key time is put on a beat 50-85 % into the clip, a long event grows the slot, face
//!   and scenic shots use the slow pace, the drop gets the best action, the first and last clip prefer
//!   scenic or face, no clip follows one of the same file or of a similar colour when there is a choice.
//! * **Sound.** Every cut between two clips gets a short crossfade (about 3 frames) on the clips' sound
//!   track, so nothing clicks; a refused one is a warning. With `duck` (and `clipAudio` quiet) the clip
//!   on the drop, or the best favourite, is heard: the song drops by 8 dB for about 1.5 s around its key
//!   time (ramps in and out) and that clip's own sound goes to 0 dB.
//! * **Slow motion.** `slowMotion` n (0 to 3): the n best jump clips play at 50 % speed. They keep their
//!   length on the timeline, take half as much footage, and keep the key time where it was.
//! * Reply: `{sequence, clips, length, bpm, tempoCandidates, cuts: [start of every clip, ticks], kinds,
//!   warnings}`; `tempoCandidates` lists `2·bpm` too when the song may have been tracked at half time
//!   (the cuts follow `bpm`).

use std::sync::{Arc, Mutex};

use filmcraft_cut_to_music::plan::{self, Options, Order, Pace, Source};
use filmcraft_export::Progress;
use filmcraft_project::{ItemId, SequenceSettings};
use filmcraft_time::{Tick, TimeRange};
use serde_json::{Value, json};

use super::reviews::{self, Inline};
use super::{ANALYSIS_RATE, highlights, music_analysis};
use crate::commands::{CommandSpec, ItemPlacement, bad, bool_p, place_item, str_p, u64_p};
use crate::{EngineError, Result, Session};

const CMD: &str = "sequence.cutHighlightsToMusic";
const LABEL: &str = "Cut Highlights to Music";
/// Shortest highlight considered (seconds).
const MIN_SEGMENT_S: f64 = 1.0;
/// Most items one call may name.
const MAX_ITEMS: usize = 256;
/// Longest edit asked for (seconds).
const MAX_TARGET_S: f64 = 36_000.0;
/// Fewest events kept when `top` is not given.
const MIN_TOP: usize = 60;
/// Most clip names listed in the warning about clips without a highlight.
const MAX_NAMED: usize = 5;
/// Most highlight segments the planner is given (the planner's own limit is 2000).
const MAX_TOP: u64 = 1_500;
/// Pending requests kept.
const MAX_PENDING: usize = 16;
/// Scores this close count as equally good when slow-motion clips are picked.
const SLOW_TIE: f32 = 0.01;
/// Most jump clips `slowMotion` may slow.
const MAX_SLOW_MOTION: u64 = 3;
/// Frames of the crossfade on the clips' sound at every cut.
const CROSSFADE_FRAMES: i64 = 3;
/// How far the song is lowered under the highlight clip (dB), for how long (seconds, around the key
/// time), and the ramp into and out of it (seconds).
const DUCK_DB: f64 = -8.0;
const DUCK_S: f64 = 1.5;
const DUCK_RAMP_S: f64 = 0.25;

pub(super) fn commands() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Cut Highlights to Music…",
        menu: &["Sequence"],
        shortcut: None,
        params: r#"{"items":[id],"music":id,"targetSeconds":f64?,"pace":"slow"|"medium"|"fast"="medium","minBeats":n=1,"maxBeats":n=16,"order":"energy"|"chronological"="energy","clipAudio":"quiet"|"mute"|"off"="quiet","clipAudioDb":f64=-12,"endFade":bool=true,"duck":bool=true,"slowMotion":0..3=0,"reviews":bool=true,"name":str?,"top":n=60,"moments":[{"item":id,"in":f64,"key":f64?,"out":f64,"rating":0..5,"kind":str,"desc":str,"tags":[str]}]?,"wait":bool=false}"#,
        enabled: crate::commands::always,
        run: cut,
        journal: true,
        named: crate::commands::NamedKeys::NONE,
    }]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClipAudio {
    Quiet,
    Mute,
    Off,
}

#[derive(Clone, Debug)]
struct Req {
    items: Vec<ItemId>,
    music: ItemId,
    target_s: Option<f64>,
    pace: Pace,
    min_beats: u32,
    max_beats: u32,
    order: Order,
    clip_audio: ClipAudio,
    clip_audio_db: f64,
    end_fade: bool,
    /// Use the stored reviews (false: only the visual tags and the user's own markers).
    reviews: bool,
    /// Lower the song under the highlight clip and let its own sound be heard.
    duck: bool,
    /// Jump clips played at half speed.
    slow_motion: usize,
    name: Option<String>,
    /// Events kept; `None`: twice the expected number of slots, at least [`MIN_TOP`].
    top: Option<usize>,
    per_clip: usize,
    /// Items dropped because the same file is another item.
    duplicates: usize,
    /// Reviewed moments given with the call (they stand in for the stored review of their item).
    moments: Inline,
    /// Moments of items that are not in `items`.
    ignored_moments: usize,
    /// Seconds of fade-out of the song at the end of the edit.
    song_fade_s: f64,
}

/// A request waiting for its highlight job.
struct Pending {
    /// The session it belongs to (its media pool's address).
    owner: usize,
    progress: Arc<Progress>,
    epoch: u64,
    req: Req,
}

fn pending() -> std::sync::MutexGuard<'static, Vec<Pending>> {
    static P: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
    P.lock().unwrap_or_else(|e| e.into_inner())
}

fn owner(s: &Session) -> usize {
    Arc::as_ptr(&s.media) as usize
}

fn finite(p: &Value, k: &str) -> Result<Option<f64>> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().filter(|x| x.is_finite()).map(Some).ok_or_else(|| bad(CMD, format!("`{k}` must be a number"))),
    }
}

fn count(p: &Value, k: &str, default: u64, lo: u64, hi: u64) -> Result<u64> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().filter(|n| (lo..=hi).contains(n)).ok_or_else(|| bad(CMD, format!("`{k}` must be a whole number from {lo} to {hi}"))),
    }
}

fn parse(p: &Value) -> Result<Req> {
    let arr = p.get("items").and_then(Value::as_array).filter(|a| !a.is_empty()).ok_or_else(|| bad(CMD, "pass `items`: a list of video item ids"))?;
    if arr.len() > MAX_ITEMS {
        return Err(bad(CMD, format!("at most {MAX_ITEMS} items per call")));
    }
    let mut items: Vec<ItemId> = Vec::new();
    for v in arr {
        let id = ItemId(v.as_u64().ok_or_else(|| bad(CMD, "`items` holds item ids (whole numbers)"))?);
        if !items.contains(&id) {
            items.push(id);
        }
    }
    let music = u64_p(p, "music").map(ItemId).ok_or_else(|| bad(CMD, "pass `music`: the id of the song"))?;
    let target_s = finite(p, "targetSeconds")?;
    if target_s.is_some_and(|t| t <= 0.0 || t > MAX_TARGET_S) {
        return Err(bad(CMD, "`targetSeconds` must be more than 0 and at most 10 hours"));
    }
    let pace = match str_p(p, "pace").map(str::to_ascii_lowercase).as_deref() {
        None | Some("medium") => Pace::Medium,
        Some("slow") => Pace::Slow,
        Some("fast") => Pace::Fast,
        Some(o) => return Err(bad(CMD, format!("unknown pace `{o}` (slow, medium, fast)"))),
    };
    let order = match str_p(p, "order").map(str::to_ascii_lowercase).as_deref() {
        None | Some("story") => Order::Story,
        Some("energy") => Order::Energy,
        Some("chronological") => Order::Chronological,
        Some(o) => return Err(bad(CMD, format!("unknown order `{o}` (story, energy, chronological)"))),
    };
    let clip_audio = match str_p(p, "clipAudio").map(str::to_ascii_lowercase).as_deref() {
        None | Some("quiet") => ClipAudio::Quiet,
        Some("mute") => ClipAudio::Mute,
        Some("off") => ClipAudio::Off,
        Some(o) => return Err(bad(CMD, format!("unknown clipAudio `{o}` (quiet, mute, off)"))),
    };
    let clip_audio_db = finite(p, "clipAudioDb")?.unwrap_or(-12.0);
    if !(-96.0..=24.0).contains(&clip_audio_db) {
        return Err(bad(CMD, "`clipAudioDb` must be from -96 to 24"));
    }
    let max_clip = u64::from(plan::MAX_CLIP_BEATS);
    let min_beats = count(p, "minBeats", 1, 1, max_clip)? as u32;
    let max_beats = count(p, "maxBeats", 16, 1, max_clip)? as u32;
    if max_beats < min_beats {
        return Err(bad(CMD, "`maxBeats` must be at least `minBeats`"));
    }
    Ok(Req {
        items,
        music,
        target_s,
        pace,
        min_beats,
        max_beats,
        order,
        clip_audio,
        clip_audio_db,
        end_fade: bool_p(p, "endFade").unwrap_or(true),
        reviews: bool_p(p, "reviews").unwrap_or(true),
        duck: bool_p(p, "duck").unwrap_or(true),
        slow_motion: count(p, "slowMotion", 0, 0, MAX_SLOW_MOTION)? as usize,
        name: str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).map(str::to_string),
        top: match p.get("top") {
            None | Some(Value::Null) => None,
            Some(_) => Some(count(p, "top", 60, 1, MAX_TOP)? as usize),
        },
        duplicates: 0,
        moments: Vec::new(),
        ignored_moments: 0,
        song_fade_s: 1.0,
        per_clip: count(p, "perClip", highlights::DEFAULT_PER_CLIP as u64, 1, 50)? as usize,
    })
}

fn validate(s: &Session, req: &Req) -> Result<()> {
    let song = s.project.item(req.music).ok_or_else(|| bad(CMD, "no such item for `music`"))?;
    if !song.has_audio() {
        return Err(bad(CMD, format!("`music` ({}) has no audio", song.name)));
    }
    for &id in &req.items {
        let it = s.project.item(id).ok_or_else(|| bad(CMD, format!("item {} does not exist", id.0)))?;
        if !it.has_video() {
            return Err(bad(CMD, format!("{} has no video: `items` are clips with pictures", it.name)));
        }
        if id == req.music {
            return Err(bad(CMD, "the song cannot also be one of the `items`"));
        }
    }
    Ok(())
}

fn cut(s: &mut Session, p: &Value) -> Result<Value> {
    let mut req = parse(p)?;
    let (items, duplicates) = highlights::distinct_items(s, &req.items);
    req.items = items;
    req.duplicates = duplicates;
    let moments = reviews::parse_inline(CMD, s, p.get("moments"))?;
    let total = moments.len();
    req.moments = moments.into_iter().filter(|(i, _)| req.items.contains(i)).collect();
    req.ignored_moments = total - req.moments.len();
    validate(s, &req)?;
    // a song that cannot be analysed fails before any job starts
    music_analysis(s, req.music)?;
    let wait = bool_p(p, "wait").unwrap_or(false) || cfg!(target_arch = "wasm32");
    let plain = unreviewed(s, &req);
    let (_, missing) = highlights::highlight_segments(s, &plain, req.top.unwrap_or(MIN_TOP), req.per_clip, MIN_SEGMENT_S);
    if !missing.is_empty() {
        let ids: Vec<u64> = missing.iter().map(|i| i.0).collect();
        if wait {
            s.execute("clip.findHighlights", json!({"items": ids, "wait": true}))?;
        } else {
            let r = s.execute("clip.findHighlights", json!({"items": ids}))?;
            let progress = r["job"].as_u64().and_then(|id| s.jobs.iter().find(|j| j.id == id).map(|j| (id, j.progress.clone())));
            if let Some((job, progress)) = progress {
                let mut q = pending();
                q.push(Pending { owner: owner(s), progress, epoch: s.document_epoch, req });
                while q.len() > MAX_PENDING {
                    q.remove(0);
                }
                return Ok(json!({"job": job, "pending": true}));
            }
        }
    }
    finish(s, &req)
}

/// The items without a review: the ones whose motion highlights are used.
fn unreviewed(s: &Session, req: &Req) -> Vec<ItemId> {
    let (_, reviewed) = reviews::review_sources(s, &req.items, &req.moments, req.reviews);
    req.items.iter().copied().filter(|i| !reviewed.contains(i)).collect()
}

/// Apply the edits whose highlight job has finished. Called by [`super::poll`].
pub(super) fn poll(s: &mut Session) {
    use std::sync::atomic::Ordering;
    let me = owner(s);
    let ready: Vec<Pending> = {
        let mut q = pending();
        let (done, rest): (Vec<Pending>, Vec<Pending>) =
            std::mem::take(&mut *q).into_iter().partition(|p| p.owner == me && p.progress.finished.load(Ordering::Relaxed));
        *q = rest;
        done
    };
    for p in ready {
        if p.progress.cancel.load(Ordering::Relaxed) {
            s.error_toast(CMD, "Cut Highlights to Music: the analysis was stopped; nothing was changed");
        } else if p.epoch != s.document_epoch {
            s.error_toast(CMD, "Cut Highlights to Music: the project was replaced; nothing was changed");
        } else if let Err(e) = validate(s, &p.req).and_then(|()| finish(s, &p.req)) {
            s.error_toast(CMD, format!("Cut Highlights to Music: {e}"));
        } else {
            s.toast("Cut Highlights to Music: the edit is ready");
        }
    }
}

/// Plan the edit from the analysed song and the highlights in the caches, and make it.
fn finish(s: &mut Session, req: &Req) -> Result<Value> {
    // reviewed footage decides the length when no length was asked for
    let (reviewed, reviewed_items) = reviews::review_sources(s, &req.items, &req.moments, req.reviews);
    let material = reviewed.iter().any(|r| !r.favourite) && req.target_s.is_none();
    let req = &Req { song_fade_s: if material { 2.0 } else { 1.0 }, ..req.clone() };
    let plain: Vec<ItemId> = req.items.iter().copied().filter(|i| !reviewed_items.contains(i)).collect();
    let analysis = music_analysis(s, req.music)?;
    let song = s.project.item(req.music).ok_or_else(|| bad(CMD, "no such item for `music`"))?;
    let (song_name, song_duration) = (song.name.clone(), song.duration());
    let per_second = i64::from(ANALYSIS_RATE);
    let beats: Vec<Tick> = analysis.beats.iter().map(|&b| Tick::from_units(b, per_second)).collect();
    let beat0 = beats.first().copied().unwrap_or(Tick::ZERO);
    let song_len = (song_duration - beat0).max(Tick::ZERO);
    let target = req.target_s.map_or(song_len, Tick::from_seconds_f64);
    // twice the clips the song can hold, so the planner can choose by kind and look
    let beats_per_clip = match req.pace {
        Pace::Slow => 8.0,
        Pace::Medium => 4.0,
        Pace::Fast => 2.0,
    };
    let expected_slots = (target.seconds() / (beats_per_clip * 60.0 / analysis.bpm.max(1.0))).ceil().max(1.0) as usize;
    let top = req.top.unwrap_or_else(|| (2 * expected_slots).max(MIN_TOP)).min(MAX_TOP as usize);
    let (segs, missing) = highlights::highlight_segments(s, &plain, top, req.per_clip, MIN_SEGMENT_S);
    let mut warnings: Vec<String> = Vec::new();
    if req.duplicates > 0 {
        warnings.push(format!("{} item(s) are the same file as another item and were used once", req.duplicates));
    }
    if !missing.is_empty() {
        let mut names: Vec<String> = missing.iter().take(MAX_NAMED).map(|i| s.project.item(*i).map_or_else(|| i.0.to_string(), |it| it.name.clone())).collect();
        if missing.len() > MAX_NAMED {
            names.push("\u{2026}".into());
        }
        warnings.push(format!("{} clip{} had no highlight: {}", missing.len(), if missing.len() == 1 { "" } else { "s" }, names.join(", ")));
    }
    if analysis.tempo_candidates.len() > 1 {
        warnings
            .push(format!("the song may be {:.0} BPM instead of {:.0}: the cuts follow {:.0} BPM", analysis.tempo_candidates[1], analysis.bpm, analysis.bpm));
    }
    if req.ignored_moments > 0 {
        warnings.push(format!("{} moment(s) belong to items that are not in `items` and were ignored", req.ignored_moments));
    }
    if segs.is_empty() && reviewed.is_empty() {
        return Err(bad(
            CMD,
            if reviewed_items.is_empty() {
                "no highlights were found in the clips (they could not be analysed or hold no moving picture)"
            } else {
                "the reviews hold no kept moment (rating 1 or more, keep true)"
            },
        ));
    }
    // the new sequence takes the picture format of the first clip
    let settings: SequenceSettings = req
        .items
        .iter()
        .find_map(|&i| s.project.resolve_media(i))
        .map(|(_, m, _)| crate::commands::default_seq_settings_for(m))
        .ok_or_else(|| bad(CMD, "the clips are not media items"))?;
    let rate = settings.frame_rate;

    let sections: Vec<(usize, usize, _)> = analysis.sections.iter().map(|x| (x.start_beat, x.end_beat, x.level)).collect();
    // recorded order: by the files' modification times (a camera writes a file when it stops
    // recording), so two folders of one trip interleave by day and not by import; the order given
    // breaks ties and decides alone when a time is unknown
    let stamp_of =
        |item: ItemId| s.project.item(item).and_then(|i| i.as_media()).and_then(|m| m.last_read.as_ref()).and_then(|r| r.stamp).map(|st| st.modified);
    let mut by_time: Vec<ItemId> = req.items.clone();
    if req.items.iter().all(|&i| stamp_of(i).is_some()) {
        by_time.sort_by_key(|&i| (stamp_of(i), req.items.iter().position(|&x| x == i)));
    }
    let order_of = |item: ItemId| by_time.iter().position(|&i| i == item).map_or(0, |k| k as u32);
    let duration_of = |item: ItemId| s.project.item(item).map_or(Tick::ZERO, |i| i.duration());
    let mut sources: Vec<Source> = segs
        .iter()
        .map(|g| Source {
            media: g.item.0,
            media_duration: s.project.item(g.item).map_or(Tick::ZERO, |i| i.duration()),
            start: g.start,
            end: g.end,
            peak: g.peak,
            score: g.score,
            recorded_order: req.items.iter().position(|&i| i == g.item).map_or(0, |k| k as u32),
            kind: g.kind,
            signature: g.signature,
            window: None,
            opener: false,
            favourite: false,
        })
        .collect();
    sources.extend(reviewed.iter().map(|r| Source {
        media: r.item.0,
        media_duration: duration_of(r.item),
        start: r.start,
        end: r.end,
        peak: r.peak,
        score: r.score,
        recorded_order: order_of(r.item),
        kind: r.kind,
        signature: r.signature,
        window: Some(r.window),
        opener: r.opener,
        favourite: r.favourite,
    }));
    let opt = Options { target, pace: req.pace, min_beats: req.min_beats, max_beats: req.max_beats, order: req.order, frame_rate: rate, fill: !material };
    let flights = reviews::flight_spans(s, &req.items, &req.moments, req.reviews);
    let planned = plan::plan_with_flights(&beats, &sections, analysis.drop, &sources, &flights, &opt).map_err(|e| bad(CMD, e.to_string()))?;
    warnings.extend(planned.warnings.iter().cloned());
    if material {
        let fade = if req.end_fade { ", song faded" } else { "" };
        warnings.push(format!("edit ends at {:.1}s (material){fade}", planned.length.seconds()));
    }

    let name = req.name.clone().unwrap_or_else(|| super::snap::free_name(s, &format!("{song_name} \u{2013} Highlights")));
    let song_in = rate.snap(beat0);
    let jump_flags: Vec<bool> = segs.iter().map(|_| false).chain(reviewed.iter().map(|r| r.jump)).collect();
    let picks = pick_clips(req, &planned, &sources, &jump_flags, analysis.drop.and_then(|d| beats.get(d)).map(|&t| rate.snap(t) - song_in));
    let seq = s.edit_group(LABEL, |s| {
        let seq = apply(s, req, Shape { settings, name: &name, song_in }, &planned, &picks, &mut warnings)?;
        super::snap::beat_markers(s, seq, &beats, song_in, planned.length)?;
        super::reframe::static_cover(s, seq)?;
        Ok(seq)
    })?;
    super::reframe::follow_later(s, seq, &mut warnings);
    Ok(json!({
        "sequence": seq.0,
        "clips": planned.placements.len(),
        "length": planned.length.0,
        "bpm": analysis.bpm,
        "tempoCandidates": analysis.tempo_candidates,
        "cuts": planned.placements.iter().map(|p| p.at.0).collect::<Vec<_>>(),
        "material": material,
        "reviewed": reviewed.len(),
        "kinds": planned.placements.iter().map(|p| sources[p.source_index].kind.as_str()).collect::<Vec<_>>(),
        "warnings": warnings,
    }))
}

/// Clips singled out of the plan for the sound and the speed.
#[derive(Debug, Default)]
struct Picks {
    /// The clip whose own sound is heard over a lowered song: its index and its key time on the timeline.
    highlight: Option<(usize, Tick)>,
    /// Jump clips played at half speed: the index and the in point of the half-length stretch of footage.
    slow: Vec<(usize, Tick)>,
}

/// The highlight clip (the best favourite, else the clip on the drop at `drop_at`, a timeline time) and
/// the best jump clips for slow motion.
fn pick_clips(req: &Req, planned: &plan::Plan, sources: &[Source], jumps: &[bool], drop_at: Option<Tick>) -> Picks {
    let mut picks = Picks::default();
    let score = |i: usize| sources[planned.placements[i].source_index].score;
    if req.duck && req.clip_audio == ClipAudio::Quiet {
        let favourite = (0..planned.placements.len())
            .filter(|&i| sources[planned.placements[i].source_index].favourite)
            .max_by(|&x, &y| score(x).total_cmp(&score(y)).then(y.cmp(&x)));
        let on_drop = || drop_at.and_then(|d| planned.placements.iter().position(|p| p.at <= d && d < p.at + p.dur));
        picks.highlight = favourite.or_else(on_drop).map(|i| {
            let pl = &planned.placements[i];
            (i, pl.at + (sources[pl.source_index].peak - pl.src_in).max(Tick::ZERO).min(pl.dur))
        });
    }
    if req.slow_motion > 0 {
        let n = planned.placements.len();
        let fav = |i: usize| sources[planned.placements[i].source_index].favourite;
        let mut pool: Vec<usize> = (0..n).filter(|&i| jumps.get(planned.placements[i].source_index).copied().unwrap_or(false)).collect();
        // the user's own marked jumps first, then the best; equally good ones spread over the film
        // (the first on the drop, else in the middle) instead of all at its start
        let on_drop = drop_at.and_then(|d| planned.placements.iter().position(|p| p.at <= d && d < p.at + p.dur)).unwrap_or(n / 2);
        let mut best: Vec<usize> = Vec::new();
        while best.len() < req.slow_motion {
            let Some(&top) = pool.iter().max_by(|&&x, &&y| fav(x).cmp(&fav(y)).then(score(x).total_cmp(&score(y)))) else { break };
            let pick = pool
                .iter()
                .copied()
                .filter(|&i| fav(i) == fav(top) && score(top) - score(i) <= SLOW_TIE)
                .max_by_key(|&i| {
                    let room = best.iter().map(|&b: &usize| b.abs_diff(i)).min().unwrap_or(n.saturating_sub(i.abs_diff(on_drop)));
                    (room, std::cmp::Reverse(i))
                })
                .unwrap_or(top);
            pool.retain(|&i| i != pick);
            best.push(pick);
        }
        // half the footage, placed so that the key time stays at its offset in the clip
        picks.slow = best
            .into_iter()
            .map(|i| {
                let pl = &planned.placements[i];
                let offset = (sources[pl.source_index].peak - pl.src_in).max(Tick::ZERO).min(pl.dur);
                (i, pl.src_in + Tick(offset.0 / 2))
            })
            .collect();
    }
    picks
}

/// What the new sequence is made of besides the plan.
struct Shape<'a> {
    settings: SequenceSettings,
    name: &'a str,
    song_in: Tick,
}

/// Make the sequence and fill it. Runs inside the undo group.
fn apply(s: &mut Session, req: &Req, shape: Shape, planned: &plan::Plan, picks: &Picks, warnings: &mut Vec<String>) -> Result<ItemId> {
    let Shape { settings, name, song_in } = shape;
    let rate = settings.frame_rate;
    let label = s.prefs.labels.defaults.sequence;
    let seq = s.edit("New Sequence", |pr, st| {
        let id = pr.new_sequence(name, settings, 1, 2, None);
        if let Some(it) = pr.item_mut(id) {
            it.label = label;
        }
        st.active_sequence = Some(id);
        if !st.open_sequences.contains(&id) {
            st.open_sequences.push(id);
        }
        Ok(id)
    })?;
    let (v1, a1, a2) = {
        let q = s.project.sequence(seq).ok_or(EngineError::NoSequence)?;
        let ids = (q.video_tracks.first().map(|t| t.id), q.audio_tracks.first().map(|t| t.id), q.audio_tracks.get(1).map(|t| t.id));
        match ids {
            (Some(v), Some(a), Some(b)) => (v, a, b),
            _ => return Err(EngineError::Other("the new sequence has no tracks".into())),
        }
    };
    // the song, from its first beat
    place_item(
        s,
        ItemPlacement {
            item: req.music,
            range: TimeRange::new(song_in, planned.length),
            at: Tick::ZERO,
            vdest: None,
            adest: Some(a1),
            insert: false,
            label: LABEL,
            audio_split: None,
        },
    )?;
    let with_sound = req.clip_audio != ClipAudio::Off;
    for (i, pl) in planned.placements.iter().enumerate() {
        // a slow clip is placed with half the footage, and takes the rest of its time from the speed below
        let range = match picks.slow.iter().find(|x| x.0 == i) {
            Some(&(_, src_in)) => TimeRange::new(src_in, Tick(pl.dur.0 / 2)),
            None => TimeRange::new(pl.src_in, pl.dur),
        };
        place_item(
            s,
            ItemPlacement {
                item: ItemId(pl.media),
                range,
                at: pl.at,
                vdest: Some(v1),
                adest: with_sound.then_some(a2),
                insert: false,
                label: LABEL,
                audio_split: None,
            },
        )?;
    }
    match req.clip_audio {
        ClipAudio::Quiet => {
            let clips: Vec<u64> = s.project.sequence(seq).and_then(|q| q.track(a2)).map(|t| t.items.iter().map(|i| i.id.0).collect()).unwrap_or_default();
            for clip in clips {
                s.execute("effects.setParam", json!({"clip": clip, "effect": "volume", "param": "level", "value": req.clip_audio_db}))?;
            }
        }
        ClipAudio::Mute => {
            s.edit_sequence("Mute Clip Sound", |q, _, _| {
                let t = q.track_mut(a2).ok_or(filmcraft_edit::EditError::NoTrack(a2))?;
                t.muted = true;
                Ok(())
            })?;
        }
        ClipAudio::Off => {}
    }
    let ordered = |s: &Session, track: filmcraft_project::TrackId| -> Vec<(u64, Tick)> {
        let mut v: Vec<(u64, Tick)> =
            s.project.sequence(seq).and_then(|q| q.track(track)).map(|t| t.items.iter().map(|i| (i.id.0, i.start)).collect()).unwrap_or_default();
        v.sort_by_key(|x| x.1);
        v
    };
    // slow motion: the clip (and its sound, which is linked) takes twice as long for its footage
    if !picks.slow.is_empty() {
        let v1_clips = ordered(s, v1);
        for &(i, _) in &picks.slow {
            let Some(&(clip, _)) = v1_clips.get(i) else { continue };
            if let Err(e) = s.execute("clip.speedDuration", json!({"clips": [clip], "speed": 50.0, "ripple": false})) {
                warnings.push(format!("no slow motion on clip {}: {e}", i + 1));
            }
        }
    }
    let a2_clips = ordered(s, a2);
    // the highlight is heard: its own sound at full level, the song lowered around its key time
    if let Some((i, key)) = picks.highlight.filter(|_| req.clip_audio == ClipAudio::Quiet) {
        if let Some(&(clip, _)) = a2_clips.get(i)
            && let Err(e) = s.execute("effects.setParam", json!({"clip": clip, "effect": "volume", "param": "level", "value": 0.0}))
        {
            warnings.push(format!("the highlight's own sound could not be raised: {e}"));
        }
        let song_clip = s.project.sequence(seq).and_then(|q| q.track(a1)).and_then(|t| t.items.first().map(|i| (i.id.0, i.end())));
        if let Some((clip, end)) = song_clip {
            let (from, to) = (key - Tick::from_seconds_f64(DUCK_S / 2.0), key + Tick::from_seconds_f64(DUCK_S / 2.0));
            let ramp = Tick::from_seconds_f64(DUCK_RAMP_S);
            let mut failed = None;
            for (t, db) in [(from - ramp, 0.0), (from, DUCK_DB), (to, DUCK_DB), (to + ramp, 0.0)] {
                let t = t.max(Tick::ZERO).min(end);
                let r = s.execute("effects.setParam", json!({"clip": clip, "effect": "volume", "param": "level", "value": db, "keyframe": true, "time": t.0}));
                if let Err(e) = r {
                    failed = Some(e);
                    break;
                }
            }
            if let Some(e) = failed {
                warnings.push(format!("the song could not be lowered under the highlight: {e}"));
            }
        }
    }
    // a short crossfade on every cut of the clips' sound, so nothing clicks
    if req.clip_audio == ClipAudio::Quiet && a2_clips.len() > 1 {
        let mut refused: Vec<String> = Vec::new();
        for &(clip, _) in &a2_clips[..a2_clips.len() - 1] {
            if let Err(e) = s.execute("sequence.applyAudioTransition", json!({"clip": clip, "edge": "out", "frames": CROSSFADE_FRAMES})) {
                refused.push(e.to_string());
            }
        }
        if let Some(first) = refused.first() {
            warnings.push(format!("{} of {} sound crossfades were refused: {first}", refused.len(), a2_clips.len() - 1));
        }
    }
    if req.end_fade {
        let ends = |kind_video: bool, s: &Session| {
            let q = s.project.sequence(seq)?;
            let track = if kind_video { q.video_tracks.first() } else { q.audio_tracks.first() }?;
            track.items.iter().max_by_key(|i| i.end()).map(|i| (i.id.0, i.end()))
        };
        let frames = |seconds: f64| (rate.as_f64() * seconds).round().max(2.0) as i64;
        for (video, seconds) in [(true, 0.5), (false, req.song_fade_s)] {
            let Some((clip, end)) = ends(video, s) else { continue };
            let id = if video { "sequence.applyVideoTransition" } else { "sequence.applyAudioTransition" };
            if let Err(e) = s.execute(id, json!({"clip": clip, "edge": "out", "frames": frames(seconds)})) {
                // a refused transition: a volume ramp does the same for the song
                let ramp = !video
                    && [(end - Tick::from_seconds_f64(seconds), 0.0), (end, -60.0)].iter().all(|&(t, db)| {
                        s.execute("effects.setParam", json!({"clip": clip, "effect": "volume", "param": "level", "value": db, "keyframe": true, "time": t.0}))
                            .is_ok()
                    });
                if !ramp {
                    warnings.push(format!("no {} fade at the end: {e}", if video { "picture" } else { "sound" }));
                }
            }
        }
    }
    s.events.push(crate::Event::OpenSequence(seq));
    Ok(seq)
}
