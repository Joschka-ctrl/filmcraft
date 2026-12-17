//! `clip.findHighlights` and `clip.highlights`: action scores of long clips.
//!
//! `clip.findHighlights {items:[id], sampleFps=10, top=20, perClip=3, minSeconds=2, wait=false}`
//! decodes every uncached item at reduced size (`sampleFps` frames per second of media, one decoder
//! per item of its own), reads its audio in 10 s blocks at 16 kHz and reduces both to a per-sample
//! series (camera shift, residual subject motion, concentration, audio onset, brightness, sharpness,
//! colour; [`filmcraft_cut_to_music::highlights`]). The series is kept per item in memory and,
//! when the media cache is on and the file's identity is known, in `<media cache>/Highlights/`.
//! Events (a jump, a wiggling eyebrow), their kind and scores are computed from the cached series at
//! reply time, normalised over all requested items together: camera wobble and diffuse texture motion
//! do not count, concentrated subject motion and audio onsets do. At most `perClip` events per clip;
//! calm, sharp stretches are added as `scenic` segments (one per clip).
//!
//! * `wait: true` (always on wasm32) runs the job inline and answers
//!   `{job, clips: [{item, name, samples}], segments: [{item, start, end, peak, score, kind}], warnings}`
//!   (ticks of the media item; `peak` is the key time, `kind` is `action`, `face` or `scenic`). Without it the answer is `{job, analysing: [ids], warnings}` and
//!   `jobs.list` shows the progress; when everything was cached the full answer comes at once with
//!   `job: null`. `jobs.cancel` stops the job: the item being analysed is not stored (items
//!   finished before stay cached) and the status says "Stopped: nothing was changed".
//! * `clip.highlights {items, top=20, perClip=3, minSeconds=2}` only reads the caches (the most recent
//!   analysis of each item) and answers `segments` and `missing` (items without an analysis).
//! * An item that cannot be decoded (interlaced H.264 for one) is stopped, not cached, and named
//!   in `warnings`; the other items go on.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use filmcraft_cut_to_music::highlights::{self as hl, ClipSeries, FrameReducer, Kind, ScoreOptions};
use filmcraft_media::{FrameRequest, MediaSource};
use filmcraft_project::ItemId;
use filmcraft_render::SourceProvider;
use filmcraft_time::Tick;
use serde_json::{Value, json};

use super::cache;
use crate::commands::{CommandSpec, bad, bool_p, f64_p, u64_p};
use crate::{EngineError, Result, Session};

/// Sample rate the audio levels are measured at.
const AUDIO_RATE: u32 = 16_000;
/// Audio read per call (seconds): the most samples held at once.
const AUDIO_BLOCK_S: usize = 10;
/// Width the frames are requested at (pixels).
const FRAME_WIDTH: f64 = 160.0;
/// Media one job may analyse, in hours (frames = hours × 3600 × sampleFps).
const MAX_JOB_HOURS: f64 = 6.0;
/// Most items one call may name.
const MAX_ITEMS: usize = 256;
/// Analyses kept in memory.
const MEMORY_ENTRIES: usize = 64;
/// Length of the calm stretch offered to a reviewer (seconds).
const REVIEW_CALM_S: f64 = 4.0;
/// Most events per clip offered to a reviewer.
const REVIEW_PER_CLIP: usize = 6;
/// Default sampling rate (frames per second of media).
pub(crate) const DEFAULT_FPS: f64 = 10.0;
/// Most events one clip contributes by default.
pub(crate) const DEFAULT_PER_CLIP: usize = 3;

type Features = Arc<ClipSeries>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemKey {
    item: u64,
    /// The document epoch when the file's identity is unknown (item ids mean something else in another project), else 0.
    epoch: u64,
    /// The file's content fingerprint, 0 when unknown.
    fp: u64,
    duration: i64,
    fps_milli: u32,
}

fn memory() -> &'static Mutex<Vec<(MemKey, Features)>> {
    static C: OnceLock<Mutex<Vec<(MemKey, Features)>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The cached features of exactly `key`; the entry becomes the most recent one.
fn memory_get(key: &MemKey) -> Option<Features> {
    let mut c = lock(memory());
    let i = c.iter().position(|(k, _)| k == key)?;
    let e = c.remove(i);
    let f = e.1.clone();
    c.push(e);
    Some(f)
}

fn memory_put(key: MemKey, f: Features) {
    let mut c = lock(memory());
    c.retain(|(k, _)| *k != key);
    c.push((key, f));
    while c.len() > MEMORY_ENTRIES {
        c.remove(0);
    }
}

/// The most recent analysis of the item the key describes, whatever its window and rate.
fn memory_latest(like: &MemKey) -> Option<Features> {
    let c = lock(memory());
    c.iter().rev().find(|(k, _)| k.item == like.item && k.epoch == like.epoch && k.fp == like.fp && k.duration == like.duration).map(|(_, f)| f.clone())
}

pub(super) fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "clip.findHighlights",
            label: "Find Highlights",
            menu: &[],
            shortcut: None,
            params: r#"{"items":[id],"sampleFps":1..10=10,"top":n=20,"perClip":n=3,"minSeconds":f64=2,"forReview":bool=false,"wait":bool=false}"#,
            enabled: crate::commands::always,
            run: find_highlights,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "clip.highlights",
            label: "Highlights",
            menu: &[],
            shortcut: None,
            params: r#"{"items":[id],"top":n=20,"perClip":n=3,"minSeconds":f64=2,"forReview":bool=false}"#,
            enabled: crate::commands::always,
            run: highlights,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
    ]
}

/// One best stretch of an item.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ItemSegment {
    pub item: ItemId,
    pub start: Tick,
    pub end: Tick,
    /// The key time (the landing of a jump).
    pub peak: Tick,
    pub score: f32,
    pub kind: Kind,
    /// Mean colour around the key time.
    pub signature: [f32; 3],
}

fn seg_json(s: &ItemSegment) -> Value {
    json!({"item": s.item.0, "start": s.start.0, "end": s.end.0, "peak": s.peak.0, "score": s.score, "kind": s.kind.as_str()})
}

/// The best `top` events of `items` (at most `per_clip` per item, at least `min_s` long) plus their
/// scenic stretches, from the analyses in the caches, scored over all of them together, and the items
/// that have none. For the cut planner.
pub(crate) fn highlight_segments(s: &Session, items: &[ItemId], top: usize, per_clip: usize, min_s: f64) -> (Vec<ItemSegment>, Vec<ItemId>) {
    let mut have = Vec::new();
    let mut missing = Vec::new();
    for &id in items {
        match latest_features(s, id) {
            Some(f) => have.push((id, f)),
            None => missing.push(id),
        }
    }
    (segments_of(s, &have, top, per_clip, min_s, false), missing)
}

fn segments_of(s: &Session, have: &[(ItemId, Features)], top: usize, per_clip: usize, min_s: f64, for_review: bool) -> Vec<ItemSegment> {
    let clips: Vec<&ClipSeries> = have.iter().map(|(_, f)| f.as_ref()).collect();
    let mut all = hl::find_segments(&clips, &ScoreOptions::default());
    all.retain(|g| g.end_s - g.start_s >= min_s);
    // for a reviewer: the events and, besides them, the calmest stretch of every clip
    let picked = if for_review { hl::select_for_review(all, hl::find_calm(&clips, REVIEW_CALM_S), top, per_clip) } else { hl::select(all, top, per_clip) };
    picked
        .into_iter()
        .filter_map(|g| {
            let (item, _) = have.get(g.clip)?;
            let dur = s.project.item(*item).map_or(Tick(i64::MAX), |it| it.duration());
            let t = |x: f64| Tick::from_seconds_f64(x).min(dur);
            Some(ItemSegment { item: *item, start: t(g.start_s), end: t(g.end_s), peak: t(g.peak_s), score: g.score, kind: g.kind, signature: g.signature })
        })
        .collect()
}

/// What the item's file is as far as the caches are concerned: the identity when it is the recorded one.
pub(super) fn current_identity(s: &Session, item: ItemId) -> Option<filmcraft_project::MediaIdentity> {
    let filmcraft_project::ItemKind::Media(m) = &s.project.item(item)?.kind else { return None };
    let filmcraft_project::MediaRef::File { path } = &m.media else { return None };
    if m.offline {
        return None;
    }
    let file = s.media.follow(path).ok()?;
    let identity = crate::relink::identity_of(&*s.services, &file).ok()?;
    (m.identity == Some(identity)).then_some(identity)
}

pub(super) fn disk_dir(s: &Session) -> Option<PathBuf> {
    (s.prefs.media_analysis.cache_results == "mediaCache").then(|| s.media_cache_dir()).flatten()
}

fn fps_milli(fps: f64) -> u32 {
    (fps * 1000.0).round().clamp(1.0, 1e9) as u32
}

fn mem_key(s: &Session, item: ItemId, identity: Option<filmcraft_project::MediaIdentity>, fps: f64) -> MemKey {
    let duration = s.project.item(item).map_or(0, |i| i.duration().0);
    MemKey {
        item: item.0,
        epoch: if identity.is_some() { 0 } else { s.document_epoch },
        fp: identity.map_or(0, |i| i.fingerprint),
        duration,
        fps_milli: fps_milli(fps),
    }
}

pub(super) fn latest_features(s: &Session, item: ItemId) -> Option<Features> {
    let identity = current_identity(s, item);
    let like = mem_key(s, item, identity, DEFAULT_FPS);
    if let Some(f) = memory_latest(&like) {
        return Some(f);
    }
    // nothing in memory: the default analysis of a file seen in an earlier session
    let (dir, identity) = (disk_dir(s)?, identity?);
    let f = Arc::new(cache::load(&dir, &cache::Key { identity, duration: like.duration, fps_milli: like.fps_milli })?);
    memory_put(like, f.clone());
    Some(f)
}

struct Params {
    fps: f64,
    top: usize,
    per_clip: usize,
    min_s: f64,
    /// Offer a reviewer more events per clip and each clip's calm stretch.
    for_review: bool,
}

fn finite_p(p: &Value, k: &str) -> Option<f64> {
    f64_p(p, k).filter(|x| x.is_finite())
}

fn params(p: &Value) -> Params {
    let for_review = bool_p(p, "forReview").unwrap_or(false);
    Params {
        for_review,
        fps: finite_p(p, "sampleFps").unwrap_or(DEFAULT_FPS).clamp(1.0, 10.0),
        top: u64_p(p, "top").unwrap_or(20).clamp(1, 500) as usize,
        per_clip: u64_p(p, "perClip")
            .unwrap_or(if for_review { REVIEW_PER_CLIP } else { DEFAULT_PER_CLIP } as u64)
            .clamp(1, if for_review { REVIEW_PER_CLIP } else { 50 } as u64) as usize,
        min_s: finite_p(p, "minSeconds").unwrap_or(2.0).clamp(0.0, 3600.0),
    }
}

/// The distinct item ids of `items`, in order.
pub(super) fn item_ids(cmd: &str, p: &Value) -> Result<Vec<u64>> {
    let arr = p.get("items").and_then(Value::as_array).filter(|a| !a.is_empty()).ok_or_else(|| bad(cmd, "pass `items`: a list of media item ids"))?;
    if arr.len() > MAX_ITEMS {
        return Err(bad(cmd, format!("at most {MAX_ITEMS} items per call")));
    }
    let mut out: Vec<u64> = Vec::new();
    for v in arr {
        let id = v.as_u64().ok_or_else(|| bad(cmd, "`items` holds item ids (whole numbers)"))?;
        if !out.contains(&id) {
            out.push(id);
        }
    }
    Ok(out)
}

fn highlights(s: &mut Session, p: &Value) -> Result<Value> {
    let ids = item_ids("clip.highlights", p)?;
    let pr = params(p);
    let items: Vec<ItemId> = ids.into_iter().map(ItemId).collect();
    let mut missing = Vec::new();
    let mut have = Vec::new();
    for &id in &items {
        match latest_features(s, id) {
            Some(f) => have.push((id, f)),
            None => missing.push(id),
        }
    }
    let segs = segments_of(s, &have, pr.top, pr.per_clip, pr.min_s, pr.for_review);
    Ok(json!({"segments": segs.iter().map(seg_json).collect::<Vec<_>>(), "missing": missing.iter().map(|i| i.0).collect::<Vec<_>>()}))
}

/// An item to analyse in the job.
struct Work {
    item: ItemId,
    name: String,
    duration_s: f64,
    has_audio: bool,
    scale: f32,
    frames: u64,
    key: MemKey,
    disk: Option<cache::Key>,
}

fn mmss(seconds: f64) -> String {
    let t = seconds.max(0.0) as u64;
    format!("{:02}:{:02}", t / 60, t % 60)
}

#[cfg(test)]
thread_local! {
    /// Test hook: the next job waits for its cancel flag before it starts.
    pub(super) static HOLD_NEXT_JOB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn hold_next_job() -> bool {
    #[cfg(test)]
    {
        HOLD_NEXT_JOB.with(|h| h.take())
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn find_highlights(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.findHighlights";
    let ids = item_ids(CMD, p)?;
    let pr = params(p);
    let mut warnings: Vec<String> = Vec::new();
    let mut usable: Vec<(ItemId, MemKey, Option<cache::Key>)> = Vec::new();
    let mut work: Vec<Work> = Vec::new();
    let mut have: Vec<(ItemId, Features)> = Vec::new();
    let dir = disk_dir(s);
    for id in ids {
        let item = ItemId(id);
        let Some(it) = s.project.item(item) else {
            warnings.push(format!("item {id}: no such item"));
            continue;
        };
        let Some(m) = it.as_media().filter(|m| m.info.has_video() && it.duration() > Tick::ZERO) else {
            warnings.push(format!("{}: no video", it.name));
            continue;
        };
        let width = m.info.video.as_ref().map_or(1, |v| v.width).max(1);
        let identity = current_identity(s, item);
        let key = mem_key(s, item, identity, pr.fps);
        let disk = identity.map(|identity| cache::Key { identity, duration: key.duration, fps_milli: key.fps_milli });
        usable.push((item, key, disk.clone()));
        let cached = memory_get(&key).or_else(|| {
            let f = Arc::new(cache::load(dir.as_deref()?, disk.as_ref()?)?);
            memory_put(key, f.clone());
            Some(f)
        });
        if let Some(f) = cached {
            have.push((item, f));
            continue;
        }
        let duration_s = it.duration().seconds();
        work.push(Work {
            item,
            name: it.name.clone(),
            duration_s,
            has_audio: m.info.has_audio(),
            scale: (FRAME_WIDTH / f64::from(width)).min(1.0) as f32,
            frames: (duration_s * pr.fps).ceil().max(1.0) as u64,
            key,
            disk,
        });
    }
    if usable.is_empty() {
        return Err(bad(CMD, format!("none of the items is a media item with video ({})", warnings.join("; "))));
    }
    if work.is_empty() {
        return Ok(reply(s, None, &have, &pr, warnings));
    }
    let total: u64 = work.iter().map(|w| w.frames).sum();
    let cap = (MAX_JOB_HOURS * 3600.0 * pr.fps) as u64;
    if total > cap {
        return Err(bad(
            CMD,
            format!(
                "the clips are too long to analyse in one job ({total} frames to sample, at most {cap} = {MAX_JOB_HOURS} hours of media); pass fewer or shorter clips"
            ),
        ));
    }
    let id = s.next_job_id();
    let label = format!("Find Highlights ({} clip{})", work.len(), if work.len() == 1 { "" } else { "s" });
    let job = crate::Job::new(id, label, crate::JobKind::Other);
    job.progress.total.store(total, Ordering::Relaxed);
    let provider = s.media.full_res_provider(s.project.clone(), s.services.clone()).own_sources();
    let analysing: Vec<u64> = work.iter().map(|w| w.item.0).collect();
    let job_warnings: Arc<Mutex<Vec<String>>> = Arc::default();
    let hold = hold_next_job();
    let (prog, res, out) = (job.progress.clone(), job.result.clone(), job_warnings.clone());
    let fps = pr.fps;
    let run = move || {
        let t0 = web_time::Instant::now();
        if hold {
            let t = web_time::Instant::now();
            while !prog.cancel.load(Ordering::Relaxed) && t.elapsed().as_secs() < 30 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let (mut done, mut analysed, mut cancelled) = (0u64, 0usize, false);
        for w in &work {
            let before = done;
            match analyse(&provider, w, fps, &prog, &mut done) {
                Outcome::Done(f) => {
                    let f = Arc::new(f);
                    memory_put(w.key, f.clone());
                    if let (Some(dir), Some(key)) = (&dir, &w.disk) {
                        // a cache that cannot be written only costs the next analysis
                        let _ = cache::store(dir, key, &f);
                    }
                    analysed += 1;
                }
                Outcome::Failed(why) => {
                    lock(&out).push(why.clone());
                    lock(&prog.warnings).push(why);
                    done = before + w.frames;
                    prog.done.store(done, Ordering::Relaxed);
                }
                Outcome::Cancelled => {
                    cancelled = true;
                    break;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let failed = work.len() - analysed;
        *lock(&prog.status) = if cancelled {
            "Stopped: nothing was changed".into()
        } else if failed == 0 {
            format!("Analysed {analysed} clip(s) ({secs:.1}s)")
        } else {
            format!("Analysed {analysed} of {} clip(s); {failed} could not be analysed", work.len())
        };
        let r = if cancelled {
            Err("stopped".to_string())
        } else if analysed == 0 {
            Err(lock(&out).join("; "))
        } else {
            Ok(filmcraft_export::Report {
                path: String::new(),
                frames: done,
                seconds: secs,
                bytes: 0,
                render_fps: done as f64 / secs.max(1e-6),
                ..Default::default()
            })
        };
        *lock(&res) = Some(r);
        prog.finished.store(true, Ordering::Relaxed);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    if bool_p(p, "wait").unwrap_or(false) || cfg!(target_arch = "wasm32") {
        run();
        let failed = s.jobs.iter().find(|j| j.id == id).and_then(|j| lock(&j.result).clone());
        let mut have = have;
        for (item, key, _) in &usable {
            if let Some(f) = memory_get(key).filter(|_| !have.iter().any(|(i, _)| i == item)) {
                have.push((*item, f));
            }
        }
        warnings.extend(lock(&job_warnings).iter().cloned());
        if let Some(Err(e)) = failed
            && have.is_empty()
        {
            return Err(EngineError::Other(e));
        }
        return Ok(reply(s, Some(id), &have, &pr, warnings));
    }
    crate::export_tools::spawn_job(s, id, "filmcraft-highlights", run)?;
    Ok(json!({"job": id, "analysing": analysing, "warnings": warnings}))
}

/// The full answer from the features of `have`, in the order the items were named.
fn reply(s: &Session, job: Option<u64>, have: &[(ItemId, Features)], pr: &Params, warnings: Vec<String>) -> Value {
    let segs = segments_of(s, have, pr.top, pr.per_clip, pr.min_s, pr.for_review);
    let clips: Vec<Value> = have
        .iter()
        .map(|(i, f)| json!({"item": i.0, "name": s.project.item(*i).map(|it| it.name.clone()).unwrap_or_default(), "samples": f.samples.len()}))
        .collect();
    json!({"job": job, "clips": clips, "segments": segs.iter().map(seg_json).collect::<Vec<_>>(), "warnings": warnings})
}

enum Outcome {
    Done(ClipSeries),
    Failed(String),
    Cancelled,
}

/// Decode and reduce one item. `done` counts the frames sampled in the whole job.
fn analyse(provider: &impl SourceProvider, w: &Work, fps: f64, prog: &filmcraft_export::Progress, done: &mut u64) -> Outcome {
    let cancelled = || prog.cancel.load(Ordering::Relaxed);
    if cancelled() {
        return Outcome::Cancelled;
    }
    let Some(src) = provider.source(w.item) else { return Outcome::Failed(format!("{}: the media is not available", w.name)) };
    if src.is_offline_slate() {
        return Outcome::Failed(format!("{}: the media is offline", w.name));
    }
    let mut notes = Vec::new();
    *lock(&prog.status) = format!("{}: reading the audio", w.name);
    let levels = if w.has_audio && src.info().audio().is_some() {
        match audio_levels(&*src, w.duration_s, &cancelled) {
            Ok(Some(l)) => l,
            Ok(None) => return Outcome::Cancelled,
            Err(e) => {
                notes.push(format!("{}: can't read the audio ({e}); scored without it", w.name));
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    let mut reducer = FrameReducer::new();
    let mut samples: Vec<(f64, hl::FrameStats)> = Vec::with_capacity(w.frames.min(1 << 20) as usize);
    for k in 0..w.frames {
        if cancelled() {
            return Outcome::Cancelled;
        }
        let t = k as f64 / fps;
        let frame = match src.video_frame(FrameRequest { time: Tick::from_seconds_f64(t), scale: w.scale }) {
            Ok(f) => f,
            Err(e) => return Outcome::Failed(format!("{}: can't decode frame at {}: {e}", w.name, mmss(t))),
        };
        samples.push((t, reducer.push_rgba(&frame.to_rgba8(), frame.width as usize, frame.height as usize)));
        *done += 1;
        prog.done.store(*done, Ordering::Relaxed);
        *lock(&prog.status) = format!("{}: {} of {}", w.name, mmss(t), mmss(w.duration_s));
    }
    match hl::build_series(&samples, &levels, fps, w.duration_s) {
        Ok(f) => {
            for n in notes {
                lock(&prog.warnings).push(n);
            }
            Outcome::Done(f)
        }
        Err(e) => Outcome::Failed(format!("{}: {e}", w.name)),
    }
}

/// RMS level (dB) at [`hl::AUDIO_HZ`], reading `AUDIO_BLOCK_S` seconds at a time. `Ok(None)`: cancelled.
fn audio_levels(src: &dyn MediaSource, duration_s: f64, cancelled: &dyn Fn() -> bool) -> std::result::Result<Option<Vec<f32>>, String> {
    let window_s = 1.0 / hl::AUDIO_HZ;
    let n = hl::audio_count(duration_s).map_err(|e| e.to_string())?;
    let mut sum = vec![0.0f64; n];
    let mut count = vec![0u64; n];
    let total = (duration_s * f64::from(AUDIO_RATE)) as usize;
    let block = AUDIO_BLOCK_S * AUDIO_RATE as usize;
    let per_window = window_s * f64::from(AUDIO_RATE);
    let mut pos = 0usize;
    while pos < total {
        if cancelled() {
            return Ok(None);
        }
        let frames = block.min(total - pos);
        let buf = src.audio(pos as i64, frames, AUDIO_RATE).map_err(|e| e.to_string())?;
        let len = buf.channels.iter().map(Vec::len).min().unwrap_or(0).min(frames);
        if len == 0 {
            break;
        }
        let ch = buf.channels.len() as f32;
        for i in 0..len {
            let m = buf.channels.iter().map(|c| c[i]).sum::<f32>() / ch;
            let m = if m.is_finite() { f64::from(m) } else { 0.0 };
            let w = (((pos + i) as f64 / per_window) as usize).min(n - 1);
            sum[w] += m * m;
            count[w] += 1;
        }
        pos += frames;
    }
    Ok(Some(
        sum.iter()
            .zip(&count)
            .map(|(s, &c)| if c == 0 { hl::SILENCE_DB } else { (10.0 * (s / c as f64).max(1e-12).log10()).max(f64::from(hl::SILENCE_DB)) as f32 })
            .collect(),
    ))
}

/// `items` without the ones that are the same file as an earlier one (same identity, else same
/// path), and how many were dropped. Items that are not files are all kept.
pub(crate) fn distinct_items(s: &Session, items: &[ItemId]) -> (Vec<ItemId>, usize) {
    #[derive(PartialEq)]
    enum Same {
        Identity(filmcraft_project::MediaIdentity),
        Path(String),
        Item(ItemId),
    }
    let key = |id: ItemId| -> Same {
        let Some(filmcraft_project::ItemKind::Media(m)) = s.project.item(id).map(|i| &i.kind) else { return Same::Item(id) };
        match (&m.identity, &m.media) {
            (Some(identity), _) => Same::Identity(*identity),
            (None, filmcraft_project::MediaRef::File { path }) => Same::Path(path.to_string()),
            _ => Same::Item(id),
        }
    };
    let mut keys: Vec<Same> = Vec::new();
    let mut out = Vec::new();
    for &id in items {
        let k = key(id);
        if !keys.contains(&k) {
            keys.push(k);
            out.push(id);
        }
    }
    let dropped = items.len() - out.len();
    (out, dropped)
}
