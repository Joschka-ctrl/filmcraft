//! `clip.reframeFollow` and `sequence.makeVertical`: every clip fills the frame by cropping, and the crop window follows
//! the rider (local feature). No blurred fill and no bars, ever.
//!
//! * `clip.reframeFollow {clips?: [clipId], sequence?: id, everySeconds: f64 = 0.25, wait: bool = false}` makes a COPY of the
//!   sequence (`"<name> - reframed"`, the original is never touched) and, in the copy, scales every video clip whose aspect
//!   differs from the sequence's so it covers the frame (Motion scale) and keyframes Motion position along the cropped
//!   axis from the motion in the footage (about two keyframes a second, smoothed). Without `clips` the selected clips are
//!   used, else every video clip. The copy is opened. One undo step.
//! * `sequence.makeVertical {sequence?: id, name?: str, everySeconds: f64 = 0.25, wait: bool = false}` makes a copy at
//!   1080x1920 (`"<name>_Hochformat"`) with every track and clip, and reframes all its video clips the same way.
//!
//! Without `wait` the answer is `{job, pending: true}` and [`poll`] makes the copy when the analysis has finished (nothing
//! shows before; an error changes nothing). With nothing to analyse (or `wait`) the answer is
//! `{sequence, clips, followed, size: [w, h], warnings}`. The tools that build sequences call [`static_cover`] (instant
//! centred cover) and [`follow_later`] (the follow keyframes when a background job has finished, in place on the new
//! sequence). Clips that are reversed get the static cover only.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use filmcraft_cut_to_music::follow::{Axis, LumaFrame, follow_track};
use filmcraft_geom::Vec2;
use filmcraft_media::FrameRequest;
use filmcraft_project::{ClipId, ItemId, ParamValue, Sequence, TrackItem};
use filmcraft_render::SourceProvider;
use filmcraft_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, f64_p, str_p, u64_p};
use crate::{EngineError, Result, Session};

const FOLLOW: &str = "clip.reframeFollow";
const VERTICAL: &str = "sequence.makeVertical";
/// Width the frames are sampled at (pixels).
const FRAME_WIDTH: f64 = 96.0;
/// Most frames one job samples.
const MAX_FRAMES: u64 = 60_000;
/// Seconds between position keyframes (about two a second).
const KEY_EVERY: f64 = 0.5;
/// Size of the vertical version.
const VERTICAL_SIZE: (u32, u32) = (1080, 1920);
/// Aspects closer than this count as equal.
const ASPECT_EPS: f64 = 0.005;

pub(super) fn commands() -> Vec<CommandSpec> {
    let spec = |id, label, menu, params, run: fn(&mut Session, &Value) -> Result<Value>| CommandSpec {
        id,
        label,
        menu,
        shortcut: None,
        params,
        enabled: crate::commands::always,
        run,
        journal: true,
        named: crate::commands::NamedKeys::NONE,
    };
    vec![
        spec(FOLLOW, "Fill Frame and Follow Rider", &["Clip"], r#"{"clips":[id]?,"sequence":id?,"everySeconds":f64=0.25,"wait":bool=false}"#, follow),
        spec(VERTICAL, "Make Vertical Version", &["Sequence"], r#"{"sequence":id?,"name":str?,"everySeconds":f64=0.25,"wait":bool=false}"#, vertical),
    ]
}

// ---------------------------------------------------------------------------------------------------------------------
// geometry

/// How a clip covers the frame.
#[derive(Clone, Copy, Debug)]
struct Geo {
    /// Motion scale in percent that makes the picture cover the frame.
    scale_pct: f64,
    /// The axis the picture is cropped along.
    axis: Axis,
    /// Share of the picture's extent along `axis` the frame shows (1: nothing cropped).
    window: f64,
    /// Size of the scaled picture in sequence pixels.
    shown: (f64, f64),
    /// Size of the sequence.
    frame: (f64, f64),
}

fn differs(src: (u32, u32), seq: (u32, u32)) -> bool {
    if src.0 == 0 || src.1 == 0 || seq.0 == 0 || seq.1 == 0 {
        return false;
    }
    (f64::from(src.0) / f64::from(src.1) - f64::from(seq.0) / f64::from(seq.1)).abs() > ASPECT_EPS
}

fn geometry(src: (u32, u32), seq: (u32, u32)) -> Option<Geo> {
    if src.0 == 0 || src.1 == 0 || seq.0 == 0 || seq.1 == 0 {
        return None;
    }
    let (sw, sh) = (f64::from(seq.0), f64::from(seq.1));
    let k = (sw / f64::from(src.0)).max(sh / f64::from(src.1));
    let shown = (f64::from(src.0) * k, f64::from(src.1) * k);
    let (axis, window) = if shown.0 / sw >= shown.1 / sh { (Axis::X, (sw / shown.0).min(1.0)) } else { (Axis::Y, (sh / shown.1).min(1.0)) };
    Some(Geo { scale_pct: k * 100.0, axis, window, shown, frame: (sw, sh) })
}

impl Geo {
    /// Motion position that puts fraction `f` of the picture (along the cropped axis) in the middle of the frame.
    fn position(&self, f: f64) -> Vec2 {
        let (sw, sh) = self.frame;
        let (w, h) = self.shown;
        let f = if f.is_finite() { f.clamp(0.0, 1.0) } else { 0.5 };
        match self.axis {
            Axis::X => Vec2::new((sw / 2.0 + (0.5 - f) * w).clamp((sw - w / 2.0).min(sw / 2.0), (w / 2.0).max(sw / 2.0)), sh / 2.0),
            Axis::Y => Vec2::new(sw / 2.0, (sh / 2.0 + (0.5 - f) * h).clamp((sh - h / 2.0).min(sh / 2.0), (h / 2.0).max(sh / 2.0))),
        }
    }
}

/// One video clip to frame.
#[derive(Clone)]
struct Edit {
    ti: usize,
    ii: usize,
    id: ClipId,
    media: ItemId,
    name: String,
    source_in: Tick,
    duration: Tick,
    speed: f64,
    media_len: Tick,
    geo: Geo,
    /// Whether the footage can be followed (a window narrower than the picture, played forwards).
    follow: bool,
}

fn media_size(s: &Session, item: ItemId) -> Option<(u32, u32)> {
    let v = s.project.item(item)?.as_media()?.info.video.as_ref()?;
    Some((v.width, v.height))
}

/// The video clips of `seq` to frame for a sequence of `size`. `force` frames clips whose aspect already matches too.
fn plan_edits(s: &Session, seq: &Sequence, size: (u32, u32), only: Option<&[ClipId]>, force: bool) -> Vec<Edit> {
    let mut out = Vec::new();
    for (ti, t) in seq.video_tracks.iter().enumerate() {
        for (ii, c) in t.items.iter().enumerate() {
            if only.is_some_and(|o| !o.contains(&c.id)) {
                continue;
            }
            let Some(src) = media_size(s, c.item) else { continue };
            if !force && !differs(src, size) {
                continue;
            }
            let Some(geo) = geometry(src, size) else { continue };
            let it = s.project.item(c.item);
            out.push(Edit {
                ti,
                ii,
                id: c.id,
                media: c.item,
                name: it.map_or_else(String::new, |i| i.name.clone()),
                source_in: c.source_in,
                duration: c.duration,
                speed: c.speed,
                media_len: it.map_or(Tick::ZERO, |i| i.duration()),
                geo,
                follow: geo.window < 0.999 && !c.reverse && c.speed.is_finite() && c.speed > 0.0 && c.duration > Tick::ZERO,
            });
        }
    }
    out
}

/// Cover the frame and, with a track, follow along the cropped axis. False when the clip has no Motion effect.
fn apply_item(item: &mut TrackItem, geo: &Geo, track: Option<&[(Tick, f64)]>) -> bool {
    item.scale_to_frame = false;
    let Some(m) = item.effect_mut("motion") else { return false };
    if let Some(p) = m.param_mut("scale") {
        p.keyframes.clear();
        p.value = ParamValue::Float(geo.scale_pct);
    }
    if let Some(p) = m.param_mut("position") {
        p.keyframes.clear();
        p.value = ParamValue::Vec2(geo.position(0.5));
        if let Some(track) = track.filter(|t| !t.is_empty()) {
            for (t, f) in track {
                p.put_keyframe(*t, ParamValue::Vec2(geo.position(*f)));
            }
            if let Some(first) = p.keyframes.first() {
                p.value = first.value.clone();
            }
        }
    }
    true
}

/// same: the sequence is the one the edits were planned on (a copy has new clip ids, the same places).
fn apply_edits(q: &mut Sequence, edits: &[Edit], tracks: &HashMap<u64, Vec<(Tick, f64)>>, same: bool) -> (usize, usize) {
    let (mut done, mut followed) = (0, 0);
    for e in edits {
        let Some(item) = q.video_tracks.get_mut(e.ti).and_then(|t| t.items.get_mut(e.ii)).filter(|i| !same || i.id == e.id) else { continue };
        let track = tracks.get(&e.id.0).map(Vec::as_slice);
        if apply_item(item, &e.geo, track) {
            done += 1;
            followed += usize::from(track.is_some_and(|t| !t.is_empty()));
        }
    }
    (done, followed)
}

// ---------------------------------------------------------------------------------------------------------------------
// names

/// `name` without a trailing `suffix` (and number) an earlier run added.
fn strip_suffix_n<'a>(name: &'a str, suffix: &str) -> &'a str {
    let mut n = name.trim_end();
    loop {
        let bare = n.trim_end_matches(|c: char| c.is_ascii_digit()).trim_end();
        let Some(rest) = [bare, n].iter().find_map(|t| t.strip_suffix(suffix)) else { return n };
        n = rest.trim_end();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// requests

#[derive(Clone)]
enum Mode {
    /// A copy of the sequence, reframed (`vertical`: at 1080x1920).
    Copy { vertical: bool, name: Option<String> },
    /// The sequence itself: one this feature just built.
    InPlace,
}

#[derive(Clone)]
struct Req {
    seq: ItemId,
    only: Option<Vec<ClipId>>,
    every: f64,
    mode: Mode,
}

impl Req {
    fn size(&self, s: &Session) -> Result<(u32, u32)> {
        match self.mode {
            Mode::Copy { vertical: true, .. } => Ok(VERTICAL_SIZE),
            _ => s.project.sequence(self.seq).map(|q| (q.settings.width, q.settings.height)).ok_or(EngineError::NoSequence),
        }
    }
    fn force(&self) -> bool {
        matches!(self.mode, Mode::Copy { vertical: true, .. })
    }
    fn label(&self) -> &'static str {
        if self.force() { "Make Vertical Version" } else { "Fill Frame and Follow Rider" }
    }
}

type Tracks = Arc<Mutex<HashMap<u64, Vec<(Tick, f64)>>>>;

struct Pending {
    owner: usize,
    progress: Arc<filmcraft_export::Progress>,
    epoch: u64,
    req: Req,
    out: Tracks,
}

fn pending() -> std::sync::MutexGuard<'static, Vec<Pending>> {
    static P: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
    P.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn owner(s: &Session) -> usize {
    Arc::as_ptr(&s.media) as usize
}

fn parse_common(s: &Session, cmd: &str, p: &Value) -> Result<(ItemId, f64, bool)> {
    if !(p.is_null() || p.is_object()) {
        return Err(bad(cmd, "the parameters are an object"));
    }
    let seq = match p.get("sequence") {
        None | Some(Value::Null) => s.state.active_sequence.ok_or_else(|| bad(cmd, "no sequence is open; pass `sequence`"))?,
        Some(_) => ItemId(u64_p(p, "sequence").ok_or_else(|| bad(cmd, "`sequence` must be an item id"))?),
    };
    if s.project.sequence(seq).is_none() {
        return Err(bad(cmd, "no such sequence"));
    }
    let every = match p.get("everySeconds") {
        None | Some(Value::Null) => 0.25,
        Some(_) => f64_p(p, "everySeconds")
            .filter(|e| e.is_finite() && (0.05..=5.0).contains(e))
            .ok_or_else(|| bad(cmd, "`everySeconds` is a number from 0.05 to 5"))?,
    };
    let wait = match p.get("wait") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad(cmd, "`wait` is true or false")),
    } || cfg!(target_arch = "wasm32");
    Ok((seq, every, wait))
}

fn follow(s: &mut Session, p: &Value) -> Result<Value> {
    let (seq, every, wait) = parse_common(s, FOLLOW, p)?;
    let q = s.project.sequence(seq).ok_or(EngineError::NoSequence)?;
    let all = |q: &Sequence| -> Vec<ClipId> { q.video_tracks.iter().flat_map(|t| t.items.iter().map(|i| i.id)).collect() };
    let only: Option<Vec<ClipId>> = match p.get("clips") {
        None | Some(Value::Null) => {
            let have = all(q);
            let picked: Vec<ClipId> = s.state.selection.iter().copied().filter(|c| have.contains(c)).collect();
            (!picked.is_empty()).then_some(picked)
        }
        Some(Value::Array(a)) => {
            let have = all(q);
            let mut v = Vec::new();
            for x in a {
                let id = ClipId(x.as_u64().ok_or_else(|| bad(FOLLOW, "`clips` are clip ids"))?);
                if !have.contains(&id) {
                    return Err(bad(FOLLOW, format!("clip {} is not a video clip of the sequence", id.0)));
                }
                v.push(id);
            }
            Some(v)
        }
        Some(_) => return Err(bad(FOLLOW, "`clips` is a list of clip ids")),
    };
    let req =
        Req { seq, only, every, mode: Mode::Copy { vertical: false, name: str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).map(str::to_string) } };
    if plan_edits(s, q, req.size(s)?, req.only.as_deref(), false).is_empty() {
        return Err(bad(FOLLOW, "no clip needs reframing: every video clip already has the aspect of the sequence"));
    }
    launch(s, req, wait)
}

fn vertical(s: &mut Session, p: &Value) -> Result<Value> {
    let (seq, every, wait) = parse_common(s, VERTICAL, p)?;
    let name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) => Some(n.trim().to_string()).filter(|n| !n.is_empty()),
        Some(_) => return Err(bad(VERTICAL, "`name` is text")),
    };
    launch(s, Req { seq, only: None, every, mode: Mode::Copy { vertical: true, name } }, wait)
}

/// Analyse what needs following, then (at once or when the job has finished) apply the edit.
fn launch(s: &mut Session, req: Req, wait: bool) -> Result<Value> {
    let q = s.project.sequence(req.seq).ok_or(EngineError::NoSequence)?;
    let edits = plan_edits(s, q, req.size(s)?, req.only.as_deref(), req.force());
    let work: Vec<Edit> = edits.into_iter().filter(|e| e.follow).collect();
    let out: Tracks = Arc::default();
    if work.is_empty() {
        return finish(s, &req, &lock(&out).clone(), Vec::new());
    }
    let every = req.every;
    let frames_of = move |e: &Edit| (e.duration.seconds() / every).ceil().max(1.0) as u64 + 1;
    let total: u64 = work.iter().map(frames_of).sum();
    if total > MAX_FRAMES {
        return Err(bad(
            req_cmd(&req),
            format!("the clips are too long to analyse in one go ({total} frames to sample, at most {MAX_FRAMES}); pass fewer clips"),
        ));
    }
    let id = s.next_job_id();
    let job = crate::Job::new(id, format!("Follow the Rider ({} clip{})", work.len(), if work.len() == 1 { "" } else { "s" }), crate::JobKind::Other);
    job.progress.total.store(total, Ordering::Relaxed);
    let provider = s.media.full_res_provider(s.project.clone(), s.services.clone()).own_sources();
    let notes: Arc<Mutex<Vec<String>>> = Arc::default();
    let (prog, res, sink, warn) = (job.progress.clone(), job.result.clone(), out.clone(), notes.clone());
    let run = move || {
        let t0 = web_time::Instant::now();
        let mut done = 0u64;
        let mut cancelled = false;
        for e in &work {
            match sample(&provider, e, every, &prog, &mut done) {
                Ok(Some(track)) => {
                    lock(&sink).insert(e.id.0, track);
                }
                Ok(None) => {
                    cancelled = true;
                    break;
                }
                Err(why) => {
                    lock(&warn).push(why.clone());
                    lock(&prog.warnings).push(why);
                    done += frames_of(e);
                    prog.done.store(done, Ordering::Relaxed);
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        *lock(&prog.status) = if cancelled { "Stopped: nothing was changed".into() } else { format!("Followed {} clip(s) ({secs:.1}s)", lock(&sink).len()) };
        let r = if cancelled {
            Err("stopped".to_string())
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
    let progress = job.progress.clone();
    s.jobs.push(job);
    if wait {
        run();
        if progress.cancel.load(Ordering::Relaxed) {
            return Err(bad(req_cmd(&req), "stopped; nothing was changed"));
        }
        let warnings = lock(&notes).clone();
        return finish(s, &req, &lock(&out).clone(), warnings);
    }
    crate::export_tools::spawn_job(s, id, "filmcraft-reframe", run)?;
    let me = owner(s);
    let mut q = pending();
    q.retain(|x| !(x.owner == me && x.req.seq == req.seq && matches!(x.req.mode, Mode::InPlace) && matches!(req.mode, Mode::InPlace)));
    q.push(Pending { owner: me, progress, epoch: s.document_epoch, req, out });
    Ok(json!({"job": id, "pending": true}))
}

fn req_cmd(req: &Req) -> &'static str {
    if req.force() { VERTICAL } else { FOLLOW }
}

/// Sample the clip and follow the motion. `Ok(None)`: cancelled.
fn sample(
    provider: &impl SourceProvider,
    e: &Edit,
    every: f64,
    prog: &filmcraft_export::Progress,
    done: &mut u64,
) -> std::result::Result<Option<Vec<(Tick, f64)>>, String> {
    let src = provider.source(e.media).ok_or_else(|| format!("{}: the media is not available", e.name))?;
    if src.is_offline_slate() {
        return Err(format!("{}: the media is offline", e.name));
    }
    let dur = e.duration.seconds();
    let n = (dur / every).ceil().max(1.0) as u64 + 1;
    let (w, _) = (f64::from(src.info().video.as_ref().map_or(1, |v| v.width).max(1)), ());
    let scale = (FRAME_WIDTH / w).min(1.0) as f32;
    let last = (e.media_len - Tick(1)).max(Tick::ZERO);
    let mut frames = Vec::new();
    let mut times = Vec::new();
    for k in 0..n {
        if prog.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let tc = (k as f64 * every).min(dur);
        let at = (e.source_in + Tick::from_seconds_f64(tc * e.speed)).min(last).max(Tick::ZERO);
        let frame = src.video_frame(FrameRequest { time: at, scale }).map_err(|err| format!("{}: cannot decode the frame at {tc:.1} s: {err}", e.name))?;
        let (fw, fh) = (frame.width as usize, frame.height as usize);
        let rgba = frame.to_rgba8();
        if rgba.len() < fw.saturating_mul(fh).saturating_mul(4) {
            return Err(format!("{}: unexpected frame data", e.name));
        }
        let luma = rgba
            .iter()
            .step_by(4)
            .zip(rgba.iter().skip(1).step_by(4).zip(rgba.iter().skip(2).step_by(4)))
            .take(fw * fh)
            .map(|(r, (g, b))| (0.299 * f32::from(*r) + 0.587 * f32::from(*g) + 0.114 * f32::from(*b)) / 255.0)
            .collect();
        frames.push(LumaFrame { width: fw, height: fh, luma });
        times.push(tc);
        *done += 1;
        prog.done.store(*done, Ordering::Relaxed);
        *lock(&prog.status) = format!("{}: {tc:.0} s of {dur:.0} s", e.name);
    }
    let path = follow_track(&frames, &times, e.geo.axis, e.geo.window);
    let step = ((KEY_EVERY / every).round() as usize).max(1);
    let mut keys: Vec<(Tick, f64)> =
        path.iter().zip(&times).enumerate().filter(|(i, _)| i % step == 0).map(|(_, (f, t))| (Tick::from_seconds_f64(*t), *f)).collect();
    if let (Some(&f), Some(&t)) = (path.last(), times.last())
        && keys.last().is_some_and(|k| k.0 < Tick::from_seconds_f64(t))
    {
        keys.push((Tick::from_seconds_f64(t), f));
    }
    Ok(Some(keys))
}

/// Make the copy (or edit the new sequence) in one undo step.
fn finish(s: &mut Session, req: &Req, tracks: &HashMap<u64, Vec<(Tick, f64)>>, mut warnings: Vec<String>) -> Result<Value> {
    let cmd = req_cmd(req);
    let size = req.size(s)?;
    let q = s.project.sequence(req.seq).ok_or_else(|| bad(cmd, "the sequence is gone"))?;
    let edits = plan_edits(s, q, size, req.only.as_deref(), req.force());
    let label = req.label();
    let (seq, done, followed) = match &req.mode {
        Mode::InPlace if edits.is_empty() => (req.seq, 0, 0),
        Mode::InPlace => {
            let seq = req.seq;
            let (done, followed) = s.edit(label, |pr, _| {
                let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
                Ok(apply_edits(q, &edits, tracks, true))
            })?;
            (seq, done, followed)
        }
        Mode::Copy { vertical, name } => {
            let old_name = s.project.item(req.seq).map_or_else(|| "Sequence".to_string(), |i| i.name.clone());
            let name = name.clone().unwrap_or_else(|| {
                if *vertical {
                    super::snap::free_name(s, &format!("{}_Hochformat", strip_suffix_n(&old_name, "_Hochformat")))
                } else {
                    super::snap::free_name(s, &format!("{} - reframed", strip_suffix_n(&old_name, " - reframed")))
                }
            });
            let orig = req.seq;
            let vertical = *vertical;
            s.edit(label, |pr, st| {
                let copy = pr.duplicate_item(orig).ok_or(EngineError::NoSequence)?;
                copy.name = name;
                let id = copy.id;
                if vertical && let Some(c) = copy.as_sequence_mut() {
                    c.settings.width = VERTICAL_SIZE.0;
                    c.settings.height = VERTICAL_SIZE.1;
                }
                let q = pr.sequence_mut(id).ok_or(EngineError::NoSequence)?;
                let (done, followed) = apply_edits(q, &edits, tracks, false);
                st.active_sequence = Some(id);
                if !st.open_sequences.contains(&id) {
                    st.open_sequences.push(id);
                }
                Ok((id, done, followed))
            })?
        }
    };
    let skipped = edits.len() - done;
    if skipped > 0 {
        warnings.push(format!("{skipped} clip(s) have no Motion effect and were left as they are"));
    }
    Ok(json!({"sequence": seq.0, "clips": done, "followed": followed, "size": [size.0, size.1], "warnings": warnings}))
}

// ---------------------------------------------------------------------------------------------------------------------
// the tools that build sequences

/// Give the clips of a sequence built by a tool a centred cover crop at once (inside the tool's undo group).
pub(super) fn static_cover(s: &mut Session, seq: ItemId) -> Result<()> {
    let q = s.project.sequence(seq).ok_or(EngineError::NoSequence)?;
    let edits = plan_edits(s, q, (q.settings.width, q.settings.height), None, false);
    if edits.is_empty() {
        return Ok(());
    }
    s.edit("Fill Frame", |pr, _| {
        let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
        apply_edits(q, &edits, &HashMap::new(), true);
        Ok(())
    })
}

/// Start the follow analysis of a sequence a tool has just built; the keyframes arrive when the job has finished.
pub(super) fn follow_later(s: &mut Session, seq: ItemId, warnings: &mut Vec<String>) {
    let req = Req { seq, only: None, every: 0.25, mode: Mode::InPlace };
    if let Err(e) = launch(s, req, cfg!(target_arch = "wasm32")) {
        warnings.push(format!("the crop does not follow the rider: {e}"));
    }
}

/// Apply the reframes whose analysis has finished. Called by [`super::poll`].
pub(super) fn poll(s: &mut Session) {
    let me = owner(s);
    let ready: Vec<Pending> = {
        let mut q = pending();
        let (done, rest): (Vec<Pending>, Vec<Pending>) =
            std::mem::take(&mut *q).into_iter().partition(|p| p.owner == me && p.progress.finished.load(Ordering::Relaxed));
        *q = rest;
        done
    };
    for p in ready {
        let what = if p.req.force() { "Make Vertical Version" } else { "Fill Frame and Follow Rider" };
        let failed = if p.progress.cancel.load(Ordering::Relaxed) {
            Some("the analysis was stopped; nothing was changed".to_string())
        } else if p.epoch != s.document_epoch {
            Some("the project was replaced; nothing was changed".to_string())
        } else {
            let tracks = lock(&p.out).clone();
            finish(s, &p.req, &tracks, Vec::new()).err().map(|e| e.to_string())
        };
        match failed {
            Some(e) => s.error_toast(req_cmd(&p.req), format!("{what}: {e}")),
            None => s.toast(format!("{what}: done")),
        }
    }
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn a_landscape_clip_in_a_portrait_frame_is_cropped_along_x() {
        let g = geometry((1920, 1080), (1080, 1920)).expect("geometry");
        assert!(matches!(g.axis, Axis::X));
        assert!(g.window < 0.5);
        assert!(g.shown.0 >= 1080.0 && g.shown.1 >= 1920.0 - 1e-6);
        for f in [0.0, 0.2, 0.5, 1.0, 9.0, f64::NAN] {
            let p = g.position(f);
            assert!(p.x - g.shown.0 / 2.0 <= 1e-6 && p.x + g.shown.0 / 2.0 >= 1080.0 - 1e-6, "{f}: {p:?}");
        }
    }

    #[test]
    fn the_names_lose_an_earlier_ending() {
        assert_eq!(strip_suffix_n("Ride_Hochformat 2", "_Hochformat"), "Ride");
        assert_eq!(strip_suffix_n("Ride", "_Hochformat"), "Ride");
        assert_eq!(strip_suffix_n("Ride - reframed", " - reframed"), "Ride");
    }
}
