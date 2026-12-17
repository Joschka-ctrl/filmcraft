//! Looking at the footage, locally (SigLIP on the CPU; the weights, about 800 MB, are downloaded on first
//! use into `<media cache>/Models/siglip-base-patch16-224/`).
//!
//! * `clip.autoTag {items, everySeconds=1.0 (0.25..10), wait=false}` samples a frame every `everySeconds`
//!   seconds, embeds it, caches the embeddings per file (`<media cache>/Highlights/vision/`) and turns what
//!   the frames show (a jump, a funny face, bathing, a lake, ...) into moments stored as markers whose comment
//!   starts with `cut-to-music:auto:` (and in the cache). A review of a person or a reviewer wins where it
//!   covers the same time; both stay stored. Media up to 6 hours and 50 000 frames per call. A job
//!   (progress, cancel) unless `wait`.
//! * `clip.searchVisual {items, text, top=20, everySeconds=1.0}` ranks the cached frames of the items by how
//!   well they match a sentence (`{results: [{item, name, seconds, score}], missing}`).

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use filmcraft_cut_to_music::vision::store::{Embeddings, MAX_FRAMES};
use filmcraft_cut_to_music::vision::tags::{self, TAGS};
use filmcraft_project::{ItemId, MediaIdentity};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::highlights::{current_identity, disk_dir, item_ids, latest_features};
use super::reviews::{Moment, clean_tag, store_auto};
use crate::commands::{CommandSpec, bad, bool_p, f64_p, u64_p};
use crate::{EngineError, Result, Session};

const DEFAULT_EVERY_S: f64 = 1.0;
const MIN_EVERY_S: f64 = 0.25;
const MAX_EVERY_S: f64 = 10.0;
const MAX_HOURS: f64 = 6.0;
const MAX_TEXT: usize = 200;
const MAX_TOP: usize = 200;
/// Embeddings kept in memory (each file's can be a hundred megabytes).
const MEMORY_ENTRIES: usize = 3;
/// Subfolder of the highlight cache.
const FOLDER: &str = "vision";
const MAX_FILE_BYTES: u64 = 256 << 20;
const MAX_PENDING: usize = 16;
/// An audio level rise (dB) that counts as a cheer or a sudden sound.
const CHEER_ONSET_DB: f32 = 6.0;
const MAX_CHEERS: usize = 4_000;

pub(super) fn commands() -> Vec<CommandSpec> {
    let spec = |id, label, params, run: fn(&mut Session, &Value) -> Result<Value>, journal| CommandSpec {
        id,
        label,
        menu: &[],
        shortcut: None,
        params,
        enabled: crate::commands::always,
        run,
        journal,
        named: crate::commands::NamedKeys::NONE,
    };
    vec![
        spec("clip.autoTag", "Auto Tag", r#"{"items":[id],"everySeconds":0.25..10=1.0,"wait":bool=false}"#, auto_tag, true),
        spec("clip.searchVisual", "Search Visual", r#"{"items":[id],"text":str,"top":1..200=20,"everySeconds":0.25..10=1.0}"#, search_visual, false),
    ]
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VKey {
    item: u64,
    /// The document epoch when the identity is unknown, else 0.
    epoch: u64,
    fp: u64,
    duration: i64,
    ms: u32,
}

fn memory() -> &'static Mutex<Vec<(VKey, Arc<Embeddings>)>> {
    static M: Mutex<Vec<(VKey, Arc<Embeddings>)>> = Mutex::new(Vec::new());
    &M
}

fn memory_get(k: &VKey) -> Option<Arc<Embeddings>> {
    lock(memory()).iter().find(|(x, _)| x == k).map(|(_, e)| e.clone())
}

fn memory_put(k: VKey, e: Arc<Embeddings>) {
    let mut m = lock(memory());
    m.retain(|(x, _)| *x != k);
    m.push((k, e));
    while m.len() > MEMORY_ENTRIES {
        m.remove(0);
    }
}

fn every_of(p: &Value) -> Result<f64> {
    match p.get("everySeconds").filter(|v| !v.is_null()) {
        None => Ok(DEFAULT_EVERY_S),
        Some(v) => v
            .as_f64()
            .filter(|e| e.is_finite() && (MIN_EVERY_S..=MAX_EVERY_S).contains(e))
            .ok_or_else(|| bad("clip.autoTag", format!("`everySeconds` is a number from {MIN_EVERY_S} to {MAX_EVERY_S}"))),
    }
}

fn vkey(s: &Session, item: ItemId, identity: Option<MediaIdentity>, every: f64) -> VKey {
    VKey {
        item: item.0,
        epoch: if identity.is_some() { 0 } else { s.document_epoch },
        fp: identity.map_or(0, |i| i.fingerprint),
        duration: s.project.item(item).map_or(0, |i| i.duration().0),
        ms: (every * 1000.0).round().clamp(1.0, 1e9) as u32,
    }
}

fn disk_path(cache: &Path, id: &MediaIdentity, key: &VKey) -> Option<PathBuf> {
    let bytes = serde_json::to_vec(id).ok()?;
    let hash = crate::relink::fingerprint(bytes.len() as u64, &bytes, &[]);
    Some(super::cache::dir(cache).join(FOLDER).join(format!("{:016x}-{hash:016x}-{}-{}.bin", id.fingerprint, key.ms, key.duration)))
}

fn disk_read(path: &Path, duration_s: f64) -> Option<Embeddings> {
    use std::io::Read;
    if !std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file() && m.len() <= MAX_FILE_BYTES) {
        return None;
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path).ok()?.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes).ok()?;
    Embeddings::decode(&bytes).filter(|e| (e.duration_s - duration_s).abs() < 0.01)
}

fn disk_write(path: &Path, e: &Embeddings) -> std::io::Result<()> {
    use std::io::Write;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let bytes = e.encode().ok_or_else(|| std::io::Error::other("the embeddings cannot be encoded"))?;
    let dir = path.parent().ok_or_else(|| std::io::Error::other("no folder"))?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let written = std::fs::File::create_new(&tmp).and_then(|mut f| f.write_all(&bytes)).and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// The cached embeddings of an item (memory, then the media cache).
fn embeddings_of(s: &Session, item: ItemId, every: f64) -> Option<Arc<Embeddings>> {
    let identity = current_identity(s, item);
    let key = vkey(s, item, identity, every);
    if let Some(e) = memory_get(&key) {
        return Some(e);
    }
    let (dir, id) = (disk_dir(s)?, identity?);
    let e = Arc::new(disk_read(&disk_path(&dir, &id, &key)?, s.project.item(item)?.duration().seconds())?);
    memory_put(key, e.clone());
    Some(e)
}

/// The prompts' embeddings with the model's scale and bias.
#[derive(Clone, Serialize, Deserialize)]
struct Bank {
    version: u32,
    scale: f32,
    bias: f32,
    prompts: Vec<Vec<Vec<f32>>>,
}

impl Bank {
    fn sound(&self) -> bool {
        self.version == tags::PROMPT_VERSION
            && self.scale.is_finite()
            && self.bias.is_finite()
            && self.prompts.len() == TAGS.len()
            && self.prompts.iter().zip(TAGS).all(|(p, t)| p.len() == t.prompts.len() && p.iter().all(|v| !v.is_empty() && v.iter().all(|x| x.is_finite())))
    }
}

fn bank_slot() -> &'static Mutex<Option<Arc<Bank>>> {
    static B: Mutex<Option<Arc<Bank>>> = Mutex::new(None);
    &B
}

fn bank_file(cache: &Path) -> PathBuf {
    super::cache::dir(cache).join(FOLDER).join(format!("prompts-v{}.json", tags::PROMPT_VERSION))
}

fn bank_cached(s: &Session) -> Option<Arc<Bank>> {
    if let Some(b) = lock(bank_slot()).clone() {
        return Some(b);
    }
    let bytes = std::fs::read(bank_file(&disk_dir(s)?)).ok().filter(|b| b.len() < (64 << 20))?;
    let b: Bank = serde_json::from_slice(&bytes).ok().filter(Bank::sound)?;
    let b = Arc::new(b);
    *lock(bank_slot()) = Some(b.clone());
    Some(b)
}

/// Moments of one item from its embeddings, stored as the item's visual tags. Returns `(moments, per-tag counts)`.
fn tag_item(s: &mut Session, item: ItemId, e: &Embeddings, bank: &Bank) -> Result<(usize, Vec<(String, usize)>, Vec<Value>)> {
    let frames = tags::score_frames(&e.times, &e.vectors, e.dim, &bank.prompts, bank.scale, bank.bias);
    let cheers = cheers_of(s, item);
    let found = tags::moments_from_frames(&frames, e.duration_s, &cheers);
    let moments: Vec<Moment> = found
        .iter()
        .map(|f| Moment {
            in_s: f.in_s,
            key_s: f.key_s,
            out_s: f.out_s,
            rating: f.rating,
            keep: f.keep,
            kind: f.kind.to_string(),
            desc: f.desc.clone(),
            tags: f.tags.iter().filter_map(|t| clean_tag(t)).collect(),
        })
        .collect();
    let mut counts: Vec<(String, usize)> = Vec::new();
    for f in &found {
        let name = f.tags.first().cloned().unwrap_or_default();
        match counts.iter_mut().find(|c| c.0 == name) {
            Some(c) => c.1 += 1,
            None => counts.push((name, 1)),
        }
    }
    store_auto(s, item, &moments)?;
    // the best frame of every tag, to judge the thresholds by
    let peaks: Vec<Value> = TAGS
        .iter()
        .enumerate()
        .filter_map(|(k, t)| {
            let best = frames.iter().filter_map(|f| f.p.get(k).map(|&p| (p, f.t))).max_by(|a, b| a.0.total_cmp(&b.0))?;
            Some(json!({"tag": t.name, "probability": best.0, "seconds": best.1}))
        })
        .collect();
    Ok((moments.len(), counts, peaks))
}

/// Seconds of sudden sounds (a cheer, a clap) from the highlight analysis, when it has been run.
fn cheers_of(s: &Session, item: ItemId) -> Vec<f64> {
    let Some(f) = latest_features(s, item) else { return Vec::new() };
    let n = f.samples.len();
    (0..n)
        .filter(|&i| {
            let o = f.samples[i].onset;
            o >= CHEER_ONSET_DB && (i == 0 || f.samples[i - 1].onset <= o) && f.samples.get(i + 1).is_none_or(|x| x.onset < o)
        })
        .map(|i| f.samples[i].t)
        .take(MAX_CHEERS)
        .collect()
}

struct Work {
    item: ItemId,
    name: String,
    duration_s: f64,
    frames: usize,
    every: f64,
    scale_to: f64,
    key: VKey,
    disk: Option<PathBuf>,
}

fn times_of(w: &Work) -> Vec<f64> {
    (0..w.frames).map(|k| ((k as f64 + 0.5) * w.every).min((w.duration_s - 0.04).max(0.0))).collect()
}

/// A request waiting for its job.
struct Pending {
    owner: usize,
    progress: Arc<filmcraft_export::Progress>,
    epoch: u64,
    items: Vec<ItemId>,
    every: f64,
}

fn pending() -> std::sync::MutexGuard<'static, Vec<Pending>> {
    static P: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
    lock(&P)
}

fn owner(s: &Session) -> usize {
    Arc::as_ptr(&s.media) as usize
}

fn model_dir(s: &Session) -> Option<PathBuf> {
    s.media_cache_dir().map(|d| d.join("Models").join(model_folder()))
}

#[cfg(not(target_arch = "wasm32"))]
fn model_folder() -> &'static str {
    filmcraft_cut_to_music::vision::download::FOLDER
}

#[cfg(target_arch = "wasm32")]
fn model_folder() -> &'static str {
    "siglip-base-patch16-224"
}

fn auto_tag(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.autoTag";
    let ids = item_ids(CMD, p)?;
    let every = every_of(p)?;
    let wait = bool_p(p, "wait").unwrap_or(false) || cfg!(target_arch = "wasm32");
    let dir = disk_dir(s);
    let (mut warnings, mut work, mut usable): (Vec<String>, Vec<Work>, Vec<ItemId>) = (Vec::new(), Vec::new(), Vec::new());
    let mut hours = 0.0;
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
        usable.push(item);
        let identity = current_identity(s, item);
        let key = vkey(s, item, identity, every);
        if embeddings_of(s, item, every).is_some() {
            continue;
        }
        let duration_s = it.duration().seconds();
        hours += duration_s / 3600.0;
        let width = m.info.video.as_ref().map_or(1, |v| v.width).max(1);
        let disk = dir.as_deref().zip(identity).and_then(|(d, i)| disk_path(d, &i, &key));
        work.push(Work {
            item,
            name: it.name.clone(),
            duration_s,
            frames: (duration_s / every).ceil().max(1.0) as usize,
            every,
            scale_to: 448.0 / f64::from(width),
            key,
            disk,
        });
    }
    if usable.is_empty() {
        return Err(bad(CMD, format!("none of the items is a media item with video ({})", warnings.join("; "))));
    }
    let total: usize = work.iter().map(|w| w.frames).sum();
    if hours > MAX_HOURS || total > MAX_FRAMES || work.iter().any(|w| w.frames > MAX_FRAMES) {
        return Err(bad(
            CMD,
            format!(
                "too much to look at in one job ({total} frames, {hours:.1} hours; at most {MAX_FRAMES} frames and {MAX_HOURS} hours): pass fewer or shorter clips or a larger `everySeconds`"
            ),
        ));
    }
    if work.is_empty() {
        return finish(s, &usable, every, None, warnings, 0.0);
    }
    let mdir = model_dir(s).ok_or_else(|| bad(CMD, "there is no media cache folder to keep the image model in"))?;
    let id = s.next_job_id();
    let job = crate::Job::new(id, format!("Auto Tag ({} clip{})", work.len(), if work.len() == 1 { "" } else { "s" }), crate::JobKind::Other);
    job.progress.total.store(total as u64, Ordering::Relaxed);
    let provider = s.media.full_res_provider(s.project.clone(), s.services.clone()).own_sources();
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let vision_dir = dir.clone();
    let out_warnings: Arc<Mutex<Vec<String>>> = Arc::default();
    let out = out_warnings.clone();
    let run = move || {
        let t0 = web_time::Instant::now();
        let outcome = native::embed_all(&provider, &work, &mdir, vision_dir.as_deref(), &prog, &out);
        let secs = t0.elapsed().as_secs_f64();
        let r = match outcome {
            Ok(frames) => {
                *lock(&prog.status) = format!("Looked at {frames} frame(s) ({secs:.1}s)");
                Ok(filmcraft_export::Report {
                    path: String::new(),
                    frames,
                    seconds: secs,
                    bytes: 0,
                    render_fps: frames as f64 / secs.max(1e-6),
                    ..Default::default()
                })
            }
            Err(native::Stop::Cancelled) => {
                *lock(&prog.status) = "Stopped: nothing was changed".into();
                Err("stopped".to_string())
            }
            Err(native::Stop::Failed(e)) => Err(e),
        };
        *lock(&res) = Some(r);
        prog.finished.store(true, Ordering::Relaxed);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    if wait {
        let t0 = web_time::Instant::now();
        run();
        let secs = t0.elapsed().as_secs_f64();
        let failed = s.jobs.iter().find(|j| j.id == id).and_then(|j| lock(&j.result).clone());
        warnings.extend(lock(&out_warnings).iter().cloned());
        if let Some(Err(e)) = failed {
            return Err(EngineError::Other(e));
        }
        return finish(s, &usable, every, Some(id), warnings, secs);
    }
    crate::export_tools::spawn_job(s, id, "filmcraft-autotag", run)?;
    let progress = s.jobs.iter().find(|j| j.id == id).map(|j| j.progress.clone());
    if let Some(progress) = progress {
        let mut q = pending();
        q.push(Pending { owner: owner(s), progress, epoch: s.document_epoch, items: usable.clone(), every });
        while q.len() > MAX_PENDING {
            q.remove(0);
        }
    }
    Ok(json!({"job": id, "looking": usable.iter().map(|i| i.0).collect::<Vec<_>>(), "pending": true, "warnings": warnings}))
}

/// Turn the cached embeddings of `items` into tags and answer.
fn finish(s: &mut Session, items: &[ItemId], every: f64, job: Option<u64>, mut warnings: Vec<String>, seconds: f64) -> Result<Value> {
    let bank = match bank_cached(s) {
        Some(b) => b,
        None => native::ensure_bank(s).map_err(EngineError::Other)?,
    };
    let (mut out, mut frames) = (Vec::new(), 0usize);
    for &item in items {
        let Some(e) = embeddings_of(s, item, every) else {
            warnings.push(format!("{}: no frames were looked at", s.project.item(item).map_or_else(|| item.0.to_string(), |i| i.name.clone())));
            continue;
        };
        frames += e.times.len();
        let (n, counts, peaks) = tag_item(s, item, &e, &bank)?;
        let name = s.project.item(item).map(|i| i.name.clone()).unwrap_or_default();
        out.push(json!({"item": item.0, "name": name, "frames": e.times.len(), "moments": n, "tags": counts.iter().map(|(k, c)| json!({"tag": k, "moments": c})).collect::<Vec<_>>(), "bestFrames": peaks}));
    }
    let mut v = json!({"items": out, "frames": frames, "warnings": warnings});
    if seconds > 0.0 && frames > 0 {
        v["seconds"] = json!(seconds);
        v["secondsPerFrame"] = json!(seconds / frames as f64);
    }
    if let Some(j) = job {
        v["job"] = json!(j);
    }
    Ok(v)
}

/// Store the tags of the requests whose job has finished. Called by [`super::poll`].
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
        if p.progress.cancel.load(Ordering::Relaxed) {
            s.error_toast("clip.autoTag", "Auto Tag: stopped; nothing was changed");
        } else if p.epoch != s.document_epoch {
            s.error_toast("clip.autoTag", "Auto Tag: the project was replaced; nothing was changed");
        } else if let Err(e) = finish(s, &p.items, p.every, None, Vec::new(), 0.0) {
            s.error_toast("clip.autoTag", format!("Auto Tag: {e}"));
        } else {
            s.toast("Auto Tag: the footage is tagged");
        }
    }
}

fn search_visual(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.searchVisual";
    let ids = item_ids(CMD, p)?;
    let text = p.get("text").and_then(Value::as_str).map(str::trim).filter(|t| !t.is_empty()).ok_or_else(|| bad(CMD, "pass `text`: what to look for"))?;
    if text.chars().count() > MAX_TEXT {
        return Err(bad(CMD, format!("`text` is at most {MAX_TEXT} characters")));
    }
    let top = u64_p(p, "top").map_or(20, |t| (t as usize).clamp(1, MAX_TOP));
    let every = if f64_p(p, "everySeconds").is_some() { every_of(p)? } else { DEFAULT_EVERY_S };
    let (mut have, mut missing) = (Vec::new(), Vec::new());
    for id in ids {
        match embeddings_of(s, ItemId(id), every) {
            Some(e) => have.push((ItemId(id), e)),
            None => missing.push(id),
        }
    }
    if have.is_empty() {
        return Err(bad(CMD, "none of the items has been looked at yet: run clip.autoTag on them first"));
    }
    let model_dir = model_dir(s).ok_or_else(|| bad(CMD, "there is no media cache folder"))?;
    let mut hits: Vec<(f32, ItemId, f64)> = native::search(&model_dir, text, &have).map_err(|e| bad(CMD, e))?;
    hits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.0.cmp(&b.1.0)).then(a.2.total_cmp(&b.2)));
    hits.truncate(top);
    let results: Vec<Value> = hits
        .iter()
        .map(
            |(score, item, t)| json!({"item": item.0, "name": s.project.item(*item).map(|i| i.name.clone()).unwrap_or_default(), "seconds": t, "score": score}),
        )
        .collect();
    Ok(json!({"results": results, "missing": missing}))
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::sync::OnceLock;

    use filmcraft_cut_to_music::vision::{download, model};
    use filmcraft_media::FrameRequest;
    use filmcraft_render::SourceProvider;

    use super::{Arc, Bank, Embeddings, ItemId, Mutex, Ordering, Path, PathBuf, Session, TAGS, Tick, Work};
    use super::{bank_file, bank_slot, disk_dir, disk_write, lock, memory_put, model_dir, tags, times_of};

    pub(super) enum Stop {
        Cancelled,
        Failed(String),
    }

    fn model_slot() -> &'static Mutex<Option<(PathBuf, Arc<model::Siglip>)>> {
        static M: OnceLock<Mutex<Option<(PathBuf, Arc<model::Siglip>)>>> = OnceLock::new();
        M.get_or_init(Default::default)
    }

    /// The model from `dir` (loaded once per process), downloading the weights first when they are missing.
    fn loaded(dir: &Path, prog: Option<&filmcraft_export::Progress>) -> std::result::Result<Arc<model::Siglip>, Stop> {
        if let Some((d, m)) = lock(model_slot()).as_ref()
            && d == dir
        {
            return Ok(m.clone());
        }
        if !download::installed(dir) {
            let mb = download::total_bytes() >> 20;
            let mut cb = |done: u64, total: u64, file: &str| {
                if let Some(p) = prog {
                    *lock(&p.status) = format!("Downloading the image model ({mb} MB, once): {file} {}%", done * 100 / total.max(1));
                    return !p.cancel.load(Ordering::Relaxed);
                }
                true
            };
            download::download(dir, &mut cb).map_err(|e| match e {
                download::DownloadError::Cancelled => Stop::Cancelled,
                download::DownloadError::Failed(m) => Stop::Failed(format!("downloading the image model: {m}")),
            })?;
        }
        if let Some(p) = prog {
            *lock(&p.status) = "Loading the image model".into();
        }
        let m = Arc::new(model::Siglip::load(dir).map_err(|e| Stop::Failed(format!("loading the image model: {e}")))?);
        log::info!("cut-to-music: the image model runs on {}", if m.on_gpu() { "the GPU (CUDA)" } else { "the CPU" });
        *lock(model_slot()) = Some((dir.to_path_buf(), m.clone()));
        Ok(m)
    }

    fn make_bank(m: &model::Siglip) -> std::result::Result<Bank, String> {
        let flat: Vec<String> = TAGS.iter().flat_map(|t| t.prompts.iter().map(|p| (*p).to_string())).collect();
        let mut vectors = m.embed_texts(&flat)?.into_iter();
        let prompts = TAGS.iter().map(|t| t.prompts.iter().filter_map(|_| vectors.next()).collect()).collect();
        Ok(Bank { version: tags::PROMPT_VERSION, scale: m.scale, bias: m.bias, prompts })
    }

    fn ensure(dir: &Path, vision: Option<&Path>, prog: Option<&filmcraft_export::Progress>) -> std::result::Result<Arc<Bank>, Stop> {
        if let Some(b) = lock(bank_slot()).clone() {
            return Ok(b);
        }
        let m = loaded(dir, prog)?;
        let bank = make_bank(&m).map_err(|e| Stop::Failed(format!("the prompts: {e}")))?;
        if !bank.sound() {
            return Err(Stop::Failed("the prompts could not be embedded".into()));
        }
        if let Some(cache) = vision
            && let Ok(bytes) = serde_json::to_vec(&bank)
        {
            let file = bank_file(cache);
            // a cache that cannot be written only costs the next session a few seconds
            let _ = file.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&file, bytes));
        }
        let b = Arc::new(bank);
        *lock(bank_slot()) = Some(b.clone());
        Ok(b)
    }

    /// The prompt bank for `finish` when no job made it (the model loads on the calling thread).
    pub(super) fn ensure_bank(s: &Session) -> std::result::Result<Arc<Bank>, String> {
        let dir = model_dir(s).ok_or("there is no media cache folder to keep the image model in")?;
        ensure(&dir, disk_dir(s).as_deref(), None).map_err(|e| match e {
            Stop::Cancelled => "stopped".to_string(),
            Stop::Failed(m) => m,
        })
    }

    pub(super) fn embed_all(
        provider: &impl SourceProvider,
        work: &[Work],
        mdir: &Path,
        vision: Option<&Path>,
        prog: &filmcraft_export::Progress,
        warnings: &Mutex<Vec<String>>,
    ) -> std::result::Result<u64, Stop> {
        let m = loaded(mdir, Some(prog))?;
        *lock(&prog.status) = "Preparing the prompts".into();
        ensure(mdir, vision, Some(prog))?;
        let (mut done, mut looked) = (0u64, 0u64);
        for w in work {
            let Some(src) = provider.source(w.item).filter(|s| !s.is_offline_slate()) else {
                let why = format!("{}: the media is not available", w.name);
                lock(warnings).push(why.clone());
                lock(&prog.warnings).push(why);
                done += w.frames as u64;
                prog.done.store(done, Ordering::Relaxed);
                continue;
            };
            let times = times_of(w);
            let mut vectors: Vec<f32> = Vec::with_capacity(times.len() * 768);
            let mut kept_times: Vec<f64> = Vec::with_capacity(times.len());
            let mut dim = 0usize;
            for chunk in times.chunks(model::BATCH) {
                let mut pics: Vec<Vec<u8>> = Vec::with_capacity(chunk.len());
                let mut ok_times: Vec<f64> = Vec::with_capacity(chunk.len());
                for &t in chunk {
                    if prog.cancel.load(Ordering::Relaxed) {
                        return Err(Stop::Cancelled);
                    }
                    // a frame that cannot be decoded is skipped; the moments simply have no frame there
                    let frame = src.video_frame(FrameRequest { time: Tick::from_seconds_f64(t), scale: w.scale_to.min(1.0) as f32 });
                    if let Some(pic) = frame.ok().and_then(|f| model::to_input(&f.to_rgba8(), f.width as usize, f.height as usize)) {
                        pics.push(pic);
                        ok_times.push(t);
                    }
                }
                *lock(&prog.status) = format!("{}: {:.0}s of {:.0}s", w.name, chunk.last().copied().unwrap_or(0.0), w.duration_s);
                let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
                let embedded = m.embed_images(&refs).map_err(|e| Stop::Failed(format!("{}: {e}", w.name)))?;
                for (t, v) in ok_times.into_iter().zip(embedded) {
                    dim = v.len();
                    vectors.extend(v);
                    kept_times.push(t);
                }
                done += chunk.len() as u64;
                looked += chunk.len() as u64;
                prog.done.store(done, Ordering::Relaxed);
            }
            let e = Embeddings { dim, times: kept_times, vectors, duration_s: w.duration_s };
            if !e.sound() || e.times.is_empty() {
                let why = format!("{}: no frame could be looked at", w.name);
                lock(warnings).push(why.clone());
                lock(&prog.warnings).push(why);
                continue;
            }
            if let Some(path) = &w.disk {
                // a cache that cannot be written only costs the next look
                let _ = disk_write(path, &e);
            }
            memory_put(w.key, Arc::new(e));
        }
        Ok(looked)
    }

    pub(super) fn search(dir: &Path, text: &str, have: &[(ItemId, Arc<Embeddings>)]) -> std::result::Result<Vec<(f32, ItemId, f64)>, String> {
        if !download::installed(dir) {
            return Err("the image model is not downloaded yet: run clip.autoTag once".into());
        }
        let m = loaded(dir, None).map_err(|e| match e {
            Stop::Cancelled => "stopped".to_string(),
            Stop::Failed(m) => m,
        })?;
        let q = m.embed_texts(&[text.to_string()])?.into_iter().next().ok_or("the text could not be embedded")?;
        let mut hits = Vec::new();
        for (item, e) in have {
            if e.dim != q.len() {
                continue;
            }
            for (t, v) in e.times.iter().zip(e.vectors.chunks_exact(e.dim)) {
                hits.push((tags::probability(v, &q, m.scale, m.bias), *item, *t));
            }
        }
        Ok(hits)
    }
}

#[cfg(target_arch = "wasm32")]
mod native {
    use super::{Arc, Bank, Embeddings, ItemId, Mutex, Path, Session, Work};

    pub(super) enum Stop {
        Cancelled,
        Failed(String),
    }

    const WEB: &str = "looking at the footage is not available in the web build";

    pub(super) fn ensure_bank(_: &Session) -> std::result::Result<Arc<Bank>, String> {
        Err(WEB.into())
    }

    pub(super) fn embed_all(
        _: &impl filmcraft_render::SourceProvider,
        _: &[Work],
        _: &Path,
        _: Option<&Path>,
        _: &filmcraft_export::Progress,
        _: &Mutex<Vec<String>>,
    ) -> std::result::Result<u64, Stop> {
        Err(Stop::Failed(WEB.into()))
    }

    pub(super) fn search(_: &Path, _: &str, _: &[(ItemId, Arc<Embeddings>)]) -> std::result::Result<Vec<(f32, ItemId, f64)>, String> {
        Err(WEB.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_seconds_is_bounded() {
        assert_eq!(every_of(&json!({})).unwrap(), DEFAULT_EVERY_S);
        assert!(every_of(&json!({"everySeconds": 0.0})).is_err());
        assert!(every_of(&json!({"everySeconds": 1e9})).is_err());
        assert!(every_of(&json!({"everySeconds": "x"})).is_err());
        assert_eq!(every_of(&json!({"everySeconds": 0.25})).unwrap(), 0.25);
    }
}
