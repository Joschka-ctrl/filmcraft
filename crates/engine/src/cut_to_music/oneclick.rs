//! `sequence.cutHighlightsToMusicFrom`: the one-step Cut Highlights to Music of the dialog.
//!
//! `{"folders":[str]?,"items":[id]?,"music":str(path)|id,"name":str?,"slowMotion":0..3=0,"duck":bool=false,
//! "tag":bool=true,"wait":bool=false}`
//!
//! Imports the MP4, MOV, MXF and MKV files of the folders and the song when the project lacks them (by file name),
//! tags the clips (`clip.autoTag`) and cuts them with `sequence.cutHighlightsToMusic` (`reviews: false`). The new
//! sequence joins the open project; nothing is saved. Without `items` and `folders` every clip of the project is used.
//! Without `wait` and with clips to tag the reply is `{job, pending: true}` and [`poll`] makes the cut when the
//! tagging has finished; `sequence.cutHighlightsToMusicFrom.status` (query) says how it went:
//! `{state: idle|working|done|failed, job?, result?: {sequence, clips, length, warnings}, error?}`.
//! Reply when done: `{sequence, clips, length, warnings}`. `tag: false` skips the tagging.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use filmcraft_export::Progress;
use filmcraft_project::ItemId;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, bad, bool_p, str_p};
use crate::{Result, Session};

const CMD: &str = "sequence.cutHighlightsToMusicFrom";
const STATUS_CMD: &str = "sequence.cutHighlightsToMusicFrom.status";
const EXTENSIONS: [&str; 4] = ["mp4", "mov", "mxf", "mkv"];
const MAX_FOLDERS: usize = 64;
const MAX_FILES: usize = 4_000;

pub(super) fn commands() -> Vec<CommandSpec> {
    let spec = |id, label, menu, params, run: fn(&mut Session, &Value) -> Result<Value>, journal| CommandSpec {
        id,
        label,
        menu,
        shortcut: None,
        params,
        enabled: crate::commands::always,
        run,
        journal,
        named: crate::commands::NamedKeys::NONE,
    };
    vec![
        spec(
            CMD,
            "Cut Highlights to Music\u{2026}",
            &[],
            r#"{"folders":[str]?,"items":[id]?,"music":str|id,"name":str?,"slowMotion":0..3=0,"duck":bool=false,"tag":bool=true,"wait":bool=false}"#,
            run,
            true,
        ),
        spec(STATUS_CMD, "Cut Highlights to Music Status", &[], "{}", status, false),
    ]
}

#[derive(Clone)]
struct Req {
    items: Vec<u64>,
    music: ItemId,
    name: Option<String>,
    slow_motion: u64,
    duck: bool,
    tag: bool,
}

struct Pending {
    owner: usize,
    progress: Arc<Progress>,
    epoch: u64,
    req: Req,
}

#[derive(Clone)]
enum State {
    Working(u64),
    Done(Value),
    Failed(String),
}

fn pending() -> std::sync::MutexGuard<'static, Vec<Pending>> {
    static P: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
    P.lock().unwrap_or_else(|e| e.into_inner())
}

fn states() -> std::sync::MutexGuard<'static, Vec<(usize, State)>> {
    static S: Mutex<Vec<(usize, State)>> = Mutex::new(Vec::new());
    S.lock().unwrap_or_else(|e| e.into_inner())
}

fn owner(s: &Session) -> usize {
    Arc::as_ptr(&s.media) as usize
}

fn set_state(me: usize, st: State) {
    let mut v = states();
    v.retain(|(o, _)| *o != me);
    v.push((me, st));
}

fn name_of(path: &str) -> String {
    std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn has_name(s: &Session, name: &str) -> bool {
    s.project.items.values().any(|i| i.as_media().is_some() && i.name == name)
}

/// The video files of a folder, by name.
fn videos_in(dir: &str) -> Result<Vec<String>> {
    let rd = std::fs::read_dir(dir).map_err(|e| bad(CMD, format!("cannot read the folder {dir}: {e}")))?;
    let mut files: Vec<String> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| EXTENSIONS.iter().any(|e| x.eq_ignore_ascii_case(e))))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    files.sort();
    Ok(files)
}

fn run(s: &mut Session, p: &Value) -> Result<Value> {
    // 1. check everything before the project is touched
    let folders: Vec<String> = match p.get("folders") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => v
            .as_array()
            .filter(|a| a.len() <= MAX_FOLDERS)
            .and_then(|a| a.iter().map(|x| x.as_str().map(str::to_string)).collect())
            .ok_or_else(|| bad(CMD, format!("`folders` is a list of at most {MAX_FOLDERS} folder paths")))?,
    };
    let mut files: Vec<String> = Vec::new();
    for f in &folders {
        if !std::path::Path::new(f).is_dir() {
            return Err(bad(CMD, format!("folder not found: {f}")));
        }
        files.extend(videos_in(f)?);
        if files.len() > MAX_FILES {
            return Err(bad(CMD, format!("more than {MAX_FILES} video files")));
        }
    }
    if !folders.is_empty() && files.is_empty() {
        return Err(bad(CMD, "no MP4, MOV, MXF or MKV files in the folders"));
    }
    let given: Vec<u64> = match p.get("items") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => v.as_array().and_then(|a| a.iter().map(Value::as_u64).collect()).ok_or_else(|| bad(CMD, "`items` is a list of item ids"))?,
    };
    for id in &given {
        if !s.project.item(ItemId(*id)).is_some_and(|i| i.has_video()) {
            return Err(bad(CMD, format!("item {id} is not a clip with pictures")));
        }
    }
    let music_path = match p.get("music") {
        Some(Value::String(path)) if !path.trim().is_empty() => {
            if !std::path::Path::new(path).is_file() {
                return Err(bad(CMD, format!("song not found: {path}")));
            }
            Some(path.clone())
        }
        _ => None,
    };
    let music_id = p.get("music").and_then(Value::as_u64).map(ItemId);
    if music_path.is_none() && music_id.is_none() {
        return Err(bad(CMD, "pass `music`: a song file or the id of an audio item"));
    }
    if let Some(id) = music_id
        && !s.project.item(id).is_some_and(|i| i.has_audio())
    {
        return Err(bad(CMD, format!("item {} has no audio", id.0)));
    }
    let slow_motion = match p.get("slowMotion") {
        None | Some(Value::Null) => 0,
        Some(v) => v.as_u64().filter(|n| *n <= 3).ok_or_else(|| bad(CMD, "`slowMotion` must be a whole number from 0 to 3"))?,
    };
    let wait = bool_p(p, "wait").unwrap_or(false) || cfg!(target_arch = "wasm32");

    // 2. import what the project lacks
    let mut warnings: Vec<String> = Vec::new();
    let missing: Vec<&String> = files.iter().filter(|f| !has_name(s, &name_of(f))).collect();
    if !missing.is_empty() {
        let r = s.execute("file.import", json!({"paths": missing}))?;
        for e in r["errors"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            warnings.push(e.to_string());
        }
    }
    let music = match (music_id, &music_path) {
        (Some(id), _) => id,
        (None, Some(path)) => {
            let name = name_of(path);
            if !has_name(s, &name) {
                s.execute("file.import", json!({"paths": [path]}))?;
            }
            s.project
                .items
                .iter()
                .find(|(_, i)| i.as_media().is_some() && i.has_audio() && i.name == name)
                .map(|(id, _)| *id)
                .ok_or_else(|| bad(CMD, format!("the song {name} could not be imported")))?
        }
        (None, None) => return Err(bad(CMD, "pass `music`")),
    };

    // 3. the clips to cut
    let wanted: Vec<String> = files.iter().map(|f| name_of(f)).collect();
    let mut items: Vec<u64> = if !given.is_empty() {
        given
    } else {
        s.project
            .items
            .iter()
            .filter(|(_, i)| i.as_media().is_some() && i.has_video() && (wanted.is_empty() || wanted.contains(&i.name)))
            .map(|(id, _)| id.0)
            .collect()
    };
    items.retain(|i| *i != music.0);
    items.dedup();
    if items.is_empty() {
        return Err(bad(CMD, "no video clips to cut"));
    }
    let req = Req {
        items,
        music,
        name: str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).map(str::to_string),
        slow_motion,
        duck: bool_p(p, "duck").unwrap_or(false),
        tag: bool_p(p, "tag").unwrap_or(true),
    };
    let me = owner(s);
    states().retain(|(o, _)| *o != me);

    // 4. tag, then cut
    if req.tag {
        let r = s.execute("clip.autoTag", json!({"items": req.items, "everySeconds": 0.5, "wait": wait}))?;
        if !wait
            && r["pending"] == true
            && let Some((job, progress)) = r["job"].as_u64().and_then(|id| s.jobs.iter().find(|j| j.id == id).map(|j| (id, j.progress.clone())))
        {
            let mut q = pending();
            q.retain(|x| x.owner != me);
            q.push(Pending { owner: me, progress, epoch: s.document_epoch, req });
            set_state(me, State::Working(job));
            return Ok(json!({"job": job, "pending": true, "warnings": warnings}));
        }
    }
    let out = cut(s, &req, warnings)?;
    set_state(me, State::Done(out.clone()));
    Ok(out)
}

fn cut(s: &mut Session, req: &Req, mut warnings: Vec<String>) -> Result<Value> {
    let mut p = json!({"items": req.items, "music": req.music.0, "slowMotion": req.slow_motion, "duck": req.duck, "reviews": false, "wait": true});
    if let Some(n) = &req.name {
        p["name"] = json!(n);
    }
    let r = s.execute("sequence.cutHighlightsToMusic", p)?;
    warnings.extend(r["warnings"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string));
    Ok(json!({"sequence": r["sequence"], "clips": r["clips"], "length": r["length"], "warnings": warnings}))
}

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    let me = owner(s);
    let st = states().iter().find(|(o, _)| *o == me).map(|(_, st)| st.clone());
    Ok(match st {
        None => json!({"state": "idle"}),
        Some(State::Working(job)) => json!({"state": "working", "job": job}),
        Some(State::Done(r)) => json!({"state": "done", "result": r}),
        Some(State::Failed(e)) => json!({"state": "failed", "error": e}),
    })
}

/// Make the cuts whose tagging has finished. Called by [`super::poll`] after the tags are stored.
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
        let failed = if p.progress.cancel.load(Ordering::Relaxed) {
            Some("the tagging was stopped; nothing was changed".to_string())
        } else if p.epoch != s.document_epoch {
            Some("the project was replaced; nothing was changed".to_string())
        } else {
            // the embeddings are cached by now: this stores the tags if the tagging's own poll has not yet
            s.execute("clip.autoTag", json!({"items": p.req.items, "everySeconds": 0.5, "wait": true}))
                .and_then(|_| cut(s, &p.req, Vec::new()))
                .map(|out| set_state(me, State::Done(out)))
                .err()
                .map(|e| e.to_string())
        };
        match failed {
            Some(e) => {
                s.error_toast(CMD, format!("Cut Highlights to Music: {e}"));
                set_state(me, State::Failed(e));
            }
            None => s.toast("Cut Highlights to Music: the edit is ready"),
        }
    }
}
