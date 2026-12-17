//! Sequence â–¸ Cut Highlights to Musicâ€¦ (local feature; see `plan/cut-to-music/UPDATE.md`).
//! Commands, the highlight job and applying the edit; the maths is in `filmcraft_cut_to_music`.
//!
//! `clip.beatAnalysis {item}` (query) returns the beats, bars and energy sections of a song:
//! `{bpm, tempoCandidates, beats, downbeats, sections: [{start, end, level, energyDb}], drop, warnings}`, positions in
//! ticks of the media item. The analysis always runs on the whole item at 22.05 kHz and is cached.

use std::sync::{Arc, Mutex, OnceLock};

use filmcraft_cut_to_music::beats::{MusicAnalysis, analyze_music};
use filmcraft_project::ItemId;
use filmcraft_time::Tick;
use serde_json::{Value, json};

mod autotag;
mod build;
mod cache;
pub(crate) mod highlights;
mod insert;
mod oneclick;
mod reframe;
mod reviews;
mod snap;

use crate::commands::{CommandSpec, bad, u64_p};
use crate::{EngineError, Result, Session};

/// Rate the songs are analysed at.
const ANALYSIS_RATE: u32 = 22_050;
/// Longest song analysed (seconds).
const MAX_SECONDS: i64 = filmcraft_audio_dsp::remix::MAX_ANALYSIS_SECONDS as i64;

type Key = (u64, i64, u32);

fn cache() -> &'static Mutex<Vec<(Key, Arc<MusicAnalysis>)>> {
    static C: OnceLock<Mutex<Vec<(Key, Arc<MusicAnalysis>)>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

pub(crate) fn commands() -> Vec<CommandSpec> {
    let mut v = vec![CommandSpec {
        id: "clip.beatAnalysis",
        label: "Beat Analysis",
        menu: &[],
        shortcut: None,
        params: r#"{"item":id}"#,
        enabled: crate::commands::always,
        run: beat_analysis,
        journal: false,
        named: crate::commands::NamedKeys::NONE,
    }];
    v.extend(highlights::commands());
    v.extend(reviews::commands());
    v.extend(autotag::commands());
    v.extend(build::commands());
    v.extend(oneclick::commands());
    v.extend(snap::commands());
    v.extend(insert::commands());
    v.extend(reframe::commands());
    v
}

/// Beats, bars and sections of the audio of project item `item` (cached).
pub(crate) fn music_analysis(s: &Session, item: ItemId) -> Result<Arc<MusicAnalysis>> {
    const CMD: &str = "clip.beatAnalysis";
    let it = s.project.item(item).ok_or_else(|| bad(CMD, "no such item"))?;
    if !it.has_audio() {
        return Err(bad(CMD, "the item has no audio"));
    }
    let sr = i64::from(ANALYSIS_RATE);
    let dur = it.duration();
    if dur > Tick::from_units(MAX_SECONDS, 1) {
        return Err(bad(CMD, format!("the audio is longer than {} minutes; beat analysis works on songs up to 10 minutes", MAX_SECONDS / 60)));
    }
    let len = dur.to_units_floor(sr);
    if len <= 0 {
        return Err(bad(CMD, "the item has no audio to analyse"));
    }
    let key = (item.0, len, ANALYSIS_RATE);
    if let Some((_, a)) = cache().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == key) {
        return Ok(a.clone());
    }
    let provider = s.media.provider(s.project.clone(), s.services.clone());
    let src = filmcraft_render::SourceProvider::source(&provider, item).ok_or_else(|| EngineError::Other("the item's media is offline".into()))?;
    let buf = src.audio(0, len as usize, ANALYSIS_RATE).map_err(|e| EngineError::Other(format!("reading the item's audio: {e}")))?;
    let refs: Vec<&[f32]> = buf.channels.iter().map(Vec::as_slice).collect();
    let a = Arc::new(analyze_music(&refs, ANALYSIS_RATE).map_err(|e| EngineError::Other(format!("cannot analyse the music: {e}")))?);
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    c.push((key, a.clone()));
    if c.len() > 8 {
        c.remove(0);
    }
    Ok(a)
}

fn ticks(samples: i64) -> i64 {
    Tick::from_units(samples, i64::from(ANALYSIS_RATE)).0
}

fn beat_analysis(s: &mut Session, p: &Value) -> Result<Value> {
    let id = u64_p(p, "item").ok_or_else(|| bad("clip.beatAnalysis", "pass `item`"))?;
    let item = ItemId(id);
    let a = music_analysis(s, item)?;
    let end = s.project.item(item).map_or(0, |i| i.duration().0);
    let at = |beat: usize| a.beats.get(beat).map_or(end, |&b| ticks(b));
    let sections: Vec<Value> = a
        .sections
        .iter()
        .map(|sec| {
            let stop = if sec.end_beat >= a.beats.len() { end } else { at(sec.end_beat) };
            json!({"start": at(sec.start_beat), "end": stop, "level": sec.level.as_str(), "energyDb": sec.energy_db})
        })
        .collect();
    Ok(json!({
        "bpm": a.bpm,
        "tempoCandidates": a.tempo_candidates,
        "beats": a.beats.iter().map(|&b| ticks(b)).collect::<Vec<_>>(),
        "downbeats": a.downbeats.iter().map(|&d| at(d)).collect::<Vec<_>>(),
        "sections": sections,
        "drop": a.drop.map(at),
        "warnings": a.warnings,
    }))
}

/// Apply the Cut Highlights to Music requests whose highlight jobs have finished. Called once per UI frame next to `scene_detect::poll`.
pub fn poll(s: &mut Session) {
    build::poll(s);
    autotag::poll(s);
    oneclick::poll(s);
    reframe::poll(s);
}

#[cfg(test)]
mod tests;
