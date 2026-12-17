//! `sequence.snapCutsToBeat {sequence?: id, music: id|path, name?: str}`: a copy of a sequence in which every
//! cut of what the video tracks show (the highest enabled clip wins, speed is kept) lies on a beat of a song (local feature; the maths is in `filmcraft_cut_to_music::snap`).
//!
//! The user's own timeline is the guide: clip order and content stay, a clip gets at most one beat longer or
//! shorter, later clips move up. No cut lies inside a flight (jump moments from `clip.autoTag` or the user's
//! markers); the landing of a jump inside a clip is put on a beat where possible. The new sequence
//! `"<old name> - on the beat"` holds the song on A1 from its first beat, the clips on V1 and their sound on A2
//! (-12 dB, short crossfades). The original is not touched. Returns `{sequence, clips, length, warnings}`.

use filmcraft_cut_to_music::snap::{SnapClip, snap_cuts};
use filmcraft_project::{ItemId, SequenceSettings, TrackId};
use filmcraft_time::{Tick, TimeRange};
use serde_json::{Value, json};

use super::reviews;
use super::{ANALYSIS_RATE, music_analysis};
use crate::commands::{CommandSpec, ItemPlacement, bad, place_item, str_p, u64_p};
use crate::{EngineError, Result, Session};

const CMD: &str = "sequence.snapCutsToBeat";
const LABEL: &str = "Snap Cuts to the Beat";
const CLIP_SOUND_DB: f64 = -12.0;
const CROSSFADE_FRAMES: i64 = 3;

pub(super) fn commands() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Snap Cuts to the Beat…",
        menu: &["Sequence"],
        shortcut: None,
        params: r#"{"sequence":id?,"music":id|str?,"name":str?}"#,
        enabled: crate::commands::always,
        run: snap,
        journal: true,
        named: crate::commands::NamedKeys::NONE,
    }]
}

fn name_of(path: &str) -> String {
    std::path::Path::new(path).file_name().map_or_else(|| path.to_string(), |n| n.to_string_lossy().to_string())
}

fn snap(s: &mut Session, p: &Value) -> Result<Value> {
    // the sequence and its V1 clips, in order
    let seq_id = match p.get("sequence") {
        None | Some(Value::Null) => s.state.active_sequence.ok_or_else(|| bad(CMD, "no sequence is open; pass `sequence`"))?,
        Some(_) => ItemId(u64_p(p, "sequence").ok_or_else(|| bad(CMD, "`sequence` must be an item id"))?),
    };
    let old = s.project.sequence(seq_id).ok_or_else(|| bad(CMD, "no such sequence"))?;
    let old_name = s.project.item(seq_id).map_or_else(|| "Sequence".to_string(), |i| i.name.clone());
    let settings: SequenceSettings = old.settings.clone();
    let mut warnings: Vec<String> = Vec::new();
    let segs = visible_segments(s, old, &mut warnings);
    if segs.is_empty() {
        return Err(bad(CMD, "the video tracks of the sequence show no footage"));
    }
    let music = match p.get("music").filter(|v| !v.is_null() && v.as_str().is_none_or(|t| !t.trim().is_empty())) {
        Some(v) => {
            let id = resolve_music(s, Some(v))?;
            whole_song(s, id)
        }
        None => match s.project.sequence(seq_id) {
            Some(q) => a1_music(s, q),
            None => Vec::new(),
        },
    };
    if music.is_empty() {
        return Err(bad(CMD, "there is no song: pass `music` or put one on A1"));
    }
    let name = str_p(p, "name")
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map_or_else(|| free_name(s, &format!("{} - on the beat", base_name(&old_name))), str::to_string);
    let (seq, clips, length) = s.edit_group(LABEL, |s| snap_build(s, &segs, settings, &music, &name, &mut warnings))?;
    super::reframe::follow_later(s, seq, &mut warnings);
    Ok(json!({
        "sequence": seq.0,
        "clips": clips,
        "length": length.0,
        "warnings": warnings,
    }))
}

/// The song (imported when it is a file the project lacks).
pub(super) fn resolve_music(s: &mut Session, music: Option<&Value>) -> Result<ItemId> {
    Ok(match music {
        Some(Value::String(path)) if !path.trim().is_empty() => {
            if !std::path::Path::new(path).is_file() {
                return Err(bad(CMD, format!("song not found: {path}")));
            }
            let name = name_of(path);
            let find = |s: &Session| s.project.items.iter().find(|(_, i)| i.as_media().is_some() && i.has_audio() && i.name == name).map(|(id, _)| *id);
            match find(s) {
                Some(id) => id,
                None => {
                    s.execute("file.import", json!({"paths": [path]}))?;
                    find(s).ok_or_else(|| bad(CMD, format!("the song {name} could not be imported")))?
                }
            }
        }
        Some(v) => {
            let id = ItemId(v.as_u64().ok_or_else(|| bad(CMD, "`music` is an item id or a file path"))?);
            if !s.project.item(id).is_some_and(|i| i.has_audio()) {
                return Err(bad(CMD, format!("item {} has no audio", id.0)));
            }
            id
        }
        None => return Err(bad(CMD, "pass `music`: the id of a song or a file path")),
    })
}

/// Plan the cuts of `segs` on the beats of `music` and build the sequence `name` (song on A1, clips on V1, their
/// sound on A2). Call it inside an edit group. Returns the sequence, the clip count and the length.
pub(super) fn snap_build(
    s: &mut Session,
    segs: &[Segment],
    settings: SequenceSettings,
    music: &[Piece],
    name: &str,
    warnings: &mut Vec<String>,
) -> Result<(ItemId, usize, Tick)> {
    let rate = settings.frame_rate;
    let guide: Vec<(ItemId, Tick, Tick)> = segs.iter().map(|g| (g.item, g.src_in, g.src_in + g.dur)).collect();

    // beats along the music as it lies (song after song); only if it ends before the clips do, it plays again
    let arrangement = music.iter().map(|m| m.at + m.dur).max().unwrap_or(Tick::ZERO);
    let mut one_pass: Vec<Tick> = Vec::new();
    let mut first = None;
    for m in music {
        let analysis = music_analysis(s, m.item)?;
        let per_second = i64::from(ANALYSIS_RATE);
        one_pass.extend(
            analysis.beats.iter().map(|&b| Tick::from_units(b, per_second)).filter(|&b| b >= m.src_in && b < m.src_in + m.dur).map(|b| m.at + (b - m.src_in)),
        );
        first.get_or_insert(analysis);
    }
    one_pass.sort();
    let analysis = first.ok_or_else(|| bad(CMD, "there is no song"))?;
    let mut beats = one_pass.clone();
    let beat0 = beats.first().copied().ok_or_else(|| bad(CMD, "no beats were found in the song"))?;
    let max_shift = match beats.last() {
        Some(&last) if beats.len() > 1 => Tick((last - beat0).0 / (beats.len() as i64 - 1)),
        _ => Tick::ZERO,
    };
    let need = beat0 + segs.iter().fold(Tick::ZERO, |t, g| t + g.dur) + max_shift + max_shift;
    let mut passes: i64 = 1;
    while arrangement > Tick::ZERO && beats.last().is_some_and(|&l| l < need) && passes < 64 {
        let shift = Tick(arrangement.0 * passes);
        beats.extend(one_pass.iter().map(|&b| b + shift));
        passes += 1;
    }
    if analysis.tempo_candidates.len() > 1 {
        warnings
            .push(format!("the song may be {:.0} BPM instead of {:.0}: the cuts follow {:.0} BPM", analysis.tempo_candidates[1], analysis.bpm, analysis.bpm));
    }

    // flights and the landing of a jump inside each clip
    let mut items: Vec<ItemId> = guide.iter().map(|g| g.0).collect();
    items.sort_by_key(|i| i.0);
    items.dedup();
    let flights = reviews::flight_spans(s, &items, &Vec::new(), true);
    let clips: Vec<SnapClip> = guide
        .iter()
        .zip(segs)
        .map(|(&(item, a, b), g)| {
            let speed = g.speed;
            let moments = reviews::combined(s, item, true).0;
            let key = moments
                .iter()
                .filter(|(m, _)| matches!(m.kind.as_str(), "jump" | "crash"))
                .map(|(m, _)| Tick::from_seconds_f64(m.key_s))
                .find(|&k| a < k && k < a + Tick(((b - a).0 as f64 * speed).round() as i64))
                .map(|k| a + Tick(((k - a).0 as f64 / speed).round() as i64));
            SnapClip { media: item.0, src_in: a, src_out: b, media_duration: s.project.item(item).map_or(Tick::ZERO, |i| i.duration()), key }
        })
        .collect();
    let planned = snap_cuts(&beats, &clips, &flights, max_shift, rate).map_err(|e| bad(CMD, e.to_string()))?;
    warnings.extend(planned.warnings.iter().cloned());
    let song_in = rate.snap(beat0);

    let (seq, v1, a1, a2) = open_sequence(s, name, settings)?;
    // the music on A1 from its first beat; again from its start while the clips go on
    let mut repeats = 0i64;
    // a restart for the last moment or two would only be a blip: the end then runs on without music
    const MIN_REPEAT: Tick = Tick(2 * 254_016_000_000);
    'pass: for k in 0..passes {
        let shift = Tick(arrangement.0 * k);
        if k > 0 && song_in + planned.length - shift < MIN_REPEAT {
            break;
        }
        for m in music {
            let (from, to) = ((shift + m.at).max(song_in), shift + m.at + m.dur);
            if from >= song_in + planned.length {
                break 'pass;
            }
            let to = to.min(song_in + planned.length);
            if to <= from {
                continue;
            }
            place_item(
                s,
                ItemPlacement {
                    item: m.item,
                    range: TimeRange::new(m.src_in + (from - shift - m.at), to - from),
                    at: from - song_in,
                    vdest: None,
                    adest: Some(a1),
                    insert: false,
                    label: LABEL,
                    audio_split: None,
                },
            )?;
            repeats = repeats.max(k + 1);
        }
    }
    if repeats > 1 {
        warnings.push(format!("the clips are longer than the music: it plays {repeats} times"));
    }
    let placed: Vec<Placed> =
        planned.clips.iter().zip(segs).map(|(c, g)| Placed { media: ItemId(c.media), src_in: c.src_in, at: c.at, dur: c.dur, speed: g.speed }).collect();
    lay_clips(s, seq, v1, a2, &placed, warnings)?;
    beat_markers(s, seq, &beats, song_in, planned.length)?;
    Ok((seq, planned.clips.len(), planned.length))
}

/// A new, open sequence with V1, A1 and A2: `(sequence, V1, A1, A2)`. Call it inside an edit group.
pub(super) fn open_sequence(s: &mut Session, name: &str, settings: SequenceSettings) -> Result<(ItemId, TrackId, TrackId, TrackId)> {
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
    let q = s.project.sequence(seq).ok_or(EngineError::NoSequence)?;
    match (q.video_tracks.first().map(|t| t.id), q.audio_tracks.first().map(|t| t.id), q.audio_tracks.get(1).map(|t| t.id)) {
        (Some(v), Some(a), Some(b)) => Ok((seq, v, a, b)),
        _ => Err(EngineError::Other("the new sequence has no tracks".into())),
    }
}

/// A clip to lay on V1: footage of `media` from `src_in`, `dur` long on the timeline from `at`, at `speed`.
pub(super) struct Placed {
    pub media: ItemId,
    pub src_in: Tick,
    pub at: Tick,
    pub dur: Tick,
    pub speed: f64,
}

/// Lay the clips on V1 with their sound on A2 (-12 dB, short crossfades); speed is kept. Inside an edit group.
pub(super) fn lay_clips(s: &mut Session, seq: ItemId, v1: TrackId, a2: TrackId, clips: &[Placed], warnings: &mut Vec<String>) -> Result<()> {
    for c in clips {
        let media_len = s.project.item(c.media).map_or(Tick::ZERO, |i| i.duration());
        let want = Tick((c.dur.0 as f64 * c.speed).round() as i64);
        let footage = want.min(media_len - c.src_in).max(Tick(1));
        place_item(
            s,
            ItemPlacement {
                item: c.media,
                range: TimeRange::new(c.src_in, footage),
                at: c.at,
                vdest: Some(v1),
                adest: Some(a2),
                insert: false,
                label: LABEL,
                audio_split: None,
            },
        )?;
        let percent = footage.0 as f64 / c.dur.0.max(1) as f64 * 100.0;
        if (percent - 100.0).abs() > 0.01 {
            let clip = s.project.sequence(seq).and_then(|q| q.track(v1)).and_then(|t| t.items.iter().find(|i| i.start == c.at).map(|i| i.id.0));
            let done = match clip {
                Some(clip) => s.execute("clip.speedDuration", json!({"clips": [clip], "speed": percent, "ripple": false})).map(|_| ()),
                None => Err(EngineError::Other("the placed clip was not found".into())),
            };
            if let Err(e) = done {
                warnings.push(format!("the speed of a clip at {:.2} s could not be kept: {e}", c.at.seconds()));
            }
        }
    }
    let mut sound: Vec<(u64, Tick)> =
        s.project.sequence(seq).and_then(|q| q.track(a2)).map(|t| t.items.iter().map(|i| (i.id.0, i.start)).collect()).unwrap_or_default();
    sound.sort_by_key(|x| x.1);
    for &(clip, _) in &sound {
        s.execute("effects.setParam", json!({"clip": clip, "effect": "volume", "param": "level", "value": CLIP_SOUND_DB}))?;
    }
    if sound.len() > 1 {
        let mut refused: Vec<String> = Vec::new();
        for &(clip, _) in &sound[..sound.len() - 1] {
            if let Err(e) = s.execute("sequence.applyAudioTransition", json!({"clip": clip, "edge": "out", "frames": CROSSFADE_FRAMES})) {
                refused.push(e.to_string());
            }
        }
        if let Some(first) = refused.first() {
            warnings.push(format!("{} of {} sound crossfades were refused: {first}", refused.len(), sound.len() - 1));
        }
    }
    reframe_cover(s, seq)?;
    Ok(())
}

fn reframe_cover(s: &mut Session, seq: ItemId) -> Result<()> {
    super::reframe::static_cover(s, seq)
}

/// One stretch of what the viewer sees: footage `item` from `src_in`, `dur` long on the timeline, at `speed`.
pub(super) struct Segment {
    pub item: ItemId,
    pub src_in: Tick,
    pub dur: Tick,
    pub speed: f64,
}

/// What shows on screen, top down: on every interval between clip edges the clip on the highest enabled video
/// track wins; neighbouring intervals of one clip merge, gaps vanish. Reverse and non-footage clips are skipped.
pub(super) fn visible_segments(s: &Session, seq: &filmcraft_project::Sequence, warnings: &mut Vec<String>) -> Vec<Segment> {
    let tracks: Vec<_> = seq
        .video_tracks
        .iter()
        .map(|t| if t.enabled { t.items.iter().filter(|i| i.enabled && i.duration > Tick::ZERO).collect() } else { Vec::new() })
        .collect();
    let mut edges: Vec<Tick> = tracks.iter().flatten().flat_map(|i: &&filmcraft_project::TrackItem| [i.start, i.end()]).collect();
    edges.sort();
    edges.dedup();
    // (track, clip) per interval, merged
    let mut runs: Vec<(usize, &filmcraft_project::TrackItem, Tick, Tick)> = Vec::new();
    for w in edges.windows(2) {
        let (a, b) = (w[0], w[1]);
        let top = tracks.iter().enumerate().rev().find_map(|(ti, items)| items.iter().find(|i| i.start <= a && i.end() >= b).map(|i| (ti, *i)));
        let Some((ti, clip)) = top else { continue };
        match runs.last_mut() {
            Some(last) if last.0 == ti && last.1.id == clip.id && last.3 == a => last.3 = b,
            _ => runs.push((ti, clip, a, b)),
        }
    }
    let mut out = Vec::new();
    for (_, clip, a, b) in runs {
        let plain = s.project.item(clip.item).is_some_and(|i| i.as_media().is_some());
        if !plain || clip.reverse || clip.speed <= 0.0 || clip.frame_hold.is_some() {
            warnings.push(format!("a clip at {:.2} s is a reverse, held or not plain footage clip and was left out", a.seconds()));
            continue;
        }
        let src_in = clip.source_in + Tick(((a - clip.start).0 as f64 * clip.speed).round() as i64);
        out.push(Segment { item: clip.item, src_in, dur: b - a, speed: clip.speed });
    }
    out
}

/// `name` without the suffixes earlier runs added (and their numbers), so a copy of a copy is not
/// "… - on the beat - on the beat".
pub(super) fn base_name(name: &str) -> &str {
    let mut n = name.trim_end();
    loop {
        let bare = n.trim_end_matches(|c: char| c.is_ascii_digit()).trim_end();
        let Some(rest) = [bare, n].iter().find_map(|t| t.strip_suffix(" - on the beat").or_else(|| t.strip_suffix(" - with marked clips"))) else {
            return n;
        };
        n = rest.trim_end();
    }
}

/// `name`, or `name 2`, `name 3`, … when a project item already has it: every run gets its own copy.
pub(super) fn free_name(s: &Session, name: &str) -> String {
    let taken = |n: &str| s.project.items.values().any(|i| i.name == n);
    if !taken(name) {
        return name.to_string();
    }
    (2..10_000).map(|k| format!("{name} {k}")).find(|n| !taken(n)).unwrap_or_else(|| name.to_string())
}

/// A piece of music on the timeline: `dur` of `item` from `src_in`, at `at` from the start of the music.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub item: ItemId,
    pub src_in: Tick,
    pub at: Tick,
    pub dur: Tick,
}

/// A whole song as the music.
pub(super) fn whole_song(s: &Session, item: ItemId) -> Vec<Piece> {
    vec![Piece { item, src_in: Tick::ZERO, at: Tick::ZERO, dur: s.project.item(item).map_or(Tick::ZERO, |i| i.duration()) }]
}

/// The music on A1 of `seq` as it lies, song after song (clips at their own speed are skipped).
pub(super) fn a1_music(s: &Session, seq: &filmcraft_project::Sequence) -> Vec<Piece> {
    let mut clips: Vec<&filmcraft_project::TrackItem> = seq
        .audio_tracks
        .first()
        .map(|t| t.items.iter().filter(|c| c.enabled && (c.speed - 1.0).abs() < 1e-6 && s.project.item(c.item).is_some_and(|i| i.has_audio())).collect())
        .unwrap_or_default();
    clips.sort_by_key(|c| c.start);
    let start = clips.first().map_or(Tick::ZERO, |c| c.start);
    clips.iter().map(|c| Piece { item: c.item, src_in: c.source_in, at: c.start - start, dur: c.duration }).collect()
}

/// The comment of the beat markers, so they can be told from the user's own.
pub(super) const BEAT_MARKER: &str = "cut-to-music:beat";

/// A small marker on every beat of the new sequence (`beats` in song time, `song_in` at zero), so hand trims
/// snap back onto the beat. Inside an edit group; one marker per frame at most.
pub(super) fn beat_markers(s: &mut Session, seq: ItemId, beats: &[Tick], song_in: Tick, length: Tick) -> Result<()> {
    let Some(rate) = s.project.sequence(seq).map(|q| q.settings.frame_rate) else { return Ok(()) };
    let mut at: Vec<Tick> = beats.iter().map(|&b| rate.snap(b) - song_in).filter(|&t| t >= Tick::ZERO && t <= length).collect();
    at.dedup();
    s.edit("Beat Markers", |pr, _| {
        let ids: Vec<filmcraft_project::MarkerId> = at.iter().map(|_| filmcraft_project::MarkerId(pr.alloc_id())).collect();
        let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
        q.markers.extend(at.iter().zip(ids).map(|(&start, id)| filmcraft_project::Marker {
            url: String::new(),
            author: String::new(),
            custom_color: None,
            id,
            start,
            duration: Tick::ZERO,
            name: String::new(),
            comment: BEAT_MARKER.to_string(),
            kind: filmcraft_project::MarkerKind::Comment,
            color: filmcraft_project::Label::Iris,
        }));
        q.markers.sort_by_key(|m| m.start);
        Ok(())
    })
}
