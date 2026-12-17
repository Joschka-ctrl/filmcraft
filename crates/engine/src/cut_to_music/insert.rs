//! `sequence.insertMarkedClips {sequence?: id, items?: [id], snap: bool = true, music?: id|path}`: a copy of a
//! sequence that also holds every marked moment (the user's markers on media items, "favourites") the timeline
//! lacks (local feature).
//!
//! The timeline is read as `sequence.snapCutsToBeat` reads it (the top enabled clip wins, gaps vanish). A
//! favourite whose time already lies in a clip of the same media is left out. Every other one becomes a clip of its
//! marker span (a jump or crash grows to its flight) and goes right after the last clip that comes earlier in
//! (recorded time of the file, source time); the user's own clips keep their order and source ranges. The copy
//! `"<old name> - with marked clips"` holds the clips gap-free on V1 and their sound on A2; with `snap` its cuts
//! are put on the beat of the song (`music`, else the song on A1). One undo step; the original is not touched.
//! Returns `{sequence, inserted, clips, length, warnings}`.

use filmcraft_project::{ItemId, SequenceSettings};
use filmcraft_time::Tick;
use serde_json::{Value, json};

use super::reviews;
use super::snap::{Placed, Segment, lay_clips, open_sequence, resolve_music, snap_build, visible_segments};
use crate::commands::{CommandSpec, bad, str_p, u64_p};
use crate::{Result, Session};

const CMD: &str = "sequence.insertMarkedClips";
const LABEL: &str = "Insert Marked Clips";

pub(super) fn commands() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Insert Marked Clips…",
        menu: &["Sequence"],
        shortcut: None,
        params: r#"{"sequence":id?,"items":[id]?,"snap":bool?,"music":id|str?}"#,
        enabled: crate::commands::always,
        run: insert,
        journal: true,
        named: crate::commands::NamedKeys::NONE,
    }]
}

/// A favourite the timeline lacks.
struct Missing {
    item: ItemId,
    from: Tick,
    to: Tick,
}

fn insert(s: &mut Session, p: &Value) -> Result<Value> {
    let seq_id = match p.get("sequence") {
        None | Some(Value::Null) => s.state.active_sequence.ok_or_else(|| bad(CMD, "no sequence is open; pass `sequence`"))?,
        Some(_) => ItemId(u64_p(p, "sequence").ok_or_else(|| bad(CMD, "`sequence` must be an item id"))?),
    };
    let snap_on = match p.get("snap") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad(CMD, "`snap` is true or false")),
    };
    let music_param = p.get("music").filter(|v| !v.is_null());
    let items: Vec<ItemId> = match p.get("items") {
        None | Some(Value::Null) => {
            let mut all: Vec<ItemId> = s.project.items.iter().filter(|(_, i)| i.as_media().is_some()).map(|(id, _)| *id).collect();
            all.sort_by_key(|i| i.0);
            all
        }
        Some(Value::Array(a)) => {
            let mut v = Vec::new();
            for x in a {
                let id = ItemId(x.as_u64().ok_or_else(|| bad(CMD, "`items` are item ids"))?);
                if !s.project.item(id).is_some_and(|i| i.as_media().is_some()) {
                    return Err(bad(CMD, format!("item {} is not a media item", id.0)));
                }
                if !v.contains(&id) {
                    v.push(id);
                }
            }
            v
        }
        Some(_) => return Err(bad(CMD, "`items` is a list of item ids")),
    };
    let old = s.project.sequence(seq_id).ok_or_else(|| bad(CMD, "no such sequence"))?;
    let old_name = s.project.item(seq_id).map_or_else(|| "Sequence".to_string(), |i| i.name.clone());
    let settings: SequenceSettings = old.settings.clone();
    let mut warnings: Vec<String> = Vec::new();
    let segs = visible_segments(s, old, &mut warnings);
    if segs.is_empty() {
        return Err(bad(CMD, "the video tracks of the sequence show no footage"));
    }
    let a1 = super::snap::a1_music(s, old);

    // the favourites the timeline lacks
    let mut missing: Vec<Missing> = Vec::new();
    for &item in &items {
        let duration = s.project.item(item).map_or(Tick::ZERO, |i| i.duration());
        let flights = reviews::flight_spans(s, &[item], &Vec::new(), true);
        let favourites: Vec<_> = reviews::combined(s, item, true).0.into_iter().filter(|(_, o)| *o == "favourite").map(|(m, _)| m).collect();
        for f in favourites {
            let (from, to) = (Tick::from_seconds_f64(f.in_s), Tick::from_seconds_f64(f.out_s));
            let shown = segs.iter().any(|g| g.item == item && g.src_in < to && from < g.src_in + Tick((g.dur.0 as f64 * g.speed).round() as i64));
            let doubled = missing.iter().any(|m| m.item == item && m.from < to && from < m.to);
            if shown || doubled {
                continue;
            }
            let (mut lo, mut hi) = (from, to);
            if matches!(f.kind.as_str(), "jump" | "crash") {
                let key = Tick::from_seconds_f64(f.key_s);
                if let Some(fl) = flights.iter().find(|fl| fl.media == item.0 && fl.from <= key && key <= fl.to) {
                    lo = lo.min(fl.from).max(Tick::ZERO);
                    hi = hi.max(fl.to).min(duration);
                }
            }
            // never show the same footage twice: stop at the parts of this file already in the timeline
            let mark = Tick::from_seconds_f64(f.key_s);
            let taken = segs
                .iter()
                .map(|g| (g.item, g.src_in, g.src_in + Tick((g.dur.0 as f64 * g.speed).round() as i64)))
                .chain(missing.iter().map(|m| (m.item, m.from, m.to)));
            for (i, a, b) in taken {
                if i == item && a < hi && lo < b {
                    if mark < a {
                        hi = hi.min(a);
                    } else {
                        lo = lo.max(b);
                    }
                }
            }
            if hi > lo {
                missing.push(Missing { item, from: lo, to: hi });
            }
        }
    }
    if missing.is_empty() {
        return Err(bad(CMD, "no marked clip is missing: every marked moment is already in the sequence, or nothing is marked"));
    }

    // chronological order: recorded time of the file, else project order; then source time
    let mut involved: Vec<ItemId> = segs.iter().map(|g| g.item).chain(missing.iter().map(|m| m.item)).collect();
    involved.sort_by_key(|i| i.0);
    involved.dedup();
    let stamp_of =
        |item: ItemId| s.project.item(item).and_then(|i| i.as_media()).and_then(|m| m.last_read.as_ref()).and_then(|r| r.stamp).map(|st| st.modified);
    let mut by_time: Vec<ItemId> = involved.clone();
    if involved.iter().all(|&i| stamp_of(i).is_some()) {
        by_time.sort_by_key(|&i| (stamp_of(i), involved.iter().position(|&x| x == i)));
    }
    let key = |item: ItemId, at: Tick| (by_time.iter().position(|&i| i == item).unwrap_or(0), at);
    missing.sort_by_key(|m| key(m.item, m.from));
    let inserted = missing.len();
    let mut slots: Vec<Vec<Segment>> = (0..=segs.len()).map(|_| Vec::new()).collect();
    for m in &missing {
        let k = key(m.item, m.from);
        let at = segs.iter().rposition(|g| key(g.item, g.src_in) < k).map_or(0, |i| i + 1);
        slots[at].push(Segment { item: m.item, src_in: m.from, dur: m.to - m.from, speed: 1.0 });
    }
    let mut slots = slots.into_iter();
    let mut merged: Vec<Segment> = slots.next().unwrap_or_default();
    for (g, tail) in segs.into_iter().zip(slots) {
        merged.push(g);
        merged.extend(tail);
    }

    // the song for the cuts
    let music = if snap_on {
        match music_param {
            Some(v) => {
                let id = resolve_music(s, Some(v))?;
                super::snap::whole_song(s, id)
            }
            None if a1.is_empty() => {
                warnings.push("there is no song (pass `music` or put one on A1): the cuts were not put on the beat".to_string());
                Vec::new()
            }
            None => a1,
        }
    } else {
        Vec::new()
    };
    let name = str_p(p, "name")
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map_or_else(|| super::snap::free_name(s, &format!("{} - with marked clips", super::snap::base_name(&old_name))), str::to_string);

    let rate = settings.frame_rate;
    let (seq, clips, length) = s.edit_group(LABEL, |s| match () {
        () if !music.is_empty() => snap_build(s, &merged, settings, &music, &name, &mut warnings),
        () => {
            let (seq, v1, _, a2) = open_sequence(s, &name, settings)?;
            let mut at = Tick::ZERO;
            let placed: Vec<Placed> = merged
                .iter()
                .map(|g| {
                    let dur = Some(rate.snap(g.dur)).filter(|d| *d > Tick::ZERO).unwrap_or(g.dur);
                    let c = Placed { media: g.item, src_in: g.src_in, at, dur, speed: g.speed };
                    at += dur;
                    c
                })
                .collect();
            lay_clips(s, seq, v1, a2, &placed, &mut warnings)?;
            Ok((seq, placed.len(), at))
        }
    })?;
    super::reframe::follow_later(s, seq, &mut warnings);
    Ok(json!({
        "sequence": seq.0,
        "inserted": inserted,
        "clips": clips,
        "length": length.0,
        "warnings": warnings,
    }))
}
