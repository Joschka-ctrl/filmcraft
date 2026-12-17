//! Reviews: what a reviewer saw in the footage, kept as markers of the media item and in the media
//! cache, searchable by tag, and used by `sequence.cutHighlightsToMusic` in place of the motion
//! highlights of the items that have one.
//!
//! A moment is `{in, key, out, rating, keep, kind, desc, tags}` (seconds of the file). `kind` is one
//! of `jump riding crash face people scenic wide other` (anything else is `other`), `rating` 0 to 5
//! (rejected moments are kept too, with `keep: false`), at most 12 `tags` of at most 32 characters
//! (lowercase letters, digits, space, `-`, `_`; the rest is cut), `desc` at most 80 characters.
//!
//! * `clip.setReview {item, moments, replace=true}` (one undo step) stores the moments as markers of
//!   the media item: name = `desc`, start = `in`, duration = `out - in`, comment =
//!   `cut-to-music: rating N · kind · tag1, tag2 · key S · keep|drop`. Only markers whose comment starts
//!   with `cut-to-music:` are ours; `replace` leaves the user's markers alone. The moments go to
//!   `<media cache>/Highlights/reviews/` too, keyed by the file's identity, so the same file in another
//!   project has them. At most 2 000 moments per call and item; `in` and `out` are clamped to the
//!   file; `in` after `out`, a moment shorter than 0.2 s once clamped or a non-number is an error and
//!   nothing is stored.
//! * `clip.reviews {items}` answers `{reviews: [{item, name, source: "project"|"cache", moments}], missing}`.
//! * `clip.findMoments {items?, tags?, anyTags?, kinds?, minRating?, keep?}` searches the moments of the
//!   items (default: every media item that has markers of ours): all `tags` and at least one of
//!   `anyTags` must match; best rating first; at most 2 000 are returned (`total` says how many matched).
//!
//! Two more sources of moments, each answered with `source: manual | auto | favourite` (`clip.reviews`, `clip.findMoments`):
//!
//! * `auto`: what `clip.autoTag` saw (markers with the comment prefix `cut-to-music:auto:`). They never replace a
//!   review: where a review or a favourite covers the same time the tag is left out of the answer and the cut
//!   (both stay stored), and `clip.setReview` leaves them alone.
//! * `favourite`: every marker on a media item that is not ours, rating 5 and kept, tagged `favourite`, kind from
//!   its name when that contains a kind word (`jump`, `crash`, ...), keyed on the marker (its middle when it has a
//!   duration), reaching over the marker or 1.5 s each side. The cut always includes them.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use filmcraft_cut_to_music::highlights as hl;
use filmcraft_cut_to_music::plan as hl_plan;
use filmcraft_project::{ItemId, Label, Marker, MarkerId, MarkerKind, MediaIdentity};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::cache;
use super::highlights::{current_identity, disk_dir, item_ids, latest_features};
use crate::commands::{CommandSpec, bad, bool_p, f64_p, u64_p};
use crate::{Result, Session};

/// Start of the comment of every marker this feature writes.
pub(crate) const PREFIX: &str = "cut-to-music:";
/// Start of the comment of the markers the visual tagging writes (`clip.autoTag`): kept apart from the reviews of a person or a reviewer.
pub(crate) const AUTO_PREFIX: &str = "cut-to-music:auto:";
/// Subfolder of the highlight cache that holds the visual tags of a file.
const AUTO_FOLDER: &str = "autoreviews";
/// Kind of the tag of a marker of the user's (a favourite) when its name says nothing.
const FAVOURITE_TAG: &str = "favourite";
/// Reach of a favourite marker without a duration (seconds each side of it).
const FAVOURITE_REACH_S: f64 = 1.5;
/// Most moments in one call and on one item.
pub const MAX_MOMENTS: usize = 2_000;
pub const MAX_TAGS: usize = 12;
pub const MAX_TAG_LEN: usize = 32;
pub const MAX_DESC: usize = 80;
/// Most moments `clip.findMoments` returns.
pub const MAX_RESULTS: usize = 2_000;
const MAX_ITEMS: usize = 256;
/// Shortest moment (seconds), after clamping to the file.
const MIN_MOMENT_S: f64 = 0.2;
/// How far a clip may reach past a reviewed moment to land on a beat (seconds).
pub(crate) const EXTEND_S: f64 = 0.5;
/// How far past its tagged frames a tagged jump's clip may reach (seconds), for the landing.
const AUTO_AFTER_S: f64 = 0.5;
/// Score a jump gets over another moment of the same rating (a rating step is 0.5).
const JUMP_TIE: f32 = 0.2;
/// How far the key time may move to the local motion peak (seconds).
const REFINE_S: f64 = 0.4;
/// The kinds a reviewer may name.
const KINDS: [&str; 8] = ["jump", "riding", "crash", "face", "people", "scenic", "wide", "other"];
/// Format of a disk entry.
const VERSION: u32 = 2;
/// Subfolder of the highlight cache.
const FOLDER: &str = "reviews";
const MAX_ENTRY_BYTES: u64 = 8 << 20;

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
        spec(
            "clip.setReview",
            "Set Review",
            r#"{"item":id,"moments":[{"in":f64,"key":f64?,"out":f64,"rating":0..5,"keep":bool?,"kind":str,"desc":str,"tags":[str]}],"replace":bool=true}"#,
            set_review,
            true,
        ),
        spec("clip.reviews", "Reviews", r#"{"items":[id]}"#, reviews, false),
        spec(
            "clip.findMoments",
            "Find Moments",
            r#"{"items":[id]?,"tags":[str]?,"anyTags":[str]?,"kinds":[str]?,"minRating":0..5?,"keep":bool?}"#,
            find_moments,
            false,
        ),
    ]
}

/// One reviewed stretch of a file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Moment {
    pub in_s: f64,
    pub key_s: f64,
    pub out_s: f64,
    pub rating: u8,
    pub keep: bool,
    pub kind: String,
    pub desc: String,
    pub tags: Vec<String>,
}

impl Moment {
    fn json_from(&self, origin: Origin) -> Value {
        let mut v = self.json();
        v["source"] = json!(origin);
        v
    }

    fn json(&self) -> Value {
        json!({"in": self.in_s, "key": self.key_s, "out": self.out_s, "rating": self.rating, "keep": self.keep, "kind": self.kind, "desc": self.desc, "tags": self.tags})
    }

    fn sound(&self) -> bool {
        [self.in_s, self.key_s, self.out_s].iter().all(|x| x.is_finite()) && self.in_s < self.out_s && self.rating <= 5
    }
}

/// A tag as stored: lowercase, letters, digits, space, `-` and `_`, at most [`MAX_TAG_LEN`] characters.
pub(crate) fn clean_tag(t: &str) -> Option<String> {
    let s: String = t.to_lowercase().chars().filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_')).take(MAX_TAG_LEN).collect();
    let s = s.trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn clean_tags<'a>(raw: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    // scanning is bounded too: a reviewer that sends thousands of tags gets the first few
    for t in raw.take(10 * MAX_TAGS).filter_map(clean_tag) {
        if !out.contains(&t) {
            out.push(t);
        }
        if out.len() >= MAX_TAGS {
            break;
        }
    }
    out
}

fn number(cmd: &str, v: &Value, k: &str) -> Result<Option<f64>> {
    match v.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x.as_f64().filter(|n| n.is_finite()).map(Some).ok_or_else(|| bad(cmd, format!("`{k}` must be a number"))),
    }
}

/// A moment from JSON, clamped to a file of `dur_s` seconds.
pub(crate) fn parse_moment(cmd: &str, v: &Value, dur_s: f64) -> Result<Moment> {
    if !v.is_object() {
        return Err(bad(cmd, "a moment is an object {in, key, out, rating, kind, desc, tags}"));
    }
    let inn = number(cmd, v, "in")?.ok_or_else(|| bad(cmd, "a moment needs `in` (seconds)"))?;
    let out = number(cmd, v, "out")?.ok_or_else(|| bad(cmd, "a moment needs `out` (seconds)"))?;
    if inn >= out {
        return Err(bad(cmd, format!("`in` ({inn}) must be before `out` ({out})")));
    }
    let (a, b) = (inn.max(0.0), out.min(dur_s));
    if b - a < MIN_MOMENT_S {
        return Err(bad(cmd, format!("the moment {inn}..{out} is outside the file ({dur_s:.1} s) or shorter than {MIN_MOMENT_S} s")));
    }
    let key = number(cmd, v, "key")?.unwrap_or(a + 0.7 * (b - a)).clamp(a, b);
    let rating = number(cmd, v, "rating")?.map(|r| r.round().clamp(0.0, 5.0) as u8);
    let keep = match v.get("keep") {
        None | Some(Value::Null) => rating.is_none_or(|r| r > 0),
        Some(k) => k.as_bool().ok_or_else(|| bad(cmd, "`keep` must be true or false"))?,
    };
    let rating = if keep { rating.unwrap_or(3).max(1) } else { rating.unwrap_or(0) };
    let kind = v.get("kind").and_then(Value::as_str).map(str::to_lowercase).filter(|k| KINDS.contains(&k.as_str())).unwrap_or_else(|| "other".into());
    let desc: String = v.get("desc").and_then(Value::as_str).unwrap_or("").chars().filter(|c| !c.is_control()).take(MAX_DESC).collect();
    let tags = match v.get("tags") {
        Some(Value::Array(a)) => clean_tags(a.iter().filter_map(Value::as_str)),
        Some(Value::String(s)) => clean_tags(s.split(',')),
        _ => Vec::new(),
    };
    Ok(Moment { in_s: a, key_s: key, out_s: b, rating, keep, kind, desc: desc.trim().to_string(), tags })
}

fn parse_list(cmd: &str, v: Option<&Value>, dur_s: f64) -> Result<Vec<Moment>> {
    let arr = v.and_then(Value::as_array).ok_or_else(|| bad(cmd, "pass `moments`: a list of reviewed moments"))?;
    if arr.len() > MAX_MOMENTS {
        return Err(bad(cmd, format!("at most {MAX_MOMENTS} moments per call")));
    }
    arr.iter().map(|m| parse_moment(cmd, m, dur_s)).collect()
}

/// A marker of a review (not the visual tags').
fn ours(m: &Marker) -> bool {
    m.comment.starts_with(PREFIX) && !m.comment.starts_with(AUTO_PREFIX)
}

fn auto_ours(m: &Marker) -> bool {
    m.comment.starts_with(AUTO_PREFIX)
}

/// A marker of the user's: a favourite moment.
fn favourite_marker(m: &Marker) -> bool {
    !m.comment.starts_with(PREFIX)
}

fn to_marker(m: &Moment, id: MarkerId) -> Marker {
    to_marker_with(PREFIX, m, id)
}

fn to_marker_with(prefix: &str, m: &Moment, id: MarkerId) -> Marker {
    let tags = if m.tags.is_empty() { String::new() } else { format!("{} \u{b7} ", m.tags.join(", ")) };
    Marker {
        url: String::new(),
        author: String::new(),
        custom_color: None,
        id,
        start: Tick::from_seconds_f64(m.in_s),
        duration: Tick::from_seconds_f64(m.out_s - m.in_s),
        // the visual tags read in the source monitor: what it is, how good, what else is in the picture
        // (a review keeps its description there: it is read back from the name)
        name: if prefix == AUTO_PREFIX {
            format!("{} {}\u{2605}{}", m.kind, m.rating, if m.tags.is_empty() { String::new() } else { format!(" \u{b7} {}", m.tags.join(", ")) })
        } else if m.desc.is_empty() {
            m.kind.clone()
        } else {
            m.desc.clone()
        },
        comment: format!("{prefix} rating {} \u{b7} {} \u{b7} {tags}key {:.3} \u{b7} {}", m.rating, m.kind, m.key_s, if m.keep { "keep" } else { "drop" }),
        kind: MarkerKind::Comment,
        color: kind_color(&m.kind, m.keep),
    }
}

/// One colour per kind of moment, so the tags read at a glance on the source monitor's ruler.
fn kind_color(kind: &str, keep: bool) -> Label {
    if !keep {
        return Label::Brown;
    }
    match kind {
        "jump" => Label::Mango,
        "crash" => Label::Rose,
        "face" | "people" => Label::Lavender,
        "riding" => Label::Cerulean,
        "scenic" | "wide" => Label::Forest,
        _ => Label::Tan,
    }
}

fn from_marker(mk: &Marker) -> Option<Moment> {
    parse_marker(mk, PREFIX)
}

fn parse_marker(mk: &Marker, prefix: &str) -> Option<Moment> {
    let rest = mk.comment.strip_prefix(prefix)?;
    let parts: Vec<&str> = rest.split(" \u{b7} ").map(str::trim).collect();
    if parts.len() < 4 {
        return None;
    }
    let rating: u8 = parts[0].strip_prefix("rating ")?.trim().parse().ok().filter(|r| *r <= 5)?;
    let key_s: f64 = parts[parts.len() - 2].strip_prefix("key ")?.trim().parse().ok()?;
    let keep = parts[parts.len() - 1] == "keep";
    let tags = clean_tags(parts[2..parts.len() - 2].iter().flat_map(|p| p.split(',')));
    let (in_s, out_s) = (mk.start.seconds(), (mk.start + mk.duration).seconds());
    let kind = if KINDS.contains(&parts[1]) { parts[1].to_string() } else { "other".into() };
    let desc = if mk.name == kind { String::new() } else { mk.name.clone() };
    let m = Moment { in_s, key_s, out_s, rating, keep, kind, desc, tags };
    m.sound().then_some(m)
}

/// The moments stored as markers of the item.
fn project_moments(s: &Session, item: ItemId) -> Vec<Moment> {
    s.project
        .item(item)
        .and_then(|i| i.as_media())
        .map(|m| m.markers.iter().filter(|k| ours(k)).filter_map(from_marker).take(MAX_MOMENTS).collect())
        .unwrap_or_default()
}

// the disk cache

fn disk_file(cache_dir: &Path, id: &MediaIdentity, folder: &str) -> Option<PathBuf> {
    let bytes = serde_json::to_vec(id).ok()?;
    let hash = crate::relink::fingerprint(bytes.len() as u64, &bytes, &[]);
    Some(cache::dir(cache_dir).join(folder).join(format!("{:016x}-{hash:016x}.json", id.fingerprint)))
}

#[derive(Serialize)]
struct Entry<'a> {
    version: u32,
    identity: &'a MediaIdentity,
    moments: &'a [Moment],
}

#[derive(Deserialize)]
struct StoredEntry {
    version: u32,
    identity: MediaIdentity,
    moments: Vec<Moment>,
}

fn disk_store(cache_dir: &Path, id: &MediaIdentity, moments: &[Moment], folder: &str) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = disk_file(cache_dir, id, folder).ok_or_else(|| std::io::Error::other("the identity cannot be encoded"))?;
    if moments.is_empty() {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    let bytes = serde_json::to_vec(&Entry { version: VERSION, identity: id, moments }).map_err(std::io::Error::other)?;
    if bytes.len() as u64 > MAX_ENTRY_BYTES {
        return Err(std::io::Error::other("the review is too large to cache"));
    }
    let dir = path.parent().ok_or_else(|| std::io::Error::other("no folder"))?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let written = std::fs::File::create_new(&tmp).and_then(|mut f| f.write_all(&bytes)).and_then(|()| std::fs::rename(&tmp, &path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

fn disk_load(cache_dir: &Path, id: &MediaIdentity, folder: &str) -> Option<Vec<Moment>> {
    let path = disk_file(cache_dir, id, folder)?;
    if !std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_file() && m.len() <= MAX_ENTRY_BYTES) {
        return None;
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&path).ok()?.take(MAX_ENTRY_BYTES + 1).read_to_end(&mut bytes).ok()?;
    let e: StoredEntry = serde_json::from_slice(&bytes).ok()?;
    if e.version != VERSION || e.identity != *id || e.moments.is_empty() || e.moments.len() > MAX_MOMENTS || !e.moments.iter().all(Moment::sound) {
        return None;
    }
    Some(e.moments)
}

/// The moments of the item and where they came from: its markers, else the cache.
pub(crate) fn moments_of(s: &Session, item: ItemId) -> Option<(Vec<Moment>, &'static str)> {
    let m = project_moments(s, item);
    if !m.is_empty() {
        return Some((m, "project"));
    }
    let (dir, id) = (disk_dir(s)?, current_identity(s, item)?);
    disk_load(&dir, &id, FOLDER).map(|m| (m, "cache"))
}

/// The moments the visual tagging found, as markers of the item, else from the cache.
pub(crate) fn auto_moments_of(s: &Session, item: ItemId) -> Vec<Moment> {
    let from_markers: Vec<Moment> = s
        .project
        .item(item)
        .and_then(|i| i.as_media())
        .map(|m| m.markers.iter().filter(|k| auto_ours(k)).filter_map(|k| parse_marker(k, AUTO_PREFIX)).take(MAX_MOMENTS).collect())
        .unwrap_or_default();
    if !from_markers.is_empty() {
        return from_markers;
    }
    match (disk_dir(s), current_identity(s, item)) {
        (Some(dir), Some(id)) => disk_load(&dir, &id, AUTO_FOLDER).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Keep the visual tags of `item` (they replace the earlier ones; reviews and the user's markers are untouched).
pub(crate) fn store_auto(s: &mut Session, item: ItemId, moments: &[Moment]) -> Result<()> {
    const CMD: &str = "clip.autoTag";
    let moments: Vec<&Moment> = moments.iter().filter(|m| m.sound()).take(MAX_MOMENTS).collect();
    s.edit("Auto Tag", |pr, _| {
        let ids: Vec<MarkerId> = moments.iter().map(|_| MarkerId(pr.alloc_id())).collect();
        let m = pr.item_mut(item).and_then(|i| i.as_media_mut()).ok_or_else(|| bad(CMD, "the item is gone"))?;
        m.markers.retain(|k| !auto_ours(k));
        m.markers.extend(moments.iter().zip(ids).map(|(mo, id)| to_marker_with(AUTO_PREFIX, mo, id)));
        m.markers.sort_by_key(|k| k.start);
        Ok(())
    })?;
    if let (Some(dir), Some(id)) = (disk_dir(s), current_identity(s, item)) {
        // a cache that cannot be written only costs the next project the tags
        let all: Vec<Moment> = moments.into_iter().cloned().collect();
        let _ = disk_store(&dir, &id, &all, AUTO_FOLDER);
    }
    Ok(())
}

/// The kind a favourite's name says (`jump`, `crash`, ...), else `other`.
fn favourite_kind(name: &str) -> String {
    let n = name.to_lowercase();
    // trick names are jumps (the marker of a tailwhip must cut like a jump, not like a view)
    const TRICKS: [&str; 14] =
        ["tailwhip", "whip", "flip", "backflip", "frontflip", "barspin", "tabletop", "table", "trick", "sprung", "drop", "gap", "send", "360"];
    if n.split(|c: char| !c.is_alphanumeric()).any(|w| TRICKS.contains(&w)) {
        return "jump".to_string();
    }
    // a marker named after a fall cuts like a crash: the whole fall and the moment after it
    const FALLS: [&str; 8] = ["crash", "sturz", "fail", "slam", "abflug", "gestuerzt", "hingelegt", "bail"];
    if n.split(|c: char| !c.is_alphanumeric()).any(|w| FALLS.contains(&w)) {
        return "crash".to_string();
    }
    KINDS.iter().find(|k| n.split(|c: char| !c.is_alphanumeric()).any(|w| w == **k)).map_or("other", |k| k).to_string()
}

/// Every marker of the user's on the item as a moment: rating 5, kept, keyed on the marker (its middle when it has
/// a duration), reaching over the marker or 1.5 s each side of it.
pub(crate) fn favourites_of(s: &Session, item: ItemId) -> Vec<Moment> {
    let Some(it) = s.project.item(item) else { return Vec::new() };
    let Some(m) = it.as_media() else { return Vec::new() };
    let dur = it.duration().seconds();
    m.markers
        .iter()
        .filter(|k| favourite_marker(k))
        .filter_map(|k| {
            let (a, d) = (k.start.seconds(), k.duration.seconds().max(0.0));
            let (key, lo, hi) = if d > 0.0 { (a + d / 2.0, a, a + d) } else { (a, a - FAVOURITE_REACH_S, a + FAVOURITE_REACH_S) };
            let (lo, hi) = (lo.max(0.0), hi.min(dur));
            let mo = Moment {
                in_s: lo,
                key_s: key.clamp(lo, hi.max(lo)),
                out_s: hi,
                rating: 5,
                keep: true,
                kind: favourite_kind(&k.name),
                desc: clean_desc(&k.name),
                tags: vec![FAVOURITE_TAG.to_string()],
            };
            (mo.sound() && mo.out_s - mo.in_s >= MIN_MOMENT_S).then_some(mo)
        })
        .take(MAX_MOMENTS)
        .collect()
}

/// A marker says which moment is meant, not where it starts or ends: a favourite near a tagged moment takes that
/// moment's span (the run-in, the whole flight and the landing of a jump), widened only to hold the marker itself.
/// The marker's own kind wins unless it is a plain "other"; a jump or crash keeps the tagged landing as its key.
fn fit_to_tags(f: Moment, auto: &[Moment]) -> Moment {
    let gap = |a: &Moment| (a.in_s - f.key_s).max(f.key_s - a.out_s).max(0.0);
    let Some(a) = auto.iter().filter(|a| gap(a) <= FAVOURITE_REACH_S).min_by(|x, y| gap(x).total_cmp(&gap(y)).then(y.rating.cmp(&x.rating))) else {
        return f;
    };
    const HOLD_S: f64 = 0.5;
    let kind = if f.kind == "other" { a.kind.clone() } else { f.kind.clone() };
    let (in_s, out_s) = (a.in_s.min(f.key_s - HOLD_S).max(0.0), a.out_s.max(f.key_s + HOLD_S));
    let key_s = if matches!(kind.as_str(), "jump" | "crash") && matches!(a.kind.as_str(), "jump" | "crash") { a.key_s } else { f.key_s };
    let mut tags = f.tags.clone();
    tags.extend(a.tags.iter().filter(|t| !f.tags.contains(t)).cloned());
    Moment { in_s, key_s: key_s.clamp(in_s, out_s), out_s, kind, tags, ..f }
}

fn clean_desc(name: &str) -> String {
    name.chars().take(MAX_DESC).collect()
}

fn overlaps(a: &Moment, b: &Moment) -> bool {
    a.in_s < b.out_s && b.in_s < a.out_s
}

/// A moment and where it comes from: `manual` (a person's or a reviewer's), `auto` (visual tags), `favourite`.
pub(crate) type Origin = &'static str;

/// All the moments of an item: reviews, the user's markers and the visual tags, the tags only where no review or
/// favourite covers the same time (a person's word wins; both stay stored). The `bool` is true when the item
/// has a review or visual tags (its motion highlights are then not used), false when it has only favourites.
pub(crate) fn combined(s: &Session, item: ItemId, with_cache: bool) -> (Vec<(Moment, Origin)>, bool) {
    combined_with(s, item, with_cache, true)
}

/// [`combined`], leaving the stored reviews out when `use_reviews` is false.
fn combined_with(s: &Session, item: ItemId, with_cache: bool, use_reviews: bool) -> (Vec<(Moment, Origin)>, bool) {
    let manual = match (use_reviews, with_cache) {
        (false, _) => Vec::new(),
        (true, true) => moments_of(s, item).map(|m| m.0).unwrap_or_default(),
        (true, false) => project_moments(s, item),
    };
    let auto = auto_moments_of(s, item);
    let favourites: Vec<Moment> = favourites_of(s, item).into_iter().map(|f| fit_to_tags(f, &auto)).collect();
    let reviewed = !manual.is_empty() || !auto.is_empty();
    let mut out: Vec<(Moment, Origin)> = Vec::new();
    for a in auto {
        if !manual.iter().chain(favourites.iter()).any(|m| overlaps(m, &a)) {
            out.push((a, "auto"));
        }
    }
    out.extend(manual.into_iter().map(|m| (m, "manual")));
    out.extend(favourites.into_iter().map(|m| (m, "favourite")));
    out.sort_by(|a, b| a.0.in_s.total_cmp(&b.0.in_s));
    (out, reviewed)
}

fn media_duration(cmd: &str, s: &Session, item: ItemId) -> Result<f64> {
    let it = s.project.item(item).ok_or_else(|| bad(cmd, format!("item {} does not exist", item.0)))?;
    it.as_media().ok_or_else(|| bad(cmd, format!("{} is not a media item", it.name)))?;
    Ok(it.duration().seconds())
}

fn set_review(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.setReview";
    let item = ItemId(u64_p(p, "item").ok_or_else(|| bad(CMD, "pass `item`: the media item reviewed"))?);
    let dur = media_duration(CMD, s, item)?;
    let moments = parse_list(CMD, p.get("moments"), dur)?;
    let replace = bool_p(p, "replace").unwrap_or(true);
    let kept = if replace { 0 } else { project_moments(s, item).len() };
    if kept + moments.len() > MAX_MOMENTS {
        return Err(bad(CMD, format!("an item holds at most {MAX_MOMENTS} reviewed moments")));
    }
    s.edit("Set Review", |pr, _| {
        let ids: Vec<MarkerId> = moments.iter().map(|_| MarkerId(pr.alloc_id())).collect();
        let m = pr.item_mut(item).and_then(|i| i.as_media_mut()).ok_or_else(|| bad(CMD, "the item is gone"))?;
        if replace {
            m.markers.retain(|k| !ours(k));
        }
        m.markers.extend(moments.iter().zip(ids).map(|(mo, id)| to_marker(mo, id)));
        m.markers.sort_by_key(|k| k.start);
        Ok(())
    })?;
    let all = project_moments(s, item);
    let cached = match (disk_dir(s), current_identity(s, item)) {
        // a cache that cannot be written only costs the next project the review
        (Some(dir), Some(id)) => disk_store(&dir, &id, &all, FOLDER).is_ok(),
        _ => false,
    };
    Ok(json!({"item": item.0, "stored": all.len(), "added": moments.len(), "cached": cached}))
}

fn name_of(s: &Session, item: ItemId) -> String {
    s.project.item(item).map(|i| i.name.clone()).unwrap_or_default()
}

fn reviews(s: &mut Session, p: &Value) -> Result<Value> {
    let ids = item_ids("clip.reviews", p)?;
    let (mut out, mut missing) = (Vec::new(), Vec::new());
    for id in ids {
        let item = ItemId(id);
        let (all, _) = combined(s, item, true);
        if all.is_empty() {
            missing.push(id);
            continue;
        }
        // where the review was found: its markers or the cache; else what the moments are
        let source = moments_of(s, item).map_or_else(|| all.first().map_or("auto", |m| m.1), |m| m.1);
        out.push(json!({"item": id, "name": name_of(s, item), "source": source, "moments": all.iter().map(|(m, o)| m.json_from(o)).collect::<Vec<_>>()}));
    }
    Ok(json!({"reviews": out, "missing": missing}))
}

fn strings(p: &Value, k: &str) -> Option<Vec<String>> {
    p.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).take(10 * MAX_TAGS).map(str::to_string).collect())
}

fn find_moments(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.findMoments";
    let all: Vec<String> = strings(p, "tags").unwrap_or_default().iter().filter_map(|t| clean_tag(t)).collect();
    let any: Option<Vec<String>> = strings(p, "anyTags").map(|v| v.iter().filter_map(|t| clean_tag(t)).collect());
    let kinds: Option<Vec<String>> = strings(p, "kinds").map(|v| v.iter().map(|k| k.to_lowercase()).collect());
    let min_rating = f64_p(p, "minRating").filter(|r| r.is_finite()).unwrap_or(0.0);
    let keep = bool_p(p, "keep");
    // the cache is read only for items that are named: the project's own items are searched by their markers
    let (items, with_cache): (Vec<ItemId>, bool) = if p.get("items").is_some_and(|v| !v.is_null()) {
        (item_ids(CMD, p)?.into_iter().take(MAX_ITEMS).map(ItemId).collect(), true)
    } else {
        (s.project.items.iter().filter(|(_, i)| i.as_media().is_some()).map(|(id, _)| *id).collect(), false)
    };
    let mut hits: Vec<(u8, u64, f64, Value)> = Vec::new();
    for item in items {
        let (moments, _) = combined(s, item, with_cache);
        let name = name_of(s, item);
        for (m, origin) in moments {
            let matches = all.iter().all(|t| m.tags.contains(t))
                && any.as_ref().is_none_or(|a| a.iter().any(|t| m.tags.contains(t)))
                && kinds.as_ref().is_none_or(|k| k.contains(&m.kind))
                && f64::from(m.rating) >= min_rating
                && keep.is_none_or(|k| k == m.keep);
            if matches {
                let mut v = m.json_from(origin);
                v["item"] = json!(item.0);
                v["name"] = json!(name);
                hits.push((m.rating, item.0, m.in_s, v));
            }
        }
    }
    hits.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2)));
    let total = hits.len();
    hits.truncate(MAX_RESULTS);
    Ok(json!({"moments": hits.into_iter().map(|h| h.3).collect::<Vec<_>>(), "total": total, "truncated": total > MAX_RESULTS}))
}

// use in the cut

/// Moments given with the cut call itself.
pub(crate) type Inline = Vec<(ItemId, Moment)>;

/// `moments: [{item, in, key, out, rating, kind, desc, tags}]` of a cut call.
pub(crate) fn parse_inline(cmd: &str, s: &Session, v: Option<&Value>) -> Result<Inline> {
    let Some(arr) = v.filter(|v| !v.is_null()) else { return Ok(Vec::new()) };
    let arr = arr.as_array().ok_or_else(|| bad(cmd, "`moments` is a list of reviewed moments"))?;
    if arr.len() > MAX_MOMENTS {
        return Err(bad(cmd, format!("at most {MAX_MOMENTS} moments per call")));
    }
    arr.iter()
        .map(|m| {
            let item = ItemId(m.get("item").and_then(Value::as_u64).ok_or_else(|| bad(cmd, "every moment names its `item`"))?);
            let dur = media_duration(cmd, s, item)?;
            Ok((item, parse_moment(cmd, m, dur)?))
        })
        .collect()
}

/// A kept reviewed moment as the planner wants it.
#[derive(Clone, Debug)]
pub(crate) struct Reviewed {
    pub item: ItemId,
    pub start: Tick,
    pub end: Tick,
    pub peak: Tick,
    pub score: f32,
    pub kind: hl::Kind,
    pub signature: [f32; 3],
    /// The part of the file the clip may be cut from.
    pub window: (Tick, Tick),
    pub opener: bool,
    /// A marker of the user's: always in the cut.
    pub favourite: bool,
    /// A jump (not any other action): the shots slow motion is given to.
    pub jump: bool,
}

fn kind_of(k: &str) -> hl::Kind {
    match k {
        "jump" | "crash" | "riding" => hl::Kind::Action,
        "face" | "people" => hl::Kind::Face,
        _ => hl::Kind::Scenic,
    }
}

/// A look that tells the files apart when the footage has not been analysed.
fn pseudo_signature(item: ItemId) -> [f32; 3] {
    let h = item.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    [0, 1, 2].map(|k| ((h >> (k * 16)) & 0xffff) as f32 / 65_535.0)
}

/// How long before the first air frame a flight counts from (the moment's run-in is a second).
const FLIGHT_RUN_IN_S: f64 = 0.7;

/// The flights of every jump and crash moment of `items` (auto tags and favourites, chosen or not,
/// kept or not): from just before take-off to the landing, so no clip starts or ends in the air.
pub(crate) fn flight_spans(s: &Session, items: &[ItemId], inline: &Inline, use_reviews: bool) -> Vec<hl_plan::Flight> {
    let mut out = Vec::new();
    for &item in items {
        let given: Vec<Moment> = inline.iter().filter(|(i, _)| *i == item).map(|(_, m)| m.clone()).collect();
        let moments: Vec<Moment> = if given.is_empty() {
            combined_with(s, item, true, use_reviews).0.into_iter().map(|(m, _)| m).collect()
        } else {
            given.into_iter().chain(favourites_of(s, item)).collect()
        };
        for m in moments.iter().filter(|m| matches!(m.kind.as_str(), "jump" | "crash")) {
            let key = m.key_s.clamp(m.in_s, m.out_s.max(m.key_s));
            let from = (m.in_s + FLIGHT_RUN_IN_S).min(key);
            if key > from {
                out.push(hl_plan::Flight { media: item.0, from: Tick::from_seconds_f64(from.max(0.0)), to: Tick::from_seconds_f64(key) });
            }
        }
    }
    out
}

/// The kept moments of the reviewed items among `items` (inline moments replace what is stored for
/// their item), and every item that has a review, kept moments or not.
pub(crate) fn review_sources(s: &Session, items: &[ItemId], inline: &Inline, use_reviews: bool) -> (Vec<Reviewed>, Vec<ItemId>) {
    let (mut out, mut reviewed) = (Vec::new(), Vec::new());
    for &item in items {
        let given: Vec<&Moment> = inline.iter().filter(|(i, _)| *i == item).map(|(_, m)| m).collect();
        let (moments, has_review): (Vec<(Moment, Origin)>, bool) = if given.is_empty() {
            combined_with(s, item, true, use_reviews)
        } else {
            // moments given with the call replace the stored review and tags; the user's markers stay
            let mut v: Vec<(Moment, Origin)> = given.into_iter().map(|m| (m.clone(), "manual")).collect();
            v.extend(favourites_of(s, item).into_iter().map(|m| (m, "favourite")));
            (v, true)
        };
        if moments.is_empty() {
            continue;
        }
        if has_review {
            reviewed.push(item);
        }
        let dur = s.project.item(item).map_or(Tick::ZERO, |i| i.duration());
        let t = |x: f64| Tick::from_seconds_f64(x).max(Tick::ZERO).min(dur);
        let series = latest_features(s, item);
        for (m, origin) in moments.iter().filter(|(m, _)| m.keep && m.rating > 0) {
            // the local motion peak, when the footage has been analysed
            let key = series.as_ref().map_or(m.key_s, |f| hl::refine_key(f, m.key_s, REFINE_S)).clamp(m.in_s, m.out_s);
            // a tagged jump is keyed on its landing already (the picture tags span the flight); the
            // clip may reach a little further past it, for the ride-out
            let after = if *origin == "auto" && matches!(m.kind.as_str(), "jump" | "crash") { AUTO_AFTER_S } else { 0.0 };
            let signature = series
                .as_ref()
                .filter(|f| f.fps > 0.0)
                .and_then(|f| {
                    let i = ((key * f.fps) as usize).min(f.samples.len().checked_sub(1)?);
                    let w = &f.samples[i.saturating_sub(1)..(i + 2).min(f.samples.len())];
                    Some([0, 1, 2].map(|k| w.iter().map(|x| x.rgb[k]).sum::<f32>() / w.len() as f32))
                })
                .unwrap_or_else(|| pseudo_signature(item));
            out.push(Reviewed {
                item,
                start: t(m.in_s),
                end: t(m.out_s.max(key)),
                peak: t(key),
                // a jump is the payoff: ahead of riding or a view rated the same, never of a better one
                score: 0.5 + 0.5 * f32::from(m.rating) + if matches!(m.kind.as_str(), "jump" | "crash") { JUMP_TIE } else { 0.0 },
                kind: kind_of(&m.kind),
                signature,
                window: (t(m.in_s - EXTEND_S), t(m.out_s.max(key) + EXTEND_S + after)),
                opener: m.kind == "wide" || m.tags.iter().any(|g| g == "establishing"),
                favourite: *origin == "favourite",
                jump: m.kind == "jump",
            });
        }
    }
    (out, reviewed)
}
