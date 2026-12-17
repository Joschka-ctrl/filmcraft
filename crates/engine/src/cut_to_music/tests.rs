//! Tests of `clip.beatAnalysis` on generated music (120 BPM, 16 bars, 32 s).

use std::sync::Arc;

use filmcraft_audio_dsp::remix as dsp;
use filmcraft_project::ItemId;
use filmcraft_time::Tick;
use serde_json::json;

use crate::Session;

const SR: u32 = 48_000;

fn session() -> (Session, ItemId) {
    let (m, _) = dsp::test_music(SR, 120.0, 16, 3);
    let mut s = Session::default();
    let inter: Vec<f32> = (0..m[0].len()).flat_map(|i| [m[0][i], m[1][i]]).collect();
    let bytes: Arc<[u8]> = crate::previews::write_wav_f32(&inter, SR).into();
    let item = crate::commands::import_bytes(&mut s, "/music.wav", bytes, None).unwrap();
    (s, item)
}

#[test]
fn beat_analysis_reports_tempo_and_beats() {
    let (mut s, id) = session();
    let r = s.execute("clip.beatAnalysis", json!({"item": id.0})).unwrap();
    let bpm = r["bpm"].as_f64().unwrap();
    assert!((bpm - 120.0).abs() < 1.2, "bpm {bpm}");
    let beats: Vec<i64> = r["beats"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let dur = s.project.item(id).unwrap().duration().0;
    assert!(beats.len() > 8);
    assert!(beats.windows(2).all(|w| w[0] < w[1]));
    assert!(beats.iter().all(|&b| b >= 0 && b < dur));
    let half = Tick::from_seconds_f64(0.5).0 as f64;
    for w in beats.windows(2) {
        let gap = (w[1] - w[0]) as f64;
        assert!((gap - half).abs() < 0.05 * half, "gap {gap}");
    }
    let secs = r["sections"].as_array().unwrap();
    assert_eq!(secs.last().unwrap()["end"].as_i64().unwrap(), dur);
    assert!(secs.windows(2).all(|w| w[0]["end"] == w[1]["start"]));
    let again = s.execute("clip.beatAnalysis", json!({"item": id.0})).unwrap();
    assert_eq!(r, again);
}

#[test]
fn beat_analysis_refuses_missing_items_and_leaves_the_project() {
    let (mut s, _) = session();
    let before = s.project.clone();
    assert!(s.execute("clip.beatAnalysis", json!({"item": 999_999})).is_err());
    assert!(s.execute("clip.beatAnalysis", json!({})).is_err());
    let bin = s.project.items.values().find(|i| !i.has_audio()).map(|i| i.id);
    if let Some(bin) = bin {
        assert!(s.execute("clip.beatAnalysis", json!({"item": bin.0})).is_err());
    }
    assert!(Arc::ptr_eq(&before, &s.project));
}

// ---------- Find Highlights ----------

mod highlights {
    use std::path::Path;
    use std::sync::Arc;

    use filmcraft_media::generators::GeneratorSource;
    use filmcraft_media::{DemoScene, Generator, MediaSource};
    use filmcraft_project::{ItemId, ItemKind, Label, MediaClip, MediaRef, Project, SequenceSettings, TrackKind};
    use filmcraft_time::{FrameRate, Tick, TimeRange};
    use serde_json::{Value, json};

    use crate::Session;
    use crate::media_test_util::{session_with, tmp_dir};

    /// A 24 fps ProRes movie (our own encoder, no ffmpeg) of generator shots one after the other:
    /// (generator, frames).
    fn make_movie(path: &Path, shots: &[(Generator, i64)], w: u32, h: u32) {
        let rate = FrameRate::FPS_24;
        let mut p = Project::new("fixture");
        let seq = p.new_sequence("s", SequenceSettings { width: w, height: h, frame_rate: rate, ..Default::default() }, 1, 1, None);
        let mut sources: Vec<(ItemId, filmcraft_media::SharedSource)> = Vec::new();
        let mut at = Tick::ZERO;
        for (k, (gen_, frames)) in shots.iter().enumerate() {
            let dur = rate.tick_of(*frames);
            let src = GeneratorSource::new(gen_.clone(), w, h, rate, rate.tick_of(200));
            let clip = MediaClip {
                media: MediaRef::Generator(gen_.clone()),
                info: src.info().clone(),
                interpret: Default::default(),
                mark_in: None,
                mark_out: None,
                markers: vec![],
                offline: false,
                proxy: None,
                proxy_made_from: None,
                identity: None,
                last_read: None,
            };
            let item = p.add_item(&format!("shot{k}"), Label::Iris, ItemKind::Media(Box::new(clip)), None);
            let mut v = p.make_track_item(item, TrackKind::Video, at, TimeRange::new(rate.tick_of(10 * k as i64), dur), rate).unwrap();
            for e in &mut v.effects {
                filmcraft_project::resolve_auto_points(e, (w, h), (w, h));
            }
            p.sequence_mut(seq).unwrap().video_tracks[0].items.push(v);
            sources.push((item, Arc::new(src)));
            at += dur;
        }
        let settings =
            filmcraft_export::ExportSettings { format: filmcraft_export::Format::ProRes, path: path.to_string_lossy().into_owned(), ..Default::default() };
        let provider = move |id: ItemId| sources.iter().find(|(i, _)| *i == id).map(|(_, s)| s.clone());
        filmcraft_export::export(&Arc::new(p), seq, &settings, &provider, &Default::default()).unwrap();
    }

    /// 4 s of still matte, then 4 s of a moving demo scene.
    fn still_then_moving(name: &str, w: u32, h: u32) -> (Session, ItemId) {
        let dir = tmp_dir(name);
        let path = dir.join("shots.mov");
        make_movie(&path, &[(Generator::ColorMatte { color: [0.3, 0.35, 0.4, 1.0] }, 96), (Generator::Demo(DemoScene::Plasma), 96)], w, h);
        let (s, items, _) = session_with(&[&path]);
        (s, items[0])
    }

    /// A source of 160×90 pictures: a static, weakly textured background and a small bright
    /// square that crosses it from `burst.0` to `burst.1` seconds, silent.
    struct Burst {
        info: filmcraft_media::MediaInfo,
        burst: (f64, f64),
    }

    impl MediaSource for Burst {
        fn info(&self) -> &filmcraft_media::MediaInfo {
            &self.info
        }
        fn video_frame(&self, req: filmcraft_media::FrameRequest) -> filmcraft_media::Result<Arc<filmcraft_frame::VideoFrame>> {
            let (w, h) = (160usize, 90usize);
            let t = req.time.seconds();
            let x0 =
                if t >= self.burst.0 && t <= self.burst.1 { 20 + (((t - self.burst.0) / (self.burst.1 - self.burst.0)) * 100.0) as usize } else { usize::MAX };
            let mut px = Vec::with_capacity(w * h * 4);
            for y in 0..h {
                for x in 0..w {
                    let hash = ((x / 4) as u32).wrapping_mul(2_654_435_761) ^ ((y / 4) as u32).wrapping_mul(40_503);
                    let mut g = 90 + ((hash >> 7) % 30) as u8;
                    if x0 != usize::MAX && (x0..x0 + 10).contains(&x) && (40..50).contains(&y) {
                        g = 250;
                    }
                    px.extend_from_slice(&[g, g, g, 255]);
                }
            }
            Ok(Arc::new(filmcraft_frame::VideoFrame::rgba8(w as u32, h as u32, px).with_pts(req.time)))
        }
        fn audio(&self, _start: i64, frames: usize, sample_rate: u32) -> filmcraft_media::Result<filmcraft_frame::AudioBuffer> {
            Ok(filmcraft_frame::AudioBuffer::silence(sample_rate, 2, frames))
        }
    }

    /// An 8 s movie of a [`Burst`] source.
    pub(super) fn make_burst_movie(path: &Path, burst: (f64, f64)) {
        let rate = FrameRate::FPS_24;
        let (w, h) = (160, 90);
        let gen_ = Generator::Demo(DemoScene::Dunes);
        let mut info = GeneratorSource::new(gen_.clone(), w, h, rate, rate.tick_of(192)).info().clone();
        info.duration = rate.tick_of(192);
        let src: filmcraft_media::SharedSource = Arc::new(Burst { info: info.clone(), burst });
        let mut p = Project::new("fixture");
        let seq = p.new_sequence("s", SequenceSettings { width: w, height: h, frame_rate: rate, ..Default::default() }, 1, 1, None);
        let clip = MediaClip {
            media: MediaRef::Generator(gen_),
            info,
            interpret: Default::default(),
            mark_in: None,
            mark_out: None,
            markers: vec![],
            offline: false,
            proxy: None,
            proxy_made_from: None,
            identity: None,
            last_read: None,
        };
        let item = p.add_item("burst", Label::Iris, ItemKind::Media(Box::new(clip)), None);
        let mut v = p.make_track_item(item, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, rate.tick_of(192)), rate).unwrap();
        for e in &mut v.effects {
            filmcraft_project::resolve_auto_points(e, (w, h), (w, h));
        }
        p.sequence_mut(seq).unwrap().video_tracks[0].items.push(v);
        let settings =
            filmcraft_export::ExportSettings { format: filmcraft_export::Format::ProRes, path: path.to_string_lossy().into_owned(), ..Default::default() };
        let provider = move |id: ItemId| (id == item).then(|| src.clone());
        filmcraft_export::export(&Arc::new(p), seq, &settings, &provider, &Default::default()).unwrap();
    }

    #[test]
    fn a_small_object_crossing_a_static_scene_is_the_event_and_diffuse_motion_is_not() {
        let dir = tmp_dir("hl-burst");
        let path = dir.join("burst.mov");
        make_burst_movie(&path, (3.0, 4.5));
        let (mut s, items, _) = session_with(&[&path]);
        let r = s.execute("clip.findHighlights", json!({"items": [items[0].0], "wait": true, "minSeconds": 1})).unwrap();
        let tick = Tick::from_seconds_f64(1.0).0 as f64;
        let segs = segments(&r);
        let best = segs.iter().zip(r["segments"].as_array().unwrap()).find(|(_, j)| j["kind"] != "scenic").expect("an event");
        let (start, end, peak) = (best.0.0 / tick, best.0.1 / tick, best.0.2 / tick);
        assert!(peak > 3.0 - 0.3 && peak < 4.5 + 0.3, "peak {peak}: {r}");
        assert!(start < 3.0 && end > 4.5 - 0.3, "the stretch holds the crossing: {start}..{end}");
        assert!(peak - start > end - peak, "run-in padded more than run-out");
    }

    fn segments(r: &Value) -> Vec<(f64, f64, f64, f64)> {
        r["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| (s["start"].as_f64().unwrap(), s["end"].as_f64().unwrap(), s["peak"].as_f64().unwrap(), s["score"].as_f64().unwrap()))
            .collect()
    }

    #[test]
    fn the_best_segment_is_the_event_and_a_second_call_is_cached() {
        let dir = tmp_dir("hl-main");
        let path = dir.join("burst.mov");
        make_burst_movie(&path, (3.0, 4.5));
        let (mut s, items, _) = session_with(&[&path]);
        let id = items[0];
        let dur = s.project.item(id).unwrap().duration().0 as f64;
        let r = s.execute("clip.findHighlights", json!({"items": [id.0], "wait": true, "minSeconds": 1})).unwrap();
        assert!(r["job"].is_u64(), "{r}");
        assert_eq!(r["clips"][0]["item"], id.0);
        assert!(r["clips"][0]["samples"].as_u64().unwrap() >= 7);
        let segs = segments(&r);
        assert!(!segs.is_empty(), "{r}");
        for (start, end, peak, _) in &segs {
            assert!(0.0 <= *start && start < end && *end <= dur, "{r}");
            assert!(start <= peak && peak <= end);
        }
        assert!(segs.windows(2).all(|w| w[0].3 >= w[1].3), "best first");
        let key = segs[0].2 / Tick::from_seconds_f64(1.0).0 as f64;
        assert!(key > 2.7 && key < 4.8, "the key time of the best segment is in the crossing: {r}");
        // served from the cache: no job, the same segments
        let again = s.execute("clip.findHighlights", json!({"items": [id.0], "wait": true, "minSeconds": 1})).unwrap();
        assert!(again["job"].is_null(), "{again}");
        assert_eq!(again["segments"], r["segments"]);
        // the cache-only query agrees
        let q = s.execute("clip.highlights", json!({"items": [id.0], "minSeconds": 1})).unwrap();
        assert_eq!(q["missing"], json!([]));
        assert_eq!(q["segments"], r["segments"]);
    }

    #[test]
    fn a_cancelled_job_stores_nothing() {
        let (mut s, id) = still_then_moving("hl-cancel", 256, 144);
        super::super::highlights::HOLD_NEXT_JOB.with(|h| h.set(true));
        let r = s.execute("clip.findHighlights", json!({"items": [id.0], "sampleFps": 3})).unwrap();
        let job = r["job"].as_u64().unwrap();
        s.execute("jobs.cancel", json!({"job": job})).unwrap();
        let t0 = std::time::Instant::now();
        let status = loop {
            let list = s.execute("jobs.list", json!({})).unwrap();
            let j = list.as_array().unwrap().iter().find(|x| x["id"] == job).unwrap().clone();
            if j["finished"] == true {
                break j["status"].as_str().unwrap().to_string();
            }
            assert!(t0.elapsed().as_secs() < 60, "job never finished");
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(status.starts_with("Stopped"), "{status}");
        let q = s.execute("clip.highlights", json!({"items": [id.0]})).unwrap();
        assert_eq!(q["missing"], json!([id.0]));
        assert_eq!(q["segments"], json!([]));
    }

    #[test]
    fn hostile_parameters_fail_or_clamp_and_leave_the_project_alone() {
        let dir = tmp_dir("hl-hostile");
        let path = dir.join("short.mov");
        make_movie(&path, &[(Generator::Demo(DemoScene::Dunes), 12)], 96, 54);
        let (mut s, items, _) = session_with(&[&path]);
        let id = items[0];
        let before = s.project.clone();
        for bad in [json!({}), json!({"items": []}), json!({"items": [999_999]}), json!({"items": ["x"]}), json!({"items": [-1]}), json!({"items": 5})] {
            assert!(s.execute("clip.findHighlights", bad.clone()).is_err(), "{bad}");
            // the query only reads: an unknown id is reported as missing, a malformed list is refused
            assert_eq!(s.execute("clip.highlights", bad.clone()).is_err(), bad["items"] != json!([999_999]), "{bad}");
        }
        let q = s.execute("clip.highlights", json!({"items": [999_999]})).unwrap();
        assert_eq!(q["missing"], json!([999_999]));
        let bin = s.project.items.values().find(|i| !i.has_video()).map(|i| i.id);
        if let Some(bin) = bin {
            assert!(s.execute("clip.findHighlights", json!({"items": [bin.0], "wait": true})).is_err());
        }
        // clamped, not refused; an unknown id next to a good one is a warning
        let r = s
            .execute(
                "clip.findHighlights",
                json!({"items": [id.0, 999_999], "wait": true, "windowSeconds": -1, "sampleFps": 0, "top": 0, "minSeconds": f64::NAN}),
            )
            .unwrap();
        assert_eq!(r["clips"].as_array().unwrap().len(), 1, "{r}");
        assert!(!r["warnings"].as_array().unwrap().is_empty());
        assert!(segments(&r).len() <= 1, "top is clamped to at least one");
        let huge = s.execute("clip.findHighlights", json!({"items": [id.0], "wait": true, "windowSeconds": 1e300, "sampleFps": 1e300})).unwrap();
        assert_eq!(huge["clips"].as_array().unwrap().len(), 1);
        assert!(Arc::ptr_eq(&before, &s.project));
    }
}

// ---------- Cut Highlights to Music ----------

mod cut {
    use std::sync::Arc;

    use filmcraft_audio_dsp::remix as dsp;
    use filmcraft_project::{ItemId, ParamValue, TrackItem};
    use filmcraft_time::Tick;
    use serde_json::{Value, json};

    use crate::Session;
    use crate::media_test_util::{session_with, tmp_dir};

    const SR: u32 = 48_000;

    fn wav(channels: &[Vec<f32>]) -> Arc<[u8]> {
        let inter: Vec<f32> = (0..channels[0].len()).flat_map(|i| [channels[0][i], channels[1][i]]).collect();
        crate::previews::write_wav_f32(&inter, SR).into()
    }

    /// Two 8 s movies of a small object crossing a static scene (the crossing is placed by `frames`,
    /// so every call makes footage no other test has analysed) and a 16 s, 120 BPM song in one session.
    fn fixture(name: &str, frames: i64) -> (Session, Vec<ItemId>, ItemId) {
        let dir = tmp_dir(name);
        let (a, b) = (dir.join("a.mov"), dir.join("b.mov"));
        let shift = (frames % 17) as f64 * 0.05;
        super::highlights::make_burst_movie(&a, (2.0 + shift, 3.5 + shift));
        super::highlights::make_burst_movie(&b, (4.5 + shift, 6.0 + shift));
        let (mut s, items, _) = session_with(&[&a, &b]);
        let (m, _) = dsp::test_music(SR, 120.0, 8, 3);
        let song = crate::commands::import_bytes(&mut s, "/song.wav", wav(&m), None).unwrap();
        (s, items, song)
    }

    fn ids(items: &[ItemId]) -> Vec<u64> {
        items.iter().map(|i| i.0).collect()
    }

    fn sequence_of(s: &Session, r: &Value) -> filmcraft_project::Sequence {
        s.project.sequence(ItemId(r["sequence"].as_u64().unwrap())).unwrap().clone()
    }

    fn sorted(items: &[TrackItem]) -> Vec<TrackItem> {
        let mut v = items.to_vec();
        v.sort_by_key(|i| i.start);
        v
    }

    fn level_db(it: &TrackItem) -> f64 {
        match it.effect("volume").unwrap().param("level").unwrap().value {
            ParamValue::Float(f) => f,
            ref o => panic!("{o:?}"),
        }
    }

    #[test]
    fn cuts_the_clips_to_the_beats_in_one_undo_step() {
        let (mut s, items, song) = fixture("ctm-main", 144);
        let before = s.project.clone();
        let sequences = s.project.sequences().count();
        let steps = s.history.undo.len();
        let r = s.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "wait": true, "targetSeconds": 8})).unwrap();
        let q = sequence_of(&s, &r);
        assert_eq!(s.state.active_sequence, Some(ItemId(r["sequence"].as_u64().unwrap())));
        assert_eq!(s.project.sequences().count(), sequences + 1);
        assert_eq!(s.history.undo.len(), steps + 1, "one undo step");

        let rate = q.settings.frame_rate;
        let beats: Vec<Tick> =
            s.execute("clip.beatAnalysis", json!({"item": song.0})).unwrap()["beats"].as_array().unwrap().iter().map(|v| Tick(v.as_i64().unwrap())).collect();
        let edges: Vec<Tick> = beats.iter().map(|&b| rate.snap(b) - rate.snap(beats[0])).collect();

        // V1: no gaps, no overlaps, every cut on a beat
        let v1 = sorted(&q.video_tracks[0].items);
        assert!(v1.len() >= 2, "{r}");
        assert_eq!(v1[0].start, Tick::ZERO);
        for w in v1.windows(2) {
            assert_eq!(w[0].end(), w[1].start);
        }
        for c in &v1 {
            assert!(edges.contains(&c.start) && edges.contains(&c.end()), "cut {} is not on a beat", c.start.seconds());
            assert!(items.contains(&c.item));
        }
        let length = v1.last().unwrap().end();
        assert!(length <= Tick::from_seconds_f64(8.0));
        assert!(length > Tick::from_seconds_f64(8.0 - 16.0 * 0.5), "length {}", length.seconds());
        assert_eq!(r["length"].as_i64().unwrap(), length.0);
        assert_eq!(r["clips"].as_u64().unwrap() as usize, v1.len());
        assert!((r["bpm"].as_f64().unwrap() - 120.0).abs() < 1.2);
        let cuts: Vec<i64> = r["cuts"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(cuts, v1.iter().map(|c| c.start.0).collect::<Vec<_>>());

        // A1: the song, from its first beat, as long as the edit
        let a1 = &q.audio_tracks[0].items;
        assert_eq!(a1.len(), 1);
        assert_eq!(a1[0].item, song);
        assert_eq!(a1[0].start, Tick::ZERO);
        assert_eq!(a1[0].source_in, rate.snap(beats[0]));
        assert_eq!(a1[0].duration, length);

        // A2: the clips' own sound, turned down
        let a2 = sorted(&q.audio_tracks[1].items);
        assert_eq!(a2.len(), v1.len());
        // (the clip on the drop, when there is one, is heard at full level)
        let quiet = a2.iter().filter(|c| (level_db(c) + 12.0).abs() < 0.01).count();
        assert!(quiet + 1 >= a2.len(), "levels {:?}", a2.iter().map(level_db).collect::<Vec<_>>());
        assert!(!q.audio_tracks[1].muted);
        // every cut between two clips has a crossfade on the clips' sound
        assert_eq!(q.audio_tracks[1].transitions.len(), a2.len() - 1, "{r}");

        // one undo undoes everything
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(s.project.sequences().count(), sequences);
        assert!(s.project.item(ItemId(r["sequence"].as_u64().unwrap())).is_none());
        assert_eq!(s.project.items.len(), before.items.len());
    }

    #[test]
    fn the_planned_clip_holds_the_event_with_the_run_in_and_the_landing() {
        let dir = tmp_dir("ctm-burst");
        let (a, b) = (dir.join("a.mov"), dir.join("b.mov"));
        super::highlights::make_burst_movie(&a, (3.0, 4.5));
        super::highlights::make_burst_movie(&b, (5.0, 6.5));
        let (mut s, items, _) = session_with(&[&a, &b]);
        let (m, _) = dsp::test_music(SR, 120.0, 8, 3);
        let song = crate::commands::import_bytes(&mut s, "/song.wav", wav(&m), None).unwrap();
        let r = s
            .execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "wait": true, "targetSeconds": 16, "endFade": false}))
            .unwrap();
        let q = sequence_of(&s, &r);
        let v1 = sorted(&q.video_tracks[0].items);
        let kinds: Vec<String> = r["kinds"].as_array().unwrap().iter().map(|k| k.as_str().unwrap().to_string()).collect();
        assert!(v1.len() >= 2, "{r}");
        assert!(kinds.iter().any(|k| k != "scenic"), "{r}");
        for (c, kind) in v1.iter().zip(&kinds).filter(|(_, k)| *k != "scenic") {
            let _ = kind;
            let burst = if c.item == items[0] { (3.0, 4.5) } else { (5.0, 6.5) };
            let (from, to) = (c.source_in.seconds(), (c.source_in + c.duration).seconds());
            assert!(from <= burst.0 + 0.3 && to >= burst.1 - 0.3, "clip {from:.2}..{to:.2} of {burst:?}");
            assert!(burst.0 - from > 0.0, "the run-in is shown");
        }
        assert!(v1.windows(2).all(|w| w[0].item != w[1].item), "never the same file twice in a row");
        assert!(r["tempoCandidates"].as_array().is_some_and(|c| !c.is_empty()));
        assert!(r["kinds"].as_array().is_some_and(|k| k.len() == v1.len()));
        // the same file imported twice counts once
        let again = s
            .execute("sequence.cutHighlightsToMusic", json!({"items": [items[0].0, items[0].0, items[1].0], "music": song.0, "wait": true, "targetSeconds": 8}))
            .unwrap();
        assert!(again["clips"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn refusals_leave_the_project_alone() {
        let (mut s, items, song) = fixture("ctm-refuse", 144);
        let silence = vec![vec![0f32; 16 * SR as usize]; 2];
        let quiet = crate::commands::import_bytes(&mut s, "/silence.wav", wav(&silence), None).unwrap();
        let before = s.project.clone();
        let steps = s.history.undo.len();
        let good = json!({"items": ids(&items), "music": song.0, "wait": true, "targetSeconds": 8});
        let with = |k: &str, v: Value| {
            let mut p = good.clone();
            p[k] = v;
            p
        };
        for bad in [
            with("music", json!(quiet.0)),
            with("music", json!(items[0].0)),
            with("items", json!([song.0])),
            with("items", json!([])),
            with("items", json!([999_999])),
            with("music", json!(999_999)),
            with("pace", json!("warp")),
            with("order", json!("random")),
            with("clipAudio", json!("loud")),
            with("targetSeconds", json!(0)),
            with("targetSeconds", json!(-3)),
            with("minBeats", json!(0)),
            with("maxBeats", json!(4)).as_object().cloned().map_or(json!(null), |mut o| {
                o.insert("minBeats".into(), json!(9));
                Value::Object(o)
            }),
            with("clipAudioDb", json!(500)),
        ] {
            assert!(s.execute("sequence.cutHighlightsToMusic", bad.clone()).is_err(), "{bad}");
            assert!(Arc::ptr_eq(&before, &s.project), "{bad}");
        }
        assert_eq!(s.history.undo.len(), steps);
        // a target shorter than one clip cannot be cut
        let r = s.execute("sequence.cutHighlightsToMusic", with("targetSeconds", json!(0.1)));
        assert!(r.is_err());
        assert!(Arc::ptr_eq(&before, &s.project));
    }

    #[test]
    fn the_dialog_command_adds_a_sequence_and_never_saves() {
        let (mut s, items, song) = fixture("ctm-from", 150);
        let dir = tmp_dir("ctm-from-files");
        let file = dir.join("proj.fcproj");
        s.execute("file.saveAs", json!({"path": file.to_string_lossy()})).unwrap();
        let on_disk = std::fs::read(&file).unwrap();
        let before = s.project.clone();
        let steps = s.history.undo.len();
        let good = json!({"items": ids(&items), "music": song.0, "tag": false, "wait": true});
        // hostile input is an error that leaves the project alone
        let wav_dir = tmp_dir("ctm-from-empty");
        for bad in [
            json!({"items": ids(&items), "tag": false}),
            json!({"items": ids(&items), "music": "", "tag": false}),
            json!({"items": ids(&items), "music": "/no/such/song.wav", "tag": false}),
            json!({"folders": ["/no/such/folder"], "music": song.0, "tag": false}),
            json!({"folders": [wav_dir.to_string_lossy()], "music": song.0, "tag": false}),
            json!({"items": [999_999], "music": song.0, "tag": false}),
            json!({"items": ids(&items), "music": 999_999, "tag": false}),
            json!({"items": ids(&items), "music": song.0, "slowMotion": 9, "tag": false}),
        ] {
            assert!(s.execute("sequence.cutHighlightsToMusicFrom", bad.clone()).is_err(), "{bad}");
            assert!(Arc::ptr_eq(&before, &s.project), "{bad}");
        }
        assert_eq!(s.history.undo.len(), steps);
        let sequences = s.project.sequences().count();
        let r = s.execute("sequence.cutHighlightsToMusicFrom", good).unwrap();
        assert_eq!(s.project.sequences().count(), sequences + 1, "{r}");
        assert!(r["clips"].as_u64().is_some_and(|c| c >= 2) && r["length"].as_i64().is_some_and(|l| l > 0), "{r}");
        assert!(r["warnings"].is_array());
        assert_eq!(std::fs::read(&file).unwrap(), on_disk, "the project file must not change");
        let st = s.execute("sequence.cutHighlightsToMusicFrom.status", json!({})).unwrap();
        assert_eq!(st["state"], "done", "{st}");
        // folders and a song file the project lacks are imported
        let (mut s, items, _) = fixture("ctm-from2", 151);
        let folder = dir.join("clips");
        std::fs::create_dir_all(&folder).unwrap();
        let (m, _) = dsp::test_music(SR, 120.0, 8, 3);
        std::fs::write(dir.join("new-song.wav"), wav(&m)).unwrap();
        let _ = items;
        let r =
            s.execute("sequence.cutHighlightsToMusicFrom", json!({"music": dir.join("new-song.wav").to_string_lossy(), "tag": false, "wait": true})).unwrap();
        assert!(r["clips"].as_u64().is_some_and(|c| c >= 2), "{r}");
        assert!(s.project.items.values().any(|i| i.name == "new-song.wav"));
    }
    #[test]
    fn clip_sound_can_be_muted_or_left_out() {
        let (mut s, items, song) = fixture("ctm-audio", 144);
        let base = json!({"items": ids(&items), "music": song.0, "wait": true, "targetSeconds": 6, "pace": "fast", "endFade": false});
        let mut p = base.clone();
        p["clipAudio"] = json!("off");
        let r = s.execute("sequence.cutHighlightsToMusic", p).unwrap();
        let q = sequence_of(&s, &r);
        assert!(q.audio_tracks[1].items.is_empty());
        assert!(!q.video_tracks[0].items.is_empty());
        assert!(q.video_tracks[0].items.iter().all(|c| c.link.is_none()), "no sound, nothing linked");
        let fast = q.video_tracks[0].items.len();

        let mut p = base.clone();
        p["clipAudio"] = json!("mute");
        let r = s.execute("sequence.cutHighlightsToMusic", p).unwrap();
        let q = sequence_of(&s, &r);
        assert!(q.audio_tracks[1].muted);
        assert!(!q.audio_tracks[1].items.is_empty());
        assert!(!q.audio_tracks[0].muted);

        // a slower pace makes fewer, longer clips
        let mut p = base.clone();
        p["pace"] = json!("slow");
        let r = s.execute("sequence.cutHighlightsToMusic", p).unwrap();
        assert!(sequence_of(&s, &r).video_tracks[0].items.len() < fast);
    }

    #[test]
    fn the_end_of_the_edit_fades_or_says_why_not() {
        let (mut s, items, song) = fixture("ctm-fade", 144);
        let r = s.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "wait": true, "targetSeconds": 8})).unwrap();
        let q = sequence_of(&s, &r);
        let faded = q.video_tracks[0].transitions.len() + q.audio_tracks[0].transitions.len();
        let refused = r["warnings"].as_array().unwrap().iter().filter(|w| w.as_str().unwrap().contains("fade at the end")).count();
        assert!(faded + refused >= 2, "each end either fades or is reported: {r}");
        // with endFade off nothing is added
        let r = s
            .execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "wait": true, "targetSeconds": 8, "endFade": false}))
            .unwrap();
        let q = sequence_of(&s, &r);
        assert!(q.video_tracks[0].transitions.is_empty() && q.audio_tracks[0].transitions.is_empty());
    }

    #[test]
    fn a_pending_request_is_applied_when_the_analysis_finished_and_dropped_when_stopped() {
        // distinct footage so nothing is cached
        let (mut s, items, song) = fixture("ctm-pending", 137);
        let sequences = s.project.sequences().count();
        let r = s.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "targetSeconds": 8})).unwrap();
        assert_eq!(r["pending"], true, "{r}");
        let job = r["job"].as_u64().unwrap();
        assert_eq!(s.project.sequences().count(), sequences, "nothing is made before the analysis");
        let t0 = std::time::Instant::now();
        while s.project.sequences().count() == sequences {
            super::super::poll(&mut s);
            assert!(t0.elapsed().as_secs() < 120, "never applied (job {job})");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(s.project.sequences().count(), sequences + 1);
        assert!(s.state.active_sequence.is_some_and(|a| s.project.sequence(a).is_some_and(|q| q.video_tracks[0].items.len() >= 2)));

        // stopped before it ran: nothing is made and the user is told
        let (mut s, items, song) = fixture("ctm-stopped", 131);
        let sequences = s.project.sequences().count();
        super::super::highlights::HOLD_NEXT_JOB.with(|h| h.set(true));
        let r = s.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0})).unwrap();
        let job = r["job"].as_u64().unwrap();
        s.execute("jobs.cancel", json!({"job": job})).unwrap();
        s.drain_events();
        let t0 = std::time::Instant::now();
        loop {
            super::super::poll(&mut s);
            let toasts = s.drain_events().iter().filter(|e| matches!(e, crate::Event::Toast { error: true, .. })).count();
            if toasts > 0 {
                break;
            }
            assert!(t0.elapsed().as_secs() < 60, "no word about the stopped analysis");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(s.project.sequences().count(), sequences);
    }

    // ---------- reviews ----------

    fn markers(s: &Session, item: ItemId) -> Vec<filmcraft_project::Marker> {
        s.project.item(item).and_then(|i| i.as_media()).map(|m| m.markers.clone()).unwrap_or_default()
    }

    fn ours(s: &Session, item: ItemId) -> usize {
        markers(s, item).iter().filter(|m| m.comment.starts_with("cut-to-music:")).count()
    }

    fn user_marker(s: &mut Session, item: ItemId) {
        s.edit("User Marker", |p, _| {
            let id = filmcraft_project::MarkerId(p.alloc_id());
            if let Some(m) = p.item_mut(item).and_then(|i| i.as_media_mut()) {
                m.markers.push(filmcraft_project::Marker {
                    url: String::new(),
                    author: String::new(),
                    custom_color: None,
                    id,
                    start: Tick::from_seconds_f64(1.0),
                    duration: Tick::ZERO,
                    name: "mine".into(),
                    comment: "my own note".into(),
                    kind: filmcraft_project::MarkerKind::Comment,
                    color: filmcraft_project::Label::Iris,
                });
            }
            Ok(())
        })
        .unwrap();
    }

    fn mom(a: f64, b: f64, rating: u32, kind: &str, tags: &[&str]) -> Value {
        json!({"in": a, "out": b, "rating": rating, "kind": kind, "desc": format!("{kind} {a}"), "tags": tags})
    }

    fn one_file(name: &str) -> (Session, ItemId, std::path::PathBuf) {
        let dir = tmp_dir(name);
        let a = dir.join("a.mov");
        super::highlights::make_burst_movie(&a, (2.0, 3.5));
        let (s, items, _) = session_with(&[&a]);
        (s, items[0], dir)
    }

    #[test]
    fn a_review_is_stored_as_our_markers_and_one_undo_removes_exactly_those() {
        let (mut s, a, _) = one_file("rev-roundtrip");
        user_marker(&mut s, a);
        let steps = s.history.undo.len();
        let r = s
            .execute(
                "clip.setReview",
                json!({"item": a.0, "moments": [mom(1.0, 3.0, 5, "jump", &["Jump", "dirt-jumps", "jump"]), mom(5.0, 7.0, 0, "other", &[]), mom(3.5, 4.5, 3, "face", &["funny"])]}),
            )
            .unwrap();
        assert_eq!(r["stored"], 3);
        assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
        assert_eq!(ours(&s, a), 3);
        assert_eq!(markers(&s, a).len(), 4);
        let got = s.execute("clip.reviews", json!({"items": [a.0]})).unwrap();
        // the user's marker is a favourite and shows up too
        let all = got["reviews"][0]["moments"].as_array().unwrap();
        assert!(all.iter().any(|x| x["source"] == "favourite"));
        let m: Vec<&Value> = all.iter().filter(|x| x["source"] == "manual").collect();
        assert_eq!(m.len(), 3);
        let jump = m.iter().find(|x| x["kind"] == "jump").unwrap();
        assert_eq!(jump["tags"], json!(["jump", "dirt-jumps"]), "lowercase and without repeats");
        assert!((jump["in"].as_f64().unwrap() - 1.0).abs() < 0.01 && (jump["out"].as_f64().unwrap() - 3.0).abs() < 0.01);
        assert!(m.iter().any(|x| x["keep"] == false && x["rating"] == 0), "rejected moments are stored too");
        assert_eq!(got["reviews"][0]["source"], "project");

        // replacing keeps the user's markers; adding keeps the old review
        s.execute("clip.setReview", json!({"item": a.0, "moments": [mom(2.0, 4.0, 4, "riding", &[])]})).unwrap();
        assert_eq!((ours(&s, a), markers(&s, a).len()), (1, 2));
        s.execute("clip.setReview", json!({"item": a.0, "replace": false, "moments": [mom(5.0, 6.0, 2, "scenic", &["lake"])]})).unwrap();
        assert_eq!(ours(&s, a), 2);

        s.execute("edit.undo", json!({})).unwrap();
        s.execute("edit.undo", json!({})).unwrap();
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!((ours(&s, a), markers(&s, a).len()), (0, 1), "only the user's marker is left");
        assert_eq!(markers(&s, a)[0].name, "mine");
    }

    #[test]
    fn reviews_survive_saving_and_loading_the_project() {
        let (mut s, a, _) = one_file("rev-save");
        s.execute("clip.setReview", json!({"item": a.0, "moments": [mom(1.0, 3.0, 5, "jump", &["whip"]), mom(5.0, 7.0, 0, "other", &["blurry"])]})).unwrap();
        let before = s.execute("clip.reviews", json!({"items": [a.0]})).unwrap();
        let loaded = filmcraft_project::Project::from_json(&s.project.to_json()).unwrap();
        s.project = Arc::new(loaded);
        let after = s.execute("clip.reviews", json!({"items": [a.0]})).unwrap();
        assert_eq!(before["reviews"][0]["moments"], after["reviews"][0]["moments"]);
    }

    #[test]
    fn a_review_is_found_in_the_media_cache_by_the_file_in_a_fresh_project() {
        let dir = tmp_dir("rev-cache");
        let file = dir.join("a.mov");
        super::highlights::make_burst_movie(&file, (2.0, 3.5));
        let cache = dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let (mut s1, items, _) = session_with(&[&file]);
        s1.prefs.media_cache.location = cache.to_string_lossy().into_owned();
        let r = s1.execute("clip.setReview", json!({"item": items[0].0, "moments": [mom(1.0, 3.0, 4, "jump", &["berm"])]})).unwrap();
        assert_eq!(r["cached"], true, "{r}");

        let (mut s2, items2, _) = session_with(&[&file]);
        s2.prefs.media_cache.location = cache.to_string_lossy().into_owned();
        assert_eq!(ours(&s2, items2[0]), 0, "a fresh project has no markers");
        let got = s2.execute("clip.reviews", json!({"items": [items2[0].0]})).unwrap();
        assert_eq!(got["reviews"][0]["source"], "cache", "{got}");
        assert_eq!(got["reviews"][0]["moments"][0]["tags"], json!(["berm"]));
        let found = s2.execute("clip.findMoments", json!({"items": [items2[0].0], "tags": ["berm"]})).unwrap();
        assert_eq!(found["total"], 1);

        // another file has none; without a cache folder nothing is found
        let other = dir.join("b.mov");
        super::highlights::make_burst_movie(&other, (4.0, 5.0));
        let (mut s3, items3, _) = session_with(&[&other]);
        s3.prefs.media_cache.location = cache.to_string_lossy().into_owned();
        let got = s3.execute("clip.reviews", json!({"items": [items3[0].0]})).unwrap();
        assert_eq!(got["missing"], json!([items3[0].0]));
    }

    #[test]
    fn moments_are_searched_by_tags_kinds_rating_and_keep() {
        let dir = tmp_dir("rev-find");
        let (a, b) = (dir.join("a.mov"), dir.join("b.mov"));
        super::highlights::make_burst_movie(&a, (2.0, 3.5));
        super::highlights::make_burst_movie(&b, (4.0, 5.5));
        let (mut s, items, _) = session_with(&[&a, &b]);
        s.execute(
            "clip.setReview",
            json!({"item": items[0].0, "moments": [mom(1.0, 3.0, 5, "jump", &["jump", "forest"]), mom(4.0, 5.0, 2, "people", &["crew", "funny"]), mom(6.0, 7.0, 0, "other", &["blurry", "forest"])]}),
        )
        .unwrap();
        s.execute("clip.setReview", json!({"item": items[1].0, "moments": [mom(1.0, 2.5, 4, "riding", &["forest", "chill"])]})).unwrap();
        let find = |s: &mut Session, p: Value| -> Vec<(u64, u64)> {
            let r = s.execute("clip.findMoments", p).unwrap();
            r["moments"].as_array().unwrap().iter().map(|m| (m["item"].as_u64().unwrap(), m["rating"].as_u64().unwrap())).collect()
        };
        let (a0, b0) = (items[0].0, items[1].0);
        assert_eq!(find(&mut s, json!({"tags": ["forest"]})), vec![(a0, 5), (b0, 4), (a0, 0)], "best first");
        assert_eq!(find(&mut s, json!({"tags": ["Forest", "jump"]})), vec![(a0, 5)], "all tags must match");
        assert_eq!(find(&mut s, json!({"anyTags": ["crew", "chill"]})), vec![(b0, 4), (a0, 2)], "one of the tags is enough");
        assert_eq!(find(&mut s, json!({"tags": ["forest"], "keep": true})), vec![(a0, 5), (b0, 4)]);
        assert_eq!(find(&mut s, json!({"tags": ["forest"], "keep": false})), vec![(a0, 0)]);
        assert_eq!(find(&mut s, json!({"kinds": ["riding", "people"], "minRating": 3})), vec![(b0, 4)]);
        assert_eq!(find(&mut s, json!({"items": [b0]})).len(), 1);
        assert!(find(&mut s, json!({"tags": ["nothing like this"]})).is_empty());
        let r = s.execute("clip.findMoments", json!({"tags": ["forest"]})).unwrap();
        assert!(r["moments"][0]["name"].as_str().is_some() && r["moments"][0]["tags"].is_array());
    }

    #[test]
    fn hostile_reviews_are_errors_or_clamped_and_leave_the_project_alone() {
        let (mut s, a, _) = one_file("rev-hostile");
        let before = s.project.clone();
        let bad = |s: &mut Session, p: Value| s.execute("clip.setReview", p).is_err();
        assert!(bad(&mut s, json!({"item": a.0, "moments": [mom(5.0, 2.0, 3, "jump", &[])]})), "in after out");
        assert!(bad(&mut s, json!({"item": a.0, "moments": [{"in": "NaN", "out": 3.0}]})));
        assert!(bad(&mut s, json!({"item": a.0, "moments": [{"in": 1.0}]})));
        assert!(bad(&mut s, json!({"item": a.0, "moments": [mom(20.0, 30.0, 3, "jump", &[])]})), "wholly outside the file");
        assert!(bad(&mut s, json!({"item": 999_999, "moments": [mom(1.0, 2.0, 3, "jump", &[])]})), "unknown item");
        assert!(bad(&mut s, json!({"item": a.0})));
        let many: Vec<Value> = (0..10_000).map(|k| mom(1.0, 2.0 + f64::from(k % 3), 3, "jump", &[])).collect();
        assert!(bad(&mut s, json!({"item": a.0, "moments": many})), "bounded");
        assert!(Arc::ptr_eq(&before, &s.project), "nothing changed");

        // clamped: out beyond the file, a rating of 99, a kind nobody knows, a flood of long tags
        let tags: Vec<String> = (0..50).map(|k| format!("Tag-{k}-{}", "x".repeat(100))).collect();
        let r = s
            .execute(
                "clip.setReview",
                json!({"item": a.0, "moments": [{"in": 7.0, "out": 100.0, "key": 1e9, "rating": 99, "kind": "Wibble", "desc": "d".repeat(500), "tags": tags}]}),
            )
            .unwrap();
        assert_eq!(r["stored"], 1);
        let got = s.execute("clip.reviews", json!({"items": [a.0]})).unwrap();
        let m = &got["reviews"][0]["moments"][0];
        assert!(m["out"].as_f64().unwrap() <= 8.01 && m["key"].as_f64().unwrap() <= m["out"].as_f64().unwrap());
        assert_eq!((m["rating"].as_u64().unwrap(), m["kind"].as_str().unwrap()), (5, "other"));
        assert!(m["tags"].as_array().unwrap().len() <= 12 && m["tags"].as_array().unwrap().iter().all(|t| t.as_str().unwrap().chars().count() <= 32));
        assert!(m["desc"].as_str().unwrap().chars().count() <= 80);
        assert!(s.execute("clip.findMoments", json!({"tags": 5, "anyTags": "x", "minRating": "high"})).is_ok());
        assert!(s.execute("clip.reviews", json!({"items": [999_999]})).unwrap()["missing"].as_array().unwrap().len() == 1);
    }

    /// The reviews of the two fixture files, as inline moments: the kept ones and a rejected one each.
    fn kept_and_rejected(items: &[ItemId]) -> (Vec<Value>, Vec<(u64, f64, f64)>, Vec<(u64, f64, f64)>) {
        let (a, b) = (items[0].0, items[1].0);
        let mk = |item: u64, m: Value| {
            let mut m = m;
            m["item"] = json!(item);
            m
        };
        let moments = vec![
            mk(a, mom(1.6, 5.0, 5, "jump", &["jump"])),
            mk(a, mom(5.5, 7.8, 3, "scenic", &["lake"])),
            mk(a, mom(0.0, 0.8, 0, "other", &["blurry"])),
            mk(b, mom(3.0, 6.8, 4, "riding", &["trail"])),
            mk(b, mom(0.6, 3.0, 3, "wide", &["establishing", "forest"])),
            mk(b, mom(7.6, 8.0, 0, "other", &["dark"])),
        ];
        let kept = vec![(a, 1.6, 5.0), (a, 5.5, 7.8), (b, 3.0, 6.8), (b, 0.6, 3.0)];
        let rejected = vec![(a, 0.0, 0.8), (b, 7.6, 8.0)];
        (moments, kept, rejected)
    }

    #[test]
    fn a_cut_with_reviews_uses_only_kept_moments_and_the_material_sets_the_length() {
        let (mut s, items, song) = fixture("ctm-reviews", 150);
        let (moments, kept, rejected) = kept_and_rejected(&items);
        let r = s.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "moments": moments, "wait": true})).unwrap();
        assert_eq!(r["material"], true, "{r}");
        let q = sequence_of(&s, &r);
        let v1 = sorted(&q.video_tracks[0].items);
        assert!(!v1.is_empty(), "{r}");
        let inside = |c: &TrackItem, list: &[(u64, f64, f64)], slack: f64| {
            let (a, z) = (c.source_in.seconds(), (c.source_in + c.duration).seconds());
            list.iter().any(|&(i, x, y)| i == c.item.0 && a < y + slack && z > x - slack)
        };
        for c in &v1 {
            assert!(inside(c, &kept, 0.0), "clip from {} s of item {} holds no kept moment", c.source_in.seconds(), c.item.0);
            // reaches at most 0.5 s (and a frame) past the moment it belongs to
            let (a, z) = (c.source_in.seconds(), (c.source_in + c.duration).seconds());
            assert!(
                kept.iter().any(|&(i, x, y)| i == c.item.0 && a >= x - 0.55 && z <= y + 0.55 || i == c.item.0 && a < y && z > x && a >= 0.0),
                "clip {a}..{z}"
            );
            assert!(
                !rejected.iter().any(|&(i, x, y)| i == c.item.0 && c.source_in.seconds() >= x && (c.source_in + c.duration).seconds() <= y),
                "from a rejected moment"
            );
        }
        // no reuse: source ranges of one file do not overlap
        for (k, c) in v1.iter().enumerate() {
            for d in &v1[k + 1..] {
                assert!(c.item != d.item || c.source_in + c.duration <= d.source_in || d.source_in + d.duration <= c.source_in, "material used twice");
            }
        }
        assert!(v1.windows(2).all(|w| w[0].item != w[1].item), "never the same file twice in a row");
        // the length: within the song, the song cut and faded to it
        let length = v1.last().unwrap().end();
        assert!(length.seconds() <= 16.0 + 0.1, "{}", length.seconds());
        assert!(v1.iter().all(|c| c.duration >= Tick::from_seconds_f64(1.5)), "no clip under 1.5 s: {r}");
        let a1 = &q.audio_tracks[0].items;
        assert_eq!(a1[0].duration, length);
        assert!(r["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("(material), song faded")), "{r}");
        assert!(!q.audio_tracks[0].transitions.is_empty(), "the song ends with a fade: {r}");
        // a wide establishing shot opens the edit
        assert_eq!((v1[0].item.0, kept.iter().any(|&(i, x, _)| i == v1[0].item.0 && (v1[0].source_in.seconds() - x).abs() < 1.2)), (items[1].0, true), "{r}");

        // a length asked for wins
        let r = s
            .execute(
                "sequence.cutHighlightsToMusic",
                json!({"items": ids(&items), "music": song.0, "moments": kept_and_rejected(&items).0, "wait": true, "targetSeconds": 12}),
            )
            .unwrap();
        assert_eq!(r["material"], false);
    }

    #[test]
    fn inline_moments_give_the_same_edit_as_a_stored_review() {
        let (mut s1, items1, song1) = fixture("ctm-inline-a", 150);
        let (moments, _, _) = kept_and_rejected(&items1);
        let inline =
            s1.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items1), "music": song1.0, "moments": moments.clone(), "wait": true})).unwrap();
        assert_eq!(s1.project.item(items1[0]).and_then(|i| i.as_media()).map_or(1, |m| m.markers.len()), 0, "inline moments are not stored");

        let (mut s2, items2, song2) = fixture("ctm-inline-b", 150);
        for it in &items2 {
            let own: Vec<Value> = moments.iter().filter(|m| m["item"] == json!(it.0)).cloned().collect();
            s2.execute("clip.setReview", json!({"item": it.0, "moments": own})).unwrap();
        }
        let stored = s2.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items2), "music": song2.0, "wait": true})).unwrap();
        assert_eq!(inline["cuts"], stored["cuts"]);
        assert_eq!(inline["kinds"], stored["kinds"]);
        assert_eq!(inline["length"], stored["length"]);

        // moments of an item that is not in `items` are ignored with a word, not an error
        let r = s2.execute("sequence.cutHighlightsToMusic", json!({"items": [items2[0].0], "music": song2.0, "moments": moments, "wait": true})).unwrap();
        assert!(r["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("ignored")), "{r}");
        // hostile inline moments
        let before = s2.project.clone();
        let bad = json!([{"item": 999_999, "in": 1.0, "out": 2.0}]);
        assert!(s2.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items2), "music": song2.0, "moments": bad, "wait": true})).is_err());
        let flood: Vec<Value> = (0..10_000).map(|_| json!({"item": items2[0].0, "in": 1.0, "out": 2.0})).collect();
        assert!(s2.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items2), "music": song2.0, "moments": flood, "wait": true})).is_err());
        assert!(Arc::ptr_eq(&before, &s2.project));
    }

    #[test]
    fn a_review_that_rejects_everything_makes_no_edit() {
        let (mut s, items, song) = fixture("ctm-allrejected", 150);
        let moments: Vec<Value> = items.iter().map(|i| json!({"item": i.0, "in": 1.0, "out": 4.0, "rating": 0, "keep": false})).collect();
        let sequences = s.project.sequences().count();
        assert!(s.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "moments": moments, "wait": true})).is_err());
        assert_eq!(s.project.sequences().count(), sequences);
    }

    #[test]
    fn candidates_for_a_reviewer_include_a_calm_stretch_and_more_events() {
        let (mut s, items, _) = fixture("ctm-forreview", 150);
        let r = s.execute("clip.findHighlights", json!({"items": ids(&items), "forReview": true, "perClip": 50, "wait": true})).unwrap();
        for it in &items {
            let segs: Vec<&Value> = r["segments"].as_array().unwrap().iter().filter(|g| g["item"] == json!(it.0)).collect();
            assert!(segs.len() <= 7, "perClip is at most 6 events and the calm stretch: {}", segs.len());
            let calm = segs.iter().find(|g| g["kind"] == "scenic").unwrap_or_else(|| panic!("no calm stretch for item {}: {r}", it.0));
            let secs = Tick(calm["end"].as_i64().unwrap() - calm["start"].as_i64().unwrap()).seconds();
            assert!(secs > 3.5, "{secs}");
        }
    }

    pub(super) fn marker_at(s: &mut Session, item: ItemId, name: &str, start: f64, duration: f64) {
        s.edit("Marker", |p, _| {
            let id = filmcraft_project::MarkerId(p.alloc_id());
            if let Some(m) = p.item_mut(item).and_then(|i| i.as_media_mut()) {
                m.markers.push(filmcraft_project::Marker {
                    url: String::new(),
                    author: String::new(),
                    custom_color: None,
                    id,
                    start: Tick::from_seconds_f64(start),
                    duration: Tick::from_seconds_f64(duration),
                    name: name.into(),
                    comment: String::new(),
                    kind: filmcraft_project::MarkerKind::Comment,
                    color: filmcraft_project::Label::Iris,
                });
            }
            Ok(())
        })
        .unwrap();
    }

    fn auto(a: f64, b: f64, rating: u8, kind: &str) -> crate::cut_to_music::reviews::Moment {
        crate::cut_to_music::reviews::Moment {
            in_s: a,
            key_s: (a + b) / 2.0,
            out_s: b,
            rating,
            keep: true,
            kind: kind.into(),
            desc: format!("auto {kind}"),
            tags: vec![kind.into()],
        }
    }

    #[test]
    fn visual_tags_never_override_a_review_and_both_stay_stored() {
        let (mut s, a, _) = one_file("auto-precedence");
        crate::cut_to_music::reviews::store_auto(&mut s, a, &[auto(1.0, 3.0, 4, "jump"), auto(5.0, 7.0, 2, "scenic")]).unwrap();
        let moments = |s: &mut Session| s.execute("clip.reviews", json!({"items": [a.0]})).unwrap()["reviews"][0]["moments"].as_array().unwrap().clone();
        assert_eq!(moments(&mut s).iter().filter(|m| m["source"] == "auto").count(), 2);
        s.execute("clip.setReview", json!({"item": a.0, "moments": [mom(2.0, 4.0, 1, "riding", &[])]})).unwrap();
        let now = moments(&mut s);
        let overlapping_auto = now.iter().filter(|m| m["source"] == "auto" && m["in"].as_f64().unwrap() < 4.0 && m["out"].as_f64().unwrap() > 2.0).count();
        assert_eq!(overlapping_auto, 0, "the review wins where both cover the time: {now:?}");
        assert!(now.iter().any(|m| m["source"] == "auto" && m["kind"] == "scenic") && now.iter().any(|m| m["source"] == "manual"));
        // both are stored: the tags survive a new review, and a review survives new tags
        let stored = |s: &Session, auto: bool| {
            markers(s, a).iter().filter(|m| m.comment.starts_with("cut-to-music:auto:") == auto && m.comment.starts_with("cut-to-music:")).count()
        };
        assert_eq!((stored(&s, true), stored(&s, false)), (2, 1));
        s.execute("clip.setReview", json!({"item": a.0, "moments": [mom(2.0, 4.0, 2, "riding", &[])]})).unwrap();
        crate::cut_to_music::reviews::store_auto(&mut s, a, &[auto(5.0, 7.0, 3, "scenic")]).unwrap();
        assert_eq!((stored(&s, true), stored(&s, false)), (1, 1));
    }

    #[test]
    fn a_marker_of_the_users_is_a_favourite_moment() {
        let (mut s, a, _) = one_file("favourites");
        marker_at(&mut s, a, "Jump over the log", 3.0, 1.0);
        marker_at(&mut s, a, "something", 6.0, 0.0);
        let found = s.execute("clip.findMoments", json!({"tags": ["favourite"]})).unwrap();
        let m = found["moments"].as_array().unwrap();
        assert_eq!(m.len(), 2, "{found}");
        assert!(m.iter().all(|x| x["rating"] == 5 && x["keep"] == true && x["source"] == "favourite"));
        let named = m.iter().find(|x| x["kind"] == "jump").unwrap();
        assert!((named["in"].as_f64().unwrap() - 3.0).abs() < 0.01 && (named["key"].as_f64().unwrap() - 3.5).abs() < 0.01, "{named}");
        let bare = m.iter().find(|x| x["kind"] == "other").unwrap();
        assert!((bare["key"].as_f64().unwrap() - 6.0).abs() < 0.01 && bare["out"].as_f64().unwrap() - bare["in"].as_f64().unwrap() > 2.5, "{bare}");
        // a favourite alone does not stand in for the motion highlights of its file
        let (reviewed, _) = crate::cut_to_music::reviews::combined(&s, a, false);
        assert!(reviewed.iter().all(|m| m.1 == "favourite"));
        assert!(!crate::cut_to_music::reviews::combined(&s, a, false).1);
    }

    #[test]
    fn a_marker_near_a_tagged_jump_takes_the_whole_jump_and_a_lone_marker_keeps_its_spot() {
        let (mut s, a, _) = one_file("favourites-fit");
        crate::cut_to_music::reviews::store_auto(&mut s, a, &[auto(1.0, 4.0, 3, "jump")]).unwrap();
        marker_at(&mut s, a, "geil", 2.2, 0.0);
        marker_at(&mut s, a, "something", 7.0, 0.0);
        let (all, _) = crate::cut_to_music::reviews::combined(&s, a, false);
        let fav: Vec<_> = all.iter().filter(|m| m.1 == "favourite").map(|m| &m.0).collect();
        let near = fav.iter().find(|m| m.key_s < 5.0).unwrap();
        assert!(near.in_s <= 1.0 + 1e-6 && near.out_s >= 4.0 - 1e-6 && near.kind == "jump", "{near:?}");
        let lone = fav.iter().find(|m| m.key_s > 5.0).unwrap();
        assert!(lone.in_s > 4.0 && (lone.key_s - 7.0).abs() < 0.01, "{lone:?}");
        // the tagged jump is not listed a second time beside the favourite
        assert!(!all.iter().any(|m| m.1 == "auto" && m.0.in_s < 4.0));
    }

    #[test]
    fn the_song_dips_under_the_highlight_and_its_own_sound_is_heard() {
        let (mut s, items, song) = fixture("ctm-duck", 150);
        marker_at(&mut s, items[0], "wow", 6.3, 1.0);
        let moments = kept_and_rejected(&items).0;
        let p = json!({"items": ids(&items), "music": song.0, "moments": moments, "wait": true, "endFade": false});
        let r = s.execute("sequence.cutHighlightsToMusic", p.clone()).unwrap();
        let q = sequence_of(&s, &r);
        let level = &q.audio_tracks[0].items[0].effect("volume").unwrap().param("level").unwrap().clone();
        let db = |t: f64| match level.value_at(Tick::from_seconds_f64(t)) {
            ParamValue::Float(f) => f,
            o => panic!("{o:?}"),
        };
        let dip: Vec<f64> = level.keyframes.iter().filter(|k| matches!(k.value, ParamValue::Float(f) if f < -5.0)).map(|k| k.time.seconds()).collect();
        assert!(dip.len() >= 2, "the song is lowered: {:?} {r}", level.keyframes);
        let (from, to) = (dip[0], dip[dip.len() - 1]);
        assert!(db((from + to) / 2.0) < -5.0);
        // the dip is about a second and a half wide and the song is untouched before it
        assert!((to - from - 1.5).abs() < 0.3, "dip from {from} to {to}");
        assert!(db(0.0).abs() < 0.01 && db(from - 0.5).abs() < 0.01, "unchanged before the highlight");
        // the favourite's own sound is at full level, the others stay quiet
        let a2 = sorted(&q.audio_tracks[1].items);
        let loud: Vec<&TrackItem> = a2.iter().filter(|c| level_db(c).abs() < 0.01).collect();
        assert_eq!(loud.len(), 1, "{:?}", a2.iter().map(level_db).collect::<Vec<_>>());
        assert!(loud[0].start.seconds() <= to && loud[0].end().seconds() >= from, "the dip is not under the loud clip");
        // switched off, nothing dips and every clip stays quiet
        let mut off = p;
        off["duck"] = json!(false);
        let r = s.execute("sequence.cutHighlightsToMusic", off).unwrap();
        let q = sequence_of(&s, &r);
        assert!(q.audio_tracks[0].items[0].effect("volume").unwrap().param("level").unwrap().keyframes.is_empty());
        assert!(q.audio_tracks[1].items.iter().all(|c| (level_db(c) + 12.0).abs() < 0.01));
    }

    #[test]
    fn slow_motion_halves_the_speed_of_the_best_jump_and_keeps_the_cuts() {
        let (mut s, items, song) = fixture("ctm-slow", 150);
        let (moments, _, _) = kept_and_rejected(&items);
        let p = json!({"items": ids(&items), "music": song.0, "moments": moments, "wait": true});
        let plain = s.execute("sequence.cutHighlightsToMusic", p.clone()).unwrap();
        let mut slow = p;
        slow["slowMotion"] = json!(1);
        let r = s.execute("sequence.cutHighlightsToMusic", slow).unwrap();
        assert_eq!(plain["cuts"], r["cuts"], "the clips keep their length on the timeline");
        let q = sequence_of(&s, &r);
        let v1 = sorted(&q.video_tracks[0].items);
        let halved: Vec<&TrackItem> = v1.iter().filter(|c| (c.speed - 0.5).abs() < 1e-6).collect();
        assert_eq!(halved.len(), 1, "{r}");
        assert_eq!(halved[0].item, items[0], "the jump is the one in slow motion");
        let normal = sequence_of(&s, &plain);
        let before = sorted(&normal.video_tracks[0].items).into_iter().find(|c| c.start == halved[0].start).unwrap();
        assert_eq!(halved[0].duration, before.duration);
        assert!(halved[0].source_out() - halved[0].source_in < before.duration, "half the footage");
    }

    #[test]
    fn favourites_are_always_in_the_cut() {
        let (mut s, items, song) = fixture("ctm-favourite", 150);
        // the file has no reviewed moment near 6.3 s and its motion highlight is at 2 s
        marker_at(&mut s, items[0], "wow", 6.3, 1.0);
        let moments: Vec<Value> = kept_and_rejected(&items).0.into_iter().filter(|m| m["item"] == json!(items[1].0)).collect();
        let r = s.execute("sequence.cutHighlightsToMusic", json!({"items": ids(&items), "music": song.0, "moments": moments, "wait": true})).unwrap();
        let q = sequence_of(&s, &r);
        let v1 = sorted(&q.video_tracks[0].items);
        let has_favourite = v1.iter().any(|c| c.item == items[0] && c.source_in.seconds() < 7.3 + 0.55 && (c.source_in + c.duration).seconds() > 6.3 - 0.55);
        assert!(has_favourite, "no clip holds the favourite: {r}");
    }
}

// ---------- Snap Cuts to the Beat ----------

mod snap {
    use std::sync::Arc;

    use filmcraft_audio_dsp::remix as dsp;
    use filmcraft_project::{ItemId, TrackItem};
    use filmcraft_time::{Tick, TimeRange};
    use serde_json::{Value, json};

    use crate::Session;
    use crate::commands::{ItemPlacement, place_item};
    use crate::media_test_util::{session_with, tmp_dir};

    const SR: u32 = 48_000;

    /// Two 8 s movies, a 16 s song at 120 BPM and a sequence of three off-beat clips (2.3 s, 1.9 s, 2.2 s).
    pub(super) fn fixture(name: &str) -> (Session, Vec<ItemId>, ItemId, ItemId) {
        let dir = tmp_dir(name);
        let (a, b) = (dir.join("a.mov"), dir.join("b.mov"));
        super::highlights::make_burst_movie(&a, (2.0, 3.5));
        super::highlights::make_burst_movie(&b, (4.5, 6.0));
        let (mut s, items, _) = session_with(&[&a, &b]);
        let (m, _) = dsp::test_music(SR, 120.0, 8, 3);
        let inter: Vec<f32> = (0..m[0].len()).flat_map(|i| [m[0][i], m[1][i]]).collect();
        let song = crate::commands::import_bytes(&mut s, "/song.wav", Arc::<[u8]>::from(crate::previews::write_wav_f32(&inter, SR)), None).unwrap();
        let settings = s.project.resolve_media(items[0]).map(|(_, m, _)| crate::commands::default_seq_settings_for(m)).unwrap();
        let seq = s
            .edit("New Sequence", |pr, st| {
                let id = pr.new_sequence("Mine", settings, 1, 2, None);
                st.active_sequence = Some(id);
                Ok(id)
            })
            .unwrap();
        let v1 = s.project.sequence(seq).unwrap().video_tracks[0].id;
        let mut at = Tick::ZERO;
        for (item, from, len) in [(items[0], 1.0, 2.3), (items[1], 2.0, 1.9), (items[0], 4.0, 2.2)] {
            let (range, dur) = (TimeRange::new(Tick::from_seconds_f64(from), Tick::from_seconds_f64(len)), Tick::from_seconds_f64(len));
            let p = ItemPlacement { item, range, at, vdest: Some(v1), adest: None, insert: false, label: "t", audio_split: None };
            place_item(&mut s, p).unwrap();
            at += dur;
        }
        (s, items, song, seq)
    }

    pub(super) fn v1(s: &Session, id: ItemId) -> Vec<TrackItem> {
        let mut v = s.project.sequence(id).unwrap().video_tracks[0].items.clone();
        v.sort_by_key(|i| i.start);
        v
    }

    /// A sequence with two video tracks: `a` 0..6 s on V1 and `b` 2..3.5 s on V2, plus the song.
    fn layered(name: &str) -> (Session, ItemId, ItemId, Vec<ItemId>) {
        let (mut s, items, song, _) = fixture(name);
        let settings = s.project.resolve_media(items[0]).map(|(_, m, _)| crate::commands::default_seq_settings_for(m)).unwrap();
        let seq = s
            .edit("New Sequence", |pr, st| {
                Ok({
                    let id = pr.new_sequence("Layers", settings, 2, 2, None);
                    st.active_sequence = Some(id);
                    id
                })
            })
            .unwrap();
        let (v1, v2) = {
            let q = s.project.sequence(seq).unwrap();
            (q.video_tracks[0].id, q.video_tracks[1].id)
        };
        for (item, from, len, at, dest) in [(items[0], 1.0, 6.0, 0.0, v1), (items[1], 2.0, 1.5, 2.0, v2)] {
            let range = TimeRange::new(Tick::from_seconds_f64(from), Tick::from_seconds_f64(len));
            let p = ItemPlacement { item, range, at: Tick::from_seconds_f64(at), vdest: Some(dest), adest: None, insert: false, label: "t", audio_split: None };
            place_item(&mut s, p).unwrap();
        }
        (s, seq, song, items)
    }

    #[test]
    fn clips_longer_than_the_song_are_all_kept_and_a_second_snap_does_not_stack_the_name() {
        let (mut s, items, song, seq) = fixture("ctm-snap-long");
        let v1_track = s.project.sequence(seq).unwrap().video_tracks[0].id;
        // 3 × 7 s more after the 6.4 s already there: 27.4 s of clips under a 16 s song
        let mut at = s.project.sequence(seq).unwrap().video_tracks[0].items.iter().map(|c| c.end()).max().unwrap();
        for item in [items[1], items[0], items[1]] {
            let range = TimeRange::new(Tick::from_seconds_f64(0.5), Tick::from_seconds_f64(7.0));
            let p = ItemPlacement { item, range, at, vdest: Some(v1_track), adest: None, insert: false, label: "t", audio_split: None };
            place_item(&mut s, p).unwrap();
            at += Tick::from_seconds_f64(7.0);
        }
        let r = s.execute("sequence.snapCutsToBeat", json!({"sequence": seq.0, "music": song.0})).unwrap();
        let new = ItemId(r["sequence"].as_u64().unwrap());
        assert_eq!(v1(&s, new).len(), v1(&s, seq).len());
        assert!(r["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("longer than the music")), "{r}");
        let a1 = &s.project.sequence(new).unwrap().audio_tracks[0].items;
        assert!(a1.len() > 1 && a1.iter().all(|c| c.item == song), "the song plays again");
        let again = s.execute("sequence.snapCutsToBeat", json!({"sequence": new.0, "music": song.0})).unwrap();
        let name = &s.project.item(ItemId(again["sequence"].as_u64().unwrap())).unwrap().name;
        assert_eq!(name.matches("on the beat").count(), 1, "{name}");
        let first_name = &s.project.item(new).unwrap().name;
        assert_ne!(name, first_name, "every run gets its own name");
        let marks = |id: u64| {
            let q = s.project.sequence(ItemId(id)).unwrap();
            let mut t: Vec<Tick> = q.markers.iter().map(|m| m.start).collect();
            let n = t.len();
            t.dedup();
            (n, t.len(), q.markers.iter().map(|m| m.start).max().unwrap_or(Tick::ZERO))
        };
        let (first, second) = (marks(new.0), marks(again["sequence"].as_u64().unwrap()));
        eprintln!("MARKS first {first:?} second {second:?} src {:?}", marks(seq.0));
        assert_eq!(second.0, second.1, "no two markers on one beat");
    }

    #[test]
    fn without_a_song_the_music_on_a1_is_used_as_it_lies_and_not_repeated_when_long_enough() {
        let (mut s, _, song, seq) = fixture("ctm-snap-a1");
        let a1 = s.project.sequence(seq).unwrap().audio_tracks[0].id;
        // two pieces on A1: the song's second half, then its first half
        for (from, at) in [(8.0, 0.0), (0.0, 8.0)] {
            let range = TimeRange::new(Tick::from_seconds_f64(from), Tick::from_seconds_f64(8.0));
            let p =
                ItemPlacement { item: song, range, at: Tick::from_seconds_f64(at), vdest: None, adest: Some(a1), insert: false, label: "t", audio_split: None };
            place_item(&mut s, p).unwrap();
        }
        let r = s.execute("sequence.snapCutsToBeat", json!({"sequence": seq.0})).unwrap();
        let new = ItemId(r["sequence"].as_u64().unwrap());
        let mut music = s.project.sequence(new).unwrap().audio_tracks[0].items.clone();
        music.sort_by_key(|c| c.start);
        assert!(music[0].source_in >= Tick::from_seconds_f64(7.5), "starts in the piece that lies first on A1");
        assert!(!r["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("longer than the music")), "{r}");
        assert!(s.execute("sequence.snapCutsToBeat", json!({"sequence": new.0 + 1_000})).is_err());
    }

    #[test]
    fn a_clip_on_v2_shows_in_the_copy_between_the_v1_parts() {
        let (mut s, seq, song, items) = layered("ctm-snap-v2");
        let r = s.execute("sequence.snapCutsToBeat", json!({"sequence": seq.0, "music": song.0})).unwrap();
        let now = v1(&s, ItemId(r["sequence"].as_u64().unwrap()));
        let order: Vec<ItemId> = now.iter().map(|c| c.item).collect();
        assert_eq!(order, vec![items[0], items[1], items[0]]);
        assert!(now.windows(2).all(|w| w[0].end() <= w[1].start));
    }

    #[test]
    fn a_slow_clip_stays_slow_and_every_cut_is_on_a_beat() {
        let (mut s, _, song, seq) = fixture("ctm-snap-slow");
        let first = v1(&s, seq)[0].id.0;
        s.execute("clip.speedDuration", json!({"clips": [first], "speed": 50.0, "ripple": true})).unwrap();
        let r = s.execute("sequence.snapCutsToBeat", json!({"sequence": seq.0, "music": song.0})).unwrap();
        let new = ItemId(r["sequence"].as_u64().unwrap());
        let now = v1(&s, new);
        assert!((now[0].speed - 0.5).abs() < 0.02, "speed {}", now[0].speed);
        let rate = s.project.sequence(new).unwrap().settings.frame_rate;
        let beats: Vec<Tick> =
            s.execute("clip.beatAnalysis", json!({"item": song.0})).unwrap()["beats"].as_array().unwrap().iter().map(|v| Tick(v.as_i64().unwrap())).collect();
        let edges: Vec<Tick> = beats.iter().map(|&b| rate.snap(b) - rate.snap(beats[0])).collect();
        let frame = Tick::from_seconds_f64(1.0 / rate.as_f64());
        for c in &now {
            for t in [c.start, c.end()] {
                assert!(edges.iter().any(|e| (*e - t).0.abs() <= frame.0), "cut {} is not on a beat", t.seconds());
            }
        }
        // a marker on each beat, for hand trims to snap to
        let marks: Vec<Tick> = s.project.sequence(new).unwrap().markers.iter().map(|m| m.start).collect();
        assert!(marks.len() > now.len() && now.iter().all(|c| marks.iter().any(|m| (*m - c.start).0.abs() <= frame.0)), "{} markers", marks.len());
    }

    #[test]
    fn the_copy_has_the_same_clips_on_the_beats_in_one_undo_step_and_the_original_stays() {
        let (mut s, _, song, seq) = fixture("ctm-snap");
        let before = format!("{:?}", s.project.sequence(seq).unwrap());
        let sequences = s.project.sequences().count();
        let steps = s.history.undo.len();
        let r = s.execute("sequence.snapCutsToBeat", json!({"sequence": seq.0, "music": song.0})).unwrap();
        let new = ItemId(r["sequence"].as_u64().unwrap());
        assert_ne!(new, seq);
        assert_eq!(format!("{:?}", s.project.sequence(seq).unwrap()), before, "the original is untouched");
        assert_eq!(s.project.sequences().count(), sequences + 1);
        assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
        assert_eq!(s.state.active_sequence, Some(new));
        assert_eq!(s.project.item(new).unwrap().name, "Mine - on the beat");

        let (old, now) = (v1(&s, seq), v1(&s, new));
        assert_eq!(now.len(), old.len());
        assert_eq!(r["clips"].as_u64().unwrap() as usize, now.len());
        assert_eq!(now.iter().map(|c| c.item).collect::<Vec<_>>(), old.iter().map(|c| c.item).collect::<Vec<_>>());
        let rate = s.project.sequence(new).unwrap().settings.frame_rate;
        let beats: Vec<Tick> =
            s.execute("clip.beatAnalysis", json!({"item": song.0})).unwrap()["beats"].as_array().unwrap().iter().map(|v| Tick(v.as_i64().unwrap())).collect();
        let edges: Vec<Tick> = beats.iter().map(|&b| rate.snap(b) - rate.snap(beats[0])).collect();
        let frame = Tick::from_seconds_f64(1.0 / rate.as_f64());
        let beat = Tick::from_seconds_f64(0.5);
        assert_eq!(now[0].start, Tick::ZERO);
        for (c, o) in now.iter().zip(&old) {
            for t in [c.start, c.end()] {
                assert!(edges.iter().any(|e| (*e - t).0.abs() <= frame.0), "cut {} is not on a beat", t.seconds());
            }
            assert!((c.duration - o.duration).0.abs() <= beat.0 + frame.0, "changed by more than a beat");
        }
        for w in now.windows(2) {
            assert_eq!(w[0].end(), w[1].start);
        }
        assert_eq!(s.project.sequence(new).unwrap().audio_tracks[0].items[0].item, song);
        assert_eq!(s.project.sequence(new).unwrap().audio_tracks[1].items.len(), now.len());

        s.execute("edit.undo", json!({})).unwrap();
        assert!(s.project.item(new).is_none());
        assert_eq!(s.project.sequences().count(), sequences);
    }

    #[test]
    fn hostile_input_is_refused_and_leaves_the_project_alone() {
        let (mut s, items, song, seq) = fixture("ctm-snap-bad");
        let empty = s
            .edit("New Sequence", |pr, _| {
                let settings = pr.sequence(seq).unwrap().settings.clone();
                Ok(pr.new_sequence("Empty", settings, 1, 2, None))
            })
            .unwrap();
        let before = s.project.clone();
        let steps = s.history.undo.len();
        let bad: Vec<Value> = vec![
            json!({"music": song.0, "sequence": 9_999_999}),
            json!({"music": 9_999_999, "sequence": seq.0}),
            json!({"music": items[0].0, "sequence": seq.0}),
            json!({"sequence": seq.0}),
            json!({"music": "no/such/song.wav", "sequence": seq.0}),
            json!({"music": song.0, "sequence": empty.0}),
            json!({"music": song.0, "sequence": "x"}),
            json!({"music": [1, 2], "sequence": seq.0}),
        ];
        for p in bad {
            assert!(s.execute("sequence.snapCutsToBeat", p.clone()).is_err(), "{p}");
        }
        assert!(Arc::ptr_eq(&before, &s.project));
        assert_eq!(s.history.undo.len(), steps);
    }
}

// ---------- Insert Marked Clips ----------

mod insert {
    use std::sync::Arc;

    use filmcraft_project::ItemId;
    use filmcraft_time::Tick;
    use serde_json::{Value, json};

    use super::cut::marker_at;
    use super::snap::{fixture, v1};

    const CMD: &str = "sequence.insertMarkedClips";

    #[test]
    fn a_marked_moment_that_is_not_in_the_timeline_goes_between_its_neighbours_in_time() {
        let (mut s, items, _, seq) = fixture("ctm-ins");
        // `a` is shown from 1.0 and from 4.0; the marked moment lies between the two
        marker_at(&mut s, items[0], "view", 3.35, 0.6);
        let before = format!("{:?}", s.project.sequence(seq).unwrap());
        let r = s.execute(CMD, json!({"sequence": seq.0, "snap": false})).unwrap();
        let new = ItemId(r["sequence"].as_u64().unwrap());
        assert_eq!(r["inserted"], 1, "{r}");
        assert_eq!(s.project.item(new).unwrap().name, "Mine - with marked clips");
        let now = v1(&s, new);
        assert_eq!(now.iter().map(|c| c.item).collect::<Vec<_>>(), vec![items[0], items[0], items[1], items[0]]);
        assert!(now[1].source_in > now[0].source_in && now[1].source_in < now[3].source_in);
        assert!((now[1].source_in.seconds() - 3.35).abs() < 0.05, "{}", now[1].source_in.seconds());
        assert_eq!(now[0].source_in, v1(&s, seq)[0].source_in, "the user's clip keeps its source range");
        assert_eq!(now[0].start, Tick::ZERO);
        for w in now.windows(2) {
            assert_eq!(w[0].end(), w[1].start, "gap-free");
        }
        assert_eq!(format!("{:?}", s.project.sequence(seq).unwrap()), before, "the original is unchanged");
        assert_eq!(s.state.active_sequence, Some(new));
    }

    #[test]
    fn a_moment_that_is_already_in_the_timeline_is_not_added_again() {
        let (mut s, items, _, seq) = fixture("ctm-ins-dup");
        marker_at(&mut s, items[0], "in", 2.0, 0.6);
        let steps = s.history.undo.len();
        assert!(s.execute(CMD, json!({"sequence": seq.0, "snap": false})).is_err());
        assert_eq!(s.history.undo.len(), steps);
        marker_at(&mut s, items[1], "new", 6.0, 0.8);
        let r = s.execute(CMD, json!({"sequence": seq.0, "snap": false})).unwrap();
        assert_eq!(r["inserted"], 1, "{r}");
        assert_eq!(v1(&s, ItemId(r["sequence"].as_u64().unwrap())).len(), 4);
    }

    #[test]
    fn it_is_one_undo_step_also_with_the_cuts_on_the_beat() {
        let (mut s, items, song, seq) = fixture("ctm-ins-undo");
        marker_at(&mut s, items[1], "new", 6.0, 0.8);
        let (sequences, steps) = (s.project.sequences().count(), s.history.undo.len());
        let r = s.execute(CMD, json!({"sequence": seq.0, "music": song.0})).unwrap();
        let new = ItemId(r["sequence"].as_u64().unwrap());
        assert_eq!(s.history.undo.len(), steps + 1);
        assert_eq!(s.project.sequence(new).unwrap().audio_tracks[0].items[0].item, song);
        assert_eq!(r["clips"], 4);
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(s.project.sequences().count(), sequences);
    }

    #[test]
    fn hostile_parameters_leave_the_project_alone() {
        let (mut s, items, song, seq) = fixture("ctm-ins-bad");
        marker_at(&mut s, items[1], "new", 6.0, 0.8);
        let before = s.project.clone();
        let steps = s.history.undo.len();
        let bad: Vec<Value> = vec![
            json!({"sequence": 9_999_999}),
            json!({"sequence": "x"}),
            json!({"sequence": seq.0, "items": "a"}),
            json!({"sequence": seq.0, "items": [9_999_999]}),
            json!({"sequence": seq.0, "items": [-1]}),
            json!({"sequence": seq.0, "items": [song.0]}),
            json!({"sequence": seq.0, "snap": "yes"}),
            json!({"sequence": seq.0, "music": 9_999_999}),
            json!({"sequence": seq.0, "music": items[0].0}),
            json!({"sequence": seq.0, "music": "no/such/song.wav"}),
            json!({"sequence": seq.0, "music": [1, 2]}),
        ];
        for p in bad {
            assert!(s.execute(CMD, p.clone()).is_err(), "{p}");
        }
        assert!(Arc::ptr_eq(&before, &s.project));
        assert_eq!(s.history.undo.len(), steps);
    }
}

mod reframe {
    use std::sync::Arc;

    use filmcraft_project::ItemId;
    use serde_json::{Value, json};

    use super::snap::fixture;
    use crate::Session;

    /// The fixture's sequence "Mine" made portrait (360x640), so its landscape clips must be cropped.
    fn portrait(name: &str) -> (Session, ItemId) {
        let (mut s, _, _, seq) = fixture(name);
        s.edit("portrait", |pr, _| {
            let q = pr.sequence_mut(seq).ok_or(crate::EngineError::NoSequence)?;
            q.settings.width = 360;
            q.settings.height = 640;
            Ok(())
        })
        .unwrap();
        (s, seq)
    }

    fn dump(s: &Session, seq: ItemId) -> String {
        format!("{:?}", s.project.sequence(seq))
    }

    fn video_clips(s: &Session, seq: ItemId) -> usize {
        s.project.sequence(seq).map_or(0, |q| q.video_tracks.iter().map(|t| t.items.len()).sum())
    }

    #[test]
    fn a_landscape_clip_in_a_portrait_sequence_covers_the_frame_and_the_window_stays_inside() {
        let (mut s, seq) = portrait("reframe-cover");
        // nothing selected: every clip of the sequence is reframed (a selection would limit it to those clips)
        s.state.selection.clear();
        let before = dump(&s, seq);
        let steps = s.history.undo.len();
        let r = s.execute("clip.reframeFollow", json!({"wait": true, "everySeconds": 0.5})).unwrap();
        let copy = ItemId(r["sequence"].as_u64().unwrap());
        assert_ne!(copy, seq);
        assert_eq!(dump(&s, seq), before, "the original is untouched");
        assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
        assert!(s.project.item(copy).unwrap().name.ends_with(" - reframed"));
        assert_eq!(s.state.active_sequence, Some(copy));
        let q = s.project.sequence(copy).unwrap();
        assert!(r["clips"].as_u64().unwrap() >= 3, "{r}");
        for c in q.video_tracks.iter().flat_map(|t| t.items.iter()) {
            let v = s.project.item(c.item).unwrap().as_media().unwrap().info.video.clone().unwrap();
            let (w, h) = (f64::from(v.width), f64::from(v.height));
            let m = c.effect("motion").unwrap();
            let scale = m.param("scale").unwrap().value.as_f64().unwrap();
            let k = scale / 100.0;
            assert!(w * k >= 360.0 - 1e-6 && h * k >= 640.0 - 1e-6, "{scale} does not cover");
            let pos = m.param("position").unwrap();
            let mut seen = vec![pos.value.as_vec2().unwrap()];
            seen.extend(pos.keyframes.iter().map(|k| k.value.as_vec2().unwrap()));
            for p in seen {
                assert!(p.x - w * k / 2.0 <= 1e-6 && p.x + w * k / 2.0 >= 360.0 - 1e-6, "{p:?} leaves the frame");
                assert!(p.y - h * k / 2.0 <= 1e-6 && p.y + h * k / 2.0 >= 640.0 - 1e-6, "{p:?} leaves the frame");
            }
            assert!(!c.scale_to_frame);
        }
        s.execute("edit.undo", json!({})).unwrap();
        assert!(s.project.item(copy).is_none(), "undo removes the copy");
        assert_eq!(dump(&s, seq), before);
    }

    #[test]
    fn nothing_to_reframe_is_refused_and_changes_nothing() {
        let (mut s, _, _, seq) = fixture("reframe-same");
        let (before, project) = (dump(&s, seq), s.project.clone());
        let e = s.execute("clip.reframeFollow", json!({"wait": true})).unwrap_err().to_string();
        assert!(e.contains("no clip needs reframing"), "{e}");
        assert!(Arc::ptr_eq(&project, &s.project));
        assert_eq!(dump(&s, seq), before);
    }

    #[test]
    fn make_vertical_copies_the_sequence_at_1080_by_1920_in_one_undo_step() {
        let (mut s, seq) = portrait("reframe-vertical");
        let before = dump(&s, seq);
        let steps = s.history.undo.len();
        let rate = s.project.sequence(seq).unwrap().settings.frame_rate;
        let r = s.execute("sequence.makeVertical", json!({"wait": true, "everySeconds": 0.5})).unwrap();
        let copy = ItemId(r["sequence"].as_u64().unwrap());
        assert_eq!(dump(&s, seq), before, "the original is untouched");
        assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
        let (a, b) = (s.project.sequence(seq).unwrap(), s.project.sequence(copy).unwrap());
        assert_eq!((b.settings.width, b.settings.height), (1080, 1920));
        assert_eq!(b.settings.frame_rate, rate);
        assert_eq!(video_clips(&s, copy), video_clips(&s, seq));
        assert_eq!(b.audio_tracks.len(), a.audio_tracks.len());
        assert_eq!(b.audio_tracks.iter().map(|t| t.items.len()).sum::<usize>(), a.audio_tracks.iter().map(|t| t.items.len()).sum::<usize>());
        let base = s.project.item(seq).unwrap().name.clone();
        assert_eq!(s.project.item(copy).unwrap().name, format!("{base}_Hochformat"));
        // a second run gets its own copy; a copy of the copy does not stack the ending
        let r2 = s.execute("sequence.makeVertical", json!({"wait": true})).unwrap();
        assert_eq!(s.project.item(ItemId(r2["sequence"].as_u64().unwrap())).unwrap().name, format!("{base}_Hochformat 2"));
        let r3 = s.execute("sequence.makeVertical", json!({"wait": true, "sequence": copy.0})).unwrap();
        assert_eq!(s.project.item(ItemId(r3["sequence"].as_u64().unwrap())).unwrap().name, format!("{base}_Hochformat 3"));
    }

    #[test]
    fn without_wait_the_copy_arrives_from_the_poll() {
        let (mut s, seq) = portrait("reframe-poll");
        let n = s.project.items.len();
        let r = s.execute("sequence.makeVertical", json!({})).unwrap();
        assert_eq!(r["pending"], true);
        assert_eq!(s.project.items.len(), n, "nothing before the job has finished");
        for _ in 0..600 {
            super::super::poll(&mut s);
            if s.project.items.len() > n {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert_eq!(s.project.items.len(), n + 1);
        assert_eq!(video_clips(&s, s.state.active_sequence.unwrap()), video_clips(&s, seq));
    }

    #[test]
    fn hostile_parameters_leave_the_project_unchanged() {
        let (mut s, seq) = portrait("reframe-hostile");
        let (project, before) = (s.project.clone(), dump(&s, seq));
        let steps = s.history.undo.len();
        let bad: [Value; 9] = [
            json!({"sequence": 999_999}),
            json!({"sequence": "x"}),
            json!({"everySeconds": -1}),
            json!({"everySeconds": 1e9}),
            json!({"everySeconds": "fast"}),
            json!({"wait": "yes"}),
            json!({"clips": [123_456_789]}),
            json!({"clips": "a"}),
            json!([1, 2]),
        ];
        for p in bad {
            for cmd in ["clip.reframeFollow", "sequence.makeVertical"] {
                if cmd == "sequence.makeVertical" && p.get("clips").is_some() {
                    continue;
                }
                assert!(s.execute(cmd, p.clone()).is_err(), "{cmd} {p}");
            }
        }
        assert!(s.execute("sequence.makeVertical", json!({"name": 5})).is_err());
        assert!(Arc::ptr_eq(&project, &s.project));
        assert_eq!(dump(&s, seq), before);
        assert_eq!(s.history.undo.len(), steps);
    }
}
