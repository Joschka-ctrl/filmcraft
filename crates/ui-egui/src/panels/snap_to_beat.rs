//! Sequence ▸ Snap Cuts to the Beat…: pick a song for the open sequence and press Snap. Runs
//! `sequence.snapCutsToBeat` (a copy of the sequence whose cuts lie on the beat); the original is not touched.
//!
//! The clips are tagged first (`clip.autoTag`, the flights come from the tags) unless the box is cleared; the OK
//! stays held while that runs. When the copy is made the dialog stays open with the clip count, the length and the
//! warnings; Esc closes it and Enter presses Snap. The form's rows are `snapToBeat.<row>`: `song`, `songFile`, `tag`.
// local:cut-to-music

use std::sync::atomic::Ordering;

use craft::ui::contract::Bind;
use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::requests::PathKind;
use serde_json::{Value, json};

use super::command_forms::{self, Accepted, ActionDone, FormOwner};
use crate::FilmcraftApp;

const KEY: &str = "snapToBeat";
const SONG_TYPES: [&str; 8] = ["mp3", "wav", "flac", "m4a", "aac", "ogg", "opus", "aif"];

#[derive(Default)]
struct Owner {
    /// The tagging job and the snap parameters while the snap waits for it.
    waiting: Option<(u64, Value, Vec<u64>)>,
}

impl FormOwner for Owner {
    fn each_pass(&mut self, app: &mut FilmcraftApp, _: &egui::Context, form: &mut HostedParamDialog) -> ActionDone {
        let Some((job, _, _)) = &self.waiting else { return ActionDone::Stay };
        let running =
            app.session.jobs.iter().find(|j| j.id == *job).map(|j| (!j.progress.finished.load(Ordering::Relaxed), f64::from(j.progress.fraction()) * 100.0));
        if let Some((true, percent)) = running {
            form.set_notes(vec![tlf!("Looking at the clips… {percent}%", percent = format!("{percent:.0}")).into()]);
            return ActionDone::Stay;
        }
        let Some((_, params, items)) = self.waiting.take() else { return ActionDone::Stay };
        // the embeddings are cached by now: this stores the tags if the tagging's own poll has not yet
        let done = app
            .session
            .execute("clip.autoTag", json!({"items": items, "everySeconds": 0.5, "wait": true}))
            .and_then(|_| app.session.execute("sequence.snapCutsToBeat", params));
        match done {
            Ok(v) => {
                form.withdraw_ok();
                form.set_notes(vec![result_text(&v).into()]);
                app.ui.status = tl!("Snap Cuts to the Beat: the sequence is ready").into();
            }
            Err(e) => form.answer_ok(Err(e.to_string().into())),
        }
        ActionDone::Stay
    }

    fn accept(&mut self, app: &mut FilmcraftApp, _: &egui::Context, result: &ParamResult) -> Accepted {
        let fields = &result.fields;
        let chosen = fields.text("song").unwrap_or_default().trim().to_owned();
        let file = fields.text("songFile").map(str::trim).unwrap_or_default().to_owned();
        // nothing chosen: the music on A1 as it lies
        let mut params = json!({});
        match (chosen.parse::<u64>(), file.is_empty()) {
            (_, false) => params["music"] = json!(file),
            (Ok(id), true) => params["music"] = json!(id),
            _ => {}
        }
        let mut items: Vec<u64> = Vec::new();
        if let Some(seq) = app.session.active_sequence()
            && let Some(track) = seq.video_tracks.first()
        {
            items = track.items.iter().map(|c| c.item.0).collect();
            items.sort_unstable();
            items.dedup();
        }
        if let Some(id) = app.session.state.active_sequence {
            params["sequence"] = json!(id.0);
        }
        if fields.bool("tag").unwrap_or(true) && !items.is_empty() {
            match app.session.execute("clip.autoTag", json!({"items": items, "everySeconds": 0.5, "wait": false})) {
                Ok(v) if v["pending"] == true => {
                    if let Some(job) = v["job"].as_u64() {
                        self.waiting = Some((job, params, items));
                        return Accepted::Later;
                    }
                }
                Ok(_) => {}
                Err(e) => return Accepted::Refused(e.to_string()),
            }
        }
        match app.session.execute("sequence.snapCutsToBeat", params) {
            Ok(v) => {
                app.ui.status = tl!("Snap Cuts to the Beat: the sequence is ready").into();
                Accepted::KeepOpen(result_text(&v))
            }
            Err(e) => Accepted::Refused(e.to_string()),
        }
    }

    fn closed(&mut self, app: &mut FilmcraftApp, _ok: bool) {
        // Cancel or Esc while the clips are tagged: stop the job; nothing is snapped
        if let Some((job, _, _)) = self.waiting.take() {
            let _ = app.session.execute("jobs.cancel", json!({"job": job}));
        }
    }
}

/// "12 clips, 45.3 s" and the warnings, one to a line.
fn result_text(r: &Value) -> String {
    let clips = r["clips"].as_u64().unwrap_or(0);
    let seconds = filmcraft_time::Tick(r["length"].as_i64().unwrap_or(0)).seconds();
    let mut text = tlf!("Done: {clips} clips, {seconds} s", clips, seconds = format!("{seconds:.1}"));
    for w in r["warnings"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        text.push('\n');
        text.push_str(w);
    }
    text
}

/// Open the dialog.
pub fn open(app: &mut FilmcraftApp, ctx: &egui::Context) -> Result<Value, String> {
    let Some(seq_id) = app.session.state.active_sequence else {
        return Err("no sequence is open".into());
    };
    let seq_name = app.session.project.item(seq_id).map_or_else(String::new, |i| i.name.clone());
    let mut songs: Vec<_> = vec![(String::new(), tl!("Use the song on A1").into())];
    for (id, item) in &app.session.project.items {
        if item.as_media().is_some() && item.has_audio() && !item.has_video() {
            songs.push((id.0.to_string(), item.name.clone().into()));
        }
    }
    let mut form = HostedParamDialog::new(ctx, KEY, DialogFields::new(), move |fields| {
        let rows = vec![
            Param::new("song", tl!("Song in the project"), ParamKind::choice(songs.clone(), Some(String::new()))).not_remembered(),
            Param::new("songFile", tl!("Song file"), ParamKind::text("")).browse(PathKind::open_file(&SONG_TYPES)).not_remembered(),
            Param::new("tag", tl!("Tag the clips first"), ParamKind::bool(true)).not_remembered(),
        ];
        ParamDialog::new(KEY, tl!("Snap Cuts to the Beat"), rows).ok_label(tl!("Snap").into()).accent_ok(true).values(Bind::bound(fields))
    });
    form.set_notes(vec![tlf!("A copy of the sequence \"{name}\" is made; the original stays as it is.", name = seq_name).into()]);
    command_forms::open(app, ctx, form, Box::new(Owner::default()))
}
