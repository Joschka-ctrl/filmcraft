//! Sequence ▸ Insert Marked Clips…: adds every marked moment (the user's markers on media items) the open
//! sequence lacks, in time order, to a copy of it. Runs `sequence.insertMarkedClips`; the original is not touched.
//!
//! The dialog stays open with the result; Esc closes it and Enter presses Insert. The form's rows are
//! `insertMarked.<row>`: `song` (empty: the song on A1) and `snap`.
// local:cut-to-music

use craft::ui::contract::Bind;
use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog, Param, ParamDialog, ParamKind, ParamResult};
use serde_json::{Value, json};

use super::command_forms::{self, Accepted, FormOwner};
use crate::FilmcraftApp;

const KEY: &str = "insertMarked";

struct Owner;

impl FormOwner for Owner {
    fn accept(&mut self, app: &mut FilmcraftApp, _: &egui::Context, result: &ParamResult) -> Accepted {
        let fields = &result.fields;
        let snap = fields.bool("snap").unwrap_or(true);
        let mut params = json!({"snap": snap});
        if let Ok(id) = fields.text("song").unwrap_or_default().trim().parse::<u64>() {
            params["music"] = json!(id);
        }
        if let Some(id) = app.session.state.active_sequence {
            params["sequence"] = json!(id.0);
        }
        match app.session.execute("sequence.insertMarkedClips", params) {
            Ok(v) => {
                app.ui.status = tl!("Insert Marked Clips: the sequence is ready").into();
                Accepted::KeepOpen(result_text(&v))
            }
            Err(e) => Accepted::Refused(e.to_string()),
        }
    }
}

/// "3 marked clips added, 12 clips, 45.3 s" and the warnings, one to a line.
fn result_text(r: &Value) -> String {
    let inserted = r["inserted"].as_u64().unwrap_or(0);
    let clips = r["clips"].as_u64().unwrap_or(0);
    let seconds = filmcraft_time::Tick(r["length"].as_i64().unwrap_or(0)).seconds();
    let mut text = tlf!("Done: {inserted} marked clips added, {clips} clips, {seconds} s", inserted, clips, seconds = format!("{seconds:.1}"));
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
            Param::new("snap", tl!("Snap the cuts to the beat afterwards"), ParamKind::bool(true)).not_remembered(),
            Param::new("song", tl!("Song in the project"), ParamKind::choice(songs.clone(), Some(String::new()))).not_remembered(),
        ];
        ParamDialog::new(KEY, tl!("Insert Marked Clips"), rows).ok_label(tl!("Insert").into()).accent_ok(true).values(Bind::bound(fields))
    });
    form.set_notes(vec![tlf!("A copy of the sequence \"{name}\" is made; the original stays as it is.", name = seq_name).into()]);
    command_forms::open(app, ctx, form, Box::new(Owner))
}
