//! Sequence ▸ Cut Highlights to Music…: pick footage folders and a song, press Cut. Runs
//! `sequence.cutHighlightsToMusicFrom` (import what is missing, tag the clips, cut them to the beat) and adds the
//! new sequence to the open project; nothing is saved.
//!
//! When the clips must be tagged first the dialog closes and the work goes on in the background (the job shows in the
//! status bar, where it can be stopped); the engine makes the cut when the tags are in and announces it in a toast.
//! When nothing needs tagging the cut is made at once and the dialog stays open with the clip count, the length and
//! the warnings; Esc closes it. Enter in a field presses Cut. The form's rows are
//! `cutToMusic.<row>`: `folder1`..`folder3`, `song`, `songFile`, `slowMotion`, `duck`.
// local:cut-to-music

use craft::ui::contract::Bind;
use craft::ui::patterns::form_dialogs::{DialogFields, HostedParamDialog, Param, ParamDialog, ParamKind, ParamResult};
use craft::ui::runtime::requests::PathKind;
use serde_json::{Value, json};

use super::command_forms::{self, Accepted, FormOwner};
use crate::FilmcraftApp;

const KEY: &str = "cutToMusic";
const FOLDER_ROWS: usize = 3;
const SONG_TYPES: [&str; 8] = ["mp3", "wav", "flac", "m4a", "aac", "ogg", "opus", "aif"];

#[derive(Default)]
struct Owner;

impl FormOwner for Owner {
    fn accept(&mut self, app: &mut FilmcraftApp, _: &egui::Context, result: &ParamResult) -> Accepted {
        let fields = &result.fields;
        let folders: Vec<String> =
            (1..=FOLDER_ROWS).filter_map(|n| fields.text(&format!("folder{n}")).map(str::trim).filter(|t| !t.is_empty()).map(str::to_owned)).collect();
        let chosen = fields.text("song").unwrap_or_default().trim().to_owned();
        let file = fields.text("songFile").map(str::trim).unwrap_or_default().to_owned();
        let music = match (chosen.parse::<u64>(), file.is_empty()) {
            (_, false) => json!(file),
            (Ok(id), true) => json!(id),
            _ => return Accepted::Refused(tl!("Choose a song").into()),
        };
        let mut p = json!({
            "music": music,
            "slowMotion": fields.number("slowMotion").unwrap_or(0.0).clamp(0.0, 3.0) as u64,
            "duck": fields.bool("duck").unwrap_or(false),
        });
        if !folders.is_empty() {
            p["folders"] = json!(folders);
        }
        match app.session.execute("sequence.cutHighlightsToMusicFrom", p) {
            // the clips are looked at in the background: the dialog closes and the app stays free; the engine makes
            // the cut when the tags are in and says so in a toast (the job shows, and stops, in the status bar)
            Ok(v) if v["pending"] == true => {
                app.ui.status = tl!("Cut Highlights to Music: looking at the clips in the background; the new sequence opens when it is ready").into();
                Accepted::Close
            }
            Ok(v) => {
                app.ui.status = tl!("Cut Highlights to Music: the sequence is ready").into();
                Accepted::KeepOpen(result_text(&v))
            }
            Err(e) => Accepted::Refused(e.to_string()),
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
    let mut songs: Vec<_> = vec![(String::new(), tl!("Use the song file below").into())];
    for (id, item) in &app.session.project.items {
        if item.as_media().is_some() && item.has_audio() && !item.has_video() {
            songs.push((id.0.to_string(), item.name.clone().into()));
        }
    }
    let form = HostedParamDialog::new(ctx, KEY, DialogFields::new(), move |fields| {
        let mut rows: Vec<Param> = (1..=FOLDER_ROWS)
            .map(|n| Param::new(format!("folder{n}"), tlf!("Footage folder {n}", n), ParamKind::text("")).browse(PathKind::Folder).not_remembered())
            .collect();
        rows.push(Param::new("song", tl!("Song in the project"), ParamKind::choice(songs.clone(), Some(String::new()))).not_remembered());
        rows.push(Param::new("songFile", tl!("Song file"), ParamKind::text("")).browse(PathKind::open_file(&SONG_TYPES)).not_remembered());
        rows.push(Param::number("slowMotion", tl!("Slow motion clips (0 to 3)"), 0.0, 1.0, 0).bounds(Some(0.0), Some(3.0)).not_remembered());
        rows.push(Param::new("duck", tl!("Duck music under the best clip"), ParamKind::bool(false)).not_remembered());
        ParamDialog::new(KEY, tl!("Cut Highlights to Music"), rows).ok_label(tl!("Start Cutting").into()).accent_ok(true).values(Bind::bound(fields))
    });
    command_forms::open(app, ctx, form, Box::new(Owner))
}
