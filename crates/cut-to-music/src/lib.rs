//! Cut Highlights to Music (layer L2, pure, `wasm32` clean): the maths behind
//! Sequence ▸ Cut Highlights to Music…
//!
//! * [`beats`] — beats, bars and energy sections of a song (on top of `filmcraft_audio_dsp::remix`).
//! * [`follow`] — where the rider is along one axis, for the crop window that follows them.
//! * [`highlights`] — per-window action scores of video clips from reduced frames and audio levels.
//! * [`plan`] — beat-aligned placement of highlight segments on a song.
//! * [`snap`] — snaps the cuts of a finished timeline onto the beats.
//!
//! This is a local feature kept outside upstream files; see `plan/cut-to-music/UPDATE.md`.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable))]

pub mod beats;
pub mod follow;
pub mod highlights;
pub mod plan;
pub mod snap;
pub mod vision;
