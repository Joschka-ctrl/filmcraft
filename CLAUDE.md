# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

The rules and repository facts above come from `AGENTS.md`, which you MUST NOT edit (it is a synced copy). What follows adds working notes and does not repeat it.

## Commands

```sh
cargo run -p filmcraft -- --control 9886         # desktop app with the JSON-lines control channel (docs/control-protocol.md)
cargo build --release -p filmcraft-cli           # CLI / MCP server into target/release/
cargo xtask ci                                   # every gate: fmt, clippy, tests (nextest if installed), layers, assets, wasm
cargo xtask layers | wasm | assets | fixtures    # single gates; fixtures writes ffmpeg-made media to target/fixtures/
cargo nextest run -p filmcraft-engine            # one crate (nextest skips doctests: cargo test -p <crate> --doc)
cargo test -p filmcraft-codecs --test it mxf_oracle::   # one integration-test module (tests/it/<module>.rs)
cargo test -p filmcraft-engine some_test_name     # one test by name filter
```

- ffmpeg/ffprobe "oracle" tests skip silently when ffmpeg is missing; CI sets `FILMCRAFT_REQUIRE_ORACLES=1` so they fail instead. Say in a PR whether they actually ran.
- `perf_*` tests are `#[ignore]`d benchmarks; run them with `--ignored` only on purpose.
- Several UI tests write screenshots when `FILMCRAFT_UI_SHOTS=<dir>` or `FILMCRAFT_UI_SNAPSHOT_DIR=<dir>` is set (`docs/testing.md` §1).
- Windows: the `filmcraft-ui-egui` integration tests need nextest or a 16 MiB `RUST_MIN_STACK` in a child shell (`docs/testing.md`); don't put that override in `.cargo/config.toml`.
- Don't commit `*.proptest-regressions`; turn a failing generated case into a named test.

## Architecture in brief

Read `docs/architecture.md` before structural work; these are the parts that span many files.

- **Layers.** L0 foundation/codecs → L1 frame/media/project/audio-dsp/text → L2 edit/codecs/interchange/captions/tts → L3 render/gpu/export/scopes → L4 engine → L5 ui-egui/automation/platform → L6 apps. The layer table and the allowed same-layer edges are `LAYERS` / `SAME_LAYER` in `xtask/src/main.rs`; a new crate fails `cargo xtask layers` until it is added there. Everything up to L4 plus `ui-egui` must compile for `wasm32-unknown-unknown` (`apps/filmcraft-web`, `docs/web.md`).
- **Project model** (`crates/project`): `Project` holds a bin tree and a flat `ItemId → ProjectItem` map; sequences hold tracks of non-overlapping `TrackItem`s, each with `EffectInstance`s (intrinsic Motion/Opacity/Volume first) and masks. Projects are shared via `Arc` and cloned structurally.
- **Commands** (`crates/engine/src/commands.rs`): every action is a `CommandSpec` registered with `cmd!` (mutating) or `query!` (read-only), with ids following the menus (`sequence.addEdit`, `clip.*`, `effects.*`). Mutations go through `Session::edit` / `Session::edit_sequence`, which snapshot the old `Arc<Project>` for undo; on error nothing changes. UI-only commands (tools, playback, zoom, panels, workspaces) are `UI_COMMANDS` in `crates/ui-egui/src/menus.rs`, and `menus::invoke` is the single entry for menus, shortcuts and the control channel. CLI (`exec`, `run script.jsonl`), control channel and MCP all dispatch the same ids, so a new feature normally means a new command plus its panel.
- **Engine-to-UI events** (`ProjectChanged`, `Toast`, …) are drained by frontends each frame; failed commands, toasts and job lifecycle land in `Session::log` (`events.list`).
- **Media → pixels.** `codecs` opens files into `media::MediaSource`s (shared, `Send + Sync`, created lazily by the engine's `MediaPool`, cached in a byte-budgeted frame cache). `render::render_sequence` is the CPU reference compositor (linear-light premultiplied f32); `render::plan::plan_frame` → `gpu::GpuCompositor` (wgpu/WGSL) is the fast path, checked against the CPU path by `crates/golden`. Export (`crates/export`) is render → encode → mux with progress/cancel and always reads full-resolution media. Hardware decoders/encoders in `crates/platform` sit behind `codecs::VideoDecoder` / `export::VideoEncoder` with fallback to the pure-Rust codecs.
- **Most codecs and containers are not in this repo** but in craft-libs (`craft-video`, `craft-media`, `craft-audio`, …) pinned at one `rev` in the root `Cargo.toml`; fix them there.
- **UI automation.** Each interactive widget has an automation key (`Props::automation_key`, e.g. `tools.Razor`, `timeline.clip.<id>`); non-project UI state is serde in `crates/ui-egui/src/state.rs` so `ui.inspect` / `ui.set` reach it. Scripted headless UI tests (egui_kittest over the control channel) live in `crates/ui-egui/tests/it/`.
- **Translation.** UI strings use `tl!("…")` / `tlf!("…{name}", name)`; catalogs are `crates/ui-egui/src/i18n/<code>.tsv`. Tests fail when a `tl!` literal or menu label lacks a Spanish (and Simplified Chinese) entry, so a new UI string may need those rows even though rule 16 says translations come from craft-i18n; check `docs/localization-parity.md`. Engine errors, CLI, control channel and MCP output stay English.

## Where to look

- `docs/testing.md`: test kinds and where each lives, oracle pass criteria, golden images, UI scripting, perf.
- `docs/control-protocol.md` and `docs/agents.md`: control channel and MCP modes (live, `--headless`/`--demo`, deprecated `--bridge`).
- `docs/project-files.md`: the `.fcproj` format, schema versions, offline media, proxies.
- `docs/adr/`: decisions on platform FFI and thread priority.
