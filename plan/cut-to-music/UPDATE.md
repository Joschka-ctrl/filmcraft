# Cut Highlights to Music: FilmCraft aktualisieren

## Kurz: ein Befehl

FilmCraft schließen, dann:

```
powershell -NoProfile -ExecutionPolicy Bypass -File plan\cut-to-music\update.ps1
```

Nur prüfen, ob das nächste Update passt (ändert nichts, FilmCraft darf offen sein):

```
powershell -NoProfile -ExecutionPolicy Bypass -File plan\cut-to-music\update.ps1 -NurPruefen
```

Jeder Lauf schreibt eine Zeile nach `plan/cut-to-music/update-log.txt`.

## Was update.ps1 macht

1. Holt den neuen Stand von `upstream/main` (storytold/filmcraft).
2. Prüft die Hooks an den **neuen** Dateien, bevor irgendetwas geändert wird. Passt ein Anker nicht mehr, bricht das Skript ab, und der alte Stand bleibt unverändert.
3. Sichert den aktuellen Stand per `sichern.ps1` als Commit auf deinen Fork, Branch `origin/cut-to-music`. Arbeitskopie und `main` bleiben dabei unberührt; die Notizen `MORGEN.md`, `STAND.md`, `NAECHSTER-BUILD.md` und das Log bleiben lokal, weil der Fork öffentlich ist. Schlägt das Sichern fehl, bricht das Update ab. Dann nimmt das Skript die Hooks heraus, setzt `Cargo.lock` zurück, spult auf den neuen Stand vor (`git merge --ff-only`, kein Commit, kein Push) und setzt die Hooks wieder ein.
4. Baut App und CLI mit CUDA (`cudabuild.cmd cargo build -p filmcraft -p filmcraft-cli`).
5. Schlägt Schritt 3 oder 4 fehl, geht es automatisch auf den alten Stand zurück und baut ihn neu. Die App funktioniert dann wie vorher; die neue Version braucht eine Anpassung am Feature.

Das Skript bricht ohne Änderung ab, wenn FilmCraft aus diesem Ordner läuft, wenn andere getrackte Dateien lokal geändert sind oder wenn `main` eigene Commits hat.

## Wo das Feature liegt

Neue, nicht getrackte Dateien (ein `git pull` berührt sie nie):

- `crates/cut-to-music/` (Crate `filmcraft-cut-to-music`, Feature `cuda`)
- `crates/engine/src/cut_to_music.rs` und `crates/engine/src/cut_to_music/`
- `crates/ui-egui/src/panels/cut_to_music.rs`, `snap_to_beat.rs`, `insert_marked.rs`

13 markierte Hooks (`local:cut-to-music`) in bestehenden Dateien, gesetzt von `hooks.ps1 apply|remove|check`:

| Hook | Datei | Zweck |
|---|---|---|
| 1 | `xtask/src/main.rs` | Crate in der Schichtentabelle |
| 2 | `crates/engine/Cargo.toml` | Abhängigkeit mit `cuda` |
| 3, 4 | `crates/engine/src/lib.rs` | Modul und `poll` |
| 5 | `crates/engine/src/project_tools.rs` | Befehle registrieren |
| 6, 10, 12 | `crates/ui-egui/src/panels.rs` | die drei Panels |
| 7 | `crates/ui-egui/src/menus.rs` | Menüeinträge (Block `hooks/menus.rs.block`) |
| 8, 9, 11 | `i18n/es.tsv`, `zh-cn.tsv`, `de.tsv` | Übersetzungen (Blöcke in `hooks/`) |
| 13 | `Cargo.toml` | `[patch.crates-io]` auf `D:/dev/patches/candle-kernels-0.11.1` |

Außerhalb des Repos, nötig für den Build: CUDA 12.9 in `D:\dev\cuda`, die gepatchten candle-kernels in `D:\dev\patches`, Build Tools in `D:\dev\BuildTools` (siehe `cudabuild.cmd`).

`CLAUDE.md` enthält lokale Arbeitsnotizen und ist kein Hook. Ändert upstream diese Datei, legt `update.ps1` die lokale Fassung als `plan/cut-to-music/CLAUDE.local.md` ab und übernimmt die neue Datei.

## Wenn update.ps1 abbricht

- **„Hooks passen nicht mehr“:** Upstream hat die Zeile geändert, an der ein Hook hängt. In `hooks.ps1` beim gemeldeten Hook einen neuen, eindeutigen `Anchor` eintragen und `update.ps1 -NurPruefen` erneut laufen lassen.
- **„Bauen“:** Upstream hat eine Schnittstelle geändert, die das Feature benutzt (Projektmodell, Commands, Session …). Dann muss der Feature-Code angepasst werden; bis dahin läuft der alte Stand weiter.

## Von Hand (falls nötig)

1. `powershell -NoProfile -ExecutionPolicy Bypass -File plan\cut-to-music\hooks.ps1 remove`
2. `git checkout -- Cargo.lock`
3. `git fetch upstream` und `git merge --ff-only upstream/main`
4. `powershell -NoProfile -ExecutionPolicy Bypass -File plan\cut-to-music\hooks.ps1 apply`
5. `plan\cut-to-music\cudabuild.cmd cargo build -p filmcraft -p filmcraft-cli`
