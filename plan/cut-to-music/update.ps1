param(
    # Only test whether the next upstream version takes the hooks; change nothing.
    [switch]$NurPruefen,
    # Where updates come from (storytold/filmcraft).
    [string]$Quelle = 'upstream/main'
)

# Updates FilmCraft to the newest upstream version and keeps Cut Highlights to Music working:
#   1. fetch upstream, 2. test the hooks against the NEW files (nothing touched yet),
#   3. commit the current state to origin/cut-to-music (sichern.ps1),
#      remove hooks, fast-forward, apply hooks, 4. build app + CLI with CUDA,
#   5. on any failure: go back to the old version, rebuild it, report what broke.
# Keep this file ASCII only: Windows PowerShell 5.1 reads BOM-less scripts as ANSI.

$ErrorActionPreference = 'Stop'
$Plan = $PSScriptRoot
$Repo = [System.IO.Path]::GetFullPath((Join-Path $Plan '..\..'))
$HooksPs1 = Join-Path $Plan 'hooks.ps1'
$Build = Join-Path $Plan 'cudabuild.cmd'
$Log = Join-Path $Plan 'update-log.txt'

function Say([string]$t) { Write-Host $t; Add-Content -LiteralPath $Log -Value ("{0:yyyy-MM-dd HH:mm}  {1}" -f (Get-Date), $t) }

function Invoke-Git {
    & git -C $Repo @args
    if ($LASTEXITCODE -ne 0) { throw "git $($args -join ' ') ist fehlgeschlagen" }
}

function Get-Git { (& git -C $Repo @args) }

function Invoke-Hooks([string]$Mode, [string]$Target = '') {
    # Out-Host: the child's output must not become part of the return value
    if ($Target) { & powershell -NoProfile -ExecutionPolicy Bypass -File $HooksPs1 $Mode -TargetRoot $Target | Out-Host }
    else { & powershell -NoProfile -ExecutionPolicy Bypass -File $HooksPs1 $Mode | Out-Host }
    return ($LASTEXITCODE -eq 0)
}

function Invoke-Build {
    & cmd /c "`"$Build`" cargo build -p filmcraft -p filmcraft-cli" | Out-Host
    return ($LASTEXITCODE -eq 0)
}

function Remove-HooksClean {
    [void](Invoke-Hooks 'remove')
    Invoke-Git checkout -- Cargo.lock
    # With core.autocrlf, files the hooks rewrote with LF endings stay "M" in git status
    # although their content equals HEAD; git merge/reset may then refuse to touch them.
    # Check those out again (content is identical, so nothing is lost).
    $changed = @(Get-Git diff --name-only HEAD | Where-Object { $_ })
    $flagged = @(Get-Git status --porcelain --untracked-files=no | Where-Object { $_ } | ForEach-Object { $_.Substring(3) })
    $statOnly = @($flagged | Where-Object { $changed -notcontains $_ })
    if ($statOnly.Count -gt 0) { Invoke-Git checkout -- @statOnly }
}

# --- 0. FilmCraft from this checkout must be closed, or the build cannot replace the .exe
$running = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Path -and $_.Path.StartsWith((Join-Path $Repo 'target'), [System.StringComparison]::OrdinalIgnoreCase)
    })
if ($running.Count -gt 0 -and -not $NurPruefen) {
    Say "ABBRUCH: FilmCraft laeuft noch ($($running[0].Path)). Bitte schliessen und neu starten."
    exit 1
}

# --- 1. fetch
Say "Hole Updates von $Quelle ..."
$remote = $Quelle.Split('/')[0]
Invoke-Git fetch --quiet $remote
$old = (Get-Git rev-parse HEAD).Trim()
$new = (Get-Git rev-parse $Quelle).Trim()

& git -C $Repo merge-base --is-ancestor $new $old
if ($LASTEXITCODE -eq 0) { Say "Schon aktuell ($($old.Substring(0,9)))."; exit 0 }
& git -C $Repo merge-base --is-ancestor $old $new
if ($LASTEXITCODE -ne 0) {
    Say "ABBRUCH: Der lokale Stand hat eigene Commits; ein reines Vorspulen geht nicht. Nichts geaendert."
    exit 1
}
$count = (Get-Git rev-list --count "$old..$new").Trim()
Say "$count neue Commits ($($old.Substring(0,9)) -> $($new.Substring(0,9)))."

# --- 2. test the hooks against the new upstream files, before touching anything
$hookFiles = @(Select-String -LiteralPath $HooksPs1 -Pattern "^\s*File\s*=\s*'([^']+)'" |
    ForEach-Object { $_.Matches[0].Groups[1].Value } | Select-Object -Unique)
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("ctm-update-" + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    $zip = Join-Path $tmp 'files.zip'
    Invoke-Git archive --format=zip -o $zip $new -- @hookFiles
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $tmp 'tree')
    $ok = Invoke-Hooks 'check' (Join-Path $tmp 'tree')
}
finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
if (-not $ok) {
    Say "ABBRUCH: In der neuen Version passen Hooks nicht mehr (siehe 'ERROR' oben). Nichts geaendert. Anker in hooks.ps1 anpassen."
    exit 1
}
Say "Hooks passen auf die neue Version."
if ($NurPruefen) { Say "Nur geprueft, nichts geaendert."; exit 0 }

# --- 3. back up the current state to the fork (branch cut-to-music), then swap versions
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Plan 'sichern.ps1') | Out-Host
if ($LASTEXITCODE -ne 0) { Say "ABBRUCH: Sichern auf origin/cut-to-music ist fehlgeschlagen. Nichts geaendert."; exit 1 }
Say "Stand vor dem Update auf origin/cut-to-music gesichert."
Remove-HooksClean
$dirty = @(Get-Git diff --name-only HEAD | Where-Object { $_ -and $_ -ne 'CLAUDE.md' })
if ($dirty.Count -gt 0) {
    [void](Invoke-Hooks 'apply')
    Say "ABBRUCH: Andere getrackte Dateien sind lokal geaendert: $($dirty -join ', '). Hooks wieder eingesetzt, nichts geaendert."
    exit 1
}
# Our CLAUDE.md notes: keep them unless upstream changes CLAUDE.md, then save a copy.
$claudeLocal = @(Get-Git diff --name-only HEAD -- CLAUDE.md | Where-Object { $_ }).Count -gt 0
$claudeUp = @(Get-Git diff --name-only $old $new -- CLAUDE.md).Count -gt 0
if ($claudeLocal -and $claudeUp) {
    Copy-Item -LiteralPath (Join-Path $Repo 'CLAUDE.md') -Destination (Join-Path $Plan 'CLAUDE.local.md') -Force
    Invoke-Git checkout -- CLAUDE.md
    Say "CLAUDE.md kam neu von upstream; die lokale Fassung liegt in plan\cut-to-music\CLAUDE.local.md."
}

Invoke-Git merge --ff-only --quiet $new
$failed = ''
if (-not (Invoke-Hooks 'apply')) { $failed = 'Hooks einsetzen' }
elseif (-not (Invoke-Build)) { $failed = 'Bauen (Compilerfehler oben: upstream hat vermutlich eine Schnittstelle geaendert)' }

if (-not $failed) {
    Say "FERTIG: FilmCraft ist auf $($new.Substring(0,9)), Cut to Music ist drin und gebaut."
    exit 0
}

# --- 5. roll back
Say "FEHLER beim Schritt: $failed. Gehe zurueck auf $($old.Substring(0,9)) ..."
Remove-HooksClean
Invoke-Git reset --keep $old
[void](Invoke-Hooks 'apply')
if (Invoke-Build) { Say "Zurueck auf dem alten Stand, App gebaut. Die neue Version braucht eine Anpassung am Feature." }
else { Say "ACHTUNG: Alter Stand wiederhergestellt, aber der Build schlug fehl. Bitte melden." }
exit 1
