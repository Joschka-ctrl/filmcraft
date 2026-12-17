param(
    [string]$Branch = 'cut-to-music',
    [string]$Remote = 'origin'
)

# Commits the current Cut Highlights to Music state (feature files, hooks in place, scripts)
# to the branch $Branch on $Remote (the user's fork) WITHOUT touching the checkout, the index or main:
# it builds the commit in a temporary index. Each snapshot has two parents: the previous
# snapshot (so the branch only moves forward) and the FilmCraft commit it sits on.
# Personal notes (MORGEN.md, STAND.md, NAECHSTER-BUILD.md) and update-log.txt stay local.
# Keep this file ASCII only: Windows PowerShell 5.1 reads BOM-less scripts as ANSI.

$ErrorActionPreference = 'Stop'
$Plan = $PSScriptRoot
$Repo = [System.IO.Path]::GetFullPath((Join-Path $Plan '..\..'))

function Invoke-Git {
    $out = & git -C $Repo @args
    if ($LASTEXITCODE -ne 0) { throw "git $($args -join ' ') ist fehlgeschlagen" }
    return $out
}

$featurePaths = @(
    'crates/cut-to-music',
    'crates/engine/src/cut_to_music.rs',
    'crates/engine/src/cut_to_music',
    'crates/ui-egui/src/panels/cut_to_music.rs',
    'crates/ui-egui/src/panels/snap_to_beat.rs',
    'crates/ui-egui/src/panels/insert_marked.rs'
)
$scriptPaths = @(
    'plan/cut-to-music/hooks',
    'plan/cut-to-music/hooks.ps1',
    'plan/cut-to-music/update.ps1',
    'plan/cut-to-music/sichern.ps1',
    'plan/cut-to-music/cudabuild.cmd',
    'plan/cut-to-music/UPDATE.md',
    'plan/cut-to-music/beat.ps1',
    'plan/cut-to-music/schneiden.ps1',
    'plan/cut-to-music/pruefen.ps1'
) | Where-Object { Test-Path -LiteralPath (Join-Path $Repo $_) }

# Build the tree in a copy of the real index (keeps stat data, so 'add -u' stays fast).
$realIndex = (Invoke-Git rev-parse --git-path index).Trim()
if (-not [System.IO.Path]::IsPathRooted($realIndex)) { $realIndex = Join-Path $Repo $realIndex }
$tmpIndex = Join-Path ([System.IO.Path]::GetTempPath()) ('ctm-index-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
Copy-Item -LiteralPath $realIndex -Destination $tmpIndex
$env:GIT_INDEX_FILE = $tmpIndex
try {
    Invoke-Git read-tree HEAD | Out-Null
    Invoke-Git add -u -- . | Out-Null
    # proptest regression seeds stay local (repository rule: turn them into named tests instead)
    Invoke-Git add -- @featurePaths ':(exclude,glob)**/proptest-regressions/**' | Out-Null
    Invoke-Git add -f -- @scriptPaths | Out-Null
    $tree = (Invoke-Git write-tree).Trim()
}
finally {
    Remove-Item Env:\GIT_INDEX_FILE -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $tmpIndex -Force -ErrorAction SilentlyContinue
}

$head = (Invoke-Git rev-parse HEAD).Trim()
$parents = @()
$remoteLine = & git -C $Repo ls-remote --heads $Remote $Branch
if ($LASTEXITCODE -ne 0) { throw "Kann $Remote nicht erreichen." }
if ($remoteLine) {
    $prev = ($remoteLine -split '\s+')[0]
    Invoke-Git fetch --quiet $Remote $Branch | Out-Null
    if ((Invoke-Git rev-parse "$prev^{tree}").Trim() -eq $tree) {
        Write-Host "Gesichert: nichts Neues, $Remote/$Branch ist schon auf diesem Stand ($($prev.Substring(0,9)))."
        exit 0
    }
    $parents += @('-p', $prev)
}
$parents += @('-p', $head)

$subject = "local: Cut Highlights to Music, Stand {0:yyyy-MM-dd HH:mm} auf FilmCraft {1}" -f (Get-Date), $head.Substring(0, 9)
$commit = (Invoke-Git commit-tree $tree @parents -m $subject -m 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>').Trim()
Invoke-Git push --quiet $Remote "${commit}:refs/heads/$Branch" | Out-Null
Write-Host "Gesichert: $($commit.Substring(0,9)) -> $Remote/$Branch"
exit 0
