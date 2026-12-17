<#
.SYNOPSIS
  Rastet die Schnitte deiner eigenen Sequenz auf die Beats eines Songs ein (Snap Cuts to the Beat).

.DESCRIPTION
  Liest das gespeicherte Projekt, taggt die Videoclips lokal (Spruenge werden erkannt; schon getaggte Clips
  kommen aus dem Cache) und legt eine KOPIE der Sequenz an, in der jeder Schnitt auf einem Beat liegt.
  Reihenfolge und Inhalt der Clips bleiben; ein Clip wird hoechstens einen Beat laenger oder kuerzer, spaetere
  rutschen nach. Kein Schnitt mitten im Flug; die Landung eines Sprungs liegt moeglichst auf einem Beat.
  Ergebnis wird als NEUES Projekt gespeichert. Das Original wird nie ueberschrieben.

.EXAMPLE
  .\beat.ps1 -Projekt D:\VideoProjekts\Trailstour.fcproj -Sequenz "Mein Schnitt" -Song D:\Downloads\song.mp3 -Oeffnen
#>
param(
    [Parameter(Mandatory = $true)][string]$Projekt,
    # Name der Sequenz; Standard: die zuletzt geoeffnete des Projekts
    [string]$Sequenz,
    # Songdatei; liegt ein Song mit demselben Dateinamen schon im Projekt, wird der genommen.
    [Parameter(Mandatory = $true)][string]$Song,
    # Neues Projekt; Standard: neben dem alten, mit Datum und Uhrzeit im Namen
    [string]$Ziel,
    # Ergebnis gleich in FilmCraft oeffnen
    [switch]$Oeffnen
)
$ErrorActionPreference = "Stop"
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$cli = Join-Path $repo "target\debug\filmcraft-cli.exe"
$app = Join-Path $repo "target\debug\filmcraft.exe"
$cache = "D:\dev\ctm-cache"
$tps = 254016000000.0

if (-not (Test-Path $cli)) { throw "filmcraft-cli fehlt: $cli (bauen mit: cargo build -p filmcraft-cli)" }
if (-not (Test-Path $Projekt)) { throw "Projekt nicht gefunden: $Projekt" }
if (-not (Test-Path $Song)) { throw "Song nicht gefunden: $Song" }
$Projekt = (Resolve-Path $Projekt).Path
$Song = (Resolve-Path $Song).Path
if (-not $Ziel) {
    $Ziel = Join-Path (Split-Path $Projekt) (([IO.Path]::GetFileNameWithoutExtension($Projekt)) + "-Beat-" + (Get-Date -Format "yyyyMMdd-HHmm") + ".fcproj")
}
if ($Ziel -eq $Projekt) { throw "Ziel ist das Original. Ich ueberschreibe es nicht." }

function Get-Items($node) {
    foreach ($c in $node.children) {
        if ($null -ne $c.item) { $c }
        if ($c.children) { Get-Items $c }
    }
}
function Get-ProjectItems($path) {
    $j = & $cli --headless --compact --project $path inspect project 2>$null | Out-String | ConvertFrom-Json
    @(Get-Items $j.root)
}

# 1. In ein neues Projekt kopieren (und den Song importieren, falls er fehlt)
$items = Get-ProjectItems $Projekt
$songItem = $items | Where-Object { $_.name -eq (Split-Path $Song -Leaf) } | Select-Object -First 1
Write-Host "Neues Projekt: $Ziel"
$prefs = @{ id = "prefs.set"; params = @{ values = @{ "mediaCache.location" = $cache; "mediaAnalysis.cacheResults" = "mediaCache" } } } | ConvertTo-Json -Depth 10 -Compress
$copy = Join-Path $env:TEMP "filmcraft-beat-kopie.jsonl"
[IO.File]::WriteAllLines($copy, [string[]]@($prefs))
& $cli --headless --compact --project $Projekt --save-as $Ziel run $copy | Out-Null
if (-not (Test-Path $Ziel)) { throw "Konnte $Ziel nicht anlegen." }
if (-not $songItem) { & $cli --headless --compact --project $Ziel --save import $Song | Out-Null }
$items = Get-ProjectItems $Ziel
$songItem = $items | Where-Object { $_.name -eq (Split-Path $Song -Leaf) } | Select-Object -First 1
if (-not $songItem) { throw "Der Song konnte nicht importiert werden." }

$params = @{ music = [int]$songItem.item }
if ($Sequenz) {
    $seq = $items | Where-Object { $_.name -eq $Sequenz -and $_.type -ne "Movie" } | Select-Object -First 1
    if (-not $seq) { throw "Sequenz nicht gefunden: $Sequenz" }
    $params.sequence = [int]$seq.item
}
$videos = @($items | Where-Object { $_.type -eq "Movie" -and $_.item -ne $songItem.item })
[int[]]$ids = $videos | ForEach-Object { [int]$_.item }
Write-Host ("{0} Videoclips, Song: {1}" -f $ids.Count, $songItem.name)

# 2. Taggen (Fluege erkennen) und einrasten
$lines = [string[]]@(
    $prefs,
    (@{ id = "clip.autoTag"; params = @{ items = $ids; everySeconds = 0.5; wait = $true } } | ConvertTo-Json -Depth 10 -Compress),
    (@{ id = "sequence.snapCutsToBeat"; params = $params } | ConvertTo-Json -Depth 10 -Compress)
)
$script = Join-Path $env:TEMP "filmcraft-beat.jsonl"
[IO.File]::WriteAllLines($script, $lines)
Write-Host "Taggen und einrasten ... (neue Clips: etwa 10 s pro Clip, getaggte gehen schnell)"
$out = & $cli --headless --compact --project $Ziel --save run $script 2>&1 | Out-String
$res = $out -split "`n" | Where-Object { $_ -like '{*' } | ForEach-Object { $_ | ConvertFrom-Json }
foreach ($r in $res) { if (-not $r.ok) { Write-Warning ("{0}: {1}" -f $r.id, ($r.error | Out-String).Trim()) } }
$snap = $res | Where-Object { $_.id -eq "sequence.snapCutsToBeat" }
if (-not $snap -or -not $snap.ok) { throw "Einrasten fehlgeschlagen (siehe oben). Das Original ist unveraendert." }

Write-Host ("Fertig: {0} Clips, {1:N1} s" -f $snap.result.clips, ($snap.result.length / $tps))
foreach ($w in $snap.result.warnings) { Write-Warning $w }
Write-Host "Gespeichert in: $Ziel"
if ($Oeffnen) { Start-Process $app -ArgumentList ('"' + $Ziel + '"') }