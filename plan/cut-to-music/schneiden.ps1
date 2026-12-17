<#
.SYNOPSIS
  Schneidet die Highlights eines FilmCraft-Projekts auf einen Song (Cut Highlights to Music).

.DESCRIPTION
  Liest das gespeicherte Projekt, taggt alle Videoclips lokal (SigLIP, kein Kontingent; schon
  getaggte Clips kommen aus dem Cache), schneidet eine neue Sequenz auf den Song und speichert
  alles als NEUES Projekt. Das Original wird nie überschrieben.

  Favoriten: Marker, die du selbst in einen Clip setzt (Quellmonitor, Taste M), kommen garantiert
  in den Schnitt; der beste landet auf dem Drop. Vorher in der App speichern.

  Ton: An jedem Schnitt liegt eine kurze Tonblende. Der Clip auf dem Drop (oder der beste Favorit)
  kann mit seinem eigenen Ton zu hoeren sein: -Ducken macht den Song dort um 8 dB leiser (Standard: aus).
  -Zeitlupe <0-3>: die N besten Sprung-Clips laufen mit halber Geschwindigkeit (50 fps Material).

  Es zählen nur die automatischen Tags und deine eigenen Marker; alte Bewertungen (cut-to-music:) werden ignoriert.
  Die Tags stehen als farbige Marker in jedem Clip (Quellmonitor): orange Sprung, rosa Sturz, lila Leute/Gesicht,
  blau Fahrt, grün Landschaft, braun aussortiert.

.EXAMPLE
  .\schneiden.ps1 -Projekt D:\VideoProjekts\Trailstour-Highlights-v5.fcproj -Song "D:\Downloads\song.mp3"

.EXAMPLE
  .\schneiden.ps1 -Projekt D:\VideoProjekts\testProjekt.fcproj -Song D:\Downloads\song.mp3 -Clips "*Bodensee*" -Oeffnen

.EXAMPLE
  .\schneiden.ps1 -Projekt D:\VideoProjekts\testProjekt.fcproj -Song D:\Downloads\song.mp3 -Zeitlupe 2 -Ducken
#>
param(
    [Parameter(Mandatory = $true)][string]$Projekt,
    # Songdatei; liegt ein Song mit demselben Dateinamen schon im Projekt, wird der genommen.
    [string]$Song,
    # Name der neuen Sequenz
    [string]$Name = ("Highlights " + (Get-Date -Format "dd.MM. HH:mm")),
    # Nur Clips, deren Name hierzu passt (z. B. "*Bodensee*"); Standard: alle Videoclips
    [string]$Clips = "*",
    # Ordner mit Videos, die erst ins Projekt kommen; geschnitten werden dann nur deren Clips
    [string[]]$Ordner,
    # Neues Projekt; Standard: neben dem alten, mit Datum und Uhrzeit im Namen
    [string]$Ziel,
    # Ergebnis gleich in FilmCraft öffnen
    [switch]$Oeffnen,
    # Die N besten Sprung-Clips (0 bis 3) in Zeitlupe (50 %); Standard: keine
    [ValidateRange(0, 3)][int]$Zeitlupe = 0,
    # Den Song unter dem Highlight nicht leiser machen
    [switch]$Ducken
)
$ErrorActionPreference = "Stop"
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$cli = Join-Path $repo "target\debug\filmcraft-cli.exe"
$app = Join-Path $repo "target\debug\filmcraft.exe"
$cache = "D:\dev\ctm-cache"
$tps = 254016000000.0

if (-not (Test-Path $cli)) { throw "filmcraft-cli fehlt: $cli (bauen mit: cargo build -p filmcraft-cli)" }
if (-not (Test-Path $Projekt)) { throw "Projekt nicht gefunden: $Projekt" }
$Projekt = (Resolve-Path $Projekt).Path
if (-not $Ziel) {
    $Ziel = Join-Path (Split-Path $Projekt) (([IO.Path]::GetFileNameWithoutExtension($Projekt)) + "-Schnitt-" + (Get-Date -Format "yyyyMMdd-HHmm") + ".fcproj")
}
if ($Ziel -eq $Projekt) { throw "Ziel ist das Original. Ich überschreibe es nicht." }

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
$songItem = $null
if ($Song) {
    if (-not (Test-Path $Song)) { throw "Song nicht gefunden: $Song" }
    $Song = (Resolve-Path $Song).Path
    $songItem = $items | Where-Object { $_.name -eq (Split-Path $Song -Leaf) } | Select-Object -First 1
}
Write-Host "Neues Projekt: $Ziel"
$prefs = @{ id = "prefs.set"; params = @{ values = @{ "mediaCache.location" = $cache; "mediaAnalysis.cacheResults" = "mediaCache" } } } | ConvertTo-Json -Depth 10 -Compress
$copy = Join-Path $env:TEMP "filmcraft-schneiden-kopie.jsonl"
[IO.File]::WriteAllLines($copy, [string[]]@($prefs))
& $cli --headless --compact --project $Projekt --save-as $Ziel run $copy | Out-Null
if ($Song -and -not $songItem -and (Test-Path $Ziel)) {
    & $cli --headless --compact --project $Ziel --save import $Song | Out-Null
}
if (-not (Test-Path $Ziel)) { throw "Konnte $Ziel nicht anlegen." }
$folderNames = @()
if ($Ordner) {
    $have = @(Get-ProjectItems $Ziel | ForEach-Object { $_.name })
    foreach ($o in $Ordner) {
        if (-not (Test-Path $o -PathType Container)) { throw "Ordner nicht gefunden: $o" }
        $files = @(Get-ChildItem $o -File | Where-Object { $_.Extension -match '^\.(mp4|mov|mxf|mkv)$' } | Sort-Object Name)
        if ($files.Count -eq 0) { Write-Warning "Keine Videos (MP4/MOV/MXF/MKV) in $o" }
        $folderNames += $files | ForEach-Object { $_.Name }
        [string[]]$neu = $files | Where-Object { $have -notcontains $_.Name } | ForEach-Object { $_.FullName }
        if ($neu.Count -gt 0) {
            Write-Host ("Importiere {0} Videos aus {1}" -f $neu.Count, $o)
            & $cli --headless --compact --project $Ziel --save import @neu | Out-Null
        }
    }
}
$items = Get-ProjectItems $Ziel
if ($Song) { $songItem = $items | Where-Object { $_.name -eq (Split-Path $Song -Leaf) } | Select-Object -First 1 }
if (-not $songItem) { throw "Kein Song: gib -Song <Datei> an." }

$videos = @($items | Where-Object { $_.type -eq "Movie" -and $_.item -ne $songItem.item -and $_.name -like $Clips -and (-not $Ordner -or $folderNames -contains $_.name) })
if ($videos.Count -eq 0) { throw "Keine Videoclips gefunden, die zu '$Clips' passen." }
[int[]]$ids = $videos | ForEach-Object { [int]$_.item }
Write-Host ("{0} Clips, Song: {1}" -f $ids.Count, $songItem.name)

# 2. Taggen (Cache) und schneiden
$lines = [string[]]@(
    $prefs,
    (@{ id = "clip.autoTag"; params = @{ items = $ids; everySeconds = 0.5; wait = $true } } | ConvertTo-Json -Depth 10 -Compress),
    (@{ id = "sequence.cutHighlightsToMusic"; params = @{ items = $ids; music = [int]$songItem.item; name = $Name; slowMotion = $Zeitlupe; duck = $Ducken.IsPresent; reviews = $false; wait = $true } } | ConvertTo-Json -Depth 10 -Compress)
)
$script = Join-Path $env:TEMP "filmcraft-schneiden.jsonl"
[IO.File]::WriteAllLines($script, $lines)
Write-Host "Taggen und schneiden … (neue Clips: etwa 10 s pro Clip, getaggte gehen schnell)"
$out = & $cli --headless --compact --project $Ziel --save run $script 2>&1 | Out-String
$res = $out -split "`n" | Where-Object { $_ -like '{*' } | ForEach-Object { $_ | ConvertFrom-Json }
foreach ($r in $res) { if (-not $r.ok) { Write-Warning ("{0}: {1}" -f $r.id, ($r.error | Out-String).Trim()) } }
$cut = $res | Where-Object { $_.id -eq "sequence.cutHighlightsToMusic" }
if (-not $cut -or -not $cut.ok) { throw "Schnitt fehlgeschlagen (siehe oben). Das Original ist unverändert." }

Write-Host ("Fertig: Sequenz '{0}', {1} Clips, {2:N1} s" -f $Name, $cut.result.clips, ($cut.result.length / $tps))
foreach ($w in $cut.result.warnings) { Write-Warning $w }
Write-Host "Gespeichert in: $Ziel"
if ($Oeffnen) { Start-Process $app -ArgumentList ('"' + $Ziel + '"') }
