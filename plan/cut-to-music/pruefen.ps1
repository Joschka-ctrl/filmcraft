# Checks the active sequence of a project cut by schneiden.ps1: is every jump's flight (frames the
# tagger sees "in the air") inside its clip, or is it cut in the air? Also counts sound fades and the duck.
param([Parameter(Mandatory = $true)][string]$Projekt, [double]$Luft = 0.3)
$cli = "D:\Users\peete\AppData\Local\Programs\artCraftVideo\filmcraft\target\debug\filmcraft-cli.exe"
$T = 254016000000.0
$q = & $cli --headless --compact --project $Projekt inspect sequence 2>&1 | Out-String | ConvertFrom-Json
$clips = $q.video[0].items | ForEach-Object { [pscustomobject]@{ item = $_.item; name = ($_.name -replace '\.MP4$', ''); in = $_.sourceIn / $T; out = $_.sourceOut / $T; at = $_.start / $T; speed = $_.speed } }
$items = @($clips | ForEach-Object { [int]$_.item } | Sort-Object -Unique)
$scr = Join-Path $env:TEMP "pruefen.jsonl"
$lines = @('{"id":"prefs.set","params":{"values":{"mediaCache.location":"D:\\dev\\ctm-cache","mediaAnalysis.cacheResults":"mediaCache"}}}')
foreach ($i in $items) { $lines += '{"id":"clip.searchVisual","params":' + (@{ items = @($i); text = "a photo of a mountain biker in the air jumping"; top = 200; everySeconds = 0.5 } | ConvertTo-Json -Compress) + '}' }
[IO.File]::WriteAllLines($scr, [string[]]$lines)
$o = & $cli --headless --compact --project $Projekt run $scr 2>&1 | Out-String
$res = @($o -split "`n" | Where-Object { $_ -like '*"results"*' } | ForEach-Object { ($_ | ConvertFrom-Json).result.results })
if (-not $res.Count) { Write-Warning "searchVisual lieferte nichts"; $o.Substring(0, [Math]::Min(800, $o.Length)) }
$ok = 0; $mid = 0; $none = 0; $inAir = 0; $outAir = 0
foreach ($c in $clips) {
    $air = @($res | Where-Object { ($_.name -replace '\.MP4$', '') -eq $c.name -and $_.score -ge $Luft } | ForEach-Object { [double]$_.seconds } | Sort-Object)
    # flights: air frames at most 1.5 s apart (a train is one flight)
    $runs = @(); foreach ($t in $air) { if ($runs.Count -and $t - $runs[-1][1] -le 1.5) { $runs[-1][1] = $t } else { $runs += , @($t, $t) } }
    $hit = @($runs | Where-Object { $_[1] -ge $c.in -and $_[0] -le $c.out })
    if (-not $hit.Count) { $none++; $st = "keine Luft" }
    elseif (@($hit | Where-Object { $_[0] -lt $c.in - 0.01 -or $_[1] + 0.25 -gt $c.out }).Count) { $mid++; $st = "IN DER LUFT GESCHNITTEN" }
    else { $ok++; $st = "Flug ganz drin" }
    $fl = ($hit | ForEach-Object { "{0:N1}-{1:N1}" -f $_[0], $_[1] }) -join ' '
    # a cut point with someone in the air right there (any rider, any jump of the file)
    $near = { param($t) @($res | Where-Object { ($_.name -replace '\.MP4$', '') -eq $c.name -and $_.score -ge 0.15 -and [Math]::Abs([double]$_.seconds - $t) -le 0.26 }).Count -gt 0 }
    if ((& $near $c.in) -and $c.in -gt 0.3) { $inAir++; $st += " | START IM FLUG" }
    if (& $near $c.out) { $outAir++; $st += " | ENDE IM FLUG" }
    "{0,6:N1}s  {1,-24} {2,5:N1}-{3,5:N1} {4}{5}  {6}" -f $c.at, $c.name, $c.in, $c.out, $st, $(if ($c.speed -ne 1) { " (Zeitlupe)" } else { "" }), $fl
}
$a2 = $q.audio[1]; $a1 = $q.audio[0].items[0]
$keys = ($a1.effects | Where-Object effect -eq 'volume').params.level.keyframes
""
"Clips: {0}  Flug ganz drin: {1}  in der Luft geschnitten: {2}  ohne Luft: {3}  Start im Flug: {4}  Ende im Flug: {5}" -f $clips.Count, $ok, $mid, $none, $inAir, $outAir
"Tonblenden auf A2: {0} bei {1} Schnitten   Song-Lautstaerke-Keyframes (Ducken/Ende): {2}" -f @($a2.transitions).Count, ($a2.items.Count - 1), $keys
