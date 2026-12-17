param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('apply', 'remove', 'check')]
    [string]$Mode,
    # Optional: check/apply the hooks against a copy of the target files in another folder
    # (update.ps1 uses this to test the next upstream version before touching the checkout).
    [string]$TargetRoot = ''
)

# Local hooks for the Cut Highlights to Music feature (see UPDATE.md next to this script).
# Every inserted line carries the marker 'local:cut-to-music' so 'remove' can find it again.
# Keep this file ASCII only: Windows PowerShell 5.1 reads BOM-less scripts as ANSI.

$ErrorActionPreference = 'Stop'
$Marker = 'local:cut-to-music'
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
# Target files are read from $Root; feature files (Requires) and block files always from the repo.
$Root = if ($TargetRoot) { [System.IO.Path]::GetFullPath($TargetRoot) } else { $RepoRoot }
$Utf8 = New-Object System.Text.UTF8Encoding $false
$Ellipsis = [string][char]0x2026

$Hooks = @(
    @{
        Id       = 1
        File     = 'xtask/src/main.rs'
        Anchor   = '("edit", 2),'
        Position = 'after'
        Lines    = @('    ("cut-to-music", 2), // local:cut-to-music')
    },
    @{
        Id       = 2
        File     = 'crates/engine/Cargo.toml'
        Anchor   = 'filmcraft-time = { workspace = true }'
        Position = 'after'
        Lines    = @('filmcraft-cut-to-music = { path = "../cut-to-music", features = ["cuda"] } # local:cut-to-music')
    },
    @{
        Id       = 3
        File     = 'crates/engine/src/lib.rs'
        Anchor   = 'pub mod scene_detect;'
        Position = 'after'
        Requires = 'crates/engine/src/cut_to_music.rs'
        Lines    = @('pub mod cut_to_music; // local:cut-to-music')
    },
    @{
        Id       = 4
        File     = 'crates/engine/src/lib.rs'
        Anchor   = 'scene_detect::poll(self);'
        Position = 'after'
        Requires = 'crates/engine/src/cut_to_music.rs'
        Lines    = @('        cut_to_music::poll(self); // local:cut-to-music')
    },
    @{
        Id       = 5
        File     = 'crates/engine/src/project_tools.rs'
        Anchor   = 'pool.extend(crate::scene_detect::commands());'
        Position = 'after'
        Requires = 'crates/engine/src/cut_to_music.rs'
        Lines    = @('    pool.extend(crate::cut_to_music::commands()); // local:cut-to-music')
    },
    @{
        Id       = 6
        File     = 'crates/ui-egui/src/panels.rs'
        Anchor   = 'pub mod remix;'
        Position = 'after'
        Requires = 'crates/ui-egui/src/panels/cut_to_music.rs'
        Lines    = @('pub mod cut_to_music; // local:cut-to-music')
    },
    @{
        Id       = 10
        File     = 'crates/ui-egui/src/panels.rs'
        Anchor   = 'pub mod remix;'
        Position = 'after'
        Requires = 'crates/ui-egui/src/panels/snap_to_beat.rs'
        Lines    = @('pub mod snap_to_beat; // local:cut-to-music')
    },
    @{
        Id       = 12
        File     = 'crates/ui-egui/src/panels.rs'
        Anchor   = 'pub mod remix;'
        Position = 'after'
        Requires = 'crates/ui-egui/src/panels/insert_marked.rs'
        Lines    = @('pub mod insert_marked; // local:cut-to-music')
    },
    @{
        # the CUDA kernels patched for a Pascal GPU (no f16 atomicAdd); the copy lives on D: outside the repo
        Id       = 13
        File     = 'Cargo.toml'
        Anchor   = '[patch.crates-io]'
        Position = 'after'
        Requires = 'crates/cut-to-music/Cargo.toml'
        Lines    = @('candle-kernels = { path = "D:/dev/patches/candle-kernels-0.11.1" } # local:cut-to-music')
    },
    @{
        Id       = 7
        File     = 'crates/ui-egui/src/menus.rs'
        Anchor   = ('// Remix Properties' + $Ellipsis + ' from the menu opens the dialog; with params it applies directly.')
        Position = 'before'
        Requires = 'crates/ui-egui/src/panels/cut_to_music.rs'
        BlockFile = 'plan/cut-to-music/hooks/menus.rs.block'
        Begin    = '        // local:cut-to-music begin'
        End      = '        // local:cut-to-music end'
    },
    @{
        Id       = 8
        File     = 'crates/ui-egui/src/i18n/es.tsv'
        Anchor   = $null
        Position = 'append'
        BlockFile = 'plan/cut-to-music/hooks/es.tsv.block'
        Begin    = '# local:cut-to-music begin'
        End      = '# local:cut-to-music end'
    },
    @{
        Id       = 9
        File     = 'crates/ui-egui/src/i18n/zh-cn.tsv'
        Anchor   = $null
        Position = 'append'
        BlockFile = 'plan/cut-to-music/hooks/zh-cn.tsv.block'
        Begin    = '# local:cut-to-music begin'
        End      = '# local:cut-to-music end'
    },
    @{
        Id       = 11
        File     = 'crates/ui-egui/src/i18n/de.tsv'
        Anchor   = $null
        Position = 'append'
        BlockFile = 'plan/cut-to-music/hooks/de.tsv.block'
        Begin    = '# local:cut-to-music begin'
        End      = '# local:cut-to-music end'
    }
)

# Splits text into segments: Text (without line ending) and Eol (the original line ending,
# '' for a last line without newline). Joining the segments reproduces the input exactly.
function Get-Segments {
    param([string]$Text)
    $list = New-Object System.Collections.Generic.List[object]
    $pos = 0
    while ($pos -lt $Text.Length) {
        $i = $Text.IndexOf([char]10, $pos)
        if ($i -lt 0) {
            $seg = $Text.Substring($pos)
            $eol = ''
            $pos = $Text.Length
        }
        else {
            $seg = $Text.Substring($pos, $i - $pos)
            $eol = "`n"
            $pos = $i + 1
        }
        if ($seg.EndsWith([string][char]13)) {
            $seg = $seg.Substring(0, $seg.Length - 1)
            $eol = "`r" + $eol
        }
        $list.Add([pscustomobject]@{ Text = $seg; Eol = $eol })
    }
    return , $list
}

function Join-Segments {
    param($Segs)
    $sb = New-Object System.Text.StringBuilder
    foreach ($s in $Segs) {
        [void]$sb.Append($s.Text).Append($s.Eol)
    }
    return $sb.ToString()
}

function Invoke-Hook {
    param($Hook, [string]$Mode)

    $path = Join-Path $Root $Hook.File
    if (-not (Test-Path -LiteralPath $path)) {
        return @{ Status = 'missing file'; Message = "ERROR: target file missing: $($Hook.File)" }
    }

    $text = [System.IO.File]::ReadAllText($path)
    $segs = Get-Segments $text

    # Already applied? Compare the first inserted line (or the begin marker) with the file.
    $key = if ($Hook.Begin) { $Hook.Begin.Trim() } else { $Hook.Lines[0].Trim() }
    foreach ($s in $segs) {
        if ($s.Text.Trim() -eq $key) {
            return @{ Status = 'applied'; Message = 'applied' }
        }
    }

    if ($Hook.Requires -and -not (Test-Path -LiteralPath (Join-Path $RepoRoot $Hook.Requires))) {
        return @{ Status = 'skipped'; Message = "skipped (requires $($Hook.Requires))" }
    }

    $lines = $Hook.Lines
    if ($Hook.BlockFile) {
        $blockPath = Join-Path $RepoRoot $Hook.BlockFile
        $inner = @()
        if (Test-Path -LiteralPath $blockPath) {
            $inner = @((Get-Segments ([System.IO.File]::ReadAllText($blockPath))) | ForEach-Object { $_.Text })
        }
        if (@($inner | Where-Object { $_.Trim() -ne '' }).Count -eq 0) {
            return @{ Status = 'skipped'; Message = "skipped (empty or missing block file $($Hook.BlockFile))" }
        }
        $lines = @($Hook.Begin) + $inner + @($Hook.End)
    }

    if ($Hook.Position -eq 'append') {
        $idx = $segs.Count
    }
    else {
        $hits = @()
        for ($i = 0; $i -lt $segs.Count; $i++) {
            if ($segs[$i].Text.Trim() -eq $Hook.Anchor.Trim()) { $hits += $i }
        }
        if ($hits.Count -eq 0) {
            return @{ Status = 'anchor missing'; Message = "ERROR: anchor not found in $($Hook.File): '$($Hook.Anchor)'" }
        }
        if ($hits.Count -gt 1) {
            return @{ Status = 'anchor ambiguous'; Message = "ERROR: anchor found $($hits.Count) times in $($Hook.File) (expected 1): '$($Hook.Anchor)'" }
        }
        $idx = $hits[0]
    }

    if ($Mode -eq 'check') {
        return @{ Status = 'not applied'; Message = 'not applied' }
    }

    $nl = if ($text.Contains("`r`n")) { "`r`n" } else { "`n" }
    $new = New-Object System.Collections.Generic.List[object]
    foreach ($l in $lines) {
        $new.Add([pscustomobject]@{ Text = $l; Eol = $nl })
    }

    if ($Hook.Position -eq 'append') {
        if ($segs.Count -gt 0 -and $segs[$segs.Count - 1].Eol -eq '') {
            $segs[$segs.Count - 1].Eol = $nl
        }
        $segs.AddRange($new)
    }
    elseif ($Hook.Position -eq 'before') {
        $segs.InsertRange($idx, $new)
    }
    else {
        $segs.InsertRange($idx + 1, $new)
    }

    [System.IO.File]::WriteAllText($path, (Join-Segments $segs), $Utf8)
    return @{ Status = 'done'; Message = 'applied' }
}

function Remove-Hooks {
    $files = @($Hooks | ForEach-Object { $_.File } | Select-Object -Unique)
    foreach ($f in $files) {
        $path = Join-Path $Root $f
        if (-not (Test-Path -LiteralPath $path)) {
            Write-Host "missing file, nothing to remove: $f"
            continue
        }
        $text = [System.IO.File]::ReadAllText($path)
        $segs = Get-Segments $text
        $keep = New-Object System.Collections.Generic.List[object]
        $removed = New-Object System.Collections.Generic.List[string]
        $inBlock = $false
        foreach ($s in $segs) {
            $t = $s.Text
            $drop = $false
            if ($inBlock) {
                $drop = $true
                if ($t.Contains('local:cut-to-music end')) { $inBlock = $false }
            }
            elseif ($t.Contains('local:cut-to-music begin')) {
                $drop = $true
                $inBlock = $true
            }
            elseif ($t.Contains($Marker)) {
                $drop = $true
            }
            if ($drop) { $removed.Add($t) } else { $keep.Add($s) }
        }
        if ($removed.Count -gt 0) {
            [System.IO.File]::WriteAllText($path, (Join-Segments $keep), $Utf8)
            Write-Host "removed $($removed.Count) line(s) from ${f}:"
            foreach ($r in $removed) { Write-Host "  - $r" }
        }
        else {
            Write-Host "nothing to remove in $f"
        }
    }
    Write-Host 'Cargo.lock still lists filmcraft-cut-to-music. Before `git pull`, restore it with: git checkout -- Cargo.lock'
}

if ($Mode -eq 'remove') {
    Remove-Hooks
    exit 0
}

$errors = 0
foreach ($h in $Hooks) {
    $r = Invoke-Hook -Hook $h -Mode $Mode
    if ($Mode -eq 'apply' -and $r.Status -eq 'applied') {
        $msg = 'already applied'
    }
    elseif ($Mode -eq 'apply' -and $r.Status -eq 'done') {
        $msg = 'applied'
    }
    else {
        $msg = $r.Message
    }
    if ($r.Status -in @('anchor missing', 'anchor ambiguous', 'missing file')) {
        $errors++
    }
    Write-Host ("hook {0}: {1}" -f $h.Id, $msg)
}

if ($errors -gt 0) {
    Write-Host "$errors hook(s) failed: upstream file changed, adjust the anchor in hooks.ps1."
    exit 1
}
exit 0
