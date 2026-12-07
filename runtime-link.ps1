# Idealized: its own runtime (Python packages, ArWen, CUDA, the microphysics tables, the kernel and weather caches),
# in this folder's "runtime" (or IDEALIZED_RUNTIME), not shared with OARHT or other versions: an OARHT update or
# another fork never changes the packages Idealized runs on.  A "runtime" left as a junction to OARHT's shared
# runtime (how the fork began) is replaced by a real folder; what it pointed to is left as it was.
#
#   runtime-link.ps1 -Project <folder>          make sure the runtime folder is there, print its path
#   runtime-link.ps1 -Project <folder> -Check   exit 1 if the packages this version needs changed since the
#                                               last setup (Setup.cmd then installs just the difference)
#   runtime-link.ps1 -Project <folder> -Stamp   record that setup finished for this version's packages
param([string]$Project = $PSScriptRoot, [switch]$Check, [switch]$Stamp, [switch]$Quiet, [string[]]$SearchRoots)
$ErrorActionPreference = 'Stop'
$Project = (Resolve-Path -LiteralPath $Project).Path.TrimEnd('\')
$local = Join-Path $Project 'runtime'
$rt = if ($env:IDEALIZED_RUNTIME) { $env:IDEALIZED_RUNTIME.TrimEnd('\') } else { $local }

function Say($m) { if (-not $Quiet) { [Console]::Error.WriteLine($m) } }
function IsLink($p) {
    $i = Get-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue
    return [bool]($i -and ($i.Attributes -band [IO.FileAttributes]::ReparsePoint))
}

# --- the packages this version needs, and whether setup installed exactly those
function PackagesHash {
    $text = ''
    foreach ($f in 'requirements.txt', 'requirements-cpu.txt', 'constraints.txt') {
        $p = Join-Path $Project $f
        if (Test-Path -LiteralPath $p) { $text += (Get-Content -LiteralPath $p -Raw) }
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    return [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text))).Replace('-', '')
}
$stampFile = Join-Path $rt 'setup-stamp.txt'
if ($Check) {
    if ((IsLink $local) -and -not $env:IDEALIZED_RUNTIME) { exit 1 }     # still OARHT's: set up its own
    if (-not (Test-Path -LiteralPath $stampFile)) { exit 1 }
    if ((Get-Content -LiteralPath $stampFile -Raw).Trim() -ne (PackagesHash)) { exit 1 }
    exit 0
}
if ($Stamp) { Set-Content -LiteralPath $stampFile -Value (PackagesHash) -Encoding ASCII; exit 0 }

# --- a junction to a shared runtime: off (removes the link only, never what it points to)
if ((IsLink $local) -and $rt -eq $local) {
    [IO.Directory]::Delete($local)
    Say "runtime was OARHT's shared one: Idealized now sets up its own in $local"
}
New-Item -ItemType Directory -Force -Path $rt | Out-Null
# outside the folder (IDEALIZED_RUNTIME): this folder's "runtime" a junction to it, as the launcher expects
if ($rt -ne $local) {
    if ((IsLink $local) -and ((Get-Item -LiteralPath $local -Force).Target -ne $rt)) { [IO.Directory]::Delete($local) }
    if (-not (Test-Path -LiteralPath $local)) { New-Item -ItemType Junction -Path $local -Target $rt | Out-Null }
}
Write-Output $rt
exit 0
