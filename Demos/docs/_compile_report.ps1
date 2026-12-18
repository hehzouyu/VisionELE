$ErrorActionPreference = "Continue"
$d = $PSScriptRoot
$desk = Join-Path $env:USERPROFILE "Desktop"
$tmp = Join-Path (Split-Path $d -Parent) ".tmp_tex"

New-Item -ItemType Directory -Force -Path $tmp, (Join-Path $tmp "var"), (Join-Path $tmp "cache") | Out-Null
$env:TMP = $tmp
$env:TEMP = $tmp
$env:TEXMFVAR = Join-Path $tmp "var"
$env:TEXMFCACHE = Join-Path $tmp "cache"

$roots = @(
  "D:\TexLIVE", "C:\texlive", "D:\texlive", "E:\texlive",
  "C:\Program Files\MiKTeX", "C:\Program Files (x86)\MiKTeX",
  (Join-Path $env:LOCALAPPDATA "Programs\MiKTeX"),
  (Join-Path $env:APPDATA "MiKTeX"),
  "C:\Program Files\texlive", "D:\Program Files\MiKTeX"
)
$tex = $null
foreach ($r in $roots) {
  if ($tex) { break }
  if (Test-Path -LiteralPath $r) {
    $f = Get-ChildItem -LiteralPath $r -Recurse -Filter xelatex.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { $tex = $f.FullName }
  }
}
if (-not $tex) {
  $c = Get-Command xelatex -ErrorAction SilentlyContinue
  if ($c) { $tex = $c.Source }
}
"XELATEX=$tex"
if (-not $tex) {
  "RESULT=NOTFOUND"
  exit 0
}

Set-Location $d
$name = "Demos_Codebase_Analysis"
& $tex -interaction=nonstopmode "$name.tex" > $null 2>&1
& $tex -interaction=nonstopmode "$name.tex" > $null 2>&1
$pdf = Join-Path $d "$name.pdf"
"PDF_LOCAL=" + (Test-Path -LiteralPath $pdf)
Copy-Item -LiteralPath (Join-Path $d "$name.tex") -Destination $desk -Force
if (Test-Path -LiteralPath $pdf) { Copy-Item -LiteralPath $pdf -Destination $desk -Force }
"PDF_DESK=" + (Test-Path -LiteralPath (Join-Path $desk "$name.pdf"))
$log = Join-Path $d "$name.log"
if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 25 }
