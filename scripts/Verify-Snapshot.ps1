[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$root = Join-Path $repo 'frozen'
$files = @(Import-Csv -LiteralPath (Join-Path $repo 'snapshot\SHA256.csv'))
if ($files.Count -eq 0) { throw 'Empty snapshot manifest' }
$expected = @{}
$failures = @()
foreach ($file in $files) {
    $expected[$file.path] = $true
    $path = Join-Path $root $file.path
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        $failures += "Missing $($file.path)"
        continue
    }
    $item = Get-Item -Force -LiteralPath $path
    if ($item.Length -ne [long]$file.bytes -or
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $file.sha256) {
        $failures += "Changed $($file.path)"
    }
    if (-not $item.IsReadOnly) { $failures += "Writable $($file.path)" }
}
foreach ($item in Get-ChildItem -LiteralPath $root -Force -Recurse -File) {
    $name = [IO.Path]::GetRelativePath($root, $item.FullName)
    if (-not $expected.ContainsKey($name)) { $failures += "Unexpected $name" }
}
if ($failures.Count) { throw ($failures -join [Environment]::NewLine) }
"Verified $($files.Count) read-only files with SHA-256. Total bytes $((($files | ForEach-Object { [long]$_.bytes }) | Measure-Object -Sum).Sum)"

