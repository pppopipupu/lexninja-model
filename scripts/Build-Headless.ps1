[CmdletBinding()]
param([string]$Python = 'python', [switch]$Native)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:PYTHONUTF8 = '1'
$env:SPIRE_LEX = '1'
$project = Join-Path $repo 'src\SpireNet\host'
$game = Join-Path $repo 'frozen\game'
$pin = Get-Content -LiteralPath "$repo\snapshot\snapshot.json" -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath "$repo\snapshot\SHA256.csv").Hash -ne $pin.manifestSha256) {
    throw 'Unexpected snapshot manifest'
}
& "$PSScriptRoot\Verify-Snapshot.ps1"
Push-Location -LiteralPath $project
try {
    if (-not (Test-Path -LiteralPath 'game\sts2.dll')) {
        & $Python -B tools/prepare_game_dir.py $game
        if ($LASTEXITCODE) { throw 'Game preparation failed' }
    }
    foreach ($assembly in Get-ChildItem -LiteralPath game -File -Filter '*.dll') {
        $original = Join-Path "$game\data_sts2_windows_x86_64" $assembly.Name
        if ((Get-FileHash -LiteralPath $assembly.FullName).Hash -ne (Get-FileHash -LiteralPath $original).Hash) {
            throw "Mismatched assembly $($assembly.Name)"
        }
    }
    & .\make-publicized.ps1
    dotnet build SpireHost/SpireHost.csproj -c Release -nodeReuse:false -v:q
    if ($LASTEXITCODE) { throw 'SpireHost build failed' }
    $binary = 'out/bin/SpireHost/release/SpireHost.dll'
    dotnet $binary --export-vocab out/lex-vocab --merge vocab/vocab.json
    if ($LASTEXITCODE) { throw 'Vocabulary export failed' }
    dotnet $binary --determinism --characters LEX_NINJA2_CHARACTER_LEX_NINJA2 --ascensions 0,10 --runs 8 --seed-base 42 --vocab-dir out/lex-vocab
    if ($LASTEXITCODE) { throw 'Determinism test failed' }
    if ($Native) {
        & $Python -B "$repo\src\SpireNet\py\native\build.py"
        if ($LASTEXITCODE) { throw 'Native extension build failed' }
    }
    & $Python -B "$repo\tools\smoke.py"
    if ($LASTEXITCODE) { throw 'LexNinja protocol test failed' }
}
finally {
    Pop-Location
}
