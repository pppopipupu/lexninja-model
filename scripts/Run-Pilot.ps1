[CmdletBinding()]
param(
    [string]$Python = 'python',
    [ValidateRange(1, 64)][int]$Environments = 12,
    [ValidateRange(1, 1000000)][int]$Updates = 4,
    [ValidateRange(10, 86400)][int]$Seconds = 150,
    [switch]$DualClip,
    [switch]$Tuned,
    [string]$Preset = 'lex-loop-8m',
    [switch]$ActorGraphs,
    [switch]$Fast,
    [switch]$LearnerGraphs,
    [ValidateRange(1, 64)][int]$MinGroup = 4,
    [ValidateRange(1, 64)][int]$Actors = 1,
    [ValidateRange(512, 8192)][int]$IterationSamples = 2048,
    [ValidateRange(1, 512)][int]$MicroBatch = 64,
    [ValidateRange(1, 1000000)][int]$MicroTokens = 8192
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
Push-Location -LiteralPath "$repo\src\SpireNet\py"
try {
    if ($Tuned) {
        if (-not $PSBoundParameters.ContainsKey('Preset')) { $Preset = 'lex-bw-8m' }
        if (-not $PSBoundParameters.ContainsKey('Environments')) { $Environments = 32 }
        if (-not $PSBoundParameters.ContainsKey('MinGroup')) { $MinGroup = 12 }
        if (-not $PSBoundParameters.ContainsKey('MicroBatch')) { $MicroBatch = 256 }
        $ActorGraphs = $true
        $LearnerGraphs = $true
    }
    if ($Tuned -or $Fast -or $LearnerGraphs) {
        & $Python -B -c 'from spire import _native, _pipemux'
        if ($LASTEXITCODE) { throw 'Build the native extensions first with .\scripts\Build-Headless.ps1 -Native.' }
    }
    $config = Get-Content -LiteralPath 'configs/runs/lex-a0-loop8-pilot.json' -Raw | ConvertFrom-Json -AsHashtable
    $variant = if ($DualClip) { 'dual3' } else { 'ppo' }
    $config.run_name = "lex-a0-loop8-$variant-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
    $config.hosts.envs_per_actor = $Environments
    $config.actor.max_batch = $Environments
    $config.actor.min_group = [math]::Min($MinGroup, $Environments)
    $config.actor.actors = $Actors
    $config.model.preset = $Preset
    $config.ppo.micro_batch = $MicroBatch
    $config.actor.use_graphs = $ActorGraphs.IsPresent
    $config.learner.fast = $Fast.IsPresent -or $LearnerGraphs.IsPresent
    $config.learner.cuda_graphs = $LearnerGraphs.IsPresent
    $config.learner.iteration_samples = $IterationSamples
    $config.learner.micro_tokens = $MicroTokens
    $config.actor.report_interval = 2.0
    $config.metrics_interval_s = 2.0
    $config.max_updates = $Updates
    $config.duration_s = $Seconds
    if ($DualClip) { $config.ppo.dual_clip = 3.0 }
    $file = "$repo\logs\$($config.run_name).json"
    $config | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $file
    $run = "$repo\src\SpireNet\runs\$($config.run_name)"
    Write-Output "Pilot directory $run"
    & $Python -B -u -m spire.train --config $file
    if ($LASTEXITCODE) { throw "Training failed. See $run" }
    $state = Get-Content -LiteralPath "$run\train_state.json" -Raw | ConvertFrom-Json
    $state | Select-Object updates,samples_seen,decisions,games,elapsed,aborted,overflow,errors,crashes
    if ($state.updates -lt 1) { throw 'No update completed before the time limit' }
}
finally {
    Pop-Location
}
