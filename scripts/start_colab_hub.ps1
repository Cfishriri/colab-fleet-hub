$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = '1'
$python = Join-Path $PWD '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = 'python.exe' }
$entry = Join-Path $PSScriptRoot 'colab_hub.py'
$settings = & $python $entry config show --json
if ($LASTEXITCODE -ne 0) { throw 'Cannot read hub settings. Check Python 3.11+ and the local profile.' }
$settings = $settings | ConvertFrom-Json
if (-not $settings.hf_repo_id -or -not $settings.token_configured) {
    $repo = $settings.hf_repo_id
    $kind = $settings.hf_repo_type
    if (-not $repo) {
        $repo = Read-Host 'HF private repository (e.g. namespace/repo-name)'
        if (-not $repo) { throw 'HF repository ID is required.' }
        $kind = Read-Host 'HF repository type [dataset] or model'
        if (-not $kind) { $kind = 'dataset' }
    }
    $options = @('config', 'set', '--hf-repo-id', $repo, '--hf-repo-type', $kind)
    if (-not $settings.token_configured) { $options += '--save-token' }
    & $python $entry @options
    if ($LASTEXITCODE -ne 0) { throw 'Setup failed. Check the OS credential vault and hub dependencies.' }
}
Write-Host 'Fishlab — Colab Fleet Hub is starting. Keep this window open while using the dashboard.'
& $python $entry server start --open
exit $LASTEXITCODE
