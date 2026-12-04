param(
    [switch]$Install,
    [switch]$WithModel,
    [switch]$Headless,
    [int]$Port = 8501,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if ($PSBoundParameters.ContainsKey('Python')) {
        $demoPython = $Python
    } else {
        $demoPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $demoPython)) {
            & $Python -m venv .venv
            if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Use -Python with an existing environment.' }
        }
    }
    $modules = @('streamlit')
    if ($WithModel) { $modules += @('torch', 'transformers', 'sklearn', 'numpy') }
    & $demoPython -c 'import importlib.util, sys; sys.exit(not all(map(importlib.util.find_spec, sys.argv[1:])))' @modules
    if ($Install -or $LASTEXITCODE -ne 0) {
        $requirements = if ($WithModel) { 'requirements-model.txt' } else { 'requirements.txt' }
        & $demoPython -m pip install -r $requirements
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    }
    $arguments = @('-m', 'streamlit', 'run', 'app.py', '--server.address', '127.0.0.1',
                   '--server.port', "$Port", '--browser.gatherUsageStats', 'false')
    if ($Headless) { $arguments += @('--server.headless', 'true') }
    & $demoPython @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Streamlit exited with an error.' }
} finally {
    Pop-Location
}
