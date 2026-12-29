<#
Run Python in the current Windows environment with the tested CuPy FFT configuration.
Examples
    .\scripts\windows_gpu.ps1 -m pytest -q
    .\scripts\windows_gpu.ps1 -m kane3d --help
Set KANE3D_PYTHON to a specific interpreter path if the environment is not activated.
The caller's accelerator selection and thread settings are restored on exit.
#>
$pythonCommand = if ($env:KANE3D_PYTHON) { $env:KANE3D_PYTHON } else { "python" }
$settings = @{
    CUPY_ACCELERATORS = "cub"
    PYTHONUTF8 = "1"
    OPENBLAS_NUM_THREADS = "1"
    MKL_NUM_THREADS = "1"
    OMP_NUM_THREADS = "1"
}
$previousSettings = @{}
foreach ($name in $settings.Keys) {
    $previousSettings[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}
$result = 1
try {
    foreach ($name in $settings.Keys) {
        [Environment]::SetEnvironmentVariable($name, $settings[$name], "Process")
    }
    & $pythonCommand @args
    $result = $LASTEXITCODE
}
finally {
    foreach ($name in $settings.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previousSettings[$name], "Process")
    }
}
exit $result
