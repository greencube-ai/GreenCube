# Builds GreenCube on Windows with one command:
#   powershell -ExecutionPolicy Bypass -File build.ps1
# It looks for the tools it needs first and says what is missing.
#   -InstallTools   installs the missing ones with winget
#   -Cpu            leaves out the graphics card (no Vulkan SDK needed)
#   -Dev            opens the app while you edit the code, instead of making an installer
param([switch]$InstallTools, [switch]$Cpu, [switch]$Dev)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Update-Path {
  $env:Path = @($env:Path, [Environment]::GetEnvironmentVariable('Path', 'Machine'), [Environment]::GetEnvironmentVariable('Path', 'User')) -join ';'
  if (-not $env:VULKAN_SDK) { $env:VULKAN_SDK = [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'Machine') }
}
function Test-Command($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
function Test-Node {
  if (-not (Test-Command node)) { return $false }
  [int]((node --version) -replace '^v(\d+).*', '$1') -ge 20
}
function Test-CppTools {
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not (Test-Path $vswhere)) { return $false }
  [bool](& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
}
function Get-MissingTools {
  if (-not (Test-Node)) { @{ Name = 'Node.js 20 or newer'; Id = 'OpenJS.NodeJS.LTS' } }
  if (-not (Test-Command cargo)) { @{ Name = 'Rust'; Id = 'Rustlang.Rustup' } }
  if (-not (Test-Command cmake)) { @{ Name = 'CMake'; Id = 'Kitware.CMake' } }
  if (-not (Test-Command ninja)) { @{ Name = 'Ninja'; Id = 'Ninja-build.Ninja' } }
  if (-not (Test-CppTools)) {
    @{ Name = 'Visual Studio C++ Build Tools'; Id = 'Microsoft.VisualStudio.2022.BuildTools'
       Extra = @('--override', '--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended') }
  }
  if (-not $Cpu -and -not $env:VULKAN_SDK) { @{ Name = 'Vulkan SDK (or build with -Cpu)'; Id = 'KhronosGroup.VulkanSDK' } }
}

Update-Path
$missing = @(Get-MissingTools)
if ($missing.Count -and $InstallTools) {
  foreach ($tool in $missing) {
    Write-Host "Installing $($tool.Name)..."
    $extra = @($tool.Extra | Where-Object { $_ })
    & winget install --exact --id $tool.Id --accept-package-agreements --accept-source-agreements @extra
  }
  Update-Path
  $missing = @(Get-MissingTools)
}
if ($missing.Count) {
  Write-Host "`nStill needed before GreenCube can be built:`n"
  foreach ($tool in $missing) { Write-Host "  - $($tool.Name)" }
  Write-Host "`nInstall them all with:  powershell -ExecutionPolicy Bypass -File build.ps1 -InstallTools"
  Write-Host "Just installed them? Close this window, open a new one and try again."
  exit 1
}

function Invoke-Step($title, $command) {
  Write-Host "`n== $title"
  & $command
  if ($LASTEXITCODE -ne 0) { Write-Host "`nThis step failed: $title"; exit 1 }
}

# A short folder: the engine's build goes past Windows' 260-letter limit for file paths.
if (-not $env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR = "$env:SystemDrive\gcb" }
$env:CMAKE_GENERATOR = 'Ninja'
$features = @(if (-not $Cpu) { '--features'; 'vulkan' })

Invoke-Step 'Getting the parts of the interface' { npm ci --no-audit --no-fund }
Invoke-Step 'Getting the picture engine' { npm run fetch:sd-engine }
if ($Dev) { npx tauri dev @features; exit $LASTEXITCODE }
Invoke-Step 'Building GreenCube (the first time takes a while)' {
  npx tauri build @features --bundles nsis --config .github/tauri.ci-unsigned.json
}
$installer = Get-ChildItem "$env:CARGO_TARGET_DIR\release\bundle\nsis\*.exe" | Sort-Object LastWriteTime | Select-Object -Last 1
Write-Host "`nDone. Your installer: $($installer.FullName)"
