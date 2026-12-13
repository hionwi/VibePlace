[CmdletBinding()]
param(
    [string[]]$Tasks = @('assembleDebug'),
    [switch]$Offline
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$toolsRoot = Join-Path $projectRoot '.tools'
$portableJdk = Get-ChildItem -LiteralPath (Join-Path $toolsRoot 'jdk') -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'bin\javac.exe') } |
    Select-Object -First 1
if ($portableJdk) { $env:JAVA_HOME = $portableJdk.FullName }
if (-not $env:JAVA_HOME -or -not (Test-Path -LiteralPath (Join-Path $env:JAVA_HOME 'bin\javac.exe'))) {
    throw 'JDK 17 is required. Run scripts/setup.ps1 first, or configure JAVA_HOME.'
}
$portableSdk = Join-Path $toolsRoot 'android-sdk'
if (Test-Path -LiteralPath (Join-Path $portableSdk 'platforms\android-35\android.jar')) {
    $env:ANDROID_HOME = $portableSdk
    $env:ANDROID_SDK_ROOT = $portableSdk
}
if (-not $env:ANDROID_HOME) { throw 'Android SDK 35 is required. Run scripts/setup.ps1 first.' }
$env:Path = "$(Join-Path $env:JAVA_HOME 'bin');$env:Path"
$gradle = Join-Path $toolsRoot 'gradle-8.9\bin\gradle.bat'
if (-not (Test-Path -LiteralPath $gradle)) { throw 'Gradle 8.9 is required. Run scripts/setup.ps1 first.' }
$gradleArguments = @('--no-daemon', '--console=plain', '-p', $projectRoot) + $Tasks
if ($Offline) { $gradleArguments += '--offline' }
& $gradle @gradleArguments
if ($LASTEXITCODE -ne 0) { throw "Gradle failed with exit code $LASTEXITCODE." }
