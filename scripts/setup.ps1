[CmdletBinding()]
param()

# Portable development tools only. No system PATH or registry changes.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$projectRoot = Split-Path -Parent $PSScriptRoot
$toolsRoot = Join-Path $projectRoot '.tools'
$downloads = Join-Path $toolsRoot 'downloads'
$sdkRoot = Join-Path $toolsRoot 'android-sdk'
New-Item -ItemType Directory -Force -Path $toolsRoot, $downloads, $sdkRoot | Out-Null

function Get-VerifiedArchive {
    param([string]$Url, [string]$FileName, [string]$Sha256)
    $archive = Join-Path $downloads $FileName
    if (-not (Test-Path -LiteralPath $archive)) {
        Write-Output "Downloading $FileName..." | Out-Host
        Invoke-WebRequest -Uri $Url -OutFile $archive
    }
    $actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash
    if ($actual -ne $Sha256) { throw "Checksum mismatch for $FileName. Remove the archive and retry." }
    return $archive
}

$jdkRoot = Join-Path $toolsRoot 'jdk\jdk-17.0.20.1+1'
if (-not (Test-Path -LiteralPath (Join-Path $jdkRoot 'bin\javac.exe'))) {
    $archive = Get-VerifiedArchive `
        'https://github.com/adoptium/temurin17-binaries/releases/download/jdk-17.0.20.1%2B1/OpenJDK17U-jdk_x64_windows_hotspot_17.0.20.1_1.zip' `
        'jdk17.zip' 'e53a79c3c3d86865bd7e787903884331068e71321714ffd44f145785affc7cb0'
    Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $toolsRoot 'jdk') -Force
}
if (-not (Test-Path -LiteralPath (Join-Path $toolsRoot 'gradle-8.9\bin\gradle.bat'))) {
    $archive = Get-VerifiedArchive 'https://services.gradle.org/distributions/gradle-8.9-bin.zip' `
        'gradle-8.9-bin.zip' 'd725d707bfabd4dfdc958c624003b3c80accc03f7037b5122c4b1d0ef15cecab'
    Expand-Archive -LiteralPath $archive -DestinationPath $toolsRoot -Force
}
$sdkManager = Join-Path $sdkRoot 'cmdline-tools\latest\bin\sdkmanager.bat'
if (-not (Test-Path -LiteralPath $sdkManager)) {
    $archive = Get-VerifiedArchive 'https://dl.google.com/android/repository/commandlinetools-win-15859902_latest.zip' `
        'commandlinetools.zip' '90ae805d20434428bffcb699c290860f19bb5f66a67e6b330067e3de801fb04a'
    $commandlineRoot = Join-Path $sdkRoot 'cmdline-tools'
    Expand-Archive -LiteralPath $archive -DestinationPath $commandlineRoot -Force
    Rename-Item -LiteralPath (Join-Path $commandlineRoot 'cmdline-tools') -NewName 'latest'
}
$env:JAVA_HOME = $jdkRoot
$env:ANDROID_HOME = $sdkRoot
$env:ANDROID_SDK_ROOT = $sdkRoot
$env:Path = "$(Join-Path $jdkRoot 'bin');$env:Path"
Write-Output 'Review and accept the Android SDK licenses when prompted.'
& $sdkManager "--sdk_root=$sdkRoot" --licenses
if ($LASTEXITCODE -ne 0) { throw "SDK license setup failed with exit code $LASTEXITCODE." }
& $sdkManager "--sdk_root=$sdkRoot" 'platform-tools' 'platforms;android-35' 'build-tools;34.0.0' 'build-tools;35.0.0' 'extras;google;usb_driver'
if ($LASTEXITCODE -ne 0) { throw "SDK package setup failed with exit code $LASTEXITCODE." }
Write-Output 'Portable Android build tools are ready. Run scripts/build.ps1 to create the debug APK.'
