[CmdletBinding()]
param(
    [ValidateSet('Status', 'Install', 'Launch', 'Pull')]
    [string]$Action = 'Status',
    [string]$Serial,
    [string]$Apk,
    [string]$Destination,
    [string]$Package = 'com.vibeplace.collector'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$adb = Join-Path $projectRoot '.tools\android-sdk\platform-tools\adb.exe'
if (-not (Test-Path -LiteralPath $adb)) {
    $adbCommand = Get-Command adb -ErrorAction SilentlyContinue
    if (-not $adbCommand) { throw 'ADB is required. Run scripts/setup.ps1 first.' }
    $adb = $adbCommand.Source
}
$deviceLines = @(& $adb devices | Where-Object { $_ -match '^\S+\s+(device|unauthorized|offline)\b' })
if ($LASTEXITCODE -ne 0) { throw 'Could not communicate with the ADB server.' }
if (-not $Serial) {
    if ($deviceLines.Count -eq 0) {
        throw 'No Android debugging device. On the phone, enable Developer options > USB debugging, reconnect USB, and accept the computer authorization prompt.'
    }
    if ($deviceLines.Count -gt 1) { throw 'Multiple Android devices are connected; specify -Serial explicitly.' }
    $Serial = ($deviceLines[0] -split '\s+')[0]
}
$selectedLine = $deviceLines | Where-Object { ($_ -split '\s+')[0] -eq $Serial }
if (-not $selectedLine) { throw 'The selected Android device is not connected.' }
$state = ($selectedLine -split '\s+')[1]
if ($state -eq 'unauthorized') { throw 'Unlock the phone and accept the USB debugging authorization prompt.' }
if ($state -ne 'device') { throw "Android debugging device is $state. Reconnect USB and try again." }
$adbArguments = @('-s', $Serial)

switch ($Action) {
    'Status' {
        $model = (& $adb @adbArguments shell getprop ro.product.model).Trim()
        $android = (& $adb @adbArguments shell getprop ro.build.version.release).Trim()
        $api = (& $adb @adbArguments shell getprop ro.build.version.sdk).Trim()
        Write-Output "Connected: $model; Android $android; API $api"
    }
    'Install' {
        if (-not $Apk) { $Apk = Join-Path $projectRoot 'app\build\outputs\apk\debug\app-debug.apk' }
        if (-not (Test-Path -LiteralPath $Apk)) { throw "APK not found: $Apk. Build the app first." }
        & $adb @adbArguments install -r $Apk
        if ($LASTEXITCODE -ne 0) { throw "APK install failed with exit code $LASTEXITCODE." }
    }
    'Launch' {
        & $adb @adbArguments shell am start -n "$Package/.MainActivity"
        if ($LASTEXITCODE -ne 0) { throw "App launch failed with exit code $LASTEXITCODE." }
    }
    'Pull' {
        if (-not $Destination) { $Destination = Join-Path $projectRoot "data\phone-$(Get-Date -Format 'yyyyMMdd-HHmmss')" }
        New-Item -ItemType Directory -Path $Destination -Force | Out-Null
        & $adb @adbArguments pull "/sdcard/Android/data/$Package/files" $Destination
        if ($LASTEXITCODE -ne 0) { throw "Data transfer failed with exit code $LASTEXITCODE." }
        Write-Output "Phone files copied to $Destination"
    }
}
