param(
    [ValidateRange(-127,127)][int]$Steer = 0,
    [ValidateRange(-127,127)][int]$StickY = 0,
    [switch]$Accelerate,
    [switch]$Brake,
    [switch]$Item,
    [switch]$Drift,
    [ValidateRange(1,120)][int]$Frames = 30
)
$ErrorActionPreference = 'Stop'
$runtimePath = Join-Path $PSScriptRoot 'runtime'
[System.IO.Directory]::CreateDirectory($runtimePath) | Out-Null
$actionPath = Join-Path $runtimePath 'action.txt'
$pendingPath = Join-Path $runtimePath ('action.' + [guid]::NewGuid().ToString('N') + '.tmp')
$backupPath = $pendingPath + '.bak'
$commandId = [guid]::NewGuid().ToString('N')
$line = "$commandId $Steer $StickY $([int]$Accelerate.IsPresent) $([int]$Brake.IsPresent) $([int]$Item.IsPresent) $([int]$Drift.IsPresent) $Frames"
try {
    [System.IO.File]::WriteAllText($pendingPath, $line + [Environment]::NewLine, [System.Text.Encoding]::ASCII)
    if ([System.IO.File]::Exists($actionPath)) {
        [System.IO.File]::Replace($pendingPath, $actionPath, $backupPath)
    } else {
        [System.IO.File]::Move($pendingPath, $actionPath)
    }
} finally {
    if (Test-Path -LiteralPath $pendingPath) { Remove-Item -LiteralPath $pendingPath }
    if (Test-Path -LiteralPath $backupPath) { Remove-Item -LiteralPath $backupPath }
}
Write-Output "P2 command sent: steer=$Steer, frames=$Frames"
