# Custom actions of the deSpudder MSI (despudder.wxs). Windows Installer runs this copy from C:\Program Files\deSpudder,
# hidden, as SYSTEM:
#   start      registers the logon task "deSpudder" from task.xml (vcamctl serve --enhance for every user who signs in,
#              not elevated, no console window: conhost --headless; on battery too; no time limit) and starts it now
#   stop       stops the installed vcamctl and settings app (deSpudder.exe), deletes the task, removes a leftover "deSpudder probe" camera device and, if
#              the camera services still hold vcamsrc.dll, restarts them (as win/vcam/vcam.ps1 undo does)
#   uninstall  stop, then deletes C:\ProgramData\deSpudder (logs, models)
param([Parameter(Mandatory)][ValidateSet("start", "stop", "uninstall")][string]$Action)
$ErrorActionPreference = "Stop"
$task = "deSpudder"

if ($Action -eq "start") {
    Register-ScheduledTask -TaskName $task -Xml (Get-Content -Raw (Join-Path $PSScriptRoot "task.xml")) -Force | Out-Null
    # Best effort: otherwise the camera appears at the next sign-in.
    Start-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
    exit 0
}

# Only the installed copies: a dev copy run from elsewhere is left alone.
Get-Process vcamctl, deSpudder -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$PSScriptRoot\*" } | Stop-Process -Force -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName $task -Confirm:$false -ErrorAction SilentlyContinue
# A session camera goes away when its process ends; one left by a crash stays until removed.
Start-Sleep 2
Get-PnpDevice -FriendlyName "deSpudder probe" -ErrorAction SilentlyContinue | ForEach-Object { & pnputil /remove-device $_.InstanceId | Out-Null }

# Frame Server keeps the media source loaded; Windows Installer could then only replace or delete it at a reboot.
$dll = Join-Path $PSScriptRoot "vcamsrc.dll"
function Locked { try { [IO.File]::Open($dll, "Open", "ReadWrite", "None").Dispose(); $false } catch { $true } }
if ((Test-Path $dll) -and (Locked)) {
    # Both are demand-start services and come back on the next camera use; open camera apps lose the camera briefly.
    Restart-Service -Force FrameServerMonitor, FrameServer -ErrorAction SilentlyContinue
    for ($i = 0; $i -lt 10 -and (Locked); $i++) { Start-Sleep 1 }
}

if ($Action -eq "uninstall") {
    $data = Join-Path $env:ProgramData "deSpudder"
    # Never fails the uninstall over a file still in use: Remove-Item reports what it left.
    if (Test-Path $data) { Remove-Item -Recurse -Force $data -ErrorAction Continue }
}
exit 0
