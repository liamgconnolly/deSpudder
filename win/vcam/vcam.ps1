# Round 2 Stage 0 item 5 (plans/R2-PLAN.md): install or undo the deSpudder probe media source on this laptop.
# Run from an elevated PowerShell, in the folder that holds vcamsrc.dll (the "vcam" Actions artifact):
#
#   powershell -ExecutionPolicy Bypass -File .\vcam.ps1 install
#   powershell -ExecutionPolicy Bypass -File .\vcam.ps1 undo
#
# install: copies vcamsrc.dll to C:\Program Files\deSpudder\, registers its COM class (HKLM), creates
#          C:\ProgramData\deSpudder\logs where the camera service (LocalService) may write vcamsrc.log and
#          C:\ProgramData\deSpudder\vcam where only this user may write vcamctl's config (LocalService reads it), and
#          registers the "deSpudder probe" camera once with System lifetime (vcamctl register, next to this script).
# undo:    removes the camera (vcamctl unregister) and any leftover camera device, unregisters the class, deletes the DLL (restarting the
#          camera services if they hold it), copies vcamsrc.log to $D\results and deletes C:\ProgramData\deSpudder.
# Both write a before and an after snapshot (registry key, files, folder ACL, camera devices, Smart App Control state)
# to $D\snapshots and print what changed. Nothing here turns Smart App Control or any other protection off.
param([Parameter(Mandatory)][ValidateSet("install", "undo")][string]$Action)
$ErrorActionPreference = "Stop"

$clsid = "{e6d62a67-c1f2-451b-abd4-6bdc757e7863}"      # proto.rs CLSID_VCAM
$key = "HKLM:\Software\Classes\CLSID\$clsid"
$bin = Join-Path $env:ProgramFiles "deSpudder"
$dll = Join-Path $bin "vcamsrc.dll"
$data = Join-Path $env:ProgramData "deSpudder"
$logs = Join-Path $data "logs"
$D = "$env:USERPROFILE\Projects\deSpudder"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
New-Item -ItemType Directory -Force "$D\snapshots", "$D\results" | Out-Null

if (-not [Environment]::Is64BitProcess) { throw "use 64-bit PowerShell (the camera services and vcamsrc.dll are 64-bit)" }
if (Get-Process vcamctl -ErrorAction SilentlyContinue) { throw "stop vcamctl first (Ctrl+C in its window)" }

# Delete (or replace) a file the camera services may hold loaded: retry, restarting them once if it stays locked.
function Free-Dll([scriptblock]$op) {
    for ($i = 0; $i -lt 10; $i++) {
        try { & $op; return } catch {
            if ($i -eq 0) {
                # Both are demand-start services and come back on the next camera use.
                Write-Host "vcamsrc.dll is in use: restarting FrameServer and FrameServerMonitor (open camera apps lose the camera briefly)"
                Restart-Service -Force FrameServerMonitor, FrameServer -ErrorAction SilentlyContinue
            }
            Start-Sleep 1
        }
    }
    & $op   # last try: let its error stop the script
}

if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "run this from an elevated (Administrator) PowerShell"
}

function Snapshot([string]$when) {
    $out = "$D\snapshots\vcam-$Action-$stamp-$when.txt"
    $lines = @("== Smart App Control (0 off, 1 on, 2 evaluation)")
    $lines += "VerifiedAndReputablePolicyState = " + (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy" -ErrorAction SilentlyContinue).VerifiedAndReputablePolicyState
    $lines += "== $key"
    if (Test-Path $key) {
        $lines += Get-ChildItem $key -Recurse | ForEach-Object { $k = $_; $k.Property | ForEach-Object { "$($k.Name) [$_] = $($k.GetValue($_))" } }
        $lines += "(default) = " + (Get-ItemProperty "$key\InprocServer32" -ErrorAction SilentlyContinue).'(default)'
    } else { $lines += "absent" }
    $lines += "== $bin"
    if (Test-Path $bin) {
        $lines += Get-ChildItem $bin -File | ForEach-Object { "$($_.Name) $($_.Length) $((Get-FileHash $_.FullName -Algorithm SHA256).Hash)" }
    } else { $lines += "absent" }
    foreach ($dir in $logs, (Join-Path $data "vcam")) {
        $lines += "== $dir ACL"
        if (Test-Path $dir) { $lines += (Get-Acl $dir).Access | ForEach-Object { "$($_.IdentityReference) $($_.FileSystemRights) $($_.AccessControlType)" } } else { $lines += "absent" }
    }
    $lines += "== camera devices"
    $lines += Get-PnpDevice -Class Camera, Image -ErrorAction SilentlyContinue | Sort-Object InstanceId | ForEach-Object { "$($_.Status) $($_.FriendlyName) $($_.InstanceId)" }
    $lines | Set-Content -Encoding utf8 $out
    Write-Host "snapshot: $out"
    return $out
}

$before = Snapshot "before"
$sac = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy" -ErrorAction SilentlyContinue).VerifiedAndReputablePolicyState
if ($sac -eq 1) { Write-Host "Smart App Control is ON: the camera service may refuse to load the unsigned vcamsrc.dll. Leave it on; the log will show whether it loaded." }

if ($Action -eq "install") {
    $src = Join-Path $PSScriptRoot "vcamsrc.dll"
    if (-not (Test-Path $src)) { throw "vcamsrc.dll is not next to this script ($PSScriptRoot)" }
    # A folder (or a junction) someone else made at this name first would keep them its owner: refuse it.
    if ((Test-Path $data) -and ((Get-Item $data -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw "$data is a link: remove it first" }
    New-Item -ItemType Directory -Force $bin, $logs | Out-Null
    Free-Dll { Copy-Item -Force $src $dll }
    # Only Administrators and SYSTEM own the data folder (ProgramData would let any user create files in it, and undo
    # deletes it recursively); LocalService (S-1-5-19), which runs Frame Server, may write the logs folder, and Users may
    # read it (the log holds counts and names only).
    & icacls $data /setowner "*S-1-5-32-544" /T /C | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls $data /setowner failed ($LASTEXITCODE)" }
    & icacls $data /inheritance:r /grant:r "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-18:(OI)(CI)F" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls $data failed ($LASTEXITCODE)" }
    & icacls $logs /grant "*S-1-5-19:(OI)(CI)M" "*S-1-5-32-545:(OI)(CI)RX" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls $logs failed ($LASTEXITCODE)" }
    $cfg = Join-Path $data "vcam"
    New-Item -ItemType Directory -Force $cfg | Out-Null
    # Elevation keeps the same user when it is an administrator account; elevating as another account would give that
    # account the camera (CurrentUser access) and this folder.
    $me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    & icacls $cfg /grant "*$($me):(OI)(CI)M" "*S-1-5-19:(OI)(CI)RX" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls $cfg failed ($LASTEXITCODE)" }
    $p = Start-Process regsvr32 -ArgumentList "/s", "`"$dll`"" -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "regsvr32 failed ($($p.ExitCode))" }
    & (Join-Path $PSScriptRoot "vcamctl.exe") register
    if ($LASTEXITCODE -ne 0) { throw "vcamctl register failed ($LASTEXITCODE)" }
    Write-Host "installed. Undo: powershell -ExecutionPolicy Bypass -File .\vcam.ps1 undo"
} else {
    $ctl = Join-Path $PSScriptRoot "vcamctl.exe"
    if (Test-Path $ctl) { & $ctl unregister; if ($LASTEXITCODE -ne 0) { Write-Host "vcamctl unregister failed: removing the device below" } }
    # The device itself, if unregister could not remove it (or an older Session-lifetime build left one behind).
    Get-PnpDevice -FriendlyName "deSpudder probe*" -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host "removing leftover device $($_.InstanceId)"
        & pnputil /remove-device $_.InstanceId | Out-Null
    }
    if (Test-Path $dll) { Start-Process regsvr32 -ArgumentList "/u", "/s", "`"$dll`"" -Wait | Out-Null }
    if (Test-Path $key) { Remove-Item -Recurse -Force $key }
    if (Test-Path $dll) { Free-Dll { Remove-Item -Force $dll } }
    if ((Test-Path $bin) -and -not (Get-ChildItem $bin)) { Remove-Item $bin }
    $log = Join-Path $logs "vcamsrc.log"
    if (Test-Path $log) { Copy-Item $log "$D\results\vcamsrc-$stamp.log"; Write-Host "log kept: $D\results\vcamsrc-$stamp.log" }
    if (Test-Path $data) { Remove-Item -Recurse -Force $data }
    Write-Host "undone."
}

$after = Snapshot "after"
Write-Host "== changes (<= before, => after)"
Compare-Object (Get-Content $before) (Get-Content $after) | ForEach-Object { "$($_.SideIndicator) $($_.InputObject)" }
