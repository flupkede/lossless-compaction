# One-time elevated install/start of the fast-compaction shim service (WinSW wrapper).
# Clears any stale listener on 11435 first, then installs + starts the service.
# Idempotent: install errors harmlessly when the service already exists, and the
# stop+start always reloads the XML — re-run it after changing shim-service.xml.
$ErrorActionPreference = 'Continue'
Get-NetTCPConnection -LocalPort 11435 -State Listen -ErrorAction SilentlyContinue |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
Start-Sleep 3
$dir = Join-Path $env:USERPROFILE '.fast-compaction'
$svc = Join-Path $dir 'shim-service.exe'
& $svc install
& $svc stop
& $svc start
