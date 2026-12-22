$listeners = Get-NetTCPConnection -State Listen -LocalAddress '127.0.0.1' -LocalPort 8765 -ErrorAction SilentlyContinue
foreach ($listener in $listeners) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($process.ParentProcessId)"
    if ($process.CommandLine -notmatch ' -m uvicorn bench\.api:app --host 127\.0\.0\.1 --port 8765$' -or $parent.CommandLine -notmatch ' run\.py"?$') {
        Write-Warning 'Port 8765 is in use by a different server.'
        continue
    }
    $module = Get-Process -Id $listener.OwningProcess -Module | Where-Object { $_.FileName.StartsWith($PSScriptRoot + '\', [StringComparison]::OrdinalIgnoreCase) }
    if ($module) {
        Stop-Process -Id $listener.OwningProcess
        Write-Output 'Stopped Evidence Bench.'
    } else {
        Write-Warning 'Could not verify the project directory. No process was stopped.'
    }
}
