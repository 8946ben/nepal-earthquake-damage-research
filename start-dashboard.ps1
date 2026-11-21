$ErrorActionPreference = "Stop"
$main = $PSScriptRoot
$server = "C:\Users\ben\.agents\skills\fishgroup\scripts\fishgroup.js"
$port = 8787
$url = "http://127.0.0.1:$port"

$running = Get-CimInstance Win32_Process -Filter "Name='node.exe'" |
    Where-Object { $_.CommandLine -like "*fishgroup.js*serve*" }
if ($running) {
    Write-Host "Dashboard already running (PID: $($running.ProcessId))"
} else {
    Start-Process node -ArgumentList $server, "serve", "--main", ".", "--port", "$port" -WorkingDirectory $main -WindowStyle Hidden
    Write-Host "Dashboard started: $url"
    Start-Sleep -Seconds 3
}
Start-Process $url
