# FishGroup collect every run (invoked by Windows Scheduled Task)
$ErrorActionPreference = "SilentlyContinue"
$js = "C:\Users\ben\.agents\skills\fishgroup\scripts\fishgroup.js"
$main = $PSScriptRoot
$node = (Get-Command node).Source
$log = Join-Path $main ".fishgroup\collect-cron.log"
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"[$stamp] collect start" | Out-File -FilePath $log -Append -Encoding utf8
& $node $js collect --main $main *>> $log
"[$stamp] collect end" | Out-File -FilePath $log -Append -Encoding utf8
