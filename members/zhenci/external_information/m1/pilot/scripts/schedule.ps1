param([ValidateSet('Preview', 'Install', 'Remove')][string]$Action = 'Preview')

$ErrorActionPreference = 'Stop'
$pilot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$repo = (Resolve-Path (Join-Path $pilot '../../../../..')).Path
$config = Get-Content -LiteralPath (Join-Path $pilot 'config/pilot.json') -Raw | ConvertFrom-Json
$runner = Join-Path $PSScriptRoot 'run_capture.ps1'
$python = Join-Path $repo '.venv/Scripts/python.exe'
$zone = (Get-TimeZone).Id
if ($Action -eq 'Install' -and $zone -ne 'Taipei Standard Time') { throw "Expected Taipei Standard Time, got $zone" }
if ($Action -eq 'Install' -and -not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Project Python is missing: $python" }
if ($Action -eq 'Install') { $taskShell = (Get-Command powershell.exe -CommandType Application).Source }

foreach ($day in $config.sessions.PSObject.Properties.Name) {
    foreach ($at in @($config.morning_schedule) + @($config.archive_schedule)) {
        $task = 'Zhenci-M1-TX-' + $day + '-' + $at.Replace(':', '')
        $mode = if ($at -eq $config.archive_schedule) { 'archive' } else { 'morning' }
        $source = if ($mode -eq 'archive') { 'dated' } else { 'live' }
        $when = [datetime]::ParseExact("$day $at", 'yyyy-MM-dd HH:mm', [Globalization.CultureInfo]::InvariantCulture)
        if ($Action -eq 'Preview') {
            [pscustomobject]@{ Task = $task; DateTaipei = "$day $at"; Source = $source; Mode = $mode }
        } elseif ($Action -eq 'Remove') {
            if (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {
                Unregister-ScheduledTask -TaskName $task -Confirm:$false
            }
        } elseif ($when -le (Get-Date)) {
            Write-Output "Past slot retained as missed: $task"
        } elseif (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue) {
            Write-Output "Already registered: $task"
        } else {
            $arg = '-NoProfile -NonInteractive -File "' + $runner + '" -Date ' + $day + ' -At ' + $at +
                ' -Source ' + $source + ' -Mode ' + $mode
            $taskAction = New-ScheduledTaskAction -Execute $taskShell -Argument $arg -WorkingDirectory $repo
            $trigger = New-ScheduledTaskTrigger -Once -At $when
            $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
            Register-ScheduledTask -TaskName $task -Action $taskAction -Trigger $trigger -Settings $settings -Description 'Bounded TAIFEX overnight session summary timing pilot' | Out-Null
            Write-Output "Registered: $task"
        }
    }
}
