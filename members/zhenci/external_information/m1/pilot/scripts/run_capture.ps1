param(
    [ValidatePattern('^\d{4}-\d{2}-\d{2}$')][string]$Date,
    [ValidatePattern('^\d{2}:\d{2}$')][string]$At,
    [ValidateSet('live', 'dated')][string]$Source = 'live',
    [ValidateSet('morning', 'archive', 'diagnostic')][string]$Mode = 'morning',
    [switch]$ClockOnly
)

$pilot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$repo = (Resolve-Path (Join-Path $pilot '../../../../..')).Path
$python = Join-Path $repo '.venv/Scripts/python.exe'
$collector = Join-Path $PSScriptRoot 'collect.py'
$clockStatus = 'unverified'
$zone = (Get-TimeZone).Id
$statusText = @(& w32tm.exe /query /status 2>&1) -join [Environment]::NewLine
$statusExit = $LASTEXITCODE
$clockSource = [regex]::Match($statusText, '(?im)^Source:\s*(.+)$').Groups[1].Value.Trim()
$lastText = [regex]::Match($statusText, '(?im)^Last Successful Sync Time:\s*(.+)$').Groups[1].Value
$last = [datetime]::MinValue
$parsed = [datetime]::TryParse($lastText, [ref]$last)
if (-not $parsed) {
    $parsed = [datetime]::TryParse($lastText, [Globalization.CultureInfo]::GetCultureInfo('en-GB'),
        [Globalization.DateTimeStyles]::AllowWhiteSpaces, [ref]$last)
}
if ($zone -eq 'Taipei Standard Time' -and $statusExit -eq 0 -and $statusText -match '(?im)^Leap Indicator:\s*0' -and
        $clockSource -and $clockSource -notmatch '(?i)CMOS|free.running|local.clock|unspecified' -and
        $parsed) {
    $age = (Get-Date) - $last
    if ($age.TotalHours -ge 0 -and $age.TotalHours -le 24) { $clockStatus = 'verified' }
}
if ($ClockOnly) {
    Write-Output "zone=$zone clock=$clockStatus sync_source=$clockSource"
    Write-Output $statusText
    if ($clockStatus -eq 'verified') { exit 0 } else { exit 2 }
}
if (-not $Date -or -not $At) { throw 'Specify -Date and -At for capture' }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Project Python is missing: $python" }
$logDir = Join-Path $pilot 'logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir "$Date-$($At.Replace(':',''))-$Source-$Mode-$([Guid]::NewGuid()).log"
@("started=$([DateTimeOffset]::UtcNow.ToString('o'))", "zone=$zone", "clock=$clockStatus",
  "sync_source=$clockSource", $statusText) | Set-Content -LiteralPath $log -Encoding UTF8
$env:PYTHONIOENCODING = 'utf-8'
Push-Location $repo
try {
    & $python $collector --date $Date --scheduled-time $At --source $Source --mode $Mode --clock-status $clockStatus 2>&1 |
        Out-File -LiteralPath $log -Encoding utf8 -Append
    $exitCode = $LASTEXITCODE
} finally { Pop-Location }
"exit_code=$exitCode" | Out-File -LiteralPath $log -Encoding utf8 -Append
Write-Output $log
exit $exitCode
