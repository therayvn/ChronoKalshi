param(
    [int]$Workers = 16,
    [string]$End = [DateTime]::UtcNow.Date.ToString('yyyy-MM-dd')
)

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$projectPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    $projectPython = 'python'
}
$intervals = @(
    @{ Start = '2026-10-01'; Stop = $End; Description = 'Recent evaluation dates' },
    @{ Start = '2026-04-02'; Stop = '2026-10-01'; Description = 'Operational IFS HRES overlap' },
    @{ Start = '2020-05-18'; Stop = '2026-04-02'; Description = 'Earlier NBH archive' }
)
$result = 0
foreach ($interval in $intervals) {
    $stop = if ($interval.Stop -lt $End) { $interval.Stop } else { $End }
    if ($interval.Start -ge $stop) {
        continue
    }
    Write-Output "$([DateTimeOffset]::UtcNow.ToString('o')) $($interval.Description) $($interval.Start) to $stop UTC"
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        & $projectPython -u -m chronokalshi nwp nbh --start $interval.Start --end $stop --workers $Workers
        if ($LASTEXITCODE -eq 0) {
            break
        }
        Write-Output "NBH phase attempt $attempt returned exit code $LASTEXITCODE."
    }
    if ($LASTEXITCODE -ne 0) {
        $result = $LASTEXITCODE
    }
}
Write-Output "$([DateTimeOffset]::UtcNow.ToString('o')) NBH backfill finished with exit code $result."
exit $result
