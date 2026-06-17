# Continuously monitors the multi-model screening run.
# Top pane: status table of all weld-scr jobs.
# Bottom pane: streamed CloudWatch logs of whichever job is currently InProgress.
param(
    [string]$Profile      = 'welddefect',
    [string]$Region       = 'ap-south-1',
    [string]$NameContains = 'weld-scr',
    [int]   $RefreshSec   = 20
)

$ErrorActionPreference = 'Continue'

function Get-Jobs {
    aws sagemaker list-training-jobs --max-results 20 `
        --name-contains $NameContains `
        --profile $Profile --region $Region `
        --output json 2>$null | ConvertFrom-Json
}

function Get-LatestLogStream($job) {
    aws logs describe-log-streams `
        --log-group-name '/aws/sagemaker/TrainingJobs' `
        --log-stream-name-prefix $job `
        --order-by LastEventTime --descending --max-items 1 `
        --profile $Profile --region $Region --output json 2>$null `
      | ConvertFrom-Json `
      | Select-Object -ExpandProperty logStreams -First 1
}

$lastTail = $null
while ($true) {
    Clear-Host
    Write-Host ("=" * 70)
    Write-Host (" SageMaker screen monitor   [{0}]" -f (Get-Date -Format 'HH:mm:ss'))
    Write-Host ("=" * 70)

    $j = Get-Jobs
    if (-not $j -or -not $j.TrainingJobSummaries) {
        Write-Host "  (no jobs yet)"
    } else {
        $j.TrainingJobSummaries `
          | Sort-Object CreationTime `
          | Select-Object `
              @{n='Job'; e={$_.TrainingJobName.Substring(0, [Math]::Min(45, $_.TrainingJobName.Length))}},
              @{n='Status'; e={$_.TrainingJobStatus}},
              @{n='Started'; e={if ($_.TrainingStartTime) {([datetime]$_.TrainingStartTime).ToLocalTime().ToString('HH:mm:ss')} else {'-'}}},
              @{n='Ended';   e={if ($_.TrainingEndTime)   {([datetime]$_.TrainingEndTime).ToLocalTime().ToString('HH:mm:ss')}   else {'-'}}} `
          | Format-Table -AutoSize | Out-Host
    }

    # Pick the currently-running job (newest InProgress).
    $running = $null
    if ($j.TrainingJobSummaries) {
        $running = $j.TrainingJobSummaries `
            | Where-Object { $_.TrainingJobStatus -eq 'InProgress' } `
            | Sort-Object CreationTime -Descending `
            | Select-Object -First 1
    }

    if ($running) {
        Write-Host ("-" * 70)
        Write-Host (" Tail (last 25 lines) of: {0}" -f $running.TrainingJobName)
        Write-Host ("-" * 70)
        $stream = Get-LatestLogStream $running.TrainingJobName
        if ($stream) {
            aws logs get-log-events `
                --log-group-name '/aws/sagemaker/TrainingJobs' `
                --log-stream-name $stream.logStreamName `
                --limit 25 --no-start-from-head `
                --profile $Profile --region $Region `
                --query 'events[].message' --output text 2>$null `
              | ForEach-Object { $_ -split "`t" } `
              | ForEach-Object { $_.TrimEnd() } `
              | Where-Object { $_ } `
              | Select-Object -Last 25 `
              | ForEach-Object { Write-Host "  $_" }
        } else {
            Write-Host "  (CloudWatch stream not yet available; container still starting)"
        }
    } else {
        Write-Host ("-" * 70)
        Write-Host " No job currently InProgress."
    }

    Write-Host ""
    Write-Host (" Refresh in {0}s   (Ctrl-C to stop)" -f $RefreshSec)
    Start-Sleep -Seconds $RefreshSec
}
