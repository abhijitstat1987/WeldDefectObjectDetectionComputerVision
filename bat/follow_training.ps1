# Continuously follows CloudWatch logs of the current weld-scr training job.
# Auto-switches to the next job when the current one finishes.
# Shows live: loss, mAP, epoch, batch metrics — everything the trainer prints.
param(
    [string]$Profile      = 'welddefect',
    [string]$Region       = 'ap-south-1',
    [string]$NameContains = 'weld-scr',
    [int]   $PollSec      = 8,
    [switch]$OnlyMetrics  # if set, prints only lines matching loss/map/epoch/iter
)

$ErrorActionPreference = 'Continue'
$metricPattern = '(?i)(loss|map|epoch|iter|gpu_mem|lr|precision|recall|mAP|box_|cls_|dfl_)'

function Get-CurrentJob {
    aws sagemaker list-training-jobs --max-results 20 `
        --name-contains $NameContains `
        --profile $Profile --region $Region `
        --output json 2>$null `
      | ConvertFrom-Json `
      | Select-Object -ExpandProperty TrainingJobSummaries `
      | Where-Object { $_.TrainingJobStatus -eq 'InProgress' } `
      | Sort-Object CreationTime -Descending `
      | Select-Object -First 1
}

function Get-LatestStream($job) {
    aws logs describe-log-streams `
        --log-group-name '/aws/sagemaker/TrainingJobs' `
        --log-stream-name-prefix $job `
        --order-by LastEventTime --descending --max-items 1 `
        --profile $Profile --region $Region --output json 2>$null `
      | ConvertFrom-Json `
      | Select-Object -ExpandProperty logStreams -First 1
}

$currentJob   = $null
$currentStrm  = $null
$nextToken    = $null
$startedAt    = $null

while ($true) {
    $job = Get-CurrentJob
    if (-not $job) {
        Write-Host ("[{0}] No InProgress job. Waiting..." -f (Get-Date -Format HH:mm:ss)) -ForegroundColor DarkGray
        Start-Sleep -Seconds $PollSec
        continue
    }

    if ($job.TrainingJobName -ne $currentJob) {
        $currentJob  = $job.TrainingJobName
        $currentStrm = $null
        $nextToken   = $null
        $startedAt   = Get-Date
        Write-Host ""
        Write-Host ("=" * 80) -ForegroundColor Cyan
        Write-Host (" >>> Following: $currentJob ") -ForegroundColor Cyan
        Write-Host ("=" * 80) -ForegroundColor Cyan
    }

    if (-not $currentStrm) {
        $stream = Get-LatestStream $currentJob
        if ($stream) {
            $currentStrm = $stream.logStreamName
            Write-Host ("[{0}] stream={1}" -f (Get-Date -Format HH:mm:ss), $currentStrm) -ForegroundColor DarkGray
        } else {
            Write-Host ("[{0}] container starting..." -f (Get-Date -Format HH:mm:ss)) -ForegroundColor DarkGray
            Start-Sleep -Seconds $PollSec
            continue
        }
    }

    # pull next page of events
    $args = @(
        'logs','get-log-events',
        '--log-group-name','/aws/sagemaker/TrainingJobs',
        '--log-stream-name',$currentStrm,
        '--start-from-head','--limit','1000',
        '--profile',$Profile,'--region',$Region,
        '--output','json'
    )
    if ($nextToken) { $args += @('--next-token', $nextToken) }
    $resp = & aws @args 2>$null | ConvertFrom-Json

    if ($resp -and $resp.events) {
        foreach ($ev in $resp.events) {
            $line = ($ev.message -as [string]).TrimEnd()
            if ($OnlyMetrics -and ($line -notmatch $metricPattern)) { continue }
            # colorize
            if     ($line -match '(?i)error|failed|exception|traceback')   { Write-Host $line -ForegroundColor Red }
            elseif ($line -match '(?i)mAP|map_50|precision|recall')        { Write-Host $line -ForegroundColor Green }
            elseif ($line -match '(?i)loss')                               { Write-Host $line -ForegroundColor Yellow }
            elseif ($line -match '(?i)epoch')                              { Write-Host $line -ForegroundColor Magenta }
            else                                                           { Write-Host $line }
        }
        $nextToken = $resp.nextForwardToken
    }

    Start-Sleep -Seconds $PollSec
}
