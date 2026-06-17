# =============================================================================
# _update_env.ps1
# Helper used by 11_cfn_deploy.bat to write CloudFormation outputs back into
# the project .env file (idempotent: existing keys are replaced, missing keys
# are appended).
# =============================================================================
param(
    [Parameter(Mandatory=$true)][string]$EnvPath,
    [Parameter(Mandatory=$true)][string]$Bucket,
    [Parameter(Mandatory=$true)][string]$RoleArn
)

if (-not (Test-Path $EnvPath)) {
    Write-Error ".env not found at $EnvPath"
    exit 1
}

$updates = @{
    'S3_BUCKET'          = $Bucket
    'SAGEMAKER_ROLE_ARN' = $RoleArn
}

$lines = Get-Content -LiteralPath $EnvPath
$seen  = @{}
$out   = New-Object System.Collections.Generic.List[string]

foreach ($line in $lines) {
    $matched = $false
    foreach ($key in $updates.Keys) {
        if ($line -match "^\s*$key\s*=") {
            $out.Add("$key=$($updates[$key])")
            $seen[$key] = $true
            $matched = $true
            break
        }
    }
    if (-not $matched) { $out.Add($line) }
}

# Append any keys that did not previously exist
foreach ($key in $updates.Keys) {
    if (-not $seen.ContainsKey($key)) {
        $out.Add("$key=$($updates[$key])")
    }
}

Set-Content -LiteralPath $EnvPath -Value $out -Encoding UTF8
Write-Host "[OK] Updated $EnvPath"
