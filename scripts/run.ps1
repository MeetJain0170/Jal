#!/usr/bin/env pwsh
<#
.SYNOPSIS
    One-command local setup & launcher for JalDrishti (Windows PowerShell).
.EXAMPLE
    .\scripts\run.ps1
    .\scripts\run.ps1 -Profile lite -Port 5500
#>
param(
    [ValidateSet("lite", "balanced", "full")]
    [string]$Profile = "balanced",
    [int]$Port = 5500,
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[JalDrishti] Creating virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
}

if (-not $SkipInstall) {
    Write-Host "[JalDrishti] Ensuring runtime dependencies are installed..." -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r requirements.txt
}

$env:JALDRISHTI_PROFILE = $Profile
$env:PORT = "$Port"

Write-Host "[JalDrishti] Starting server at http://localhost:$Port (profile=$Profile)..." -ForegroundColor Green
& $VenvPython api.py
