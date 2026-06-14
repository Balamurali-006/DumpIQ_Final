# start.ps1
# Start the DumpIQ V2 Simulation Services and stream logs directly in a single terminal

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "         DumpIQ V2 - Unified Simulation Stack              " -ForegroundColor Cyan
Write-Host "   Deep (base) + Len (DumpLog) + San (PileNet/SpotIQ)     " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Virtual Environment Python Path
$VenvPython = "$PSScriptRoot\venv\Scripts\python.exe"

# Verify venv exists
if (-not (Test-Path $VenvPython)) {
    Write-Host "ERROR: Virtual environment not found at $VenvPython" -ForegroundColor Red
    Write-Host "Run: python -m venv venv; .\venv\Scripts\activate; pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

# Port cleanup helper function to kill processes using the simulation ports (8000, 8001, 5173)
function Stop-ProcessOnPort($Port) {
    $proc = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
    if ($proc) {
        $pidToKill = $proc.OwningProcess | Select-Object -Unique
        foreach ($p in $pidToKill) {
            Write-Host "Stopping process $p using port $Port..." -ForegroundColor Yellow
            Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
        }
    }
}
Stop-ProcessOnPort 8000
Stop-ProcessOnPort 8001
Stop-ProcessOnPort 5173

# Define log files
$DumpMapLog = "$PSScriptRoot\dumpmap_server.log"
$DumpMapErr = "$PSScriptRoot\dumpmap_server_error.log"
$TruckLog   = "$PSScriptRoot\truck_agent_server.log"
$TruckErr   = "$PSScriptRoot\truck_agent_server_error.log"
$ViteLog    = "$PSScriptRoot\vite.log"
$ViteErr    = "$PSScriptRoot\vite_error.log"

# Create/clear log files
New-Item -ItemType File -Path $DumpMapLog -Force | Out-Null
New-Item -ItemType File -Path $DumpMapErr -Force | Out-Null
New-Item -ItemType File -Path $TruckLog -Force | Out-Null
New-Item -ItemType File -Path $TruckErr -Force | Out-Null
New-Item -ItemType File -Path $ViteLog -Force | Out-Null
New-Item -ItemType File -Path $ViteErr -Force | Out-Null

# Start DumpMap Server (Port 8000)
Write-Host ""
Write-Host "Starting DumpMap server on Port 8000..." -ForegroundColor Green
$DumpMapProc = Start-Process $VenvPython -ArgumentList "-u dumpmap_server/server.py" -PassThru -NoNewWindow `
               -RedirectStandardOutput $DumpMapLog -RedirectStandardError $DumpMapErr

# Wait for server to initialize
Write-Host "Waiting for DumpMap server to initialize..." -ForegroundColor DarkGray
Start-Sleep -Seconds 4

# Verify DumpMap is up
try {
    $resp = Invoke-RestMethod -Uri "http://localhost:8000/ping" -TimeoutSec 5
    Write-Host "DumpMap server OK - step=$($resp.step)" -ForegroundColor Green
} catch {
    Write-Host "WARNING: DumpMap server ping failed. Continuing anyway..." -ForegroundColor Yellow
}

# Start Truck Agent Server (Port 8001)
Write-Host ""
Write-Host "Starting Truck Agent server on Port 8001..." -ForegroundColor Green
$TruckProc = Start-Process $VenvPython -ArgumentList "-u truck_agent_server/server.py" -PassThru -NoNewWindow `
             -RedirectStandardOutput $TruckLog -RedirectStandardError $TruckErr

# Start React Frontend (Vite)
Write-Host ""
Write-Host "Starting Vite development server for React UI..." -ForegroundColor Green
Set-Location frontend
$ViteProc = Start-Process npm.cmd -ArgumentList "run dev -- --open" -PassThru -NoNewWindow `
            -RedirectStandardOutput $ViteLog -RedirectStandardError $ViteErr
Set-Location ..

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "All services launched." -ForegroundColor Cyan
Write-Host "  DumpMap API:    http://localhost:8000"      -ForegroundColor Yellow
Write-Host "  Dump Log API:   http://localhost:8000/dumps" -ForegroundColor Yellow
Write-Host "  Truck API:      http://localhost:8001"      -ForegroundColor Yellow
Write-Host "  Frontend UI:    http://localhost:5173"      -ForegroundColor Yellow
Write-Host ""
Write-Host "Streaming logs... Press Ctrl+C in this window to stop all services." -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

# Helper to open streams safely
function Open-LogReader($path) {
    $stream = [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    return New-Object System.IO.StreamReader($stream)
}

$dmReader    = Open-LogReader $DumpMapLog
$dmErrReader = Open-LogReader $DumpMapErr
$tReader     = Open-LogReader $TruckLog
$tErrReader  = Open-LogReader $TruckErr

# Stream logs in real-time
try {
    while ($true) {
        # Stream DumpMap stdout
        while (-not $dmReader.EndOfStream) {
            $line = $dmReader.ReadLine()
            Write-Host "[DumpMap] $line" -ForegroundColor Gray
        }

        # Stream DumpMap stderr
        while (-not $dmErrReader.EndOfStream) {
            $line = $dmErrReader.ReadLine()
            Write-Host "[DumpMap ERR] $line" -ForegroundColor Red
        }

        # Stream Truck Agent stdout
        while (-not $tReader.EndOfStream) {
            $line = $tReader.ReadLine()
            if ($line -match "Approaching ->" -or $line -match "Reserved spot") {
                Write-Host "[TruckAgent] $line" -ForegroundColor Cyan
            } elseif ($line -match "obstacle classified" -or $line -match "obstacle detected" -or $line -match "repath") {
                Write-Host "[TruckAgent] $line" -ForegroundColor Yellow
            } else {
                Write-Host "[TruckAgent] $line"
            }
        }

        # Stream Truck Agent stderr
        while (-not $tErrReader.EndOfStream) {
            $line = $tErrReader.ReadLine()
            Write-Host "[TruckAgent ERR] $line" -ForegroundColor Red
        }

        # Check for unexpected backend failures
        if ($DumpMapProc.HasExited) {
            Write-Host "ERROR: DumpMap server exited unexpectedly." -ForegroundColor Red
            break
        }
        if ($TruckProc.HasExited) {
            Write-Host "ERROR: Truck Agent server exited unexpectedly." -ForegroundColor Red
            break
        }

        Start-Sleep -Milliseconds 150
    }
} finally {
    # Close streams
    $dmReader.Close()
    $dmErrReader.Close()
    $tReader.Close()
    $tErrReader.Close()

    # Cleanup processes
    Write-Host "" 
    Write-Host "Stopping all background services..." -ForegroundColor Red
    Stop-Process -Id $DumpMapProc.Id -ErrorAction SilentlyContinue
    Stop-Process -Id $TruckProc.Id -ErrorAction SilentlyContinue
    Stop-Process -Id $ViteProc.Id -ErrorAction SilentlyContinue
    Write-Host "Shutdown complete." -ForegroundColor Green
}
