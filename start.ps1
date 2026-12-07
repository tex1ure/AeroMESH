# ==============================================================================
# AeroMesh 1-Click All-in-One Cluster Launcher
#
# Usage:
#   .\start.ps1                         -> Interactive menu
#   .\start.ps1 coordinator             -> Coordinator API + web UI (Laptop A)
#   .\start.ps1 worker                  -> Zero-weight pipeline worker (Laptop B)
#   .\start.ps1 all                     -> Full local mesh: worker + coordinator + UI
#   .\start.ps1 status                  -> Scan the cluster mesh
#
# Common options:
#   -Model <path>      Explicit .gguf (otherwise models\ is scanned)
#   -Layers "0..24"    Layer range for this node (worker / coordinator / all)
#   -Peers "<ip:port>" Comma-separated worker endpoints (coordinator / all)
#   -Port <n>          Worker TCP port, or API port for coordinator/all
#   -Mode pipeline|rpc pipeline = zero-weight activation streaming (default)
#   -BindHost <ip>     Explicit bind IP for stock RPC mode (defaults to 127.0.0.1)
#   -AllowInsecureStockRpc  Opt-in for non-loopback unauthenticated stock RPC
#   -RpcAllowedPeers <cidrs> Allowed peer IPs/CIDRs for stock RPC (no wildcards)
#   -InstallDiffusion  Opt-in to download optional sd-cli.exe / diffusion weights
#   -ScanSubnet        Opt-in to sweep the local /24 LAN subnet for workers
#   -NoUI              Do not start the Python web gateway
#   -NoBrowser         Do not open a browser window
#   -Force             Kill conflicting listeners without asking
# ==============================================================================

[CmdletBinding()]
param (
    [Parameter(Position = 0)]
    [ValidateSet("coordinator", "worker", "all", "status", "auto", "doctor", "")]
    [string]$Role = "",

    [Parameter(Mandatory = $false)]
    [string]$Model = "",

    [Parameter(Mandatory = $false)]
    [string]$Layers = "",

    [Parameter(Mandatory = $false)]
    [string]$Peers = "",

    [Parameter(Mandatory = $false)]
    [ValidateSet("pipeline", "rpc", "")]
    [string]$Mode = "pipeline",

    [Parameter(Mandatory = $false)]
    [int]$Port = 0,

    [Parameter(Mandatory = $false)]
    [string]$BindHost = "",

    [Parameter(Mandatory = $false)]
    [switch]$AllowInsecureStockRpc,

    [Parameter(Mandatory = $false)]
    [string]$RpcAllowedPeers = "",

    [Parameter(Mandatory = $false)]
    [switch]$InstallDiffusion,

    [Parameter(Mandatory = $false)]
    [switch]$ScanSubnet,

    [Parameter(Mandatory = $false)]
    [switch]$NoUI,

    [Parameter(Mandatory = $false)]
    [switch]$NoBrowser,

    [Parameter(Mandatory = $false)]
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location $PSScriptRoot

$script:DefaultWorkerPort = 50052
$script:DefaultApiPort = 8080
$script:DefaultUiPort = 7860

# ------------------------------------------------------------------------------
# Toolchain / PATH
# ------------------------------------------------------------------------------
$binDir = Join-Path $PSScriptRoot "bin"
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
$userPythonDir = Join-Path $env:USERPROFILE "AppData\Local\Programs\Python"
$pyPathAdditions = ""
if (Test-Path $userPythonDir) {
    $latestPy = Get-ChildItem -Path $userPythonDir -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if ($latestPy) { $pyPathAdditions = "$($latestPy.FullName);$($latestPy.FullName)\Scripts;" }
}
$extraPaths = @()
if (Test-Path $cargoBin) { $extraPaths += $cargoBin }
if (Test-Path $binDir) { $extraPaths += $binDir }
if ($pyPathAdditions) { $extraPaths += $pyPathAdditions.TrimEnd(";") }
if ($extraPaths.Count -gt 0) {
    $env:PATH = ($extraPaths -join ";") + ";$env:PATH"
}

# Native runtime next to the release binary, so it is always resolvable.
if (Test-Path "target\release") {
    Get-ChildItem -Path "bin\*.dll" -ErrorAction SilentlyContinue |
        Copy-Item -Destination "target\release" -Force -ErrorAction SilentlyContinue
}

function Invoke-Native {
    param(
        [Parameter(Mandatory)][string]$Command,
        [string[]]$Arguments = @(),
        [switch]$IgnoreErrors
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $Command @Arguments 2>&1
        $code = $LASTEXITCODE
    } catch {
        $output = $_.Exception.Message
        $code = 1
    } finally {
        $ErrorActionPreference = $prev
    }
    [pscustomobject]@{ Ok = ($code -eq 0); Code = $code; Output = ($output | Out-String).Trim() }
}

# ------------------------------------------------------------------------------
# Secrets
# ------------------------------------------------------------------------------
function Initialize-AeroMeshSecrets {
    $envPath = Join-Path $PSScriptRoot ".env"
    $apiKey = ""
    $workerSecret = ""
    $fileKeys = @{}

    if (Test-Path $envPath) {
        Get-Content $envPath | ForEach-Object {
            $line = $_.Trim()
            if (-not $line -or $line.StartsWith("#")) { return }
            $idx = $line.IndexOf("=")
            if ($idx -gt 0) {
                $k = $line.Substring(0, $idx).Trim()
                $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
                $fileKeys[$k] = $v
                [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
                Set-Item -Path "env:$k" -Value $v
                if ($k -eq "AEROMESH_API_KEY") { $apiKey = $v }
                if ($k -eq "AEROMESH_WORKER_SECRET") { $workerSecret = $v }
            }
        }
    }

    function New-Secret {
        $bytes = New-Object byte[] 32
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        return ([System.BitConverter]::ToString($bytes)).Replace("-", "").ToLower()
    }

    # A key that is present but empty is treated as missing, and the file is
    # rewritten so the on-disk value always matches the in-process value.
    $apiMissing = [string]::IsNullOrWhiteSpace($apiKey)
    $secretMissing = [string]::IsNullOrWhiteSpace($workerSecret)
    if ($apiMissing) { $apiKey = New-Secret }
    if ($secretMissing) { $workerSecret = New-Secret }

    if ($apiMissing -or $secretMissing -or -not (Test-Path $envPath)) {
        $lines = @(
            "# AeroMesh Cluster Authentication Secrets (SEC-01 / generated by start.ps1)",
            "# Keep this file secure and never commit it to source control.",
            "AEROMESH_API_KEY=$apiKey",
            "AEROMESH_WORKER_SECRET=$workerSecret",
            "AEROMESH_ACTIVATION_DTYPE=$($fileKeys['AEROMESH_ACTIVATION_DTYPE'])"
        )
        if ([string]::IsNullOrWhiteSpace($fileKeys['AEROMESH_ACTIVATION_DTYPE'])) {
            $lines[4] = "AEROMESH_ACTIVATION_DTYPE=int8"
        }
        Set-Content -Path $envPath -Value $lines -Encoding UTF8
        Write-Host "  [*] Generated cluster secrets in .env" -ForegroundColor DarkGray
    }

    $env:AEROMESH_API_KEY = $apiKey
    $env:AEROMESH_WORKER_SECRET = $workerSecret
    $env:LLAMA_API_KEY = $apiKey
    if (-not $env:AEROMESH_ACTIVATION_DTYPE) {
        $env:AEROMESH_ACTIVATION_DTYPE = "int8"
        [System.Environment]::SetEnvironmentVariable("AEROMESH_ACTIVATION_DTYPE", "int8", "Process")
    }
}

# ------------------------------------------------------------------------------
# Port handling
# ------------------------------------------------------------------------------
function Stop-PortConflict {
    [CmdletBinding()]
    param ([int[]]$Ports, [switch]$Always)

    foreach ($p in $Ports) {
        $conns = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
        if (-not $conns) { continue }

        foreach ($c in $conns) {
            $ownerPid = $c.OwningProcess
            if (-not $ownerPid -or $ownerPid -eq $PID) { continue }

            $procName = "unknown"
            $proc = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
            if ($proc) { $procName = $proc.ProcessName }

            $isOurs = $procName -match '^(aeromesh|AeroMesh-Desktop|llama-server|ggml-rpc-server)$'
            if (-not $isOurs -and ($procName -match '^(python|pythonw)$')) {
                try {
                    $cimProc = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerPid" -ErrorAction SilentlyContinue
                    if ($cimProc -and $cimProc.CommandLine -match 'app\.py') {
                        $isOurs = $true
                    }
                } catch {}
            }
            if (-not $isOurs -and -not $Force -and -not $Always) {
                Write-Host "  [!] Port $p is held by '$procName' (PID $ownerPid), which is not an AeroMesh process." -ForegroundColor Yellow
                Write-Host "      Re-run with -Force to terminate it, or choose another port with -Port." -ForegroundColor Yellow
                throw "Port $p is in use by '$procName' (PID $ownerPid)."
            }

            Write-Host "  [*] Freeing port $p (stopping $procName, PID $ownerPid)..." -ForegroundColor DarkGray
            Stop-Process -Id $ownerPid -Force -ErrorAction SilentlyContinue
        }
    }
}

function Test-PortFree {
    param ([int]$Port)
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return (-not $conns)
}

function Test-PeerReachable {
    param ([string]$PeerStr)
    if (-not $PeerStr) { return $false }
    try {
        $idx = $PeerStr.LastIndexOf(":")
        if ($idx -le 0) { return $false }
        $h = $PeerStr.Substring(0, $idx).Trim()
        $p = [int]$PeerStr.Substring($idx + 1).Trim()
        $client = New-Object System.Net.Sockets.TcpClient
        try {
            $iar = $client.BeginConnect($h, $p, $null, $null)
            return $iar.AsyncWaitHandle.WaitOne(2000, $false)
        } finally {
            $client.Close()
        }
    } catch {
        return $false
    }
}

function Wait-ServerReady {
    param ([string]$Url, [int]$TimeoutSeconds = 45, [string]$Label = "Engine")
    Write-Host "  [*] Waiting for $Label to become ready (up to ${TimeoutSeconds}s)..." -ForegroundColor DarkGray
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri "$Url/health" -UseBasicParsing -TimeoutSec 1 -ErrorAction SilentlyContinue
            if ($resp -and $resp.StatusCode -eq 200) {
                Write-Host "  [+] $Label ready." -ForegroundColor Green
                return $true
            }
        } catch {}
        Start-Sleep -Milliseconds 600
    }
    Write-Host "  [!] $Label did not report healthy within ${TimeoutSeconds}s." -ForegroundColor Yellow
    return $false
}

function Get-AeroMeshExe {
    # Prefer the release binary (what setup.ps1 builds); fall back to debug so a
    # plain `cargo build` checkout still works.
    foreach ($candidate in @("target\release\aeromesh.exe", "bin\aeromesh.exe", "target\debug\aeromesh.exe")) {
        if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    }
    return ""
}

function Find-AeroMeshWorkers {
    param ([int]$TargetPort = 50052)
    $scanScope = if ($ScanSubnet) { "Tailscale Mesh, ARP Cache & Local /24 Subnet" } else { "Tailscale Mesh & Local ARP Neighbors" }
    Write-Host "  [*] Scanning $scanScope for active Worker nodes (:$TargetPort)..." -ForegroundColor Cyan
    $candidateIPs = New-Object System.Collections.Generic.List[string]
    $localIPs = @("127.0.0.1", "0.0.0.0")
    try {
        $localIPs += @(Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty IPAddress)
    } catch {}

    # 1. Tailscale peers
    if (Get-Command tailscale -ErrorAction SilentlyContinue) {
        try {
            $tsJson = (& tailscale status --json 2>$null | Out-String)
            if ($tsJson) {
                $tsObj = $tsJson | ConvertFrom-Json
                if ($tsObj.Peer) {
                    foreach ($prop in $tsObj.Peer.PSObject.Properties) {
                        $peer = $prop.Value
                        if ($peer.Online -and $peer.TailscaleIPs) {
                            foreach ($ip in $peer.TailscaleIPs) {
                                if ($ip -match '^\d+\.\d+\.\d+\.\d+$' -and $ip -notin $localIPs -and -not $candidateIPs.Contains($ip)) {
                                    $candidateIPs.Add($ip)
                                }
                            }
                        }
                    }
                }
            }
        } catch {}
    }

    # 2. Local Wi-Fi / LAN ARP neighbors (+ optional opt-in /24 subnet sweep)
    try {
        $arpLines = (& arp -a 2>$null)
        foreach ($line in $arpLines) {
            if ($line -match '(\d+\.\d+\.\d+\.\d+)\s+[0-9a-fA-F-]+\s+dynamic') {
                $lip = $Matches[1]
                if ($lip -notin $localIPs -and $lip -notmatch '\.255$' -and $lip -notmatch '^224\.' -and -not $candidateIPs.Contains($lip)) {
                    $candidateIPs.Add($lip)
                }
            }
        }
        if ($ScanSubnet) {
            foreach ($myIp in $localIPs) {
                if ($myIp -match '^(192\.168\.\d+|10\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+)\.(\d+)$') {
                    $prefix = $Matches[1]
                    for ($h = 1; $h -le 254; $h++) {
                        $subIp = "$prefix.$h"
                        if ($subIp -notin $localIPs -and -not $candidateIPs.Contains($subIp)) {
                            $candidateIPs.Add($subIp)
                        }
                    }
                    break
                }
            }
        }
    } catch {}

    $found = New-Object System.Collections.Generic.List[string]
    $tasks = @{}
    foreach ($cip in $candidateIPs) {
        try {
            $sock = New-Object System.Net.Sockets.TcpClient
            $tasks[$cip] = @{ Socket = $sock; Async = $sock.BeginConnect($cip, $TargetPort, $null, $null) }
        } catch {}
    }
    foreach ($cip in $tasks.Keys) {
        $entry = $tasks[$cip]
        try {
            if ($entry.Async.AsyncWaitHandle.WaitOne(380, $false) -and $entry.Socket.Connected) {
                $ep = "${cip}:${TargetPort}"
                $found.Add($ep)
                $netType = if ($cip.StartsWith("100.")) { "Tailscale WireGuard" } else { "Wi-Fi / LAN Direct" }
                Write-Host "      [+] Auto-Discovered Worker: $ep ($netType)" -ForegroundColor Green
            }
        } catch {} finally {
            $entry.Socket.Close()
        }
    }
    return ,$found
}

function Invoke-AeroMeshBootstrap {
    Write-Host "`n========================================================================" -ForegroundColor Cyan
    Write-Host "   [*] AEROMESH PC DOCTOR & ENVIRONMENT CHECK                           " -ForegroundColor Cyan
    Write-Host "========================================================================" -ForegroundColor Cyan

    foreach ($dir in @("models", "bin", "bin\diffusion")) {
        if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    }

    # 1. Check / Build Rust aeromesh.exe if missing
    $exe = Get-AeroMeshExe
    if (-not $exe) {
        Write-Host "  [*] aeromesh.exe not built yet -> Running setup.ps1 to compile release binary..." -ForegroundColor Yellow
        & .\setup.ps1
        $exe = Get-AeroMeshExe
    } else {
        Write-Host "  [OK] Rust Engine Binary:      $exe" -ForegroundColor Green
    }

    # 2. Reuse existing bin\*.dll inside bin\diffusion\ so CUDA DLLs are not duplicated online
    Get-ChildItem -Path "bin\*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
        $destDll = Join-Path "bin\diffusion" $_.Name
        if (-not (Test-Path $destDll)) { Copy-Item $_.FullName -Destination "bin\diffusion\" -Force }
    }

    $sdCli = Join-Path $PSScriptRoot "bin\diffusion\sd-cli.exe"
    if (Test-Path $sdCli) {
        $r = Invoke-Native -Command $sdCli -Arguments @("--help") -IgnoreErrors
        if ($r.Ok) {
            Write-Host "  [OK] Diffusion Engine:        bin\diffusion\sd-cli.exe (Verified)" -ForegroundColor Green
        } else {
            Write-Host "  [!] Diffusion Engine:         Exited with code $($r.Code)" -ForegroundColor Yellow
        }
    } elseif ($InstallDiffusion) {
        Write-Host "  [*] -InstallDiffusion enabled: fetching stable-diffusion.cpp release binary..." -ForegroundColor Cyan
        try {
            $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
            foreach ($asset in $rel.assets) {
                $needSd = ($asset.name -match "win-cuda12-x64\.zip$" -and $asset.name -notmatch "^cudart" -and -not (Test-Path $sdCli))
                if ($needSd) {
                    $zPath = Join-Path $env:TEMP $asset.name
                    $xDir = Join-Path $env:TEMP ("sd_auto_" + [System.IO.Path]::GetFileNameWithoutExtension($asset.name))
                    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zPath -UseBasicParsing
                    $hash = (Get-FileHash -Path $zPath -Algorithm SHA256).Hash
                    Write-Host "      Downloaded $($asset.name) (SHA-256: $hash)" -ForegroundColor DarkGray
                    if (Test-Path $xDir) { Remove-Item $xDir -Recurse -Force }
                    New-Item -ItemType Directory -Path $xDir -Force | Out-Null
                    & tar.exe -xf $zPath -C $xDir
                    Get-ChildItem -Path $xDir -Recurse -Include "*.dll", "*.exe" | ForEach-Object {
                        Copy-Item $_.FullName -Destination "bin\diffusion\" -Force
                    }
                }
            }
        } catch {
            Write-Host "  [!] Could not install diffusion binaries: $($_.Exception.Message)" -ForegroundColor Yellow
        }
    } else {
        Write-Host "  [i] Optional Diffusion Engine not installed (re-run with -InstallDiffusion or select it in the Windows installer)." -ForegroundColor DarkGray
    }

    # 3. Report Diffusion Model in models\ (never download 2 GB files without explicit user opt-in)
    $sdModels = @(Get-ChildItem -Path "models" -Filter "*.safetensors" -File -ErrorAction SilentlyContinue)
    if ($sdModels.Count -gt 0) {
        Write-Host "  [OK] Active Image Model:      models\$($sdModels[0].Name)" -ForegroundColor Green
    } else {
        Write-Host "  [i] No .safetensors image model in models\. Place any SD 1.5 / SDXL .safetensors model in models\ to enable Image Studio." -ForegroundColor DarkGray
    }
}

function Show-AeroMeshBanner {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host "   [+] AEROMESH: DISTRIBUTED ZERO-WEIGHT LLM CLUSTER ENGINE             " -ForegroundColor Cyan
    Write-Host "   Windows + NVIDIA CUDA + Tailscale WireGuard (0.0 MB Wire Transfer)   " -ForegroundColor DarkCyan
    Write-Host "========================================================================" -ForegroundColor Cyan
}

function Find-ModelPath {
    param ([string]$ExplicitPath)

    if ($ExplicitPath) {
        if (Test-Path $ExplicitPath) { return $ExplicitPath }
        $inModels = Join-Path "models" $ExplicitPath
        if (Test-Path $inModels) { return $inModels }
        throw "Model '$ExplicitPath' not found (also checked models\$ExplicitPath)."
    }

    $all = @(Get-ChildItem -Path @("models", ".") -Filter "*.gguf" -File -ErrorAction SilentlyContinue |
             Where-Object { $_.Name -notmatch '_stage\d' })
    if ($all.Count -eq 0) { return "" }

    $preferred = $all | Where-Object { $_.Name -eq "test.gguf" } | Select-Object -First 1
    if (-not $preferred) {
        $preferred = $all | Sort-Object Length -Descending | Select-Object -First 1
    }
    if ($preferred.Directory.Name -eq "models") { return ("models/" + $preferred.Name) }
    return $preferred.Name
}

function Get-PythonCommand {
    $venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (Test-Path $venv) { return $venv }

    foreach ($cand in @(@("python", @("--version")), @("py", @("-3", "--version")))) {
        $cmd = $cand[0]
        if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { continue }
        $r = Invoke-Native -Command $cmd -Arguments $cand[1] -IgnoreErrors
        if ($r.Ok) { return $cmd }
    }

    $userPy = Join-Path $env:USERPROFILE "AppData\Local\Programs\Python"
    if (Test-Path $userPy) {
        $found = Get-ChildItem -Path $userPy -Filter "python.exe" -Recurse -Depth 2 -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    return ""
}

function Get-TailscaleIPv4 {
    if (Get-Command tailscale -ErrorAction SilentlyContinue) {
        $r = Invoke-Native -Command "tailscale" -Arguments @("ip", "-4") -IgnoreErrors
        if ($r.Ok -and $r.Output) { return ($r.Output -split "`r?`n")[0].Trim() }
    }
    return "127.0.0.1"
}

function Test-IsTailscaleAddress {
    param([System.Net.IPAddress]$Address)
    if ($Address.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork) {
        $b = $Address.GetAddressBytes()
        return ($b[0] -eq 100 -and (($b[1] -band 0xC0) -eq 64))
    }
    if ($Address.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetworkV6) {
        $s = $Address.ToString().ToLowerInvariant()
        return $s.StartsWith("fd7a:115c:a1e0:")
    }
    return $false
}

function Test-IsPrivateOrOverlayAddress {
    param([System.Net.IPAddress]$Address)
    if (Test-IsTailscaleAddress -Address $Address) { return $true }
    if ($Address.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork) {
        $b = $Address.GetAddressBytes()
        if ($b[0] -eq 10) { return $true }
        if ($b[0] -eq 172 -and $b[1] -ge 16 -and $b[1] -le 31) { return $true }
        if ($b[0] -eq 192 -and $b[1] -eq 168) { return $true }
        return $false
    }
    if ($Address.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetworkV6) {
        $b = $Address.GetAddressBytes()
        return (($b[0] -band 0xFE) -eq 0xFC)
    }
    return $false
}

function Resolve-StockRpcAllowedPeers {
    param([string]$RawPeers)
    if ([string]::IsNullOrWhiteSpace($RawPeers)) { return @() }
    $peers = @()
    foreach ($part in ($RawPeers -split ",")) {
        $tok = $part.Trim()
        if (-not $tok) { continue }
        $lower = $tok.ToLowerInvariant()
        if ($lower -in @("*", "any", "internet", "localsubnet", "local", "0.0.0.0", "0.0.0.0/0", "::", "::/0")) {
            throw "Stock RPC allowed peer entry '$tok' is a wildcard; specify concrete peer IPs or CIDRs."
        }
        $ipPart = $tok
        if ($tok.Contains("/")) {
            $split = $tok.Split("/", 2)
            $ipPart = $split[0].Trim()
            [int]$prefix = 0
            if (-not [int]::TryParse($split[1].Trim(), [ref]$prefix) -or $prefix -le 0) {
                throw "Disallowed broad or invalid CIDR prefix in '$tok'."
            }
        }
        [System.Net.IPAddress]$parsed = $null
        if (-not [System.Net.IPAddress]::TryParse($ipPart, [ref]$parsed)) {
            throw "Invalid IP address in stock RPC allowed peers: '$tok'."
        }
        if ($parsed.Equals([System.Net.IPAddress]::Any) -or $parsed.Equals([System.Net.IPAddress]::IPv6Any)) {
            throw "Unspecified IP '$tok' cannot be used as a stock RPC allowed peer."
        }
        $peers += $tok
    }
    return $peers
}

function Test-NetshPortMatch {
    param([string]$Spec, [int]$TargetPort)
    $s = ($Spec | Out-String).Trim()
    if (-not $s -or $s.Equals("Any", [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    foreach ($part in ($s -split ",")) {
        $p = $part.Trim()
        if ($p -match '^(\d+)-(\d+)$') {
            $a = [int]$matches[1]; $b = [int]$matches[2]
            if ($TargetPort -ge $a -and $TargetPort -le $b) { return $true }
        } elseif ($p -match '^\d+$' -and ([int]$p -eq $TargetPort)) {
            return $true
        }
    }
    return $false
}

function ConvertFrom-NetshFirewallOutput {
    param([string]$NetshOutput, [int]$TargetPort)
    if ([string]::IsNullOrWhiteSpace($NetshOutput)) { return "Unknown" }

    $rules = @()
    $cur = $null
    foreach ($line in ($NetshOutput -split "`r?`n")) {
        $t = $line.Trim()
        if (-not $t) {
            if ($cur) { $rules += $cur; $cur = $null }
            continue
        }
        $idx = $t.IndexOf(":")
        if ($idx -le 0) { continue }
        $k = $t.Substring(0, $idx).Trim()
        $v = $t.Substring($idx + 1).Trim()
        if ($k -eq "Rule Name") {
            if ($cur) { $rules += $cur }
            $cur = @{ Enabled = $false; In = $false; Allow = $false; Proto = $false; LocalPort = ""; RemoteIP = ""; Program = "" }
        } elseif ($cur) {
            switch ($k) {
                "Enabled"   { $cur.Enabled = $v.Equals("Yes", [System.StringComparison]::OrdinalIgnoreCase) }
                "Direction" { $cur.In = $v.Equals("In", [System.StringComparison]::OrdinalIgnoreCase) }
                "Action"    { $cur.Allow = $v.Equals("Allow", [System.StringComparison]::OrdinalIgnoreCase) }
                "Protocol"  { $cur.Proto = ($v -match '^(TCP|Any|6)$') }
                "LocalPort" { $cur.LocalPort = $v }
                "RemoteIP"  { $cur.RemoteIP = $v }
                "Program"   { $cur.Program = $v.ToLowerInvariant() }
            }
        }
    }
    if ($cur) { $rules += $cur }
    if ($rules.Count -eq 0) { return "Unknown" }

    $hasScoped = $false
    foreach ($r in $rules) {
        if (-not ($r.Enabled -and $r.In -and $r.Allow -and $r.Proto)) { continue }
        $isRpcBin = ($r.Program -like "*ggml-rpc-server*" -or $r.Program -like "*aeromesh*")
        $portAny = ([string]::IsNullOrWhiteSpace($r.LocalPort) -or $r.LocalPort.Equals("Any", [System.StringComparison]::OrdinalIgnoreCase))
        $covers = if ($portAny) { $isRpcBin } else { Test-NetshPortMatch -Spec $r.LocalPort -TargetPort $TargetPort }
        if (-not $covers) { continue }

        $broad = $false
        if ([string]::IsNullOrWhiteSpace($r.RemoteIP)) {
            $broad = $true
        } else {
            foreach ($tok in ($r.RemoteIP -split ",")) {
                $tl = $tok.Trim().ToLowerInvariant()
                if ($tl -in @("any", "*", "internet", "localsubnet", "0.0.0.0/0", "::/0", "0.0.0.0-255.255.255.255")) {
                    $broad = $true
                    break
                }
            }
        }
        if ($broad) { return "BroadAllowExposed" }
        $hasScoped = $true
    }
    if ($hasScoped) { return "RestrictedScopedAllow" }
    return "NoBroadAllow"
}

function Get-StockRpcFirewallStatus {
    param([int]$TargetPort)
    $r = Invoke-Native -Command "netsh" -Arguments @("advfirewall", "firewall", "show", "rule", "name=all", "dir=in", "verbose") -IgnoreErrors
    if (-not $r.Ok) { return "Unknown" }
    return ConvertFrom-NetshFirewallOutput -NetshOutput $r.Output -TargetPort $TargetPort
}

function Resolve-StockRpcBind {
    param(
        [string]$RequestedBind = "",
        [int]$Port = 50052,
        [switch]$AllowRemote,
        [string]$AllowedPeersRaw = "",
        [string]$ActiveTailscaleIP = "",
        [string]$FirewallStatus = ""
    )

    $candidate = if ([string]::IsNullOrWhiteSpace($RequestedBind)) { "127.0.0.1" } else { $RequestedBind.Trim() }
    if ($candidate.Equals("localhost", [System.StringComparison]::OrdinalIgnoreCase)) { $candidate = "127.0.0.1" }
    if ($candidate.StartsWith("[") -and $candidate.EndsWith("]")) { $candidate = $candidate.Substring(1, $candidate.Length - 2) }

    [System.Net.IPAddress]$ip = $null
    if (-not [System.Net.IPAddress]::TryParse($candidate, [ref]$ip)) {
        throw "Stock ggml-rpc-server bind '$RequestedBind' is not an explicit IP address. Use 127.0.0.1 or switch to authenticated -Mode pipeline."
    }
    if ($ip.Equals([System.Net.IPAddress]::Any) -or $ip.Equals([System.Net.IPAddress]::IPv6Any)) {
        throw "Refusing to bind unauthenticated stock ggml-rpc-server to wildcard address '$candidate'. Prefer authenticated -Mode pipeline, or bind explicitly to 127.0.0.1."
    }
    if ([System.Net.IPAddress]::IsLoopback($ip)) {
        return $ip.ToString()
    }

    $optedIn = $AllowRemote -or ($env:AEROMESH_ALLOW_UNAUTHENTICATED_STOCK_RPC -match '^(?i:1|true|yes)$')
    if (-not $optedIn) {
        throw "Refusing remote unauthenticated stock ggml-rpc-server bind '$($ip.ToString()):$Port'. Prefer authenticated -Mode pipeline, or pass -AllowInsecureStockRpc with -RpcAllowedPeers and verified restricted network policy."
    }

    $peersSource = if (-not [string]::IsNullOrWhiteSpace($AllowedPeersRaw)) { $AllowedPeersRaw } else { $env:AEROMESH_STOCK_RPC_ALLOWED_PEERS }
    $peers = Resolve-StockRpcAllowedPeers -RawPeers $peersSource
    if ($peers.Count -eq 0) {
        throw "Refusing remote stock ggml-rpc-server bind '$($ip.ToString()):$Port': specify concrete peer IPs/CIDRs via -RpcAllowedPeers or AEROMESH_STOCK_RPC_ALLOWED_PEERS."
    }

    $fw = if ($FirewallStatus) { $FirewallStatus } else { Get-StockRpcFirewallStatus -TargetPort $Port }
    if ($fw -eq "BroadAllowExposed") {
        throw "Refusing remote stock ggml-rpc-server bind '$($ip.ToString()):$Port': Windows Firewall exposes port $Port with RemoteIP=Any."
    }

    $ipStr = $ip.ToString()
    if (Test-IsTailscaleAddress -Address $ip) {
        $tsIP = if ($ActiveTailscaleIP) { $ActiveTailscaleIP } else { Get-TailscaleIPv4 }
        if ($ipStr -ne $tsIP -or $tsIP -eq "127.0.0.1") {
            throw "Refusing remote stock ggml-rpc-server bind: '$ipStr' is not this node's active Tailscale IP ($tsIP)."
        }
        if ($fw -notin @("NoBroadAllow", "RestrictedScopedAllow")) {
            throw "Refusing remote stock ggml-rpc-server bind '$ipStr`:$Port': host firewall policy could not be verified restricted (status=$fw)."
        }
        return $ipStr
    }

    if (-not (Test-IsPrivateOrOverlayAddress -Address $ip)) {
        throw "Refusing unauthenticated stock ggml-rpc-server bind to public/routable address '$ipStr'."
    }
    if ($fw -ne "RestrictedScopedAllow") {
        throw "Refusing remote stock ggml-rpc-server bind on LAN IP '$ipStr`:$Port': verified scoped Windows Firewall inbound rule (RemoteIP restricted) is required (status=$fw)."
    }
    return $ipStr
}

function Open-DesktopApp {
    param([string]$Url)
    $edgePath = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    $chromePath = "C:\Program Files\Google\Chrome\Application\chrome.exe"
    if (Test-Path $edgePath) {
        Start-Process -FilePath $edgePath -ArgumentList "--app=$Url", "--window-size=1300,860"
    } elseif (Test-Path $chromePath) {
        Start-Process -FilePath $chromePath -ArgumentList "--app=$Url", "--window-size=1300,860"
    } else {
        Start-Process $Url
    }
}

function Start-WebGateway {
    <#
      Launches the FastAPI gateway in the foreground and returns when it exits.
      -NoUI skips it entirely.
    #>
    param (
        [string]$CoordUrl,
        [int]$UiPort,
        [string]$PythonExe
    )
    if ($NoUI) {
        Write-Host "  [*] -NoUI set: skipping the web gateway." -ForegroundColor DarkGray
        Write-Host "      The OpenAI-compatible API is at $CoordUrl" -ForegroundColor DarkGray
        return
    }
    if (-not $PythonExe) {
        Write-Host "  [!] Python not found; skipping the web gateway." -ForegroundColor Yellow
        Write-Host "      Install Python 3.11+ then run: python app.py" -ForegroundColor Yellow
        Write-Host "      The API is still available at $CoordUrl" -ForegroundColor DarkGray
        return
    }

    $env:AEROMESH_ENDPOINT = $CoordUrl
    $env:AEROMESH_UI_PORT = "$UiPort"
    $env:PORT = "$UiPort"
    Write-Host "  [*] Web UI: http://127.0.0.1:$UiPort" -ForegroundColor Cyan
    Push-Location $PSScriptRoot
    try {
        if ($PythonExe -eq "python" -or $PythonExe -eq "py") {
            & $PythonExe app.py
        } else {
            & $PythonExe app.py
        }
    } finally {
        Pop-Location
    }
}

# ------------------------------------------------------------------------------
# Banner / secrets / interactive role selection
# ------------------------------------------------------------------------------
Show-AeroMeshBanner
Initialize-AeroMeshSecrets

$detectedModel = ""
try {
    $detectedModel = Find-ModelPath -ExplicitPath $Model
} catch {
    Write-Host "  [!] $($_.Exception.Message)" -ForegroundColor Yellow
}
$modelName = if ($detectedModel) { [System.IO.Path]::GetFileName($detectedModel) } else { "No .gguf found in models/" }
$localTailscaleIP = Get-TailscaleIPv4

Write-Host ""
Write-Host "  [-] Local Tailscale IP:  " -NoNewline -ForegroundColor Gray
Write-Host "$localTailscaleIP" -ForegroundColor Green
Write-Host "  [-] Detected Model:      " -NoNewline -ForegroundColor Gray
Write-Host "$modelName" -ForegroundColor Yellow
Write-Host "  [-] Wire Weight Transfer:" -NoNewline -ForegroundColor Gray
Write-Host " 0.0 MB (P2P activation streaming)" -ForegroundColor Cyan
$activeCodec = if ($env:AEROMESH_ACTIVATION_DTYPE) { $env:AEROMESH_ACTIVATION_DTYPE.ToUpper() } else { "INT8" }
Write-Host "  [-] Activation Codec:    " -NoNewline -ForegroundColor Gray
Write-Host "$activeCodec" -ForegroundColor Yellow
Write-Host "  [-] Control Surface Auth:" -NoNewline -ForegroundColor Gray
Write-Host " Enabled (API key + worker handshake secret)" -ForegroundColor Green
Write-Host "------------------------------------------------------------------------" -ForegroundColor DarkGray

if (-not $Role) {
    Write-Host ""
    Write-Host "Select your node role for this machine:" -ForegroundColor White
    Write-Host "  [A] " -NoNewline -ForegroundColor Cyan
    Write-Host "Auto-Pilot (1-Click)      " -NoNewline -ForegroundColor Cyan
    Write-Host "(Checks PC, scans Wi-Fi & Tailscale for workers, launches full cluster)" -ForegroundColor Gray
    Write-Host "  [1] " -NoNewline -ForegroundColor Cyan
    Write-Host "Coordinator Node + Web UI " -NoNewline -ForegroundColor Green
    Write-Host "(Laptop A: runs the lower layers, hosts the API + web interface)" -ForegroundColor Gray
    Write-Host "  [2] " -NoNewline -ForegroundColor Cyan
    Write-Host "Worker Node               " -NoNewline -ForegroundColor Yellow
    Write-Host "(Laptop B: runs the upper layers + LM head)" -ForegroundColor Gray
    Write-Host "  [3] " -NoNewline -ForegroundColor Cyan
    Write-Host "Full Local Mesh           " -NoNewline -ForegroundColor Magenta
    Write-Host "(worker + coordinator + web UI on this machine, via shared memory)" -ForegroundColor Gray
    Write-Host "  [4] " -NoNewline -ForegroundColor Cyan
    Write-Host "Cluster Status / Probe    " -NoNewline -ForegroundColor White
    Write-Host "(scans the mesh for reachable workers)" -ForegroundColor Gray
    Write-Host "  [Q] Quit" -ForegroundColor DarkGray
    Write-Host ""

    $choice = Read-Host "Enter choice [A, 1, 2, 3, 4, Q] (Default: A)"
    switch ($choice.Trim().ToUpper()) {
        ""  { $Role = "auto" }
        "A" { $Role = "auto" }
        "1" { $Role = "coordinator" }
        "2" { $Role = "worker" }
        "3" { $Role = "all" }
        "4" { $Role = "status" }
        default {
            Write-Host ""
            Write-Host "Exiting AeroMesh Launcher." -ForegroundColor DarkGray
            exit 0
        }
    }
}

# ------------------------------------------------------------------------------
# 0. AUTO-PILOT & DOCTOR ROLES (.\start.ps1 auto | .\start.ps1 doctor)
# ------------------------------------------------------------------------------
if ($Role -eq "doctor") {
    Invoke-AeroMeshBootstrap
    $discovered = Find-AeroMeshWorkers -TargetPort $script:DefaultWorkerPort
    Write-Host "`n========================================================================" -ForegroundColor Cyan
    Write-Host "   DOCTOR SUMMARY: Discovered $($discovered.Count) remote worker(s) on Wi-Fi / Tailscale" -ForegroundColor Green
    Write-Host "========================================================================`n" -ForegroundColor Cyan
    exit 0
}

if ($Role -eq "auto") {
    Invoke-AeroMeshBootstrap
    $discovered = Find-AeroMeshWorkers -TargetPort $script:DefaultWorkerPort
    if ($discovered.Count -gt 0) {
        $Peers = ($discovered -join ",")
        Write-Host "`n  [+] AUTO-PILOT: Found $($discovered.Count) remote worker(s) ($Peers) -> Starting as Coordinator + Web UI!" -ForegroundColor Green
        $Role = "coordinator"
    } else {
        Write-Host "`n  [+] AUTO-PILOT: No external workers on Wi-Fi/Tailscale -> Starting Full 2-Node Local Mesh (Worker + Coordinator + Web UI)!" -ForegroundColor Green
        $Role = "all"
    }
}

# ------------------------------------------------------------------------------
# 1. STATUS
# ------------------------------------------------------------------------------
if ($Role -eq "status") {
    Write-Host ""
    Write-Host "[+] Scanning cluster nodes..." -ForegroundColor Cyan
    $exe = Get-AeroMeshExe
    if ($exe) {
        & $exe status
    } else {
        Write-Host "  [!] aeromesh.exe not built yet. Run .\setup.ps1 first." -ForegroundColor Yellow
    }
    exit 0
}

# Compute roles need a model.
if (-not $detectedModel) {
    Write-Host ""
    Write-Host "[-] ERROR: no .gguf model found." -ForegroundColor Red
    Write-Host "    Place one in models\ (both cluster nodes need the same file), or pass -Model <path>." -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

$exe = Get-AeroMeshExe
$layerArgs = @()
if ($Layers) { $layerArgs = @("--layers", $Layers) }

# ------------------------------------------------------------------------------
# 2. WORKER NODE (Laptop B)
# ------------------------------------------------------------------------------
if ($Role -eq "worker") {
    $workerPort = if ($Port -gt 0) { $Port } else { $script:DefaultWorkerPort }

    $rpcBindHost = ""
    if ($Mode -eq "rpc") {
        $rpcBindHost = Resolve-StockRpcBind `
            -RequestedBind $BindHost `
            -Port $workerPort `
            -AllowRemote:$AllowInsecureStockRpc `
            -AllowedPeersRaw $RpcAllowedPeers `
            -ActiveTailscaleIP $localTailscaleIP
    }

    Stop-PortConflict @($workerPort)

    Write-Host ""
    Write-Host "[+] Starting AeroMesh zero-weight worker node..." -ForegroundColor Cyan
    Write-Host "  Model:   $modelName" -ForegroundColor Gray
    Write-Host "  Port:    $workerPort" -ForegroundColor Gray
    Write-Host "  Layers:  $(if ($Layers) { $Layers } else { 'upper half (auto)' })" -ForegroundColor Gray
    Write-Host "  Mode:    $($Mode.ToUpper())" -ForegroundColor Cyan
    if ($Mode -eq "rpc") {
        Write-Host "  Bind:    $rpcBindHost (stock RPC; prefer -Mode pipeline for authenticated remote mesh)" -ForegroundColor Yellow
        Write-Host "  RPC cache: primed from local SSD (see 'aeromesh prime-cache')" -ForegroundColor Yellow
    }
    Write-Host ""

    if ($Mode -eq "rpc") {
        $rpcServerExe = Join-Path $PSScriptRoot "bin\ggml-rpc-server.exe"
        if ($exe) {
            $workerRpcArgs = @("worker", "--host", $rpcBindHost, "--port", "$workerPort")
            if ($AllowInsecureStockRpc) { $workerRpcArgs += "--allow-insecure-stock-rpc" }
            if ($RpcAllowedPeers) { $workerRpcArgs += @("--rpc-allowed-peers", $RpcAllowedPeers) }
            & $exe @workerRpcArgs
        } elseif (Test-Path $rpcServerExe) {
            & $rpcServerExe -H $rpcBindHost -p $workerPort -c
        } else {
            Write-Host "  [-] Neither bin\ggml-rpc-server.exe nor aeromesh.exe is available." -ForegroundColor Red
            exit 1
        }
    } else {
        $workerArgs = @("worker", "--port", "$workerPort", "--model", "$detectedModel") + $layerArgs
        if ($exe) {
            & $exe @workerArgs
        } else {
            Write-Host "  [!] aeromesh.exe not built; falling back to 'cargo run' (slow)." -ForegroundColor Yellow
            Invoke-Native -Command "cargo" -Arguments (@("run", "--release", "--bin", "aeromesh", "--") + $workerArgs) | Out-Null
        }
    }
    exit 0
}

# ------------------------------------------------------------------------------
# 3. FULL LOCAL MESH (worker + coordinator + UI, one machine)
# ------------------------------------------------------------------------------
if ($Role -eq "all") {
    $apiPort = if ($Port -gt 0) { $Port } else { $script:DefaultApiPort }
    $uiPort = $script:DefaultUiPort
    $pythonExe = Get-PythonCommand
    $coordUrl = "http://127.0.0.1:$apiPort"

    Stop-PortConflict @($apiPort, $uiPort, $script:DefaultWorkerPort)

    Write-Host ""
    Write-Host "[+] Launching full local mesh (worker + coordinator + web UI)..." -ForegroundColor Cyan
    Write-Host "  Model:       $modelName" -ForegroundColor Gray
    Write-Host "  Coordinator: $coordUrl" -ForegroundColor Green
    Write-Host "  Worker:      127.0.0.1:$($script:DefaultWorkerPort) (in-process local mesh)" -ForegroundColor Yellow
    Write-Host ""

    if (-not $exe) {
        Write-Host "  [-] aeromesh.exe not found. Run .\setup.ps1 first." -ForegroundColor Red
        exit 1
    }

    # `start --role all` attaches the stage-2 worker in-process for direct typed
    # activation handoff (no loopback socket or shared-memory ring file). Separately
    # launched local coordinator and worker processes communicate over authenticated
    # loopback TCP with matching paired credentials. The previous implementation launched
    # stock llama.cpp (ggml-rpc-server + llama-server) instead, which does not expose
    # /api/cluster/status, /api/model/switch or /api/chat/abort at all.
    $allArgs = @("start", "--role", "all", "--model", "$detectedModel", "--port", "$apiPort") + $layerArgs
    $coordProc = Start-Process -FilePath $exe -ArgumentList $allArgs -PassThru -NoNewWindow

    try {
        $isReady = Wait-ServerReady $coordUrl 90 "Coordinator"
        if ($isReady -and -not $NoBrowser -and -not $NoUI) { Open-DesktopApp "http://127.0.0.1:$uiPort" }
        Start-WebGateway -CoordUrl $coordUrl -UiPort $uiPort -PythonExe $pythonExe
    } finally {
        Write-Host ""
        Write-Host "Shutting down local mesh..." -ForegroundColor Yellow
        if ($coordProc -and -not $coordProc.HasExited) {
            Stop-Process -Id $coordProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
    exit 0
}

# ------------------------------------------------------------------------------
# 4. COORDINATOR NODE (Laptop A)
# ------------------------------------------------------------------------------
if ($Role -eq "coordinator") {
    $apiPort = if ($Port -gt 0) { $Port } else { $script:DefaultApiPort }
    $uiPort = $script:DefaultUiPort
    $pythonExe = Get-PythonCommand
    $coordUrl = "http://127.0.0.1:$apiPort"

    if (-not $Peers) {
        $autoPeers = Find-AeroMeshWorkers -TargetPort $script:DefaultWorkerPort
        if ($autoPeers.Count -gt 0) {
            $Peers = ($autoPeers -join ",")
            Write-Host "  [+] Automatically connected to discovered worker(s): $Peers" -ForegroundColor Green
        } else {
            Write-Host ""
            Write-Host "  [!] No remote workers auto-detected on Wi-Fi or Tailscale." -ForegroundColor Yellow
            Write-Host "      Enter worker address(es) as host:port, or press Enter for standalone:" -ForegroundColor DarkGray
            $entered = Read-Host "Worker peer(s)"
            if ($entered) { $Peers = $entered.Trim() }
        }
    }

    $peerList = @()
    if ($Peers) {
        foreach ($rp in ($Peers -split ',')) {
            $p = $rp.Trim()
            if (-not $p) { continue }
            if (-not $p.Contains(":")) { $p = "${p}:$($script:DefaultWorkerPort)" }
            $peerList += $p
        }
    }

    $onlinePeers = @()
    $offlinePeers = @()
    foreach ($p in $peerList) {
        if (Test-PeerReachable $p) { $onlinePeers += $p } else { $offlinePeers += $p }
    }

    Stop-PortConflict @($apiPort, $uiPort)

    Write-Host ""
    Write-Host "[+] Launching AeroMesh coordinator..." -ForegroundColor Cyan
    Write-Host "  Model:     $modelName" -ForegroundColor Gray
    Write-Host "  Mode:      $($Mode.ToUpper())" -ForegroundColor Cyan
    Write-Host "  Layers:    $(if ($Layers) { $Layers } else { 'lower half (auto)' })" -ForegroundColor Gray
    Write-Host "  API:       $coordUrl" -ForegroundColor Green
    if ($onlinePeers.Count -gt 0) {
        Write-Host "  Workers:   $($onlinePeers -join ', ')" -ForegroundColor Green
    } else {
        Write-Host "  Workers:   none reachable (running standalone)" -ForegroundColor Yellow
    }
    if ($offlinePeers.Count -gt 0) {
        Write-Host "  [!] Unreachable and excluded: $($offlinePeers -join ', ')" -ForegroundColor Yellow
        Write-Host "      Start 'aeromesh worker' on those hosts first." -ForegroundColor DarkGray
    }
    Write-Host ""

    $peerArg = if ($onlinePeers.Count -gt 0) { $onlinePeers -join "," } else { "" }

    if ($Mode -eq "rpc") {
        $serverExe = Join-Path $PSScriptRoot "bin\llama-server.exe"
        if (-not (Test-Path $serverExe)) {
            Write-Host "  [-] bin\llama-server.exe not found; run .\setup.ps1 or use -Mode pipeline." -ForegroundColor Red
            exit 1
        }
        $serverArgs = @("-m", "$detectedModel", "-ngl", "99", "--port", "$apiPort", "--host", "127.0.0.1")
        if ($env:AEROMESH_API_KEY) { $serverArgs += @("--api-key", "$env:AEROMESH_API_KEY") }
        if ($onlinePeers.Count -gt 0) {
            $tsArg = ((1..($onlinePeers.Count + 1)) | ForEach-Object { "1" }) -join ","
            $serverArgs += @("-ts", $tsArg, "--rpc", $peerArg)
        }
        $coordProc = Start-Process -FilePath $serverExe -ArgumentList $serverArgs -PassThru -NoNewWindow
    } else {
        if (-not $exe) {
            Write-Host "  [-] aeromesh.exe not found. Run .\setup.ps1 first." -ForegroundColor Red
            exit 1
        }
        $coordArgs = @("start", "--role", "coordinator", "--model", "$detectedModel", "--port", "$apiPort") + $layerArgs
        if ($peerArg) { $coordArgs += @("--peers", "$peerArg") }
        $coordProc = Start-Process -FilePath $exe -ArgumentList $coordArgs -PassThru -NoNewWindow
    }

    try {
        $timeout = if ($Mode -eq "rpc") { 120 } else { 60 }
        $isReady = Wait-ServerReady $coordUrl $timeout "Coordinator"
        if ($isReady -and -not $NoBrowser -and -not $NoUI) { Open-DesktopApp "http://127.0.0.1:$uiPort" }
        Start-WebGateway -CoordUrl $coordUrl -UiPort $uiPort -PythonExe $pythonExe
    } finally {
        Write-Host ""
        Write-Host "Shutting down coordinator..." -ForegroundColor Yellow
        if ($coordProc -and -not $coordProc.HasExited) {
            Stop-Process -Id $coordProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
