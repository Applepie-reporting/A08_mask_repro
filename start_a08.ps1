param([switch]$SetupOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:UV_PROJECT_ENVIRONMENT = Join-Path $PSScriptRoot '.venv'
if ($PSScriptRoot -match '[^\x00-\x7F]') {
    $cacheRoot = $env:LOCALAPPDATA
    if ($cacheRoot -match '[^\x00-\x7F]') {
        $cacheRoot = (New-Object -ComObject Scripting.FileSystemObject).GetFolder($cacheRoot).ShortPath
    }
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $cacheRoot 'A08_mask\py311\.venv'
    Write-Host "为兼容 CUDA，虚拟环境使用 $env:UV_PROJECT_ENVIRONMENT"
}
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = $null
$env:PYTHONHOME = $null
$env:VIRTUAL_ENV = $null
$env:UV_PYTHON_DOWNLOADS = 'automatic'
$env:OPENBLAS_NUM_THREADS = '1'
$ProgressPreference = 'SilentlyContinue'
function Invoke-A08Program {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "程序退出码 $LASTEXITCODE，详见上方输出。" }
}
try {
    Write-Host '[1/3] 检查运行工具'
    if (!(Test-Path -LiteralPath 'uv.lock')) { throw '请完整解压 ZIP 后再运行 START.cmd。' }
    $uv = Join-Path $PSScriptRoot '.tools\uv.exe'
    if (!(Test-Path -LiteralPath $uv)) {
        $found = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { $uv = $found.Source }
        else {
            Write-Host '正在从 PyPI 下载 uv 0.11.28（Windows x64）'
            $url = 'https://files.pythonhosted.org/packages/40/bc/d67b18cddd54c503c7bad2b189a47fd7a1d07ea10b9212624f892b985498/uv-0.11.28-py3-none-win_amd64.whl'
            $hash = 'f4fcf2c8d9f1444b900e6b8dbbb828825fb76eca01acd18aeaa5c90240408cda'
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot '.tools')) | Out-Null
            $wheel = Join-Path $PSScriptRoot '.tools\uv.zip'
            Invoke-WebRequest -Uri $url -OutFile $wheel -UseBasicParsing
            $sha = [Security.Cryptography.SHA256]::Create()
            try {
                $digest = [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($wheel))).Replace('-', '')
            } finally { $sha.Dispose() }
            if ($digest -ne $hash) { throw 'uv 文件校验失败，请检查网络后重试。' }
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            $zip = [IO.Compression.ZipFile]::OpenRead($wheel)
            try {
                $entry = $zip.Entries | Where-Object Name -eq 'uv.exe' | Select-Object -First 1
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, "$uv.tmp", $true)
                Move-Item -LiteralPath "$uv.tmp" -Destination $uv -Force
            } finally { $zip.Dispose() }
            Remove-Item -LiteralPath $wheel
        }
    }
    Write-Host '[2/3] 准备 Python 3.11、独立虚拟环境及全部依赖（首次下载需要一些时间）'
    Invoke-A08Program $uv @('sync','--locked','--python','3.11','--group','dev','--group','gpu')
    $python = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts\python.exe'
    Write-Host '[3/3] 检查环境'
    Invoke-A08Program $python @('-m','pytest','-q')
    foreach ($file in @('data/zemax/huygens.npz','data/calibration/radial_psf.npz','quality_validation/raw_results/psf/zemax/huygens.npz')) {
        if (!(Test-Path -LiteralPath $file)) {
            Write-Host "环境已就绪。缺少模拟输入 $file。若需运行完整实验，请使用 A08_mask_repro.zip。"
            exit 0
        }
    }
    Write-Host '检查 NVIDIA 显卡及 CUDA 运行环境。如果失败，请检查 NVIDIA 驱动。'
    Invoke-A08Program $python @('-c',"from src.cuda_runtime import configure_cuda; configure_cuda(); import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name']); assert cp.ones(4).sum().item()==4")
    if ($SetupOnly) { Write-Host '环境检查通过。'; exit 0 }
    Write-Host '开始运行原板和等距孔板实验，结果将写入 reports\mask_a08。'
    Invoke-A08Program $python @('-u','run_all.py')
    Write-Host "实验完成。结果目录 $PSScriptRoot\reports\mask_a08\uniform"
    exit 0
} catch {
    Write-Host "运行失败：$($_.Exception.Message)" -ForegroundColor Red
    Write-Host '请查看上方提示，修复后重新双击 START.cmd。'
    exit 1
}
