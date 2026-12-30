param([switch]$Demo,[switch]$Cpu,[string]$PythonPath)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($Demo) { Start-Process -FilePath (Join-Path $PSScriptRoot 'index.html'); exit 0 }
if ($Cpu) { $env:ONCO_CPU='1' }
$py=$null
foreach($candidate in @($PythonPath,"$PSScriptRoot\.venv\Scripts\python.exe","$PSScriptRoot\..\OncoPredict_v6_Local\.venv\Scripts\python.exe","$env:USERPROFILE\Downloads\OncoPredict_v6_Local\.venv\Scripts\python.exe")){
 if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)){
  & $candidate -c "import torch, torchvision, pydicom, cv2, transformers, timm, einops_exts"
  if ($LASTEXITCODE -eq 0){ $py=$candidate; break }
 }
}
if (!$py) {
 Write-Host 'No working environment found. Creating a private Python 3.12 environment. Large download.'
 if (Get-Command py.exe -ErrorAction SilentlyContinue) { & py.exe -3.12 -m venv .venv } else { & python.exe -m venv .venv }
 if ($LASTEXITCODE -ne 0){ throw 'Install Python 3.12 x64 or use -Demo' }
 $py="$PSScriptRoot\.venv\Scripts\python.exe"
 $wheel='cu118'
 if ($Cpu){$wheel='cpu'}
 & $py -m pip install --timeout 120 torch==2.7.1 torchvision==0.22.1 --index-url "https://download.pytorch.org/whl/$wheel"
 if ($LASTEXITCODE -ne 0){throw 'PyTorch setup failed'}
 & $py -m pip install --timeout 120 -r requirements-app.txt
 if ($LASTEXITCODE -ne 0){throw 'Dependency setup failed'}
}
Write-Host "Using $py"
& $py -c "import openslide"
if ($LASTEXITCODE -ne 0) {
 & $py -m pip install openslide-python openslide-bin
 if ($LASTEXITCODE -ne 0){throw 'OpenSlide setup failed'}
}
& $py -u server.py
if ($LASTEXITCODE -ne 0){throw 'See the Python error above.'}
