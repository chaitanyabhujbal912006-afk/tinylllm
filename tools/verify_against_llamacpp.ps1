# Three-way verification on Windows: tinyllm vs the NumPy reference vs real llama.cpp.
# Windows counterpart of tools/verify_against_llamacpp.sh (that script needs a
# POSIX shell, g++, python3 and -Wl,-rpath; see docs/DECISIONS.md).
#
#   $env:LLAMACPP_DIR = 'C:\path\to\llama.cpp'   # built into $LLAMACPP_DIR\build (MSVC)
#   .\tools\verify_against_llamacpp.ps1
#
# Prerequisites: cargo build --release, `pip install numpy gguf`, Visual Studio
# 2022 (vcvars64.bat + cl). Optionally $env:VCVARS64 to override the vcvars path.
$ErrorActionPreference = 'Stop'
if (-not $env:LLAMACPP_DIR) { throw 'set LLAMACPP_DIR to a built llama.cpp checkout' }
Set-Location (Join-Path $PSScriptRoot '..')

$Out = Join-Path $env:TEMP "tinyllm-verify-$PID"
New-Item -ItemType Directory -Force $Out | Out-Null
$BinDir = Join-Path $env:LLAMACPP_DIR 'build\bin'
$env:PATH = "$BinDir;$env:PATH"
$Ids = '1,346,302,267,369,351,350,346,304,279,277,369,5,17,100,3,3,200'
$Vcvars = $env:VCVARS64
if (-not $Vcvars) { $Vcvars = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat' }

Write-Host '== building llamacpp_logits'
$LogitsExe = Join-Path $Out 'llamacpp_logits.exe'
$build = "call `"$Vcvars`" >nul && cl /nologo /EHsc /std:c++17 /O1 /D_CRT_SECURE_NO_WARNINGS /I `"$env:LLAMACPP_DIR\include`" /I `"$env:LLAMACPP_DIR\ggml\include`" tools\llamacpp_logits.cpp /Fe:$LogitsExe /link /LIBPATH:`"$env:LLAMACPP_DIR\build\src`" /LIBPATH:`"$env:LLAMACPP_DIR\build\ggml\src`" llama.lib ggml.lib ggml-base.lib ggml-cpu.lib"
cmd /c $build
if ($LASTEXITCODE -ne 0) { throw 'failed to build llamacpp_logits' }

Write-Host '== regenerating fixtures with the official gguf writer'
python tools\make_tiny_models.py "$Out\fixtures" | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'fixture generation failed' }

$fail = 0
foreach ($m in @('f32','f16','q8_0','q4_0','qwen2_f32','q2_k','q3_k','q4_k','q5_k','q6_k')) {
    $model = "$Out\fixtures\tiny_$m.gguf"
    $rs = & .\target\release\tinyllm.exe logits $model --ids $Ids --all
    [IO.File]::WriteAllText("$Out\rs_$m.json", ($rs -join "`n"))
    python tools\reference_forward.py $model --ids $Ids --out "$Out\np_$m.json"
    cmd /c "`"$LogitsExe`" `"$model`" `"$Ids`" `"$Out\ll_$m.json`" 1 2>`"$Out\llama_$m.log`""
    if ($LASTEXITCODE -ne 0) { throw "llamacpp_logits failed for $m (see $Out\llama_$m.log)" }
    Write-Host -NoNewline ("{0,-10} tinyllm/llama.cpp: " -f $m)
    python tools\compare_logits.py "$Out\rs_$m.json" "$Out\ll_$m.json" --atol 1e-4 --rtol 1e-4
    if ($LASTEXITCODE -ne 0) { $fail = 1 }
    Write-Host -NoNewline ("{0,-10} tinyllm/numpy:     " -f $m)
    python tools\compare_logits.py "$Out\rs_$m.json" "$Out\np_$m.json" --atol 1e-4 --rtol 1e-4
    if ($LASTEXITCODE -ne 0) { $fail = 1 }
}

Write-Host '== tokenizer'
python tools\compare_tokenizer.py "$Out\fixtures\tiny_f32.gguf" .\target\release\tinyllm.exe "$BinDir\llama-tokenize.exe" --bpe-suite
if ($LASTEXITCODE -ne 0) { $fail = 1 }
exit $fail
