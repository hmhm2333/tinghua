# Windows x64, LLVM MinGW. Build a private import directory, never into the wheel.
param([Parameter(Mandatory)][string]$Compiler, [Parameter(Mandatory)][string]$Destination)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$target = Join-Path $Destination 'tinghua_fast'
if (Test-Path -LiteralPath $target) { throw "Output exists: $target" }
$root = Join-Path $PSScriptRoot 'tinghua_fast'
$made = New-Item -ItemType Directory -Path $target
$oldTmp = $env:TMP
$oldTemp = $env:TEMP
try {
    $env:TMP = $env:TEMP = $made.FullName
    foreach ($unit in 'loops','transport') {
        & $Compiler -std=c++17 -O3 -march=haswell -ffp-contract=off -fno-math-errno -static -shared '-Wl,--no-insert-timestamp' '-Wl,--exclude-all-symbols' -s "$root/$unit.cpp" -o "$target/$unit.dll"
        if ($LASTEXITCODE -ne 0) { throw "Compile failed for $unit" }
    }
    Get-ChildItem -LiteralPath $root -File | Where-Object Extension -In '.py','.cl' | Copy-Item -Destination $target
    Get-ChildItem -LiteralPath $target -File | Get-FileHash
} finally {
    $env:TMP = $oldTmp
    $env:TEMP = $oldTemp
}
