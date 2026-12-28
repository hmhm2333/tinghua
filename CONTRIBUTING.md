# Working on Tinghua

Please submit contributions under the [MIT license](LICENSE). Describe the visible result you expect and what must survive an edit. Use a small, original example. Record sources, permissions, attribution and any AI assistance for code, text, graphics and test data. Leave out private works, transcripts, credentials and personal screenshots.

## Test the installed command

Use PowerShell 7.4+ and a fresh Python 3.12 build environment with `build` installed. Start at the standalone source root with no previous `dist` directory. Dependency installation may need network access.

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = $PWD.Path
python -m build
$wheel = @(Get-ChildItem -LiteralPath dist -Filter 'tinghua_engine-*.whl')
if ($wheel.Count -ne 1) { throw 'Expected one new wheel' }
$work = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()))
Push-Location $work.FullName
try {
    python -m venv env
    $py = '.\env\Scripts\python.exe'
    $cli = '.\env\Scripts\tinghua.exe'
    & $py -I -m pip install $wheel[0].FullName
    & $py -I -m pip check
    & $cli agent --schema
    & $cli demo flower.th
    & $cli export flower.th --output flower.png
    & $py -I -m tinghua history flower.th
    & $py -I -m unittest discover -s (Join-Path $root tests) -v
    $work.FullName
} finally {
    Pop-Location
}
~~~

Use a shell without a source-tree `PYTHONPATH`. Inspect the PNG in the printed directory. Try the [handoff](README.md) on a fresh copy. Check preview, rejection, approval, undo, redo and reopening in another process. A stale proposal must leave the saved work unchanged.

## Rendering and automation

Keep ordinary sheets and saved-image review usable without a GPU. For studio changes, include a Windows NVIDIA contact test. Never substitute a different material when the requested path is unavailable. For acceleration changes, record which device actually ran, test selection with and without a supported GPU, and compare saved pixels, local replay and editable reopening separately. Include a short stroke example for brush changes. Preserve the original on replay mismatch. Never weaken an existing check to accept different pixels.

Routine CI targets Windows. Manual runs also exercise Linux and macOS and exchange only generated demo works and PNGs. A workflow definition alone gives no platform or GPU guarantee. Keep external painters opt-in and pass guest edits as data. Do not run guest code or discover accounts automatically.
