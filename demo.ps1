param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $LauncherArguments
)

$node = Get-ChildItem -Path "$PSScriptRoot\.launcher\node-v*-win-x64\node.exe",
                           "$PSScriptRoot\.launcher\runtime\node-v*-win-x64\node.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty FullName
if (!$node) { $node = 'node' }
& $node (Join-Path $PSScriptRoot 'launcher\cli.mjs') @LauncherArguments
exit $LASTEXITCODE
