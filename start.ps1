param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $LauncherArguments
)

$node = Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty Source
if (!$node) {
    $node = Get-ChildItem -Path "$PSScriptRoot\.launcher\node-v*-win-x64\node.exe",
                               "$PSScriptRoot\.launcher\runtime\node-v*-win-x64\node.exe" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
if (!$node) {
    $node = @("$env:ProgramFiles\nodejs\node.exe", "$env:LOCALAPPDATA\Programs\NodeJS\node.exe") |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (!$node) {
    Write-Error 'Node.js 22.12 or later is required to run the Control Center.'
    exit 1
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $node (Join-Path $PSScriptRoot 'launcher\cli.mjs') @LauncherArguments
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
