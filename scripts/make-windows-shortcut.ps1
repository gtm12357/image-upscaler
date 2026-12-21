# Creates a Desktop shortcut "Image Upscaler" that starts the app in WSL and opens it in the browser.
# Run from Windows PowerShell:  powershell -ExecutionPolicy Bypass -File make-windows-shortcut.ps1
# The app's window starts minimised; closing that window stops the app. Clicking again just reopens the page.
# By default the project is wherever this script sits (its parent folder) and uv is looked up in WSL.
param(
    [string]$Distro = "",        # empty = your default WSL distribution
    [string]$Project = "",       # WSL path of the project; empty = this script's parent folder
    [string]$Uv = "",            # WSL path of uv; empty = found with `command -v uv` in a login shell
    [string]$AppArgs = "--no-fal",
    [string]$Icon = "$env:LOCALAPPDATA\ImageUpscaler\image-upscaler.ico"
)

$wsl = "$env:WINDIR\System32\wsl.exe"
$distroArgs = if ($Distro) { @("-d", $Distro) } else { @() }

if (-not $Project) {
    $parent = Split-Path -Parent $PSScriptRoot
    $Project = (& $wsl @distroArgs -- wslpath -a -u ($parent -replace '\\', '/')).Trim()
}
if (-not $Uv) {
    $Uv = (& $wsl @distroArgs -- bash -lc 'command -v uv').Trim()
}
if (-not $Project -or -not $Uv) {
    throw "Could not find the project or uv in WSL; pass -Project and -Uv."
}

$desktop = [Environment]::GetFolderPath('Desktop')
$path = Join-Path $desktop 'Image Upscaler.lnk'
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($path)
$link.TargetPath = $wsl
$link.Arguments = (($distroArgs + @("--cd", $Project, "--", $Uv, "run", "image-upscaler", $AppArgs)) -join " ").Trim()
$link.WorkingDirectory = $env:USERPROFILE
$link.Description = 'Upscale pictures on this PC (or fal.ai) in the browser'
$link.WindowStyle = 7   # minimised
if (Test-Path $Icon) { $link.IconLocation = "$Icon,0" }
$link.Save()
Write-Output "Created: $path"
Write-Output "Runs: wsl.exe $($link.Arguments)"
