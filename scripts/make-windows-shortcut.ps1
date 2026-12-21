# Creates a Desktop shortcut "Image Upscaler" that starts the app in WSL and opens it in the browser.
# Run from Windows PowerShell:  powershell -ExecutionPolicy Bypass -File make-windows-shortcut.ps1
# The app's window starts minimised; closing that window stops the app. Clicking again just reopens the page.
param(
    [string]$Distro = "Ubuntu-22.04",
    [string]$Project = "/home/gtm1235/projects/image-upscaler",
    [string]$Uv = "/home/gtm1235/.local/bin/uv",
    [string]$AppArgs = "--no-fal",
    [string]$Icon = "$env:LOCALAPPDATA\ImageUpscaler\image-upscaler.ico"
)

$desktop = [Environment]::GetFolderPath('Desktop')
$path = Join-Path $desktop 'Image Upscaler.lnk'
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($path)
$link.TargetPath = "$env:WINDIR\System32\wsl.exe"
$link.Arguments = "-d $Distro --cd $Project -- $Uv run image-upscaler $AppArgs"
$link.WorkingDirectory = $env:USERPROFILE
$link.Description = 'Upscale pictures on this PC (or fal.ai) in the browser'
$link.WindowStyle = 7   # minimised
if (Test-Path $Icon) { $link.IconLocation = "$Icon,0" }
$link.Save()
Write-Output "Created: $path"
