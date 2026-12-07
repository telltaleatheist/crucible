# Crucible's update helper on a PC (CRU-46). Started hidden by the server that is being
# replaced (crucible/selfupdate.py installer_command); it outlives that server.
#
# Owen, 2026-12-07: "can we give the user a progress bar or some other indication that its
# doing something so they dont try to open it manually while its updating".
#
# It runs the release's own install.ps1, hidden, and meanwhile shows a small window:
# "Updating Crucible to X. It reopens by itself." with a moving bar. The window closes once
# the new version answers. A failed install shows its reason in the same window. The window
# is a courtesy: when it cannot be shown, the install runs all the same.
# While it runs, %LOCALAPPDATA%\Crucible\update-lock.json says so; a Crucible window opened
# meanwhile reads it and says "Crucible is updating" instead of starting.
param(
  [Parameter(Mandatory = $true)][string]$Installer,
  [Parameter(Mandatory = $true)][string]$Release,
  [Parameter(Mandatory = $true)][string]$Log,
  [int]$Port = 7100,
  # Tests only: no window, and the lock in this folder instead of Crucible's own.
  [switch]$NoWindow,
  [string]$LockDir = ''
)

$ErrorActionPreference = 'Continue'
# The server passes the release as its tag ("v3.8.3"); people read, and the server answers
# with, the bare version.
$Version = $Release.TrimStart('v')

# Whether Crucible's window was open: the install closes it (`local shutdown`), and it is
# opened again once the new version answers (owens-pc, 2026-12-07: after 3.8.3 Owen had to
# start it from Task Manager to see that it had updated).
function App-Running {
  try {
    $found = Get-CimInstance Win32_Process -Filter "Name like 'python%'" -ErrorAction Stop |
      Where-Object { $_.CommandLine -match 'crucible\.cli"?\s+app(\s|$)' }
    return [bool]$found
  } catch { return $false }
}
$appWasOpen = (-not $NoWindow) -and (App-Running)

$home_ =if ($LockDir) { $LockDir } else { Join-Path $env:LOCALAPPDATA 'Crucible' }
New-Item -ItemType Directory -Force -Path $home_ | Out-Null
$lock = Join-Path $home_ 'update-lock.json'
$started = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
@{ release = $Version; started = $started; pid = $PID } | ConvertTo-Json -Compress |
  Set-Content -Path $lock -Encoding utf8

# The install itself, hidden, its output to the update's own log.
$arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $Installer, '-Release', $Release)
$install = Start-Process -WindowStyle Hidden -WorkingDirectory $env:TEMP -FilePath powershell.exe `
  -ArgumentList $arguments -RedirectStandardOutput $Log -RedirectStandardError "$Log.err" -PassThru
$null = $install.Handle  # without it ExitCode stays empty once the process has ended

function Version-Answering {
  try {
    $answer = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/activity" -TimeoutSec 3 `
      -Headers @{ 'X-Crucible-Api' = '1' }
    return [string]$answer.server.version
  } catch { return $null }
}

function Reason {
  $lines = @()
  foreach ($file in @("$Log.err", $Log)) {
    if (Test-Path $file) { $lines += Get-Content -Path $file -Tail 10 -ErrorAction SilentlyContinue }
  }
  $said = ($lines | Where-Object { $_ -match '\S' } | Select-Object -Last 8) -join "`n"
  if (-not $said) { $said = "The installer stopped with code $($install.ExitCode)." }
  return $said
}

$shown = $false
try {
  if ($NoWindow) { throw 'no window asked for' }
  Add-Type -AssemblyName System.Windows.Forms
  Add-Type -AssemblyName System.Drawing
  # This process is started hidden (so no console shows), and Windows applies that to the
  # first window it shows: the form below stayed invisible (owens-pc, 3.8.3). Showing it
  # again by hand, without taking focus, is honoured.
  Add-Type -Namespace CrucibleUpdate -Name Win -MemberDefinition `
    '[DllImport("user32.dll")] public static extern bool ShowWindow(System.IntPtr h, int c);'
  [System.Windows.Forms.Application]::EnableVisualStyles()
  $dark = $true
  try {
    $theme = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize' -ErrorAction Stop
    $dark = ($theme.AppsUseLightTheme -eq 0)
  } catch {}
  $bg = if ($dark) { [System.Drawing.Color]::FromArgb(30, 27, 25) } else { [System.Drawing.Color]::FromArgb(250, 247, 244) }
  $fg = if ($dark) { [System.Drawing.Color]::FromArgb(238, 232, 226) } else { [System.Drawing.Color]::FromArgb(40, 34, 30) }
  $form = New-Object System.Windows.Forms.Form
  $form.Text = 'Crucible'
  $form.FormBorderStyle = 'FixedDialog'
  $form.MaximizeBox = $false
  $form.MinimizeBox = $true
  $form.StartPosition = 'CenterScreen'
  $form.TopMost = $true  # seen over other windows without taking the keyboard
  $form.ShowInTaskbar = $true
  $form.Add_Shown({ [void][CrucibleUpdate.Win]::ShowWindow($form.Handle, 4) })  # SW_SHOWNOACTIVATE
  $form.ClientSize = New-Object System.Drawing.Size(420, 130)
  $form.BackColor = $bg
  $form.ForeColor = $fg
  $label = New-Object System.Windows.Forms.Label
  $label.Text = "Updating Crucible to $Version.`nIt reopens by itself."
  $label.Font = New-Object System.Drawing.Font('Segoe UI', 11)
  $label.AutoSize = $false
  $label.SetBounds(20, 16, 380, 50)
  $form.Controls.Add($label)
  $bar = New-Object System.Windows.Forms.ProgressBar
  $bar.Style = 'Marquee'
  $bar.MarqueeAnimationSpeed = 30
  $bar.SetBounds(20, 76, 380, 14)
  $form.Controls.Add($bar)
  $button = New-Object System.Windows.Forms.Button
  $button.Text = 'OK'
  $button.Visible = $false
  $button.SetBounds(320, 96, 80, 26)
  $button.Add_Click({ $form.Close() })
  $form.Controls.Add($button)

  $state = @{ phase = 'installing'; until = 0 }
  $timer = New-Object System.Windows.Forms.Timer
  $timer.Interval = 1000
  $timer.Add_Tick({
    if ($state.phase -eq 'installing' -and $install.HasExited) {
      if ($install.ExitCode -eq 0) {
        $state.phase = 'waiting'
        $state.until = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 180
        $label.Text = "Crucible $Version is installed.`nStarting it..."
      } else {
        $state.phase = 'failed'
        $timer.Stop()
        $bar.Visible = $false
        $form.ClientSize = New-Object System.Drawing.Size(420, 220)
        $label.SetBounds(20, 16, 380, 160)
        $label.Text = "Crucible could not update to $Version.`n`n$(Reason)"
        $button.SetBounds(320, 184, 80, 26)
        $button.Visible = $true
      }
    }
    if ($state.phase -eq 'waiting') {
      $now = Version-Answering
      if ($now -eq $Version -or [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -gt $state.until) {
        $timer.Stop()
        $form.Close()
      }
    }
  })
  $timer.Start()
  $shown = $true
  [System.Windows.Forms.Application]::Run($form)
} catch {
  $shown = $false
}

# Without a window (no desktop session, a Forms failure), the install still runs to its end.
if (-not $install.HasExited) { $install.WaitForExit() }
Remove-Item -Path $lock -Force -ErrorAction SilentlyContinue

# The window the install closed opens again on the new version, which then says
# "Crucible is updated to X" (updatenotes).
if ($appWasOpen -and $install.ExitCode -eq 0) {
  $deadline = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 180
  while ((Version-Answering) -ne $Version -and [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -lt $deadline) {
    Start-Sleep -Seconds 2
  }
  $pythonw = Join-Path $env:LOCALAPPDATA 'Crucible\host\pythonw.exe'
  if ((Test-Path $pythonw) -and -not (App-Running)) {
    Start-Process -WindowStyle Normal -FilePath $pythonw -ArgumentList '-m', 'crucible.cli', 'app'
  }
}

# A failed install says so in the update log beside $Log (CRU-47), the file the server and its
# window read; "finished" is written by the new version when it starts, never from here.
if ($install.ExitCode -ne 0) {
  try {
    $entry = [ordered]@{
      at        = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz') -replace ':(\d\d)$', '$1'
      event     = 'failed'
      release   = "v$Version"
      exit_code = $install.ExitCode
      why       = "the installer exited $($install.ExitCode)"
      output    = (Reason)
    }
    $line = ($entry | ConvertTo-Json -Compress) + "`n"
    $updateLog = Join-Path (Split-Path -Parent $Log) 'update-log.jsonl'
    [System.IO.File]::AppendAllText($updateLog, $line, (New-Object System.Text.UTF8Encoding $false))
  } catch {}
}
exit $install.ExitCode
