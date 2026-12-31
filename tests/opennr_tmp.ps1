# Shared scratch location for OpenNR test scripts.
# OPENNR_TMP overrides it; otherwise scratch goes to <repo>/tmp (gitignored), never to a machine-specific drive.
$OpenNRRepo = Split-Path -Parent $PSScriptRoot
$OpenNRTmp = if ($env:OPENNR_TMP) { $env:OPENNR_TMP } else { Join-Path $OpenNRRepo 'tmp' }
New-Item -ItemType Directory -Force $OpenNRTmp | Out-Null
