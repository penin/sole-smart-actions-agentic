# Generate the SYNTHETIC smoke-test recordings (Windows offline TTS, en-US voice) for evaluation/asr/synthetic_manifest.csv.
# A machine English voice: useful to check the pipeline end to end, NOT an accent, iTaukei or real-speaker evaluation.
#   powershell -ExecutionPolicy Bypass -File scripts\asr\make_synthetic_audio.ps1
Add-Type -AssemblyName System.Speech
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$manifest = Join-Path $repo "evaluation\asr\synthetic_manifest.csv"
$out = Join-Path $repo "evaluation\asr\audio\synthetic"
New-Item -ItemType Directory -Force $out | Out-Null
# spoken text: brand acronyms spelled for the TTS voice
$speak = @{ "efl" = "E F L" }
foreach ($row in Import-Csv $manifest) {
  $text = $row.reference_text
  foreach ($k in $speak.Keys) { $text = $text -replace "\b$k\b", $speak[$k] }
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SelectVoice("Microsoft Zira Desktop"); $s.Rate = -1
  $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
  $path = Join-Path $repo ("evaluation\asr\" + ($row.audio_file -replace '/', '\'))
  $s.SetOutputToWaveFile($path, $fmt)
  $pb = New-Object System.Speech.Synthesis.PromptBuilder
  $pb.AppendBreak([TimeSpan]::FromMilliseconds(400)); $pb.AppendText($text); $pb.AppendBreak([TimeSpan]::FromMilliseconds(600))
  $s.Speak($pb); $s.Dispose()
  Write-Output "$($row.id): $path"
}
