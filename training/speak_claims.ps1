# Reads claims aloud with the voices built into Windows. SYNTHETIC speech: clean, with no background noise.
# Input: a UTF-8 file with "id<TAB>voice<TAB>text" on each line. Output: one WAV file per line.
param([string]$List, [string]$Out)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType = WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$asTask = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
$voices = @{}
[Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | ForEach-Object { $voices[$_.DisplayName] = $_ }
New-Item -ItemType Directory -Force $Out | Out-Null
$speaker = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
foreach ($line in [IO.File]::ReadAllLines($List, [Text.Encoding]::UTF8)) {
    $id, $voice, $text = $line -split "`t", 3
    $speaker.Voice = $voices["Microsoft $voice"]
    $task = $asTask.Invoke($null, @($speaker.SynthesizeTextToStreamAsync($text)))
    $sound = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
    $file = [IO.File]::Create((Join-Path $Out "$id.wav"))
    $sound.CopyTo($file); $file.Close(); $sound.Close()
}
