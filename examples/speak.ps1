param(
    [string]$Voice = "Microsoft Zira Desktop",
    [string]$Destination = "speech.local"
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$null = New-Item -ItemType Directory -Path $Destination -Force
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $speaker.SelectVoice($Voice)
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono
    )
    $i = 0
    foreach ($line in [System.IO.File]::ReadAllLines((Join-Path $PSScriptRoot 'lines.txt'))) {
        if (-not $line.Trim()) { continue }
        $file = Join-Path (Resolve-Path -LiteralPath $Destination) ("line-{0:D2}.wav" -f $i)
        if (Test-Path -LiteralPath $file) { throw "Already exists: $file" }
        $speaker.SetOutputToWaveFile($file, $format)
        $speaker.Speak($line)
        $speaker.SetOutputToNull()
        $i++
    }
} finally {
    $speaker.Dispose()
}
Write-Output "Rendered $i lines to $Destination"
