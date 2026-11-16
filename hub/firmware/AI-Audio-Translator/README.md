# Wearable AI Audio Translator: ESP32 firmware

The wearable captures speech, sends it over Wi-Fi to a translation server, and plays the translated
speech back. The server currently runs on a PC; it is intended to run on a Raspberry Pi.

## Hardware

| Part | Role |
|---|---|
| ESP32 DevKit V1 | Audio capture, DSP, buffering, Wi-Fi streaming, playback |
| INMP441 I2S MEMS microphone | Audio input (I2S port 0) |
| MAX98357A I2S amplifier | Audio output driver (I2S port 1) |
| 8 ohm speaker (BCM76G) | Audio output |

An analog MAX4466 microphone module was tried first. It produced no usable signal, and the design
moved to the INMP441. No analog microphone code remains in this project.

## Wiring

| Connection | ESP32 pin |
|---|---|
| INMP441 SCK / WS / SD | GPIO14 / GPIO27 / GPIO33 |
| INMP441 L/R, GND, VDD | GND, GND, 3V3 |
| MAX98357A BCLK / LRC / DIN | GPIO19 / GPIO21 / GPIO18 |
| MAX98357A VDD, GND | 3V3 (or 5V for more volume), GND |
| Speaker | MAX98357A output terminals (+ and -) |
| Session button | GPIO4 to GND |

## Software structure (`main/`)

| File | Responsibility |
|---|---|
| `audio_hal_i2s.c` | All access to the microphone and amplifier |
| `dsp.c` | High-pass filter (cutoff about 134 Hz, removes DC offset and low-frequency rumble) and RMS level |
| `vad.c` | Voice activity detection: loudness compared with a self-adjusting noise floor |
| `audio_buffer.c` | Thread-safe ring buffers |
| `net_stream.c` | Wi-Fi and TCP link, length-prefixed 20 ms audio frames |
| `button.c` | Button toggles a listening session |
| `metrics.c` | Counters used for evaluation |
| `main.c` | Capture, playback and network tasks |

Audio format: 16 kHz, 16-bit mono, 20 ms frames (320 samples). Each frame is sent as a 4-byte
little-endian length followed by the PCM bytes. The server returns translated audio in the same
format, followed by an empty frame as an end marker.

## Build and run on Windows

The Python bridge runs on the PC; the ESP32 connects to it over TCP port 5005.
Both devices must be on the same 2.4 GHz Wi-Fi network. The ESP32 firmware
detects speech and sends speech-only audio, so start the bridge in `timeout`
mode (the default).

1. In `main/config.h`, set `WIFI_SSID` and `WIFI_PASS` to the 2.4 GHz Wi-Fi
   network the PC and ESP32 will both use. Set `SERVER_IP` to the PC's IPv4
   address on that same network (`ipconfig` on Windows). Do not use `127.0.0.1`
   or the router's address. Keep these local values private.
2. From the repository root, start the bridge and leave its terminal open:

   ```powershell
   .\.venv\Scripts\python.exe hub\controller\hybrid.py --esp32
   ```

   Wait until it prints `Waiting for the ESP32 on port 5005`.
3. Open a second PowerShell window and install ESP-IDF 6.1's Python environment
   if it is not already set up. Run this from the repository root; keep the
   first window running the bridge:

   ```powershell
   $env:IDF_PATH = 'C:\esp\v6.1\esp-idf'
   $env:IDF_TOOLS_PATH = 'C:\Espressif'
   $env:IDF_PYTHON_ENV_PATH = "$env:USERPROFILE\.espressif\python_env\idf6.1_py3.12_env"
   & .\.venv\Scripts\python.exe "$env:IDF_PATH\tools\idf_tools.py" install-python-env
   . "$env:IDF_PATH\export.ps1"
   ```

   If ESP-IDF is installed elsewhere, change `IDF_PATH` to that installation.
4. In the same ESP-IDF PowerShell, build and flash the firmware. Connect the
   board first; change `COM3` if Windows assigned a different port.

   ```powershell
   Set-Location hub\firmware\AI-Audio-Translator
   idf.py set-target esp32
   idf.py build
   idf.py -p COM3 flash monitor
   ```

5. Once the serial monitor reports `link=1`, touch GPIO4 to GND to start a
   listening session. Speak Spanish; the bridge translates it to spoken English.
   Press Ctrl+] to exit the serial monitor. The server terminal must remain open.

If the ESP32 cannot connect, check that the SSID, password, and PC IPv4 address
in `main/config.h` are correct, that both devices are on the same 2.4 GHz
network, and that Windows Firewall permits inbound TCP port 5005 on that
network. Do not expose port 5005 to public networks.

## Reading the serial monitor

A `stats` line is printed once per second:

| Field | Meaning |
|---|---|
| `raw_rms`, `dc`, `rms` | Loudness before filtering, DC offset, loudness after filtering |
| `floor` | Voice detector's background-noise estimate |
| `snr_db` | Average speech level over average non-speech level in that second, in dB (approximate) |
| `speech=a/b` | Frames marked as speech out of the frames in that second |
| `link` | 1 when connected to the server |
| `tx_bytes_s`, `frames_sent` | Bytes sent in the last second, frames sent in total |
| `drops(send/play/nolink)` | Samples lost to a full send buffer, a full playback buffer, and frames lost while the link was down |
| `send_fail`, `reconnects` | Failed sends and restored connections |
| `recovery_ms` | How long the last recovery took (link lost to link restored) |
| `rx_frames` | Translated-audio frames received from the server |
| `latency_ms` | Last speech frame sent to first translated audio received (includes the server's 0.8 s silence wait) |

## Known limitations

- The server is a PC stand-in for the Raspberry Pi.
- The ESP32 bridge translates Spanish to English using the offline models under
  `hub\edge`.
- Delay is dominated by translation and speech synthesis on the server.
- Voice-detection thresholds have not yet been tuned across different noise conditions.
- The link is not encrypted.
- Wi-Fi reliability on a phone hotspot is limited. The firmware reconnects automatically and records the recovery time.
