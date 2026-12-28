# caption-studio

Real-time English-to-Arabic desktop caption overlay for live streams on Windows. Captures system audio via WASAPI loopback, transcribes speech with `faster-whisper`, and translates offline using `argostranslate`.

## Features
- Always-on-top dark overlay with draggable header
- Toggleable text background (`BG`) for clean floating captions
- Adjustable transparency with `-` and `+` buttons
- Collapsible history log (`Log`, closed by default) keeping the last 15 translations
- Automatic CUDA DLL path detection with CPU fallback

## Installation

```bash
git clone https://github.com/iqtnt/caption-studio.git; cd caption-studio; if (-not (Test-Path .venv)) { python -m venv .venv }; Get-ChildItem .venv\Lib\site-packages -Filter "~*" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force; .\.venv\Scripts\python.exe -m pip install --upgrade pip --no-warn-script-location; .\.venv\Scripts\python.exe -m pip install -r requirements.txt; .\.venv\Scripts\python.exe app.py
```

## Usage
```bash
python app.py
```

Note: This project runs exclusively on PowerShell.
