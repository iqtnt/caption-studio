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
git clone https://github.com/iqtnt/caption-studio.git
cd caption-studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage
```bash
python app.py
```

Note: This project runs exclusively on PowerShell.
