import logging
import os
import sys
import tkinter as tk
from pathlib import Path

import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel

# تقليل تحذيرات stanza/argostranslate المزعجة في الطرفية
logging.getLogger("stanza").setLevel(logging.ERROR)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def add_cuda_paths() -> None:
    if sys.platform != "win32":
        return
    candidates = [
        Path(os.environ.get("CUDA_PATH", "")) / "bin",
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin"),
    ]
    for p in candidates:
        if p.exists():
            os.add_dll_directory(str(p))
            os.environ["PATH"] = f"{p};{os.environ.get('PATH', '')}"


def ensure_argos_model():
    import argostranslate.package as argos_pkg
    import argostranslate.translate as argos_tr

    installed = argos_tr.get_installed_languages()
    en_lang = next((l for l in installed if l.code == "en"), None)
    ar_lang = next((l for l in installed if l.code == "ar"), None)
    if en_lang and ar_lang:
        translation = en_lang.get_translation(ar_lang)
        if translation is not None:
            return translation

    argos_pkg.update_package_index()
    available = argos_pkg.get_available_packages()
    pkg = next((p for p in available if p.from_code == "en" and p.to_code == "ar"), None)
    if pkg is None:
        raise RuntimeError("Argos en->ar package not found.")
    download_path = pkg.download()
    argos_pkg.install_from_path(download_path)

    installed = argos_tr.get_installed_languages()
    en_lang = next((l for l in installed if l.code == "en"), None)
    ar_lang = next((l for l in installed if l.code == "ar"), None)
    return en_lang.get_translation(ar_lang)


def pick_device() -> tuple[str, str]:
    try:
        import ctranslate2
        if ctranslate2.get_supported_compute_types("cuda"):
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def main() -> None:
    add_cuda_paths()
    device, compute_type = pick_device()
    model_size = "base.en"
    print(f"Engine: {device.upper()} ({model_size})")

    p = pyaudio.PyAudio()
    try:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        loopback = default_speakers
        if not default_speakers.get("isLoopbackDevice", False):
            for dev in p.get_loopback_device_info_generator():
                if default_speakers["name"] in dev["name"]:
                    loopback = dev
                    break
        print(f"Audio: {loopback['name']} ({int(loopback['defaultSampleRate'])} Hz)")
    finally:
        p.terminate()

    _model = WhisperModel(model_size, device=device, compute_type=compute_type)
    _translator = ensure_argos_model()

    root = tk.Tk()
    root.title("CAPTION STUDIO")
    root.geometry("640x160")
    root.attributes("-topmost", True)
    root.configure(bg="#111318")

    header = tk.Frame(root, bg="#1b1f27")
    header.pack(fill="x")
    tk.Label(header, text="CAPTION STUDIO", fg="#e5e7eb", bg="#1b1f27", padx=10, pady=6).pack(side="left")

    label = tk.Label(
        root,
        text="جاهز لالتقاط الصوت والترجمة الفورية...",
        fg="#ffffff",
        bg="#111318",
        font=("Segoe UI", 16),
        wraplength=600,
        justify="center",
    )
    label.pack(expand=True, fill="both", padx=12, pady=12)
    root.mainloop()


if __name__ == "__main__":
    main()
