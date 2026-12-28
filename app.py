import logging
import os
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel

# تقليل تحذيرات stanza/argostranslate المزعجة في الطرفية
logging.getLogger("stanza").setLevel(logging.ERROR)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TRANSPARENT_KEY = "#010203"
SOLID_BG = "#111318"
HEADER_BG = "#1b1f27"


def get_cuda_search_dirs() -> list[Path]:
    dirs = [
        Path(os.environ.get("CUDA_PATH", "")) / "bin",
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin"),
    ]
    site_packages_candidates = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
        Path.home() / "AppData" / "Roaming" / "Python" / "Python310" / "site-packages" / "nvidia" / "cublas" / "bin",
    ]
    dirs.extend(site_packages_candidates)
    return [d for d in dirs if str(d) and d.exists()]


def add_cuda_paths() -> None:
    if sys.platform != "win32":
        return
    for p in get_cuda_search_dirs():
        try:
            os.add_dll_directory(str(p))
        except Exception:
            pass
        os.environ["PATH"] = f"{p};{os.environ.get('PATH', '')}"


def has_cublas12() -> bool:
    if sys.platform != "win32":
        return True
    for d in get_cuda_search_dirs():
        if (d / "cublas64_12.dll").exists():
            return True
    for entry in os.environ.get("PATH", "").split(";"):
        if entry and (Path(entry) / "cublas64_12.dll").exists():
            return True
    return False


def pick_device() -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_supported_compute_types("cuda") and has_cublas12():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def ensure_argos_model():
    import argostranslate.package as argos_pkg
    import argostranslate.translate as argos_tr

    installed = argos_tr.get_installed_languages()
    en_lang = next((lang for lang in installed if lang.code == "en"), None)
    ar_lang = next((lang for lang in installed if lang.code == "ar"), None)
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
    en_lang = next((lang for lang in installed if lang.code == "en"), None)
    ar_lang = next((lang for lang in installed if lang.code == "ar"), None)
    return en_lang.get_translation(ar_lang)


def get_default_loopback_info() -> dict:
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
        return {
            "index": loopback["index"],
            "name": loopback["name"],
            "channels": max(1, int(loopback["maxInputChannels"])),
            "rate": int(loopback["defaultSampleRate"]),
        }
    finally:
        p.terminate()


def resample_to_16k_mono(pcm_bytes: bytes, channels: int, src_rate: int) -> np.ndarray:
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (audio.size // channels) * channels
        audio = audio[:usable].reshape(-1, channels).mean(axis=1)
    if src_rate != 16000 and audio.size > 0:
        duration = audio.size / float(src_rate)
        target_len = max(1, int(duration * 16000))
        src_x = np.linspace(0.0, duration, num=audio.size, endpoint=False)
        dst_x = np.linspace(0.0, duration, num=target_len, endpoint=False)
        audio = np.interp(dst_x, src_x, audio).astype(np.float32)
    return audio


class CaptionStudioApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CAPTION STUDIO")
        self.root.geometry("680x200")
        self.root.attributes("-topmost", True)
        self.root.configure(bg=SOLID_BG)

        self.alpha = 0.92
        self.bg_visible = True
        self.log_visible = False
        self.mode_var = tk.StringVar(value="EN->AR")
        self.show_en_var = tk.BooleanVar(value=True)
        self.history: list[str] = []

        self.device, self.compute_type = pick_device()
        self.model_lock = threading.Lock()
        self.en_model = self._load_whisper_model("base.en")
        self.multi_model: WhisperModel | None = None
        self.translator = ensure_argos_model()

        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self.ui_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.stop_event = threading.Event()

        self._drag_x = 0
        self._drag_y = 0

        self._build_ui()
        self._apply_alpha()

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.capture_thread.start()
        self.worker_thread.start()

        self.root.after(100, self._poll_ui_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_whisper_model(self, model_size: str) -> WhisperModel:
        try:
            return WhisperModel(model_size, device=self.device, compute_type=self.compute_type)
        except Exception as exc:
            if self.device == "cuda" and "cublas" in str(exc).lower():
                self.device, self.compute_type = "cpu", "int8"
                return WhisperModel(model_size, device="cpu", compute_type="int8")
            raise

    def _fallback_to_cpu(self) -> None:
        if self.device == "cpu":
            return
        with self.model_lock:
            if self.device == "cpu":
                return
            self.device, self.compute_type = "cpu", "int8"
            self.en_model = WhisperModel("base.en", device="cpu", compute_type="int8")
            if self.multi_model is not None:
                self.multi_model = WhisperModel("base", device="cpu", compute_type="int8")
        print("Engine fallback: CPU (int8)")
        self.ui_queue.put(("status", "تم التحويل تلقائياً إلى CPU (cublas64_12.dll غير متوفر)"))

    def _build_ui(self) -> None:
        self.header = tk.Frame(self.root, bg=HEADER_BG)
        self.header.pack(fill="x")
        self.header.bind("<ButtonPress-1>", self._start_drag)
        self.header.bind("<B1-Motion>", self._on_drag)

        title_lbl = tk.Label(
            self.header,
            text="CAPTION STUDIO",
            fg="#e5e7eb",
            bg=HEADER_BG,
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=6,
        )
        title_lbl.pack(side="left")
        title_lbl.bind("<ButtonPress-1>", self._start_drag)
        title_lbl.bind("<B1-Motion>", self._on_drag)

        btn_style = {"bg": "#282e3a", "fg": "#e5e7eb", "bd": 0, "padx": 8, "pady": 3, "font": ("Segoe UI", 9)}
        tk.Button(self.header, text="Log", command=self._toggle_log, **btn_style).pack(side="right", padx=3, pady=3)
        self.bg_btn = tk.Button(self.header, text="BG: ON", command=self._toggle_bg, **btn_style)
        self.bg_btn.pack(side="right", padx=3, pady=3)
        tk.Button(self.header, text="+", command=lambda: self._change_alpha(0.06), **btn_style).pack(
            side="right", padx=2, pady=3
        )
        tk.Button(self.header, text="-", command=lambda: self._change_alpha(-0.06), **btn_style).pack(
            side="right", padx=2, pady=3
        )

        self.en_btn = tk.Button(
            self.header,
            text="EN: ON",
            command=self._toggle_en_text,
            bg="#1f3a2e",
            fg="#86efac",
            bd=0,
            padx=8,
            pady=3,
            font=("Segoe UI", 9, "bold"),
        )
        self.en_btn.pack(side="right", padx=4, pady=3)

        self.mode_btn = tk.Button(
            self.header,
            text="Mode: EN->AR",
            command=self._toggle_mode,
            bg="#23324d",
            fg="#93c5fd",
            bd=0,
            padx=8,
            pady=3,
            font=("Segoe UI", 9, "bold"),
        )
        self.mode_btn.pack(side="right", padx=4, pady=3)

        self.caption_label = tk.Label(
            self.root,
            text="جاهز لالتقاط الصوت والترجمة الفورية...",
            fg="#ffffff",
            bg=SOLID_BG,
            font=("Segoe UI", 16, "bold"),
            wraplength=640,
            justify="center",
        )
        self.caption_label.pack(expand=True, fill="both", padx=12, pady=10)
        self.caption_label.bind("<ButtonPress-1>", self._start_drag)
        self.caption_label.bind("<B1-Motion>", self._on_drag)

        self.log_box = tk.Text(
            self.root,
            height=5,
            bg="#0c0e12",
            fg="#cbd5e1",
            font=("Segoe UI", 9),
            bd=0,
            state="disabled",
        )

    def _start_drag(self, event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event) -> None:
        x = self.root.winfo_x() + event.x - self._drag_x
        y = self.root.winfo_y() + event.y - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def _apply_alpha(self) -> None:
        if self.bg_visible:
            self.root.attributes("-alpha", self.alpha)
        else:
            self.root.attributes("-alpha", 1.0)

    def _change_alpha(self, delta: float) -> None:
        self.alpha = min(1.0, max(0.35, round(self.alpha + delta, 2)))
        self._apply_alpha()

    def _toggle_bg(self) -> None:
        self.bg_visible = not self.bg_visible
        if sys.platform == "win32":
            if not self.bg_visible:
                # إخفاء الخلفية فعلياً وجعل النص فقط ظاهراً فوق الشاشة
                if self.log_visible:
                    self.log_box.pack_forget()
                self.header.pack_forget()
                self.root.overrideredirect(True)
                self.root.configure(bg=TRANSPARENT_KEY)
                self.caption_label.configure(bg=TRANSPARENT_KEY, fg="#ffffff")
                self.root.wm_attributes("-transparentcolor", TRANSPARENT_KEY)
                self.root.attributes("-alpha", 1.0)

                # زر صغير عائم لإعادة إظهار الشريط والخلفية
                if not hasattr(self, "restore_btn"):
                    self.restore_btn = tk.Button(
                        self.root,
                        text="BG: OFF",
                        command=self._toggle_bg,
                        bg="#1b1f27",
                        fg="#fde68a",
                        bd=0,
                        padx=6,
                        pady=2,
                        font=("Segoe UI", 8, "bold"),
                    )
                self.restore_btn.place(relx=1.0, rely=0.0, anchor="ne", x=-6, y=6)
            else:
                if hasattr(self, "restore_btn"):
                    self.restore_btn.place_forget()
                self.root.wm_attributes("-transparentcolor", "")
                self.root.overrideredirect(False)
                self.header.pack(fill="x", before=self.caption_label)
                self.root.configure(bg=SOLID_BG)
                self.caption_label.configure(bg=SOLID_BG, fg="#ffffff")
                if self.log_visible:
                    self.log_box.pack(fill="x", padx=10, pady=(0, 8))
                self.bg_btn.config(text="BG: ON")
                self._apply_alpha()
        else:
            bg = SOLID_BG if self.bg_visible else "#000000"
            self.root.configure(bg=bg)
            self.caption_label.configure(bg=bg)
            self.bg_btn.config(text="BG: ON" if self.bg_visible else "BG: OFF")

    def _toggle_log(self) -> None:
        self.log_visible = not self.log_visible
        if not self.bg_visible:
            return
        if self.log_visible:
            self.root.geometry("680x310")
            self.log_box.pack(fill="x", padx=10, pady=(0, 8))
        else:
            self.log_box.pack_forget()
            self.root.geometry("680x200")

    def _toggle_en_text(self) -> None:
        next_state = not self.show_en_var.get()
        self.show_en_var.set(next_state)
        if next_state:
            self.en_btn.config(text="EN: ON", bg="#1f3a2e", fg="#86efac")
        else:
            self.en_btn.config(text="EN: OFF", bg="#2b2d33", fg="#9ca3af")

    def _toggle_mode(self) -> None:
        if self.mode_var.get() == "EN->AR":
            self.mode_var.set("AUTO->AR")
            self.mode_btn.config(text="Mode: AUTO->AR (loading...)", fg="#fde68a")
            threading.Thread(target=self._ensure_multi_model, daemon=True).start()
        else:
            self.mode_var.set("EN->AR")
            self.mode_btn.config(text="Mode: EN->AR", fg="#93c5fd")

    def _ensure_multi_model(self) -> None:
        with self.model_lock:
            if self.multi_model is None:
                self.ui_queue.put(("status", "جاري تحميل نموذج كشف اللغات التلقائي (base)..."))
                self.multi_model = self._load_whisper_model("base")
        if self.mode_var.get() == "AUTO->AR":
            self.ui_queue.put(("mode_label", "Mode: AUTO->AR"))
            self.ui_queue.put(("status", "وضع AUTO->AR جاهز"))

    def _format_caption(self, mode: str, lang_code: str, src_text: str, ar_text: str) -> str:
        include_en = self.show_en_var.get()
        if mode == "EN->AR":
            if include_en and src_text:
                return f"{ar_text}\n{src_text}"
            return ar_text

        prefix = f"[{lang_code}] " if lang_code else ""
        if include_en and src_text and lang_code != "AR":
            return f"{prefix}{ar_text}\n{src_text}"
        return f"{prefix}{ar_text}"

    def _capture_loop(self) -> None:
        info = get_default_loopback_info()
        print(f"Engine: {self.device.upper()} (base.en)")
        print(f"Audio: {info['name']} ({info['rate']} Hz)")

        p = pyaudio.PyAudio()
        chunk_seconds = 3.0
        frames_per_buffer = 1024
        target_samples = int(info["rate"] * chunk_seconds)

        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=info["channels"],
                rate=info["rate"],
                input=True,
                input_device_index=info["index"],
                frames_per_buffer=frames_per_buffer,
            )
        except Exception as exc:
            self.ui_queue.put(("status", f"خطأ في فتح الصوت: {exc}"))
            p.terminate()
            return

        buffer = bytearray()
        bytes_per_sample = 2 * info["channels"]
        target_bytes = target_samples * bytes_per_sample

        try:
            while not self.stop_event.is_set():
                try:
                    data = stream.read(frames_per_buffer, exception_on_overflow=False)
                except Exception:
                    time.sleep(0.05)
                    continue
                buffer.extend(data)
                if len(buffer) >= target_bytes:
                    chunk = resample_to_16k_mono(bytes(buffer[:target_bytes]), info["channels"], info["rate"])
                    del buffer[:target_bytes]
                    if np.abs(chunk).mean() > 0.004:
                        try:
                            self.audio_queue.put_nowait(chunk)
                        except queue.Full:
                            pass
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    def _worker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                audio_chunk = self.audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            mode = self.mode_var.get()
            try:
                if mode == "EN->AR":
                    segments, _ = self.en_model.transcribe(audio_chunk, language="en", task="transcribe", vad_filter=True)
                    en_text = " ".join(s.text.strip() for s in segments).strip()
                    if not en_text:
                        continue
                    ar_text = self.translator.translate(en_text)
                    formatted = self._format_caption("EN->AR", "EN", en_text, ar_text)
                    self.ui_queue.put(("caption", formatted))
                else:
                    with self.model_lock:
                        if self.multi_model is None:
                            self.multi_model = self._load_whisper_model("base")
                            self.ui_queue.put(("mode_label", "Mode: AUTO->AR"))
                        model = self.multi_model

                    segments, info = model.transcribe(audio_chunk, language=None, task="translate", vad_filter=True)
                    en_text = " ".join(s.text.strip() for s in segments).strip()
                    if not en_text:
                        continue

                    lang_code = (info.language or "auto").upper()
                    if info.language == "ar":
                        ar_segments, _ = model.transcribe(
                            audio_chunk, language="ar", task="transcribe", vad_filter=True
                        )
                        ar_text = " ".join(s.text.strip() for s in ar_segments).strip()
                    else:
                        ar_text = self.translator.translate(en_text)

                    formatted = self._format_caption("AUTO->AR", lang_code, en_text, ar_text)
                    self.ui_queue.put(("caption", formatted))
            except Exception as exc:
                err_msg = str(exc)
                if "cublas" in err_msg.lower() and self.device == "cuda":
                    try:
                        self._fallback_to_cpu()
                        continue
                    except Exception as fb_exc:
                        self.ui_queue.put(("status", f"فشل التحويل إلى CPU: {fb_exc}"))
                        continue
                self.ui_queue.put(("status", f"خطأ أثناء المعالجة: {err_msg}"))

    def _poll_ui_queue(self) -> None:
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "caption":
                self.caption_label.config(text=payload)
                compact = payload.replace("\n", " | ")
                self.history.append(compact)
                self.history = self.history[-15:]
                self.log_box.config(state="normal")
                self.log_box.delete("1.0", "end")
                self.log_box.insert("end", "\n".join(self.history))
                self.log_box.config(state="disabled")
            elif kind == "status":
                self.caption_label.config(text=payload)
            elif kind == "mode_label":
                self.mode_btn.config(text=payload, fg="#fde68a")

        if not self.stop_event.is_set():
            self.root.after(100, self._poll_ui_queue)

    def _on_close(self) -> None:
        self.stop_event.set()
        self.root.destroy()


def main() -> None:
    add_cuda_paths()
    root = tk.Tk()
    CaptionStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
