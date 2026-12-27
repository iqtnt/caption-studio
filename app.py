import os
import queue
import threading
import tkinter as tk
from pathlib import Path
import numpy as np
import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel
import argostranslate.package
import argostranslate.translate

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def inject_nvidia_dll_paths():
    bases = [
        Path(__file__).resolve().parent / ".venv" / "Lib" / "site-packages" / "nvidia",
        Path(__file__).resolve().parent / "whisper_env" / "Lib" / "site-packages" / "nvidia",
        Path(r"C:\Users\zero\whisper_env\Lib\site-packages\nvidia"),
    ]
    added = []
    for base in bases:
        if base.exists():
            for bin_dir in base.glob("*/bin"):
                p = str(bin_dir)
                if p not in os.environ.get("PATH", ""):
                    added.append(p)
                    try:
                        os.add_dll_directory(p)
                    except Exception:
                        pass
    if added:
        os.environ["PATH"] = ";".join(added) + ";" + os.environ.get("PATH", "")


inject_nvidia_dll_paths()

# ---------- الإعدادات ----------
PREFER_CUDA = True
GPU_MODEL = "base.en"
CPU_MODEL = "tiny.en"
CHUNK_SECONDS = 1.5
SILENCE_THRESHOLD = 0.005
HISTORY_LIMIT = 15
CPU_THREADS = 6

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAS_AR_FIX = True
except Exception:
    HAS_AR_FIX = False


def fix_ar(text: str) -> str:
    if not text or not HAS_AR_FIX:
        return text
    try:
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def ensure_argos_model():
    langs = argostranslate.translate.get_installed_languages()
    en = next((l for l in langs if l.code == "en"), None)
    ar = next((l for l in langs if l.code == "ar"), None)
    if en and ar and en.get_translation(ar):
        return en.get_translation(ar)

    print("Downloading Argos en->ar translation model...")
    argostranslate.package.update_package_index()
    pkgs = argostranslate.package.get_available_packages()
    pkg = next((p for p in pkgs if p.from_code == "en" and p.to_code == "ar"), None)
    if not pkg:
        raise RuntimeError("Argos en->ar package not found.")
    argostranslate.package.install_from_path(pkg.download())

    langs = argostranslate.translate.get_installed_languages()
    en = next((l for l in langs if l.code == "en"), None)
    ar = next((l for l in langs if l.code == "ar"), None)
    return en.get_translation(ar)


def load_whisper():
    if PREFER_CUDA:
        try:
            m = WhisperModel(GPU_MODEL, device="cuda", compute_type="float16")
            print(f"Engine: CUDA ({GPU_MODEL})")
            return m
        except Exception as e:
            print(f"CUDA fallback -> CPU: {e}")
    m = WhisperModel(CPU_MODEL, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS)
    print(f"Engine: CPU ({CPU_MODEL})")
    return m


model = load_whisper()
translator = ensure_argos_model()

audio_queue = queue.Queue(maxsize=2)
stt_to_tr = queue.Queue(maxsize=4)
ui_queue = queue.Queue()
running = True


def open_loopback(p: pyaudio.PyAudio):
    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
    devs = list(p.get_loopback_device_info_generator())
    if not devs:
        return None, None, None, None

    key = default_out["name"][:22].lower()
    ordered = [d for d in devs if key in d["name"].lower()] + [
        d for d in devs if key not in d["name"].lower()
    ]

    for dev in ordered:
        sr = int(dev["defaultSampleRate"])
        max_ch = max(1, int(dev["maxInputChannels"]))
        for ch in (max_ch, 2, 1):
            try:
                stream = p.open(
                    format=pyaudio.paInt16,
                    channels=ch,
                    rate=sr,
                    frames_per_buffer=1024,
                    input=True,
                    input_device_index=dev["index"],
                )
                return stream, dev, sr, ch
            except Exception:
                continue
    return None, None, None, None


def capture_worker():
    p = pyaudio.PyAudio()
    stream = None
    try:
        stream, dev, sr, ch = open_loopback(p)
        if not stream:
            ui_queue.put(("Audio error", "تعذّر العثور على مخرج صوت نشط"))
            return

        print(f"Audio: {dev['name']} ({sr} Hz)")
        target_samples = int(sr * CHUNK_SECONDS)
        buf, total = [], 0

        while running:
            try:
                raw = stream.read(1024, exception_on_overflow=False)
            except Exception:
                continue
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            buf.append(arr)
            total += len(arr)

            if total >= target_samples:
                chunk = np.concatenate(buf)
                buf, total = [], 0
                if audio_queue.full():
                    try:
                        audio_queue.get_nowait()
                    except queue.Empty:
                        pass
                audio_queue.put((chunk, sr))
    finally:
        if stream:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        p.terminate()


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return audio
    n = max(1, int(len(audio) * 16000 / sr))
    return np.interp(
        np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio
    ).astype(np.float32)


def stt_worker():
    prev = ""
    while running:
        try:
            chunk, sr = audio_queue.get(timeout=0.25)
        except queue.Empty:
            continue

        if not chunk.size or float(np.max(np.abs(chunk))) < SILENCE_THRESHOLD:
            continue

        try:
            segs, _ = model.transcribe(
                to_16k(chunk, sr),
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=220),
            )
            text_en = " ".join(s.text.strip() for s in segs).strip()
            if len(text_en) >= 2 and text_en.lower() != prev:
                prev = text_en.lower()
                if stt_to_tr.full():
                    try:
                        stt_to_tr.get_nowait()
                    except queue.Empty:
                        pass
                stt_to_tr.put(text_en)
        except Exception as e:
            print("STT:", e)


cache = {}


def tr_worker():
    while running:
        try:
            text_en = stt_to_tr.get(timeout=0.25)
        except queue.Empty:
            continue

        key = text_en.lower()
        if key in cache:
            text_ar = cache[key]
        else:
            try:
                text_ar = translator.translate(text_en) or text_en
                cache[key] = text_ar
            except Exception:
                text_ar = text_en

        ui_queue.put((text_en, text_ar))


class CaptionBar:
    KEY_BG = "#010203"
    SOLID_BG = "#11151c"

    def __init__(self):
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.alpha = 0.92
        self.root.attributes("-alpha", self.alpha)
        self.root.configure(bg=self.SOLID_BG)
        try:
            self.root.wm_attributes("-transparentcolor", self.KEY_BG)
        except Exception:
            pass

        w = 940
        h_closed = 132
        self.h_open = 340
        self.w = w
        self.h_closed = h_closed

        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h_closed}+{(sw - w)//2}+{sh - h_closed - 55}")

        header = tk.Frame(self.root, bg="#181e29", height=32)
        header.pack(fill="x")

        tk.Label(
            header,
            text="  CAPTION STUDIO  |  EN -> AR",
            bg="#181e29",
            fg="#cbd5e1",
            font=("Segoe UI Semibold", 9),
        ).pack(side="left", padx=6)

        btn_cfg = dict(
            bg="#232b3b", fg="#e2e8f0", bd=0, padx=8, pady=2, cursor="hand2", font=("Segoe UI", 8)
        )

        tk.Button(
            header, text="X", command=self.close,
            bg="#2b1d22", fg="#fda4af", bd=0, padx=8, pady=2, cursor="hand2", font=("Segoe UI", 8, "bold"),
        ).pack(side="right", padx=(2, 6), pady=4)
        self.log_btn = tk.Button(header, text="Log", command=self.toggle_history, **btn_cfg)
        self.log_btn.pack(side="right", padx=2, pady=4)
        self.bg_btn = tk.Button(header, text="BG", command=self.toggle_text_bg, **btn_cfg)
        self.bg_btn.pack(side="right", padx=2, pady=4)
        tk.Button(header, text="+", command=lambda: self.step_alpha(0.06), **btn_cfg).pack(side="right", padx=2, pady=4)
        tk.Button(header, text="-", command=lambda: self.step_alpha(-0.06), **btn_cfg).pack(side="right", padx=2, pady=4)

        self.text_zone = tk.Frame(self.root, bg=self.SOLID_BG)
        self.text_zone.pack(fill="x", padx=12, pady=(8, 4))

        self.ar_now = tk.Label(
            self.text_zone, text=fix_ar("بانتظار الصوت..."),
            bg=self.SOLID_BG, fg="#38bdf8", font=("Segoe UI", 17, "bold"),
            wraplength=w - 40, justify="center",
        )
        self.ar_now.pack(pady=(4, 2))

        self.en_now = tk.Label(
            self.text_zone, text="Listening to live stream audio",
            bg=self.SOLID_BG, fg="#cbd5e1", font=("Segoe UI", 10),
            wraplength=w - 40, justify="center",
        )
        self.en_now.pack(pady=(0, 4))

        self.list_frame = tk.Frame(self.root, bg=self.SOLID_BG)
        self.history_text = tk.Text(
            self.list_frame,
            bg="#0c0f14",
            fg="#e2e8f0",
            font=("Segoe UI", 10),
            bd=0,
            highlightthickness=1,
            highlightbackground="#222a38",
            wrap="word",
            state="disabled",
            padx=10,
            pady=8,
        )
        self.history_text.pack(fill="both", expand=True)

        self.items = []
        self.history_visible = False
        self.text_bg_visible = True

        for wdg in (header, self.root, self.text_zone, self.ar_now, self.en_now):
            wdg.bind("<ButtonPress-1>", self.start_drag)
            wdg.bind("<B1-Motion>", self.on_drag)

        self.tick()

    def start_drag(self, e):
        self.dx, self.dy = e.x, e.y

    def on_drag(self, e):
        x = self.root.winfo_x() + e.x - self.dx
        y = self.root.winfo_y() + e.y - self.dy
        self.root.geometry(f"+{x}+{y}")

    def step_alpha(self, delta: float):
        self.alpha = max(0.35, min(1.0, round(self.alpha + delta, 2)))
        self.root.attributes("-alpha", self.alpha)

    def toggle_text_bg(self):
        self.text_bg_visible = not self.text_bg_visible
        bg = self.SOLID_BG if self.text_bg_visible else self.KEY_BG
        self.root.configure(bg=bg)
        self.text_zone.configure(bg=bg)
        self.ar_now.configure(bg=bg)
        self.en_now.configure(bg=bg)
        if not self.history_visible:
            self.list_frame.configure(bg=bg)
        self.bg_btn.configure(fg="#38bdf8" if self.text_bg_visible else "#94a3b8")

    def toggle_history(self):
        if self.history_visible:
            self.list_frame.pack_forget()
            self.root.geometry(f"{self.root.winfo_width()}x{self.h_closed}")
            self.history_visible = False
            self.log_btn.configure(fg="#e2e8f0")
        else:
            self.list_frame.pack(fill="both", expand=True, padx=14, pady=(2, 12))
            self.root.geometry(f"{self.root.winfo_width()}x{self.h_open}")
            self.render_history()
            self.history_visible = True
            self.log_btn.configure(fg="#38bdf8")

    def render_history(self):
        lines = []
        for idx, (ar, en) in enumerate(reversed(self.items), start=1):
            lines.append(f"{idx:02d}. {fix_ar(ar)}  —  {en}")
        self.history_text.config(state="normal")
        self.history_text.delete("1.0", "end")
        self.history_text.insert("1.0", "\n".join(lines))
        self.history_text.config(state="disabled")

    def tick(self):
        changed = False
        try:
            while True:
                en, ar = ui_queue.get_nowait()
                self.en_now.config(text=en)
                self.ar_now.config(text=fix_ar(ar))
                self.items.append((ar, en))
                self.items = self.items[-HISTORY_LIMIT:]
                changed = True
        except queue.Empty:
            pass

        if changed and self.history_visible:
            self.render_history()

        if running:
            self.root.after(60, self.tick)

    def close(self):
        global running
        running = False
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    threading.Thread(target=capture_worker, daemon=True).start()
    threading.Thread(target=stt_worker, daemon=True).start()
    threading.Thread(target=tr_worker, daemon=True).start()
    CaptionBar().run()
