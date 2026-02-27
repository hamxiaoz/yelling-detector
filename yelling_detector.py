"""
Yelling Detector — Real-time volume monitor with multi-speaker diarization.
Architecture: Audio callback (C thread) → queue.Queue → main thread (tkinter).
Speaker diarization via resemblyzer (optional; graceful fallback if not installed).
"""

from __future__ import annotations

import math
import platform
import queue
import subprocess
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from typing import Callable

import customtkinter as ctk
import numpy as np
import sounddevice as sd

# ---------------------------------------------------------------------------
# Optional resemblyzer import — sets DIARIZATION_AVAILABLE at module load
# ---------------------------------------------------------------------------

DIARIZATION_AVAILABLE = False
try:
    from resemblyzer import VoiceEncoder, preprocess_wav  # type: ignore
    DIARIZATION_AVAILABLE = True
except Exception:
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_RATE = 44100
BLOCK_SIZE = 1024          # ~23 ms per block at 44100 Hz
CHANNELS = 1
POLL_INTERVAL_MS = 30      # GUI poll rate
QUEUE_MAXSIZE = 50

DB_MIN = -60.0             # dBFS floor (silence)
DB_MAX = 0.0               # dBFS ceiling (full scale)
DISPLAY_MIN = 30.0         # display dB floor shown to user
DISPLAY_MAX = 100.0        # display dB ceiling shown to user
THRESHOLD_DEFAULT = 70.0   # display dB
SMOOTHING_DEFAULT = 0.15   # EMA alpha
COOLDOWN_DEFAULT = 3.0     # seconds

ALARM_FREQS = (880, 660)   # Hz — alternating tones
ALARM_DURATION = 0.6       # seconds total
TTS_RATE = 200             # words per minute (macOS say)

# Multi-speaker diarization
MAX_SPEAKERS = 6
SPEAKER_COLORS = ["#2196F3", "#FF9800", "#9C27B0", "#00BCD4", "#8BC34A", "#F44336"]
EMBED_CHUNK_SAMPLES = int(SAMPLE_RATE * 1.6)   # ~70560 samples
SIMILARITY_THRESHOLD = 0.75
SPEAKER_METER_H = 18
SPEAKER_METER_GAP = 4

# Dark theme colours
BG_DARK = "#1a1a2e"
METER_BG = "#0f0f1a"
GREEN = "#00e676"
YELLOW = "#ffea00"
RED = "#ff1744"
THRESHOLD_COLOR = "#ffffff"
PEAK_COLOR = "#ffffff"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def dbfs_to_display(dbfs: float) -> float:
    """Map dBFS [-60, 0] → display dB [30, 100]."""
    ratio = (dbfs - DB_MIN) / (DB_MAX - DB_MIN)
    return DISPLAY_MIN + ratio * (DISPLAY_MAX - DISPLAY_MIN)


def display_to_dbfs(display_db: float) -> float:
    """Map display dB [30, 100] → dBFS [-60, 0]."""
    ratio = (display_db - DISPLAY_MIN) / (DISPLAY_MAX - DISPLAY_MIN)
    return DB_MIN + ratio * (DB_MAX - DB_MIN)


def lerp_color(c1: str, c2: str, t: float) -> str:
    """Linear-interpolate between two hex colours."""
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def meter_color(ratio: float) -> str:
    """Return gradient color: green→yellow (0–0.6), yellow→red (0.6–1.0)."""
    if ratio < 0.6:
        return lerp_color(GREEN, YELLOW, ratio / 0.6)
    return lerp_color(YELLOW, RED, (ratio - 0.6) / 0.4)


def dim_color(hex_color: str, factor: float = 0.4) -> str:
    """Blend a colour toward METER_BG by factor (0=original, 1=METER_BG)."""
    return lerp_color(hex_color, METER_BG, factor)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AudioFrame:
    """A single audio chunk with dBFS and raw samples for diarization."""
    dbfs: float
    raw_samples: np.ndarray   # indata[:, 0].copy() — callback must copy
    error: bool = False       # replaces NaN sentinel


@dataclass
class SpeakerMeterItems:
    """Per-speaker canvas row state."""
    row_frame: tk.Frame
    canvas: tk.Canvas
    label: ctk.CTkLabel
    bg_id: int
    fill_id: int
    threshold_id: int
    peak_id: int
    peak_db: float = DB_MIN
    smoothed_db: float = DB_MIN


# ---------------------------------------------------------------------------
# AudioEngine
# ---------------------------------------------------------------------------

class AudioEngine:
    """Wraps sounddevice.InputStream. Pushes AudioFrame objects to a shared queue."""

    def __init__(self, device_index: int, audio_queue: "queue.Queue[AudioFrame]") -> None:
        self._device = device_index
        self._queue = audio_queue
        self._stream: sd.InputStream | None = None

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            try:
                self._queue.put_nowait(
                    AudioFrame(dbfs=DB_MIN, raw_samples=np.array([]), error=True)
                )
            except queue.Full:
                pass
            return

        raw = indata[:, 0].copy()   # must copy — PortAudio reuses buffer
        rms = np.sqrt(np.mean(raw ** 2))
        db = 20.0 * math.log10(rms) if rms > 1e-10 else DB_MIN
        db = max(DB_MIN, min(DB_MAX, db))
        try:
            self._queue.put_nowait(AudioFrame(dbfs=db, raw_samples=raw))
        except queue.Full:
            pass  # drop sample — never block the audio callback

    def start(self) -> None:
        self._stream = sd.InputStream(
            device=self._device,
            channels=CHANNELS,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None


# ---------------------------------------------------------------------------
# SpeakerTracker
# ---------------------------------------------------------------------------

class SpeakerTracker:
    """
    Daemon thread that accumulates audio frames, runs resemblyzer embeddings,
    and tracks per-speaker centroids via cosine similarity.
    """

    def __init__(self) -> None:
        self._centroids: list[np.ndarray] = []
        self._counts: list[int] = []
        self._result: dict[int, float] = {}       # speaker_id → latest dBFS
        self._active_speaker: int = 0
        self._sample_buffer: list[np.ndarray] = []
        self._buffer_len: int = 0
        self._embed_queue: queue.Queue[AudioFrame | None] = queue.Queue(maxsize=20)
        self._lock = threading.Lock()
        self._available = DIARIZATION_AVAILABLE
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Public API (called from main thread)
    # ------------------------------------------------------------------

    def start(self) -> None:
        if not self._available:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="SpeakerTracker")
        self._thread.start()

    def stop(self) -> None:
        if self._available:
            try:
                self._embed_queue.put_nowait(None)  # sentinel
            except queue.Full:
                pass

    def feed(self, frame: AudioFrame) -> None:
        """Non-blocking feed from main thread each poll cycle."""
        if not self._available:
            return
        try:
            self._embed_queue.put_nowait(frame)
        except queue.Full:
            pass  # drop — tracker can catch up

    def get_result(self) -> tuple[dict[int, float], int, bool]:
        """Return (speaker_id→dbfs, active_id, is_available) thread-safely."""
        with self._lock:
            return dict(self._result), self._active_speaker, self._available

    def reset(self) -> None:
        """Clear all learned speaker centroids and results."""
        with self._lock:
            self._centroids.clear()
            self._counts.clear()
            self._result.clear()
            self._active_speaker = 0
        self._sample_buffer.clear()
        self._buffer_len = 0
        # drain embed queue
        while True:
            try:
                self._embed_queue.get_nowait()
            except queue.Empty:
                break

    # ------------------------------------------------------------------
    # Inference loop (daemon thread)
    # ------------------------------------------------------------------

    def _run(self) -> None:
        try:
            encoder = VoiceEncoder()
        except Exception:
            self._available = False
            return

        while True:
            frame = self._embed_queue.get()
            if frame is None:
                break  # stop sentinel
            if frame.error or frame.raw_samples.size == 0:
                continue

            self._sample_buffer.append(frame.raw_samples)
            self._buffer_len += len(frame.raw_samples)

            if self._buffer_len < EMBED_CHUNK_SAMPLES:
                continue

            # Enough data — run embedding
            chunk = np.concatenate(self._sample_buffer)[:EMBED_CHUNK_SAMPLES]
            self._sample_buffer = []
            self._buffer_len = 0

            try:
                wav = preprocess_wav(chunk, source_sr=SAMPLE_RATE)
                embedding = encoder.embed_utterance(wav)
            except Exception:
                continue

            speaker_id = self._assign_speaker(embedding)

            # Compute dbfs from chunk
            rms = np.sqrt(np.mean(chunk ** 2))
            dbfs = 20.0 * math.log10(rms) if rms > 1e-10 else DB_MIN
            dbfs = max(DB_MIN, min(DB_MAX, dbfs))

            with self._lock:
                self._result[speaker_id] = dbfs
                self._active_speaker = speaker_id

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-10:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _assign_speaker(self, embedding: np.ndarray) -> int:
        if not self._centroids:
            self._centroids.append(embedding.copy())
            self._counts.append(1)
            return 0

        sims = [self._cosine_sim(embedding, c) for c in self._centroids]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        if best_sim >= SIMILARITY_THRESHOLD:
            # Update running mean centroid
            n = self._counts[best_idx]
            self._centroids[best_idx] = (self._centroids[best_idx] * n + embedding) / (n + 1)
            self._counts[best_idx] = n + 1
            return best_idx
        elif len(self._centroids) < MAX_SPEAKERS:
            # New speaker
            self._centroids.append(embedding.copy())
            self._counts.append(1)
            return len(self._centroids) - 1
        else:
            # All slots full — assign to best match (update centroid)
            n = self._counts[best_idx]
            self._centroids[best_idx] = (self._centroids[best_idx] * n + embedding) / (n + 1)
            self._counts[best_idx] = n + 1
            return best_idx


# ---------------------------------------------------------------------------
# AlertManager
# ---------------------------------------------------------------------------

class AlertManager:
    """Manages yelling alert cooldown, alarm sound, and TTS."""

    def __init__(self, cooldown_secs: float = COOLDOWN_DEFAULT) -> None:
        self.cooldown_secs = cooldown_secs
        self._lock = threading.Lock()
        self._last_alert_time = 0.0

    def should_alert(
        self,
        active_speaker_id: int | None = None,
        focused_speaker_id: int | None = None,
    ) -> bool:
        # If focused on a specific speaker and active doesn't match → skip (no cooldown update)
        if focused_speaker_id is not None and active_speaker_id != focused_speaker_id:
            return False
        with self._lock:
            now = time.monotonic()
            if now - self._last_alert_time >= self.cooldown_secs:
                self._last_alert_time = now
                return True
            return False

    def trigger(self, on_visual: Callable[[], None], speaker_label: str = "") -> None:
        """Call on_visual() immediately (must be main thread), then spawn sound/TTS threads."""
        on_visual()
        t_alarm = threading.Thread(target=self._play_alarm, daemon=True)
        t_tts = threading.Thread(target=self._speak, args=(speaker_label,), daemon=True)
        t_alarm.start()
        t_tts.start()

    def _play_alarm(self) -> None:
        sr = SAMPLE_RATE
        half = ALARM_DURATION / 2
        samples_per_half = int(sr * half)
        t880 = np.linspace(0, half, samples_per_half, endpoint=False)
        t660 = np.linspace(0, half, samples_per_half, endpoint=False)
        wave880 = 0.5 * np.sin(2 * np.pi * ALARM_FREQS[0] * t880).astype(np.float32)
        wave660 = 0.5 * np.sin(2 * np.pi * ALARM_FREQS[1] * t660).astype(np.float32)
        alarm = np.concatenate([wave880, wave660])
        try:
            sd.play(alarm, samplerate=sr)
            sd.wait()
        except Exception:
            pass

    def _speak(self, speaker_label: str = "") -> None:
        if speaker_label:
            message = f"Warning, {speaker_label} is yelling"
        else:
            message = "Warning, yelling detected"

        if platform.system() == "Darwin":
            try:
                subprocess.Popen(
                    ["say", "-r", str(TTS_RATE), message],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
        else:
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", TTS_RATE)
                engine.say(message)
                engine.runAndWait()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# YellingDetectorApp
# ---------------------------------------------------------------------------

class YellingDetectorApp(ctk.CTk):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()

        # App-level state
        self._audio_queue: queue.Queue[AudioFrame] = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self._engine: AudioEngine | None = None
        self._alert_mgr = AlertManager(cooldown_secs=COOLDOWN_DEFAULT)
        self._monitoring = False
        self._smoothed_db: float = DB_MIN
        self._peak_db: float = DB_MIN
        self._poll_job: str | None = None
        self._flash_count = 0

        # Speaker tracker (created when diarization available)
        self._speaker_tracker: SpeakerTracker | None = (
            SpeakerTracker() if DIARIZATION_AVAILABLE else None
        )
        self._known_speaker_count: int = 0

        # Meter canvas item IDs (pre-created to avoid flicker)
        self._meter_bg_id: int | None = None
        self._meter_fill_id: int | None = None
        self._meter_threshold_id: int | None = None
        self._meter_peak_id: int | None = None

        # Speaker meter rows (pre-created, hidden until needed)
        self._speaker_meters: list[SpeakerMeterItems] = []

        self._build_ui()
        self._populate_devices()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("Yelling Detector")
        self.resizable(False, False)
        self.configure(fg_color=BG_DARK)

        # ── Device row ──────────────────────────────────────────────────
        device_frame = ctk.CTkFrame(self, fg_color="transparent")
        device_frame.pack(fill="x", padx=16, pady=(14, 4))

        ctk.CTkLabel(device_frame, text="Device:", width=70, anchor="w").pack(side="left")
        self._device_var = tk.StringVar()
        self._device_combo = ctk.CTkComboBox(
            device_frame,
            variable=self._device_var,
            width=360,
            state="readonly",
        )
        self._device_combo.pack(side="left", padx=(8, 0))

        # ── Speaker meters panel (diarization mode) ──────────────────────
        if DIARIZATION_AVAILABLE:
            self._speaker_panel = ctk.CTkFrame(self, fg_color="#0d0d1f", corner_radius=10)
            self._speaker_panel.pack(fill="x", padx=16, pady=(8, 0))
            self._build_speaker_meter_rows()

            # Focus selector row
            focus_frame = ctk.CTkFrame(self, fg_color="transparent")
            focus_frame.pack(fill="x", padx=16, pady=(4, 0))

            ctk.CTkLabel(focus_frame, text="Focus:", width=50, anchor="w").pack(side="left")

            self._focus_var = tk.StringVar(value="All Speakers")
            self._focus_combo = ctk.CTkComboBox(
                focus_frame,
                variable=self._focus_var,
                values=["All Speakers"],
                width=180,
                state="readonly",
            )
            self._focus_combo.pack(side="left", padx=(4, 12))

            ctk.CTkButton(
                focus_frame,
                text="Reset Speakers",
                width=120,
                height=28,
                command=self._reset_speakers,
            ).pack(side="left")
        else:
            # ── Fallback: single canvas meter ────────────────────────────
            meter_outer = ctk.CTkFrame(self, fg_color="#0d0d1f", corner_radius=10)
            meter_outer.pack(fill="x", padx=16, pady=8)

            self._canvas = tk.Canvas(
                meter_outer,
                width=460,
                height=32,
                bg=METER_BG,
                highlightthickness=0,
            )
            self._canvas.pack(padx=8, pady=8)
            self._init_meter_items()

        # ── dB readout ───────────────────────────────────────────────────
        readout_frame = ctk.CTkFrame(self, fg_color="transparent")
        readout_frame.pack(pady=(4, 0))

        if DIARIZATION_AVAILABLE:
            self._spk_readout_label = ctk.CTkLabel(
                readout_frame,
                text="",
                font=ctk.CTkFont(family="Menlo", size=14, weight="bold"),
                text_color="#888888",
                width=55,
                anchor="e",
            )
            self._spk_readout_label.pack(side="left", padx=(0, 4))

        self._db_label = ctk.CTkLabel(
            readout_frame,
            text="-- dB",
            font=ctk.CTkFont(family="Menlo", size=36, weight="bold"),
            text_color="#e0e0e0",
        )
        self._db_label.pack(side="left" if DIARIZATION_AVAILABLE else "top")

        self._warning_label = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=RED,
        )
        self._warning_label.pack(pady=(2, 6))

        # ── Sliders ──────────────────────────────────────────────────────
        sliders_frame = ctk.CTkFrame(self, fg_color="#12122a", corner_radius=10)
        sliders_frame.pack(fill="x", padx=16, pady=8)

        self._threshold_var = tk.DoubleVar(value=THRESHOLD_DEFAULT)
        self._smoothing_var = tk.DoubleVar(value=SMOOTHING_DEFAULT)
        self._cooldown_var = tk.DoubleVar(value=COOLDOWN_DEFAULT)

        self._build_slider_row(
            sliders_frame, "Threshold:", self._threshold_var,
            40.0, 100.0, "dB",
            self._on_threshold_change,
        )
        self._build_slider_row(
            sliders_frame, "Smoothing:", self._smoothing_var,
            0.05, 0.50, "",
            self._on_smoothing_change,
        )
        self._build_slider_row(
            sliders_frame, "Cooldown:", self._cooldown_var,
            0.5, 10.0, "s",
            self._on_cooldown_change,
        )

        # ── Start / Stop button ──────────────────────────────────────────
        self._toggle_btn = ctk.CTkButton(
            self,
            text="Start Monitoring",
            font=ctk.CTkFont(size=15, weight="bold"),
            height=44,
            command=self._toggle_monitoring,
        )
        self._toggle_btn.pack(fill="x", padx=16, pady=8)

        # ── Status bar ───────────────────────────────────────────────────
        self._status_label = ctk.CTkLabel(
            self,
            text="Status: Select a device and click Start.",
            anchor="w",
            font=ctk.CTkFont(size=12),
            text_color="#888888",
        )
        self._status_label.pack(fill="x", padx=16, pady=(0, 12))

    def _build_speaker_meter_rows(self) -> None:
        """Pre-create all MAX_SPEAKERS rows, hidden initially."""
        for i in range(MAX_SPEAKERS):
            color = SPEAKER_COLORS[i]
            row_frame = tk.Frame(self._speaker_panel, bg="#0d0d1f")
            # Don't pack yet — revealed as speakers are detected

            inner = tk.Frame(row_frame, bg="#0d0d1f")
            inner.pack(fill="x", padx=8, pady=SPEAKER_METER_GAP // 2)

            label = ctk.CTkLabel(
                inner,
                text=f"Spk {i + 1} ○",
                font=ctk.CTkFont(family="Menlo", size=12, weight="bold"),
                text_color=dim_color(color),
                width=60,
                anchor="w",
            )
            label.pack(side="left")

            canvas = tk.Canvas(
                inner,
                width=460,
                height=SPEAKER_METER_H,
                bg=METER_BG,
                highlightthickness=0,
            )
            canvas.pack(side="left", padx=(4, 0))

            w, h = 460, SPEAKER_METER_H
            bg_id = canvas.create_rectangle(0, 0, w, h, fill=METER_BG, outline="")
            fill_id = canvas.create_rectangle(0, 0, 0, h, fill=color, outline="")
            threshold_id = canvas.create_line(0, 0, 0, h, fill=THRESHOLD_COLOR, width=2, dash=(4, 3))
            peak_id = canvas.create_rectangle(0, 0, 0, h, fill=PEAK_COLOR, outline="")

            self._speaker_meters.append(SpeakerMeterItems(
                row_frame=row_frame,
                canvas=canvas,
                label=label,
                bg_id=bg_id,
                fill_id=fill_id,
                threshold_id=threshold_id,
                peak_id=peak_id,
            ))

    def _build_slider_row(
        self,
        parent: ctk.CTkFrame,
        label: str,
        variable: tk.DoubleVar,
        from_: float,
        to: float,
        unit: str,
        command: Callable,
    ) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=5)

        ctk.CTkLabel(row, text=label, width=90, anchor="w").pack(side="left")
        slider = ctk.CTkSlider(row, variable=variable, from_=from_, to=to, command=command)
        slider.pack(side="left", fill="x", expand=True, padx=(8, 8))

        val_label = ctk.CTkLabel(row, width=60, anchor="e",
                                  text=self._format_slider_value(variable.get(), unit))
        val_label.pack(side="left")

        variable.trace_add("write", lambda *_: val_label.configure(
            text=self._format_slider_value(variable.get(), unit)
        ))

    def _format_slider_value(self, value: float, unit: str) -> str:
        if unit == "dB":
            return f"{value:.0f} {unit}"
        if unit == "s":
            return f"{value:.1f} {unit}"
        return f"{value:.2f}"

    # ------------------------------------------------------------------
    # Canvas Meter (fallback single-meter mode)
    # ------------------------------------------------------------------

    def _init_meter_items(self) -> None:
        """Pre-create canvas items once to avoid flicker on updates."""
        w, h = 460, 32
        self._meter_bg_id = self._canvas.create_rectangle(
            0, 0, w, h, fill=METER_BG, outline=""
        )
        self._meter_fill_id = self._canvas.create_rectangle(
            0, 0, 0, h, fill=GREEN, outline=""
        )
        self._meter_threshold_id = self._canvas.create_line(
            0, 0, 0, h,
            fill=THRESHOLD_COLOR, width=2, dash=(4, 3)
        )
        self._meter_peak_id = self._canvas.create_rectangle(
            0, 0, 0, h, fill=PEAK_COLOR, outline=""
        )

    def _update_meter(self, smoothed_db: float, threshold_dbfs: float) -> None:
        w, h = 460, 32

        ratio = (smoothed_db - DB_MIN) / (DB_MAX - DB_MIN)
        ratio = max(0.0, min(1.0, ratio))
        fill_w = ratio * w
        color = meter_color(ratio)
        self._canvas.coords(self._meter_fill_id, 0, 0, fill_w, h)
        self._canvas.itemconfig(self._meter_fill_id, fill=color)

        t_ratio = (threshold_dbfs - DB_MIN) / (DB_MAX - DB_MIN)
        t_ratio = max(0.0, min(1.0, t_ratio))
        tx = t_ratio * w
        self._canvas.coords(self._meter_threshold_id, tx, 0, tx, h)

        peak_ratio = (self._peak_db - DB_MIN) / (DB_MAX - DB_MIN)
        peak_ratio = max(0.0, min(1.0, peak_ratio))
        px = peak_ratio * w
        self._canvas.coords(self._meter_peak_id, max(0, px - 2), 0, px + 2, h)

    def _reset_meter(self) -> None:
        if not DIARIZATION_AVAILABLE:
            w, h = 460, 32
            self._canvas.coords(self._meter_fill_id, 0, 0, 0, h)
            self._canvas.itemconfig(self._meter_fill_id, fill=GREEN)
            self._canvas.coords(self._meter_peak_id, 0, 0, 0, h)

    # ------------------------------------------------------------------
    # Speaker meter updates
    # ------------------------------------------------------------------

    def _refresh_speaker_meters(
        self,
        speaker_dbfs: dict[int, float],
        active_id: int,
        threshold_dbfs: float,
    ) -> None:
        """Update each speaker row. Reveal rows for newly discovered speakers."""
        num_known = len(speaker_dbfs)
        if num_known > self._known_speaker_count:
            # Reveal newly detected speakers
            for i in range(self._known_speaker_count, min(num_known, MAX_SPEAKERS)):
                self._speaker_meters[i].row_frame.pack(fill="x")
            self._known_speaker_count = num_known
            # Update focus dropdown
            self._update_focus_options(num_known)

        w, h = 460, SPEAKER_METER_H
        threshold_dbfs_clamped = max(DB_MIN, min(DB_MAX, threshold_dbfs))
        t_ratio = (threshold_dbfs_clamped - DB_MIN) / (DB_MAX - DB_MIN)
        tx = t_ratio * w

        for spk_id, meter in enumerate(self._speaker_meters):
            if spk_id >= self._known_speaker_count:
                break

            is_active = (spk_id == active_id)
            base_color = SPEAKER_COLORS[spk_id]
            fill_color = base_color if is_active else dim_color(base_color)
            label_text = f"Spk {spk_id + 1} {'●' if is_active else '○'}"
            label_color = base_color if is_active else dim_color(base_color)

            meter.label.configure(text=label_text, text_color=label_color)

            db = speaker_dbfs.get(spk_id, DB_MIN)

            # EMA smooth per-speaker
            alpha = self._smoothing_var.get()
            meter.smoothed_db = alpha * db + (1.0 - alpha) * meter.smoothed_db

            # Peak hold
            if meter.smoothed_db > meter.peak_db:
                meter.peak_db = meter.smoothed_db
            else:
                meter.peak_db = max(meter.smoothed_db, meter.peak_db - 0.3)

            ratio = (meter.smoothed_db - DB_MIN) / (DB_MAX - DB_MIN)
            ratio = max(0.0, min(1.0, ratio))
            fill_w = ratio * w

            meter.canvas.coords(meter.fill_id, 0, 0, fill_w, h)
            meter.canvas.itemconfig(meter.fill_id, fill=fill_color)
            meter.canvas.coords(meter.threshold_id, tx, 0, tx, h)

            peak_ratio = (meter.peak_db - DB_MIN) / (DB_MAX - DB_MIN)
            peak_ratio = max(0.0, min(1.0, peak_ratio))
            px = peak_ratio * w
            meter.canvas.coords(meter.peak_id, max(0, px - 2), 0, px + 2, h)

    def _reset_speaker_meters(self) -> None:
        """Hide all speaker rows and reset state."""
        for meter in self._speaker_meters:
            meter.row_frame.pack_forget()
            meter.peak_db = DB_MIN
            meter.smoothed_db = DB_MIN
        self._known_speaker_count = 0
        self._update_focus_options(0)

    def _update_focus_options(self, num_speakers: int) -> None:
        options = ["All Speakers"] + [f"Speaker {i + 1}" for i in range(num_speakers)]
        self._focus_combo.configure(values=options)
        # Reset to All Speakers if current selection is out of range
        current = self._focus_var.get()
        if current not in options:
            self._focus_var.set("All Speakers")

    def _get_focused_speaker_id(self) -> int | None:
        """Parse focus dropdown → speaker index (0-based) or None for All."""
        val = self._focus_var.get()
        if val == "All Speakers":
            return None
        try:
            n = int(val.split()[-1])
            return n - 1
        except (ValueError, IndexError):
            return None

    # ------------------------------------------------------------------
    # Device management
    # ------------------------------------------------------------------

    def _populate_devices(self) -> None:
        try:
            devices = sd.query_devices()
        except Exception as exc:
            self._set_status(f"Error querying devices: {exc}", error=True)
            self._device_combo.configure(state="disabled")
            self._toggle_btn.configure(state="disabled")
            return

        input_devices = [
            (i, d["name"])
            for i, d in enumerate(devices)
            if d["max_input_channels"] > 0
        ]

        if not input_devices:
            self._set_status("No input devices found.", error=True)
            self._device_combo.configure(state="disabled")
            self._toggle_btn.configure(state="disabled")
            return

        names = [f"{i}: {name}" for i, name in input_devices]
        self._device_index_map = {name: idx for (idx, _), name in zip(input_devices, names)}

        self._device_combo.configure(values=names)
        self._device_var.set(names[0])

    # ------------------------------------------------------------------
    # Slider callbacks
    # ------------------------------------------------------------------

    def _on_threshold_change(self, value: float) -> None:
        pass

    def _on_smoothing_change(self, value: float) -> None:
        pass

    def _on_cooldown_change(self, value: float) -> None:
        self._alert_mgr.cooldown_secs = self._cooldown_var.get()

    # ------------------------------------------------------------------
    # Monitoring control
    # ------------------------------------------------------------------

    def _toggle_monitoring(self) -> None:
        if self._monitoring:
            self._stop_monitoring()
        else:
            self._start_monitoring()

    def _start_monitoring(self) -> None:
        device_name = self._device_var.get()
        if not device_name:
            self._set_status("Please select a device.", error=True)
            return

        device_index = self._device_index_map.get(device_name)
        if device_index is None:
            self._set_status("Unknown device.", error=True)
            return

        # Drain old queue
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

        self._engine = AudioEngine(device_index, self._audio_queue)
        try:
            self._engine.start()
        except sd.PortAudioError as exc:
            self._engine = None
            msg = str(exc)
            if "Permission" in msg or "denied" in msg.lower():
                self._set_status(
                    "Mic permission denied — check System Settings → Privacy → Microphone.",
                    error=True,
                )
            else:
                try:
                    self._engine = AudioEngine(device_index, self._audio_queue)
                    self._engine._stream = sd.InputStream(
                        device=device_index,
                        channels=CHANNELS,
                        samplerate=44100,
                        blocksize=BLOCK_SIZE,
                        dtype="float32",
                        callback=self._engine._callback,
                    )
                    self._engine._stream.start()
                except Exception as exc2:
                    self._engine = None
                    self._set_status(f"Failed to open stream: {exc2}", error=True)
                    return
            if self._engine is None:
                return

        if self._speaker_tracker is not None:
            self._speaker_tracker.start()

        self._monitoring = True
        self._smoothed_db = DB_MIN
        self._peak_db = DB_MIN
        self._toggle_btn.configure(text="Stop Monitoring", fg_color="#b71c1c")
        self._device_combo.configure(state="disabled")
        self._set_status("Monitoring… speak into the mic.")
        self._poll_queue()

    def _stop_monitoring(self) -> None:
        self._monitoring = False
        if self._poll_job is not None:
            self.after_cancel(self._poll_job)
            self._poll_job = None
        if self._engine is not None:
            self._engine.stop()
            self._engine = None
        if self._speaker_tracker is not None:
            self._speaker_tracker.stop()
            self._speaker_tracker.reset()
            # Re-create tracker for next session
            self._speaker_tracker = SpeakerTracker()
        self._toggle_btn.configure(text="Start Monitoring", fg_color=["#3B8ED0", "#1F6AA5"])
        self._device_combo.configure(state="readonly")
        self._db_label.configure(text="-- dB")
        self._warning_label.configure(text="")
        self._reset_meter()
        if DIARIZATION_AVAILABLE:
            self._reset_speaker_meters()
            self._spk_readout_label.configure(text="")
        self._set_status("Stopped.")

    def _reset_speakers(self) -> None:
        """Reset speaker learning without stopping monitoring."""
        if self._speaker_tracker is not None:
            self._speaker_tracker.reset()
        self._reset_speaker_meters()

    # ------------------------------------------------------------------
    # Poll loop
    # ------------------------------------------------------------------

    def _poll_queue(self) -> None:
        if not self._monitoring:
            return

        # 1. Drain entire queue, keep only the latest frame
        latest_frame: AudioFrame | None = None
        while True:
            try:
                val = self._audio_queue.get_nowait()
                latest_frame = val
            except queue.Empty:
                break

        if latest_frame is not None:
            # 2. Error sentinel
            if latest_frame.error:
                self._stop_monitoring()
                self._set_status("Audio device error — stream stopped.", error=True)
                return

            latest_db = latest_frame.dbfs
            alpha = self._smoothing_var.get()
            self._smoothed_db = alpha * latest_db + (1.0 - alpha) * self._smoothed_db

            # Peak hold
            if self._smoothed_db > self._peak_db:
                self._peak_db = self._smoothed_db
            else:
                self._peak_db = max(self._smoothed_db, self._peak_db - 0.3)

            threshold_dbfs = display_to_dbfs(self._threshold_var.get())

            if DIARIZATION_AVAILABLE and self._speaker_tracker is not None:
                # 3a. Feed to speaker tracker
                self._speaker_tracker.feed(latest_frame)
                speaker_dbfs, active_id, available = self._speaker_tracker.get_result()

                if available and speaker_dbfs:
                    self._refresh_speaker_meters(speaker_dbfs, active_id, threshold_dbfs)

                    # dB readout: use active speaker's smoothed dB from meter
                    active_meter = self._speaker_meters[active_id] if active_id < MAX_SPEAKERS else None
                    if active_meter is not None:
                        display_db = dbfs_to_display(active_meter.smoothed_db)
                    else:
                        display_db = dbfs_to_display(self._smoothed_db)

                    spk_color = SPEAKER_COLORS[active_id % MAX_SPEAKERS]
                    self._spk_readout_label.configure(
                        text=f"Spk {active_id + 1}", text_color=spk_color
                    )
                    self._db_label.configure(text=f"{display_db:.1f} dB")

                    # Alert check with speaker focus
                    focused_id = self._get_focused_speaker_id()
                    active_smoothed = active_meter.smoothed_db if active_meter else self._smoothed_db
                    if active_smoothed >= threshold_dbfs:
                        spk_label = f"Speaker {active_id + 1}"
                        if self._alert_mgr.should_alert(active_id, focused_id):
                            self._alert_mgr.trigger(
                                self._show_warning_flash,
                                speaker_label=spk_label,
                            )

                    # Status bar speaker count
                    n = self._known_speaker_count
                    plural = "s" if n != 1 else ""
                    self._set_status(f"Monitoring… {n} speaker{plural} identified.")
                else:
                    # Tracker not yet warmed up — show aggregate dB
                    display_db = dbfs_to_display(self._smoothed_db)
                    self._db_label.configure(text=f"{display_db:.1f} dB")
                    self._set_status("Monitoring… speak into the mic.")
            else:
                # 3b. Fallback single-meter path
                display_db = dbfs_to_display(self._smoothed_db)
                self._db_label.configure(text=f"{display_db:.1f} dB")
                self._update_meter(self._smoothed_db, threshold_dbfs)

                if self._smoothed_db >= threshold_dbfs:
                    if self._alert_mgr.should_alert():
                        self._alert_mgr.trigger(self._show_warning_flash)

        # 4. Reschedule
        self._poll_job = self.after(POLL_INTERVAL_MS, self._poll_queue)

    # ------------------------------------------------------------------
    # Visual flash
    # ------------------------------------------------------------------

    def _show_warning_flash(self) -> None:
        self._warning_label.configure(text="WARNING: YELLING DETECTED!")
        self._flash_count = 0
        self._flash_step()

    def _flash_step(self) -> None:
        colors = ["#4a0000", BG_DARK]
        if self._flash_count < 6:
            color = colors[self._flash_count % 2]
            self.configure(fg_color=color)
            self._flash_count += 1
            self.after(120, self._flash_step)
        else:
            self.configure(fg_color=BG_DARK)
            self.after(2000, self._clear_warning)

    def _clear_warning(self) -> None:
        if not self._monitoring:
            return
        self._warning_label.configure(text="")

    # ------------------------------------------------------------------
    # Status helpers
    # ------------------------------------------------------------------

    def _set_status(self, message: str, error: bool = False) -> None:
        color = "#ff6b6b" if error else "#888888"
        self._status_label.configure(text=f"Status: {message}", text_color=color)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_close(self) -> None:
        self._stop_monitoring()
        self.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    app = YellingDetectorApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()


if __name__ == "__main__":
    main()
