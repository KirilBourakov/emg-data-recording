"""Experimenter-tagged live EMG recording GUI using DearPyGui.

Edit ADLS and GESTURES below to customize the buttons shown in the UI.
"""

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Callable, Sequence

import dearpygui.dearpygui as dpg
import numpy as np
import numpy.typing as npt
from pydantic import TypeAdapter

from libemg.streamers import myo_streamer
from emg_data_record.data_handler.online import CompatibleOnlineDataHandler
from emg_data_record.data_handler.recording import (
    RecordingFileContents,
    RecordingFileRegions,
)

# ---------------------------------------------------------------------------
# Configuration — edit these lists to add/remove ADL or gesture buttons
# ---------------------------------------------------------------------------
ADLS: list[str] = ["rest", "typing", "phone", "walking", "writing", "other"]
GESTURES: list[str] = ["pinch", "fist", "open", "waveIn", "waveOut"]

SAMPLING_RATE: float = 200.0
N_CHANNELS: int = 8
WINDOW_SECONDS: float = 2.0
WINDOW_SAMPLES: int = int(SAMPLING_RATE * WINDOW_SECONDS)
CHANNEL_SPACING: float = 250.0
POLL_INTERVAL_SEC: float = 0.005
RECENT_LOG_COUNT: int = 8
OUTPUT_DIR: Path = Path(__file__).resolve().parent.parent / "recordings"


@dataclass
class _ActiveSpan:
    """In-progress ADL or gesture interval awaiting its end timestamp."""

    kind: str
    label: str
    start: float


@dataclass(frozen=True)
class SessionSnapshot:
    """Thread-safe snapshot of session state for UI rendering."""

    recording: bool
    elapsed: float
    sample_count: int
    active_adl: str | None
    active_gesture: str | None
    recent_regions: list[RecordingFileRegions]
    live_ring: npt.NDArray[np.float64]


class RecorderSession:
    """Thread-safe buffer and region tagger for an EMG recording session."""

    def __init__(self, sampling_rate: float = SAMPLING_RATE, n_channels: int = N_CHANNELS) -> None:
        self.sampling_rate = sampling_rate
        self.n_channels = n_channels
        self._lock = threading.Lock()
        self._recording = False
        self._start_time = 0.0

        self._emg_chunks: list[npt.NDArray[np.float64]] = []
        self._timestamps: list[float] = []
        self._regions: list[RecordingFileRegions] = []
        self._active: dict[str, _ActiveSpan | None] = {"adl": None, "gesture": None}
        self._live_ring = np.zeros((WINDOW_SAMPLES, n_channels), dtype=np.float64)

    def _elapsed_unlocked(self) -> float:
        return max(0.0, time.time() - self._start_time)

    def _close_span_unlocked(self, kind: str, end_time: float) -> _ActiveSpan | None:
        span = self._active[kind]
        if span is not None:
            self._regions.append(
                RecordingFileRegions(
                    start=span.start,
                    end=end_time,
                    kind=span.kind,
                    label=span.label,
                )
            )
            self._active[kind] = None
        return span

    def start(self, default_adl: str | None = None) -> None:
        """Reset buffers and begin a new recording."""
        with self._lock:
            self._emg_chunks.clear()
            self._timestamps.clear()
            self._regions.clear()
            self._start_time = time.time()
            self._active["gesture"] = None
            self._active["adl"] = (
                _ActiveSpan(kind="adl", label=default_adl, start=0.0)
                if default_adl is not None
                else None
            )
            self._recording = True

    def stop(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[RecordingFileRegions]]:
        """Close any open regions, stop recording, and return captured arrays."""
        with self._lock:
            if not self._recording:
                return np.empty((0, self.n_channels), dtype=np.float64), np.empty(0, dtype=np.float64), []

            end_time = self._elapsed_unlocked()
            self._close_span_unlocked("gesture", end_time)
            self._close_span_unlocked("adl", end_time)
            self._recording = False

            emg = (
                np.vstack(self._emg_chunks).astype(np.float64)
                if self._emg_chunks
                else np.empty((0, self.n_channels), dtype=np.float64)
            )
            timestamps = np.asarray(self._timestamps, dtype=np.float64)
            return emg, timestamps, list(self._regions)

    def set_adl(self, label: str) -> None:
        """Close the previous ADL interval and start a new one."""
        with self._lock:
            if not self._recording:
                return
            now = self._elapsed_unlocked()
            self._close_span_unlocked("adl", now)
            self._active["adl"] = _ActiveSpan(kind="adl", label=label, start=now)

    def toggle_gesture(self, label: str) -> None:
        """Start a gesture interval, or close it if the same gesture is already active."""
        with self._lock:
            if not self._recording:
                return
            now = self._elapsed_unlocked()
            previous = self._close_span_unlocked("gesture", now)
            if previous is not None and previous.label == label:
                return
            self._active["gesture"] = _ActiveSpan(kind="gesture", label=label, start=now)

    def undo_last_gesture(self) -> None:
        """Cancel the active gesture, or remove the most recently saved gesture."""
        with self._lock:
            if self._active["gesture"] is not None:
                self._active["gesture"] = None
                return
            for idx in range(len(self._regions) - 1, -1, -1):
                if self._regions[idx].kind == "gesture":
                    self._regions.pop(idx)
                    return

    def append_samples(self, samples: npt.NDArray[np.floating], t_prev: float, t_now: float) -> None:
        """Update the live preview ring and append samples if currently recording."""
        if len(samples) == 0:
            return
        with self._lock:
            k = min(len(samples), WINDOW_SAMPLES)
            self._live_ring = np.roll(self._live_ring, -k, axis=0)
            self._live_ring[-k:] = samples[-k:]

            if self._recording:
                t0 = max(0.0, t_prev - self._start_time)
                t1 = max(t0, t_now - self._start_time)
                self._emg_chunks.append(np.asarray(samples, dtype=np.float64))
                self._timestamps.extend(np.linspace(t0, t1, len(samples), endpoint=True).tolist())

    def snapshot(self) -> SessionSnapshot:
        """Return a consistent snapshot of the session for UI updates."""
        with self._lock:
            active_adl = self._active["adl"]
            active_gest = self._active["gesture"]
            return SessionSnapshot(
                recording=self._recording,
                elapsed=self._elapsed_unlocked() if self._recording else 0.0,
                sample_count=len(self._timestamps),
                active_adl=active_adl.label if active_adl else None,
                active_gesture=active_gest.label if active_gest else None,
                recent_regions=list(self._regions[-RECENT_LOG_COUNT:]),
                live_ring=self._live_ring.copy(),
            )


def save_recording(
    output_dir: Path,
    subject_id: str,
    notes: str,
    sampling_rate: float,
    emg: npt.NDArray[np.float64],
    timestamps: npt.NDArray[np.float64],
    regions: list[RecordingFileRegions],
) -> Path:
    """Serialize captured EMG data and labeled regions to a JSON file."""
    clean_subject = subject_id.strip() or "S01"
    subject_dir = output_dir / clean_subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    timestamp_tag = time.strftime("%Y%m%d_%H%M%S")
    out_path = subject_dir / f"{clean_subject}_{timestamp_tag}.json"
    contents = RecordingFileContents(
        emg=emg,
        timestamps=timestamps,
        regions=regions,
        subject_id=clean_subject,
        sampling_rate=sampling_rate,
        notes=notes.strip(),
    )
    out_path.write_text(
        TypeAdapter(RecordingFileContents).dump_json(contents, indent=2).decode(),
        encoding="utf-8",
    )
    return out_path


class EmgPoller:
    """Background thread draining CompatibleOnlineDataHandler into RecorderSession."""

    def __init__(self, handler: CompatibleOnlineDataHandler, session: RecorderSession) -> None:
        self._handler = handler
        self._session = session
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=1.5)

    def _run(self) -> None:
        last_count = 0
        prev_t = time.time()

        while not self._stop_event.is_set():
            dh_out = self._handler.get_data(N=0, filter=False)
            new_count = dh_out.count
            num_new = new_count - last_count
            now = time.time()

            if num_new > 0:
                samples = dh_out.emg[:num_new, :][::-1]
                last_count = new_count
                self._session.append_samples(samples, prev_t, now)

            prev_t = now
            time.sleep(POLL_INTERVAL_SEC)


class RecorderApp:
    """DearPyGui console for live EMG preview and button-based ADL/gesture tagging."""

    def __init__(
        self,
        session: RecorderSession,
        adls: Sequence[str] = ADLS,
        gestures: Sequence[str] = GESTURES,
        output_dir: Path = OUTPUT_DIR,
    ) -> None:
        self.session = session
        self.adls = list(adls)
        self.gestures = list(gestures)
        self.output_dir = output_dir

        self._x_vals = np.linspace(-WINDOW_SECONDS, 0.0, WINDOW_SAMPLES).tolist()
        self._active_adl_theme: int | str = 0
        self._active_gesture_theme: int | str = 0
        self._last_saved_msg = "IDLE"

    def _build_themes(self) -> None:
        self._active_adl_theme = self._make_button_theme((38, 138, 78))
        self._active_gesture_theme = self._make_button_theme((200, 90, 40))

    @staticmethod
    def _make_button_theme(rgb: tuple[int, int, int]) -> int | str:
        with dpg.theme() as theme_id:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, rgb)
                dpg.add_theme_color(
                    dpg.mvThemeCol_ButtonHovered,
                    tuple(min(255, c + 20) for c in rgb),
                )
        return theme_id

    def _build_tag_row(
        self,
        title: str,
        labels: Sequence[str],
        tag_prefix: str,
        callback: Callable[..., None],
        extra_button: tuple[str, Callable[[], None]] | None = None,
    ) -> None:
        dpg.add_text(title)
        with dpg.group(horizontal=True):
            for label in labels:
                dpg.add_button(
                    tag=f"{tag_prefix}_{label}",
                    label=label,
                    width=100,
                    height=38,
                    enabled=False,
                    callback=callback,
                    user_data=label,
                )
            if extra_button is not None:
                extra_label, extra_cb = extra_button
                dpg.add_button(
                    tag=f"{tag_prefix}_extra",
                    label=extra_label,
                    width=150,
                    height=38,
                    enabled=False,
                    callback=lambda: extra_cb(),
                )

    def _build_ui(self) -> None:
        self._build_themes()

        with dpg.window(tag="main_window", label="EMG Recorder"):
            with dpg.group(horizontal=True):
                dpg.add_input_text(tag="subject_input", label="Subject", default_value="S01", width=90)
                dpg.add_input_text(tag="notes_input", label="Notes", width=220)
                dpg.add_button(tag="start_btn", label="Start Recording", callback=self._on_start)
                dpg.add_button(tag="stop_btn", label="Stop & Save", callback=self._on_stop, enabled=False)
                dpg.add_text(self._last_saved_msg, tag="status_text")

            with dpg.plot(label="Live 8-Channel EMG", height=360, width=-1):
                dpg.add_plot_axis(dpg.mvXAxis, label="Time (s)", tag="x_axis")
                dpg.set_axis_limits("x_axis", -WINDOW_SECONDS, 0.0)
                with dpg.plot_axis(dpg.mvYAxis, label="Channels", tag="y_axis"):
                    dpg.set_axis_limits("y_axis", -CHANNEL_SPACING * 0.6, (N_CHANNELS - 0.4) * CHANNEL_SPACING)
                    for ch in range(N_CHANNELS):
                        dpg.add_line_series(
                            self._x_vals,
                            [ch * CHANNEL_SPACING] * WINDOW_SAMPLES,
                            label=f"Ch {ch}",
                            tag=f"ch_{ch}",
                        )

            dpg.add_separator()
            self._build_tag_row(
                "ADL Activity (click to switch):",
                self.adls,
                tag_prefix="adl_btn",
                callback=self._on_adl_click,
            )
            dpg.add_spacer(height=6)
            self._build_tag_row(
                "Gesture (click to start / click again to stop):",
                self.gestures,
                tag_prefix="gest_btn",
                callback=self._on_gesture_click,
                extra_button=("Undo Last Gesture", self._on_undo_gesture),
            )
            dpg.add_separator()
            dpg.add_text("Recent Regions:")
            dpg.add_text("No regions tagged yet.", tag="regions_log_text")

    def _set_controls_enabled(self, recording: bool) -> None:
        dpg.configure_item("start_btn", enabled=not recording)
        dpg.configure_item("stop_btn", enabled=recording)
        for label in self.adls:
            dpg.configure_item(f"adl_btn_{label}", enabled=recording)
        for label in self.gestures:
            dpg.configure_item(f"gest_btn_{label}", enabled=recording)
        if dpg.does_item_exist("gest_btn_extra"):
            dpg.configure_item("gest_btn_extra", enabled=recording)

    def _refresh_highlights(self, snap: SessionSnapshot) -> None:
        for label in self.adls:
            theme = self._active_adl_theme if label == snap.active_adl else 0
            dpg.bind_item_theme(f"adl_btn_{label}", theme)
        for label in self.gestures:
            theme = self._active_gesture_theme if label == snap.active_gesture else 0
            dpg.bind_item_theme(f"gest_btn_{label}", theme)

    def _on_start(self) -> None:
        default_adl = "rest" if "rest" in self.adls else (self.adls[0] if self.adls else None)
        self.session.start(default_adl=default_adl)
        self._set_controls_enabled(recording=True)

    def _on_stop(self) -> None:
        emg, timestamps, regions = self.session.stop()
        self._set_controls_enabled(recording=False)

        out_path = save_recording(
            output_dir=self.output_dir,
            subject_id=dpg.get_value("subject_input"),
            notes=dpg.get_value("notes_input"),
            sampling_rate=self.session.sampling_rate,
            emg=emg,
            timestamps=timestamps,
            regions=regions,
        )
        self._last_saved_msg = f"Saved {out_path.name} ({len(emg)} samples, {len(regions)} regions)"
        dpg.set_value("status_text", self._last_saved_msg)

    def _on_adl_click(self, sender: int | str, app_data: object, label: str) -> None:
        self.session.set_adl(label)

    def _on_gesture_click(self, sender: int | str, app_data: object, label: str) -> None:
        self.session.toggle_gesture(label)

    def _on_undo_gesture(self) -> None:
        self.session.undo_last_gesture()

    def _update_frame(self) -> None:
        snap = self.session.snapshot()

        for ch in range(N_CHANNELS):
            y_vals = (snap.live_ring[:, ch] + ch * CHANNEL_SPACING).tolist()
            dpg.set_value(f"ch_{ch}", [self._x_vals, y_vals])

        self._refresh_highlights(snap)

        if snap.recording:
            hz = snap.sample_count / snap.elapsed if snap.elapsed > 0 else 0.0
            adl_str = snap.active_adl or "none"
            gest_str = snap.active_gesture or "none"
            dpg.set_value(
                "status_text",
                f"REC {snap.elapsed:.1f}s | {snap.sample_count} samples ({hz:.1f} Hz) | ADL: {adl_str} | Gesture: {gest_str}",
            )

        if snap.recent_regions:
            lines = [
                f"[{r.kind.upper():7s}] {r.label:10s} {r.start:6.2f}s -> {r.end:6.2f}s ({r.end - r.start:.2f}s)"
                for r in reversed(snap.recent_regions)
            ]
            dpg.set_value("regions_log_text", "\n".join(lines))

    def run(self) -> None:
        dpg.create_context()
        try:
            self._build_ui()
            dpg.create_viewport(title="EMG Data Record", width=1050, height=740)
            dpg.setup_dearpygui()
            dpg.set_primary_window("main_window", True)
            dpg.show_viewport()

            while dpg.is_dearpygui_running():
                self._update_frame()
                dpg.render_dearpygui_frame()
        finally:
            if self.session.snapshot().recording:
                self.session.stop()
            dpg.destroy_context()


def main() -> None:
    streamer, shared_memory = myo_streamer(emg=True, imu=False)
    handler = CompatibleOnlineDataHandler(shared_memory)
    session = RecorderSession(sampling_rate=SAMPLING_RATE, n_channels=N_CHANNELS)
    poller = EmgPoller(handler=handler, session=session)

    poller.start()
    try:
        RecorderApp(session=session).run()
    finally:
        poller.stop()
        streamer.stop()


if __name__ == "__main__":
    main()
