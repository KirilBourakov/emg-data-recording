"""Recording session state, hardware polling, and JSON persistence."""

from dataclasses import dataclass
from pathlib import Path
import threading
import time

import numpy as np
import numpy.typing as npt
from pydantic import TypeAdapter

from emg_data_record.data_handler.online import CompatibleOnlineDataHandler
from emg_data_record.data_handler.recording import (
    RecordingFileContents,
    RecordingFileRegions,
)

from .config import (
    N_CHANNELS,
    POLL_INTERVAL_SEC,
    RECENT_LOG_COUNT,
    SAMPLING_RATE,
    WINDOW_SAMPLES,
)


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

    def __init__(
        self,
        sampling_rate: float = SAMPLING_RATE,
        n_channels: int = N_CHANNELS,
        window_samples: int = WINDOW_SAMPLES,
        recent_log_count: int = RECENT_LOG_COUNT,
    ) -> None:
        self.sampling_rate = sampling_rate
        self.n_channels = n_channels
        self.window_samples = window_samples
        self.recent_log_count = recent_log_count

        self._lock = threading.Lock()
        self._recording = False
        self._start_time = 0.0

        self._emg_chunks: list[npt.NDArray[np.float64]] = []
        self._timestamps: list[float] = []
        self._regions: list[RecordingFileRegions] = []
        self._active: dict[str, _ActiveSpan | None] = {"adl": None, "gesture": None}
        self._live_ring = np.zeros((window_samples, n_channels), dtype=np.float64)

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

    def stop(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[RecordingFileRegions]]:
        """Close any open regions, stop recording, and return captured arrays."""
        with self._lock:
            if not self._recording:
                return (
                    np.empty((0, self.n_channels), dtype=np.float64),
                    np.empty(0, dtype=np.float64),
                    [],
                )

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

    def append_samples(
        self,
        samples: npt.NDArray[np.floating],
        t_prev: float,
        t_now: float,
    ) -> None:
        """Update the live preview ring and append samples if currently recording."""
        if len(samples) == 0:
            return
        with self._lock:
            k = min(len(samples), self.window_samples)
            self._live_ring = np.roll(self._live_ring, -k, axis=0)
            self._live_ring[-k:] = samples[-k:]

            if self._recording:
                t0 = max(0.0, t_prev - self._start_time)
                t1 = max(t0, t_now - self._start_time)
                self._emg_chunks.append(np.asarray(samples, dtype=np.float64))
                self._timestamps.extend(
                    np.linspace(t0, t1, len(samples), endpoint=True).tolist()
                )

    def snapshot(self) -> SessionSnapshot:
        """Return a consistent snapshot of the session for UI updates."""
        with self._lock:
            active_adl = self._active["adl"]
            active_gest = self._active["gesture"]
            recent = (
                list(self._regions[-self.recent_log_count :])
                if self.recent_log_count > 0
                else []
            )
            return SessionSnapshot(
                recording=self._recording,
                elapsed=self._elapsed_unlocked() if self._recording else 0.0,
                sample_count=len(self._timestamps),
                active_adl=active_adl.label if active_adl else None,
                active_gesture=active_gest.label if active_gest else None,
                recent_regions=recent,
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

    def __init__(
        self,
        handler: CompatibleOnlineDataHandler,
        session: RecorderSession,
        poll_interval_sec: float = POLL_INTERVAL_SEC,
    ) -> None:
        self._handler = handler
        self._session = session
        self._poll_interval_sec = poll_interval_sec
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
            time.sleep(self._poll_interval_sec)
