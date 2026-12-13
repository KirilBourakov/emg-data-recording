"""Small DearPyGui frontend for live EMG viewing and tagged recording."""

from datetime import datetime
from pathlib import Path
import time

import dearpygui.dearpygui as dpg
import numpy as np

from .recorder import RecordData
from .types import RecordingType

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "recordings"


class RecorderGUI:
    """DearPyGui frontend wrapping RecordData for live EMG preview and tagging."""

    def __init__(
        self,
        recorder: RecordData,
        output_dir: Path = DEFAULT_OUTPUT_DIR,
        window_seconds: float = 2.0,
        channel_spacing: float = 250.0,
    ) -> None:
        self.recorder = recorder
        self.output_dir = Path(output_dir)
        self.window_seconds = window_seconds
        self.window_samples = max(1, int(round(recorder.sample_rate * window_seconds)))
        self.channel_spacing = channel_spacing

        self._x_vals = np.linspace(
            -self.window_seconds, 0.0, self.window_samples
        ).tolist()
        self._active_tag_theme: int | str = 0
        self._recording_started_at: float | None = None
        self._current_filepath: Path | None = None
        self._status_msg = "IDLE"

    @staticmethod
    def _make_button_theme(rgb: tuple[int, int, int]) -> int | str:
        with dpg.theme() as theme_id:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, rgb)
                dpg.add_theme_color(
                    dpg.mvThemeCol_ButtonHovered,
                    tuple(min(255, c + 20) for c in rgb),
                )
                dpg.add_theme_color(
                    dpg.mvThemeCol_ButtonActive,
                    tuple(max(0, c - 20) for c in rgb),
                )
        return theme_id

    @staticmethod
    def _tag_btn_id(rec_type: RecordingType) -> str:
        return f"tag_btn_{rec_type.name}"

    def _build_ui(self) -> None:
        self._active_tag_theme = self._make_button_theme((38, 138, 78))

        with dpg.window(tag="main_window", label="EMG Recorder"):
            with dpg.group(horizontal=True):
                dpg.add_input_text(
                    tag="prefix_input",
                    label="File Prefix",
                    default_value="recording",
                    width=140,
                )
                dpg.add_button(
                    tag="start_btn",
                    label="Start Recording",
                    callback=self._on_start,
                )
                dpg.add_button(
                    tag="stop_btn",
                    label="Stop Recording",
                    callback=self._on_stop,
                    enabled=False,
                )
                dpg.add_text(self._status_msg, tag="status_text")

            dpg.add_spacer(height=6)

            with dpg.group(horizontal=True):
                dpg.add_text("Tag:")
                for rec_type in RecordingType:
                    dpg.add_button(
                        tag=self._tag_btn_id(rec_type),
                        label=rec_type.name,
                        width=130,
                        height=34,
                        callback=self._on_tag_click,
                        user_data=rec_type,
                    )

            dpg.add_spacer(height=6)

            n_channels = self.recorder.n_channels
            spacing = self.channel_spacing
            with dpg.plot(
                label=f"Live {n_channels}-Channel EMG",
                height=-1,
                width=-1,
            ):
                dpg.add_plot_axis(dpg.mvXAxis, label="Time (s)", tag="x_axis")
                dpg.set_axis_limits("x_axis", -self.window_seconds, 0.0)

                with dpg.plot_axis(dpg.mvYAxis, label="Channels", tag="y_axis"):
                    dpg.set_axis_limits(
                        "y_axis", -spacing * 0.6, (n_channels - 0.4) * spacing
                    )
                    dpg.set_axis_ticks(
                        "y_axis",
                        tuple((f"Ch {ch}", ch * spacing) for ch in range(n_channels)),
                    )
                    for ch in range(n_channels):
                        dpg.add_line_series(
                            self._x_vals,
                            [ch * spacing] * self.window_samples,
                            label=f"Ch {ch}",
                            tag=f"ch_{ch}",
                        )

        self._refresh_tag_highlights()

    def _refresh_tag_highlights(self) -> None:
        current = self.recorder.curr_type
        for rec_type in RecordingType:
            theme = self._active_tag_theme if rec_type == current else 0
            dpg.bind_item_theme(self._tag_btn_id(rec_type), theme)

    def _set_recording_controls(self, recording: bool) -> None:
        dpg.configure_item("start_btn", enabled=not recording)
        dpg.configure_item("stop_btn", enabled=recording)
        dpg.configure_item("prefix_input", enabled=not recording)

    def _next_filepath(self) -> Path:
        raw_prefix = str(dpg.get_value("prefix_input") or "").strip()
        prefix = "".join(
            c if c.isalnum() or c in ("-", "_") else "_" for c in raw_prefix
        ).strip("_")
        if not prefix:
            prefix = "recording"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / f"{prefix}_{timestamp}.h5"

    def _on_start(self) -> None:
        if self.recorder.is_recording:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        filepath = self._next_filepath()
        self.recorder.start_recording(str(filepath))
        self._current_filepath = filepath
        self._recording_started_at = time.monotonic()
        self._set_recording_controls(recording=True)

    def _on_stop(self) -> None:
        if not self.recorder.is_recording:
            return
        saved_path = self._current_filepath
        self.recorder.stop_recording()
        samples = self.recorder.recorded_samples
        self._recording_started_at = None
        self._current_filepath = None
        self._set_recording_controls(recording=False)

        name = saved_path.name if saved_path is not None else "recording.h5"
        self._status_msg = f"Saved {name} ({samples} samples)"
        dpg.set_value("status_text", self._status_msg)

    def _on_tag_click(
        self, sender: int | str, app_data: object, rec_type: RecordingType
    ) -> None:
        self.recorder.change_activity(rec_type)
        self._refresh_tag_highlights()

    def _update_frame(self) -> None:
        if self.recorder.is_recording:
            self.recorder.poll()

        live = self.recorder.get_live_data(self.window_samples)
        n_channels = self.recorder.n_channels
        if live.shape[0] < self.window_samples:
            padded = np.zeros((self.window_samples, n_channels), dtype=np.float64)
            padded[-live.shape[0] :, :] = live[:, :n_channels]
            live = padded
        elif live.shape[0] > self.window_samples:
            live = live[-self.window_samples :, :n_channels]

        for ch in range(n_channels):
            y_vals = (live[:, ch] + ch * self.channel_spacing).tolist()
            dpg.set_value(f"ch_{ch}", [self._x_vals, y_vals])

        self._refresh_tag_highlights()

        if self.recorder.is_recording and self._recording_started_at is not None:
            elapsed = time.monotonic() - self._recording_started_at
            samples = self.recorder.recorded_samples
            tag_name = self.recorder.curr_type.name
            dpg.set_value(
                "status_text",
                f"REC {elapsed:.1f}s | {samples} samples | Tag: {tag_name}",
            )

    def run(self) -> None:
        """Create the DearPyGui window and run the render/poll loop."""
        dpg.create_context()
        try:
            self._build_ui()
            dpg.create_viewport(title="EMG Data Recorder", width=1000, height=640)
            dpg.setup_dearpygui()
            dpg.set_primary_window("main_window", True)
            dpg.show_viewport()

            while dpg.is_dearpygui_running():
                self._update_frame()
                dpg.render_dearpygui_frame()
        finally:
            if self.recorder.is_recording:
                self.recorder.stop_recording()
            dpg.destroy_context()
