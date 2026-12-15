"""Small DearPyGui frontend for live EMG viewing and tagged recording."""

from collections.abc import Callable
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
        output_dir: Path | str = DEFAULT_OUTPUT_DIR,
        window_seconds: float = 2.0,
        channel_spacing: float = 250.0,
    ) -> None:
        self.recorder = recorder
        self.output_dir = Path(output_dir)
        self.window_seconds = window_seconds
        self.window_samples = max(1, int(round(recorder.sample_rate * window_seconds)))
        self.channel_spacing = channel_spacing

        self._x_vals: list[float] = np.linspace(
            -self.window_seconds, 0.0, self.window_samples
        ).tolist()
        self._active_tag_theme: int | str = 0
        self._recording_started_at: float | None = None
        self._current_filepath: Path | None = None
        self._status_msg = "IDLE"

    @staticmethod
    def _make_button_theme(rgb: tuple[int, int, int]) -> int | str:
        theme_id = dpg.add_theme()
        component_id = dpg.add_theme_component(dpg.mvButton, parent=theme_id)
        r, g, b = rgb
        hovered = (min(255, r + 20), min(255, g + 20), min(255, b + 20))
        active = (max(0, r - 20), max(0, g - 20), max(0, b - 20))
        dpg.add_theme_color(dpg.mvThemeCol_Button, rgb, parent=component_id)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, hovered, parent=component_id)
        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, active, parent=component_id)
        return theme_id

    @staticmethod
    def _tag_btn_id(rec_type: RecordingType) -> str:
        return f"tag_btn_{rec_type.name}"

    def _make_tag_callback(self, rec_type: RecordingType) -> Callable[[], None]:
        def _callback() -> None:
            self._on_tag_select(rec_type)

        return _callback

    def _build_ui(self) -> None:
        self._active_tag_theme = self._make_button_theme((38, 138, 78))

        main_window = dpg.add_window(tag="main_window", label="EMG Recorder")

        controls_group = dpg.add_group(horizontal=True, parent=main_window)
        dpg.add_input_text(
            tag="prefix_input",
            label="File Prefix",
            default_value="recording",
            width=140,
            parent=controls_group,
        )
        dpg.add_button(
            tag="start_btn",
            label="Start Recording",
            callback=self._on_start,
            parent=controls_group,
        )
        dpg.add_button(
            tag="stop_btn",
            label="Stop Recording",
            callback=self._on_stop,
            enabled=False,
            parent=controls_group,
        )
        dpg.add_text(self._status_msg, tag="status_text", parent=controls_group)

        dpg.add_spacer(height=6, parent=main_window)

        tags_group = dpg.add_group(horizontal=True, parent=main_window)
        dpg.add_text("Tag:", parent=tags_group)
        for rec_type in RecordingType:
            dpg.add_button(
                tag=self._tag_btn_id(rec_type),
                label=rec_type.name,
                width=130,
                height=34,
                callback=self._make_tag_callback(rec_type),
                parent=tags_group,
            )

        dpg.add_spacer(height=6, parent=main_window)

        n_channels = self.recorder.n_channels
        spacing = self.channel_spacing
        plot_id = dpg.add_plot(
            label=f"Live {n_channels}-Channel EMG",
            height=-1,
            width=-1,
            parent=main_window,
        )
        x_axis = dpg.add_plot_axis(
            dpg.mvXAxis, label="Time (s)", tag="x_axis", parent=plot_id
        )
        dpg.set_axis_limits(x_axis, -self.window_seconds, 0.0)

        y_axis = dpg.add_plot_axis(
            dpg.mvYAxis, label="Channels", tag="y_axis", parent=plot_id
        )
        dpg.set_axis_limits(y_axis, -spacing * 0.6, (n_channels - 0.4) * spacing)
        dpg.set_axis_ticks(
            y_axis,
            tuple((f"Ch {ch}", ch * spacing) for ch in range(n_channels)),
        )
        for ch in range(n_channels):
            dpg.add_line_series(
                self._x_vals,
                [ch * spacing] * self.window_samples,
                label=f"Ch {ch}",
                tag=f"ch_{ch}",
                parent=y_axis,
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
        raw_val = dpg.get_value("prefix_input")
        raw_prefix = raw_val.strip() if isinstance(raw_val, str) else ""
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
        self.recorder.start_recording(filepath)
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

    def _on_tag_select(self, rec_type: RecordingType) -> None:
        self.recorder.change_activity(rec_type)
        self._refresh_tag_highlights()

    def _update_frame(self) -> None:
        if self.recorder.is_recording:
            self.recorder.poll()

        live = self.recorder.get_live_data(self.window_samples)
        n_channels = self.recorder.n_channels
        rows = min(live.shape[0], self.window_samples)
        cols = min(live.shape[1], n_channels)
        if rows != self.window_samples or cols != n_channels:
            padded = np.zeros((self.window_samples, n_channels), dtype=np.float64)
            if rows > 0 and cols > 0:
                padded[-rows:, :cols] = live[-rows:, :cols]
            live = padded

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
