"""DearPyGui console for live EMG preview and button-based ADL/gesture tagging."""

from pathlib import Path
from typing import Callable, Sequence

import dearpygui.dearpygui as dpg
import numpy as np

from .config import ADLS, CHANNEL_SPACING, GESTURES, OUTPUT_DIR, WINDOW_SECONDS
from .recorder import RecorderSession, SessionSnapshot, save_recording


class RecorderApp:
    """DearPyGui console for live EMG preview and button-based ADL/gesture tagging."""

    def __init__(
        self,
        session: RecorderSession,
        adls: Sequence[str] = ADLS,
        gestures: Sequence[str] = GESTURES,
        output_dir: Path = OUTPUT_DIR,
        window_seconds: float = WINDOW_SECONDS,
        channel_spacing: float = CHANNEL_SPACING,
    ) -> None:
        self.session = session
        self.adls = list(adls)
        self.gestures = list(gestures)
        self.output_dir = output_dir
        self.window_seconds = window_seconds
        self.channel_spacing = channel_spacing

        self._x_vals = np.linspace(
            -self.window_seconds, 0.0, self.session.window_samples
        ).tolist()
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

    def _build_toolbar(self) -> None:
        with dpg.group(horizontal=True):
            dpg.add_input_text(
                tag="subject_input", label="Subject", default_value="S01", width=90
            )
            dpg.add_input_text(tag="notes_input", label="Notes", width=220)
            dpg.add_button(
                tag="start_btn", label="Start Recording", callback=self._on_start
            )
            dpg.add_button(
                tag="stop_btn",
                label="Stop & Save",
                callback=self._on_stop,
                enabled=False,
            )
            dpg.add_text(self._last_saved_msg, tag="status_text")

    def _build_plot(self) -> None:
        n_channels = self.session.n_channels
        window_samples = self.session.window_samples
        spacing = self.channel_spacing

        with dpg.plot(label=f"Live {n_channels}-Channel EMG", height=360, width=-1):
            dpg.add_plot_axis(dpg.mvXAxis, label="Time (s)", tag="x_axis")
            dpg.set_axis_limits("x_axis", -self.window_seconds, 0.0)
            with dpg.plot_axis(dpg.mvYAxis, label="Channels", tag="y_axis"):
                dpg.set_axis_limits(
                    "y_axis", -spacing * 0.6, (n_channels - 0.4) * spacing
                )
                for ch in range(n_channels):
                    dpg.add_line_series(
                        self._x_vals,
                        [ch * spacing] * window_samples,
                        label=f"Ch {ch}",
                        tag=f"ch_{ch}",
                    )

    def _build_tagging_controls(self) -> None:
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

    def _build_ui(self) -> None:
        self._build_themes()

        with dpg.window(tag="main_window", label="EMG Recorder"):
            self._build_toolbar()
            self._build_plot()
            dpg.add_separator()
            self._build_tagging_controls()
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
        default_adl = (
            "rest" if "rest" in self.adls else (self.adls[0] if self.adls else None)
        )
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
        self._last_saved_msg = (
            f"Saved {out_path.name} ({len(emg)} samples, {len(regions)} regions)"
        )
        dpg.set_value("status_text", self._last_saved_msg)

    def _on_adl_click(self, sender: int | str, app_data: object, label: str) -> None:
        self.session.set_adl(label)

    def _on_gesture_click(
        self, sender: int | str, app_data: object, label: str
    ) -> None:
        self.session.toggle_gesture(label)

    def _on_undo_gesture(self) -> None:
        self.session.undo_last_gesture()

    def _update_frame(self) -> None:
        snap = self.session.snapshot()

        for ch in range(self.session.n_channels):
            y_vals = (snap.live_ring[:, ch] + ch * self.channel_spacing).tolist()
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
        """Initialize DearPyGui and run the main event/render loop."""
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
