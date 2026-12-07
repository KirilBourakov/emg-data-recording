"""Configuration constants for the live EMG recording console.

Edit ADLS and GESTURES below to customize the buttons shown in the UI.
"""

from pathlib import Path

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
