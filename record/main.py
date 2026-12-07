"""Experimenter-tagged live EMG recording GUI entry point."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "record"

from emg_data_record.data_handler.online import CompatibleOnlineDataHandler
from libemg.streamers import myo_streamer

from .config import N_CHANNELS, SAMPLING_RATE
from .gui import RecorderApp
from .recorder import EmgPoller, RecorderSession


def main() -> None:
    """Start the Myo streamer, background EMG poller, and DearPyGui console."""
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
