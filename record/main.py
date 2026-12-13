"""Entry point for running the EMG recording GUI."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "record"

from .gui import RecorderGUI
from .recorder import RecordData


def main() -> None:
    recorder = RecordData()
    try:
        RecorderGUI(recorder=recorder).run()
    finally:
        recorder.close()


if __name__ == "__main__":
    main()
