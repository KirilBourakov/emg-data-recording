# EMG Data Record (`emg_data_record`)

Utilities, data handlers, and recording scripts for building an EMG dataset.

## Setup & Installation

Install the bundled local `libemg` package and `emg_data_record` in editable mode:

```bash
pip install -e ./libemg
pip install -e .
```

## Recording EMG Data

- `python scripts/record.py`: Stream live EMG from a Myo armband, mark active regions (`r`), and save to JSON (`q`).
- `libemg.gui.GUI`: DearPyGui Screen-Guided Training (SGT) data collection panel (`libemg/_gui/_data_collection_panel.py`).
