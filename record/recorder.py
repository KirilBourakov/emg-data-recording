from pathlib import Path
from typing import Protocol

import h5py
import numpy as np
import numpy.typing as npt

from emg_data_record.data_handler import CompatibleOnlineDataHandler
from libemg.streamers import myo_streamer
from .types import RecordingType


class RecordData:
    def __init__(
        self,
        sample_rate: float = 200.0,
        n_channels: int = 8,
        flush_interval: int = 1000,
    ):
        streamer, sm = myo_streamer()
        self.streamer = streamer
        self.odh = CompatibleOnlineDataHandler(sm)
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        self.flush_interval = flush_interval

        self.emg_data: list[npt.NDArray[np.float64]] = []
        self.types: list[npt.NDArray[np.int8]] = []
        self._buffered_samples = 0
        self._total_recorded_samples = 0

        self.curr_type = RecordingType.GENERAL_ADL
        self.last_count = 0

        self._file: h5py.File | None = None
        self._emg_ds: h5py.Dataset | None = None
        self._type_ds: h5py.Dataset | None = None

    def start_recording(self, filepath: str | Path) -> None:
        if self._file is not None:
            raise RuntimeError("Recording is already active.")

        self._file = h5py.File(filepath, "w")
        self._file.attrs["sample_rate"] = self.sample_rate
        self._emg_ds = self._file.create_dataset(
            "emg",
            shape=(0, self.n_channels),
            maxshape=(None, self.n_channels),
            dtype=np.float64,
            chunks=(self.flush_interval, self.n_channels),
        )
        self._type_ds = self._file.create_dataset(
            "types",
            shape=(0,),
            maxshape=(None,),
            dtype=np.int8,
            chunks=(self.flush_interval,),
        )

        self.emg_data.clear()
        self.types.clear()
        self._buffered_samples = 0
        self._total_recorded_samples = 0
        self.last_count = self.odh.get_data(N=0, filter=False).count

    def poll(self) -> None:
        if self._file is None:
            return

        dh_out = self.odh.get_data(N=0, filter=False)
        new_count = dh_out.count
        num_new = new_count - self.last_count

        if num_new > 0:
            new_samples = np.asarray(
                dh_out.emg[:num_new, :][::-1], dtype=np.float64
            ).copy()
            actual_num = len(new_samples)

            if actual_num < num_new:
                print(
                    f"Warning: dropped {num_new - actual_num} samples (buffer overflow)."
                )

            self.emg_data.append(new_samples)
            self.types.append(
                np.full(actual_num, self.curr_type.value, dtype=np.int8)
            )
            self._buffered_samples += actual_num
            self._total_recorded_samples += actual_num
            self.last_count = new_count

            if self._buffered_samples >= self.flush_interval:
                self.flush()

    def flush(self) -> None:
        if (
            self._file is None
            or self._emg_ds is None
            or self._type_ds is None
            or self._buffered_samples == 0
        ):
            return

        emg_chunk = np.concatenate(self.emg_data, axis=0)
        type_chunk = np.concatenate(self.types, axis=0)

        old_len = self._emg_ds.shape[0]
        new_len = old_len + len(emg_chunk)

        self._emg_ds.resize(new_len, axis=0)
        self._emg_ds[old_len:new_len] = emg_chunk

        self._type_ds.resize(new_len, axis=0)
        self._type_ds[old_len:new_len] = type_chunk

        self._file.flush()

        self.emg_data.clear()
        self.types.clear()
        self._buffered_samples = 0

    def stop_recording(self) -> None:
        if self._file is None:
            return

        try:
            self.poll()
            self.flush()
        finally:
            self._file.close()
            self._file = None
            self._emg_ds = None
            self._type_ds = None

    def change_activity(self, activity: RecordingType) -> None:
        self.poll()
        self.curr_type = activity

    @property
    def is_recording(self) -> bool:
        return self._file is not None

    @property
    def recorded_samples(self) -> int:
        return self._total_recorded_samples

    def get_live_data(self, n_samples: int) -> npt.NDArray[np.float64]:
        dh_out = self.odh.get_data(N=n_samples, filter=False)
        emg = np.asarray(dh_out.emg, dtype=np.float64)
        if emg.ndim != 2 or emg.shape[0] == 0:
            return np.zeros((n_samples, self.n_channels), dtype=np.float64)
        return emg[::-1]

    def close(self) -> None:
        try:
            self.stop_recording()
        finally:
            if self.streamer is not None:
                self.streamer.stop()
                self.streamer = None
