from dataclasses import replace

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, sosfiltfilt

from emg_data_record.data import EmgDataset
from emg_data_record.transform.base import AbstractTransform


class HighPassFilter(AbstractTransform):
    def __init__(self, fs: float = 200, cutoff: float = 20.0, order: int = 4):
        self.fs = fs
        self.cutoff = cutoff
        self.order = order
        self.sos = butter(order, cutoff, btype='highpass', fs=fs, output='sos')

    def fit(self, emg: EmgDataset) -> None:
        pass

    def __call__(self, emg: EmgDataset | npt.NDArray[np.floating]) -> EmgDataset | npt.NDArray[np.floating]:
        if isinstance(emg, np.ndarray):
            return sosfiltfilt(self.sos, emg, axis=0).astype(np.float32)

        elif isinstance(emg, EmgDataset):
            new_data = [sosfiltfilt(self.sos, d, axis=0).astype(np.float32) for d in emg.data]
            return replace(emg, data=new_data)

        raise TypeError(f"Unsupported type for HighPassFilter: {type(emg)}")
