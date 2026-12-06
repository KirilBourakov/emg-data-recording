import numpy as np
from numpy import typing as npt

from emg_data_record.data import EmgDataset
from emg_data_record.transform.base import AbstractTransform


class Transform(AbstractTransform):
    def __init__(self, *transforms: AbstractTransform):
        self.transforms = transforms

    def fit(self, emg: EmgDataset) -> None:
        for t in self.transforms:
            t.fit(emg)
            emg = t(emg)

    def __call__(self, emg: EmgDataset | npt.NDArray[np.floating]) -> EmgDataset | npt.NDArray[np.floating]:
        for t in self.transforms:
            emg = t(emg)
        return emg
