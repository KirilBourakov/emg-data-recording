import time

import numpy as np

from emg_data_record.data_handler import CompatibleOnlineDataHandler
from libemg.libemg._streamers._myo_streamer import MyoStreamer
from libemg.libemg.streamers import myo_streamer
import numpy.typing as npt

from types import RecordingType


import numpy as np
import numpy.typing as npt

class RecordData:
    def __init__(self, sample_rate: float = 200.0):
        streamer, sm = myo_streamer()
        self.streamer = streamer
        self.odh = CompatibleOnlineDataHandler(sm)
        self.sample_rate = sample_rate

        self.emg_data: list[npt.NDArray[np.float64]] = []
        self.types: list[npt.NDArray[np.int8]] = []
        self.curr_type: RecordingType = RecordingType.GENERAL_ADL
        self.last_count: int = 0

    def start_recording(self):
        self.last_count = self.odh.get_data(N=0, filter=False).count

    def poll(self):
        dh_out = self.odh.get_data(N=0, filter=False)
        new_count = dh_out.count
        num_new = new_count - self.last_count

        if num_new > 0:
            new_samples = dh_out.emg[:num_new, :][::-1].copy()
            actual_num = len(new_samples)

            self.emg_data.append(new_samples)
            self.types.append(np.full(actual_num, self.curr_type.value, dtype=np.int8))
            self.last_count = new_count

    def stop_recording(self, filepath: str):
        ...

    def change_activity(self, activity: RecordingType):
        self.curr_type = activity