"""Official NILMDataset TimeRPE order, using measured timestamps in household local time."""
import numpy as np
import pandas as pd
import torch

FIELDS = ('minute', 'hour', 'dow', 'month')


def calendar_features(unix, timezone):
    dates = pd.to_datetime(np.asarray(unix, dtype=np.int64), unit='s', utc=True).tz_convert(timezone)
    phase = (dates.minute.to_numpy()/60., dates.hour.to_numpy()/24.,
             dates.dayofweek.to_numpy()/7., dates.month.to_numpy()/12.)
    return np.stack([f(2*np.pi*p) for p in phase for f in (np.sin, np.cos)], axis=-1).astype(np.float32)


def attach(x, time):
    if x.ndim != 3 or x.shape[-1] != 1 or time.shape != (*x.shape[:2], 8):
        raise ValueError('Power and TimeRPE windows are not aligned')
    t = torch.as_tensor(time, dtype=x.dtype, device=x.device)
    result = torch.cat((x, t), dim=-1)
    if x.is_pinned():
        result = result.pin_memory()
    return result
