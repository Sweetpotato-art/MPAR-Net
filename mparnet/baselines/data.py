"""Receiving-window calendar fields for the Table-I NILMFormer control."""
from torch.utils.data import Dataset
from .calendar import calendar_features, attach


class CalendarWindows(Dataset):
    def __init__(self, windows, experiment):
        self.windows = windows
        timezone = 'US/Eastern' if experiment['dataset'] == 'redd' else 'Europe/London'
        self.calendar = [calendar_features(record.unix, timezone) for record in windows.records]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        part, local, start = self.windows.location(index)
        x, y = self.windows[index]
        return x, y, self.calendar[part][start:start+self.windows.window]


class CalendarAugment:
    def __init__(self, augment):
        self.augment = augment

    def __call__(self, samples):
        import numpy as np
        x, y, valid = self.augment([(x, y) for x, y, _ in samples])
        return attach(x, np.stack([time for _, _, time in samples])), y, valid
