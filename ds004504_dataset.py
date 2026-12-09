# https://github.com/OpenNeuroDatasets/ds004504
# https://www.kaggle.com/datasets/thngdngvn/openneuro-ds004504

import os
from math import gcd

import mne
import numpy as np
import pandas as pd
from scipy.signal import resample_poly, butter, sosfiltfilt, welch, hilbert
from numpy.lib.stride_tricks import sliding_window_view

mne.set_log_level("ERROR")


class DS004504Dataset:
    BANDS = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 45)
    }

    def __init__(self, root, sfreq=500, win_sec=4, stride_sec=2, boundary=True):
        self.root = root
        self.sfreq = sfreq
        self.win = int(sfreq * win_sec)
        self.stride = int(sfreq * stride_sec)
        self.boundary = boundary
        self.cache = {}

        df = pd.read_csv(os.path.join(root, "participants.tsv"), sep="\t")
        label_map = {"A": 0, "C": 1, "F": 2}
        self.subjects = list(zip(df["participant_id"], df["Group"].map(label_map)))

    def get_raw(self):
        if "raw" in self.cache:
            return self.cache["raw"]

        X, y = [], []
        for sid, label in self.subjects:
            path = os.path.join(self.root, "derivatives", sid, "eeg", f"{sid}_task-eyesclosed_eeg.set")
            raw = mne.io.read_raw_eeglab(path, preload=False, verbose=False)

            fs = raw.info["sfreq"]
            cuts = [0, raw.n_times]
            if self.boundary:
                cuts += [round(t * fs) for t, desc in zip(raw.annotations.onset, raw.annotations.description)
                         if "boundary" in str(desc).lower()]
            cuts = sorted(set(cuts))

            subject_x = []
            for start, stop in zip(cuts[:-1], cuts[1:]):
                x = raw.get_data(start=start, stop=stop)

                if fs != self.sfreq:
                    d = gcd(round(fs), round(self.sfreq))
                    x = resample_poly(x, round(self.sfreq) // d, round(fs) // d, axis=-1)

                if x.shape[-1] < self.win:
                    continue

                windows = sliding_window_view(x, self.win, axis=-1)[:, ::self.stride]
                subject_x.append(np.moveaxis(windows, 0, 1).astype(np.float32))

            raw.close()

            if not subject_x:
                continue

            X.append(np.concatenate(subject_x))
            y.append(int(label))

        self.cache["raw"] = X, np.asarray(y, dtype=np.int32)
        return self.cache["raw"]

    def get_de(self):
        if "de" in self.cache:
            return self.cache["de"]

        X, y = self.get_raw()
        features = []
        for x in X:
            bands = []
            for low, high in self.BANDS.values():
                sos = butter(4, [low, high], btype="bandpass", fs=self.sfreq, output="sos")
                filtered = sosfiltfilt(sos, x, axis=-1)
                var = np.var(filtered, axis=-1)
                bands.append(0.5 * np.log(2 * np.pi * np.e * (var + 1e-12)))
            features.append(np.stack(bands, axis=-1).astype(np.float32))

        self.cache["de"] = features, y
        return self.cache["de"]

    def get_psd(self):
        if "psd" in self.cache:
            return self.cache["psd"]

        X, y = self.get_raw()
        features = []
        for x in X:
            f, pxx = welch(x, fs=self.sfreq, nperseg=min(self.sfreq * 2, self.win), axis=-1)
            df = f[1] - f[0]
            bands = []
            for low, high in self.BANDS.values():
                mask = (f >= low) & (f < high)
                bands.append(pxx[..., mask].sum(axis=-1) * df)
            features.append(np.stack(bands, axis=-1).astype(np.float32))

        self.cache["psd"] = features, y
        return self.cache["psd"]

    def get_plv(self):
        if "plv" in self.cache:
            return self.cache["plv"]

        filters = [
            butter(4, [low, high], btype="bandpass", fs=self.sfreq, output="sos")
            for low, high in self.BANDS.values()
        ]
        features, y = [], []
        for sid, label in self.subjects:
            path = os.path.join(self.root, "derivatives", sid, "eeg", f"{sid}_task-eyesclosed_eeg.set")
            raw = mne.io.read_raw_eeglab(path, preload=False, verbose=False)
            fs = raw.info["sfreq"]
            cuts = [0, raw.n_times]
            if self.boundary:
                cuts += [
                    round(t * fs)
                    for t, desc in zip(raw.annotations.onset, raw.annotations.description)
                    if "boundary" in str(desc).lower()
                ]
            cuts = sorted(set(cuts))
            subject_features = []
            for start, stop in zip(cuts[:-1], cuts[1:]):
                x = raw.get_data(start=start, stop=stop)
                if fs != self.sfreq:
                    d = gcd(round(fs), round(self.sfreq))
                    x = resample_poly(x, round(self.sfreq) // d, round(fs) // d, axis=-1)
                if x.shape[-1] < self.win:
                    continue
                bands = []
                for sos in filters:
                    filtered = sosfiltfilt(sos, x, axis=-1)
                    analytic = hilbert(filtered, axis=-1)
                    phase = analytic / np.maximum(np.abs(analytic), 1e-12)
                    windows = sliding_window_view(phase, self.win, axis=-1)[:, ::self.stride]
                    windows = np.moveaxis(windows, 0, 1)
                    plv = np.abs(np.einsum(
                        "nct,ndt->ncd",
                        windows,
                        windows.conj(),
                        optimize=True
                    )) / self.win
                    bands.append(plv)
                subject_features.append(np.stack(bands, axis=-1).astype(np.float32))
            raw.close()
            if not subject_features:
                continue
            features.append(np.concatenate(subject_features))
            y.append(int(label))
            
        self.cache["plv"] = features, np.asarray(y, dtype=np.int32)
        return self.cache["plv"]

    def get_pli(self):
        if "pli" in self.cache:
            return self.cache["pli"]

        filters = [
            butter(4, [low, high], btype="bandpass", fs=self.sfreq, output="sos")
            for low, high in self.BANDS.values()
        ]
        features, y = [], []
        for sid, label in self.subjects:
            path = os.path.join(self.root, "derivatives", sid, "eeg", f"{sid}_task-eyesclosed_eeg.set")
            raw = mne.io.read_raw_eeglab(path, preload=False, verbose=False)
            fs = raw.info["sfreq"]
            cuts = [0, raw.n_times]
            if self.boundary:
                cuts += [
                    round(t * fs)
                    for t, desc in zip(raw.annotations.onset, raw.annotations.description)
                    if "boundary" in str(desc).lower()
                ]
            cuts = sorted(set(cuts))
            subject_features = []
            for start, stop in zip(cuts[:-1], cuts[1:]):
                x = raw.get_data(start=start, stop=stop)
                if fs != self.sfreq:
                    d = gcd(round(fs), round(self.sfreq))
                    x = resample_poly(x, round(self.sfreq) // d, round(fs) // d, axis=-1)
                if x.shape[-1] < self.win:
                    continue
                bands = []
                for sos in filters:
                    filtered = sosfiltfilt(sos, x, axis=-1)
                    analytic = hilbert(filtered, axis=-1)
                    phase = analytic / np.maximum(np.abs(analytic), 1e-12)
                    windows = sliding_window_view(phase, self.win, axis=-1)[:, ::self.stride]
                    windows = np.moveaxis(windows, 0, 1)
                    pli = np.empty((len(windows), windows.shape[1], windows.shape[1]), dtype=np.float32)
                    for c in range(windows.shape[1]):
                        diff = np.imag(windows[:, c:c+1, :] * windows.conj())
                        pli[:, c, :] = np.abs(np.sign(diff).mean(axis=-1))
                    bands.append(pli)
                subject_features.append(np.stack(bands, axis=-1))
            raw.close()
            if not subject_features:
                continue
            features.append(np.concatenate(subject_features))
            y.append(int(label))
            
        self.cache["pli"] = features, np.asarray(y, dtype=np.int32)
        return self.cache["pli"]



