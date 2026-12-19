import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly


def pulse(x):
    # Evaluate the periodicity of low-frequency energy rises near 128 bpm.
    # 100 Hz envelope. Count the best lags in 80-160 BPM and near 128.
    a = resample_poly(x.mean(1), 1, 24)
    y = np.lib.stride_tricks.sliding_window_view(a, 160)[::20]
    sp = np.abs(rfft(y * np.hanning(160), axis=1))
    bass = (sp[:, 3:13] ** 2).sum(1)
    energy = (sp[:, 3:] ** 2).sum(1)
    flux = np.maximum(np.diff(np.log(bass + np.mean(bass) * 0.01 + 1.0e-9)), 0)
    flux -= flux.mean()

    def corr(i):
        a, b = flux[:-i], flux[i:]
        return float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))

    r = np.array([corr(i) for i in range(38, 76)])
    return (
        round(6000 / (38 + np.argmax(r)), 1),
        float(r.max()),
        max(corr(i) for i in [46, 47, 48]),
        float(bass.sum() / max(energy.sum(), 1e-9)),
    )
