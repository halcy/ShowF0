import numpy as np

from . import Node
from . import FrameBuffer
from . import LambdaNode


class FormantCalculator(Node.Node):
    """
    Formant calculator that tries to do the same thing as PRAAT
    """
    def __init__(
        self,
        frame_length_ms,
        frame_shift_ms,
        sample_rate,
        channel=0,
        lpc_order=10,
        n_formants=2,
        min_formant_hz=50.0,
        max_formant_hz=5000.0,
        pre_emphasis_from_hz=50.0,
        max_bandwidth_hz=1000.0,
        gain=1.0,
        warm_start=True,
        name="FormantCalculator",
    ):
        self.channel = channel
        self.sr = float(sample_rate)
        self.n_formants = int(n_formants)
        self.max_formant_hz = float(max_formant_hz)
        self.pre_emphasis_from_hz = float(pre_emphasis_from_hz)
        self.max_bandwidth_hz = float(max_bandwidth_hz)
        self.min_formant_hz = float(min_formant_hz)
        self.gain = float(gain)
        self.lpc_order = lpc_order
        self.frame_length_samples = int(round(frame_length_ms * sample_rate / 1000.0))

        # Gauss window
        sigma = 0.4 * (self.frame_length_samples - 1) / 2.0
        idx = np.arange(self.frame_length_samples, dtype=np.float64) - (self.frame_length_samples - 1) / 2.0
        self.analysis_window = np.exp(-0.5 * (idx / sigma) ** 2)

        # Peemphasis coefficient
        if self.pre_emphasis_from_hz > 0.0:
            self.pre_emphasis_a = np.exp(-2.0 * np.pi * self.pre_emphasis_from_hz / self.sr)
        else:
            self.pre_emphasis_a = None

        # Output buffer
        self.last_output = np.zeros((self.n_formants,), dtype=np.float32)

        self.channel_sel = LambdaNode.LambdaNode(
            self.select_channel,
            name=name + ".ChannelSel"
        )

        self.audio_fb = FrameBuffer.FrameBuffer(
            frame_length_ms,
            frame_shift_ms,
            sample_rate,
            name=name + ".FrameBuffer",
            warm_start=warm_start,
            filter_coefficients=None,
        )(self.channel_sel)

        self.formant_calc = LambdaNode.LambdaNode(
            self.frame_formants,
            name=name + ".FormantCalc"
        )(self.audio_fb)

        self.set_passthrough(self.channel_sel, self.formant_calc)

    def select_channel(self, x):
        return x[:, [self.channel]]

    def frame_formants(self, frame):
        frame = frame.flatten().astype(np.float32) * self.gain

        # Preprocessing
        frame -= np.mean(frame)
        if self.pre_emphasis_a is not None:
            frame[1:] = frame[1:] - frame[:-1] * self.pre_emphasis_a
        frame *= self.analysis_window

        # Formant extraction
        formants = self.vecburg_formants(frame)

        # Send onwards
        self.last_output.fill(0.0)
        n = min(len(formants), self.n_formants)
        if n > 0:
            self.last_output[:n] = np.asarray(formants[:n], dtype=np.float32)

        return self.last_output.copy()

    def vecburg_formants(self, samples):
        """
        Praat's VECburg algorithm from dwsys/NUM2.cpp, plus formant extraction

        Copied from various parts of
        https://github.com/ucpresearch/praatfan-core-rs/blob/c457f21d5811851588784e9338e282915f6bfbb0/scripts/verify_formant_match.py, which itself
        is a port of the original PRAAT implementation in https://github.com/praat/praat.github.io/blob/59b0dd93eb269e7c04883a5bd7c57da6e94331ea/dwsys/NUM2.cpp
        """
        n = len(samples)
        m = self.lpc_order
        a = np.zeros(m)
        b1 = np.zeros(n)
        b2 = np.zeros(n)
        b1[0] = samples[0]
        b2[n-2] = samples[n-1]
        for j in range(1, n-1):
            b1[j] = samples[j]
            b2[j-1] = samples[j]
        p = np.sum(samples ** 2)
        xms = p / n
        aa = np.zeros(m)
        for i in range(m):
            num = den = 0.0
            for j in range(n - i - 1):
                num += b1[j] * b2[j]
                den += b1[j] * b1[j] + b2[j] * b2[j]
            if den <= 0:
                return a, 0.0
            a[i] = 2.0 * num / den
            xms *= 1.0 - a[i] * a[i]
            for j in range(i):
                a[j] = aa[j] - a[i] * aa[i - j - 1]
            if i < m - 1:
                for j in range(i + 1):
                    aa[j] = a[j]
                for j in range(n - i - 2):
                    b1[j] -= aa[i] * b2[j]
                    b2[j] = b2[j + 1] - aa[i] * b1[j + 1]

        # Find roots
        coeffs = a
        poly = np.zeros(self.lpc_order + 1)
        poly[0] = 1.0
        for i in range(self.lpc_order):
            poly[i + 1] = -coeffs[i]

        roots = np.roots(poly)

        # Extract formants
        formants = []
        for root in roots:
            if root.imag >= 0:
                freq = abs(np.angle(root)) * (self.sr / 2.0)  / np.pi
                if self.min_formant_hz <= freq <= self.max_formant_hz:
                    bw = -np.log(abs(root)) * self.sr / np.pi
                    if bw < self.max_bandwidth_hz:
                        formants.append(freq)
        formants.sort()
        return formants

    