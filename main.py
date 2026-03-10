from Nodes import F0Calculator, RTMixerAudioSource, RTMixerAudioSink, AudioSource, Receiver, RunningNorm, PyAudioSink, FormantCalculator
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import QTimer
from PlotWindow import PlotWindow

# recording - device name
DEVICE = "C510"

# display
ROLL_LEN = 1000  # how many data points (10ms each) to show
MEDIAN_LEN = 50  # take median over how many past datapoints for smoothing?

# F0 extraction
F0_MIN = 50.0  # minimum f0 - set tightly for better quality of extraction
F0_MAX = 350.0  # maximum f0 - set tightly for better quality of extraction
HARMO_THRESH = 0.4  # threshold for when to consider something voiced vs unvoiced. needs to be tuned somewhat. higher -> usually noisier, lower -> might miss some speech
# cutoff (0 to 1) for lowpass filter ran before extraction
LP_CUTOFF_NORMALIZED = 0.9
PRE_GAIN_LINEAR = 10.0  # how much (constant, linear) gain to apply.

if __name__ == '__main__':
    # p = pyaudio.PyAudio()
    # for i in range(p.get_device_count()):
    #    print(p.get_device_info_by_index(i)["name"])

    window = None
    source = RTMixerAudioSource.RTMixerAudioSource(
        device_name_filter=DEVICE, block_size=32, exclusive_mode=False, name="AudioSource")
    # norm = RunningNorm.RunningNorm()(source) # this is not a very good AGC but it is what I have right now (TODO just add literally anything sensible that doesn't distort so much). needs some minimum block size ig I forget what it was
    f0Calc = F0Calculator.F0Calculator(256, 10, 16000, f0_min = F0_MIN, f0_max = F0_MAX, lp_cut = LP_CUTOFF_NORMALIZED, harmo_thresh = HARMO_THRESH, gain = PRE_GAIN_LINEAR)(source)
    formantCalc = FormantCalculator.FormantCalculator(
        50, 10, 16000,
        min_formant_hz=50.0,
        max_formant_hz=5000.0,
        max_bandwidth_hz=800.0,
        n_formants=2,
    )(source)
    #receiver = Receiver.Receiver()(f0Calc)
    receiver = Receiver.Receiver()(formantCalc)
    #sink = RTMixerAudioSink.RTMixerAudioSink(
    #    sample_rate=16000, safety_factor=0.02, exclusive_mode=True)(source)

    app = QApplication([])
    window = PlotWindow(roll_len=ROLL_LEN, maxval=5000, nb_channels=2)
    window.show()

    median_data = []

    def roll_data():
        global median_data
        data = np.array(receiver.get_data(clear=True))
        median_data.extend(list(data))
        median_data = median_data[-MEDIAN_LEN:]
        plot_data = np.array([np.median(median_data, axis=0)] * len(data))
        if not len(plot_data) == 0:
            window.roll(plot_data)
    timer = QTimer()
    timer.timeout.connect(roll_data)
    timer.start(20)

    source.start_processing()
    app.exec_()
    source.stop_processing()
