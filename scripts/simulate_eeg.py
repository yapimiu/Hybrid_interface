"""Synthetic EEG for software checks only; no P300 signal or markers.

Run explicitly: python scripts/simulate_eeg.py. Stop with Ctrl+C.
This is not an encephalograph or a validation of recognition accuracy.
"""
import math
import random
import time
import uuid


def main():
    from pylsl import StreamInfo, StreamOutlet, local_clock

    channels, rate = 21, 250
    info = StreamInfo('HybridSyntheticEEG', 'EEG', channels, rate, 'float32',
                      'hybrid-synthetic-' + uuid.uuid4().hex)
    metadata = info.desc().append_child('channels')
    for index in range(channels):
        channel = metadata.append_child('channel')
        channel.append_child_value('label', f'Ch{index + 1}')
        channel.append_child_value('unit', 'uV')
        channel.append_child_value('type', 'EEG')
    outlet = StreamOutlet(info)
    rng = random.Random(0)
    start = local_clock()
    index = 0
    print('Synthetic EEG: 21 channels, uV, 250 Hz. No P300 signal or markers. Ctrl+C to stop.', flush=True)
    try:
        while True:
            timestamp = start + index / rate
            delay = timestamp - local_clock()
            if delay > 0:
                time.sleep(delay)
            sample = [10 * math.sin(2 * math.pi * 10 * index / rate + channel * .1)
                      + rng.gauss(0, 2) for channel in range(channels)]
            outlet.push_sample(sample, timestamp)
            index += 1
    except KeyboardInterrupt:
        print('\nSynthetic EEG stopped.', flush=True)


if __name__ == '__main__':
    main()
