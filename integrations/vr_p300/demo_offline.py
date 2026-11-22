"""Exercise the VR side without Hybrid Interface, pylsl, or equipment."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vr_p300 import VRP300Client


def write_json(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def main():
    sent = []
    with TemporaryDirectory(prefix='vr-p300-demo-') as directory:
        session = Path(directory)
        write_json(session / 'session.json', {
            'schema': 'hybrid-bci-session/v1',
            'started_utc': '2026-01-01T00:00:00+00:00',
            'stimulus': {'mode': 'external'},
            'plan': {'trials': 1, 'external_stimulus': True},
            'recording_complete': False,
        })
        control = session / 'stim_control.json'
        write_json(control, {'state': 'paused'})
        client = VRP300Client(session, 'VRP300Markers_Demo', sender=lambda value, timestamp: sent.append(value))
        assert client.poll_ready() is None

        write_json(control, {'state': 'trial', 'experiment_index': 1, 'experiment_total': 1})
        trial = client.poll_ready()
        assert trial == 1
        slots = ['cup-17', 'book-42', *([None] * 7)]
        client.start_trial(trial, slots, target_slot=0)
        for _ in range(5):
            for slot in range(9):
                client.flash_on(slot)
                client.flash_off(slot)
        client.end_trial()
        assert client.poll_result() is None

        trial_folder = session / 'trial_001'
        trial_folder.mkdir()
        # The synthetic analyzer picked a different object from the cue.
        write_json(trial_folder / 'result.json', {
            'trial': trial, 'target': 0, 'winner': 1, 'status': 'decision',
        })
        write_json(control, {'state': 'done'})
        selection = client.poll_result()
        assert selection.object_id == 'book-42'
        assert client.poll_result() is None

        print(f'Маркеры ({len(sent)}): {sent[0]} … {sent[-1]}')
        print(f'Цель: {slots[0]}. Выбран объект: {selection.object_id}.')


if __name__ == '__main__':
    main()
