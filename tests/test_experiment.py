"""Session orchestration contracts, using unchanged upstream synthetic inlets."""
import json
from pathlib import Path
import random
from types import SimpleNamespace
import time
from unittest.mock import patch

import numpy as np
import pytest
from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtWidgets import QApplication, QLabel
from pylsl import StreamInfo

from app.bci.experiment import ExperimentController, ExperimentPlan, stream_xml
from app.bci.panel import P300Panel
from app.bci.session import SessionWriter
from app.bci.upstream import protocol_helper
from validation.synthetic_streams import SyntheticEEGInlet, SyntheticMarkerInlet, p300_trial_markers
from validation.synthetic_streams import erp_like_epochs, MarkerEvent


@pytest.fixture(scope='module')
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def wait(app, predicate, seconds=8):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        app.processEvents()
        if predicate():
            return
        time.sleep(.01)
    assert predicate()


class Components(QObject):
    component_finished = pyqtSignal(str, int)
    def __init__(self):
        super().__init__()
        self.status = QLabel()
        self.launched = []
        self.managed_session = False
        self.stops = 0
        self.validated = 0
        self.camera_validated = 0
    def any_running(self):
        return False
    def validate_python(self):
        self.validated += 1
        return 'test-only'
    def validate_camera(self):
        self.camera_validated += 1
        return 'test-camera'
    def launch(self, kind, extra_args=None):
        self.launched.append((kind, extra_args))
        return object()
    def stop_processes(self):
        self.stops += 1


class Markers(SyntheticMarkerInlet):
    def info(self):
        return StreamInfo('BCI_StimMarkers', 'Markers', 1, 0, 'string', 'session-test')


class Cp1251StreamInfo(StreamInfo):
    """NeuroSpectr labels its ECG channel in cp1251, so pylsl's as_xml() cannot decode it."""
    def as_xml(self):
        raise UnicodeDecodeError('utf-8', b'\xdd\xca\xc3', 0, 1, 'invalid continuation byte')


def setup(app, tmp_path, trials=1, info=None, external=False, camera_cards=False):
    panel = P300Panel()
    panel.set_stream(info or StreamInfo('test', 'EEG', 21, 250, 'double64', 'test-only'), [f'Ch{i}' for i in range(21)])
    components = Components()
    controller = ExperimentController(panel, components)
    controller.last_eeg_at = time.monotonic()
    if external:
        panel.marker_name.setText('ExternalMarkers')
    controller.start(ExperimentPlan('synthetic-software-test', trials=trials, external_stimulus=external,
                                    camera_cards=camera_cards), tmp_path)
    wait(app, lambda: controller.state == 'connecting')
    controller.timer.stop()
    return panel, components, controller


def cleanup(app, panel, controller):
    controller.begin_shutdown()
    wait(app, controller.stopped)
    panel.begin_shutdown()
    wait(app, panel.stopped)


def test_plan_uses_original_queue_exactly():
    plan = ExperimentPlan('S01', trials=19, seed=17)
    queue, _ = protocol_helper('experiment_queue').build_p300_block_queue(
        p300_calib_trials=0, calib_target_tile_id=4, p300_main_trials=19, shuffle_seed=17)
    assert plan.targets() == [item.target_tile_id for item in queue]
    assert plan.targets() == plan.targets()
    assert len(plan.targets()) == 19


def test_preflight_requires_samples_not_only_discovery(app, tmp_path):
    panel = P300Panel()
    panel.set_stream(StreamInfo('test', 'EEG', 2, 250), ['Cz', 'Pz'])
    controller = ExperimentController(panel, Components())
    try:
        with pytest.raises(ValueError, match='свежие отсчёты'):
            controller.start(ExperimentPlan('S01'), tmp_path)
        assert panel.channel_checkboxes  # visible before marker connection
        assert not list(tmp_path.iterdir())
    finally:
        panel.begin_shutdown()


def test_photodiode_preflight(app, tmp_path):
    panel = P300Panel()
    panel.set_stream(StreamInfo('test', 'Signal', 1, 250), ['AUX'])
    controller = ExperimentController(panel, Components())
    controller.last_eeg_at = time.monotonic()
    try:
        with pytest.raises(ValueError, match='канал фотодиода'):
            ExperimentPlan('test', photodiode_expected=0)
        with pytest.raises(ValueError, match='0..8'):
            ExperimentPlan('test', photodiode_channel=0, photodiode_expected=9)
        with pytest.raises(ValueError, match='канала фотодиода'):
            controller.start(ExperimentPlan('test', photodiode_channel=1), tmp_path)
        panel.spin_baseline.setValue(20)
        with pytest.raises(ValueError, match='baseline'):
            controller.start(ExperimentPlan('test', photodiode_channel=0), tmp_path)
        assert not list(tmp_path.iterdir())
    finally:
        cleanup(app, panel, controller)


def simulated_flashes(target, sensor_tile):
    """Drive the vendored state machine with a virtual clock, no display or LSL outlet."""
    clock = SimpleNamespace(getTime=lambda: now)
    with patch.dict('sys.modules', psychopy=SimpleNamespace(core=SimpleNamespace(Clock=lambda: clock))):
        from vendor.hybrid_bci.core import Grid, LslMarkerSender, StimulusController
        from vendor.hybrid_bci.core import stimulus_controller
    with patch.object(LslMarkerSender, '_init_stream'):
        stimulus = StimulusController(Grid(), isi=.1)
    now = 0.
    stimulus.start_experiment(5, target)
    markers, levels, order = [], [], []
    with patch.object(stimulus_controller, 'random', random.Random(12)):
        for sample in range(250 * 25):
            now = sample / 250
            event = stimulus.update()
            levels.append(float(stimulus.grid.tiles[sensor_tile].active))
            if not event:
                continue
            kind = event['event']
            if kind == 'trial_start':
                value = f'-1|trial_start|target={event["target"]}'
            elif kind == 'trial_end':
                markers.append(MarkerEvent(now, '-2|trial_end'))
                break
            else:
                value = f'{100 + event["tile_id"]}|{kind}'
                if kind == 'on':
                    order.append(event['tile_id'])
            markers.append(MarkerEvent(now, value))
    blocks = np.reshape(order, (5, 9))
    assert all(sorted(block) == list(range(9)) for block in blocks)
    assert len(set(map(tuple, blocks))) > 1
    return markers, np.pad(levels, (0, 350))


def test_random_flashes_to_independent_photodiode_archive(app, tmp_path):
    panel = P300Panel()
    panel.set_stream(StreamInfo('test', 'Signal', 2, 250), ['Cz', 'Photo'])
    panel.input_unit.setCurrentText('mV')
    panel.channel_checkboxes[1].setChecked(False)
    panel.chk_car.setChecked(False)
    controller = ExperimentController(panel, Components())
    controller.last_eeg_at = time.monotonic()
    try:
        plan = ExperimentPlan('test', trials=1, repetitions=5, photodiode_channel=1)
        previews = []
        controller.photodiode_updated.connect(
            lambda trial, sensor: previews.append((trial, controller.state, sensor)))
        controller.start(plan, tmp_path)
        wait(app, lambda: controller.state == 'connecting')
        live_path = controller.directory / 'photodiode_live.json'
        assert json.loads(live_path.read_text(encoding='utf-8'))['trial'] == 0
        controller.timer.stop()
        cue = controller.targets[0]
        actual = 0 if cue != 0 else 8
        events, levels = simulated_flashes(cue, actual)
        inlet = Markers()
        panel._attach_markers(inlet, panel.connection_revision)
        panel._timer.stop()
        # Release each marker with the corresponding chunk; only the sensor sees light.
        for start in range(0, len(levels), 10):
            light = levels[start:start + 10]
            times = (start + np.arange(len(light))) / 250
            inlet.arm([e for e in events if times[0] <= e.lsl_time <= times[-1]])
            samples = np.column_stack((np.zeros_like(light), light))
            controller.eeg(samples, times)
            panel.submit_eeg(samples, times)
            with patch('p300_analysis.qt_window.lsl_local_clock', return_value=times[-1]):
                panel._update_loop()
        assert controller.state == 'draining' and not panel.pending_markers
        assert previews[0][2]['tile'] is None
        first = next(item for item in previews if item[2]['tile'] is not None)
        assert first[:2] == (1, 'trial')
        assert first[2]['tile'] == actual and min(first[2]['counts'].values()) == 2
        assert not controller.results
        wait(app, lambda: json.loads(live_path.read_text(encoding='utf-8'))['text'] == first[2]['text'])
        assert 'предварительно' in first[2]['text']
        assert json.loads((controller.directory / 'stim_control.json').read_text())['state'] == 'trial'
        controller.end_received_at = controller.last_flash_at = time.monotonic() - 2
        controller.last_eeg_at = time.monotonic()
        controller.tick()
        controller.deadline = 0
        controller.tick()
        wait(app, controller.stopped)
        assert controller.state == 'completed'
        folder = controller.directory
        meta = json.loads((folder / 'session.json').read_text(encoding='utf-8'))
        assert meta['plan']['photodiode_channel'] == 1 and meta['roi_0idx'] == [0]
        assert meta['plan']['photodiode_expected'] is None
        result = json.loads((folder / 'trial_001/result.json').read_text(encoding='utf-8'))
        assert result['target'] == cue and result['winner'] is None
        optical = result['photodiode']
        assert 'предварительно' not in live_path.read_text(encoding='utf-8')
        assert optical['tile'] == actual and actual != cue
        assert optical['expected'] is None and optical['matches'] is None
        assert optical['scores_uv'][str(actual)] == pytest.approx(1000)
        assert optical['counts'] == {str(i): 5 for i in range(9)}
        raw = np.loadtxt(folder / 'eeg.csv', delimiter=',', skiprows=1, encoding='utf-8-sig')
        np.testing.assert_array_equal(raw[:, 2], levels)
    finally:
        cleanup(app, panel, controller)


def test_full_session_preserves_raw_and_cannot_guess_missing_classes(app, tmp_path):
    panel, components, controller = setup(app, tmp_path)
    try:
        assert not (controller.directory / 'photodiode_live.json').exists()
        assert '--stim-control-dir' in components.launched[0][1]
        assert json.loads((controller.directory / 'stim_control.json').read_text())['state'] == 'paused'
        target = controller.targets[0]
        panel._attach_markers(Markers(p300_trial_markers(target_tile=target, t_start=.1, n_flashes=12)), panel.connection_revision)
        panel._timer.stop()
        assert controller.state == 'trial'
        assert panel.combo_winner_mode.currentData() == 'auc'
        assert not panel.spin_x.isEnabled()
        source = SyntheticEEGInlet(n_channels=21, fs_hz=250, seed=2)
        expected = []
        for _ in range(60):
            samples, timestamps = source.pull_chunk(max_samples=32)
            array, times = np.array(samples), np.array(timestamps)
            controller.eeg(array, times)
            panel.submit_eeg(array, times)
            expected.extend([[stamp, *sample] for stamp, sample in zip(timestamps, samples)])
            with patch('p300_analysis.qt_window.lsl_local_clock', return_value=timestamps[-1]):
                panel._update_loop()
        assert controller.state == 'draining'
        controller.end_received_at = time.monotonic() - 2
        controller.last_flash_at = time.monotonic() - 2
        controller.tick()
        assert controller.state == 'pause'
        assert controller.results[0]['winner'] is None  # source sim flashes two classes, not nine
        assert controller.results[0]['status'] == 'insufficient_evidence'
        controller.deadline = 0
        controller.tick()
        wait(app, controller.stopped)
        assert controller.state == 'completed'
        actual = np.loadtxt(controller.directory / 'eeg.csv', delimiter=',', skiprows=1, encoding='utf-8-sig')
        np.testing.assert_array_equal(actual, expected)
        meta = json.loads((controller.directory / 'session.json').read_text())
        assert meta['recording_complete'] and meta['protocol_complete']
        result = json.loads((controller.directory / 'trial_001/result.json').read_text())
        assert result['target'] == target and result['winner'] is None
        assert 'photodiode' not in result
        with np.load(controller.directory / 'trial_001/epochs.npz', allow_pickle=False) as archive:
            assert archive['epochs'].shape[1] == 226
        events = [json.loads(line) for line in (controller.directory / 'events.jsonl').read_text().splitlines()]
        assert any(event['kind'] == 'marker' for event in events)
    finally:
        cleanup(app, panel, controller)


def test_external_ambiguous_streams_stop_session_for_selection(app, tmp_path):
    panel, components, controller = setup(app, tmp_path, external=True)
    try:
        panel.marker_selection_required.emit('Найдено несколько потоков событий. Выберите нужный в списке.')
        assert controller.state == 'failed'
        assert not components.launched
        wait(app, controller.stopped)
        app.processEvents()
        assert controller.state == 'failed'
        assert panel.marker_streams.isEnabled()
    finally:
        cleanup(app, panel, controller)


@pytest.mark.parametrize('camera_cards', [False, True])
def test_external_stimulus_session_uses_reported_target(app, tmp_path, camera_cards):
    panel, components, controller = setup(app, tmp_path, external=True, camera_cards=camera_cards)
    try:
        expected_launches = [('camera', [str(controller.directory)])] if camera_cards else []
        assert components.launched == expected_launches
        assert components.camera_validated == int(camera_cards)
        assert components.validated == 0  # чужое Python-окружение Пронина не требуется
        session = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))
        assert session['stimulus']['mode'] == 'external'
        if camera_cards:
            assert session['stimulus']['marker_stream'] == panel.marker_name.text()
            assert panel.marker_name.text().endswith(controller.directory.name)
        else:
            assert panel.marker_name.text() == 'ExternalMarkers'
        assert session['targets'] == []
        target = 3
        panel._attach_markers(Markers(p300_trial_markers(target_tile=target, t_start=.1, n_flashes=12)), panel.connection_revision)
        panel._timer.stop()
        assert controller.state == 'trial'
        source = SyntheticEEGInlet(n_channels=21, fs_hz=250, seed=5)
        for _ in range(60):
            samples, timestamps = source.pull_chunk(max_samples=32)
            array, times = np.array(samples), np.array(timestamps)
            controller.eeg(array, times)
            panel.submit_eeg(array, times)
            with patch('p300_analysis.qt_window.lsl_local_clock', return_value=timestamps[-1]):
                panel._update_loop()
        assert controller.state == 'draining'
        controller.end_received_at = time.monotonic() - 2
        controller.last_flash_at = time.monotonic() - 2
        controller.tick()
        assert controller.state == 'pause'
        assert controller.results[0]['target'] == target  # цель взята из маркера стимулятора
        controller.deadline = 0
        controller.tick()
        wait(app, controller.stopped)
        assert controller.state == 'completed'
        wait(app, lambda: panel.marker_name.text() == 'ExternalMarkers')
        assert components.stops == 0  # чужой процесс стимулятора не останавливаем
        meta = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))
        assert meta['recording_complete'] and meta['protocol_complete']
        result = json.loads((controller.directory / 'trial_001/result.json').read_text(encoding='utf-8'))
        assert result['target'] == target and result['winner'] is None
        control = json.loads((controller.directory / 'stim_control.json').read_text(encoding='utf-8'))
        assert control['state'] == 'done'
    finally:
        cleanup(app, panel, controller)


def test_camera_process_exit_closes_incomplete_session(app, tmp_path):
    panel, components, controller = setup(app, tmp_path, external=True, camera_cards=True)
    try:
        components.component_finished.emit('camera', 1)
        wait(app, controller.stopped)
        assert controller.state == 'failed'
        assert components.stops == 1
        meta = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))
        assert meta['recording_complete']
        assert not meta['protocol_complete']
        assert 'код 1' in meta['reason']
    finally:
        cleanup(app, panel, controller)


def test_vr_sdk_uses_external_session_readiness_and_archive(app, tmp_path):
    from integrations.vr_p300.vr_p300 import VRP300Client

    panel, _, controller = setup(app, tmp_path, external=True)
    try:
        client = VRP300Client(controller.directory, 'ExternalMarkers',
                             sender=lambda value, timestamp: controller._marker(value, timestamp))
        assert client.poll_ready() is None
        panel._attach_markers(Markers(), panel.connection_revision)
        panel._timer.stop()
        assert client.poll_ready() == 1
        client.start_trial(1, ['cup', 'book', *([None] * 7)], target_slot=1, timestamp=1)
        for slot in range(9):
            client.flash_on(slot, timestamp=2 + slot)
            client.flash_off(slot, timestamp=2.1 + slot)
        client.end_trial(timestamp=12)
        assert controller.state == 'draining'
        controller.end_received_at = controller.last_flash_at = time.monotonic() - 2
        controller.tick()
        assert controller.state == 'pause'
        controller.deadline = 0
        controller.tick()
        wait(app, controller.stopped)
        result = client.poll_result()
        assert (result.trial, result.target_slot, result.status, result.object_id) == (1, 1, 'insufficient_evidence', None)
        assert client.poll_result() is None
    finally:
        cleanup(app, panel, controller)


@pytest.mark.parametrize('marker', ['-1|trial_start', '-1|trial_start|target=12'])
def test_external_stimulus_rejects_trial_without_valid_target(app, tmp_path, marker):
    panel, components, controller = setup(app, tmp_path, external=True)
    try:
        panel._attach_markers(Markers(), panel.connection_revision)
        panel._timer.stop()
        assert controller.state == 'trial'
        controller._marker(marker, .1)
        wait(app, controller.stopped)
        assert controller.state == 'failed'
        assert not controller.results
        reason = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))['reason']
        assert 'target=N' in reason
    finally:
        cleanup(app, panel, controller)


@pytest.mark.parametrize('state', ['draining', 'pause'])
def test_external_stimulus_rejects_early_next_trial(app, tmp_path, state):
    panel, components, controller = setup(app, tmp_path, trials=2, external=True)
    try:
        panel._attach_markers(Markers(), panel.connection_revision)
        panel._timer.stop()
        controller._marker('-1|trial_start|target=3', .1)
        controller._marker('-2|trial_end', .2)
        if state == 'pause':
            controller._finish_trial()
            assert '1/2' in controller.message
        assert controller.state == state
        controller._marker('-1|trial_start|target=4', .3)
        wait(app, controller.stopped)
        assert controller.state == 'failed'
        meta = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))
        assert not meta['protocol_complete']
        assert 'до готовности' in meta['reason']
        assert len(controller.results) == (1 if state == 'pause' else 0)
        assert components.stops == 0
    finally:
        cleanup(app, panel, controller)


@pytest.mark.parametrize('marker', ['100|on', '0|on', '0'])
def test_external_stimulus_rejects_flash_before_cue(app, tmp_path, marker):
    panel, components, controller = setup(app, tmp_path, external=True)
    try:
        panel._attach_markers(Markers(), panel.connection_revision)
        panel._timer.stop()
        controller._marker(marker, .1)
        wait(app, controller.stopped)
        assert controller.state == 'failed'
        meta = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))
        assert 'вспышку до trial_start' in meta['reason']
        assert not meta['protocol_complete']
    finally:
        cleanup(app, panel, controller)


def test_external_extra_cue_after_final_result_preserves_completion(app, tmp_path):
    panel, components, controller = setup(app, tmp_path, external=True)
    try:
        panel._attach_markers(Markers(), panel.connection_revision)
        panel._timer.stop()
        controller._marker('-1|trial_start|target=3', .1)
        controller._marker('-2|trial_end', .2)
        controller._finish_trial()
        assert controller.state == 'pause'
        assert '1/1' in controller.message
        controller._marker('-1|trial_start|target=4', .3)
        wait(app, controller.stopped)
        assert controller.state == 'completed'
        meta = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))
        assert meta['recording_complete'] and meta['protocol_complete']
        assert len(controller.results) == 1
        assert not (controller.directory / 'trial_002').exists()
        assert components.stops == 0
    finally:
        cleanup(app, panel, controller)


def test_dropout_stops_stimulus_and_marks_protocol_incomplete(app, tmp_path):
    panel, components, controller = setup(app, tmp_path)
    try:
        controller.last_eeg_at = time.monotonic() - 4
        controller.tick()
        wait(app, controller.stopped)
        assert controller.state == 'failed'
        assert components.stops == 1
        assert not json.loads((controller.directory / 'session.json').read_text())['protocol_complete']
        assert json.loads((controller.directory / 'stim_control.json').read_text())['state'] == 'done'
        # Settings unlock in the writer's queued finished() slot, after stopped() is already true.
        wait(app, panel.spin_x.isEnabled)
    finally:
        cleanup(app, panel, controller)


def test_wrong_trial_cue_is_rejected(app, tmp_path):
    panel, components, controller = setup(app, tmp_path)
    try:
        panel._attach_markers(Markers(), panel.connection_revision)
        controller._marker(f'-1|trial_start|target={(controller.targets[0] + 1) % 9}', .1)
        wait(app, controller.stopped)
        assert controller.state == 'failed'
        assert not controller.results
    finally:
        cleanup(app, panel, controller)


def test_stimulus_crash_closes_session(app, tmp_path):
    panel, components, controller = setup(app, tmp_path)
    try:
        components.component_finished.emit('stimulus', 1)
        wait(app, controller.stopped)
        assert controller.state == 'failed'
        assert 'Стимулятор' in json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))['reason']
    finally:
        cleanup(app, panel, controller)


def test_writer_does_not_overwrite_existing_session(app, tmp_path):
    original = tmp_path / 'session.json'
    original.write_text('preserved')
    writer = SessionWriter(tmp_path, {'channels': ['A']})
    failures = []
    writer.failed.connect(failures.append)
    writer.start()
    wait(app, lambda: failures and not writer.isRunning())  # failed arrives as a queued signal
    assert original.read_text() == 'preserved'


def test_two_trials_use_native_decisions_and_reset_epochs(app, tmp_path):
    panel, components, controller = setup(app, tmp_path, trials=2)
    try:
        markers = Markers()
        panel._attach_markers(markers, panel.connection_revision)
        panel._timer.stop()
        for number in range(2):
            target = controller.targets[number]
            stamps = np.arange(300) / 250 + number * 10
            markers.arm([MarkerEvent(float(stamps[0]), f'-1|trial_start|target={target}')])
            panel.submit_eeg(np.zeros((300, 21)), stamps)
            controller.eeg(np.zeros((300, 21)), stamps)
            with patch('p300_analysis.qt_window.lsl_local_clock', return_value=stamps[-1]):
                panel._update_loop()
            assert panel.epochs_data == {}
            length = len(panel._epoch_geom.time_ms_template)
            # Original numerical generator, confined to tests; no human accuracy claim.
            panel.epochs_data = {f'стимул_{obj}': [erp_like_epochs(
                n_channels=6, n_samples=length, target_ch=0, amp_uv=25 if obj == target else 5,
                seed=number * 1000 + obj * 10 + rep) * 1e6 for rep in range(5)] for obj in range(9)}
            panel._redraw_from_epochs()
            expected_sums = np.stack([np.sum(panel.epochs_data[f'стимул_{obj}'], axis=0) for obj in range(9)])
            native_winner = panel.last_decision['winner_digit']
            controller._marker('-2|trial_end', float(stamps[-1]))
            controller.end_received_at = time.monotonic() - 2
            controller.tick()
            assert controller.results[number]['winner'] == native_winner
            assert controller.results[number]['status'] == 'decision'
            assert min(controller.results[number]['clean_counts'].values()) == 5
            assert controller.results[number]['flashes_per_object'] == {str(obj): 5 for obj in range(9)}
            np.testing.assert_array_equal(controller.last_sums.sums, expected_sums)
            controller.deadline = 0
            controller.tick()
        wait(app, controller.stopped)
        assert controller.state == 'completed'
        assert (controller.directory / 'trial_001/result.json').is_file()
        assert (controller.directory / 'trial_002/result.json').is_file()
        with np.load(controller.directory / 'trial_002/erp_sums.npz', allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['sums'], expected_sums)
            np.testing.assert_array_equal(archive['counts'], [5] * 9)
            np.testing.assert_array_equal(archive['objects'], range(9))
        assert (controller.directory / 'trial_002/erp_unified.csv').is_file()
        assert (controller.directory / 'trial_002/erp_numbers.csv').is_file()
        saved = json.loads((controller.directory / 'trial_002/result.json').read_text())
        assert set(saved['sum_numbers']['values_uv']) == {str(obj) for obj in range(9)}
    finally:
        cleanup(app, panel, controller)


def test_manual_stop_saves_interrupted_trial(app, tmp_path):
    panel, components, controller = setup(app, tmp_path)
    try:
        panel._attach_markers(Markers(), panel.connection_revision)
        panel._timer.stop()
        assert panel._recording_epochs
        controller.stop()
        wait(app, controller.stopped)
        result = json.loads((controller.directory / 'trial_001/result.json').read_text(encoding='utf-8'))
        assert result['status'] == 'interrupted'
        assert result['winner'] is None
    finally:
        cleanup(app, panel, controller)


def test_stream_xml_keeps_non_utf8_metadata():
    raw = '<info><channel><label>ЭКГ\n[E1]</label><type>ECG</type></channel></info>'.encode('cp1251')
    with patch('app.bci.experiment.liblsl') as liblsl:
        liblsl.lsl_get_xml.return_value = raw
        xml = stream_xml(Cp1251StreamInfo('test', 'EEG', 1, 250))
    assert '<type>ECG</type>' in xml and '�' in xml


def test_session_starts_with_neurospectr_like_metadata(app, tmp_path):
    info = Cp1251StreamInfo('NeuronSpectrum test', 'EEG', 21, 250, 'double64', 'test-only')
    panel, components, controller = setup(app, tmp_path, info=info)
    try:
        assert components.launched
        session = json.loads((controller.directory / 'session.json').read_text(encoding='utf-8'))
        assert '<name>NeuronSpectrum test</name>' in session['eeg']['xml']
    finally:
        cleanup(app, panel, controller)
