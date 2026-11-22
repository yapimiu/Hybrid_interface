"""Renderer and LSL independent contracts for the external VR adapter."""
import builtins
import json

import pytest

from integrations.vr_p300.vr_p300 import LazyLSLPublisher, NotReady, ProtocolError, SessionEnded, VRP300Client


def write(directory, filename, data):
    path = directory / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


@pytest.fixture
def session(tmp_path):
    meta = {'schema': 'hybrid-bci-session/v1', 'started_utc': 'synthetic-session',
            'stimulus': {'mode': 'external', 'marker_stream': 'UniqueVRMarkers'},
            'plan': {'trials': 2, 'camera_cards': False}, 'recording_complete': False}
    write(tmp_path, 'session.json', meta)
    write(tmp_path, 'stim_control.json', {'state': 'trial', 'experiment_index': 1})
    markers = []
    client = VRP300Client(tmp_path, 'UniqueVRMarkers', lambda value, timestamp: markers.append((value, timestamp)))
    return tmp_path, meta, markers, client


def test_slot_snapshot_marker_order_timestamps_and_result_once(session):
    directory, meta, markers, client = session
    slots = ['object-A', 'object-B'] + [None] * 7
    client.open()
    assert client.poll_ready() == 1
    client.start_trial(1, slots, 0, 10.0)
    slots[1] = 'changed-after-freeze'
    for index, slot in enumerate(reversed(range(9))):
        client.flash_on(slot, 11.0 + index)
        client.flash_off(slot, 11.5 + index)
    client.end_trial(21.0)
    assert [value for value, timestamp in markers] == ['-1|trial_start|target=0', *[
        marker for slot in reversed(range(9)) for marker in (f'{100+slot}|on', f'{100+slot}|off')], '-2|trial_end']
    assert markers[0][1] == 10.0 and markers[-1][1] == 21.0
    write(directory, 'trial_001/result.json', {'trial': 1, 'target': 0, 'winner': 1, 'status': 'decision'})
    selection = client.poll_result()
    assert selection.object_id == 'object-B' and selection.winner_slot == 1
    assert client.poll_result() is None
    assert client.poll_ready() is None  # stale control from the saved trial
    write(directory, 'stim_control.json', {'state': 'paused', 'experiment_index': 2})
    assert client.poll_ready() is None
    write(directory, 'stim_control.json', {'state': 'trial', 'experiment_index': 2})
    assert client.poll_ready() == 2


@pytest.mark.parametrize('slots,target', [
    (['x'] * 9, 0), (['x'] + [None] * 7, 0), ([''] + [None] * 8, 0),
    (['  '] + [None] * 8, 0), (['x'] + [None] * 8, 1),
    (['x'] + [None] * 8, True), (['x'] + [None] * 8, 9),
    ('123456789', 0), (None, 0), ([1] + [None] * 8, 0),
])
def test_invalid_mapping_never_sends(session, slots, target):
    _, _, markers, client = session
    with pytest.raises(ProtocolError):
        client.start_trial(1, slots, target)
    assert not markers


def test_invalid_order_and_timestamps_do_not_emit_markers(session):
    _, _, markers, client = session
    with pytest.raises(ProtocolError):
        client.flash_on(0)
    client.start_trial(1, ['x'] + [None] * 8, 0, 10.0)
    with pytest.raises(ProtocolError):
        client.start_trial(1, ['x'] + [None] * 8, 0)
    with pytest.raises(ProtocolError):
        client.flash_off(0)
    with pytest.raises(ProtocolError):
        client.flash_on(0, float('nan'))
    with pytest.raises(ProtocolError):
        client.flash_on(0, 9.0)
    client.flash_on(0, 11.0)
    for action in (lambda: client.flash_on(1), lambda: client.flash_off(1), client.end_trial):
        with pytest.raises(ProtocolError):
            action()
    client.flash_off(0, 12.0)
    client.end_trial(13.0)
    with pytest.raises(ProtocolError):
        client.end_trial()
    assert len(markers) == 4


@pytest.mark.parametrize('status,winner', [('decision', 8), ('insufficient_evidence', None), ('interrupted', None)])
def test_background_and_non_decisions_never_select_object(session, status, winner):
    directory, _, _, client = session
    client.start_trial(1, ['x'] + [None] * 8, 0)
    client.end_trial()
    write(directory, 'trial_001/result.json', {'trial': 1, 'target': 0, 'winner': winner, 'status': status})
    selection = client.poll_result()
    assert selection.object_id is None
    if status == 'interrupted':
        assert client.poll_ready() is None and client.status == 'aborted'


@pytest.mark.parametrize('result', [
    {'trial': 2, 'target': 0, 'winner': 0, 'status': 'decision'},
    {'trial': 1, 'target': 1, 'winner': 0, 'status': 'decision'},
    {'trial': True, 'target': 0, 'winner': 0, 'status': 'decision'},
    {'trial': 1, 'target': 0, 'winner': True, 'status': 'decision'},
    {'trial': 1, 'target': 0, 'winner': 9, 'status': 'decision'},
])
def test_result_is_pinned_and_invalid_winner_is_rejected(session, result):
    directory, _, _, client = session
    client.start_trial(1, ['x'] + [None] * 8, 0)
    client.end_trial()
    write(directory, 'trial_001/result.json', result)
    with pytest.raises(ProtocolError):
        client.poll_result()


def test_partial_files_are_nonblocking_and_result_can_arrive_after_done(session):
    directory, meta, _, client = session
    (directory / 'stim_control.json').write_text('{', encoding='utf-8')
    assert client.poll_ready() is None
    with pytest.raises(NotReady):
        client.start_trial(1, ['x'] + [None] * 8, 0)
    write(directory, 'stim_control.json', {'state': 'trial', 'experiment_index': 1})
    client.start_trial(1, ['x'] + [None] * 8, 0)
    client.end_trial()
    write(directory, 'stim_control.json', {'state': 'done'})
    assert client.poll_result() is None and client.status == 'ending'
    write(directory, 'trial_001/result.json', {'trial': 1, 'target': 0, 'winner': None, 'status': 'interrupted'})
    assert client.poll_result().status == 'interrupted'
    assert client.status == 'aborted'


def test_remote_abort_stops_markers_and_still_returns_interrupted_trial(session):
    directory, meta, markers, client = session
    client.start_trial(1, ['x'] + [None] * 8, 0)
    write(directory, 'stim_control.json', {'state': 'done'})
    with pytest.raises(SessionEnded):
        client.flash_on(0)
    write(directory, 'trial_001/result.json', {'trial': 1, 'target': 0, 'winner': None, 'status': 'interrupted'})
    assert client.poll_result().status == 'interrupted'
    assert len(markers) == 1


@pytest.mark.parametrize('mode,camera,name', [('builtin', False, 'UniqueVRMarkers'), ('external', True, 'UniqueVRMarkers'), ('external', False, 'Different')])
def test_session_binding_rejects_other_mode_or_outlet(session, mode, camera, name):
    directory, meta, _, client = session
    meta['stimulus'].update(mode=mode, marker_stream=name)
    meta['plan']['camera_cards'] = camera
    write(directory, 'session.json', meta)
    with pytest.raises(ProtocolError):
        client.poll_ready()


def test_legacy_metadata_and_completed_session(session):
    directory, meta, _, client = session
    del meta['stimulus']['marker_stream']
    write(directory, 'session.json', meta)
    assert client.poll_ready() == 1
    meta.update(recording_complete=True, protocol_complete=True, finished_utc='finished')
    write(directory, 'session.json', meta)
    assert client.poll_ready() is None and client.status == 'completed'
    with pytest.raises(SessionEnded):
        client.start_trial(1, ['x'] + [None] * 8, 0)


def test_sdk_and_injected_sender_do_not_import_pylsl(session, monkeypatch):
    _, _, _, client = session
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == 'pylsl':
            raise AssertionError('Must not import pylsl for injected transport')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    LazyLSLPublisher('UniqueVRMarkers')
    client.open()
    client.start_trial(1, ['x'] + [None] * 8, 0)


def test_transport_failure_is_not_retried_implicitly(session):
    directory, _, _, _ = session
    def broken(value, timestamp):
        raise OSError('transport failed')
    client = VRP300Client(directory, 'UniqueVRMarkers', broken)
    with pytest.raises(OSError):
        client.start_trial(1, ['x'] + [None] * 8, 0)
    with pytest.raises(SessionEnded):
        client.start_trial(1, ['x'] + [None] * 8, 0)


def test_publisher_name_mismatch_rejected_without_opening_network(tmp_path):
    with pytest.raises(ProtocolError, match='Publisher stream name'):
        VRP300Client(tmp_path, 'UniqueVRMarkers', LazyLSLPublisher('OtherMarkers'))
