"""Nonblocking, renderer-independent adapter for Hybrid Interface external P300.

Call open() to publish the outlet before polling readiness. Render frames yourself,
then send markers with timestamps from the SAME LSL clock (never engine time).
Missing marker_stream metadata is supported for older archives: the operator must
select this client's exact stream name in Hybrid Interface before starting.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional
import uuid


class ProtocolError(ValueError):
    """Invalid session, marker order, slot mapping or result."""


class NotReady(RuntimeError):
    """Control files are incomplete or the host is not ready; poll again."""


class SessionEnded(RuntimeError):
    """The session has stopped; no further markers may be sent."""


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(value, dict):
        raise ProtocolError('Expected a JSON object')
    return value


class LazyLSLPublisher:
    """Optional pylsl transport; importing this SDK never opens a network stream."""
    def __init__(self, stream_name):
        self.stream_name = stream_name
        self._outlet = None

    def open(self):
        if self._outlet is None:
            from pylsl import StreamInfo, StreamOutlet
            self._outlet = StreamOutlet(StreamInfo(self.stream_name, 'Markers', 1, 0, 'string',
                                                   'vr-p300-' + uuid.uuid4().hex))

    def __call__(self, value, timestamp=None):
        self.open()
        from pylsl import local_clock
        self._outlet.push_sample([value], local_clock() if timestamp is None else timestamp)

    def close(self):
        self._outlet = None


@dataclass(frozen=True)
class Selection:
    trial: int
    target_slot: int
    winner_slot: Optional[int]
    object_id: Optional[str]
    status: str


class VRP300Client:
    def __init__(self, session_dir, stream_name, sender=None):
        if not isinstance(stream_name, str) or not stream_name.strip():
            raise ProtocolError('A unique nonempty marker stream name is required')
        if isinstance(sender, LazyLSLPublisher) and sender.stream_name != stream_name:
            raise ProtocolError('Publisher stream name differs from this client')
        self.directory = Path(session_dir).resolve()
        self.stream_name = stream_name
        self._sender = sender if sender is not None else LazyLSLPublisher(stream_name)
        self.status = 'waiting'
        self._identity = None
        self._next_trial = 1
        self._trial = None
        self._slots = ()
        self._target = None
        self._flash = None
        self._ended_trial = False
        self._closed = False
        self._broken = False
        self._aborted = False
        self._last_timestamp = None

    def _refresh(self):
        if self._closed or self._broken:
            raise SessionEnded('Client is closed or a marker send failed')
        meta = _read_json(self.directory / 'session.json')
        control = _read_json(self.directory / 'stim_control.json')
        if meta is None:
            self.status = 'waiting'
            return None, control
        if (meta.get('schema') != 'hybrid-bci-session/v1'
                or not isinstance(meta.get('stimulus'), dict)
                or meta['stimulus'].get('mode') != 'external'
                or not isinstance(meta.get('plan'), dict)
                or meta['plan'].get('camera_cards')):
            raise ProtocolError('Bind an external, non-camera Hybrid Interface session')
        configured = meta['stimulus'].get('marker_stream')
        if configured is not None and configured != self.stream_name:
            raise ProtocolError('Session marker stream differs from this client')
        identity = meta.get('started_utc')
        if not isinstance(identity, str) or not identity:
            raise ProtocolError('Session started_utc is missing')
        if self._identity is not None and identity != self._identity:
            raise ProtocolError('Session metadata was replaced')
        self._identity = identity
        if meta.get('finished_utc') or meta.get('recording_complete') or meta.get('error'):
            self.status = 'completed' if meta.get('protocol_complete') and not meta.get('error') else 'aborted'
        elif control and control.get('state') == 'done':
            self.status = 'ending'
        else:
            self.status = 'active'
        if self._aborted:
            self.status = 'aborted'
        return meta, control

    def open(self):
        meta, _ = self._refresh()
        if meta is None:
            raise NotReady('Session metadata is not ready')
        if self.status in ('ending', 'completed', 'aborted'):
            raise SessionEnded(self.status)
        opener = getattr(self._sender, 'open', None)
        if opener is not None:
            opener()
        return self

    def close(self):
        self._closed = True
        closer = getattr(self._sender, 'close', None)
        if closer is not None:
            closer()

    def poll_ready(self):
        meta, control = self._refresh()
        if self._trial is not None or meta is None or control is None or self.status != 'active':
            return None
        if control.get('state') != 'trial':
            return None
        index = control.get('experiment_index')
        total = meta['plan'].get('trials')
        if type(index) is int and 1 <= index < self._next_trial:
            return None  # Result may reach disk before the control-file update.
        if type(index) is not int or index != self._next_trial:
            raise ProtocolError('Unexpected trial index; do not attach midway through a protocol')
        if type(total) is not int or not 1 <= index <= total:
            raise ProtocolError('Trial index is outside the session plan')
        return index

    @staticmethod
    def _slot(slot):
        if type(slot) is not int or not 0 <= slot < 9:
            raise ProtocolError('Slots are integer indices 0..8')
        return slot

    def _send(self, value, timestamp):
        if timestamp is not None:
            if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
                raise ProtocolError('Timestamp must be finite LSL clock seconds')
            if self._last_timestamp is not None and timestamp < self._last_timestamp:
                raise ProtocolError('Marker timestamps must not go backwards')
        try:
            self._sender(value, timestamp)
        except Exception:
            self._broken = True  # Delivery is uncertain; never replay automatically.
            raise
        if timestamp is not None:
            self._last_timestamp = timestamp

    def _require_trial(self):
        if self._trial is None or self._ended_trial:
            raise ProtocolError('No active trial')
        meta, control = self._refresh()
        if self.status in ('ending', 'completed', 'aborted'):
            raise SessionEnded(self.status)
        if meta is None or control is None:
            raise NotReady('Control files are being updated')
        if (control.get('state') != 'trial' or type(control.get('experiment_index')) is not int
                or control['experiment_index'] != self._trial):
            raise ProtocolError('Host no longer accepts markers for this trial')

    def start_trial(self, trial, slots, target_slot, timestamp=None):
        if self._trial is not None:
            raise ProtocolError('Consume the previous result before starting another trial')
        target_slot = self._slot(target_slot)
        if isinstance(slots, (str, bytes)):
            raise ProtocolError('Supply nine slots, not a string')
        try:
            frozen = tuple(slots)
        except TypeError as exc:
            raise ProtocolError('Supply nine slots') from exc
        if len(frozen) != 9 or any(item is not None and (not isinstance(item, str) or not item.strip()) for item in frozen):
            raise ProtocolError('Supply nine stable nonempty object IDs or None background slots')
        real = [item for item in frozen if item is not None]
        if len(set(real)) != len(real) or frozen[target_slot] is None:
            raise ProtocolError('Object IDs must be unique and the cue target must be a real object')
        ready = self.poll_ready()
        if self.status in ('ending', 'completed', 'aborted'):
            raise SessionEnded(self.status)
        if ready is None:
            raise NotReady('Wait for exact trial readiness')
        if type(trial) is not int or trial != ready:
            raise ProtocolError('Trial does not match host readiness')
        self._send(f'-1|trial_start|target={target_slot}', timestamp)
        self._trial, self._slots, self._target = trial, frozen, target_slot
        self._ended_trial = False

    def flash_on(self, slot, timestamp=None):
        slot = self._slot(slot)
        self._require_trial()
        if self._flash is not None:
            raise ProtocolError('Turn off the previous flash first')
        self._send(f'{100 + slot}|on', timestamp)
        self._flash = slot

    def flash_off(self, slot, timestamp=None):
        slot = self._slot(slot)
        self._require_trial()
        if self._flash != slot:
            raise ProtocolError('Flash off must match the active slot')
        self._send(f'{100 + slot}|off', timestamp)
        self._flash = None

    def end_trial(self, timestamp=None):
        self._require_trial()
        if self._flash is not None:
            raise ProtocolError('Turn off the final flash before ending the trial')
        self._send('-2|trial_end', timestamp)
        self._ended_trial = True

    def poll_result(self):
        meta, _ = self._refresh()
        if (self._trial is None or meta is None
                or (not self._ended_trial and self.status not in ('ending', 'completed', 'aborted'))):
            return None
        result = _read_json(self.directory / f'trial_{self._trial:03d}' / 'result.json')
        if result is None:
            if meta.get('recording_complete'):
                raise ProtocolError('Closed session is missing the pending trial result')
            return None
        if (type(result.get('trial')) is not int or result['trial'] != self._trial
                or type(result.get('target')) is not int or result['target'] != self._target):
            raise ProtocolError('Result trial/target differs from the frozen trial')
        status = result.get('status')
        if status not in ('decision', 'insufficient_evidence', 'interrupted'):
            raise ProtocolError('Unknown result status')
        winner = result.get('winner') if status == 'decision' else None
        if status == 'decision':
            self._slot(winner)
        selection = Selection(self._trial, self._target, winner,
                              self._slots[winner] if winner is not None else None, status)
        self._next_trial += 1
        self._trial = None
        if status == 'interrupted':
            self._aborted = True
            self.status = 'aborted'
        return selection
