import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from integrations.camera_p300.run_cards import CardDisplay, StandaloneScreen, build_parser, run_trial, winner_slot


def test_trial_markers_cover_nine_fixed_slots_after_draw(monkeypatch):
    calls = []

    class Display:
        def draw(self, cards, message, highlight=None):
            calls.append(('draw', highlight))

    monkeypatch.setattr('integrations.camera_p300.run_cards.show_for', lambda *args: True)
    assert run_trial(Display(), [object(), object()], 1, 5,
                     lambda value: calls.append(('marker', value)), lambda: True, random.Random(5))
    markers = [item for kind, item in calls if kind == 'marker']
    assert markers[0] == '-1|trial_start|target=1'
    assert markers[-1] == '-2|trial_end'
    for offset in range(1, len(markers) - 1, 18):
        assert set(markers[offset:offset + 18:2]) == {f'{i}|on' for i in range(100, 109)}
    for index, (kind, value) in enumerate(calls):
        if kind == 'marker' and value.endswith('|on'):
            assert calls[index - 1] == ('draw', int(value.split('|')[0]) - 100)


def test_confirms_analyzer_pick_instead_of_cue_and_ignores_background():
    result = {'trial': 2, 'target': 0, 'status': 'decision', 'winner': 1}
    assert winner_slot(result, 2, 0, 2) == 1
    assert winner_slot(result, 3, 0, 2) is None
    assert winner_slot({**result, 'winner': 2}, 2, 0, 2) is None
    assert winner_slot({**result, 'winner': None, 'status': 'insufficient_evidence'}, 2, 0, 2) is None


def test_cli_defaults_to_standalone_and_camera_one():
    parser = build_parser()
    args = parser.parse_args(['session'])
    assert args.frontend is None and args.video is None and args.camera == 1
    args = parser.parse_args(['session', '--video', 'test.mp4', '--frontend', 'sended.py'])
    assert args.video == Path('test.mp4') and args.frontend == Path('sended.py')
    with pytest.raises(SystemExit):
        parser.parse_args(['session', '--video', 'test.mp4', '--camera', '0'])


def test_standalone_surface_is_cleared_before_first_flip():
    pygame = MagicMock()
    screen = StandaloneScreen(pygame)
    assert screen.get_surface() is pygame.display.set_mode.return_value
    pygame.display.set_mode.assert_called_once_with((1100, 800))
    screen.get_surface().fill.assert_called_once_with((25, 25, 25))
    pygame.display.flip.assert_called_once_with()


@pytest.mark.parametrize('exit_event', ['QUIT', 'ESC'])
def test_card_display_handles_quit_and_escape(exit_event):
    pygame = MagicMock()
    pygame.QUIT, pygame.KEYDOWN, pygame.K_ESCAPE = 1, 2, 27
    pygame.Rect.side_effect = lambda x, y, w, h: SimpleNamespace(x=x, y=y, width=w, height=h, bottom=y+h)
    pygame.event.get.return_value = [SimpleNamespace(type=1 if exit_event == 'QUIT' else 2, key=27)]
    screen = MagicMock()
    screen.get_surface.return_value.get_size.return_value = (1100, 800)
    display = CardDisplay(screen, pygame)
    with pytest.raises(KeyboardInterrupt):
        display.draw([], 'Waiting')


@pytest.mark.parametrize('failure', ['window', 'capture', 'model'])
def test_startup_failure_releases_resources_without_frontend_or_camera(monkeypatch, failure):
    from integrations.camera_p300 import run_cards
    pygame, cv2, ultralytics = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, 'pygame', pygame)
    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    monkeypatch.setitem(sys.modules, 'ultralytics', ultralytics)
    monkeypatch.setitem(sys.modules, 'pylsl', MagicMock())
    monkeypatch.setattr(sys, 'argv', ['run_cards.py', 'session', '--video', 'test.mp4'])
    meta = {'plan': {'camera_cards': True, 'seed': 1}, 'stimulus': {'marker_stream': 'test'}}
    monkeypatch.setattr(run_cards, 'read_json', lambda path: meta if path.name == 'session.json' else {'state': 'paused'})
    frontend = MagicMock(side_effect=AssertionError('Original frontend must be explicit'))
    monkeypatch.setattr(run_cards, 'load_windows', frontend)
    screen = MagicMock()
    if failure == 'window':
        screen.side_effect = RuntimeError('display failed')
    monkeypatch.setattr(run_cards, 'StandaloneScreen', screen)
    monkeypatch.setattr(run_cards, 'CardDisplay', MagicMock())
    cv2.VideoCapture.return_value.isOpened.return_value = failure != 'capture'
    ultralytics.YOLO.side_effect = RuntimeError('model failed')
    with pytest.raises(RuntimeError):
        run_cards.main()
    frontend.assert_not_called()
    pygame.quit.assert_called_once_with()
    if failure == 'window':
        cv2.VideoCapture.assert_not_called()
    else:
        cv2.VideoCapture.assert_called_once_with('test.mp4')
        cv2.VideoCapture.return_value.release.assert_called_once_with()
