"""Подпись фотодиода в свободном поле полноэкранного окна PsychoPy."""
import json
import time


def _label_layout(size, grid_width):
    width, height = size
    side, top = (width - grid_width) / 2, (height - grid_width) / 2
    # При узком боковом поле поворачиваем подпись вдоль края экрана.
    if max(side, top) < 30:
        return None
    if top > side:
        return (0, (height - top) / 2), 0, width - 32, top - 8
    pos = ((width - side) / 2, 0)
    if side < 220:
        return pos, 90, height - 32, side - 8
    return pos, 0, side - 24, height - 32


def install_photodiode_overlay(gui, live_path):
    """Вызов в дочернем процессе после загрузки gui.gui из runtime."""
    class OpticalStimulusApp(gui.StimulusApp):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            cfg = gui.config
            n = self.grid.size
            grid_width = (n * cfg.TILE_SIZE_PX + (n - 1) * cfg.TILE_SPACING_PX) * cfg.TILE_DISPLAY_SCALE
            layout = _label_layout(self.win.size, grid_width)
            self._sensor_label = None
            if layout:
                pos, angle, width, self._label_space = layout
                self._sensor_label = gui.visual.TextStim(
                    self.win, text='', pos=pos, ori=angle, height=min(22, self._label_space * .7),
                    wrapWidth=width, color='white', autoLog=False)
            self._sensor_trial = None
            self._next_sensor_read = 0.

        def _apply_stim_control_meta(self, cmd):
            super()._apply_stim_control_meta(cmd)
            label = self._sensor_label
            if label is None:
                return
            trial = self._overlay_exp_index if cmd and cmd.get('state') == 'trial' else None
            if trial != self._sensor_trial:
                self._sensor_trial = trial
                label.autoDraw = False
            now = time.monotonic()
            if not trial or now < self._next_sensor_read:
                return
            self._next_sensor_read = now + .2
            try:
                data = json.loads(live_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                data = None
            text = data.get('text') if isinstance(data, dict) and data.get('trial') == trial else None
            if not isinstance(text, str) or not text:
                if label.autoDraw:
                    label.autoDraw = False
                return
            if text != label.text:
                label.text = text
            fits = label.boundingBox[1] <= self._label_space and label.boundingBox[0] <= label.wrapWidth
            if fits != label.autoDraw:
                label.autoDraw = fits

    gui.StimulusApp = OpticalStimulusApp
