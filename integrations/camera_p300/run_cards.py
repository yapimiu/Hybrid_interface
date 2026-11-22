"""Camera cards for a local Hybrid Interface P300 experiment."""
import argparse
import importlib.util
import json
import logging
from pathlib import Path
import random
import time


LOG = logging.getLogger('camera-p300')
SLOT_COUNT = 9


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        # The archive writer can still be creating the file.
        return None


def winner_slot(result, trial, target, object_count):
    if (result.get('trial') != trial or result.get('target') != target
            or result.get('status') != 'decision'):
        return None
    winner = result.get('winner')
    return winner if type(winner) is int and 0 <= winner < object_count else None


def flash_order(repetitions, rng):
    for _ in range(repetitions):
        yield from rng.sample(range(SLOT_COUNT), SLOT_COUNT)


def record_card_event(directory, **event):
    with (directory / 'camera_cards.jsonl').open('a', encoding='utf-8') as report:
        report.write(json.dumps(event, ensure_ascii=False) + '\n')


def load_windows(source):
    spec = importlib.util.spec_from_file_location('camera_cards_frontend', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DualIndependentWindows(module.WINDOW_WIDTH, module.WINDOW_HEIGHT)


class StandaloneScreen:
    """Minimal screen adapter; no dependency on the original camera frontend."""
    def __init__(self, pygame, size=(1100, 800)):
        self.pygame = pygame
        self.surface = pygame.display.set_mode(size)
        pygame.display.set_caption('Camera cards — P300 (ESC: exit)')
        self.fill((25, 25, 25))
        self.flip()

    def get_surface(self):
        return self.surface

    def fill(self, color):
        self.surface.fill(color)

    def flip(self):
        self.pygame.display.flip()


class CardDisplay:
    def __init__(self, screen, pygame):
        self.screen, self.pygame = screen, pygame
        self.font = pygame.font.SysFont('Arial', 18)
        width, height = screen.get_surface().get_size()
        self.rects = [pygame.Rect(12 + (i % 3) * (width // 3), 52 + (i // 3) * ((height - 60) // 3),
                                 width // 3 - 24, (height - 60) // 3 - 10)
                      for i in range(SLOT_COUNT)]

    def draw(self, cards, message, highlight=None):
        self.screen.fill((25, 25, 25))
        surface = self.screen.get_surface()
        surface.blit(self.font.render(message, True, (245, 245, 245)), (12, 12))
        for index, rect in enumerate(self.rects):
            color = (255, 230, 0) if index == highlight else (90, 90, 90)
            self.pygame.draw.rect(surface, color, rect, 6 if index == highlight else 2)
            if index < len(cards):
                image, _ = cards[index]
                scaled = self.pygame.transform.smoothscale(image, (rect.width - 16, rect.height - 36))
                surface.blit(scaled, (rect.x + 8, rect.y + 8))
            label = str(index + 1) if index < len(cards) else 'Фон'
            surface.blit(self.font.render(label, True, color), (rect.x + 8, rect.bottom - 25))
        self.screen.flip()
        for event in self.pygame.event.get():
            if (event.type == self.pygame.QUIT or
                    (event.type == self.pygame.KEYDOWN and event.key == self.pygame.K_ESCAPE)):
                raise KeyboardInterrupt


def capture_cards(capture, model, cv2, pygame):
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError('Источник не передаёт кадры: проверьте --camera или окончание --video')
    cards = []
    for result in model.track(frame, persist=True, verbose=False):
        if result.boxes is None or result.boxes.id is None:
            continue
        for box, identity in zip(result.boxes, result.boxes.id.int().cpu().tolist()):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                cards.append((pygame.surfarray.make_surface(rgb.swapaxes(0, 1)), identity))
    return sorted(cards, key=lambda card: card[1])[:SLOT_COUNT]


def show_for(display, cards, message, seconds, active, highlight=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not active():
            return False
        display.draw(cards, message, highlight)
        time.sleep(.015)
    return True


def run_trial(display, cards, target, repetitions, send, active, rng):
    if not show_for(display, cards, f'Цель — карточка {target + 1}', 1.5, active, target):
        return False
    display.draw(cards, 'Считайте подсветки целевой карточки')
    send(f'-1|trial_start|target={target}')
    if not show_for(display, cards, 'Считайте подсветки целевой карточки', .4, active):
        return False
    for slot in flash_order(repetitions, rng):
        if not active():
            return False
        display.draw(cards, 'Считайте подсветки целевой карточки', slot)
        send(f'{100 + slot}|on')
        if not show_for(display, cards, 'Считайте подсветки целевой карточки', .12, active, slot):
            return False
        display.draw(cards, 'Считайте подсветки целевой карточки')
        send(f'{100 + slot}|off')
        if not show_for(display, cards, 'Считайте подсветки целевой карточки', .22, active):
            return False
    send('-2|trial_end')
    return True


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='Папка текущего эксперимента')
    parser.add_argument('--frontend', type=Path, help='Необязательно: явно использовать исходный sended.py вместо встроенного окна')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--camera', type=int, default=1, help='Индекс камеры (по умолчанию 1)')
    source.add_argument('--video', type=Path, help='Видеофайл вместо камеры')
    parser.add_argument('--weights', default='yolov8s.pt')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    meta = read_json(args.session / 'session.json')
    if not meta or not meta.get('plan', {}).get('camera_cards'):
        parser.error('Нужна папка текущей сессии «Карточки камеры — P300»')
    stream_name = meta['stimulus']['marker_stream']
    control_path = args.session / 'stim_control.json'
    control = read_json(control_path)
    if not control or control.get('state') != 'paused' or meta.get('recording_complete'):
        parser.error('Hybrid Interface должен ожидать поток маркеров этой сессии')

    import cv2
    import pygame
    from pylsl import StreamInfo, StreamOutlet, local_clock
    capture = None
    try:
        if args.frontend:
            screen = load_windows(args.frontend)
        else:
            pygame.init()
            screen = StandaloneScreen(pygame)
        display = CardDisplay(screen, pygame)
        display.draw([], 'Подготовка источника и модели… (ESC — выход)')
        capture = cv2.VideoCapture(str(args.video) if args.video is not None else args.camera)
        if not capture.isOpened():
            raise RuntimeError('Не удалось открыть источник: проверьте --camera или --video')
        from ultralytics import YOLO
        model = YOLO(args.weights)
        rng = random.Random(meta['plan']['seed'])
        trial = 1
        while True:
            if (read_json(control_path) or {}).get('state') == 'done':
                return
            cards = capture_cards(capture, model, cv2, pygame)
            display.draw(cards, 'Поиск минимум двух предметов в видео' if args.video is not None
                         else 'Покажите камере минимум два предмета')
            if len(cards) >= 2:
                break
        # Pin this process to a single freshly prepared session.
        with (args.session / 'camera_cards.started').open('x', encoding='utf-8') as claim:
            claim.write(stream_name + '\n')
        outlet = StreamOutlet(StreamInfo(stream_name, 'Markers', 1, 0, 'string', stream_name))
        LOG.info('Опубликован поток %s', stream_name)

        def send(value):
            outlet.push_sample([value], local_clock())

        while trial <= meta['plan']['trials']:
            control = read_json(control_path) or {}
            if control.get('state') == 'done':
                return
            if control.get('state') != 'trial' or control.get('experiment_index') != trial:
                display.draw(cards, 'Ожидание готовности Hybrid Interface')
                time.sleep(.05)
                continue
            # The cards and their tracking IDs stay fixed throughout this trial.
            target = rng.randrange(len(cards))
            LOG.info('Проба %s, заданная карточка %s', trial, target + 1)
            record_card_event(args.session, event='start', trial=trial, target=target,
                              slot_track_ids=[identity for _, identity in cards])

            def active():
                return (read_json(control_path) or {}).get('state') != 'done'

            if not run_trial(display, cards, target, meta['plan']['repetitions'], send, active, rng):
                return
            result_path = args.session / f'trial_{trial:03d}' / 'result.json'
            deadline = time.monotonic() + 30
            while (result := read_json(result_path)) is None and time.monotonic() < deadline:
                display.draw(cards, 'Ожидание результата P300')
                time.sleep(.05)
            if result is None:
                raise RuntimeError('Результат P300 не получен. Проверьте журнал Hybrid Interface')
            selected = winner_slot(result, trial, target, len(cards))
            record_card_event(args.session, event='result', trial=trial, target=target,
                              selected_slot=selected, status=result.get('status'))
            if selected is None:
                message = 'Карточка не подтверждена'
            else:
                message = f'Выбрана карточка {selected + 1}. Цель — {target + 1}'
            LOG.info('Проба %s: %s', trial, message)
            show_for(display, cards, message, 2, lambda: True, selected)
            if result.get('status') == 'interrupted' or not active():
                return
            trial += 1
        show_for(display, cards, 'Серия завершена', 2, lambda: True)
    finally:
        if capture is not None:
            capture.release()
        pygame.quit()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
