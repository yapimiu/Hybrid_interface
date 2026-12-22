"""Проверка 100-мс вспышек по сырым сегментам, уже выровненным анализатором."""
import numpy as np


def analyze_photodiode(run, channel, expected=None, *, preview=False):
    """Определить плитку по отдельному каналу до фильтрации, CAR и выбора ROI.

    Пороги — эвристики для проверки оптического сигнала. Значение expected
    используется только для сверки с фактическим положением датчика.
    """
    counts = {str(i): 0 for i in range(9)}
    scores = dict.fromkeys(counts)
    result = {'channel_0idx': channel, 'expected': expected, 'tile': None, 'matches': None,
              'status': 'insufficient_evidence', 'counts': counts, 'scores_uv': scores}
    time = np.asarray(run.get('epoch_time_ms', []), dtype=float)
    # Таймер анализатора опрашивает маркеры раз в 50 мс. Первая вспышка может
    # начаться до нуля эпохи, поэтому берём середины паузы и вспышки (по 100 мс).
    before = np.flatnonzero((-80 <= time) & (time < -40))
    during = np.flatnonzero((20 <= time) & (time < 60))
    if min(before.size, during.size) < 2:
        return {**result, 'reason': 'Слишком мало отсчётов до или во время вспышки'}

    indices = np.concatenate((before, during))
    groups = {f'стимул_{i}': [] for i in range(9)}
    for segment in run.get('epoch_segments', []):
        group = groups.get(segment.get('stim_key'))
        rows = segment.get('eeg_samples', [])
        if group is None or len(rows) != time.size or channel < 0:
            continue
        try:
            values = np.asarray([rows[i][channel] for i in indices], dtype=float)
        except (IndexError, TypeError, ValueError):
            continue
        if np.isfinite(values).all():
            group.append(values)

    # Медианы по времени подавляют одиночные выбросы, по вспышкам — случайные помехи.
    deltas, noise = {}, {}
    for tile, flashes in enumerate(groups.values()):
        counts[str(tile)] = len(flashes)
        if not flashes:
            continue
        dark, light = np.split(np.asarray(flashes), [before.size], axis=1)
        dark_level = np.median(dark, axis=1)
        light_level = np.median(light, axis=1)
        deltas[tile] = light_level - dark_level
        scores[str(tile)] = abs(float(np.median(deltas[tile])))
        noise[tile] = max(np.median(np.abs(dark - dark_level[:, None])),
                          np.median(np.abs(light - light_level[:, None])))

    minimum = 2 if preview else 5
    if min(counts.values()) < minimum:
        return {**result, 'reason': f'Нужно минимум {minimum} пригодных вспышек каждой из 9 плиток'}

    tile = max(deltas, key=lambda i: scores[str(i)])
    peak, second = sorted(scores.values(), reverse=True)[:2]
    background = np.median(np.abs(np.concatenate([d for i, d in deltas.items() if i != tile])))
    if peak <= max(1e-9, 2 * second, 6 * background, 6 * noise[tile]):
        return {**result, 'reason': 'Отклик фотодиода неотличим от шума или других плиток'}

    # И для инвертированного датчика знак должен быть устойчивым.
    response = deltas[tile] * np.sign(np.median(deltas[tile]))
    if np.mean(response >= peak / 2) < .8:
        return {**result, 'reason': 'Отклик фотодиода нестабилен от вспышки к вспышке'}
    return {**result, 'status': 'detected', 'tile': tile, 'reason': 'Устойчивый отклик фотодиода',
            'matches': tile == expected if expected is not None else None}


def preview_photodiode(run, channel):
    sensor = analyze_photodiode(run, channel, preview=True)
    count = min(sensor['counts'].values())
    if sensor['tile'] is not None:
        text = f'Фотодиод · плитка {sensor["tile"]} (предварительно)'
    elif count < 2:
        text = f'Фотодиод · сбор данных {count}/2'
    else:
        text = 'Фотодиод · нет устойчивого отклика'
    return {**sensor, 'text': text}
