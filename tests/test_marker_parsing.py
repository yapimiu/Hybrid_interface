"""Pure helpers for stimulus keys and tile ids (no hardware, no Qt, no network)."""
import pytest

from p300_analysis.marker_parsing import (decode_stim_tile_id, stim_key_sort_key,
                                          stim_key_to_tile_digit)


@pytest.mark.parametrize('raw_id, expected', [
    (100, 0),
    (108, 8),
    (104, 4),
    (0, 0),
    (8, 8),
])
def test_decode_stim_tile_id_accepts_new_and_legacy_ranges(raw_id, expected):
    assert decode_stim_tile_id(raw_id) == expected


@pytest.mark.parametrize('raw_id', [-1, -100, 9, 99, 109, 200])
def test_decode_stim_tile_id_rejects_negative_and_out_of_range(raw_id):
    assert decode_stim_tile_id(raw_id) is None


def test_stim_key_sort_key_orders_by_embedded_number_not_lexically():
    keys = ['стимул_10', 'стимул_2', 'стимул_0', 'стимул_1']
    assert sorted(keys, key=stim_key_sort_key) == ['стимул_0', 'стимул_1', 'стимул_2', 'стимул_10']
    assert stim_key_sort_key('стимул_10') == (10, 'стимул_10')


def test_stim_key_sort_key_puts_keys_without_digits_last():
    assert stim_key_sort_key('no_digits') == (10**9, 'no_digits')
    ordered = sorted(['zzz', 'стимул_8', 'abc'], key=stim_key_sort_key)
    assert ordered[0] == 'стимул_8'
    assert ordered[1:] == ['abc', 'zzz']


@pytest.mark.parametrize('stim_key, expected', [
    ('стимул_3', 3),
    ('object_7_flash_12', 7),
    ('5', 5),
    ('a1b22c', 1),
    ('нет_цифр', -1),
    ('', -1),
])
def test_stim_key_to_tile_digit_extracts_first_number_or_minus_one(stim_key, expected):
    assert stim_key_to_tile_digit(stim_key) == expected
