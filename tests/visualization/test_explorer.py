"""The HTML explorer shows the numbers of the other views, at the right place."""

import io
import json
import re

import numpy as np
import pytest
from PIL import Image

from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import load_channel_config
from optical_comm.visualization import explorer
from optical_comm.visualization.link import symbols_by_distance
from optical_comm.visualization.signal import bin_centres, spectra_by_distance

TEST = load_channel_config("test_dp16qam_32gbd_3x80km")
N, GUARD = 2048, 256


def _data(page):
    return json.loads(re.search(r"^const D=(.*);$", page, re.MULTILINE).group(1))


def test_follow_agrees_with_the_distance_and_spectrum_views():
    link = ForwardLink.build(TEST, 6.0, N, "cpu")
    seeds = [np.random.SeedSequence(4, spawn_key=(i,)) for i in range(2)]
    seen = explorer.follow(link, seeds, GUARD, 1.6, 40, 64)
    error, signal = np.zeros(3), 0.0
    for seed in seeds:
        tx, symbols = symbols_by_distance(link, seed, [1, 2, 3])
        window = slice(GUARD, N - GUARD)
        signal += np.sum(np.abs(tx[:, window]) ** 2)
        error += [np.sum(np.abs(s[:, window] - tx[:, window]) ** 2) for s in symbols.values()]
    assert np.allclose(seen.snr_db, 10 * np.log10(signal / error), atol=1e-9)
    assert seen.decided == 2 * 2 * (N - 2 * GUARD)
    assert np.all(seen.density.sum(axis=(1, 2)) == seen.decided)  # nothing outside the picture
    assert np.all(np.diff(seen.snr_db) < 0) and np.all(np.diff(seen.wrong) >= 0)
    spectra = spectra_by_distance(link, seeds, range(4), 64)
    assert np.allclose(seen.psd, np.stack(list(spectra.psd.values())), rtol=1e-9)


def test_sheet_places_rows_columns_and_axes():
    density = np.zeros((2, 3, 10, 10), dtype=np.int64)
    density[1, 2, 7, 1] = 400  # Q cell 7 (upper half), I cell 1 (left)
    density[1, 2, 2, 8] = 100
    sheet = np.asarray(Image.open(io.BytesIO(explorer.density_sheet(density))))
    assert sheet.shape == (20, 30)
    assert np.argwhere(sheet).tolist() == [[10 + 2, 20 + 1], [10 + 7, 20 + 8]]
    assert sheet[12, 21] == 252 and 122 <= sheet[17, 28] <= 130  # square root


def test_page_is_self_contained_and_carries_the_numbers():
    link = ForwardLink.build(TEST, 2.0, N, "cpu")
    seeds = [np.random.SeedSequence(4)]
    seen = {p: explorer.follow(link, seeds, GUARD, 1.6, 20, 16) for p in (2.0, 3.0)}
    options = {
        "description": "</script><b>",
        "span_km": 80.0,
        "frequency_hz": bin_centres(link, 16),
        "half_band_hz": 17.6e9,
        "limit": 1.6,
        "order": 16,
    }
    page = explorer.page({c: seen for c in ("both", "ase", "kerr")}, **options)
    assert page.count("</script>") == 1
    assert not re.search(r"(src|href)=[\"']?(https?:)?//|@import|fetch\(", page)
    data = _data(page)
    assert data["description"] == "</script><b>"
    assert data["powers"] == [2.0, 3.0] and data["spans"] == 3
    assert np.allclose(data["causes"]["kerr"]["snr"][1], seen[3.0].snr_db, atol=1e-3)
    assert np.array(data["causes"]["both"]["psd"]).shape == (2, 4, 16)
    with pytest.raises(ValueError, match="same launch powers"):
        explorer.page({"both": seen, "ase": {2.0: seen[2.0]}}, **options)
