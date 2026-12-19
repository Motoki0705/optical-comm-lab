"""Channel configuration loading, strictness, derived quantities and hashing."""

import math

import pytest
import yaml

from optical_comm.simulation.config import CHANNEL_CONFIG_DIR, ChannelConfig, load_channel_config

COMMON = "sc_dp16qam_32gbd_20x80km"
TEST = "test_dp16qam_32gbd_3x80km"


def _write(tmp_path, data, name="channel.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


def test_load_by_name_and_path_agree():
    by_name = load_channel_config(COMMON)
    by_path = load_channel_config(CHANNEL_CONFIG_DIR / f"{COMMON}.yaml")
    assert by_name == by_path
    assert by_name.name == COMMON


def test_round_trip_and_hash_stability(tmp_path):
    channel = load_channel_config(COMMON)
    assert ChannelConfig.from_dict(channel.to_dict()) == channel
    data = channel.to_dict()
    data["fiber"]["span_length_km"] = 80  # int instead of float: same physics, same hash
    data["name"] = "renamed"
    data["description"] = "other text"
    reordered = {key: data[key] for key in reversed(list(data))}
    assert load_channel_config(_write(tmp_path, reordered)).config_hash() == channel.config_hash()
    changed = channel.with_overrides({"fiber": {"gamma_per_w_km": 1.31}})
    assert changed.config_hash() != channel.config_hash()
    assert len(channel.config_hash()) == 64


def test_derived_si_quantities():
    channel = load_channel_config(COMMON)
    assert channel.beta2 == pytest.approx(-21.6826e-27, rel=1e-4)  # s^2/m
    assert channel.alpha == pytest.approx(0.2 * math.log(10) / 10 / 1e3)
    assert channel.span_gain == pytest.approx(10**1.6)
    assert channel.link_length == pytest.approx(1.6e6)
    assert channel.link_dispersion_ps_per_nm == pytest.approx(27200.0)
    assert channel.cd_memory_symbols() == pytest.approx(245.5, abs=0.1)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("fiber", "pmd_ps_per_sqrt_km", 0.1),
        ("signal", "laser_linewidth_hz", 100e3),
        ("signal", "frequency_offset_hz", 1e9),
    ],
)
def test_unmodelled_impairments_raise(tmp_path, section, key, value):
    data = load_channel_config(TEST).to_dict()
    data[section][key] = value
    with pytest.raises(ValueError, match="not modelled"):
        load_channel_config(_write(tmp_path, data))
    data[section][key] = 0.0  # an explicit zero is accepted and has no effect
    assert load_channel_config(_write(tmp_path, data)) == load_channel_config(TEST)


def test_unknown_and_missing_keys_raise(tmp_path):
    data = load_channel_config(TEST).to_dict()
    data["fiber"]["spans"] = 3
    with pytest.raises(ValueError, match="unknown"):
        load_channel_config(_write(tmp_path, data))
    data = load_channel_config(TEST).to_dict()
    del data["ssfm"]["max_step_km"]
    with pytest.raises(ValueError, match="missing"):
        load_channel_config(_write(tmp_path, data))
    with pytest.raises(ValueError):
        load_channel_config(TEST).with_overrides({"fiber": {"no_such_field": 1}})


@pytest.mark.parametrize(
    "overrides",
    [
        {"signal": {"modulation_order": 8}},
        {"signal": {"sps_store": 1}},
        {"signal": {"n_channels": 2}},
        {"signal": {"n_channels": 5, "channel_spacing_ghz": 50.0, "sps_sim": 4}},
        {"ssfm": {"precision": "float32"}},
        {"amplifier": {"noise_figure_db": -1.0}},
    ],
)
def test_invalid_values_raise(overrides):
    with pytest.raises(ValueError):
        load_channel_config(TEST).with_overrides(overrides)


# Frozen after the numerical qualification of 2026-12-19 (docs/physics/README.md). Changing the
# common channel changes every dataset built on it: update this hash only with a new qualification.
FROZEN_COMMON_HASH = "fccb27b8aa4b11167a58cabb079e0bb82902d4f55ad11ce4dae169f5c60d3d97"


def test_common_channel_is_frozen():
    assert load_channel_config(COMMON).config_hash() == FROZEN_COMMON_HASH
