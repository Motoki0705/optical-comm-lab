"""Contract tests for the shared equalizer base class and registry."""

from dataclasses import dataclass

import pytest
import torch

from optical_comm.models.base import ContextSpec, Equalizer, OpCount
from optical_comm.models.registry import available_models, build_config, register_model


@dataclass(frozen=True)
class _ToyConfig:
    left: int = 2
    right: int = 1
    scale: float = 0.5


class _ToyDistortion(Equalizer):
    output_mode = "distortion"

    def __init__(self, cfg: _ToyConfig):
        super().__init__()
        self.cfg = cfg
        self.weight = torch.nn.Parameter(torch.tensor(cfg.scale))

    def context_spec(self) -> ContextSpec:
        return ContextSpec(self.cfg.left, 1, self.cfg.right)

    def forward_raw(self, x):
        centre = x[:, self.cfg.left : self.cfg.left + 1, :]
        return self.weight * centre

    def op_count(self) -> OpCount:
        return OpCount(4.0, 4.0, 8.0, 1, 1)


def test_context_spec_validation_and_length():
    spec = ContextSpec(3, 4, 5)
    assert spec.length == 12 and spec.lookahead == 5
    with pytest.raises(ValueError):
        ContextSpec(-1, 1, 0)
    with pytest.raises(ValueError):
        ContextSpec(0, 0, 0)
    with pytest.raises(TypeError):
        ContextSpec(1.0, 1, 1)  # type: ignore[arg-type]


def test_distortion_mode_subtracts_estimate_from_received_block():
    model = _ToyDistortion(_ToyConfig())
    x = torch.randn(5, 4, 4)
    y = model(x)
    assert torch.allclose(y, x[:, 2:3, :] * 0.5)


def test_forward_rejects_wrong_window_length():
    model = _ToyDistortion(_ToyConfig())
    with pytest.raises(ValueError):
        model(torch.randn(2, 5, 4))


def test_op_count_per_symbol():
    oc = OpCount(
        real_mults_theoretical=100.0, real_mults_executed=160.0, flops=320.0, params=7, out=4
    )
    per = oc.per_symbol()
    assert per == {"rmps_theoretical": 25.0, "rmps_executed": 40.0, "flops_per_symbol": 80.0}


def test_registry_rejects_unknown_config_keys_and_duplicates():
    register_model("_toy_contract", _ToyConfig)(_ToyDistortion)
    assert "_toy_contract" in available_models()
    assert build_config("_toy_contract", {"scale": 2.0}).scale == 2.0
    with pytest.raises(ValueError):
        build_config("_toy_contract", {"unknown": 1})

    class _Other(_ToyDistortion):
        pass

    with pytest.raises(ValueError):
        register_model("_toy_contract", _ToyConfig)(_Other)
