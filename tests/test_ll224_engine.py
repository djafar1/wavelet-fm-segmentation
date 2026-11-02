"""Optional LL224 components keep optimizer coverage and checkpoint semantics explicit."""
from copy import deepcopy

import pytest
from torch import nn

from engine import optimizer_for, read_checkpoint
from test_execution import fixture_config, make_model


def test_readout_uses_existing_detail_learning_rate(tmp_path):
    config = fixture_config(tmp_path, method="baseline")
    modules = {name: nn.Linear(2, 2) for name in
               ("backbone", "lf_projection", "detail_encoder", "fusion", "decoder", "detail_readout")}
    model = nn.Module()
    for name, module in modules.items():
        model.add_module(name, module)
    config["training"]["component_lrs"]["detail_encoder"] = 0.0003
    optimizer = optimizer_for(model, config)
    group = next(g for g in optimizer.param_groups if g["name"] == "detail_encoder")
    assert group["lr"] == 0.0003
    assert {id(p) for p in group["params"]} == {
        id(p) for name in ("detail_encoder", "detail_readout") for p in modules[name].parameters()}
    assert len(optimizer.param_groups) == 5
    assert sum(len(g["params"]) for g in optimizer.param_groups) == len(list(model.parameters()))


def test_disabled_readout_preserves_optimizer_group_membership(tmp_path):
    config = fixture_config(tmp_path, method="baseline")
    model = make_model(config)
    groups = optimizer_for(model, config).param_groups
    assert [g["name"] for g in groups] == ["backbone", "lf_projection", "decoder"]
    assert model.detail_readout is None


@pytest.mark.parametrize("changed", ["decoder_grid_policy", "detail_readout"])
def test_semantic_policy_mismatch_rejected_without_config_argument(tmp_path, changed):
    config = fixture_config(tmp_path, method="baseline")
    model = make_model(config)
    state = dict(config=deepcopy(config), model_metadata=model.metadata(), model=model.state_dict())
    if changed == "decoder_grid_policy":
        model.decoder.grid_policy = "working_relative"
        message = "Decoder grid policy"
    else:
        model.detail_readout_kind = "fine_context"
        message = "Detail readout"
    with pytest.raises(ValueError, match=message):
        read_checkpoint(tmp_path/"unused.pt", model, state=state)
