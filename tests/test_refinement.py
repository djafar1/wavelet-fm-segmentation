"""Fine residual identity, geometry and delayed upstream optimization regressions."""

from copy import deepcopy
import io

import pytest
import torch
from torch import nn

from models.refinement import DetailRefinement


KINDS = ("local", "add", "concat", "hf_query", "lf_query")


@pytest.fixture(autouse=True)
def cpu_budget():
    torch.set_num_threads(2)
    torch.manual_seed(42)


def inputs():
    return (torch.randn(2, 6, 8, 12), torch.randn(2, 7, 16, 24), torch.randn(2, 9, 2, 3))


def masks():
    u = torch.zeros(2, 8, 12, dtype=torch.bool)
    h = torch.zeros(2, 16, 24, dtype=torch.bool)
    s = torch.zeros(2, 2, 3, dtype=torch.bool)
    u[0, :6, :8], h[0, :12, :16], s[0, :1, :2] = True, True, True
    return dict(valid_u=u, valid_h=h, valid_semantic=s)


@pytest.mark.parametrize("kind", KINDS)
def test_copied_shared_weights_recover_baseline_and_first_update_unlocks_upstream(kind):
    module = DetailRefinement(kind, 6, 7, 9, width=12, heads=3)
    baseline_head, refined_head = nn.Conv2d(6, 1, 1), nn.Conv2d(6, 1, 1)
    refined_head.load_state_dict(baseline_head.state_dict(), strict=True)
    u, high, semantic = (x.requires_grad_() for x in inputs())
    optimizer = torch.optim.SGD(module.parameters(), lr=.1)
    assert torch.count_nonzero(module.output_projection.weight) == 0
    assert torch.count_nonzero(module.output_projection.bias) == 0
    torch.testing.assert_close(refined_head(module(u, high, semantic)), baseline_head(u), atol=0, rtol=0)
    loss = (module(u, high, semantic) * torch.randn_like(u)).sum()
    loss.backward()
    assert module.output_projection.weight.grad.abs().sum() > 0
    assert module.output_projection.bias.grad.abs().sum() > 0
    assert torch.count_nonzero(high.grad) == 0 and torch.count_nonzero(module.gate.weight.grad) == 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    high.grad = semantic.grad = u.grad = None
    module(u, high, semantic).square().mean().backward()
    for gradient in (high.grad, module.high_projection.weight.grad, module.gate.weight.grad):
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    if module.attentive:
        assert semantic.grad.abs().sum() > 0 and module.attention.in_proj_weight.grad.abs().sum() > 0
    for parameter in module.parameters():
        assert parameter.grad is not None, "Registered parameter was not used by this variant"


@pytest.mark.parametrize("kind", KINDS)
def test_geometry_blocks_invalid_values_and_all_invalid_samples_recover_u(kind):
    module = DetailRefinement(kind, 6, 7, 9, width=12, heads=3)
    nn.init.normal_(module.output_projection.weight, std=.2)
    nn.init.constant_(module.output_projection.bias, .7)
    u, high, semantic = inputs()
    validity = masks()
    expected = module(u, high, semantic, **validity)
    changed_u, changed_h, changed_s = (x.clone() for x in (u, high, semantic))
    changed_u.permute(0, 2, 3, 1)[~validity["valid_u"]] = 1e5
    changed_h.permute(0, 2, 3, 1)[~validity["valid_h"]] = float("nan")
    changed_s.permute(0, 2, 3, 1)[~validity["valid_semantic"]] = float("nan")
    actual = module(changed_u, changed_h, changed_s, **validity)
    torch.testing.assert_close(actual.permute(0, 2, 3, 1)[validity["valid_u"]],
                               expected.permute(0, 2, 3, 1)[validity["valid_u"]], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], changed_u[1], atol=0, rtol=0)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close((expected-u).permute(0, 2, 3, 1)[~validity["valid_u"]],
                               torch.zeros_like(expected.permute(0, 2, 3, 1)[~validity["valid_u"]]), atol=0, rtol=0)


@pytest.mark.parametrize("kind", KINDS)
def test_signed_gain_zeroing_and_state_roundtrip(kind):
    module = DetailRefinement(kind, 6, 7, 9, width=12, heads=3, gated=False)
    assert not hasattr(module, "gate")
    nn.init.normal_(module.output_projection.weight, std=.2)
    u, high, semantic = inputs()
    reference = module(u, high, semantic)
    assert (reference-u).min() < 0 and (reference-u).max() > 0
    doubled = deepcopy(module)
    doubled.gain = 2
    torch.testing.assert_close(doubled(u, high, semantic)-u, 2*(reference-u), atol=3e-7, rtol=2e-5)
    doubled.gain = 0
    torch.testing.assert_close(doubled(u, high, semantic), u, atol=0, rtol=0)
    state = io.BytesIO()
    torch.save(module.state_dict(), state)
    state.seek(0)
    restored = DetailRefinement(kind, 6, 7, 9, width=12, heads=3, gated=False)
    restored.load_state_dict(torch.load(state, weights_only=True), strict=True)
    torch.testing.assert_close(restored(u, high, semantic), reference, atol=0, rtol=0)


def test_hf_queries_use_spatial_hf_and_lf_control_remains_coarse():
    u, high, semantic = inputs()
    for kind, queries, keys in (("hf_query", [8, 12], [2, 3]), ("lf_query", [2, 3], [8, 12])):
        module = DetailRefinement(kind, 6, 7, 9, width=12, heads=3)
        module(u, high, semantic)
        grids = module.last_token_grids
        assert grids["u"] == [8, 12] and grids["hf_native"] == [16, 24] and grids["hf_aligned"] == [8, 12]
        assert grids["query"] == queries and grids["key"] == keys
        assert grids["dense_score_elements_per_sample"] == 3 * 96 * 6
        assert module.metadata()["direct_hf"] is (kind == "hf_query")
        assert module.last_diagnostics is None
        module.record_diagnostics = True
        module(u, high, semantic)
        assert 0 < module.last_diagnostics["gate_min"] <= module.last_diagnostics["gate_max"] < 1


def test_hf_direct_path_survives_zero_attention_values():
    module = DetailRefinement("hf_query", 6, 7, 9, width=12, heads=3)
    nn.init.normal_(module.output_projection.weight, std=.2)
    for parameter in module.attention.parameters():
        nn.init.zeros_(parameter)
    u, high, semantic = (x.requires_grad_() for x in inputs())
    output = module(u, high, semantic)
    assert not torch.equal(output, u)
    (output-u).square().sum().backward()
    assert high.grad.abs().sum() > 0 and torch.count_nonzero(semantic.grad) == 0


def test_attention_token_bound_context_requirement_and_bf16_finiteness():
    module = DetailRefinement("hf_query", 6, 7, 9, width=12, heads=3)
    u, high, semantic = inputs()
    with pytest.raises(ValueError, match="semantic context"):
        module(u, high)
    with pytest.raises(ValueError, match="token bounds"):
        module(torch.randn(1, 6, 57, 56), torch.randn(1, 7, 57, 56), torch.randn(1, 9, 14, 14))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(module(u, high, semantic, **masks())).all()


@pytest.mark.parametrize("kind", ["hf_query", "lf_query"])
@pytest.mark.parametrize("empty", ["high", "semantic"])
def test_attention_missing_context_cannot_leak_a_trained_output_bias(kind, empty):
    module = DetailRefinement(kind, 6, 7, 9, width=12, heads=3)
    nn.init.normal_(module.output_projection.weight, std=.2)
    nn.init.constant_(module.output_projection.bias, .7)
    u, high, semantic = inputs()
    kwargs = {"valid_h": torch.ones(2, 16, 24, dtype=torch.bool),
              "valid_semantic": torch.ones(2, 2, 3, dtype=torch.bool)}
    kwargs["valid_h" if empty == "high" else "valid_semantic"][0] = False
    output = module(u, high, semantic, **kwargs)
    torch.testing.assert_close(output[0], u[0], atol=0, rtol=0)
    assert torch.isfinite(output).all() and not torch.equal(output[1], u[1])


@pytest.mark.parametrize("argument,value", [("gain", -1), ("gain", float("nan")), ("gain", True),
                                           ("gate_bias", float("inf")), ("gated", 1), ("heads", 5), ("width", 0)])
def test_invalid_refinement_options_are_rejected(argument, value):
    with pytest.raises(ValueError):
        DetailRefinement("local", 6, 7, 9, **{argument: value})
