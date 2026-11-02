import pytest
import torch
from torch.nn import functional as F

from metrics import (METRIC_CONVENTIONS, METRIC_SCHEMA_VERSION, aggregate_case_metrics, boundary_f1,
                     logits_to_labels, per_case_metrics, segmentation_loss)


TASK = {"kind": "binary", "num_classes": 1, "ignore_index": -1, "include_background": False, "threshold": 0.5, "boundary_tolerance": 0, "empty_policy": "include_both_empty"}


@pytest.mark.parametrize("kind,classes", [("binary", 1), ("multiclass", 3)])
def test_finite_loss_backward_and_ignored_gradient(kind, classes):
    task = {**TASK, "kind": kind, "num_classes": classes}
    logits = torch.randn(2, classes, 4, 5, requires_grad=True)
    target = torch.randint(0, 2 if kind == "binary" else classes, (2, 4, 5))
    target[:, 0] = -1
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[:, -1] = False
    loss = segmentation_loss(logits, target, task, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, :, 0].eq(0).all()
    assert logits.grad[:, :, -1].eq(0).all()
    assert logits.grad[:, :, 1:3].abs().sum() > 0


def test_binary_loss_matches_known_bce_and_soft_dice():
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    target = torch.tensor([[[0, 1], [0, 1]]])
    loss = segmentation_loss(logits, target, TASK)
    expected_dice = (2. + 1e-6) / (4. + 1e-6)
    assert float(loss.detach()) == pytest.approx(float(torch.log(torch.tensor(2.))) + 1 - expected_dice)


def test_multiclass_cross_entropy_and_background_switch():
    task = {**TASK, "kind": "multiclass", "num_classes": 3}
    logits = torch.tensor([[[[2., -1.]], [[0., 1.]], [[-1., 3.]]]], requires_grad=True)
    target = torch.tensor([[[0, 2]]])
    ce_only = segmentation_loss(logits, target, task, dice_weight=0)
    assert torch.allclose(ce_only, F.cross_entropy(logits, target))
    assert segmentation_loss(logits, target, task) != segmentation_loss(logits, target, {**task, "include_background": True})


def test_all_ignored_loss_zero_and_empty_case_unscored():
    logits = torch.randn(1, 1, 2, 2, requires_grad=True)
    target = torch.full((1, 2, 2), -1, dtype=torch.long)
    loss = segmentation_loss(logits, target, TASK)
    loss.backward()
    assert loss == 0
    assert logits.grad.eq(0).all()
    result = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), target[0], TASK)
    assert result["dice"] is None and result["valid_pixels"] == 0


def test_large_fp16_canvas_dice_reductions_remain_finite():
    logits = torch.zeros(1, 1, 400, 400, dtype=torch.float16, requires_grad=True)
    target = torch.ones(1, 400, 400, dtype=torch.long)
    loss = segmentation_loss(logits, target, TASK)
    assert torch.isfinite(loss) and loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("prediction,target,score", [
    ([[0, 1], [0, 1]], [[0, 1], [0, 1]], 1.),
    ([[1, 0], [1, 0]], [[0, 1], [0, 1]], 0.),
    ([[0, 0], [0, 0]], [[0, 0], [0, 0]], 1.),
    ([[0, 0], [0, 0]], [[0, 1], [0, 0]], 0.),
    ([[0, 1], [0, 0]], [[0, 0], [0, 0]], 0.),
])
def test_perfect_failed_and_empty_metrics(prediction, target, score):
    result = per_case_metrics(torch.tensor(prediction), torch.tensor(target), TASK)
    assert result["dice"] == score
    assert result["iou"] == score
    assert result["boundary_f1"] == score


def test_tiny_overlap_counts_and_ignore_regions():
    target = torch.tensor([[1, 1, -1], [0, 0, -1]])
    predicted = torch.tensor([[1, 0, 1], [1, 0, 1]])
    result = per_case_metrics(predicted, target, TASK)
    assert result["dice"] == pytest.approx(0.5)
    assert result["iou"] == pytest.approx(1 / 3)
    assert result["valid_pixels"] == 4
    target[:, -1] = -1
    predicted[:, -1] = 0
    assert per_case_metrics(predicted, target, TASK)["boundary_f1"] == result["boundary_f1"]


def test_boundary_tolerance_is_euclidean_and_empty_cases():
    target = torch.zeros(7, 7, dtype=torch.bool)
    target[2, 2] = True
    prediction = torch.zeros_like(target)
    prediction[3, 3] = True
    valid = torch.ones_like(target)
    assert boundary_f1(prediction, target, valid, 1) == 0.
    assert boundary_f1(prediction, target, valid, 2) == 1.
    assert boundary_f1(prediction, torch.zeros_like(target), valid, 2) == 0.
    assert boundary_f1(torch.zeros_like(target), torch.zeros_like(target), valid, 2) == 1.


def test_boundary_ignore_does_not_create_artificial_edges():
    # A full foreground image has only its actual outer image boundary.
    target = torch.ones(5, 5, dtype=torch.long)
    target[2, 2] = -1
    pred = torch.ones(5, 5, dtype=torch.long)
    result = per_case_metrics(pred, target, TASK)
    assert result["boundary_f1"] == 1.


def test_multiclass_macro_classes_and_binary_background():
    task = {**TASK, "kind": "multiclass", "num_classes": 3}
    target = torch.tensor([[0, 1], [2, 2]])
    prediction = torch.tensor([[0, 1], [0, 0]])
    result = per_case_metrics(prediction, target, task)
    assert result["dice"] == 0.5
    assert set(result["by_class"]) == {"1", "2"}
    assert set(per_case_metrics(prediction, target, {**task, "include_background": True})["by_class"]) == {"0", "1", "2"}
    binary = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), torch.zeros(2, 2, dtype=torch.long), {**TASK, "include_background": True})
    assert set(binary["by_class"]) == {"0", "1"}


def test_logits_threshold_and_class_validation():
    logits = torch.tensor([[[-2., 0.], [1., 3.]]])
    assert logits_to_labels(logits, TASK).tolist() == [[0, 1], [1, 1]]
    assert logits_to_labels(logits[None], TASK).shape == (1, 2, 2)
    with pytest.raises(ValueError, match="invalid class"):
        segmentation_loss(logits[None], torch.tensor([[[0, 2], [0, 1]]]), TASK)
    with pytest.raises(ValueError, match="collide"):
        logits_to_labels(logits, {**TASK, "ignore_index": 0})


def test_nonempty_view_exposes_failure_despite_many_correct_absent_classes():
    task = {**TASK, "kind": "multiclass", "num_classes": 8, "empty_policy": "exclude_both_empty"}
    target = torch.ones(2, 2, dtype=torch.long)
    result = per_case_metrics(torch.zeros_like(target), target, task)
    for metric in ("dice", "iou", "boundary_f1"):
        assert result[metric] == result[f"{metric}_nonempty"] == 0
        assert result[f"{metric}_include_empty"] == pytest.approx(6 / 7)
    assert result["eligible_pairs"] == 1
    assert result["excluded_both_empty_pairs"] == 6
    assert result["by_class"]["1"]["ground_truth_positive_pairs"] == 1
    assert result["by_class"]["2"]["dice_nonempty"] is None


def test_false_positive_negative_case_is_eligible_and_boundary_failure_not_hidden_by_ignore():
    task = {**TASK, "empty_policy": "exclude_both_empty"}
    target = torch.full((3, 3), -1, dtype=torch.long)
    target[1, 1] = 0
    prediction = torch.zeros_like(target)
    prediction[1, 1] = 1
    result = per_case_metrics(prediction, target, task)
    assert result["dice_nonempty"] == result["iou_nonempty"] == result["boundary_f1_nonempty"] == 0
    assert result["eligible_pairs"] == 1 and result["excluded_both_empty_pairs"] == 0
    assert result["negative_case_pairs"] == result["false_positive_negative_pairs"] == 1
    assert result["negative_case_fp_rate"] == 1


@pytest.mark.parametrize("policy", ["exclude_both_empty", "include_both_empty"])
def test_nonempty_regions_without_observable_boundaries_are_unscored(policy):
    task = {**TASK, "empty_policy": policy}
    target = torch.full((5, 5), -1, dtype=torch.long)
    target[1, 1], target[3, 3] = 1, 0
    prediction = torch.zeros_like(target)
    prediction[3, 3] = 1
    case = per_case_metrics(prediction, target, task)
    assert case["dice"] == case["iou"] == 0
    assert case["boundary_f1"] is None
    assert case["boundary_f1_nonempty"] is None and case["boundary_f1_include_empty"] is None
    assert case["eligible_pairs"] == 1 and case["excluded_both_empty_pairs"] == 0
    assert case["boundary_eligible_pairs"] == 0 and case["boundary_unobservable_pairs"] == 1
    assert case["by_class"]["1"]["boundary_unobservable_pairs"] == 1
    valid = target != -1
    assert boundary_f1(prediction == 1, target == 1, valid, 0) is None

    empty = torch.zeros(2, 2, dtype=torch.long)
    negative = per_case_metrics(empty, empty, task)
    failed = per_case_metrics(empty, torch.ones_like(empty), task)
    aggregate = aggregate_case_metrics([case, negative, failed], task)
    assert aggregate["boundary_f1_nonempty"] == 0
    assert aggregate["boundary_f1_include_empty"] == .5
    assert aggregate["boundary_eligible_pairs"] == 1 and aggregate["boundary_unobservable_pairs"] == 1
    assert aggregate["excluded_both_empty_pairs"] == 1


def test_correct_negative_cases_have_null_nonempty_overlap_and_zero_fp_rate():
    task = {**TASK, "kind": "multiclass", "num_classes": 4, "empty_policy": "exclude_both_empty"}
    empty = torch.zeros(2, 3, dtype=torch.long)
    case = per_case_metrics(empty, empty, task)
    aggregate = aggregate_case_metrics([case, case], task)
    assert aggregate["dice"] is None and aggregate["boundary_f1_nonempty"] is None
    assert aggregate["dice_include_empty"] == aggregate["boundary_f1_include_empty"] == 1
    assert aggregate["valid_cases"] == 2 and aggregate["nonempty_scored_cases"] == 0
    assert aggregate["eligible_pairs"] == 0 and aggregate["excluded_both_empty_pairs"] == 6
    assert aggregate["negative_case_pairs"] == 6 and aggregate["false_positive_negative_pairs"] == 0
    assert aggregate["negative_case_fp_rate"] == 0
    assert aggregate["by_class"]["3"]["negative_case_pairs"] == 2


def test_aggregate_distinguishes_ignored_and_empty_and_uses_equal_case_macros():
    task = {**TASK, "kind": "multiclass", "num_classes": 3, "empty_policy": "exclude_both_empty"}
    ignored = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), torch.full((2, 2), -1, dtype=torch.long), task)
    negative = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), torch.zeros(2, 2, dtype=torch.long), task)
    one_failed = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.long), task)
    two_classes = per_case_metrics(torch.tensor([[1, 1], [0, 0]]), torch.tensor([[1, 1], [2, 2]]), task)
    result = aggregate_case_metrics([ignored, negative, one_failed, two_classes], task)
    assert result["dice_nonempty"] == pytest.approx(0.25)  # Mean of case macros 0 and 0.5.
    assert result["dice_include_empty"] == pytest.approx(2 / 3)  # Mean of 1, 0.5, 0.5.
    assert result["cases"] == 4 and result["valid_cases"] == 3 and result["ignored_cases"] == 1
    assert result["eligible_pairs"] == 3 and result["excluded_both_empty_pairs"] == 3
    assert result["ignored_pairs"] == 2 and result["negative_case_pairs"] == 3
    assert result["by_class"]["1"]["ground_truth_positive_pairs"] == 2
    assert result["by_class"]["2"]["ground_truth_positive_pairs"] == 1
    assert result["by_class"]["2"]["ignored_pairs"] == 1
    ignored_only = aggregate_case_metrics([ignored], task)
    assert ignored_only["dice_include_empty"] is None and ignored_only["negative_case_fp_rate"] is None


def test_primary_empty_policy_is_explicit_and_cannot_mix_in_aggregation():
    empty = torch.zeros(2, 2, dtype=torch.long)
    excluded = per_case_metrics(empty, empty, {**TASK, "empty_policy": "exclude_both_empty"})
    included = per_case_metrics(empty, empty, TASK)
    assert excluded["dice"] is None and included["dice"] == 1
    assert excluded["dice_include_empty"] == included["dice_include_empty"] == 1
    assert excluded["metric_schema_version"] == METRIC_SCHEMA_VERSION
    with pytest.raises(ValueError, match="different schemas or empty policies"):
        aggregate_case_metrics([excluded, included], TASK)
    with pytest.raises(ValueError, match="empty_policy"):
        per_case_metrics(empty, empty, {**TASK, "empty_policy": "gt_empty_only"})


@pytest.mark.parametrize("prediction,target,score,positive", [
    ([[0, 1], [0, 1]], [[0, 1], [0, 1]], 1., 1),
    ([[1, 0], [1, 0]], [[0, 1], [0, 1]], 0., 1),
    ([[0, 0], [0, 0]], [[0, 1], [0, 0]], 0., 1),
    ([[0, 0], [0, 0]], [[0, 0], [0, 0]], None, 0),
    ([[0, 1], [0, 0]], [[0, 0], [0, 0]], None, 0),
    ([[0, 1], [0, 0]], [[-1, -1], [-1, -1]], None, 0),
])
def test_fixed_gt_positive_perfect_failed_empty_and_ignored(prediction, target, score, positive):
    result = per_case_metrics(torch.tensor(prediction), torch.tensor(target), TASK)
    for key in ("dice_gt_positive", "iou_gt_positive", "boundary_f1_gt_positive"):
        assert result[key] == score
    assert result["gt_positive_cases"] == positive
    assert result["metric_conventions"] == METRIC_CONVENTIONS


def test_fixed_gt_membership_98_is_unchanged_by_negative_predictions_and_ignored_padding():
    task = {**TASK, "empty_policy": "exclude_both_empty"}
    target = torch.tensor([[1, 0, -1], [0, 0, -1]])
    empty = torch.zeros_like(target)
    perfect = torch.tensor([[1, 0, 1], [0, 0, 1]])
    negatives = torch.tensor([[0, 0, -1], [0, 0, -1]])
    negative_fp = torch.tensor([[0, 1, 1], [0, 0, 1]])
    positive_cases = [per_case_metrics(perfect, target, task)] * 97 + [per_case_metrics(empty, target, task)]
    ignored = per_case_metrics(perfect, torch.full_like(target, -1), task)
    before = aggregate_case_metrics(positive_cases + [per_case_metrics(empty, negatives, task)] * 20 + [ignored], task)
    after = aggregate_case_metrics(positive_cases + [per_case_metrics(negative_fp, negatives, task)] * 20 + [ignored], task)
    for result in (before, after):
        assert result["gt_positive_cases"] == result["gt_positive_boundary_scored_cases"] == 98
        assert result["gt_negative_cases"] == 20 and result["valid_cases"] == 118 and result["ignored_cases"] == 1
        assert result["dice_gt_positive"] == result["iou_gt_positive"] == result["boundary_f1_gt_positive"] == pytest.approx(97 / 98)
    assert before["eligible_pairs"] == 98 and after["eligible_pairs"] == 118
    assert before["gt_negative_case_fp_rate"] == before["negative_case_foreground_fraction"] == 0
    assert after["gt_negative_case_fp_rate"] == 1 and after["negative_case_foreground_fraction"] == .25


def test_foreground_precision_recall_macro_and_pooled_pixel_conventions():
    # A missed larger lesion affects the pooled-pixel recall more than the case mean.
    positive = per_case_metrics(torch.tensor([[1, 0], [0, 0]]), torch.tensor([[1, 0], [0, 0]]), TASK)
    missed = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.long), TASK)
    negative = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), torch.zeros(2, 2, dtype=torch.long), TASK)
    result = aggregate_case_metrics([positive, missed, negative], TASK)
    assert result["foreground_precision_macro"] == result["foreground_recall_macro"] == pytest.approx(1 / 3)
    assert result["foreground_precision_pixel"] == 1
    assert result["foreground_recall_pixel"] == .2
    assert result["foreground_true_positive_pixels"] == 1 and result["foreground_false_negative_pixels"] == 4
    zero = aggregate_case_metrics([negative], TASK)
    assert zero["foreground_precision_pixel"] == zero["foreground_recall_pixel"] == 0
    ignored = per_case_metrics(torch.zeros(2, 2, dtype=torch.long), torch.full((2, 2), -1, dtype=torch.long), TASK)
    assert aggregate_case_metrics([ignored], TASK)["foreground_precision_pixel"] is None


def test_negative_foreground_fraction_is_a_case_mean_not_a_pixel_pool():
    small = per_case_metrics(torch.tensor([[1, 0]]), torch.zeros(1, 2, dtype=torch.long), TASK)
    large = per_case_metrics(torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long), TASK)
    result = aggregate_case_metrics([small, large], TASK)
    assert result["negative_case_foreground_fraction"] == .25  # Mean of 1/2 and 0/8, not 1/10.
    assert result["gt_negative_case_fp_rate"] == .5


def test_binary_foreground_membership_does_not_include_background_and_multiclass_is_unavailable():
    target = torch.tensor([[1, 0], [0, 0]])
    missed = torch.zeros_like(target)
    case = per_case_metrics(missed, target, {**TASK, "include_background": True})
    assert case["dice_gt_positive"] == 0 and case["gt_positive_cases"] == 1
    empty = per_case_metrics(missed, missed, {**TASK, "include_background": True})
    assert empty["dice_gt_positive"] is None and empty["gt_positive_cases"] == 0
    multiclass = per_case_metrics(missed, target, {**TASK, "kind": "multiclass", "num_classes": 3})
    assert multiclass["dice_gt_positive"] is None and multiclass["gt_positive_cases"] is None


def test_gt_positive_boundary_unobservable_support_and_schema_mixing_are_explicit():
    target = torch.full((5, 5), -1, dtype=torch.long)
    target[1, 1], target[3, 3] = 1, 0
    prediction = torch.zeros_like(target)
    prediction[3, 3] = 1
    case = per_case_metrics(prediction, target, TASK)
    assert case["boundary_f1_gt_positive"] is None and case["gt_positive_boundary_unobservable_cases"] == 1
    result = aggregate_case_metrics([case], TASK)
    assert result["gt_positive_cases"] == 1 and result["gt_positive_boundary_scored_cases"] == 0
    legacy = dict(case, metric_schema_version=2)
    assert aggregate_case_metrics([legacy], TASK)["metric_schema_version"] == 2
    assert aggregate_case_metrics([legacy], TASK)["dice_gt_positive"] is None
    with pytest.raises(ValueError, match="different schemas"):
        aggregate_case_metrics([case, legacy], TASK)
