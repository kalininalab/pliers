"""Tests for the regression metrics the affinity literature reports.

Neither had any coverage before: `_set_reg_metrics` was assembled entirely from
torchmetrics, and torchmetrics' `ConcordanceCorrCoef` is a *different statistic*
(Lin's CCC) from the concordance index used here.
"""

import math

import pytest
import torch

from pliers.models.metrics import (
    RM2,
    BinaryMatthewsCorrCoef,
    ConcordanceIndex,
    best_baseline,
    boss,
    concordance_index,
    matthews_corrcoef,
    monitor_mode,
    rm2,
)


def ci(preds, target) -> float:
    return concordance_index(torch.tensor(preds).float(), torch.tensor(target).float()).item()


class TestConcordanceIndex:
    """Hand-computable cases. With n targets all distinct there are n(n-1)/2 pairs."""

    def test_perfect_ranking(self):
        assert ci([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]) == 1.0

    def test_perfectly_inverted_ranking(self):
        assert ci([4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]) == 0.0

    def test_monotone_but_not_linear_is_still_perfect(self):
        """CI is rank-based: only the ordering matters, not the scale."""
        assert ci([0.1, 100.0, 1e6], [1.0, 2.0, 3.0]) == 1.0

    def test_one_discordant_pair(self):
        """3 targets -> 3 pairs. Swapping the top two makes exactly one discordant."""
        assert ci([1.0, 3.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(2 / 3)

    def test_all_predictions_tied_is_chance(self):
        """Every comparable pair scores 0.5, so the whole statistic is 0.5."""
        assert ci([7.0, 7.0, 7.0, 7.0], [1.0, 2.0, 3.0, 4.0]) == 0.5

    def test_single_tied_prediction_pair(self):
        """3 pairs: (1,2) tied -> 0.5, (1,3) and (2,3) concordant -> 2.5/3."""
        assert ci([1.0, 1.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(2.5 / 3)

    def test_ties_in_the_target_are_not_comparable(self):
        """Targets 1,1,2: the (1,1) pair is dropped, the other two are concordant."""
        assert ci([5.0, 9.0, 10.0], [1.0, 1.0, 2.0]) == 1.0

    def test_degenerate_target_is_nan_not_chance(self):
        """No comparable pair at all. NaN makes a degenerate split visible; 0.5
        would look like an honest chance-level result."""
        assert math.isnan(ci([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]))

    def test_single_sample_is_nan(self):
        assert math.isnan(ci([1.0], [1.0]))

    def test_chunking_does_not_change_the_answer(self):
        """The pairwise walk is chunked to bound memory; the result must not depend
        on where the chunk boundaries fall."""
        from pliers.models import metrics

        torch.manual_seed(0)
        target = torch.randn(500)
        preds = target + 0.5 * torch.randn(500)
        unchunked = concordance_index(preds, target).item()
        original = metrics._MAX_PAIRS_IN_FLIGHT
        try:
            metrics._MAX_PAIRS_IN_FLIGHT = 500  # one row at a time
            assert concordance_index(preds, target).item() == pytest.approx(unchunked)
        finally:
            metrics._MAX_PAIRS_IN_FLIGHT = original


class TestConcordanceIndexMetric:
    """The torchmetrics wrapper, which is what MetricCollection actually holds."""

    def test_accumulates_across_batches(self):
        """Shapes are (B, 1), as `shared_step` produces them."""
        metric = ConcordanceIndex()
        target = torch.tensor([1.0, 2.0, 3.0, 4.0])
        metric.update(target[:2].unsqueeze(1), target[:2].unsqueeze(1))
        metric.update(target[2:].unsqueeze(1), target[2:].unsqueeze(1))
        assert metric.compute().item() == 1.0

    def test_is_higher_is_better(self):
        """MetricCollection and the checkpoint-mode lookup both rely on this."""
        assert ConcordanceIndex.higher_is_better is True

    def test_reset_clears_state(self):
        metric = ConcordanceIndex()
        metric.update(torch.tensor([[1.0], [2.0]]), torch.tensor([[1.0], [2.0]]))
        metric.reset()
        assert math.isnan(metric.compute().item())


class TestRM2:
    def test_perfect_prediction(self):
        preds = torch.tensor([1.0, 2.0, 3.0, 4.0])
        assert rm2(preds, preds).item() == pytest.approx(1.0)

    def test_matches_the_reference_formula(self):
        """Checked against the DeepDTA reference implementation's arithmetic."""
        preds = torch.tensor([1.0, 3.0, 2.0, 5.0]).double()
        target = torch.tensor([1.0, 2.0, 3.0, 4.0]).double()
        p_c, t_c = preds - preds.mean(), target - target.mean()
        r2 = ((p_c * t_c).sum() / (p_c.norm() * t_c.norm())) ** 2
        k = (target * preds).sum() / (preds**2).sum()
        r02 = 1 - ((target - k * preds) ** 2).sum() / (t_c**2).sum()
        expected = r2 * (1 - torch.sqrt(torch.abs(r2 - r02)))
        assert rm2(preds.float(), target.float()).item() == pytest.approx(expected.item(), rel=1e-5)

    def test_constant_prediction_is_nan(self):
        assert math.isnan(rm2(torch.ones(4), torch.tensor([1.0, 2.0, 3.0, 4.0])).item())

    def test_constant_target_is_nan(self):
        assert math.isnan(rm2(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.ones(4)).item())

    def test_metric_wrapper(self):
        metric = RM2()
        preds = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        metric.update(preds, preds)
        assert metric.compute().item() == pytest.approx(1.0)
        assert RM2.higher_is_better is True


class TestMatthewsCorrCoef:
    """A constant predictor has no correlation with the label, so its MCC is 0.

    torchmetrics returns an epsilon-regularised value instead: 0.408 for the quickstart
    test split (labels 0, 0, 1, all predicted negative), which is what both the trained
    model and the ``Max`` baseline reported before this was replaced.
    """

    @pytest.mark.parametrize("pred", [0.0, 1.0])
    @pytest.mark.parametrize("target", [[0, 0, 1], [0] * 900 + [1] * 100])
    def test_constant_predictor_scores_zero(self, pred, target):
        target = torch.tensor(target)
        preds = torch.full(target.shape, pred)
        assert matthews_corrcoef(preds, target).item() == 0.0

    def test_torchmetrics_does_not(self):
        """Guards the reason this exists: if it starts failing, the wrapper can go."""
        from torchmetrics.functional import matthews_corrcoef as tm_mcc

        assert tm_mcc(torch.zeros(3), torch.tensor([0, 0, 1]), task="binary").item() == pytest.approx(0.408, abs=1e-3)

    def test_matches_sklearn_when_defined(self):
        from sklearn.metrics import matthews_corrcoef as sk_mcc

        gen = torch.Generator().manual_seed(0)
        for _ in range(20):
            target = torch.randint(0, 2, (50,), generator=gen)
            preds = torch.rand(50, generator=gen)
            expected = sk_mcc(target.numpy(), (preds > 0.5).long().numpy())
            assert matthews_corrcoef(preds, target).item() == pytest.approx(expected, abs=1e-6)

    def test_perfect_and_inverted(self):
        target = torch.tensor([0, 1, 0, 1])
        assert matthews_corrcoef(target.float(), target).item() == pytest.approx(1.0)
        assert matthews_corrcoef(1 - target.float(), target).item() == pytest.approx(-1.0)

    def test_metric_accumulates_over_batches(self):
        """The module form sees the whole epoch, not per-batch values."""
        metric = BinaryMatthewsCorrCoef()
        metric.update(torch.zeros(2), torch.tensor([0, 0]))
        metric.update(torch.zeros(1), torch.tensor([1]))
        assert metric.compute().item() == 0.0
        metric.reset()
        metric.update(torch.tensor([0.0, 1.0]), torch.tensor([0, 1]))
        metric.update(torch.tensor([1.0, 0.0]), torch.tensor([1, 0]))
        assert metric.compute().item() == pytest.approx(1.0)

    def test_logged_name_is_unchanged(self):
        """MetricCollection keys by class name; TensorBoard logs must stay comparable."""
        from torchmetrics import MetricCollection

        assert list(MetricCollection([BinaryMatthewsCorrCoef()]).keys()) == ["BinaryMatthewsCorrCoef"]


class TestMonitorMode:
    """Checkpointing, early stopping and the LR scheduler all hardcoded "min"."""

    @pytest.mark.parametrize(
        "monitor,expected",
        [
            ("val_loss", "min"),
            ("train_loss", "min"),
            ("val_MeanSquaredError", "min"),
            ("val_MeanAbsoluteError", "min"),
            ("val_AUROC", "max"),
            ("test_ConcordanceIndex", "max"),
            ("val_RM2", "max"),
            ("val_MatthewsCorrCoef", "max"),
        ],
    )
    def test_mode(self, monitor, expected):
        assert monitor_mode(monitor) == expected

    @pytest.mark.parametrize("num_classes", [2, 3])
    def test_logged_classification_names_are_maximised(self, num_classes):
        """Use the names the models actually log, not hand-typed ones.

        torchmetrics logs ``val_BinaryAUROC``, not ``val_AUROC``. The list above only
        had the latter, so it passed while every real classification monitor was
        minimised: the worst checkpoint kept, early stopping and LR decay inverted.
        """
        from types import SimpleNamespace

        from pliers.models.base_model import BaseModel

        model = SimpleNamespace()
        BaseModel._set_class_metrics(model, num_classes=num_classes)
        names = list(model.val_metrics.keys())
        assert names and all(n.startswith(("val_Binary", "val_Multiclass")) for n in names)
        assert {n: monitor_mode(n) for n in names} == {n: "max" for n in names}

    def test_logged_regression_names(self):
        from types import SimpleNamespace

        from pliers.models.base_model import BaseModel

        model = SimpleNamespace()
        BaseModel._set_reg_metrics(model)
        errors = {"val_MeanAbsoluteError", "val_MeanSquaredError"}
        names = list(model.val_metrics.keys())
        assert errors <= set(names)
        assert {n: monitor_mode(n) for n in names} == {n: "min" if n in errors else "max" for n in names}

    def test_unknown_metric_falls_back_to_min(self):
        """The previous behaviour, so nothing silently changes for an unlisted name."""
        assert monitor_mode("val_SomethingNew") == "min"


class TestBoss:
    """The published worked example and the edges where the algebra breaks down."""

    def test_paper_worked_example(self):
        """Fig. 1c: DeepDTA's CI 0.878 on Davis against a label-only floor of 0.791."""
        assert boss("ci", 0.878, 0.791) == pytest.approx(0.4163, abs=1e-4)

    def test_perfect_model_scores_one(self):
        assert boss("auc", 1.0, 0.75) == 1.0

    def test_matching_the_baseline_scores_zero(self):
        assert boss("auc", 0.8, 0.8) == 0.0

    def test_losing_to_the_baseline_is_negative(self):
        """KIBA clustered cold-target: the baseline's 0.793 beats the model's 0.704."""
        assert boss("auc", 0.704, 0.793) < 0

    def test_unbounded_below(self):
        """Bounded above by 1, but not below - a floor near the oracle magnifies a loss."""
        assert boss("auc", 0.5, 0.99) == pytest.approx(-49.0)

    def test_error_metrics_count_down_to_zero(self):
        """MSE's oracle is 0, so halving the baseline's error is a BOSS of 0.5."""
        assert boss("mse", 0.5, 1.0) == 0.5
        assert boss("mse", 0.0, 1.0) == 1.0

    def test_baseline_at_oracle_is_undefined(self):
        """The paper requires M_baseline != M_oracle; NaN beats dividing by zero."""
        assert math.isnan(boss("auc", 1.0, 1.0))
        assert math.isnan(boss("mse", 0.0, 0.0))

    def test_metric_without_a_finite_best_is_rejected(self):
        """Loudly, rather than inventing an oracle for it."""
        with pytest.raises(KeyError):
            boss("loss", 0.3, 0.5)

    def test_a_reference_below_chance_is_clamped(self):
        """A floor under its no-skill point would credit a chance model with skill.

        With an AUROC reference of 0.4, the raw formula gives a coin flip (0.5) a BOSS of
        +0.167. Clamping the reference at 0.5 makes it exactly 0.
        """
        assert boss("auc", 0.5, 0.4) == 0.0
        assert boss("ci", 0.5, 0.3) == 0.0
        assert boss("mcc", 0.0, -0.2) == 0.0

    def test_clamping_does_not_touch_a_reference_above_chance(self):
        assert boss("auc", 0.9, 0.8) == pytest.approx(0.5)

    def test_a_model_below_chance_still_scores_negative(self):
        """The clamp fixes the reference, not the verdict: 0.45 is worse than a coin."""
        assert boss("auc", 0.45, 0.4) < 0

    def test_metrics_without_a_constant_no_skill_are_left_alone(self):
        """`acc` and `auprc` depend on the class balance, `mse` on the label scale."""
        assert boss("acc", 0.5, 0.4) == pytest.approx(1 / 6, abs=1e-6)
        assert boss("mse", 0.5, 1.0) == 0.5


class TestBestBaseline:
    """`report`-shaped input: {baseline name: {metric: value}}."""

    BASELINES = {
        "max": {"auc": 0.5, "mcc": 0.074, "mse": 1.4},
        "protein_ligand_max_both": {"auc": 0.843, "mcc": 0.066, "mse": 0.9},
        "protein_ligand_max_protein": {"auc": 0.669, "mcc": 0.067, "mse": 1.1},
        "protein_ligand_max_ligand": {"auc": 0.794, "mcc": 0.231, "mse": 1.0},
    }

    def test_picks_the_largest_when_the_oracle_is_one(self):
        assert best_baseline("auc", self.BASELINES) == 0.843

    def test_picks_the_smallest_when_the_oracle_is_zero(self):
        """An error metric's strongest baseline is its lowest."""
        assert best_baseline("mse", self.BASELINES) == 0.9

    def test_strongest_baseline_is_not_always_the_same_one(self):
        """Davis random: 'both' wins on AUROC but the drug-only prior wins on MCC.

        The reason the reported floor has to be chosen per metric rather than fixed.
        """
        assert best_baseline("auc", self.BASELINES) == self.BASELINES["protein_ligand_max_both"]["auc"]
        assert best_baseline("mcc", self.BASELINES) == self.BASELINES["protein_ligand_max_ligand"]["mcc"]

    def test_unreported_metric_is_rejected(self):
        with pytest.raises(KeyError):
            best_baseline("ci", self.BASELINES)

    def test_a_similarity_baseline_never_becomes_the_label_only_floor(self):
        """The two families answer different questions, so a strong kNN must not raise
        the label-only floor and silently turn a BOSS into a similarity score."""
        mixed = self.BASELINES | {"similarity_knn": {"auc": 0.95, "mcc": 0.6, "mse": 0.2}}
        assert best_baseline("auc", mixed) == 0.843
        assert best_baseline("mcc", mixed) == 0.231
        assert best_baseline("mse", mixed) == 0.9

    def test_the_similarity_floor_is_reachable_on_purpose(self):
        assert best_baseline("auc", self.BASELINES | {"similarity_knn": {"auc": 0.95}}, family="similarity") == 0.95

    def test_asking_for_an_absent_family_is_rejected(self):
        """Loudly: a missing similarity baseline must not fall back to the label-only one."""
        with pytest.raises(KeyError):
            best_baseline("auc", self.BASELINES, family="similarity")

    def test_unknown_family_is_rejected(self):
        with pytest.raises(ValueError):
            best_baseline("auc", self.BASELINES, family="label-only")
