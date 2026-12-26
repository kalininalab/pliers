import numpy as np
import pandas as pd
import torch
from torchmetrics.functional import (
    accuracy,
    auroc,
    average_precision,
    explained_variance,
    mean_absolute_error,
    mean_squared_error,
    pearson_corrcoef,
    spearman_corrcoef,
)

from ...metrics import concordance_index, matthews_corrcoef, rm2


class BaseBaseline:
    """Parent of all baseline models."""

    def __init__(self, prob: bool = False, task: str = "class", **kwargs):
        if task not in ("class", "reg"):
            raise ValueError(f"Unknown task {task!r}, expected 'class' or 'reg'")
        self.prob = prob
        self.task = task

    def fit(self, train: pd.DataFrame):
        """Fit the model to the training dataframe. Has to have 'Drug_ID', 'Target_ID' and 'Y' columns."""
        raise NotImplementedError()

    def predict_pair(self, prot_id: str, drug_id: str) -> float:
        """Predict the outcome for a pair of a protein and a ligand."""
        raise NotImplementedError()

    def test_metrics(self, test: pd.DataFrame) -> dict:
        """Calculate the metrics for the test dataframe.

        Regression reports the same set ``RegressionModel`` logs, so a baseline row sits
        directly under a model row. A constant predictor (``Max``) has no correlation, so
        pearson, spearman and rm2 come out NaN and CI 0.5 - that is the honest answer.
        """
        pred = self.predict(test)
        return self.metrics_from(pred["pred"].to_numpy(), pred["Y"].to_numpy())

    def metrics_from(self, predictions, labels) -> dict:
        """The metric set, from predictions and labels alone.

        Split out of :meth:`test_metrics` so that :meth:`bootstrap` can resample scored
        pairs without predicting them again: a baseline's prediction for a pair does not
        depend on which other pairs were drawn.
        """
        y_hat = torch.tensor(predictions, dtype=torch.float)
        y = torch.tensor(labels)
        if self.task == "reg":
            y = y.float()
            return dict(
                mae=mean_absolute_error(y_hat, y).item(),
                mse=mean_squared_error(y_hat, y).item(),
                explained_variance=explained_variance(y_hat, y).item(),
                pearson=pearson_corrcoef(y_hat, y).item(),
                spearman=spearman_corrcoef(y_hat, y).item(),
                ci=concordance_index(y_hat, y).item(),
                rm2=rm2(y_hat, y).item(),
            )
        return dict(
            acc=accuracy(y_hat, y, task="binary").float().item(),
            auc=auroc(y_hat, y, task="binary").float().item(),
            auprc=average_precision(y_hat, y, task="binary").float().item(),
            mcc=matthews_corrcoef(y_hat, y).item(),
        )

    def predict(self, test: pd.DataFrame) -> pd.DataFrame:
        """Apply prediction to the whole test dataframe."""
        test["pred"] = test.apply(lambda x: self.predict_pair(x["Target_ID"], x["Drug_ID"]), axis=1)
        return test

    def bootstrap(self, filename: str, split: str = "test", n: int = 1000, seed: int = 0) -> dict:
        """Percentile intervals for every metric, resampling the held-out pairs.

        The label-only baselines are deterministic, so :meth:`assess_dataset` reports a
        standard deviation of 0 and a single number ends up compared against a model's
        multi-seed mean. That comparison has no error bar on one side. Resampling the
        held-out pairs supplies one: it answers how much of the floor is the particular
        pairs that landed in this test set, which is the uncertainty that matters when a
        split was drawn only once.

        Predictions are computed once and then resampled, which is exact rather than an
        approximation: a baseline scores each pair independently of the others.

        Returns:
            dict: ``{metric: {"value": v, "lo": l, "hi": h}}``, a 95% percentile interval.
        """
        dataset = pd.read_csv(filename, sep="\t")
        train = dataset[dataset["split"] == "train"]
        held_out = dataset[dataset["split"] == split]
        if held_out.empty:
            raise ValueError(f"No rows with split={split!r} in {filename}")

        self.fit(train)
        scored = self.predict(held_out.copy())
        predictions = scored["pred"].to_numpy()
        labels = scored["Y"].to_numpy()

        rng = np.random.default_rng(seed)
        draws, discarded = [], 0
        for _ in range(n):
            idx = rng.integers(0, len(labels), len(labels))
            # A draw holding one class cannot have an AUROC; skip it rather than let
            # torchmetrics return a 0 that would drag the lower bound down.
            if self.task == "class" and len(np.unique(labels[idx])) < 2:
                discarded += 1
                continue
            draws.append(self.metrics_from(predictions[idx], labels[idx]))
        if not draws:
            raise ValueError(f"No usable bootstrap draw from {len(labels)} {split} pairs; is one class empty?")
        if discarded:
            # Said out loud: a skewed split discards draws, and the interval is then over
            # fewer resamples than asked for - which is part of why it comes out narrow.
            print(
                f"{discarded} of {n} bootstrap draws held a single class and were discarded; "
                f"the interval is over the remaining {len(draws)}."
            )

        point = self.metrics_from(predictions, labels)
        return {
            metric: {
                "value": value,
                "lo": float(np.nanpercentile([d[metric] for d in draws], 2.5)),
                "hi": float(np.nanpercentile([d[metric] for d in draws], 97.5)),
            }
            for metric, value in point.items()
        }

    def assess_dataset(self, filename: str, split: str = "test", n_runs: int = 10) -> dict:
        """Assess the performance of the model on a dataset.

        Evaluates on the held-out ``test`` split by default. This used to report on
        ``val``, and to accept ``train_frac``/``n_runs`` while ignoring both, so it
        produced a single number with no error bars.

        ``n_runs`` only varies the result for probabilistic models (``prob=True``);
        the deterministic frequency priors are re-run anyway so the reported std is
        an honest 0 rather than an absent one.

        Returns:
            dict: ``{metric: (mean, std)}`` over ``n_runs`` repeats.
        """
        dataset = pd.read_csv(filename, sep="\t")
        train = dataset[dataset["split"] == "train"]
        held_out = dataset[dataset["split"] == split]
        if held_out.empty:
            raise ValueError(f"No rows with split={split!r} in {filename}")

        runs = []
        for _ in range(n_runs if self.prob else 1):
            self.fit(train)
            runs.append(self.test_metrics(held_out.copy()))

        summary = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in runs[0]}
        pretty = "\t".join(f"{k.upper()}: {m:.3f}+-{s:.3f}" for k, (m, s) in summary.items())
        print(f"Results ({split}, n={len(runs)})\t{pretty}")
        return summary
