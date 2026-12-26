import json

from ...metrics import ORACLE, best_baseline, boss
from .max_likelihood import Max
from .protein_ligand_max_likelihood import ProteinLigandMax
from .similarity import SimilarityKNN

models = {"max": Max, "protein_ligand_max": ProteinLigandMax, "similarity_knn": SimilarityKNN}


def run(
    model: str,
    filename: str,
    split: str = "test",
    n_runs: int = 10,
    which: str = "both",
    prob: bool = False,
    task: str = "class",
    smiles: str | None = None,
    prot_similarity: str | None = None,
    k: int = 5,
) -> dict:
    """Assess the performance of a baseline model on a dataset.

    Args:
        model: which baseline, one of ``max``, ``protein_ligand_max`` or ``similarity_knn``.
        filename: split_data TSV with a ``split`` column.
        split: which held-out split to report on. Defaults to ``test``.
        n_runs: repeats, only meaningful for ``prob=True``.
        which: for ``protein_ligand_max``, use ``protein``, ``ligand`` or ``both`` priors.
        prob: sample predictions instead of returning the mean.
        task: ``class`` or ``reg``, as ``parse_dataset.task``; picks the metric set.
        smiles: ligand table, for ``similarity_knn`` only.
        prot_similarity: ``prot_similarity`` table, for ``similarity_knn`` only.
        k: neighbours averaged by ``similarity_knn``.
    """
    model = models[model](which=which, prob=prob, task=task, smiles=smiles, prot_similarity=prot_similarity, k=k)
    return model.assess_dataset(filename, split=split, n_runs=n_runs)


def intervals(
    model: str,
    filename: str,
    split: str = "test",
    n: int = 1000,
    seed: int = 0,
    which: str = "both",
    task: str = "class",
    smiles: str | None = None,
    prot_similarity: str | None = None,
    k: int = 5,
) -> dict:
    """Bootstrap interval for one baseline on one split, as ``{metric: {value, lo, hi}}``.

    The companion of :func:`report`: the floor with an error bar, so a model's
    multi-seed mean is not compared against a bare point estimate.
    """
    baseline = models[model](which=which, prob=False, task=task, smiles=smiles, prot_similarity=prot_similarity, k=k)
    scored = baseline.bootstrap(filename, split=split, n=n, seed=seed)
    for metric, row in scored.items():
        print(f"{metric:10} {row['value']:.3f}  [{row['lo']:.3f}, {row['hi']:.3f}]")
    return scored


def report(
    filename: str,
    task: str = "class",
    split: str = "test",
    smiles: str | None = None,
    prot_similarity: str | None = None,
    k: int = 5,
) -> dict:
    """Every deterministic baseline on one split, as ``{name: {metric: mean}}``.

    What the pipeline writes next to each split: the floor a trained model has to beat
    on exactly that split. ``std`` is dropped since it is always 0 without ``prob``.

    The similarity baseline joins the report only when ``smiles`` and ``prot_similarity``
    are both given, which the workflow now always does - at the price of an MMseqs2
    all-vs-all search on every build. Called directly, both stay optional, so a caller
    with no search to hand still gets the four label-only floors.
    """
    variants = {"max": ("max", "both")} | {
        f"protein_ligand_max_{w}": ("protein_ligand_max", w) for w in ("both", "protein", "ligand")
    }
    extra = {"smiles": smiles, "prot_similarity": prot_similarity, "k": k}
    report = {
        name: {k: mean for k, (mean, _) in run(model, filename, split=split, which=which, task=task).items()}
        for name, (model, which) in variants.items()
    }
    if smiles and prot_similarity:
        scores = run("similarity_knn", filename, split=split, task=task, **extra)
        # `k` rides along inside the row rather than beside it: a floor is meaningless
        # without the neighbourhood it averaged. Safe as a non-metric key, since every
        # reader of this JSON looks metrics up by name from `ORACLE`.
        report["similarity_knn"] = {metric: mean for metric, (mean, _) in scores.items()} | {"k": k}
    return report


def score(model_metrics: dict, baselines: str | dict) -> dict:
    """BOSS of a model against the label-only floor, as ``{metric: {...}}``.

    When ``baselines`` also holds a similarity baseline, its floor and BOSS are reported
    beside the label-only pair under ``similarity_baseline`` and ``similarity_boss``,
    never merged into it: one family sees labels alone, the other sequences and SMILES,
    so a single "floor" number would hide which question was asked.

    Turns a metric a reader cannot calibrate ("AUROC 0.89") into one they can ("the model
    closes 28% of the gap the labels alone leave"). ``baselines`` is the JSON the pipeline
    writes beside each split, by path or already loaded; ``model_metrics`` is a test-metric
    dict keyed the same short way (``auc``, ``mcc``, ``ci``, ...).

    Only metrics present on both sides and holding a finite best value are scored, so
    passing a classification model against a regression floor yields an empty result
    rather than nonsense.
    """
    if isinstance(baselines, str):
        with open(baselines) as handle:
            baselines = json.load(handle)
    scored = {}
    for metric, value in model_metrics.items():
        if metric not in ORACLE:
            continue
        try:
            base = best_baseline(metric, baselines)
        except KeyError:
            continue
        scored[metric] = {"model": value, "baseline": base, "boss": boss(metric, value, base)}
        try:
            similar = best_baseline(metric, baselines, family="similarity")
        except KeyError:
            continue
        scored[metric] |= {"similarity_baseline": similar, "similarity_boss": boss(metric, value, similar)}

    if not scored:
        print("No metric is reported on both sides; nothing to score.")
    for metric, row in scored.items():
        line = f"{metric:10} model {row['model']:.3f}  label-only {row['baseline']:.3f} BOSS {row['boss']:+.3f}"
        if "similarity_boss" in row:
            line += f"  |  similarity {row['similarity_baseline']:.3f} BOSS {row['similarity_boss']:+.3f}"
        print(line)
    return scored


if __name__ == "__main__":
    from jsonargparse import CLI

    cli = CLI([run, report, intervals, score])
