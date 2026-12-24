"""Command-line entry point for training PLIERS models."""

import collections
import os
import random
import re
import sys
from copy import deepcopy
from pathlib import Path

import yaml
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    RichModelSummary,
    RichProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger

from .data import PLIDataModule
from .models import ClassificationModel, RegressionModel
from .models.metrics import monitor_mode
from .utils import IterDict, get_git_hash, read_config

models = {
    "class": ClassificationModel,
    "reg": RegressionModel,
}

VERSION_RE = re.compile(r"^version_(\d+)$")


def next_version(folder: str) -> int:
    """Smallest unused ``version_<n>`` index in ``folder``.

    Compares the trailing integers numerically, so ``version_10`` sorts after
    ``version_9`` rather than before it.
    """
    versions = [
        int(match.group(1))
        for entry in os.listdir(folder)
        if (match := VERSION_RE.match(entry)) and os.path.isdir(os.path.join(folder, entry))
    ]
    return max(versions) + 1 if versions else 0


def _short_names(keys: list) -> dict:
    """Shortest unambiguous name per config key.

    Uses the leaf ("feat_method"), extending leftwards while it collides -
    node.module and pool.module are both "module", so a bare leaf would produce
    two identically-named sweep points.
    """
    names, depth = {}, 1
    remaining = set(keys)
    while remaining and depth <= 4:
        candidates = {k: ".".join(k.split(",")[-depth:]) for k in remaining}
        counts = collections.Counter(candidates.values())
        settled = {k: n for k, n in candidates.items() if counts[n] == 1}
        names.update(settled)
        remaining -= settled.keys()
        depth += 1
    names.update({k: k.replace(",", ".") for k in remaining})
    return names


def describe_variant(variant: dict, baseline: dict, names: dict = None) -> str:
    """Short tag naming only the settings that differ from the first variant.

    An ablation over several axes produces runs that are otherwise identical, so
    the tag has to carry what actually changed - "split=target-node.module=gatconv"
    rather than an opaque index.
    """
    flat_v, flat_b = _flatten_config(variant), _flatten_config(baseline)
    differing = [(k, v) for k, v in flat_v.items() if flat_b.get(k) != v]
    if not differing:
        return "base"
    if names is None:
        names = _short_names([k for k, _ in differing])
    return "-".join(f"{names.get(k, k.split(',')[-1])}={v}" for k, v in differing)


def _flatten_config(config: dict, prefix: str = "") -> dict:
    """Flatten nested config to comma-joined keys, for comparing variants."""
    flat = {}
    for key, value in config.items():
        path = f"{prefix},{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten_config(value, path))
        else:
            flat[path] = value
    return flat


def check_task_matches(datamodule: PLIDataModule, module: str) -> None:
    """Raise if the dataset was built for a different task than the model solves.

    ``parse_dataset.task`` (snakemake) and ``model.module`` (training) live in separate
    config files and nothing used to relate them, so a ``reg`` dataset trained as
    ``class`` ran ``binary_cross_entropy_with_logits`` against continuous affinities and
    reported AUROC on them - without error, and without meaning. The two vocabularies
    happen to coincide (``class``/``reg``), so this is a direct comparison.
    """
    task = datamodule.config.get("snakemake", {}).get("parse_dataset", {}).get("task")
    if task is None:  # a dataset built before the task was recorded in the config
        return
    if task != module:
        raise ValueError(
            f"Dataset was built with parse_dataset.task={task!r} but model.module={module!r}. "
            f"Use model.module={task!r}, or rebuild the dataset with the matching task."
        )


def check_dataset_file(config: dict) -> None:
    """Raise with a usable message if ``datamodule.filename`` is unset or missing.

    Every shipped config leaves it ``null`` (the pickle is named by a hash of the
    snakemake config), so running one unchanged is the first thing most people try. It
    used to fail deep inside ``os.path.basename`` with a ``NoneType`` TypeError, and a
    wrong path failed only after ``tb_logs/`` had been created for the run.
    """
    filename = config.get("datamodule", {}).get("filename")
    example = "--set datamodule.filename=datasets/<name>/results/prepare_all/<hash>.pkl"
    if not filename:
        raise ValueError(
            f"datamodule.filename is not set. Point it at a dataset built by the snakemake "
            f"pipeline, e.g. {example}. To list the datasets you have built, run: "
            f"python workflow/scripts/dataset_index.py 'datasets/*/results/prepare_all/*.pkl'"
        )
    if not os.path.isfile(filename):
        raise FileNotFoundError(
            f"datamodule.filename {filename!r} does not exist (relative paths are resolved "
            f"from {os.getcwd()}). Build it with snakemake first, or fix the path with {example}."
        )


def train(**kwargs) -> None:
    """Train the model, expanding any list-valued config entry into a sweep.

    A config holding lists (``node: {module: [ginconv, gatconv]}``) is expanded by
    IterDict into one run per combination, so an ablation is a single invocation.
    Each combination is then repeated over ``runs`` seeds.
    """
    variants = IterDict()(kwargs)
    if len(variants) > 1:
        print(f"Sweep: {len(variants)} configurations x {kwargs['runs']} seeds")

    # Name keys against every axis in the sweep, not just the ones a given
    # variant changes, so tags stay consistent across the whole ablation.
    swept = sorted(
        {k for v in variants for k, val in _flatten_config(v).items() if _flatten_config(variants[0]).get(k) != val}
    )
    names = _short_names(swept)

    for n, variant in enumerate(variants):
        tag = describe_variant(variant, variants[0], names) if len(variants) > 1 else None
        if tag:
            print(f"\n=== Configuration {n + 1}/{len(variants)}: {tag} ===")
        train_one(tag=tag, **variant)


def train_one(tag: str = None, **kwargs) -> None:
    """Train one configuration for ``runs`` seeds, sharing a version directory."""
    seed_everything(kwargs["seed"])
    seeds = random.sample(range(1, 100), kwargs["runs"])

    dataset = os.path.splitext(os.path.basename(kwargs["datamodule"]["filename"]))[0]
    name = kwargs["datamodule"]["exp_name"]
    if tag:
        # Each sweep point gets its own directory, so hparams.yaml files and
        # checkpoints from different configurations cannot overwrite each other.
        name = f"{name}/{tag}"
    folder = os.path.join("tb_logs", f"pli_{name}", dataset)
    os.makedirs(folder, exist_ok=True)
    version = next_version(folder)

    for i, seed in enumerate(seeds):
        print(f"Run {i + 1} of {kwargs['runs']} with seed {seed}")
        kwargs["seed"] = seed
        single_run(folder, version, **kwargs)


def single_run(folder: str, version: int, **kwargs) -> None:
    """Does a single run.

    The config is copied first: GraphEncoder.update_params and
    PLIDataModule.update_config both mutate it in place, so a shared dict would
    carry one run's injected dims into the next run's saved hyperparameters.
    """
    kwargs = deepcopy(kwargs)
    seed_everything(kwargs["seed"])
    datamodule = PLIDataModule(**kwargs["datamodule"])
    datamodule.setup()
    datamodule.update_config(kwargs)
    check_task_matches(datamodule, kwargs["model"]["module"])

    logger = TensorBoardLogger(
        save_dir=folder,
        name=f"version_{version}",
        version=kwargs["seed"],
        default_hp_metric=False,
    )
    monitor = kwargs["model"]["monitor"]
    # Not hardcoded "min": `model.monitor` can be a higher-is-better metric.
    mode = monitor_mode(monitor)
    callbacks = [
        ModelCheckpoint(monitor=monitor, save_top_k=3, mode=mode),
        EarlyStopping(monitor=monitor, mode=mode, **kwargs["early_stop"]),
        RichModelSummary(),
        RichProgressBar(),
    ]
    trainer = Trainer(
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=25,
        enable_model_summary=False,
        **kwargs["trainer"],
    )
    model = models[kwargs["model"]["module"]](**kwargs)
    trainer.fit(model, datamodule)
    # ckpt_path="best", not the in-memory model: `early_stop.patience` epochs separate
    # the weights training stopped on from the weights ModelCheckpoint kept. Testing
    # the former reports a model well past its own optimum, which is what every run
    # used to do.
    trainer.test(model, datamodule, ckpt_path="best")


def apply_override(config: dict, assignment: str) -> None:
    """Apply one ``dotted.key=value`` override to a nested config, in place.

    The value is parsed as YAML, so ``0.001``, ``true``, ``null`` and ``[a, b]``
    all arrive with the right type. Only existing keys can be set, so a typo is an
    error rather than a silently ignored setting.
    """
    path, _, raw = assignment.partition("=")
    if not _:
        raise ValueError(f"Override {assignment!r} is not of the form key.path=value")

    keys = path.split(".")
    node = config
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            raise KeyError(f"No such config section {'.'.join(keys[:-1])!r} (at {key!r})")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"No such config key {path!r}")
    node[keys[-1]] = yaml.safe_load(raw)


def train_cli() -> None:
    """``pliers-train <config.yaml> [--set key.path=value ...]``."""
    from argparse import ArgumentParser

    parser = ArgumentParser(
        prog="pliers-train",
        epilog=(
            "Example: pliers-train config/pli/base.yaml "
            "--set datamodule.filename=datasets/davis/results/prepare_all/x.pkl "
            "--set datamodule.exp_name=davis_random"
        ),
    )
    parser.add_argument("config", type=str, help="Path to YAML config file")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY.PATH=VALUE",
        help="Override a config value; repeatable.",
    )
    args = parser.parse_args()

    config = read_config(args.config)
    for assignment in args.overrides:
        apply_override(config, assignment)
    try:
        check_dataset_file(config)
    except (ValueError, FileNotFoundError) as err:
        parser.error(str(err))
    config["git_hash"] = get_git_hash()  # to know the version of the code
    train(**config)


if __name__ == "__main__":
    train_cli()


def prepare_cli() -> None:
    """Run the packaged dataset workflow: ``pliers-prepare [snakemake arguments]``."""
    here = Path(__file__).resolve().parent
    # Installed, then the clone, where workflow/ sits beside the package.
    for snakefile in (here / "workflow" / "Snakefile", here.parent / "workflow" / "Snakefile"):
        if snakefile.exists():
            break
    else:
        raise SystemExit("No dataset workflow found beside the package; install pliers-bio from a release.")
    try:
        os.execvp("snakemake", ["snakemake", "--snakefile", str(snakefile), *sys.argv[1:]])
    except FileNotFoundError:
        raise SystemExit("snakemake is not installed: pip install 'pliers-bio[workflow]'") from None
