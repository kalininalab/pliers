"""Tests for the command-line entry points' guards."""

import os
import sys
from pathlib import Path

import pytest

from pliers.cli import check_dataset_file, check_task_matches, prepare_cli


class _FakeDataModule:
    def __init__(self, task):
        config = {"snakemake": {}}
        if task is not None:
            config["snakemake"]["parse_dataset"] = {"task": task}
        self.config = config


class TestCheckTaskMatches:
    """`parse_dataset.task` and `model.module` live in separate config files.

    Nothing related them, so a `reg` dataset trained as `class` ran
    binary_cross_entropy_with_logits against continuous affinities and reported AUROC on
    them without error.
    """

    @pytest.mark.parametrize("task", ["class", "reg"])
    def test_matching_task_passes(self, task):
        check_task_matches(_FakeDataModule(task), task)

    @pytest.mark.parametrize(("task", "module"), [("reg", "class"), ("class", "reg")])
    def test_mismatch_raises(self, task, module):
        with pytest.raises(ValueError, match="parse_dataset.task"):
            check_task_matches(_FakeDataModule(task), module)

    def test_dataset_without_recorded_task_is_allowed(self):
        """Datasets built before the task was recorded must still load."""
        check_task_matches(_FakeDataModule(None), "class")


class TestCheckDatasetFile:
    """Every shipped config leaves `datamodule.filename` null; say so instead of a TypeError."""

    @pytest.mark.parametrize("config", [{"datamodule": {"filename": None}}, {"datamodule": {}}, {}])
    def test_unset_filename_names_the_key(self, config):
        with pytest.raises(ValueError, match="datamodule.filename is not set"):
            check_dataset_file(config)

    def test_missing_file_names_the_path(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="nope.pkl"):
            check_dataset_file({"datamodule": {"filename": str(tmp_path / "nope.pkl")}})

    def test_existing_file_passes(self, tmp_path):
        path = tmp_path / "data.pkl"
        path.write_bytes(b"")
        check_dataset_file({"datamodule": {"filename": str(path)}})


class TestPrepareCli:
    """`pliers-prepare` has to find the Snakefile in a clone and in an installed wheel."""

    def _run(self, monkeypatch, argv=()):
        calls = []
        monkeypatch.setattr(sys, "argv", ["pliers-prepare", *argv])
        monkeypatch.setattr(os, "execvp", lambda f, a: calls.append((f, a)))
        prepare_cli()
        return calls[0]

    def test_finds_the_workflow_and_passes_arguments_through(self, monkeypatch):
        file, args = self._run(monkeypatch, ["--cores", "1", "-n"])
        assert file == "snakemake"
        snakefile = Path(args[args.index("--snakefile") + 1])
        assert snakefile.is_file() and snakefile.name == "Snakefile"
        assert args[-2:] == ["--cores", "1"] or args[-3:] == ["--cores", "1", "-n"]

    def test_says_what_to_install_when_snakemake_is_absent(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["pliers-prepare"])
        monkeypatch.setattr(os, "execvp", lambda f, a: (_ for _ in ()).throw(FileNotFoundError()))
        with pytest.raises(SystemExit, match="pliers-bio\\[workflow\\]"):
            prepare_cli()

    def test_reports_a_package_without_the_workflow(self, monkeypatch, tmp_path):
        monkeypatch.setattr("pliers.cli.__file__", str(tmp_path / "cli.py"))
        monkeypatch.setattr(sys, "argv", ["pliers-prepare"])
        with pytest.raises(SystemExit, match="No dataset workflow"):
            prepare_cli()
