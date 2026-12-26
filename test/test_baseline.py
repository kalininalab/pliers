import json

import pandas as pd
import pytest

from pliers.models.pli.baseline import ProteinLigandMax
from pliers.models.pli.baseline.run import report, run, score


@pytest.fixture
def train() -> pd.DataFrame:
    """Contains 10 interactions between 3 drugs and 5 prots."""

    return pd.DataFrame(
        {
            "Drug_ID": ["A", "A", "A", "A", "B", "B", "B", "B", "C", "C"],
            "Target_ID": ["P1", "P2", "P3", "P4", "P5", "P1", "P2", "P3", "P4", "P5"],
            "Y": [0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
        }
    )


@pytest.fixture
def test() -> pd.DataFrame:
    """Contains 5 interactions. One drug and one prot are not known."""
    return pd.DataFrame(
        {
            "Drug_ID": ["C", "C", "C", "A", "D"],
            "Target_ID": ["P1", "P2", "P3", "P6", "P6"],
            "Y": [0, 1, 0, 1, 0],
        }
    )


# `split_data` is produced by the full snakemake pipeline.
@pytest.mark.snakemake
@pytest.mark.parametrize("model", ["max", "protein_ligand_max"])
@pytest.mark.parametrize("prob", [True, False])
@pytest.mark.parametrize("which", ["both", "protein", "ligand"])
def test_baselines(
    split_data: str,
    model: str,
    prob: bool,
    which: str,
):
    summary = run(model, split_data, prob=prob, which=which, n_runs=3)
    assert set(summary) == {"acc", "auc", "auprc", "mcc"}
    for metric, (mean, std) in summary.items():
        assert std >= 0, metric
        if metric in ("acc", "auc", "auprc"):
            assert 0 <= mean <= 1, f"{metric} out of range: {mean}"
        else:  # MCC
            assert -1 <= mean <= 1, f"{metric} out of range: {mean}"


def test_regression_baseline(train: pd.DataFrame, test: pd.DataFrame, tmp_path):
    """Affinities, not 0/1: averaged priors, and the train mean for unseen IDs, not 0.5."""
    train = train.assign(Y=[5.0, 7.0, 6.0, 8.0, 5.5, 6.5, 7.5, 6.0, 8.5, 5.0])
    test = test.assign(Y=[6.0, 7.0, 6.5, 7.5, 6.0])

    model = ProteinLigandMax(task="reg")
    model.fit(train.copy())
    pred = model.predict(test.copy())["pred"].tolist()
    drug_c = train[train.Drug_ID == "C"].Y.mean()
    assert pred[0] == pytest.approx((train[train.Target_ID == "P1"].Y.mean() + drug_c) / 2)
    assert pred[4] == pytest.approx(train.Y.mean())  # neither D nor P6 seen in train

    path = tmp_path / "split.tsv"
    pd.concat([train.assign(split="train"), test.assign(split="test")]).to_csv(path, sep="\t")
    summary = report(str(path), task="reg")
    assert set(summary) == {
        "max",
        "protein_ligand_max_both",
        "protein_ligand_max_protein",
        "protein_ligand_max_ligand",
    }
    assert set(summary["max"]) == {"mae", "mse", "explained_variance", "pearson", "spearman", "ci", "rm2"}
    assert summary["max"]["mse"] == pytest.approx(((test.Y - train.Y.mean()) ** 2).mean())


class TestScore:
    """Putting a model's metrics against the floor the pipeline writes per split."""

    # Davis random split, as `report` writes it.
    BASELINES = {
        "max": {"auc": 0.500, "mcc": 0.066},
        "protein_ligand_max_both": {"auc": 0.843, "mcc": 0.066},
        "protein_ligand_max_protein": {"auc": 0.669, "mcc": 0.067},
        "protein_ligand_max_ligand": {"auc": 0.794, "mcc": 0.231},
    }

    def test_published_value(self):
        """The reference model's 0.887 AUROC over a 0.843 floor is the paper's 0.28."""
        out = score({"auc": 0.887}, self.BASELINES)
        assert out["auc"]["baseline"] == 0.843
        assert out["auc"]["boss"] == pytest.approx(0.28, abs=0.005)

    def test_floor_is_per_metric(self):
        """MCC takes the drug-only prior, which is far stronger than the average."""
        out = score({"auc": 0.887, "mcc": 0.40}, self.BASELINES)
        assert out["mcc"]["baseline"] == 0.231

    def test_metrics_without_an_oracle_are_skipped(self):
        """`loss` has no finite best value, so it is dropped rather than guessed at."""
        assert "loss" not in score({"auc": 0.887, "loss": 0.12}, self.BASELINES)

    def test_mismatched_task_scores_nothing(self):
        """A classification model against a regression floor, rather than nonsense."""
        assert score({"auc": 0.887}, {"max": {"mse": 1.0, "ci": 0.5}}) == {}

    def test_both_floors_are_reported_side_by_side(self):
        """A report holding both families scores against both, and the label-only BOSS
        is byte-for-byte what it was before the similarity baseline existed."""
        mixed = self.BASELINES | {"similarity_knn": {"auc": 0.871, "mcc": 0.40}}
        out = score({"auc": 0.887}, mixed)
        assert out["auc"]["baseline"] == 0.843
        assert out["auc"]["boss"] == score({"auc": 0.887}, self.BASELINES)["auc"]["boss"]
        assert out["auc"]["similarity_baseline"] == 0.871
        assert out["auc"]["similarity_boss"] == pytest.approx(0.124, abs=0.001)

    def test_no_similarity_keys_without_a_similarity_baseline(self):
        """Absent, not silently equal to the label-only floor."""
        assert "similarity_boss" not in score({"auc": 0.887}, self.BASELINES)["auc"]

    def test_reads_a_json_path(self, tmp_path):
        """What the pipeline writes beside each split is a file, not a dict."""
        path = tmp_path / "baseline.json"
        path.write_text(json.dumps(self.BASELINES))
        assert score({"auc": 0.887}, str(path)) == score({"auc": 0.887}, self.BASELINES)


class TestSimilarityKNN:
    """The similarity floor: what a model has to beat once copying the label of a
    *similar* pair is allowed, not just the label statistics of the same entity."""

    #: Two near-identical ligands (ethylbenzene / propylbenzene) and one unrelated
    #: (glucose), so which ligand is the nearest neighbour is not a matter of degree.
    LIGANDS = {"L_near": "CCc1ccccc1", "L_query": "CCCc1ccccc1", "L_far": "OCC1OC(O)C(O)C(O)C1O"}

    @pytest.fixture
    def smiles(self, tmp_path):
        path = tmp_path / "lig.tsv"
        pd.DataFrame({"Drug_ID": list(self.LIGANDS), "Drug": list(self.LIGANDS.values())}).to_csv(
            path, sep="\t", index=False
        )
        return str(path)

    @pytest.fixture
    def similarity(self, tmp_path):
        """P1 and P1_homolog are 90% identical; P_far is in the table but aligns only
        to itself, which is how MMseqs2 reports an unrelated protein."""
        path = tmp_path / "sim.tsv"
        pd.DataFrame(
            {
                "Target_ID_1": ["P1", "P1", "P1_homolog", "P_far"],
                "Target_ID_2": ["P1", "P1_homolog", "P1_homolog", "P_far"],
                "identity": [1.0, 0.9, 1.0, 1.0],
            }
        ).to_csv(path, sep="\t", index=False)
        return str(path)

    def _model(self, smiles, similarity, **kwargs):
        from pliers.models.pli.baseline import SimilarityKNN

        return SimilarityKNN(smiles=smiles, prot_similarity=similarity, **kwargs)

    def test_nearest_pair_decides(self, smiles, similarity):
        """Same protein, one similar and one dissimilar ligand: the similar one wins."""
        train = pd.DataFrame({"Drug_ID": ["L_near", "L_far"], "Target_ID": ["P1", "P1"], "Y": [1.0, 0.0]})
        model = self._model(smiles, similarity, k=1, task="reg")
        model.fit(train)
        assert model.predict_pair("P1", "L_query") == 1.0

    def test_a_homologue_carries_an_unseen_protein(self, smiles, similarity):
        """The cold-protein case: P1_homolog is not in training, but P1 is, so the floor
        is not the label mean."""
        train = pd.DataFrame({"Drug_ID": ["L_near", "L_far"], "Target_ID": ["P1", "P1"], "Y": [1.0, 0.0]})
        model = self._model(smiles, similarity, k=1, task="reg")
        model.fit(train)
        assert model.predict_pair("P1_homolog", "L_query") == 1.0

    def test_unknown_entity_falls_back_to_the_training_mean(self, smiles, similarity):
        """An entity absent from the similarity tables must not match an arbitrary one."""
        train = pd.DataFrame({"Drug_ID": ["L_near", "L_far"], "Target_ID": ["P1", "P1"], "Y": [1.0, 0.0]})
        model = self._model(smiles, similarity, k=1, task="reg")
        model.fit(train)
        assert model.predict_pair("P_unknown", "L_query") == 0.5
        assert model.predict_pair("P1", "L_unknown") == 0.5

    def test_a_known_protein_with_no_homologue_in_training_falls_back(self, smiles, similarity):
        """P_far is in the similarity table but aligns to nothing in training, so every
        weight is zero: the honest answer is the prior, not some arbitrary neighbour.
        The training labels are 1 and 0 so that the prior (0.5) cannot be mistaken for
        a copied label."""
        train = pd.DataFrame({"Drug_ID": ["L_near", "L_far"], "Target_ID": ["P1", "P1"], "Y": [1.0, 0.0]})
        model = self._model(smiles, similarity, k=1, task="reg")
        model.fit(train)
        assert model.predict_pair("P_far", "L_query") == 0.5

    def test_k_averages_more_than_one_neighbour(self, smiles, similarity):
        train = pd.DataFrame({"Drug_ID": ["L_near", "L_far"], "Target_ID": ["P1", "P1"], "Y": [1.0, 0.0]})
        one = self._model(smiles, similarity, k=1, task="reg")
        two = self._model(smiles, similarity, k=2, task="reg")
        one.fit(train)
        two.fit(train)
        assert one.predict_pair("P1", "L_query") == 1.0
        assert 0.0 < two.predict_pair("P1", "L_query") < 1.0

    def test_k_below_one_is_refused(self, smiles, similarity):
        with pytest.raises(ValueError, match="at least 1"):
            self._model(smiles, similarity, k=0)

    def test_report_includes_the_similarity_floor_only_when_asked(self, smiles, similarity, tmp_path):
        split = tmp_path / "split.tsv"
        pd.DataFrame(
            {
                "Drug_ID": ["L_near", "L_far", "L_query", "L_near"],
                "Target_ID": ["P1", "P1", "P1", "P1_homolog"],
                "Y": [1, 0, 1, 0],
                "split": ["train", "train", "test", "test"],
            }
        ).to_csv(split, sep="\t", index=False)
        assert "similarity_knn" not in report(str(split))
        with_sim = report(str(split), smiles=smiles, prot_similarity=similarity)
        assert "similarity_knn" in with_sim
        # Same metrics as the label-only rows, plus the neighbourhood it averaged: a floor
        # is not interpretable without the `k` that produced it.
        assert set(with_sim["similarity_knn"]) - {"k"} == set(with_sim["max"])
        assert with_sim["similarity_knn"]["k"] == 5
        assert report(str(split), smiles=smiles, prot_similarity=similarity, k=1)["similarity_knn"]["k"] == 1


class TestBootstrap:
    """An interval on the floor, so a deterministic baseline is not compared against a
    model's multi-seed mean with no error bar on one side."""

    @pytest.fixture
    def split_file(self, tmp_path):
        """200 pairs over 10 proteins and 10 ligands.

        The label leans on the protein (positive rate 0.7 for the first five, 0.3 for the
        rest) but is not determined by it, so the floor is informative without being
        perfect. A perfect floor would pin every metric at exactly 1.0 and no resampling
        could move it, which says nothing about the interval.
        """
        rows = []
        for p in range(10):
            for d in range(10):
                y = int((p < 5) != (d % 4 == 0))
                for split in ("train", "test"):
                    rows.append({"Drug_ID": f"D{d}", "Target_ID": f"P{p}", "Y": y, "split": split})
        path = tmp_path / "split.tsv"
        pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
        return str(path)

    def test_interval_brackets_the_point_estimate(self, split_file):
        from pliers.models.pli.baseline.run import intervals

        scored = intervals("protein_ligand_max", split_file, n=200)
        for metric, row in scored.items():
            assert row["lo"] <= row["value"] <= row["hi"], metric

    def test_the_same_seed_gives_the_same_interval(self, split_file):
        from pliers.models.pli.baseline.run import intervals

        assert intervals("protein_ligand_max", split_file, n=100, seed=1) == intervals(
            "protein_ligand_max", split_file, n=100, seed=1
        )

    def test_a_different_seed_moves_it(self, split_file):
        from pliers.models.pli.baseline.run import intervals

        assert intervals("protein_ligand_max", split_file, n=100, seed=1) != intervals(
            "protein_ligand_max", split_file, n=100, seed=2
        )

    def test_fewer_pairs_widen_it(self, split_file, tmp_path):
        """The property that makes the interval worth reporting at all."""
        from pliers.models.pli.baseline.run import intervals

        wide = pd.read_csv(split_file, sep="\t")
        held_out = wide[wide["split"] == "test"]
        # Both protein groups, or the floor predicts one constant for the whole subset
        # and AUROC is pinned at 0.5 with no spread for reasons that have nothing to do
        # with sample size.
        small = pd.concat(
            [
                wide[wide["split"] == "train"],
                held_out[held_out["Target_ID"] == "P0"].head(6),
                held_out[held_out["Target_ID"] == "P9"].head(6),
            ]
        )
        path = tmp_path / "small.tsv"
        small.to_csv(path, sep="\t", index=False)

        big = intervals("protein_ligand_max", split_file, n=300)["auc"]
        few = intervals("protein_ligand_max", str(path), n=300)["auc"]
        assert (few["hi"] - few["lo"]) > (big["hi"] - big["lo"])

    def test_an_empty_split_raises(self, split_file):
        from pliers.models.pli.baseline import ProteinLigandMax

        with pytest.raises(ValueError, match="No rows with split"):
            ProteinLigandMax(task="class").bootstrap(split_file, split="val")

    def test_a_single_class_test_set_raises(self, tmp_path):
        """Every draw holds one class, so no draw has an AUROC; say so instead of
        reporting an interval built from zeros."""
        from pliers.models.pli.baseline import ProteinLigandMax

        path = tmp_path / "one_class.tsv"
        pd.DataFrame(
            {
                "Drug_ID": ["A", "B", "A", "B"],
                "Target_ID": ["P1", "P1", "P2", "P2"],
                "Y": [1, 1, 1, 1],
                "split": ["train", "train", "test", "test"],
            }
        ).to_csv(path, sep="\t", index=False)
        with pytest.raises(ValueError, match="No usable bootstrap draw"):
            ProteinLigandMax(task="class").bootstrap(str(path), n=50)
