from pathlib import Path

import pandas as pd
import pytest
from snakemake.utils import update_config, validate

from pliers.utils import IterDict, read_config

from .conftest import SNAKEMAKE_CONFIG_DIR, TEST_CONFIG, _only_result, run_snakemake

# rglob, not listdir: the one-factor-at-a-time pipeline ablation lives in the
# config/snakemake/ablation/ subdirectory, and a flat listdir both missed those configs
# and handed the directory itself to read_config as if it were one.
snakemake_configs = sorted(
    str(path) for path in Path(SNAKEMAKE_CONFIG_DIR).rglob("*.yaml") if path.name != "default.yaml"
)


@pytest.mark.snakemake
@pytest.mark.slow
class TestSnakeMake:
    """Runs all snakemake tests."""

    @pytest.mark.parametrize("config_file", snakemake_configs)
    def test_configs(self, snakemake_config: dict, config_file: dict):
        """Every shipped config must validate against the schema.

        Sweep configs hold lists where the schema wants scalars, since
        ``run_snakemake.py`` expands them into one run each. Expand them the same
        way here so that each resulting run is validated, rather than exempting
        them from the check.
        """
        update_config(snakemake_config, read_config(config_file))
        for expanded in IterDict()(snakemake_config):
            validate(expanded, "workflow/schemas/config.schema.yaml")

    @pytest.mark.parametrize("method", ["whole", "plddt", "bsite", "template"])
    def test_structures(self, method: str, snakemake_config: dict, tmpdir_factory: str):
        """Test the various structure-parsing methods."""
        snakemake_config["prots"]["structs"]["method"] = method
        run_snakemake(snakemake_config, tmpdir_factory)

    @pytest.mark.parametrize("features", ["distance"])
    def test_features(self, features: str, snakemake_config: dict, tmpdir_factory: str):
        """Test the graph creation methods.

        ``plm`` is covered separately by :meth:`test_features_plm`, which needs the
        optional ``transformers`` dependency and downloads a checkpoint.
        """
        snakemake_config["prots"]["features"]["method"] = features
        run_snakemake(snakemake_config, tmpdir_factory)

    @pytest.mark.parametrize("method", ["plm", "esm"])
    def test_features_plm(self, method: str, snakemake_config: dict, tmpdir_factory: str):
        """The protein-language-model featurisation, end to end, on a small public model.

        ``esm`` is the deprecated alias and must run the same rule.
        """
        pytest.importorskip("transformers", reason="needs the optional `plm` extra: uv sync --extra plm")
        snakemake_config["prots"]["features"]["method"] = method
        snakemake_config["prots"]["features"]["plm"] = {"model_id": "facebook/esm2_t6_8M_UR50D", "device": "cpu"}
        run_snakemake(snakemake_config, tmpdir_factory)

    @pytest.mark.parametrize("node_feats", ["label", "onehot"])
    @pytest.mark.parametrize("edge_feats", ["distance", "none"])
    def test_prot_encodings(
        self,
        node_feats: str,
        edge_feats: str,
        snakemake_config: dict,
        tmpdir_factory: str,
    ):
        """Test the encoding methods for prot nodes and edges."""
        snakemake_config["prots"]["features"]["node_feats"] = node_feats
        snakemake_config["prots"]["features"]["edge_feats"] = edge_feats
        run_snakemake(snakemake_config, tmpdir_factory)

    @pytest.mark.parametrize("node_feats", ["label", "onehot", "rich", "glycan"])
    @pytest.mark.parametrize("edge_feats", ["label", "onehot", "none"])
    def test_drug_encodings(
        self,
        node_feats: str,
        edge_feats: str,
        snakemake_config: dict,
        tmpdir_factory: str,
    ):
        """Test the encoding methods for drug nodes and edges."""
        snakemake_config["drugs"]["node_feats"] = node_feats
        snakemake_config["drugs"]["edge_feats"] = edge_feats
        run_snakemake(snakemake_config, tmpdir_factory)

    def test_random_split(self, snakemake_config: dict, tmpdir_factory: str):
        """The random split, built all the way to ``prepare_all``."""
        snakemake_config["split_data"]["method"] = "random"
        run_snakemake(snakemake_config, tmpdir_factory)

    @pytest.mark.parametrize(
        "split, id_col, clusters",
        [
            ("target", "Target_ID", None),
            ("drug", "Drug_ID", None),
            # Scaffold grouping is checked per molecule here; that Bemis-Murcko cores
            # themselves do not span splits is covered by TestScaffoldGroups.
            ("scaffold", "Drug_ID", None),
            ("cluster_target", "Target_ID", "cluster_prots"),
            ("cluster_drug", "Drug_ID", "cluster_drugs"),
            # Doubly cold: grouped on protein clusters, so the protein side is the one
            # checked here. That neither axis spans a split is covered by TestSplitBlocks.
            ("cluster_both", "Target_ID", "cluster_prots"),
        ],
    )
    def test_cold_split_does_not_leak(
        self, split: str, id_col: str, clusters: str, snakemake_config: dict, tmpdir_factory: str
    ):
        """No entity, or cluster of entities, is in more than one split.

        Built only as far as ``split_data``. Five proteins and five ligands cannot be
        dealt 70/20/10 by entity, so the test split usually comes out empty, and the
        ``baseline`` rule rightly refuses an empty test split. The full build is
        covered by ``test_random_split``; what a cold split adds is the grouping.

        ``cluster_target`` builds the MMseqs2 conda environment on first run; the CI
        job that runs these already has miniforge.
        """
        snakemake_config["split_data"]["method"] = split
        if split == "cluster_both":
            # Only the diagonal blocks survive, so the default 70/20/10 over five clusters
            # per axis loses the test split entirely and `split_blocks` rightly raises.
            # 40/20 is the shallowest split that fills all three on this fixture.
            snakemake_config["split_data"].update(train=0.4, val=0.2)
        root = run_snakemake(snakemake_config, tmpdir_factory, targets=["split_data"])
        assert not (root / "results" / "prepare_all").exists(), "built past split_data"

        inter = pd.read_csv(_only_result(root, "split_data"), sep="\t")
        assert (inter["split"] == "train").any(), "train split is empty"
        groups = inter[id_col]
        if clusters:
            # cluster_prots also holds mmseqs' intermediate *_ids.tsv and *_cluster.tsv.
            table = [
                path
                for path in sorted((root / "results" / clusters).glob("*.tsv"))
                if not path.name.endswith(("_ids.tsv", "_cluster.tsv"))
            ]
            assert len(table) == 1, f"expected one cluster table, got {table}"
            groups = groups.map(pd.read_csv(table[0], sep="\t", index_col=id_col)["cluster"])
            assert groups.notna().all(), "an interaction has no cluster"
        splits_per_group = inter.assign(group=groups).groupby("group")["split"].nunique()
        assert (splits_per_group == 1).all(), f"groups in several splits:\n{splits_per_group[splits_per_group > 1]}"

    def test_prot_similarity(self, snakemake_config: dict, tmpdir_factory: str):
        """The all-vs-all identity table the similarity baseline reads.

        Built only as far as `prot_similarity`, which is not an input of `prepare_all`:
        the search costs an MMseqs2 run that an ordinary build has no use for.
        """
        root = run_snakemake(snakemake_config, tmpdir_factory, targets=["prot_similarity"])
        # The search's own .m8, .log and tmp dir land beside the table, as they do for
        # cluster_prots, so the one result has to be picked out rather than assumed.
        results = [p for p in sorted((root / "results" / "prot_similarity").glob("*.tsv"))]
        assert len(results) == 1, f"expected one identity table, got {results}"
        table = pd.read_csv(results[0], sep="\t")

        assert not table.empty, "no protein pair aligned"
        assert table["identity"].between(0, 1).all(), "identity outside [0, 1]"
        # One row per unordered pair, and every protein aligned to itself.
        pairs = set(zip(table["Target_ID_1"], table["Target_ID_2"], strict=True))
        assert not {(b, a) for a, b in pairs if a != b} & pairs, "both directions kept"
        self_hits = table[table["Target_ID_1"] == table["Target_ID_2"]]
        assert (self_hits["identity"] == 1.0).all(), "a protein is not identical to itself"

    @pytest.mark.parametrize("log", [True, False])
    def test_task_reg(self, log: bool, snakemake_config: dict, tmpdir_factory: str):
        """The regression task, which no test covered.

        `reg` is not a drop-in swap for `class`: `parse_dataset.py` raises unless
        filtering is `all` and sampling is `none`, since both assume binary labels.
        That is exactly what `config/snakemake/{davis,kiba}_reg.yaml` pin, so pin it
        here too.
        """
        snakemake_config["parse_dataset"]["task"] = "reg"
        snakemake_config["parse_dataset"]["filtering"] = "all"
        snakemake_config["parse_dataset"]["sampling"] = "none"
        snakemake_config["parse_dataset"]["log"] = log
        run_snakemake(snakemake_config, tmpdir_factory)

    @pytest.mark.parametrize("filtering", ["all", "posneg"])
    @pytest.mark.parametrize("sampling", ["none", "over", "under"])
    def test_parse_dataset(self, filtering: str, sampling: str, snakemake_config: dict, tmpdir_factory: str):
        """Test the dataset filtering and sampling methods."""
        snakemake_config["parse_dataset"]["filtering"] = filtering
        snakemake_config["parse_dataset"]["sampling"] = sampling
        run_snakemake(snakemake_config, tmpdir_factory)


def _rule_outputs(seed: int) -> dict:
    """Every rule's output paths, from parsing the Snakefile - nothing is executed."""
    from snakemake.api import SnakemakeApi
    from snakemake.settings.types import ConfigSettings, ResourceSettings

    with SnakemakeApi() as api:
        workflow = api.workflow(
            snakefile=Path("workflow/Snakefile"),
            config_settings=ConfigSettings(configfiles=[Path(TEST_CONFIG)], config={"seed": seed}),
            resource_settings=ResourceSettings(cores=1),
        )._workflow
        return {rule.name: list(rule.output) for rule in workflow.rules}


def test_seed_names_exactly_the_seeded_stages():
    """Output names are a hash of a stage's config, and `seed` is top-level.

    parse_dataset and split_data used to hash only their own sections, so a re-seeded
    run found the old files under the same names and silently reused them. The
    deterministic stages must stay shared, or every new seed re-featurises everything.
    """
    # `dataset_stats` and `report` each describe one seeded dataset, so they are named
    # like `prepare_all`.
    seeded = {"parse_dataset", "split_data", "baseline", "prepare_all", "dataset_stats", "report"}
    a, b = _rule_outputs(42), _rule_outputs(1)
    assert {rule for rule in a if a[rule] != b[rule]} == seeded
