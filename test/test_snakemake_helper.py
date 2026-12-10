"""Regression tests for config naming.

`Namer` decides every artifact filename in the workflow, so a name that depends on
anything other than the config's *content* silently orphans previously built datasets.
"""

import pytest
from snakemake_helper import PLM_DEFAULTS, Namer, normalise_features


@pytest.fixture
def namer():
    return Namer(8)


class TestOrderIndependence:
    """`json.dumps` and `dict` iteration both follow insertion order.

    YAML preserves the order keys were written in, so swapping two lines in a config
    file - a change with no semantic content whatsoever - used to produce a different
    hash, a different filename, and a rebuild of everything downstream.
    """

    def test_flat_key_order_does_not_change_the_name(self, namer):
        a = {"method": "random", "train": 0.7, "val": 0.2}
        b = {"val": 0.2, "method": "random", "train": 0.7}
        assert namer(a) == namer(b)

    def test_nested_key_order_does_not_change_the_name(self, namer):
        a = {"prots": {"features": {"method": "distance", "node_feats": "label"}}}
        b = {"prots": {"features": {"node_feats": "label", "method": "distance"}}}
        assert namer(a) == namer(b)

    def test_letter_prefix_is_order_independent_too(self, namer):
        """The prefix is built by iterating the flattened config, not just the hash."""
        a = {"aaa": "xylophone", "zzz": "banana"}
        b = {"zzz": "banana", "aaa": "xylophone"}
        assert namer(a).split("_")[0] == namer(b).split("_")[0]


class TestNamesStillDiscriminate:
    """Order-independence must not collapse genuinely different configs together."""

    def test_a_changed_value_changes_the_name(self, namer):
        a = {"method": "random", "train": 0.7}
        b = {"method": "target", "train": 0.7}
        assert namer(a) != namer(b)

    def test_a_changed_number_changes_the_name(self, namer):
        """Numbers contribute no letter, so only the hash can distinguish these."""
        a = {"method": "random", "train": 0.7}
        b = {"method": "random", "train": 0.8}
        assert namer(a) != namer(b)

    def test_swapped_values_between_keys_change_the_name(self, namer):
        """Same multiset of values, different assignment - the hash must catch it."""
        a = {"one": "alpha", "two": "beta"}
        b = {"one": "beta", "two": "alpha"}
        assert namer(a) != namer(b)


class TestIgnoredKeys:
    """`source`/`target` are paths, so they contribute no letter to the readable prefix.

    They do still enter the hash. That is deliberate: `davis.yaml` and
    `bindingdb_kd.yaml` are identical apart from `source`, so dropping it would give
    them the same name.
    """

    @pytest.mark.parametrize("key", ["source", "target"])
    def test_location_keys_contribute_no_letter(self, namer, key):
        base = {"method": "random"}
        assert namer({**base, key: "/somewhere/else"}).split("_")[0] == "r"

    @pytest.mark.parametrize("key", ["source", "target"])
    def test_location_keys_still_change_the_hash(self, namer, key):
        base = {"method": "random"}
        assert namer(base) != namer({**base, key: "/somewhere/else"})

    def test_get_name_and_explain_name_agree(self, namer, capsys):
        """The two used to disagree about whether `target` contributes a letter."""
        config = {"method": "random", "source": "a/b", "target": "c/d"}
        explained = namer.explain_name(config)
        capsys.readouterr()
        assert explained == namer.get_name(config)


class TestPublishedNamesAreStable:
    """Every published dataset name is a hash of the config that built it.

    This is why the rename from RINDTI to PLIERS deliberately left the config keys and
    values alone - `drugs:`, `prots:`, `target`, `cluster_drug`, and the
    `Drug_ID`/`Target_ID` columns all kept their old spelling. `config/pli/quickstart.yaml`
    pins the name below on disk, and the paper's supplementary files cite names built the
    same way, so a renamed key would orphan all of them at once.
    """

    PINNED = "nlpncnndlwr_5f8b1046"

    def test_the_quickstart_dataset_name_is_unchanged(self, namer, snakemake_config):
        snakemake_config["source"] = "test/test_data/resources"
        assert namer(snakemake_config) == self.PINNED

    def test_renaming_a_config_key_would_orphan_it(self, namer, snakemake_config):
        """The guard above is only worth having if a renamed key really does change it."""
        snakemake_config["source"] = "test/test_data/resources"
        snakemake_config["ligands"] = snakemake_config.pop("drugs")
        assert namer(snakemake_config) != self.PINNED


class TestHashCutoff:
    def test_cutoff_limits_the_hash_length(self):
        config = {"method": "random"}
        assert len(Namer(8)(config).split("_")[1]) == 8
        assert len(Namer(None)(config).split("_")[1]) == 32


class TestNormaliseFeatures:
    """The `esm` alias and the explicit `plm` form must name the same artifact, and the
    structure arm must not be renamed by the existence of a `plm` option."""

    @staticmethod
    def _config(method, **plm):
        features = {"method": method, "distance": {"threshold": 7}, "node_feats": "label", "edge_feats": "none"}
        if plm:
            features["plm"] = plm
        return {"seed": 42, "prots": {"features": features}}

    def test_alias_and_explicit_form_name_the_same_artifact(self):
        with pytest.warns(DeprecationWarning):
            alias = normalise_features(self._config("esm"))
        explicit = normalise_features(self._config("plm"))
        assert Namer(8)(alias["prots"]) == Namer(8)(explicit["prots"])

    def test_the_alias_warns_and_means_the_default_model(self):
        with pytest.warns(DeprecationWarning, match="deprecated"):
            config = normalise_features(self._config("esm"))
        assert config["prots"]["features"]["method"] == "plm"
        assert config["prots"]["features"]["plm"]["model_id"] == "facebook/esm1b_t33_650M_UR50S"

    def test_user_keys_win_and_the_rest_are_filled(self):
        config = normalise_features(self._config("plm", model_id="facebook/esm2_t6_8M_UR50D", layer=4))
        plm = config["prots"]["features"]["plm"]
        assert (plm["model_id"], plm["layer"]) == ("facebook/esm2_t6_8M_UR50D", 4)
        assert plm["batch_tokens"] == PLM_DEFAULTS["batch_tokens"]

    def test_a_different_model_is_a_different_artifact(self):
        a = normalise_features(self._config("plm"))
        b = normalise_features(self._config("plm", model_id="facebook/esm2_t6_8M_UR50D"))
        assert Namer(8)(a["prots"]) != Namer(8)(b["prots"])

    def test_the_structure_arm_is_untouched(self):
        before = self._config("distance")
        after = normalise_features(self._config("distance"))
        assert after == before
        assert Namer(8)(after["prots"]) == Namer(8)(before["prots"])
