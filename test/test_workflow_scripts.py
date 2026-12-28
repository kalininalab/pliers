"""Regression tests for the pure helpers in workflow/scripts."""

import os
import tempfile

import biotite.structure as struc
import numpy as np
import pandas as pd
import pytest
import torch
from cluster import (
    cluster_drugs,
    dedup_sequences,
    dedup_smiles,
    parse_mmseqs_clusters,
    parse_mmseqs_identity,
    scaffold_groups,
    write_fasta,
)
from distance_based import Structure, encode_residue
from encd import encd
from parse_structs import (
    best_template,
    organic_atoms,
    parse_structure,
    read_structure,
    select_plddt,
    write_structure,
)
from prot_plm import (
    batches,
    max_residues,
    needs_space_join,
    pool,
    position_offset,
    prepare_text,
    tokenization_is_sane,
    truncation_report,
)
from split_data import (
    GROUP_COL,
    add_group_column,
    allocation_pattern,
    split_blocks,
    split_groups,
    split_random,
)
from utils import get_type, onehot_encode


class TestOnehotEncode:
    """`t[position - 1] = 1` made index 0 wrap onto the last slot."""

    def test_first_class_sets_first_slot(self):
        assert onehot_encode(0, 4) == [1, 0, 0, 0]

    def test_last_class_sets_last_slot(self):
        assert onehot_encode(3, 4) == [0, 0, 0, 1]

    def test_first_and_last_do_not_collide(self):
        assert onehot_encode(0, 4) != onehot_encode(3, 4)

    def test_unknown_is_all_zeros(self):
        assert onehot_encode(None, 4) == [0, 0, 0, 0]

    def test_out_of_range_rejected(self):
        with pytest.raises(IndexError):
            onehot_encode(4, 4)

    def test_every_residue_gets_a_distinct_vector(self):
        vocab = encd["prot"]["node"]
        vectors = {tuple(onehot_encode(i, len(vocab))) for i in vocab.values()}
        assert len(vectors) == len(vocab)


class TestEncodeResidue:
    def test_label_is_one_based(self):
        """0 is reserved as the embedding's padding/unknown index."""
        assert encode_residue("ala", "label") == encd["prot"]["node"]["ala"] + 1

    def test_unknown_residue_label(self):
        """Non-standard residues used to raise KeyError on encd['prot']['node']['unk']."""
        assert encode_residue("xyz", "label") == 0

    def test_unknown_residue_onehot(self):
        assert encode_residue("xyz", "onehot") == [0] * len(encd["prot"]["node"])

    def test_case_insensitive(self):
        assert encode_residue("ALA", "label") == encode_residue("ala", "label")


class TestMultiChain:
    """Residue numbering restarts per chain, so keying on number alone collapsed chains."""

    @staticmethod
    def _atom(chain, num, name="ALA", x=0.0):
        # Columns per the PDB spec: name 13-16, resName 18-20, chainID 22, resSeq 23-26.
        return f"ATOM  {1:>5}  CA  {name} {chain}{num:>4}    {x:>8.3f}{0.0:>8.3f}{0.0:>8.3f}  1.00 50.00           C\n"

    def test_two_chains_stay_distinct(self, tmp_path):
        pdb = tmp_path / "two_chains.pdb"
        pdb.write_text(
            self._atom("A", 1, x=0.0)
            + self._atom("A", 2, x=1.0)
            + self._atom("B", 1, x=2.0)
            + self._atom("B", 2, x=3.0)
        )
        struct = Structure(str(pdb), "label")
        assert len(struct.residues) == 4, "chains A and B both number from 1"
        assert struct.get_coords().shape == (4, 3)

    def test_single_chain_unaffected(self, tmp_path):
        pdb = tmp_path / "one_chain.pdb"
        pdb.write_text(self._atom("A", 1) + self._atom("A", 2))
        assert len(Structure(str(pdb), "label").residues) == 2

    @pytest.mark.parametrize("node_feats", ["label", "onehot"])
    def test_node_dtype_matches_feature_kind(self, tmp_path, node_feats):
        """Training picks Embedding vs Linear from the tensor dtype (`utils.get_type`).

        One-hot rows used to come out as int64, were read as labels, and the
        protein encoder crashed on the first batch.
        """
        pdb = tmp_path / "one_chain.pdb"
        pdb.write_text(self._atom("A", 1) + self._atom("A", 2, name="XYZ", x=1.0))
        assert get_type(Structure(str(pdb), node_feats).get_graph(7), "x") == node_feats


class TestSplitRandom:
    """`val_frac` is a fraction of the whole, but was applied to the post-train remainder."""

    @pytest.fixture
    def inter(self):
        return pd.DataFrame({"Drug_ID": [f"D{i}" for i in range(1000)], "Y": [0, 1] * 500})

    @pytest.mark.parametrize(
        ("train_frac", "val_frac"),
        [(0.7, 0.2), (0.8, 0.1), (0.6, 0.2)],
    )
    def test_realised_fractions_match_config(self, inter, train_frac, val_frac):
        out = split_random(inter, train_frac=train_frac, val_frac=val_frac)
        counts = out["split"].value_counts(normalize=True)
        assert counts["train"] == pytest.approx(train_frac, abs=0.02)
        assert counts["val"] == pytest.approx(val_frac, abs=0.02)
        assert counts["test"] == pytest.approx(1 - train_frac - val_frac, abs=0.02)

    def test_nothing_lost_or_duplicated(self, inter):
        out = split_random(inter, train_frac=0.7, val_frac=0.2)
        assert len(out) == len(inter)
        assert set(out["Drug_ID"]) == set(inter["Drug_ID"])


class TestDedupSequences:
    """W6: Davis carries exact duplicate sequences under different Target_IDs, so a
    plain cold-target split trains and tests on the same protein."""

    def test_duplicates_share_a_representative(self):
        groups = dedup_sequences({"A": "MKV", "B": "MKV", "C": "AAA"})
        assert groups["A"] == groups["B"]
        assert groups["C"] != groups["A"]

    def test_every_id_survives(self):
        """Rows must not be dropped: prepare_all filters interactions against the
        protein pickle, so a lost Target_ID silently shrinks the dataset."""
        seqs = {"A": "MKV", "B": "MKV", "C": "AAA"}
        assert dedup_sequences(seqs).keys() == seqs.keys()

    def test_representative_is_deterministic(self):
        """Alphabetically first, not insertion-ordered - the clustering happens
        upstream of the split seed, so it has to be reproducible on its own."""
        assert dedup_sequences({"B": "MKV", "A": "MKV"})["B"] == "A"
        assert dedup_sequences({"A": "MKV", "B": "MKV"})["B"] == "A"


class TestClusterDrugs:
    """Leader clustering over ECFP4/Tanimoto. Never materialises the full matrix:
    GLASS has 165,691 ligands, i.e. ~55 GB of condensed float32 distances."""

    ETHANOL = "CCO"
    PROPANOL = "CCCO"
    BENZENE = "c1ccccc1"

    def test_identical_molecules_cluster_together(self):
        groups = cluster_drugs({"a": self.ETHANOL, "b": self.ETHANOL}, cutoff=0.6)
        assert groups["a"] == groups["b"]

    def test_dissimilar_molecules_do_not(self):
        groups = cluster_drugs({"a": self.ETHANOL, "b": self.BENZENE}, cutoff=0.6)
        assert groups["a"] != groups["b"]

    def test_cutoff_of_one_only_merges_identical(self):
        groups = cluster_drugs({"a": self.ETHANOL, "b": self.PROPANOL}, cutoff=1.0)
        assert groups["a"] != groups["b"]

    def test_unparseable_smiles_gets_its_own_cluster(self):
        """It cannot be shown similar to anything, and it must not be dropped."""
        groups = cluster_drugs({"a": self.ETHANOL, "bad": "not a molecule"}, cutoff=0.6)
        assert groups["bad"] == "bad"
        assert groups.keys() == {"a", "bad"}

    def test_deterministic_across_input_order(self):
        mols = {"a": self.ETHANOL, "b": self.PROPANOL, "c": self.BENZENE}
        forward = cluster_drugs(mols, cutoff=0.4)
        backward = cluster_drugs(dict(reversed(list(mols.items()))), cutoff=0.4)
        assert forward == backward

    def test_rejects_a_nonsense_cutoff(self):
        with pytest.raises(ValueError, match="drug_similarity"):
            cluster_drugs({"a": self.ETHANOL}, cutoff=0)


class TestMmseqsIO:
    """Target_IDs contain dots and parentheses (Davis `RSK1(KinDom.1-N-terminal)`),
    which MMseqs2 mangles, so FASTA headers are surrogates mapped back afterwards."""

    def test_roundtrip_through_surrogate_ids(self, tmp_path):
        seqs = {"RSK1(KinDom.1-N-terminal)": "MKV", "plain": "MKV"}
        fasta = tmp_path / "p.fasta"
        mapping = write_fasta(seqs, str(fasta))
        assert set(mapping.values()) == set(seqs)
        assert "(" not in fasta.read_text().split("\n")[0]

        clusters = tmp_path / "c.tsv"
        surrogates = sorted(mapping)
        clusters.write_text("".join(f"{surrogates[0]}\t{s}\n" for s in surrogates))
        assignment = parse_mmseqs_clusters(str(clusters), mapping)
        assert len(set(assignment.values())) == 1
        assert assignment.keys() == seqs.keys()

    def test_unassigned_sequence_is_an_error(self, tmp_path):
        """Silently dropping a target would shrink the dataset downstream."""
        seqs = {"A": "MKV", "B": "AAA"}
        fasta = tmp_path / "p.fasta"
        mapping = write_fasta(seqs, str(fasta))
        clusters = tmp_path / "c.tsv"
        clusters.write_text("s0\ts0\n")
        with pytest.raises(ValueError, match="did not assign"):
            parse_mmseqs_clusters(str(clusters), mapping)


class TestMmseqsIdentity:
    """The all-vs-all table behind the similarity baseline. MMseqs reports identity over
    the alignment only, so coverage has to be folded in or a local hit reads as 1.0."""

    MAPPING = {"s0": "P1", "s1": "P2", "s2": "P3"}

    def _write(self, tmp_path, rows):
        path = tmp_path / "search.m8"
        path.write_text("".join("\t".join(str(f) for f in row) + "\n" for row in rows))
        return str(path)

    def test_full_length_exact_match_is_one(self, tmp_path):
        path = self._write(tmp_path, [("s0", "s1", 1.0, 100, 100, 100)])
        assert parse_mmseqs_identity(path, self.MAPPING)[("P1", "P2")] == 1.0

    def test_a_local_hit_is_scaled_by_coverage(self, tmp_path):
        """A 30-residue exact match inside two 700-residue kinases is not identity 1."""
        path = self._write(tmp_path, [("s0", "s1", 1.0, 30, 700, 700)])
        assert parse_mmseqs_identity(path, self.MAPPING)[("P1", "P2")] == pytest.approx(30 / 700)

    def test_the_longer_sequence_sets_the_denominator(self, tmp_path):
        """Matching a short protein entirely against a long one is partial coverage, the
        same standard as the clustering rule's `-c 0.8 --cov-mode 0`."""
        path = self._write(tmp_path, [("s0", "s1", 1.0, 100, 100, 500)])
        assert parse_mmseqs_identity(path, self.MAPPING)[("P1", "P2")] == pytest.approx(0.2)

    def test_the_table_is_symmetrised_upwards(self, tmp_path):
        """A search can align A to B and not the reverse, or score the two differently."""
        path = self._write(tmp_path, [("s0", "s1", 0.5, 100, 100, 100), ("s1", "s0", 0.8, 100, 100, 100)])
        identities = parse_mmseqs_identity(path, self.MAPPING)
        assert identities[("P1", "P2")] == 0.8
        assert ("P2", "P1") not in identities

    def test_an_unaligned_pair_is_absent(self, tmp_path):
        """Absent, not zero: the caller decides what a missing alignment means."""
        path = self._write(tmp_path, [("s0", "s1", 1.0, 100, 100, 100)])
        assert ("P1", "P3") not in parse_mmseqs_identity(path, self.MAPPING)

    def test_blank_lines_are_skipped(self, tmp_path):
        path = tmp_path / "search.m8"
        path.write_text("s0\ts1\t1.0\t100\t100\t100\n\n")
        assert len(parse_mmseqs_identity(str(path), self.MAPPING)) == 1


class TestIdentityTable:
    """The table the similarity baseline reads, which has to list every protein.

    MMseqs' prefilter can drop a sequence so completely that not even its self-hit is
    reported. Such a protein is then absent from the search output, and without a self
    row it is absent from `SimilarityKNN`'s matrix too - so the baseline cannot find it
    and quietly answers the training mean for every pair that uses it.
    """

    MAPPING = {"s0": "P0", "s1": "P1", "s2": "P_unaligned"}

    @pytest.fixture
    def search(self, tmp_path):
        path = tmp_path / "search.m8"
        # P_unaligned appears nowhere, not even against itself.
        path.write_text("s0\ts0\t1.0\t100\t100\t100\ns1\ts1\t1.0\t100\t100\t100\ns0\ts1\t0.5\t100\t100\t100\n")
        return str(path)

    def test_every_protein_is_its_own_nearest_neighbour(self, search):
        from prot_similarity import identity_table

        table = identity_table(search, self.MAPPING)
        selves = table[table["Target_ID_1"] == table["Target_ID_2"]]
        assert set(selves["Target_ID_1"]) == set(self.MAPPING.values())
        assert (selves["identity"] == 1.0).all()

    def test_a_protein_the_search_never_aligned_is_still_listed(self, search):
        from prot_similarity import identity_table

        table = identity_table(search, self.MAPPING)
        assert "P_unaligned" in set(table["Target_ID_1"]) | set(table["Target_ID_2"])

    def test_aligned_pairs_are_not_overwritten(self, search):
        from prot_similarity import identity_table

        table = identity_table(search, self.MAPPING)
        pair = table[(table["Target_ID_1"] == "P0") & (table["Target_ID_2"] == "P1")]
        assert pair["identity"].item() == pytest.approx(0.5)


class TestGroupedSplit:
    """W5/W6 reduce to: attach a grouping column, then split on it. `split_groups`
    already accepts any column, so nothing about the split itself changes."""

    @pytest.fixture
    def inter(self):
        # 60 targets, paired up into 30 groups.
        targets = [f"T{i}" for i in range(60)]
        return pd.DataFrame({"Target_ID": targets * 5, "Y": [0, 1] * 150})

    @pytest.fixture
    def assignment(self):
        return {f"T{i}": f"T{i - i % 2}" for i in range(60)}

    def test_no_group_spans_two_splits(self, inter, assignment):
        """The guarantee the cold-cluster split exists to provide."""
        out = split_groups(add_group_column(inter, "Target_ID", assignment), col_name=GROUP_COL)
        assert (out.groupby(GROUP_COL)["split"].nunique() == 1).all()

    def test_nothing_lost_or_duplicated(self, inter, assignment):
        out = split_groups(add_group_column(inter, "Target_ID", assignment), col_name=GROUP_COL)
        assert len(out) == len(inter)
        assert set(out["Target_ID"]) == set(inter["Target_ID"])

    def test_unknown_id_becomes_its_own_group(self, inter):
        """An ID missing from the assignment must not be dropped or crash."""
        out = add_group_column(inter, "Target_ID", {"T0": "T0"})
        assert out.loc[out["Target_ID"] == "T5", GROUP_COL].unique().tolist() == ["T5"]
        assert len(out) == len(inter)

    def test_all_three_splits_are_populated(self, inter, assignment):
        out = split_groups(add_group_column(inter, "Target_ID", assignment), col_name=GROUP_COL)
        assert set(out["split"]) == {"train", "val", "test"}


class TestDoublyColdSplit:
    """`cluster_both`: both axes are held out at once and only the diagonal blocks of the
    protein-cluster x ligand-cluster matrix survive."""

    @pytest.fixture
    def inter(self):
        # A full 40 x 40 matrix, clustered pairwise into 20 groups per axis.
        rows = [(f"T{i}", f"D{j}") for i in range(40) for j in range(40)]
        return pd.DataFrame(rows, columns=["Target_ID", "Drug_ID"]).assign(Y=0)

    @pytest.fixture
    def prot_assignment(self):
        return {f"T{i}": f"PC{i // 2}" for i in range(40)}

    @pytest.fixture
    def drug_assignment(self):
        return {f"D{j}": f"DC{j // 2}" for j in range(40)}

    @pytest.fixture
    def out(self, inter, prot_assignment, drug_assignment):
        np.random.seed(0)
        return split_blocks(inter, prot_assignment, drug_assignment)

    def test_no_cluster_on_either_axis_spans_two_splits(self, out, prot_assignment, drug_assignment):
        """The guarantee the doubly-cold split exists to provide: a test pair shares
        neither its protein cluster nor its ligand cluster with any other split."""
        for axis, assignment in (("Target_ID", prot_assignment), ("Drug_ID", drug_assignment)):
            clusters = out.assign(_c=out[axis].map(assignment)).groupby("_c")["split"].nunique()
            assert (clusters == 1).all(), f"a {axis} cluster spans two splits"

    def test_only_diagonal_blocks_survive(self, out, inter):
        """Off-diagonal pairs are dropped, not reassigned, so roughly
        train^2 + val^2 + test^2 of the interactions remain."""
        assert len(out) < len(inter)
        assert 0.4 < len(out) / len(inter) < 0.7

    def test_group_column_names_the_block(self, out):
        assert out[GROUP_COL].str.match(r"^PC\d+\|DC\d+$").all()

    def test_an_empty_split_raises(self):
        """Two clusters per axis cannot fill three splits, and a silently missing test
        set is worse than a crash."""
        rows = [(f"T{i}", f"D{j}") for i in range(2) for j in range(2)]
        inter = pd.DataFrame(rows, columns=["Target_ID", "Drug_ID"]).assign(Y=0)
        with pytest.raises(ValueError, match="empty"):
            split_blocks(inter, {"T0": "PC0", "T1": "PC1"}, {"D0": "DC0", "D1": "DC1"})


class TestParseStructs:
    """The biotite replacement for the PyMOL structure-parsing scripts."""

    QUERY = "test/test_data/resources/structures/A5A4K9.pdb"
    TEMPLATE = "test/test_data/resources/templates/5cgd.pdb"

    @pytest.fixture
    def query(self):
        return read_structure(self.QUERY)

    @pytest.fixture
    def template(self):
        return read_structure(self.TEMPLATE)

    def test_plddt_keeps_whole_residues(self, query):
        """The PyMOL version thresholded atoms, so a residue could lose its CA.

        `distance_based.Structure` builds one node per CA, so a residue without one
        silently vanished from the graph while its neighbours stayed.
        """
        selected = select_plddt(query, 70)
        kept = set(zip(selected.chain_id, selected.res_id, strict=True))
        assert len(kept) == struc.get_residue_count(selected)
        # Every atom of a kept residue is present, not only those above the threshold.
        in_kept = [(c, r) in kept for c, r in zip(query.chain_id, query.res_id, strict=True)]
        assert selected.array_length() == sum(in_kept)

    def test_plddt_threshold_is_exclusive_and_ordered(self, query):
        """A higher threshold may never keep more than a lower one."""
        counts = [struc.get_residue_count(select_plddt(query, t)) for t in (50, 70, 90)]
        assert counts == sorted(counts, reverse=True)
        assert 0 < counts[-1] < struc.get_residue_count(query)

    def test_plddt_keeps_only_confident_residues(self, query):
        selected = select_plddt(query, 70)
        assert (selected[selected.atom_name == "CA"].b_factor > 70).all()

    def test_best_template_picks_the_higher_score(self, query):
        """With one real template and one copy of the query, the query must win."""
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            twin = os.path.join(tmp, "twin.pdb")
            shutil.copy(self.QUERY, twin)
            _, path, score = best_template(query, [self.TEMPLATE, twin])
        assert path == twin
        assert score > 0.9  # a structure aligned against itself

    def test_best_template_needs_a_template(self, query):
        with pytest.raises(ValueError, match="no templates"):
            best_template(query, [])

    def test_organic_excludes_water_and_ions(self, template):
        organic = organic_atoms(template)
        assert organic.array_length() > 0
        assert not struc.filter_solvent(organic).any()
        assert not struc.filter_monoatomic_ions(organic).any()
        assert not struc.filter_amino_acids(organic).any()

    @pytest.mark.parametrize("method", ["bsite", "template"])
    def test_selection_is_a_strict_subset(self, method, query):
        """Both template methods narrow the structure; neither may invent residues."""
        params = {"bsite": {"radius": 5}, "template": {"radius": 2}}
        result = parse_structure(self.QUERY, method, params, [self.TEMPLATE])
        assert 0 < struc.get_residue_count(result) < struc.get_residue_count(query)
        assert set(result.res_id) <= set(query.res_id)

    def test_bsite_stays_near_the_ligand(self, query):
        """Every selected residue must have an atom within the radius, by construction."""
        radius = 5
        result = parse_structure(self.QUERY, "bsite", {"bsite": {"radius": radius}}, [self.TEMPLATE])
        fitted, _, _ = best_template(query, [self.TEMPLATE])
        ligand = organic_atoms(fitted)
        distances = np.linalg.norm(result.coord[:, None, :] - ligand.coord[None, :, :], axis=-1)
        # Per residue, not per atom: `br.` pulls in atoms that are themselves far away.
        for res_id in set(result.res_id):
            assert distances[result.res_id == res_id].min() <= radius

    def test_empty_selection_is_rejected(self):
        """The old pipeline wrote a zero-residue PDB and failed much later."""
        with pytest.raises(ValueError, match="selected no atoms"):
            parse_structure(self.QUERY, "plddt", {"plddt": {"threshold": 100}})

    def test_unknown_method_is_rejected(self):
        with pytest.raises(ValueError, match="unknown structure method"):
            parse_structure(self.QUERY, "whole", {})

    def test_roundtrip_is_readable_by_the_graph_builder(self, query):
        """The output has to stay a plain PDB: `distance_based` parses fixed columns."""
        result = select_plddt(query, 70)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.pdb")
            write_structure(path, result)
            parsed = Structure(path, "label")
        assert len(parsed.residues) == struc.get_residue_count(result)


class TestSplitGroups:
    """`min(len(subset), int(bin_size * frac))` measured the proportions against
    bin_size rather than the bin in hand, so the final partial bin was always biased
    toward train and a dataset with fewer than bin_size entities went entirely to it."""

    @staticmethod
    def _inter(n_entities, rows_each=5):
        return pd.DataFrame(
            {"Target_ID": [f"T{i}" for i in range(n_entities)] * rows_each, "Y": 0},
        )

    @staticmethod
    def _per_entity(out):
        return out.drop_duplicates("Target_ID")["split"].value_counts().to_dict()

    def test_pattern_sums_to_bin_size(self):
        assert len(allocation_pattern(10, 0.7, 0.2)) == 10
        assert allocation_pattern(10, 0.7, 0.2).count("train") == 7
        assert allocation_pattern(10, 0.7, 0.2).count("val") == 2
        assert allocation_pattern(10, 0.7, 0.2).count("test") == 1

    def test_pattern_rejects_impossible_fractions(self):
        with pytest.raises(ValueError, match="exceed 1"):
            allocation_pattern(10, 0.8, 0.5)

    @pytest.mark.parametrize("n_entities", [60, 200])
    def test_full_bins_hit_the_configured_fractions(self, n_entities):
        counts = self._per_entity(split_groups(self._inter(n_entities)))
        assert counts["train"] / n_entities == pytest.approx(0.7, abs=0.02)
        assert counts["val"] / n_entities == pytest.approx(0.2, abs=0.02)
        assert counts["test"] / n_entities == pytest.approx(0.1, abs=0.02)

    def test_fewer_entities_than_a_bin_do_not_all_go_to_train(self):
        """Five targets used to produce train=5, val=0, test=0, every time.

        Five entities cannot be divided 70/20/10 exactly, so which splits a single draw
        reaches is chance - the guarantee is that train no longer swallows all of them.
        """
        counts = self._per_entity(split_groups(self._inter(5)))
        assert counts.get("train", 0) < 5
        assert sum(counts.values()) == 5

    def test_every_split_is_reachable_with_fewer_entities_than_a_bin(self):
        """Across draws, all three splits come up - the allocation is unbiased, not
        merely less biased."""
        seen = set()
        for _ in range(50):
            seen.update(self._per_entity(split_groups(self._inter(5))))
        assert seen == {"train", "val", "test"}

    def test_partial_bin_is_not_all_train(self):
        """Ranks 10-12 of a 13-entity list form the short bin."""
        seen = set()
        for _ in range(25):
            out = split_groups(self._inter(13))
            per_entity = out.drop_duplicates("Target_ID").set_index("Target_ID")["split"]
            seen.update(per_entity[f"T{i}"] for i in (10, 11, 12))
        assert seen == {"train", "val", "test"}

    def test_every_entity_is_assigned(self):
        out = split_groups(self._inter(37))
        assert out["split"].notna().all()
        assert set(out["Target_ID"]) == {f"T{i}" for i in range(37)}

    def test_an_entity_lands_in_exactly_one_split(self):
        out = split_groups(self._inter(37))
        per_entity = out.groupby("Target_ID")["split"].nunique()
        assert (per_entity == 1).all()


class TestDedupSmiles:
    """The ligand-side counterpart of dedup_sequences, which had no counterpart: a
    `target` split collapsed identical sequences while a `drug` split grouped on the raw
    Drug_ID, so the two cold splits controlled leakage to different standards."""

    def test_identical_molecules_share_a_representative(self):
        groups = dedup_smiles({"A": "c1ccccc1", "B": "C1=CC=CC=C1", "C": "CCO"})
        assert groups["A"] == groups["B"]
        assert groups["C"] != groups["A"]

    def test_representative_is_stable(self):
        """Alphabetically first, so a rebuild reproduces the same grouping."""
        assert dedup_smiles({"B": "CCO", "A": "OCC"})["B"] == "A"

    def test_unparseable_smiles_gets_its_own_group(self):
        groups = dedup_smiles({"A": "CCO", "X": "not a molecule", "Y": "also not"})
        assert groups["X"] == "X"
        assert groups["Y"] == "Y"

    def test_nothing_is_dropped(self):
        ids = {"A": "CCO", "B": "OCC", "X": "!!!", "C": "c1ccccc1"}
        assert set(dedup_smiles(ids)) == set(ids)


class TestScaffoldGroups:
    """Bemis-Murcko grouping for `method: scaffold`, which asks whether the test set
    holds a core never seen in training - not whether its molecules are similar."""

    def test_shared_core_shares_a_representative(self):
        """Aspirin and salicylic acid both reduce to benzene; caffeine does not."""
        groups = scaffold_groups(
            {
                "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
                "salicylic": "OC(=O)c1ccccc1O",
                "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
            }
        )
        assert groups["aspirin"] == groups["salicylic"]
        assert groups["caffeine"] != groups["aspirin"]

    def test_acyclic_molecules_share_one_group(self):
        """They have no core to differ in, so grouping them cannot leak a scaffold."""
        groups = scaffold_groups({"A": "CCCCO", "B": "CC(=O)NCC", "ring": "c1ccccc1"})
        assert groups["A"] == groups["B"]
        assert groups["ring"] != groups["A"]

    def test_unparseable_smiles_gets_its_own_group(self):
        groups = scaffold_groups({"A": "c1ccccc1", "X": "not a molecule"})
        assert groups["X"] == "X"

    def test_representative_is_stable_and_nothing_is_dropped(self):
        ids = {"B": "CC(=O)Oc1ccccc1C(=O)O", "A": "OC(=O)c1ccccc1O", "X": "!!!"}
        groups = scaffold_groups(ids)
        assert set(groups) == set(ids)
        assert groups["B"] == "A"


class TestPlmTruncation:
    """A model's context stops somewhere (1022 residues for ESM-1b) and the pipeline cut
    longer chains silently. The structure arm uses the whole chain, so in the comparison
    the two arms are meant to make, a truncated protein is a confound that has to be
    disclosed."""

    def test_short_sequences_are_untouched(self):
        assert truncation_report({"a": "M" * 100, "b": "M" * 1022}, 1022) == (0, 0)

    def test_counts_and_worst_excess_are_reported(self):
        assert truncation_report({"a": "M" * 1522, "b": "M" * 1100, "c": "M" * 10}, 1022) == (2, 500)

    def test_the_limit_is_the_models_not_a_constant(self):
        assert truncation_report({"a": "M" * 600, "b": "M" * 400}, 510) == (1, 90)

    def test_a_model_without_a_limit_truncates_nothing(self):
        assert truncation_report({"a": "M" * 100_000}, None) == (0, 0)


class TestPlmLimit:
    """The values below are what the real checkpoints report, not what one would hope for:
    the ESM tokenizers say `int(1e30)`, so the limit has to come from the config."""

    PLACEHOLDER = int(1e30)

    def test_esm1b_resolves_to_the_number_the_pipeline_always_used(self):
        assert max_residues(self.PLACEHOLDER, 1026, 2, position_offset=position_offset("esm", 1)) == 1022

    def test_esm2_is_cut_where_it_was_trained(self):
        assert max_residues(self.PLACEHOLDER, 1026, 2, position_offset=position_offset("esm", 1)) == 1022

    def test_forgetting_the_offset_gives_a_limit_that_crashes(self):
        """Documents the bug this guards against: 1024 residues is 1026 tokens, one past the end."""
        assert max_residues(self.PLACEHOLDER, 1026, 2) == 1024

    def test_bert_has_no_offset(self):
        assert position_offset("bert", 0) == 0
        assert max_residues(512, 512, 2) == 510

    def test_the_tighter_of_tokenizer_and_config_wins(self):
        assert max_residues(512, 1026, 2) == 510

    def test_the_huggingface_placeholder_means_no_limit(self):
        # ProtT5: relative positions, so the tokenizer reports int(1e30) and the config has no limit.
        assert max_residues(self.PLACEHOLDER, None, 1) is None

    def test_override_wins(self):
        assert max_residues(self.PLACEHOLDER, 1026, 2, override=300) == 300

    def test_the_limit_is_exactly_what_a_model_can_run(self):
        """The property that matters, against a real (tiny, random) ESM-1b-shaped model:
        the computed limit runs, one residue more does not."""
        pytest.importorskip("transformers")
        from transformers import EsmConfig, EsmModel

        config = EsmConfig(
            vocab_size=33,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=1026,
            pad_token_id=1,
            position_embedding_type="absolute",
        )
        model = EsmModel(config).eval()
        limit = max_residues(
            self.PLACEHOLDER,
            config.max_position_embeddings,
            2,
            position_offset=position_offset("esm", config.pad_token_id),
        )

        def run(n_residues):
            ids = torch.full((1, n_residues + 2), 5)
            with torch.no_grad():
                model(input_ids=ids, attention_mask=torch.ones_like(ids))

        run(limit)
        with pytest.raises(IndexError):
            run(limit + 1)


class TestPlmPool:
    """Mean over residue positions only; cls, eos and padding must not leak in."""

    # One sequence, five positions: cls, three residues, eos. Each position is a distinct
    # constant vector so a wrong mask changes the answer.
    hidden = torch.tensor([[[100.0, 100.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [-100.0, -100.0]]])
    special = torch.tensor([[1, 0, 0, 0, 1]])

    def test_pools_exactly_the_residue_rows(self):
        out = pool(self.hidden, torch.ones(1, 5, dtype=torch.long), self.special)
        assert torch.allclose(out, torch.tensor([[3.0, 4.0]]))

    def test_differs_from_the_naive_mean(self):
        naive = self.hidden.mean(dim=1)
        out = pool(self.hidden, torch.ones(1, 5, dtype=torch.long), self.special)
        assert not torch.allclose(out, naive)

    def test_padding_is_excluded(self):
        padded = torch.cat([self.hidden, torch.full((1, 3, 2), 1e6)], dim=1)
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
        special = torch.tensor([[1, 0, 0, 0, 1, 1, 1, 1]])
        assert torch.allclose(pool(padded, mask, special), torch.tensor([[3.0, 4.0]]))

    def test_a_sequence_with_no_residues_is_an_error(self):
        with pytest.raises(RuntimeError, match="no residue tokens"):
            pool(self.hidden, torch.ones(1, 5, dtype=torch.long), torch.ones(1, 5, dtype=torch.long))


class TestPlmTokenization:
    class Stub:
        """A tokenizer reduced to what ``tokenization_is_sane`` looks at."""

        unk_token_id = 0

        def __init__(self, per_residue: bool, needs_spaces: bool = False):
            self.per_residue, self.needs_spaces = per_residue, needs_spaces

        def __call__(self, text, add_special_tokens=False):
            if self.needs_spaces and " " not in text:
                return {"input_ids": [0]}  # the whole sequence is one [UNK]
            n = len(text.replace(" ", "")) if self.per_residue else 1
            return {"input_ids": list(range(1, n + 1))}

    def test_per_residue_tokenizer_is_sane(self):
        assert tokenization_is_sane(self.Stub(per_residue=True), space_join=False)

    def test_prottrans_without_spaces_is_refused(self):
        """The failure the guard exists for: finite, plausible vectors that mean nothing."""
        assert not tokenization_is_sane(self.Stub(per_residue=True, needs_spaces=True), space_join=False)

    def test_prottrans_with_spaces_is_accepted(self):
        assert tokenization_is_sane(self.Stub(per_residue=True, needs_spaces=True), space_join=True)

    def test_a_subword_tokenizer_is_refused(self):
        assert not tokenization_is_sane(self.Stub(per_residue=False), space_join=False)

    def test_space_join_by_family_and_override(self):
        assert needs_space_join("t5") and needs_space_join("bert") and needs_space_join("albert")
        assert not needs_space_join("esm")
        assert needs_space_join("esm", True) and not needs_space_join("t5", False)

    def test_prepare_text_spaces_residues_and_maps_rare_ones(self):
        assert prepare_text("MKUZ", space_join=True) == "M K X X"
        assert prepare_text("MKUZ", space_join=False) == "MKUZ"


class TestPlmBatches:
    def test_every_index_appears_once_and_batches_respect_the_budget(self):
        lengths = [500, 10, 300, 20, 20, 800]
        groups = batches(lengths, batch_tokens=1000)
        assert sorted(i for g in groups for i in g) == list(range(len(lengths)))
        assert all(len(g) * max(lengths[i] for i in g) <= 1000 or len(g) == 1 for g in groups)

    def test_a_sequence_over_the_budget_gets_its_own_batch(self):
        assert [5000] in [[[5000, 10, 10][i] for i in g] for g in batches([5000, 10, 10], 100)]


class TestClusteredSplitsAreLeakageFree:
    """The paper calls these splits leakage-aware; this is the property that claims.

    `dataset_stats.py` checks the shipped artifacts, which only tells you about the
    datasets that were built. These assert the property of the splitter itself: no
    cluster may appear on both sides of the train/test boundary, so no test pair has a
    relative in training. `split_random` is the control -- it is expected to leak, and
    a run in which it does not would mean the fixture, not the splitter, decides.
    """

    @pytest.fixture
    def inter(self):
        """60 proteins in 20 clusters of 3, 45 ligands in 15 clusters of 3, fully crossed."""
        prot = [f"P{i}" for i in range(60)]
        drug = [f"D{j}" for j in range(45)]
        pairs = [(p, d) for p in prot for d in drug]
        return pd.DataFrame(
            {
                "Target_ID": [p for p, _ in pairs],
                "Drug_ID": [d for _, d in pairs],
                "Y": [(i % 2) for i in range(len(pairs))],
            }
        )

    @pytest.fixture
    def prot_clusters(self):
        return {f"P{i}": f"PC{i // 3}" for i in range(60)}

    @pytest.fixture
    def drug_clusters(self):
        return {f"D{j}": f"DC{j // 3}" for j in range(45)}

    @staticmethod
    def _crossing(out, col):
        """Values of `col` that occur in both the train and the test split."""
        by = out.groupby(col)["split"].agg(set)
        return {g for g, s in by.items() if {"train", "test"} <= s}

    def test_one_sided_cluster_split_keeps_clusters_whole(self, inter, prot_clusters):
        out = split_groups(add_group_column(inter, "Target_ID", prot_clusters), col_name=GROUP_COL)
        assert self._crossing(out, GROUP_COL) == set()
        assert self._crossing(out, "Target_ID") == set()

    def test_doubly_cold_holds_out_both_axes(self, inter, prot_clusters, drug_clusters):
        out = split_blocks(inter, prot_clusters, drug_clusters)
        train = out[out["split"] == "train"]
        test = out[out["split"] == "test"]
        assert set(train["Target_ID"].map(prot_clusters)) & set(test["Target_ID"].map(prot_clusters)) == set()
        assert set(train["Drug_ID"].map(drug_clusters)) & set(test["Drug_ID"].map(drug_clusters)) == set()
        assert set(train["Target_ID"]) & set(test["Target_ID"]) == set()
        assert set(train["Drug_ID"]) & set(test["Drug_ID"]) == set()

    def test_doubly_cold_keeps_only_diagonal_blocks(self, inter, prot_clusters, drug_clusters):
        """Every surviving pair's two cluster ids must agree on their split."""
        out = split_blocks(inter, prot_clusters, drug_clusters)
        assert len(out) < len(inter)
        prot_of = out.groupby(out["Target_ID"].map(prot_clusters))["split"].agg(set)
        drug_of = out.groupby(out["Drug_ID"].map(drug_clusters))["split"].agg(set)
        assert all(len(s) == 1 for s in prot_of), "a protein cluster spans two splits"
        assert all(len(s) == 1 for s in drug_of), "a ligand cluster spans two splits"

    def test_the_random_split_does_leak(self, inter, prot_clusters):
        """The control: without clustering, relatives land on both sides."""
        out = split_random(inter)
        out = add_group_column(out, "Target_ID", prot_clusters)
        assert self._crossing(out, "Target_ID"), "random split kept every protein to one side"
        assert self._crossing(out, GROUP_COL), "random split kept every cluster whole"
