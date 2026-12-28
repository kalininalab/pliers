"""Tests for the HTML dataset report.

It computes nothing, so what matters is that nothing a reader needs is dropped on the way
from the two JSONs to the page - above all the leakage verdict, which is the one number
the page exists to put in front of someone before they trust a result.
"""

import pytest

from pliers.report import render, write_report

STATS = {
    "pickle": "nlpncnndlwr_83288203.pkl",
    "source": "datasets/davis/resources",
    "raw_interactions": 42123,
    "raw_targets": 442,
    "raw_drugs": 68,
    "targets_with_structure": 379,
    "interactions_after_filtering": 30145,
    "final_interactions": 30129,
    "final_targets": 379,
    "final_drugs": 68,
    "task": "class",
    "unit": "nM",
    "threshold": 100,
    "filtering": "posneg",
    "sampling": "none",
    "positives": 1506,
    "positive_rate": 0.05,
    "split_method": "cluster_target",
    "train_interactions": 21000,
    "train_fraction": 0.7,
    "train_targets": 265,
    "train_drugs": 68,
    "val_interactions": 6000,
    "val_fraction": 0.2,
    "val_targets": 76,
    "val_drugs": 68,
    "test_interactions": 3129,
    "test_fraction": 0.1,
    "test_targets": 38,
    "test_drugs": 68,
    "empty_splits": [],
    "leakage_column": "group",
    "leakage_overlap": 0,
    "prot_count": 379,
    "prot_nodes_mean": 401.3,
    "prot_nodes_median": 380.0,
    "prot_nodes_min": 61,
    "prot_nodes_max": 2049,
    "prot_edges_mean": 1800.5,
    "prot_degree_mean": 9.0,
    "drug_count": 68,
    "drug_nodes_mean": 30.1,
    "drug_nodes_median": 29.0,
    "drug_nodes_min": 12,
    "drug_nodes_max": 60,
}

BASELINES = {
    "max": {"acc": 0.95, "auc": 0.5, "auprc": 0.05, "mcc": 0.0},
    "protein_ligand_max_both": {"acc": 0.95, "auc": 0.843, "auprc": 0.3, "mcc": 0.21},
    "similarity_knn": {"acc": 0.96, "auc": 0.95, "auprc": 0.52, "mcc": 0.44, "k": 5},
}


@pytest.fixture()
def page() -> str:
    return render(STATS, BASELINES)


class TestRender:
    def test_every_section_is_present(self, page: str):
        for heading in ("Attrition", "Labels", "Splits", "Graphs", "Baselines"):
            assert f"<h2>{heading}" in page

    def test_the_attrition_row_is_rendered(self, page: str):
        assert "30,145" in page, "interactions after filtering is missing"

    def test_the_leakage_verdict_is_shown(self, page: str):
        assert "no leakage" in page
        assert "train/test group overlap" in page

    def test_leakage_is_called_out_loudly(self):
        page = render(STATS | {"leakage_overlap": 3}, BASELINES)
        assert "LEAKAGE" in page
        assert "no leakage" not in page

    def test_an_unchecked_split_is_not_reported_as_clean(self):
        page = render(STATS | {"leakage_vacuous": True}, BASELINES)
        assert "NOT CHECKED" in page
        assert "no leakage" not in page

    def test_a_random_split_says_the_check_does_not_apply(self):
        stats = {k: v for k, v in STATS.items() if not k.startswith("leakage")}
        page = render(stats | {"split_method": "random"}, BASELINES)
        assert "not applicable" in page
        assert "LEAKAGE" not in page

    def test_a_degenerate_split_is_called_out(self):
        page = render(STATS | {"empty_splits": ["test"]}, BASELINES)
        assert "DEGENERATE" in page

    def test_the_similarity_floor_carries_its_k(self, page: str):
        assert "similarity_knn (k=5)" in page
        assert "<th>k</th>" not in page, "k rides in the row label, it is not a metric column"

    def test_every_baseline_is_listed(self, page: str):
        for name in BASELINES:
            assert name in page

    def test_regression_renders_the_value_distribution(self):
        stats = STATS | {"task": "reg", "logged": True, "label_mean": 6.0, "label_std": 0.8}
        stats |= {"label_min": 5.0, "label_max": 7.0}
        page = render(stats, {"max": {"mae": 0.6, "mse": 0.7, "ci": 0.5}})
        assert "log10-transformed" in page
        assert "Binarization" not in page

    def test_a_pooled_vector_renders_without_edges(self):
        """The `plm` featurisation is one vector per protein, with no graph."""
        stats = {k: v for k, v in STATS.items() if "edges" not in k and "degree" not in k}
        page = render(stats, BASELINES)
        assert "401.3" in page, "node counts are still reported"
        assert "<h2>Graphs" in page

    def test_values_are_escaped(self):
        """Source paths and split names reach the page as text, not as markup."""
        page = render(STATS | {"source": "datasets/<script>alert(1)</script>"}, BASELINES)
        assert "<script>alert(1)" not in page
        assert "&lt;script&gt;" in page

    def test_trailing_zeros_are_trimmed(self):
        """401.300 residues and a mean degree of 9.000 read as noise, not precision."""
        page = render(STATS, BASELINES)
        assert "401.3<" in page and "401.300" not in page
        assert ">9<" in page, "a whole number loses its decimal point"
        assert "0.843" in page and "0.500" in page, "a floor keeps three places so a column lines up"

    def test_a_missing_number_reads_as_not_available(self):
        page = render(STATS | {"interactions_after_filtering": None}, BASELINES)
        assert "n/a" in page


class TestWriteReport:
    def test_roundtrip_through_files(self, tmp_path):
        import json

        stats_file = tmp_path / "stats.json"
        baseline_file = tmp_path / "baselines.json"
        stats_file.write_text(json.dumps(STATS))
        baseline_file.write_text(json.dumps(BASELINES))
        out = tmp_path / "nested" / "report.html"

        write_report(str(stats_file), str(baseline_file), str(out))
        page = out.read_text()
        assert page.startswith("<!DOCTYPE html>")
        assert "similarity_knn (k=5)" in page

    def test_a_multi_dataset_stats_file_is_refused(self, tmp_path):
        """`dataset_stats.py` writes a list when given a glob; one report covers one."""
        import json

        stats_file = tmp_path / "stats.json"
        baseline_file = tmp_path / "baselines.json"
        stats_file.write_text(json.dumps([STATS, STATS]))
        baseline_file.write_text(json.dumps(BASELINES))
        with pytest.raises(ValueError, match="describes 2 datasets"):
            write_report(str(stats_file), str(baseline_file), str(tmp_path / "r.html"))

    def test_a_single_element_list_is_accepted(self, tmp_path):
        import json

        stats_file = tmp_path / "stats.json"
        baseline_file = tmp_path / "baselines.json"
        stats_file.write_text(json.dumps([STATS]))
        baseline_file.write_text(json.dumps(BASELINES))
        out = tmp_path / "report.html"
        write_report(str(stats_file), str(baseline_file), str(out))
        assert "30,145" in out.read_text()


class TestFigures:
    """The two figures are drawn from the same numbers as the tables beside them.

    Nothing here is computed, so the failure mode is a mark that misstates a value it was
    handed: a bar out of proportion, an axis that starts somewhere other than its tick
    says, or a NaN reaching a coordinate - each of which looks like a result.
    """

    def _widths(self, svg: str) -> list[float]:
        import re

        return [float(w) for w in re.findall(r'width="([\d.]+)" height="22"', svg)]

    def _bar_ends(self, svg: str) -> list[float]:
        import re

        # The path turns the corner 4px early, so its `H` is not the bar's right edge.
        return [float(x) for x in re.findall(r"M170\.0 [\d.]+ H[\d.]+ Q([\d.]+)", svg)]

    def test_the_stage_bars_are_proportional_to_their_counts(self, page: str):
        raw, filtered, final = self._bar_ends(page)
        assert raw > filtered > final, "the bars do not shrink with the counts"
        scale = (raw - 170) / STATS["raw_interactions"]
        assert abs((filtered - 170) / STATS["interactions_after_filtering"] - scale) < 0.01
        assert abs((final - 170) / STATS["final_interactions"] - scale) < 0.01

    def test_the_split_segments_share_the_stage_scale(self, page: str):
        """A segment drawn against its own total would make a 10% test split look large."""
        final = self._bar_ends(page)[-1] - 170
        segments = self._widths(page)
        assert len(segments) == 3
        # Each segment gives up 2px to the gap that separates it from the next.
        assert abs(sum(segments) + 2 * len(segments) - final) < 3

    def test_a_split_that_does_not_sum_to_the_final_count_is_called_out(self):
        page = render(STATS | {"test_interactions": 1129}, BASELINES)
        assert "The splits sum to 28,129, not the final 30,129" in page

    def test_a_split_that_does_sum_is_not(self, page: str):
        assert "The splits sum to" not in page

    def test_the_figure_is_dropped_when_there_is_nothing_to_draw(self):
        counts = ("raw_interactions", "interactions_after_filtering", "final_interactions")
        stats = {k: v for k, v in STATS.items() if k not in counts and not k.endswith("_interactions")}
        attrition = render(stats, BASELINES).split("<h2>Attrition")[1].split("<h2>")[0]
        assert "<svg" not in attrition, "a figure with no counts to draw is dropped, not drawn empty"

    def test_every_floor_is_plotted_against_the_no_skill_line(self, page: str):
        assert "no skill 0.500" in page, "AUROC's no-skill point"
        assert "no skill 0.050" in page, "AUPRC's is the positive rate, not 0.5"

    def test_the_constant_baseline_is_the_line_rather_than_a_row(self, page: str):
        import re

        rows = re.findall(r'class="lab" text-anchor="end">([a-z_]+)</text>', page)
        assert "max" not in rows, "`max` is drawn as the reference line, not as a dot"
        assert "similarity_knn" in rows

    def test_metrics_read_the_other_way_round_stay_out_of_the_plot(self):
        page = render(
            STATS | {"task": "reg"}, {"max": {"mae": 0.6, "ci": 0.5}, "similarity_knn": {"mae": 0.4, "ci": 0.7}}
        )
        plot = page.split("<h2>Baselines")[1].split("<table>")[0]
        assert "CI" in plot and "MAE" not in plot
        assert "mae is in the table below" in plot

    def test_a_nan_never_reaches_a_coordinate(self):
        """`ci` and `rm2` are NaN on a degenerate split; a NaN coordinate draws nothing."""
        floors = {"max": {"ci": 0.5}, "protein_ligand_max_both": {"ci": 0.71}, "similarity_knn": {"ci": float("nan")}}
        page = render(STATS | {"task": "reg"}, floors)
        plot = page.split("<h2>Baselines")[1].split("<table>")[0]
        assert "nan" not in plot.lower()
        assert ">n/a<" in plot, "the row is still drawn, with its value marked unavailable"

    def test_the_axis_starts_where_its_tick_says_it_does(self):
        """A negative MCC widens the axis; the printed tick has to follow it."""
        page = render(STATS, BASELINES | {"protein_ligand_max_both": {"mcc": -0.31, "auc": 0.6}})
        assert ">-0.4<" in page and ">-0.3<" not in page

    def test_a_value_is_never_labelled_outside_the_plot(self):
        """A label flipped to the left of a low dot must not run into the row names."""
        import re

        page = render(STATS, BASELINES | {"protein_ligand_max_both": {"mcc": -0.31, "auc": 0.6}})
        for x in re.findall(r'<text x="(-?[\d.]+)" y="[\d.]+" class="val" text-anchor="end"', page):
            assert float(x) - 6 * 6.4 > 170, "a flipped value label overlaps the label column"
