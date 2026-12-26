"""One self-contained HTML page describing a built dataset.

Renders what the pipeline has already computed: ``dataset_stats``' JSON and the
``baseline`` JSON written beside the same split. No metric is computed here - the point
is that the numbers a reader needs to judge a result (what was discarded, how the split
was drawn, whether it leaks, and the floors the result has to clear) stop being spread
over a pickle and two hash-named files.

    pliers-report <dataset_stats.json> <baseline.json> --output report.html
"""

import html
import json
import os

from .models.metrics import SIMILARITY_BASELINES

# Metric order per task, so the columns read the way the manuscript's tables do. Anything
# unrecognised is appended alphabetically rather than dropped.
METRIC_ORDER = ("auc", "auprc", "acc", "mcc", "ci", "rm2", "pearson", "spearman", "explained_variance", "mae", "mse")

# The PLIERS mark ("Handles": one handle is the protein, the other the ligand), inline so
# the page stays self-contained. Its first group is the white sticker edge meant for dark
# backgrounds: invisible on this one, and kept so the mark travels wherever the page goes.
LOGO = '<svg class="logo" role="img" aria-label="PLIERS" viewBox="-6 -6 140 140"><g stroke-linejoin="round" stroke-linecap="round"><g><path d="M70 64 L92 77 L84 97 L101 113" fill="none" stroke="#ffffff" stroke-width="23.5"/><path d="M83.5 77.0 a8.5 8.5 0 1 0 17.0 0 a8.5 8.5 0 1 0 -17.0 0 Z" fill="#ffffff" stroke="#ffffff" stroke-width="14.0"/><path d="M75.5 97.0 a8.5 8.5 0 1 0 17.0 0 a8.5 8.5 0 1 0 -17.0 0 Z" fill="#ffffff" stroke="#ffffff" stroke-width="14.0"/><path d="M92.5 113.0 a8.5 8.5 0 1 0 17.0 0 a8.5 8.5 0 1 0 -17.0 0 Z" fill="#ffffff" stroke="#ffffff" stroke-width="14.0"/><path d="M60.4 76.8 L59.7 76.9 L58.4 76.4 L56.7 75.5 L54.4 74.2 L51.8 72.7 L49.0 71.2 L46.1 69.7 L43.3 68.6 L40.8 67.7 L38.7 67.4 L37.1 67.5 L36.1 68.1 L29.2 81.1 L30.0 80.2 L31.5 79.6 L33.7 79.4 L36.3 79.6 L39.4 79.9 L42.5 80.5 L45.7 81.2 L48.6 82.0 L51.1 82.6 L53.1 83.0 L54.4 83.1 L55.1 82.8 Z" fill="#ffffff" stroke="#ffffff" stroke-width="13.100000000000001"/><path d="M52.0 88.7 L51.3 89.2 L49.9 89.5 L47.9 89.5 L45.3 89.5 L42.3 89.4 L39.0 89.3 L35.8 89.3 L32.7 89.5 L30.0 89.9 L27.9 90.6 L26.5 91.4 L25.8 92.4 L23.8 108.7 L24.3 107.5 L25.6 106.3 L27.6 105.2 L30.1 104.3 L33.1 103.4 L36.3 102.6 L39.6 101.9 L42.6 101.3 L45.1 100.7 L47.2 100.1 L48.5 99.4 L49.1 98.7 Z" fill="#ffffff" stroke="#ffffff" stroke-width="13.100000000000001"/><path d="M55.4 51.4 L54.7 52.3 L54.3 53.8 L54.4 56.0 L54.8 58.6 L55.6 61.6 L56.6 64.6 L57.7 67.7 L58.7 70.5 L59.7 72.9 L60.3 74.8 L60.6 76.1 L60.4 76.8 L55.1 82.8 L55.1 82.0 L54.5 80.8 L53.4 79.2 L51.8 77.1 L50.0 74.7 L48.2 72.1 L46.4 69.4 L44.9 66.8 L43.7 64.4 L43.1 62.3 L43.0 60.7 L43.5 59.7 Z" fill="#ffffff" stroke="#ffffff" stroke-width="13.100000000000001"/><path d="M36.1 68.1 L35.8 69.2 L36.2 70.8 L37.3 72.6 L38.9 74.8 L40.9 77.1 L43.2 79.4 L45.5 81.6 L47.7 83.6 L49.6 85.4 L51.0 86.8 L51.9 87.9 L52.0 88.7 L49.1 98.7 L48.8 97.8 L47.8 96.7 L46.2 95.4 L43.9 94.0 L41.4 92.4 L38.6 90.7 L35.9 88.9 L33.4 87.1 L31.4 85.3 L29.9 83.7 L29.2 82.2 L29.2 81.1 Z" fill="#ffffff" stroke="#ffffff" stroke-width="13.100000000000001"/><path d="M25.8 92.4 L26.0 93.7 L27.0 95.0 L28.6 96.5 L30.9 98.0 L33.6 99.5 L36.5 101.0 L39.5 102.4 L42.3 103.8 L44.6 105.0 L46.4 106.2 L47.6 107.3 L47.9 108.3 L48.0 123.3 L47.5 122.1 L46.2 120.9 L44.3 119.8 L41.8 118.7 L38.8 117.6 L35.7 116.4 L32.6 115.2 L29.7 113.9 L27.2 112.7 L25.4 111.3 L24.2 110.0 L23.8 108.7 Z" fill="#ffffff" stroke="#ffffff" stroke-width="13.100000000000001"/><path d="M64.0 25.0 L71.8 29.5 L71.8 38.5 L64.0 43.0 L56.2 38.5 L56.2 29.5 Z" fill="#ffffff" stroke="#ffffff" stroke-width="14.0"/><path d="M 78.0 62 C 76.0 53 68.0 50 60.0 46 C 52.0 41 51.0 30 60.0 23 L 60.0 3 L 51.0 3 C 41.0 14 34.0 30 37.0 44 C 40.0 56 50.0 64 60.0 70 Z" fill="#ffffff" stroke="#ffffff" stroke-width="14.0"/><path d="M 50 62 C 52 53 60 50 68 46 C 76 41 77 30 68 23 L 68 3 L 77 3 C 87 14 94 30 91 44 C 88 56 78 64 68 70 Z" fill="#ffffff" stroke="#ffffff" stroke-width="14.0"/><path d="M58.5 58.0 a5.5 5.5 0 1 0 11.0 0 a5.5 5.5 0 1 0 -11.0 0 Z" fill="#ffffff" stroke="#ffffff" stroke-width="14.0"/></g><g><path d="M70 64 L92 77 L84 97 L101 113" fill="none" stroke="#1b1b1f" stroke-width="14.0"/><path d="M70 64 L92 77 L84 97 L101 113" fill="none" stroke="#fbe3a1" stroke-width="5"/><path d="M83.5 77.0 a8.5 8.5 0 1 0 17.0 0 a8.5 8.5 0 1 0 -17.0 0 Z" fill="#fbe3a1" stroke="#1b1b1f" stroke-width="4.5"/><path d="M75.5 97.0 a8.5 8.5 0 1 0 17.0 0 a8.5 8.5 0 1 0 -17.0 0 Z" fill="#fbe3a1" stroke="#1b1b1f" stroke-width="4.5"/><path d="M92.5 113.0 a8.5 8.5 0 1 0 17.0 0 a8.5 8.5 0 1 0 -17.0 0 Z" fill="#fbe3a1" stroke="#1b1b1f" stroke-width="4.5"/><path d="M60.4 76.8 L59.7 76.9 L58.4 76.4 L56.7 75.5 L54.4 74.2 L51.8 72.7 L49.0 71.2 L46.1 69.7 L43.3 68.6 L40.8 67.7 L38.7 67.4 L37.1 67.5 L36.1 68.1 L29.2 81.1 L30.0 80.2 L31.5 79.6 L33.7 79.4 L36.3 79.6 L39.4 79.9 L42.5 80.5 L45.7 81.2 L48.6 82.0 L51.1 82.6 L53.1 83.0 L54.4 83.1 L55.1 82.8 Z" fill="#86b0dc" stroke="#1b1b1f" stroke-width="3.6"/><path d="M52.0 88.7 L51.3 89.2 L49.9 89.5 L47.9 89.5 L45.3 89.5 L42.3 89.4 L39.0 89.3 L35.8 89.3 L32.7 89.5 L30.0 89.9 L27.9 90.6 L26.5 91.4 L25.8 92.4 L23.8 108.7 L24.3 107.5 L25.6 106.3 L27.6 105.2 L30.1 104.3 L33.1 103.4 L36.3 102.6 L39.6 101.9 L42.6 101.3 L45.1 100.7 L47.2 100.1 L48.5 99.4 L49.1 98.7 Z" fill="#86b0dc" stroke="#1b1b1f" stroke-width="3.6"/><path d="M55.4 51.4 L54.7 52.3 L54.3 53.8 L54.4 56.0 L54.8 58.6 L55.6 61.6 L56.6 64.6 L57.7 67.7 L58.7 70.5 L59.7 72.9 L60.3 74.8 L60.6 76.1 L60.4 76.8 L55.1 82.8 L55.1 82.0 L54.5 80.8 L53.4 79.2 L51.8 77.1 L50.0 74.7 L48.2 72.1 L46.4 69.4 L44.9 66.8 L43.7 64.4 L43.1 62.3 L43.0 60.7 L43.5 59.7 Z" fill="#b5d3f2" stroke="#1b1b1f" stroke-width="3.6"/><path d="M36.1 68.1 L35.8 69.2 L36.2 70.8 L37.3 72.6 L38.9 74.8 L40.9 77.1 L43.2 79.4 L45.5 81.6 L47.7 83.6 L49.6 85.4 L51.0 86.8 L51.9 87.9 L52.0 88.7 L49.1 98.7 L48.8 97.8 L47.8 96.7 L46.2 95.4 L43.9 94.0 L41.4 92.4 L38.6 90.7 L35.9 88.9 L33.4 87.1 L31.4 85.3 L29.9 83.7 L29.2 82.2 L29.2 81.1 Z" fill="#b5d3f2" stroke="#1b1b1f" stroke-width="3.6"/><path d="M25.8 92.4 L26.0 93.7 L27.0 95.0 L28.6 96.5 L30.9 98.0 L33.6 99.5 L36.5 101.0 L39.5 102.4 L42.3 103.8 L44.6 105.0 L46.4 106.2 L47.6 107.3 L47.9 108.3 L48.0 123.3 L47.5 122.1 L46.2 120.9 L44.3 119.8 L41.8 118.7 L38.8 117.6 L35.7 116.4 L32.6 115.2 L29.7 113.9 L27.2 112.7 L25.4 111.3 L24.2 110.0 L23.8 108.7 Z" fill="#b5d3f2" stroke="#1b1b1f" stroke-width="3.6"/><path d="M 78.0 62 C 76.0 53 68.0 50 60.0 46 C 52.0 41 51.0 30 60.0 23 L 60.0 3 L 51.0 3 C 41.0 14 34.0 30 37.0 44 C 40.0 56 50.0 64 60.0 70 Z" fill="#ffffff" stroke="#1b1b1f" stroke-width="4.5"/><path d="M 50 62 C 52 53 60 50 68 46 C 76 41 77 30 68 23 L 68 3 L 77 3 C 87 14 94 30 91 44 C 88 56 78 64 68 70 Z" fill="#ffffff" stroke="#1b1b1f" stroke-width="4.5"/><path d="M 80 11 C 85 24 86 36 81 45 C 78 51 73 55 68 58 L 68 67 C 78 62 86 54 88.6 43 C 91 31 86 18 80 11 Z" fill="#e6e7ec" stroke="none" stroke-width="4.5"/><path d="M 50 62 C 52 53 60 50 68 46 C 76 41 77 30 68 23 L 68 3 L 77 3 C 87 14 94 30 91 44 C 88 56 78 64 68 70 Z" fill="none" stroke="#1b1b1f" stroke-width="4.5"/><path d="M58.5 58.0 a5.5 5.5 0 1 0 11.0 0 a5.5 5.5 0 1 0 -11.0 0 Z" fill="#ffffff" stroke="#1b1b1f" stroke-width="4.5"/></g></g></svg>'

# The brand palette, read off the logo artwork: ink, the object's whites, the soft yellow
# that marks the input or the chosen thing, and the two PLIERS blues. Lexend is the brand
# face, linked from nowhere: the page must render with no network.
STYLE = """
body {
  font: 15px/1.55 Lexend, "Trebuchet MS", system-ui, sans-serif;
  color: #1b1b1f; background: #eeeef1; margin: 0; padding: 2.5rem 1rem 3rem;
}
main { max-width: 56rem; margin: 0 auto; }
header { display: flex; align-items: center; gap: 1.1rem; margin-bottom: 1.6rem; }
.logo { width: 72px; height: 72px; flex: none; }
h1 { font-size: 1.5rem; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
p.sub { color: #585a63; margin: .3rem 0 0; font-family: ui-monospace, monospace; font-size: .8rem; }
h2 {
  font-size: 1.05rem; font-weight: 600; margin: 2.2rem 0 .7rem;
  padding-left: .65rem; border-left: 4px solid #86b0dc;
}
table {
  border-collapse: separate; border-spacing: 0; width: 100%; background: #ffffff;
  border: 2px solid #1b1b1f; border-radius: 12px; overflow: hidden; margin-bottom: .9rem;
}
th, td { text-align: right; padding: .42rem .75rem; border-bottom: 1px solid #c9cbd4; }
th:first-child, td:first-child { text-align: left; }
thead th { background: #e6e7ec; font-weight: 600; border-bottom: 2px solid #1b1b1f; }
tbody tr:last-child td { border-bottom: none; }
td.note { text-align: left; color: #585a63; font-size: .85rem; }
tr.highlight td { background: #fbe3a1; }
.ok { color: #1a6b33; font-weight: 600; }
.bad { color: #b3131f; font-weight: 700; }
.warn { color: #80560a; font-weight: 600; }
footer { color: #585a63; font-size: .8rem; margin-top: 2.4rem; }
"""


def _fmt(value) -> str:
    """One value, as a reader wants to see it."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        # Trimmed, not padded: a mean residue count reads as 401.3, and a metric that is
        # genuinely 0.843 keeps all three places.
        return f"{value:,.3f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _cell(value, tag: str = "td", klass: str = "") -> str:
    attr = f' class="{klass}"' if klass else ""
    return f"<{tag}{attr}>{html.escape(_fmt(value))}</{tag}>"


def _table(headers: list, rows: list[list]) -> str:
    """A table whose first column is a label and whose rest are values.

    A cell given as ``(value, tag, class)`` carries that CSS class, which is how the leakage
    verdict is coloured without a second table helper; a whole row given as
    ``(class, cells)`` carries one, which is how the similarity floor is highlighted.
    """
    head = "".join(_cell(h, "th") for h in headers)
    body = ""
    for row in rows:
        klass, row = row if isinstance(row, tuple) else ("", row)
        cells = "".join(_cell(*c) if isinstance(c, tuple) else _cell(c) for c in row)
        body += f'<tr class="{klass}">{cells}</tr>' if klass else f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _attrition(stats: dict) -> str:
    rows = [
        ["Raw interactions", stats.get("raw_interactions")],
        ["Raw targets", stats.get("raw_targets")],
        ["Raw drugs", stats.get("raw_drugs")],
        ["Targets with an AlphaFold structure", stats.get("targets_with_structure")],
        ["Interactions after filtering", stats.get("interactions_after_filtering")],
        ["Final interactions", stats.get("final_interactions")],
        ["Final targets", stats.get("final_targets")],
        ["Final drugs", stats.get("final_drugs")],
    ]
    return _table(["Stage", "Count"], rows)


def _labels(stats: dict) -> str:
    if stats.get("task") == "reg":
        rows = [
            ["Scale", "log10-transformed" if stats.get("logged") else stats.get("unit")],
            ["Mean", stats.get("label_mean")],
            ["Standard deviation", stats.get("label_std")],
            ["Range", f"{_fmt(stats.get('label_min'))} .. {_fmt(stats.get('label_max'))}"],
        ]
    else:
        direction = "<" if stats.get("unit") == "nM" else ">="
        rate = stats.get("positive_rate")
        rows = [
            ["Binarization", f"Y {direction} {_fmt(stats.get('threshold'))} ({_fmt(stats.get('unit'))})"],
            ["Filtering / sampling", f"{_fmt(stats.get('filtering'))} / {_fmt(stats.get('sampling'))}"],
            ["Positives", stats.get("positives")],
            ["Positive rate", f"{rate:.1%}" if isinstance(rate, float) else "n/a"],
        ]
    return _table(["Labels", stats.get("task") or "n/a"], rows)


def _splits(stats: dict) -> str:
    rows = []
    for split in ("train", "val", "test"):
        fraction = stats.get(f"{split}_fraction")
        rows.append(
            [
                split,
                stats.get(f"{split}_interactions"),
                f"{fraction:.1%}" if isinstance(fraction, float) else "n/a",
                stats.get(f"{split}_targets"),
                stats.get(f"{split}_drugs"),
            ]
        )
    table = _table(["Split", "Interactions", "Share", "Targets", "Drugs"], rows)

    checks = []
    if "leakage_overlap" in stats:
        overlap = stats["leakage_overlap"]
        if stats.get("leakage_vacuous"):
            verdict, klass = "NOT CHECKED (no group column; rebuild to check clusters)", "warn"
        else:
            verdict, klass = ("no leakage", "ok") if overlap == 0 else ("LEAKAGE", "bad")
        checks.append([f"train/test {stats.get('leakage_column')} overlap", overlap, (verdict, "td", klass)])
    else:
        checks.append(["Leakage check", "not applicable", ("overlap is expected for this method", "td", "note")])
    if stats.get("empty_splits"):
        checks.append(["Empty splits", ", ".join(stats["empty_splits"]), ("DEGENERATE", "td", "bad")])
    return table + _table(["Check", "Value", "Verdict"], checks)


def _graphs(stats: dict) -> str:
    rows = []
    for kind, label, unit in (("prot", "Proteins", "residues"), ("drug", "Drugs", "atoms")):
        if f"{kind}_count" not in stats:
            continue
        rows.append(
            [
                f"{label} ({unit})",
                stats[f"{kind}_count"],
                stats.get(f"{kind}_nodes_mean"),
                stats.get(f"{kind}_nodes_median"),
                f"{_fmt(stats.get(f'{kind}_nodes_min'))} .. {_fmt(stats.get(f'{kind}_nodes_max'))}",
                # Absent for a pooled language-model vector, which is not a graph.
                stats.get(f"{kind}_edges_mean"),
                stats.get(f"{kind}_degree_mean"),
            ]
        )
    return _table(["Entity", "Unique", "Nodes (mean)", "Median", "Range", "Edges (mean)", "Mean degree"], rows)


def _baselines(baselines: dict) -> str:
    """Every floor, label-only and similarity, as one table of metrics."""
    metrics = {metric for row in baselines.values() for metric in row if metric != "k"}
    ordered = [m for m in METRIC_ORDER if m in metrics] + sorted(metrics - set(METRIC_ORDER))
    rows = []
    for name in sorted(baselines):
        row = baselines[name]
        label = name if "k" not in row else f"{name} (k={_fmt(row['k'])})"
        # Three places, not the trimmed form: a column of floors is read down, and
        # 0.5 beside 0.843 is harder to compare than 0.500 beside 0.843.
        cells = [label] + [f"{row[m]:.3f}" if isinstance(row.get(m), float) else None for m in ordered]
        # The soft yellow means "the chosen thing" in this palette, and among the floors the
        # similarity one is the result a reader is here for.
        rows.append(("highlight", cells) if name in SIMILARITY_BASELINES else cells)
    return _table(["Baseline"] + ordered, rows)


def render(stats: dict, baselines: dict) -> str:
    """The whole page, as one HTML string."""
    source = stats.get("source") or "unknown source"
    sections = [
        ("Attrition", _attrition(stats)),
        ("Labels", _labels(stats)),
        (f"Splits ({_fmt(stats.get('split_method'))})", _splits(stats)),
        ("Graphs", _graphs(stats)),
        ("Baselines", _baselines(baselines)),
    ]
    body = "".join(f"<h2>{html.escape(title)}</h2>{content}" for title, content in sections)
    return (
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>PLIERS dataset report: {html.escape(source)}</title>"
        f"<style>{STYLE}</style></head><body><main>"
        f"<header>{LOGO}<div><h1>{html.escape(source)}</h1>"
        f"<p class='sub'>{html.escape(str(stats.get('pickle', '')))}</p></div></header>"
        f"{body}"
        "<footer>Rendered by pliers-report from the pipeline's own dataset_stats and baseline "
        "JSON. No metric on this page was computed here.</footer>"
        "</main></body></html>\n"
    )


def write_report(stats_file: str, baseline_file: str, output: str) -> str:
    """Render one dataset's report from the two JSONs the pipeline wrote."""
    with open(stats_file) as handle:
        stats = json.load(handle)
    with open(baseline_file) as handle:
        baselines = json.load(handle)
    # `dataset_stats.py` writes a list when given several pickles; one report covers one.
    if isinstance(stats, list):
        if len(stats) != 1:
            raise ValueError(f"{stats_file} describes {len(stats)} datasets, but a report covers one")
        stats = stats[0]

    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w") as handle:
        handle.write(render(stats, baselines))
    print(f"Wrote {output}")
    return output


def report_cli() -> None:
    """``pliers-report <dataset_stats.json> <baseline.json> [--output report.html]``."""
    from argparse import ArgumentParser

    parser = ArgumentParser(
        prog="pliers-report",
        description="Render one self-contained HTML page describing a built dataset.",
        epilog=(
            "Example: pliers-report datasets/davis/results/dataset_stats/<hash>.json "
            "datasets/davis/results/baseline/<split>.json --output davis.html"
        ),
    )
    parser.add_argument("stats", help="dataset_stats JSON for one built dataset")
    parser.add_argument("baselines", help="baseline JSON written beside the same split")
    parser.add_argument("--output", default="report.html", help="where to write the page")
    args = parser.parse_args()
    write_report(args.stats, args.baselines, args.output)


if __name__ == "__main__":
    report_cli()
