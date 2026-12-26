# Reproducing the published results

Everything behind the tables of the PLIERS paper: what to run, in what order,
and where each number in the paper comes from. The quick start in [`README.md`](README.md)
is the five-minute version; this is the campaign.

Three places are involved:

| | What it holds |
|---|---|
| this repository | the pipeline, the model, every config, the template library |
| [`ilsenatorov/rindti`](https://github.com/ilsenatorov/rindti) at tag [`v3.0.0`](https://github.com/ilsenatorov/rindti/tree/v3.0.0) | the code the regression cells and every ablation were run with, under the project's former name |
| the Zenodo record, [doi:10.5281/zenodo.25615655](https://doi.org/10.5281/zenodo.25615655) | a snapshot of this repository at each release from v4.2.0 on, and nothing else |
| the manuscript repository, `ilsenatorov/rindti-paper` (not public) | the collected results (`data/results_summary.csv`), the table and figure generators and the HPC run records |

Paths below that start with `scripts/`, `data/`, `notes/` or `rindti_results/` are
relative to the manuscript repository, not to this one. It is not public, so those steps
cannot be followed from a clone of this repository; the summary metrics are published
as a CSV with the paper's supplementary material.

**Read [What you cannot reproduce exactly](#what-you-cannot-reproduce-exactly) before
starting.** Some of it needs inputs that are fetched at run time and are not pinned.

---

## 0. What the numbers cost

The full campaign is roughly 120 GPU jobs and about 76 prepared datasets. Peak disk for
the PyG caches was ~264 GB, and a single large experiment's cache is ~4.4 GB. On one
machine this is weeks; it was run on an HTCondor pool.

You do not need all of it. Most claims in the paper can be checked from one dataset:
§3 builds Davis, §4 trains it, §5 scores it against the label-only floor.

> **One rule that will cost you a day if you ignore it.** Never run two `snakemake` or
> `run_snakemake.py` invocations against the same checkout at once. The lock lives in a
> single `.snakemake/locks/` directory shared by the whole checkout, not per dataset, so
> concurrent sweeps race on it and fail with unrelated-looking `FileNotFoundError` and
> `CyclicGraphException` tracebacks. Use separate checkouts, or run them one at a time.

## 1. Get the code

```sh
git clone https://github.com/kalininalab/pliers
cd pliers
git checkout v4.2.1
```

v4.0.0 is the first release under the name PLIERS. The published runs were made on the
line that became v3.0.0, under the project's former name RINDTI, in
[`ilsenatorov/rindti`](https://github.com/ilsenatorov/rindti), at tag `v3.0.0`; v4.0.0 is that code with
the package, the CLI and the prose renamed and nothing else. Two fixes that ran as
uncommitted edits on the cluster are in the tree (the PyG cache key, and the
`max_iterations` cap in `align_template`); so are the 17 paper-table configs, the 14
per-dataset ablation clones, and the kinase template library, all of which previously
existed only in the paper repository or on cluster scratch.

v4.0.1 adds the fixes in `CHANGELOG.md`, among them the biotite 2 breakage of `bsite` and
`template` and a leakage check that compares clusters. Use it rather than v4.0.0.

v4.1.0 replaces the `fair-esm` script of the sequence arm with HuggingFace `transformers`. The ESM-1b
weights are the same but the embeddings are not bit-identical; check out v4.0.1 (extra `esm`) to run
that arm through `fair-esm`.

v4.2.0 adds the scaffold and doubly-cold splits and the similarity floor of §5b, and pins torch below
2.16, without which a fresh `pip install` of an earlier release fails at import. The paper's
reference-model classification cells were rerun with v4.2.0, on the split files the v3.0.0
campaign built; its regression cells and all 21 ablations are the original v3.0.0 runs, and each table
says which it reports.

v4.2.1 repairs `get_datasets.py`, which in v4.2.0 fails at import before downloading anything, and keeps
the similarity floor out of the label-only one. The model, training and split code is that of v4.2.0.

**The rename does not move any dataset.** Every configuration key, every configuration
value, the `Drug_ID`/`Target_ID` table columns and the snakemake rule and output
directory names are unchanged, because each dataset's filename is an md5 of the config
that built it (`workflow/scripts/snakemake_helper.py`). A dataset built with v4.0.0
therefore lands under exactly the name v3.0.0 gave it, and the hashes cited in the
supplementary files still resolve. `test/test_snakemake_helper.py::TestPublishedNamesAreStable`
is the regression test for this.

What the rename *does* invalidate is the derived PyG cache: `data/<hash>/processed/*.pt`
holds pickled `TwoGraphData` instances that record the old `rindti.data.data` module path,
so loading one after the rename raises an unpickling error. Delete the caches and let them
rebuild from the `.pkl` datasets, which are plain dicts and DataFrames and are unaffected:

```sh
rm -rf data/*/processed
```

That is CPU-only minutes per dataset. Any `results/baseline/*.json` built before the
rename also carries the old `prot_drug_max_*` keys and is quickest to regenerate (§5).

## 2. Build the environment

```sh
uv sync --locked --extra workflow        # add --extra plm for the ESM-1b arm
```

`uv.lock` is the pinned environment and `uv lock --check` verifies it against
`pyproject.toml`. **MMseqs2 is needed for every build from v4.3.0**, since the similarity
floor of §5b is computed for every split and needs an all-vs-all search; before that it
was needed only for the clustered splits. Either put it on `PATH` or run snakemake with
`--software-deployment-method conda`, which builds it from `workflow/envs/mmseqs.yaml`.

**The GPU campaign did not use this lockfile.** `hpc/Dockerfile` deliberately installs
`-r pyproject.toml --torch-backend=cu129` instead, because `uv.lock` resolves torch
2.13.0 against CUDA 13 wheels while the GPU pool's drivers are CUDA 12.x. The published
runs used torch 2.13.0+cu129. If your numbers differ in the last decimal, this is the
first place to look.

## 3. Build the datasets

Download the raw tables and AlphaFold structures. PyTDC pins `numpy<2` and cannot share
an environment with the training stack, so the downloader declares its dependencies
inline (PEP 723) and runs in its own environment:

```sh
uv run workflow/scripts/get_datasets.py davis --min_num_aa 100 --download_structures true
uv run workflow/scripts/get_datasets.py kiba --min_num_aa 100 --download_structures true
uv run workflow/scripts/get_datasets.py BindingDB_Kd --min_num_aa 100 --download_structures true
```

`--min_num_aa 100` is what the campaign used; the script's own default is unbounded.

Davis lists gene names where AlphaFold is keyed by UniProt accession, so its structures
need reconciling by sequence:

```sh
python workflow/scripts/link_structures.py datasets/davis/resources            # dry run
python workflow/scripts/link_structures.py datasets/davis/resources --apply true
```

For the `template` and `bsite` rows, install the kinase template library (kinase panels
only — BindingDB_Kd spans too many families for this to mean anything):

```sh
for ds in davis kiba; do
  mkdir -p datasets/$ds/resources/templates
  cp resources/templates/*.pdb datasets/$ds/resources/templates/
done
```

Then build. Each command is a sweep over one config; run them one at a time:

```sh
python run_snakemake.py config/snakemake/benchmark_splits_davis.yaml --threads 8
python run_snakemake.py config/snakemake/ablation/structs.yaml --threads 8
python run_snakemake.py config/snakemake/extra/threshold_davis.yaml --threads 8
# ... and so on, per dataset and per axis
```

Check what you built before spending GPU time on it:

```sh
python workflow/scripts/dataset_stats.py 'datasets/*/results/prepare_all/*.pkl' --table dataset_stats.tsv
python workflow/scripts/dataset_index.py 'datasets/*/results/prepare_all/*.pkl' --table index.tsv
```

`dataset_stats.py` exits non-zero on a cold split that leaks an entity across the
train/test boundary, and on an empty `val`/`test`. Both are worth catching here rather
than after a GPU run.

## 4. Train

```sh
pliers-train config/pli/base.yaml \
    --set datamodule.filename=datasets/davis/results/prepare_all/<hash>.pkl \
    --set datamodule.exp_name=davis_random
```

The `<hash>` is the md5 of the config that built the dataset, which `dataset_index.py`
maps back for you. `exp_name` must be unique per job: it names the TensorBoard directory
and nothing else, since the dataset cache is keyed by the pickle alone.

**Seeds.** `config/pli/base.yaml` sets `seed: 42` and `runs: 5`. The per-run seeds are
derived, not listed: `pliers/cli.py` does `seed_everything(42)` and then
`random.sample(range(1, 100), runs)`, so they are reproducible from `(seed, runs)` and
recorded in each run's `hparams.yaml`. The main benchmark and ESM-1b arms use five
seeds, the ablations three.

Splits carry no separate seed and were built once; the uncertainty in the paper is over
training seeds on one split per protocol, not over split draws.

## 5. Score against the label-only floor

The pipeline writes `results/baseline/<split name>.json` for every split it builds, with
all four label-only baselines. To put a model's metrics against it:

```sh
python -m pliers.models.pli.baseline.run score \
    '{"auc": 0.887}' datasets/davis/results/baseline/<split name>.json
```

```
auc        model 0.887  label-only 0.843 BOSS +0.280
```

That reports BOSS: the fraction of the gap between the floor and a perfect score that the
model closes. The floor is the strongest of the four **label-only** baselines **per
metric**, which makes BOSS a lower bound. On AUROC the strongest is always the
protein–ligand average; on MCC it is usually the ligand-only prior, by a wide margin.

The similarity baseline of §5b never enters this floor, however it scores: it reads
sequences and SMILES, so it answers a different question, and scoring against it while
calling the result a label-only BOSS would overstate what the floor knows. Every JSON a
v4.3.0 build writes holds one, and `score` prints it as a second pair on the same line,
adding `similarity_baseline` and `similarity_boss` to the metric's row:

```
auc        model 0.887  label-only 0.843 BOSS +0.280  |  similarity 0.950 BOSS -1.260
```

Both numbers belong in a report. A model above the label-only floor and below the
similarity floor has learnt something the label frequencies do not give away, and nothing
that nearest-neighbour copying does not.

## 5b. The stronger floors: similarity and intervals

The label-only floor asks how much of a score comes from the dataset's composition. Two
further questions go beyond it.

**A similarity floor.** What is left once copying the label of a *similar* pair is allowed,
with no learned representation. **From v4.3.0 this is part of every build:** `rule baseline`
takes the ligand table and the all-vs-all identity table as inputs, so every
`results/baseline/<split name>.json` carries a `similarity_knn` row beside the four
label-only ones, with the `k` it used. That is why every build now needs MMseqs2 (§2).

Up to and including v4.2.1 the row was absent unless it was asked for by hand, which is
why the baseline JSONs recorded with the published runs hold only the four. To reproduce
one of those rows, or to vary `k`:

```sh
snakemake -s workflow/Snakefile prot_similarity --cores 8 --configfile <your config>
python -m pliers.models.pli.baseline.run report \
    datasets/davis/results/split_data/<split name>.tsv \
    --smiles datasets/davis/resources/tables/lig.tsv \
    --prot_similarity datasets/davis/results/prot_similarity/<cluster name>.tsv
```

The target comes *before* `--configfile`, which takes a list: after it, `prot_similarity`
is read as a second config file and snakemake dies on a missing one. Called directly like
this both paths stay optional, and without them the report is exactly the old four. A pair is weighted by protein identity times ligand Tanimoto and the top `k`
(default 5) are averaged, which adapts to the split without special casing: in a
cold-protein split only homologues contribute, in a doubly-cold split both factors fall.

Identity here is `fident * alnlen / max(qlen, tlen)` — aligned identity scaled by coverage of
the longer sequence, the same standard as the clustering rule's `-c 0.8 --cov-mode 0`.
MMseqs reports `fident` over the alignment alone, so without that scaling a 30-residue exact
match inside a 700-residue kinase would read as identity 1.0.

**An interval on the floor.** The label-only baselines are deterministic, so `report` gives
a single number set against a model's five-seed mean. `intervals` resamples the held-out
pairs instead:

```sh
python -m pliers.models.pli.baseline.run intervals \
    protein_ligand_max datasets/davis/results/split_data/<split name>.tsv --n 1000
```

```
auc        0.843  [0.821, 0.864]
```

This is uncertainty over which pairs landed in the test set, not over the split draw or the
training seed. It is exact rather than approximate: predictions are computed once and then
resampled, since a baseline scores each pair independently of the others.

A test block spanning only one protein cluster makes the floor a constant, and a constant
predictor has AUROC exactly 0.5 with no spread. That is a property of the block, not of the
baseline, and it is worth checking before reading an interval of width zero as precision.

## 6. Collect the results

```sh
python -m pliers.utils.results --logdir tb_logs --output results.csv --summary true
```

Then, in the manuscript repository, drop the dry runs and the partially written retry
versions — this step appears in no other document:

```sh
python scripts/filter_results.py results.csv data/results_summary.csv
python scripts/make_tables.py --out tables      # or: make tables
```

`data/results_summary.csv` is authoritative. `rindti_results/results.csv` in the manuscript
repository is a superseded Phase-9 export that nothing reads.

## 7. Table 1 (published models)

Table 1 compares *reported* numbers from published papers against label-only baselines on
those papers' own splits. The baselines are scripted; the published values are not.

```sh
python -I scripts/sota_baselines.py DATA_DIR > notes/sota_baselines.tsv
```

`DATA_DIR` holds split files downloaded from the original repositories; the layout and
the source URLs are in the script's docstring. The reported values in `notes/sota_bff.md`
were transcribed by hand from the papers and have no generator, so they cannot be
regenerated — only re-checked against the sources.

---

## Where each table comes from

| Table / figure | Generated by | From |
|---|---|---|
| Table 1 (published models) | `make_tables.py` | `notes/sota_bff.md` + `notes/sota_baselines.tsv` |
| Supp. Table (architectures) | `make_tables.py` | `data/results_summary.csv`, `rindti_results/baselines*.txt`, `split_index.tsv` |
| Table 2 (reference model) | `make_tables.py` | the same three, plus `data/rerun_4x/results_pliers4x.csv` for the classification columns |
| Supp. Table (preprocessing) | `make_tables.py` | the same three + `dataset_stats_all.tsv` |
| Supp. Table (parameters) | `make_tables.py` | `data/config_defaults/*.yaml` |
| Supp. Table (published baselines) | `make_tables.py` | `notes/sota_baselines.tsv` |
| Supp. Tables (label-only floors, ESM-1b splits) | `make_tables.py` | `data/results_summary.csv`, `rindti_results/baselines*.txt` |
| Figure 1 | `assemble_fig1.py` | OPM 5TVN, downloaded at build time |
| Supp. figures | `plot_split_results.py`, `plot_representation.py` | `data/results_summary.csv` |

The tables in Supplementary Files 1, 3 and 4's ablation sections are typed by hand from
`data/results_summary.csv` and `dataset_stats_all.tsv`. They have no generator, which is
the weakest provenance link in the submission.

## What you cannot reproduce exactly

- **MCC of a constant predictor is now 0.** The published results were computed with
  torchmetrics' MCC, which gives a non-zero, class-balance-dependent value when the
  score is undefined (a model or baseline predicting one class for every sample): 0.084
  for all-negative predictions on a 10%-positive split of 1000. PLIERS now returns 0, as
  sklearn does. A fresh run therefore reports a lower MCC for the `max` baseline, and for
  any model that collapsed to one class, than `results_summary.csv` and `baselines*.txt`
  record. Every other MCC, and every other metric, is unchanged. The MCC floor in BOSS is
  usually the ligand-only prior, which is not constant, but this has not been rechecked
  against the published tables.
- **Split filenames have changed.** `split_data` and `parse_dataset` now put the seed in
  their output names, because a re-seeded run previously found the old files under the
  same name and silently reused them. A fresh build writes `prncn_15995058.tsv` where the
  recorded `baselines.txt` and `split_index.tsv` record `prncn_adb5b2e2.tsv`. The seed was
  42 throughout, so the contents are identical — only the name differs. `prepare_all`
  names already hashed the seed and are unaffected, including the
  `nlpncnndlwr_83288203.pkl` that Supplementary File 2 cites.
- **Fetched at run time, not pinned:** the TDC tables, AlphaFold models, the ESM-1b
  checkpoint (since the move to HuggingFace `transformers`, `facebook/esm1b_t33_650M_UR50S`), MMseqs2 (`mmseqs.com/latest`), the base CUDA image, and OPM 5TVN for
  Figure 1. The container was pinned only by the floating tag `:latest`; no digest was
  recorded.
- **The derived split and cluster files are not archived.** They are in neither
  repository nor the Zenodo record; they live on cluster scratch, as do the built
  datasets.
- **Davis UniProt mapping.** The 379/379 map the run used is on cluster scratch and is
  not archived. `data/davis_mapping_reconstructed.tsv` in the manuscript repository is a
  later reconstruction, and its own docstring says it is not a record of the run.
- **Training is not bit-deterministic.** No deterministic flags are set, so expect
  agreement to within the seed-to-seed spread the tables report, not exact equality.

## Arms that are absent on purpose

So you do not go looking for them:

- `prot_node=onehot` crashed during graph batching in the campaign and is not a valid
  negative result. The cause — one-hot rows built as int64 and read as labels — is fixed
  in this version, so the arm can now be run; the paper reports it as missing.
- `cluster_drug` and `drug` coincide on Davis, which has only 66 ligands.
- `template` and `bsite` exist for Davis and KIBA only.
- ESM-1b truncates at 1,022 residues, so for 70 of 379 Davis sequences the sequence arm
  and the graph arm are not seeing the same protein.
