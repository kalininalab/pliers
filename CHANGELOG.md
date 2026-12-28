# CHANGELOG

## [v4.3.0] - 2026-12-26

### Fixed

- **The similarity floor was never written on an ordinary build.** `rule baseline` called
  `report()` without `smiles` and `prot_similarity`, which are what add the
  `similarity_knn` row, so no shipped `baselines/*.json` held one and the floor existed
  only for whoever ran the command in REPRODUCING §5b by hand. The rule now takes the
  ligand table and the all-vs-all identity table as inputs and every baseline JSON carries
  the similarity floor, with the `k` it averaged. **MMseqs2 is therefore needed for every
  build**, not only for the clustered splits; the search is seconds, but it needs
  `--software-deployment-method conda` or MMseqs2 on `PATH`. Artifact names are unchanged.
- **The leakage gate silently skipped `scaffold` and `cluster_both`.** `COLD_SPLITS` in
  `dataset_stats.py` held four methods, so for the two protocols added in 4.2.0 no
  `leakage_overlap` was written and `main()` had nothing to fail on, while the README and
  REPRODUCING described the gate as running on every build. Both are now checked. For
  `cluster_both` each axis is compared separately: the group names a block,
  `<prot cluster>|<drug cluster>`, and two blocks differ as soon as either side does, so a
  protein cluster sitting in train and in test under different ligand clusters gave a
  reassuring overlap of 0. `scaffold` without a group column is now reported as unchecked
  rather than clean, as the clustered splits already were.
- **The attrition row read `n/a` on any fresh build.** `dataset_stats.py` built the
  `parse_dataset` filename without the seed, which `rule parse_dataset` has written into
  it since 4.1.0; the resulting `FileNotFoundError` was swallowed and
  `interactions_after_filtering` became `None`. The published numbers are unaffected -
  they were read off runs whose `parse_dataset` files predate the rename - but a clean
  rebuild reported nothing.
- `BOSS` credited a chance model with skill when the reference was below its no-skill
  point: with an AUROC floor of 0.4, a coin flip scored +0.167. The reference is now
  clamped at the metric's no-skill value where it has a constant one (`auc` and `ci` at
  0.5, `mcc`, `pearson`, `spearman`, `rm2` and `explained_variance` at 0). `acc`, `auprc`,
  `mae` and `mse` depend on the class balance or the label scale and are left alone.
- **A protein MMseqs2 never aligned was missing from the identity table**, self-hit
  included - its prefilter can drop a short or low-complexity sequence entirely. Absent
  from the table, it was also absent from the matrix `SimilarityKNN` builds, so the
  baseline could not find it and answered the training mean for every pair that used it
  instead of letting it be its own nearest neighbour. `prot_similarity.py` now writes a
  self-identity row for every protein, which is true by definition rather than by
  alignment. Found by scoring one cell through both this package and the independent
  reimplementation behind the manuscript's published-split floors: that was the only
  disagreement between them, and with it fixed the two now agree on every pair.
- `REPRODUCING.md` §5b ran `snakemake` with no `-s workflow/Snakefile`, and pointed
  `--smiles` at `resources/lig.tsv` instead of `resources/tables/lig.tsv`. The same missing
  `-s` is fixed in the Snakemake and training notes.

### Added

- **An HTML report per built dataset.** A new `report` rule renders
  `results/report/<name>.html` from the `dataset_stats` and `baseline` JSONs the pipeline
  already writes: attrition per stage, split composition, class balance, the leakage
  overlap with its verdict, graph sizes, and every baseline including the similarity floor.
  No metric is computed there. The page carries the PLIERS mark and its palette - ink,
  the object's whites, the two blues, and the soft yellow that marks the chosen thing,
  which here is the similarity floor's row - and links no webfont or stylesheet, so it
  renders with no network at all. Also available as `pliers-report <stats.json>
  <baselines.json> --output report.html`.

  Two figures lead the page, both inline SVG drawn from the same JSON as the tables
  below them, so the page stays self-contained and needs no plotting library:

  - **Attrition and split composition on one axis.** Raw, filtered and final interactions
    as three bars on the raw count's scale, and a fourth row cutting the final count into
    train, val and test - so a test split that is 10% of what survived looks like 10% of
    what survived. Shares are of the final count, as the splits table reports them; if the
    splits do not sum to it the bar stops visibly short and a red line says by how much.
  - **Every floor against the no-skill point, one panel per metric.** The dots are the
    table's numbers; the dashed line is the constant-prediction floor (`max`), which is
    0.5 for AUROC but the positive rate for AUPRC - so "beats chance" cannot be misread
    off the metric name. The similarity floor is gold, the label-only floors blue. Only
    metrics whose best value is 1 are plotted: MAE and MSE share no axis with them and
    stay in the table, which the caption says. A NaN (`ci` on a degenerate split) is drawn
    as `n/a` rather than becoming a coordinate.
- `BaseBaseline.bootstrap` now says how many draws it discarded as single-class, so a
  narrow interval can be judged rather than taken at face value.

### Changed

- `config/snakemake/*_esm.yaml` use `method: plm`; `esm` is the deprecated alias and warns.
  The artifact hash is unchanged by construction, since `normalise_features` resolves the
  alias before anything is hashed.
- `workflow/scripts` is measured by coverage, which it was not; it holds the split
  protocols and the leakage gate.

## [v4.2.1] - 2026-12-26

### Changed

- **The similarity floor can no longer become the label-only floor.** `report` writes
  `similarity_knn` into the same dict that `best_baseline` read, so once a similarity
  floor was present it won the per-metric maximum and BOSS was silently scored against
  it — a floor that has seen sequences and SMILES, reported as one that has seen labels
  alone. `best_baseline` now takes `family`, either `label_only` (the default, and the
  BOSS reference) or `similarity`, and raises `KeyError` when no baseline of that family
  reports the metric. `score` reports both floors side by side and never merges them: it
  adds `similarity_baseline` and `similarity_boss` to each metric's row when a similarity
  baseline is present, and prints them after the label-only pair.

### Fixed

- `get_datasets.py` failed at import, so no dataset could be downloaded: uv paired its
  `numpy<2` with a pyarrow that needs numpy 2. pyarrow is now bounded `<21`.
- `REPRODUCING.md` passed `bindingdb_kd` to `get_datasets.py`, which accepts only `BindingDB_Kd`.
- `SimilarityKNN` rebuilt the list of known fingerprints once per ligand, which dominated
  the Tanimoto matrix on large ligand sets. The results are unchanged.

## [v4.2.0] - 2026-12-24

### Fixed

- **`pip install pliers-bio` was broken.** torch 2.16 removed `torch.jit.script`, which
  torch-geometric 2.8.1 calls at import, so the install succeeded and `import pliers`
  raised `AttributeError`. torch is now pinned `<2.16`. 4.1.0 and 4.0.1 declare an
  unbounded `torch>=2.6` and cannot be installed; use this release.

### Added

- **The package ships the dataset workflow.** `workflow/` and `config/` are now in the
  wheel, and `pliers-prepare` runs the packaged Snakemake workflow from any directory:
  `pliers-prepare --configfile mine.yaml --cores 8`. `pip install "pliers-bio[workflow]"`
  is therefore a complete install; before this release the package held only the training
  half and building a dataset needed a clone. MMseqs2 is unchanged: Snakemake installs it
  per rule, so clustered splits still need `conda` at run time.
- **Two split protocols.** `split_data.method: scaffold` holds out Bemis-Murcko cores, and
  `cluster_both` is the doubly-cold split, which clusters proteins and ligands at once and
  keeps only the diagonal blocks, so a test pair shares neither entity, nor a close
  relative of either, with training. It therefore discards roughly half the interactions.
- **A similarity baseline**, `SimilarityKNN`: a test pair is predicted from the highest
  weighted training pairs, the weight being protein sequence identity (all-against-all
  MMseqs2, via the new `mmseqs_search` and `prot_similarity` rules) times ligand ECFP4
  Tanimoto, falling back to the training mean where nothing aligns. One form covers every
  protocol, so a cold-protein split is scored against homologues rather than labels alone.
- **Bootstrap intervals on any baseline**, by resampling the held-out pairs, which
  quantify how much of a floor is the particular pairs that landed in the test set.
- The three `benchmark_splits_*` sweeps build all seven protocols.

### Changed

- `REPRODUCING.md` documents the new commands, and the README references the Zenodo
  archive and no longer says the pipeline lives only in a clone.
- CI installs the wheel it builds from outside the checkout, and a weekly job installs the
  *published* package: neither can pass on a release that users cannot install.
- `hpc/EXPERIMENTS.md`: the three benchmark sweeps must be run one per checkout. Snakemake
  locks per checkout, so running them together loses jobs to a lock error.

## [v4.1.0] - 2026-12-11

### Changed

- **The sequence arm takes any HuggingFace protein language model.** The new
  `prots.features.method: plm` embeds each protein with `prots.features.plm.model_id`
  (default `facebook/esm1b_t33_650M_UR50S`, the model the arm always used), optionally
  from an intermediate `layer`, mean-pooled over residue tokens. ProtTrans models get
  their space-separated input automatically, and the run aborts if a tokenizer does not
  split per residue. Ankh needs `space_join: false`. The vector size follows the model.
- **`method: esm` is a deprecated alias** for `plm` with the default model; existing
  configs keep working and warn once. The `esm` extra is now `plm` (`transformers`
  and `sentencepiece` instead of `fair-esm`, with `protobuf>=7.36.1`); `extract_esm.py` and `prot_esm.py` are gone.
- **Sequence-arm datasets are rebuilt once.** Artifact names hash the whole config and
  `prots.features` now carries the `plm` block, so a `*_esm.yaml` dataset gets a new name.
  Structure-arm (`distance`) names are unchanged.
- **ESM-1b embeddings are not bit-identical to earlier runs.** Same weights, but the
  tokenizer, batching and pooling now go through `transformers`. See `REPRODUCING.md`.

## [v4.0.1] - 2026-11-27

### Fixed

- **`model.monitor` on a classification metric ran backwards.** torchmetrics logs
  binary metrics as `val_BinaryAUROC`, `val_BinaryMatthewsCorrCoef` and so on, and
  `monitor_mode` only recognised the names without `Binary`, so they were minimised:
  the worst checkpoint was kept and early stopping and the LR schedule were inverted.
  Every shipped config monitors `val_loss`, which was always handled correctly.
- **MCC of a constant predictor is 0.** torchmetrics returns an epsilon-regularised,
  non-zero value when MCC is undefined (0.41 on the quickstart split, 0.08 on a
  10%-positive split of 1000). Models and baselines now follow sklearn and report 0.
  The `max` baseline's MCC, and that of any model that collapsed to one class, is
  lower than in earlier results; see `REPRODUCING.md`.
- **biotite 2.0 broke `structs.method: bsite` and `template`.** Its
  `superimpose_structural_homologs` returns three values instead of four. `biotite` is
  pinned below 2 until `parse_structs.py` is ported.
- **`pliers-train` with no dataset set** failed with a `NoneType` `TypeError`. It now
  stops with a one-line error naming `datamodule.filename`, and a wrong path is caught
  before `tb_logs/` is created.
- **The leakage check could not see cluster leakage, and never ran.** `dataset_stats`
  compared raw `prot_id`/`drug_id` sets, but `cluster_*` splits assign by cluster
  representative, so entities sharing a cluster have distinct IDs and the overlap was 0
  by construction. `split_data` now keeps the `_group` column, `prepare_all` carries it
  as `group`, and the check compares that. `dataset_stats` is now a rule in `rule all`
  and fails the build on leakage or an empty split; a dataset built before this change
  is reported as not checked rather than clean.

### Changed

- **Installation** instructions create the virtual environment (`uv venv`) before
  `uv pip install`, which refuses to run without one.
- **Docs quick start** follows the bundled example from the README, then GLASS.
- **CI** tests Python 3.11 to 3.14, and the docs build fails on Sphinx warnings.

### Removed

- **The `baseline` extra.** It installed xgboost, which nothing imports.

## [v4.0.0] - 2026-11-06

Renamed the project from **RINDTI** to **PLIERS** — *Protein–Ligand Interaction
Evaluation, Representation and Splitting* — and moved the vocabulary from drug/target to
ligand/protein. Nothing about what the pipeline computes changed in this release.

Entries below this one are from the project's RINDTI releases and name the modules,
configs and classes as they were called at the time.

### Changed — breaking

- **Import path.** `import rindti` → `import pliers`. `rindti.models.dti` is now
  `pliers.models.pli`.
- **CLI.** `rindti-train` → `pliers-train`.
- **Distribution name.** The project installs as `pliers-bio`, not `pliers`, because
  `pliers` on PyPI is an unrelated multimodal feature-extraction package. The *import*
  name is still `pliers`. Documentation moves to `pliers-bio.readthedocs.io` for the
  same reason.
- **Config directory.** `config/dti/` → `config/pli/`; `config/test/default_dti.yaml` →
  `config/test/default_pli.yaml`.
- **Classes.** `DTIDataset` → `PLIDataset`, `DTIDataModule` → `PLIDataModule`,
  `ProtDrugMax` → `ProteinLigandMax`.
- **Baseline CLI.** The `prot_drug_max` baseline is now `protein_ligand_max`, and its
  `--which prot|drug|both` is now `--which protein|ligand|both`. The JSON the pipeline
  writes beside each split therefore uses `protein_ligand_max_{both,protein,ligand}`
  keys; `best_baseline` takes a max over whatever keys it finds, so only hand-written
  consumers of those names are affected. Regenerate any pre-rename
  `results/baseline/*.json`.
- **Repository.** The canonical remote is now `kalininalab/pliers`.

### Deliberately unchanged

Every dataset and split filename is an md5 of the config that produced it, so renaming a
configuration key would orphan every dataset ever built and every hash the application
note cites. These therefore keep their RINDTI spelling:

- config keys (`prots:`, `drugs:`, `split_data.*`, `parse_dataset.*`, `model.prot.*`,
  `model.drug.*`) and values (`target`, `drug`, `cluster_target`, `cluster_drug`, …)
- the `Drug_ID`, `Target_ID`, `Drug` and `Target` table columns
- the pickle keys `prot_id`/`drug_id` and the `prot_`/`drug_` graph-attribute prefixes
- snakemake rule names and `results/` output directories

`test/test_snakemake_helper.py::TestPublishedNamesAreStable` pins the quickstart
dataset's name and fails if any of the above is ever renamed.

### Added

- **A regression test for published dataset names**, asserting both that the pinned
  quickstart name is reproduced and that renaming a config key would change it.

### Removed

- **`hpc/CAMPAIGN_STATE.md`** — point-in-time state of the completed benchmark campaign,
  including a path to a broken checkout. The campaign itself is documented in
  `hpc/EXPERIMENTS.md`.

### Known issues (pre-existing, not introduced by the rename)

- **The cold-split pipeline integration tests fail.**
  `test_snakemake.py::TestSnakeMake::test_splits` passes for `random` and fails for
  `target`, `drug`, `cluster_target` and `cluster_drug` with `CyclicGraphException in
  rule parse_structs`. Reproduced identically on the pre-rename v3.0.0 tree, on both
  the locked snakemake 9.25.1 and 9.27.x, and under every `prots.structs.method`, so it
  is neither a rename regression nor version drift. Cause not yet identified.
- **`biotite>=1.4` is unbounded**, and biotite 2.0.0 breaks
  `superimpose_structural_homologs`, failing four `TestParseStructs` tests on a fresh
  (unlocked) install. `uv.lock` pins 1.6.0, so `uv sync --locked` is unaffected; CI
  installs unlocked and is.

## [v3.0.0] - 2026-11-05

### Added

- **An experiment runbook and the tooling it needs.** `hpc/EXPERIMENTS.md` takes the
  benchmark campaign from an empty `/scratch` tree to `results.csv` in eight phases, with
  two blocking gates: Davis structure naming (`get_datasets.py` fetches AlphaFold models
  by `Target_ID` and drops targets it cannot find, so a gene-name/UniProt mismatch yields
  an *empty dataset with no error*), and `dataset_stats.py`'s exit code before any GPU
  time is spent.

- **`hpc/train.sub` takes per-job `--set` overrides.** A fourth queue column, so an
  ablation is one condor job per configuration, parallel across the pool, rather than one
  job expanding a list-valued config into 45 configurations run *serially on one GPU*.
  It also carries the seed budget (`runs=5` for headline results, `runs=3` for ablations).

  The column brings a constraint worth knowing: `rindti.cli` only appends a
  `describe_variant` tag to the log directory when the **config file** holds lists, so
  `--set` produces no tag. Two jobs sharing an `exp_name` and a dataset both call
  `next_version()` on the same directory, pick the same `version_N`, and - since the seed
  list is a deterministic function of `seed` and `runs` - overwrite each other. Queue
  files therefore put the axis in `exp_name`, and `hpc/gen_model_ablation.sh` generates
  them that way.

- **`workflow/scripts/dataset_index.py`.** `prepare_all` names its output by a hash of the
  whole config, and the documented way to find a particular dataset was to `ls` the
  directory - unworkable at the two dozen pickles this campaign builds. The pickle already
  carries the config that built it, so this reads it back, prints only the axes that vary,
  and emits `train.sub` queue lines directly. Separate from `dataset_stats.py`, which
  unpickles every graph and exits non-zero on a bad split: right for a QA gate, wrong for
  a lookup.

- **`hpc/sweep.sub`**, for configs holding lists. `prepare.sub` runs `snakemake`, which
  does not expand them; `run_snakemake.py` does, and needs `--conda false` in the image.

- **`config/snakemake/ablation/`** - six one-factor-at-a-time pipeline ablation configs,
  which is the shape `config/snakemake/ablation.yaml` recommends in its own header but
  does not implement (it takes the full 216-run cross product). Plus
  `benchmark_splits_{kiba,bindingdb_kd}.yaml` beside the renamed
  `benchmark_splits_davis.yaml`.

  `test_snakemake.py` discovered shipped configs with a flat `os.listdir`, so it validated
  nothing in a subdirectory and handed the directory itself to `read_config` as though it
  were one. It now walks the tree, which also brings the six new configs under the
  "every shipped config validates against the schema" check.

- **`workflow/scripts/dataset_stats.py`** — describes a built dataset: the attrition chain
  from the raw tables through AlphaFold coverage and filtering to the graphs actually
  trained on, label balance, split sizes and graph dimensions. `--table` writes one row per
  dataset. Exits non-zero on a cold split that leaks an entity across the train/test
  boundary, or on an empty `val`/`test` split.


- `nn.LayerNorm` on the joint drug/protein embedding before the MLP head. Both poolers
  L2-normalise, so each tower emits a unit vector and the merge operators landed on very
  different scales - the joint embedding's norm was ~1.41 for `concat` and the
  element-wise differences but ~0.088 for `mult`. The `feat_method` ablation was partly
  measuring input scale.

### Changed

- Every submit file reads `$(runfile)`, so the queue file is selected per phase with
  `condor_submit -a 'runfile=...'` instead of by editing the `.sub` file.

- **Structure parsing no longer uses PyMOL.** `prots.structs.method` values `plddt`,
  `bsite` and `template` were implemented by generating a `.pml` script per protein and
  running it in a conda environment (`workflow/envs/pymol.yaml`: pymol-open-source,
  pymol-psico, tmalign, pulling in the third-party `speleo3` channel). They are now
  `workflow/scripts/parse_structs.py`, built on [biotite](https://www.biotite-python.org),
  which installs from PyPI with the `workflow` extra. MMseqs2 is the only external tool
  the pipeline still needs, and only for `split_data.method: cluster_target`.

  Two semantics changed with the port, so **graphs built with these methods differ from
  v2.0.0**:

  - `plddt` selects whole residues whose CA B-factor passes the threshold. The PyMOL
    selection was `b > threshold` with no `br.`, i.e. atom-level, so a residue could
    reach the graph without the CA that represents it - or lose its CA and vanish while
    its neighbours stayed.
  - `bsite` and `template` measure against the best-scoring template only. The old
    script loaded every template, superimposed them all onto the best one, and then
    selected against all of them at once, so a template that matched poorly still
    contributed residues to the binding site.

  Template ranking now uses biotite's `superimpose_structural_homologs`/`tm_score`, a
  TM-align-inspired heuristic rather than the TM-align binary psico called. Scores are
  close but not identical; they are only used to rank templates against each other.

- Template PDBs are declared as rule inputs instead of being globbed at runtime, so
  changing the template library now invalidates the parsed structures.

- An empty selection fails in the parsing rule with the threshold or radius named,
  rather than writing a zero-residue PDB and failing later during graph construction.

### Fixed

- **`split_groups` sent short bins entirely to train.** It allocated
  `min(len(subset), int(bin_size * frac))` per bin, so the proportions were relative to
  `bin_size` rather than to the bin in hand. The final partial bin was always biased
  toward train, and a dataset with fewer than `bin_size` entities went *entirely* to it -
  leaving val and test empty, and training then early-stopping on a validation set that
  did not exist. Allocation now deals a shuffled pattern of split labels across each bin:
  identical for a full bin, unbiased for a short one. Five entities now split 3/1/1
  instead of 5/0/0. **Cold-split datasets must be rebuilt.**

- **Cold-drug splits did not deduplicate.** `target` collapsed exact duplicate sequences
  via `dedup_sequences` while `drug` grouped on the raw `Drug_ID`, so the same molecule
  under two IDs - or written two ways - could sit on both sides of the boundary. The two
  cold splits controlled leakage to different standards, in a pipeline whose point is
  controlling leakage. `dedup_smiles` compares RDKit canonical SMILES.

- **`DTIDataset` raced between concurrent jobs.** The cache key is the directory, so
  several model configs submitted against one dataset all found the cache cold and all
  wrote into the same `processed/`; `InMemoryDataset.save` is not atomic, so a loser
  could read a half-written `.pt`. `process()` is now guarded by an `O_CREAT | O_EXCL`
  lock, with stale-lock recovery if the holder dies.

- **ESM truncation is reported.** `prot_esm.py` cut sequences to ESM-1b's 1022-residue
  context silently, while the structure arm uses the whole chain - a confound in the
  comparison the two arms exist to make. It now prints how many sequences were truncated
  and by how much. Its scratch files also moved from a relative `./esms/` - not a declared
  output, not content-hashed, and on a cluster shared between concurrent jobs - into a
  per-invocation temporary directory.

- **`distance_based.py`'s standalone CLI never ran.** It called `.to_pickle()` on a dict.
  Its contact threshold also defaulted to 5 A where the workflow schema says 7, so a
  hand-built dataset silently differed from a pipeline-built one, and `edge_feats` was
  not exposed at all.

- **`drugs.node_feats` accepted values the schema rejects.** `prepare_drugs` asserted
  against `{label, onehot, rich, glycan, glycanone, IUPAC}` while the config schema allows
  only the first four, and `DTIDataset._get_datum` carried an unreachable `IUPAC` branch.

- **`trainer.test` evaluated the wrong weights.** `rindti-train` ran
  `trainer.test(model, datamodule)` straight after `fit`, which tests the weights
  training stopped on - `early_stop.patience` (30 by default) epochs past the optimum -
  while `ModelCheckpoint` had saved the best ones and never loaded them. Every reported
  test metric was systematically pessimistic and noisier than it should have been. Now
  `ckpt_path="best"`.

- **A task/model mismatch is now rejected.** `parse_dataset.task` (snakemake) and
  `model.module` (training) live in separate config files and nothing related them, so a
  `reg` dataset trained with `model.module: class` ran
  `binary_cross_entropy_with_logits` against continuous affinities and reported AUROC on
  them without error. `rindti.cli.check_task_matches` raises instead.

- **Regression labels for `unit: nM` are now pKd, not `log10(Kd)`.** The DeepDTA ->
  GraphDTA -> DGraphDTA -> GEFA lineage reports `pKd = 9 - log10(Kd in nM)`. MSE and the
  rank-based CI are invariant to that affine flip, but `RM2` is not - its `r0^2` is a
  regression forced through the origin, so it is offset-dependent - and `RM2` exists
  specifically to be compared against those papers. **Regression datasets built with
  `log: true` and `unit: nM` must be rebuilt.**

- **Convolution stacks were linear.** Only `GINConvNet` had a non-linearity between
  layers (inside the `GINConv` MLP). `ChebConvNet` was measurably *exactly* affine - a
  three-layer stack collapsed to a single linear operator - and `GatConvNet` and
  `TransformerNet` were non-linear only through their attention softmax, so a
  `node.module` ablation compared a real GNN against a linear model. All five modules now
  apply a `PReLU` after each non-final convolution
  (`rindti.layers.base_layer.interlayer_activations`), guarded by a test.

- **`element_l1` and `element_l2` were the same function.** `_element_l2` computed
  `sqrt((d - p) ** 2 + 1e-6)`, which equals `|d - p|` to six decimal places, so a
  `feat_method` ablation ran two identical arms and reported them as separate results.
  It is now the element-wise squared difference.

- **`node.dropout` was inert.** Every conv module except `TransformerNet` swallowed it in
  `**kwargs`; in `TransformerNet` it configured *attention* dropout rather than feature
  dropout. It is now applied as feature dropout between layers in all five.

- **`run_snakemake.py` swallowed failures and could not run on the cluster.** It
  discarded each subprocess's return code with output redirected to a log file, so a
  sweep could "finish" with half its datasets missing; and it hardcoded
  `--software-deployment-method conda`, which the HPC image (MMseqs2 on `PATH`, no conda)
  cannot satisfy. It now exits non-zero listing the failed runs, and takes `--conda`.
  The temporary config also moved out of the repo into `tempfile`.

### Removed

- `workflow/envs/pymol.yaml`, `workflow/scripts/create_pymol_scripts.py` and
  `workflow/report/pymol_png.rst`, along with the `pymol_scripts` and `pymol_logs`
  output directories.

- **Dead configs.** `config/dti/glylec.yaml` (`method: pretrained`, an encoder deleted in
  v2.0.0, plus a hardcoded `/scratch/SCRATCH_SAS/roman/...` path),
  `config/dti/hparams_search.yaml` (hardcoded `/home/ilya/...` path in a pre-hash naming
  scheme, and no `model.monitor`), `config/prot/{ec,pfam}/*` and
  `config/test/default_pfam.yaml` (pretraining, whose models and datamodules were removed
  in v2.0.0). `config/dti/glass.yaml` was repaired rather than removed - the quick-start
  references it - dropping its stale hardcoded pickle path, its debug-sized hidden
  dimensions and its leftover DiffPool `ratio`/`num_heads` keys.

- **`DiffPoolNet`, replaced by two sparse poolers.** It densified the batch - an
  `(B, max_nodes, max_nodes)` adjacency - so at `batch_size: 128` its peak allocation was
  0.31 GB for 300-residue proteins, 1.85 GB at 800 and **6.2 GB at 1500**, while
  whole-protein AlphaFold graphs reach well past that. The pooling ablation was therefore
  the one axis that could not run on the same structures as every other axis.
  `pool.module` is now `mean` (unchanged default), `attention` or `set2set`, measured at
  0.17 / 0.27 / 0.37 GB respectively at 1500 residues.

  `AttentionPool` additionally exposes `attention_weights`, one scalar per residue after a
  forward pass - the readout the interpretability analysis needs, which neither mean
  pooling nor DiffPool's soft many-to-many cluster assignments provided.

  With no pooler producing auxiliary losses, `BaseModel.collect_aux_loss` and the
  `train_aux_loss` logging it fed are gone too, as is `pool.max_nodes`, which existed
  only for the dense batching.

- **`feat_method: element_l2`.** It computed `sqrt((d - p) ** 2 + 1e-6)`, which is
  `element_l1` to six decimal places, so the ablation ran one arm twice under two names.
  `element_l1` is kept as the element-wise distance merge.

## [v2.0.0]

Modernization release. The project was revived after an extended pause; this
release brings the whole stack to current versions and fixes a bug that made the
model unable to report any classification metric.

### Fixed

- **Metrics were never computed.** The PyTorch Lightning 1.x → 2.x migration had left
  all three `on_*_epoch_end` hooks commented out, so `train/val/test` metrics were
  accumulated every step but never computed, logged or reset. Only losses reached the
  logger, and metric state grew without bound across epochs. Accuracy, AUROC and MCC
  are now reported again.
- `configure_optimizers` built per-encoder parameter groups and then discarded them,
  so `prot_lr` / `drug_lr` were silently ignored; `weight_decay` and `momentum` were
  never passed to the optimizer at all.
- `BaseModel.__init__` returned a value, raising `TypeError` on direct instantiation.
- `RegressionModel` constructed classification metrics and immediately overwrote them.
- `_set_class_metrics` hardcoded `task="binary"` while branching on `num_classes`,
  so the multiclass path silently produced binary metrics.
- `SnakemakeHelper` silently produced an empty protein list when structures were
  nested one directory too deep; it now fails with an explanatory error.
- Positional `Series[0]` indexing in `workflow/scripts/utils.py`, removed in pandas 3.
- `get_git_hash()` crashed outside a git checkout.
- AlphaFold DB structure URLs were pinned to a model version that no longer exists;
  the download now resolves the current URL through the API.
- `config/snakemake/binding_db.yaml` pointed at a mis-capitalized dataset directory.

### Changed

- Python ≥ 3.11; torch ≥ 2.6, torch-geometric ≥ 2.7, lightning ≥ 2.5,
  torchmetrics ≥ 1.7, snakemake ≥ 9.
- Packaging moved from `setup.py` + a 500-line `conda env export` to `pyproject.toml`
  with version ranges and a committed `uv.lock`.
- Imports moved from `pytorch_lightning` to `lightning.pytorch`.
- Datasets use PyG's `save`/`load` API instead of assigning `self.data`/`self.slices`
  and calling `torch.load` without `weights_only`; the dataset config is now a JSON
  sidecar rather than a third element of the `.pt` tuple.
- Layers, encoders and losses are plain `nn.Module`s instead of `LightningModule`s.
- The workflow targets the Snakemake ≥ 8 `SnakemakeApi`; `--use-conda` is now
  `--software-deployment-method conda`.
- `workflow/schemas/config.schema.yaml` now declares `required`, `enum` and
  `additionalProperties: false`, so invalid configs fail at validation time.
- `workflow/envs/pymol.yaml` rebuilt on conda-forge (`pymol-open-source`); the old
  2021 environment no longer solved.
- `get_datasets.py` declares its dependencies inline (PEP 723) and runs isolated,
  because PyTDC pins `numpy<2`.
- Training entry point is now the `rindti-train` console script.
- CI rewritten around `uv` with a Python 3.11/3.12 matrix.
- Tests that transitively depend on the pipeline are marked `snakemake`, so
  `-m "not snakemake"` really does skip them.
- Added `LICENSE` (MIT) and `CITATION.cff`.

### Removed

- Pretraining (`pretrain.py`, `PreTrainDataset`, `PreTrainDataModule`, the
  `only_prots` workflow branch) — it imported models deleted from the package.
- `hyperparameter.py`, which targeted three Ray Tune APIs that no longer exist.
- `PNAConvNet` (referenced attributes its constructor never created),
  `SweetNetEncoder` and `PretrainedEncoder` (already disabled), and `rindti.losses`.
- The `dash/` app, scratch notebooks, committed Sphinx build output, and dead configs.
- The RINerator protein path (`parse_rinerator.py` and its workflow rule). Proteins are
  now always residue-level contact graphs built from C-alpha distances
  (`distance_based.py`) or ESM-1b embeddings; no true residue interaction network is
  computed anywhere in the pipeline.

## [v1.5.0]

- Improved documentation building
- Added a page in documentation on quick start
- Added baseline models that only use labels and tests for its features

## [v1.4.0]

- Using codecov and pre-commit-ci now
- Removed interrogate from pre-commit
- Split github workflows into many smaller ones
