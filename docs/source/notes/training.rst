Training and experiments
========================

Running a single model
----------------------

``config/pli/base.yaml`` holds the shared training settings. Rather than copying it
per experiment, override values on the command line:

.. code:: console

    pliers-train config/pli/base.yaml \
        --set datamodule.filename=datasets/davis/results/prepare_all/<hash>.pkl \
        --set datamodule.exp_name=davis_random

``--set`` is repeatable and takes a dotted path. Values are parsed as YAML, so
``0.001``, ``true``, ``null`` and ``[a, b]`` all arrive with the right type. Only
keys that already exist can be set, so a typo fails immediately rather than being
silently ignored.

Because the pipeline names its outputs by config hash, the pickle path is not
predictable. List what you have built, with the config behind each file:

.. code:: console

    python workflow/scripts/dataset_index.py 'datasets/*/results/prepare_all/*.pkl'

Every shipped config leaves ``datamodule.filename`` as ``null``, and ``pliers-train``
stops with a one-line error naming the key if it is unset or the file does not exist.

Choosing what to monitor
~~~~~~~~~~~~~~~~~~~~~~~~

``model.monitor`` drives checkpointing, early stopping and the learning-rate schedule
together. It is ``val_loss`` in every shipped config. Any logged metric works, under the
name it is logged with: ``val_BinaryAveragePrecision`` or ``val_BinaryMatthewsCorrCoef``
for classification, ``val_ConcordanceIndex`` for regression. Whether it is maximised or
minimised follows from the name: errors and losses go down, everything else goes up.

Metrics
-------

Classification reports accuracy, AUROC, average precision (AUPRC) and Matthews
correlation coefficient. Regression reports MAE, MSE, explained variance, Pearson,
Spearman, the concordance index and :math:`r_m^2`.

.. Note::
    AUPRC is the one to read on these datasets. Davis is roughly 7% positive, and
    AUROC flatters heavily at that imbalance. The concordance index and
    :math:`r_m^2` are the two the DeepDTA-to-GEFA lineage quotes, so they are what a
    comparison against that literature needs. The concordance index here is the
    Gonen-Heller index, not torchmetrics' ``ConcordanceCorrCoef``, which is Lin's CCC
    and a different statistic.

    MCC is 0 when it is undefined, as it is for a model that predicts the same class
    for every sample. That is sklearn's convention. torchmetrics returns a small
    non-zero value there, which would credit a collapsed model with some skill.

None of these numbers means much on its own: how high a metric can go depends on the
split, and a random split is largely solvable from label frequencies alone. Score a
run against the label-only floor the pipeline writes beside every split:

.. code:: console

    python -m pliers.models.pli.baseline.run score \
        '{"auc": 0.887}' datasets/davis/results/baseline/<split name>.json

That reports BOSS, the fraction of the gap between the floor and a perfect score that
the model closes. 0 means it only matched what the labels already gave away. The floor
is the strongest of the four label-only baselines per metric; the similarity baseline
below is reported beside it and never folded into it.

Sweeps and ablations
--------------------

Any list value in the training config is expanded into one run per combination,
each repeated over ``runs`` seeds:

.. code:: yaml

    model:
      feat_method: [concat, element_l1]
      prot:
        node:
          module: [ginconv, gatconv]

That is four configurations. ``config/pli/ablation.yaml`` sweeps the merge method,
convolution and pooling; as shipped that is 3 x 5 x 3 = 45 configurations over
``runs: 5`` seeds, so 225 runs. For the one-factor-at-a-time ablation that usually
gets reported, vary one list at a time instead and re-run per axis.

Each configuration logs to its own directory tagged with what it changed, for
example ``node.module=gatconv-pool.module=attention``. Tags use the shortest
unambiguous suffix of the config path, so ``node.module`` and ``pool.module`` stay
distinguishable.

Collecting results
------------------

Lightning writes a ``hparams.yaml`` beside every run. The collector walks the log
tree, joins metrics to those settings, and keeps only the hyperparameters that
actually vary - the columns an ablation is grouped by:

.. code:: console

    python -m pliers.utils.results --logdir tb_logs --output results.csv --summary true

.. code::

    hp:model,feat_method hp:model,prot,node,module     mean      std  n
                  concat                   ginconv 0.416667 0.117851  2
              element_l1                   gatconv 0.750000 0.353553  2

``--reduction`` chooses how each metric's epoch series collapses to one number:
``last`` (default), ``best_max`` for metrics where higher is better, or
``best_min`` for losses. The same functions are importable:

.. code:: python

    from pliers.utils import collect, summarise

    results = collect("tb_logs", reduction="best_max")
    table = summarise(results)

Baselines
---------

Frequency-prior baselines use no features at all, and expose how much of a score
comes from popularity bias rather than from the ligand and protein graphs:

.. code:: console

    python -m pliers.models.pli.baseline.run \
        protein_ligand_max datasets/davis/results/split_data/<hash>.tsv

They report on the held-out ``test`` split and return mean/std over ``n_runs``
repeats. On Davis this prints something like::

    Results (test, n=1)   ACC: 0.928   AUC: 0.843   AUPRC: 0.363   MCC: 0.066

which is worth internalising before reading any model score: knowing nothing but
how often each ligand and protein appears already gives 93% accuracy and 0.84 AUROC
on a dataset that is 7% positive. AUPRC and MCC are the metrics that show it.

Two stronger floors need an explicit command. ``report`` gains a ``similarity_knn``
row when given the ligand table and an all-against-all protein search, which predicts
a test pair from the labels of the most similar training pairs - protein identity
times ligand Tanimoto - so a cold-protein split is scored against homologues rather
than labels alone:

.. code:: console

    snakemake -s workflow/Snakefile prot_similarity --cores 8 --configfile <your config>
    python -m pliers.models.pli.baseline.run report \
        datasets/davis/results/split_data/<split name>.tsv \
        --smiles datasets/davis/resources/lig.tsv \
        --prot_similarity datasets/davis/results/prot_similarity/<cluster name>.tsv

Because it reads sequences and SMILES, it is kept out of the label-only floor whatever
it scores: ``best_baseline`` takes a ``family``, either ``label_only`` (the default and
the BOSS reference) or ``similarity``, and ``score`` reports the two floors side by side
rather than taking a maximum over both.

``intervals`` resamples the held-out pairs instead, which says how much of a floor is
the particular pairs that landed in the test set - not the split draw, and not the
training seed:

.. code:: console

    python -m pliers.models.pli.baseline.run intervals \
        protein_ligand_max datasets/davis/results/split_data/<split name>.tsv --n 1000
