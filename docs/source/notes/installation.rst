Installation
============

PLIERS requires **Python 3.11 or newer**, ``git``, and either pip or
`uv <https://docs.astral.sh/uv/getting-started/installation/>`_.

Installing the package
----------------------

.. code:: console

    git clone https://github.com/kalininalab/pliers
    cd pliers
    uv venv
    source .venv/bin/activate
    uv pip install -e ".[dev,workflow]"

On a machine without a GPU, add ``--torch-backend=cpu`` to pull much smaller wheels.
``uv pip install`` needs the environment that ``uv venv`` creates; without one it stops
with *No virtual environment found*. Every later command assumes it is active.

``pip`` works just as well if you prefer it:

.. code:: console

    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev,workflow]"

pip has no ``--torch-backend``; on a CPU-only machine install the CPU build of PyTorch
first and pip will keep it:

.. code:: console

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dev,workflow]"

``pip install pliers-bio`` installs the package from PyPI: the model and ``pliers-train``,
enough to train on a dataset that has already been prepared. The ``workflow`` extra adds
what building datasets needs, and ``pliers-prepare`` runs the packaged Snakemake workflow
on a configuration file of your own, from any directory:

.. code:: console

    pip install "pliers-bio[workflow]"
    pliers-prepare --configfile mine.yaml --cores 8

Optional dependency groups:

  - ``workflow`` - snakemake and the data-preparation pipeline
  - ``plm`` - HuggingFace protein language model features (``prots.features.method: plm``)
  - ``data`` - dataset download helpers (gdown, requests). Deliberately *not* PyTDC,
    which pins ``numpy<2`` and so cannot share an environment with the training stack;
    ``workflow/scripts/get_datasets.py`` declares it inline (PEP 723) and runs under
    ``uv run`` in an environment of its own.
  - ``dev`` - pytest, ruff, pre-commit
  - ``docs`` - sphinx

External tools
--------------

One pipeline option relies on a program that cannot be installed from PyPI.

**MMseqs2** is needed for ``split_data.method: cluster_target``, which groups proteins
by sequence identity so that no test protein is homologous to a training one. It is
declared in ``workflow/envs/mmseqs.yaml``, so snakemake will build the environment for
you provided you pass:

.. code:: console

    snakemake --software-deployment-method conda ...

The default configuration (``split_data.method: random``) does not require it, and
neither do the structure-parsing methods: ``bsite``, ``template`` and ``plddt`` are
implemented with ``biotite``, which comes from the ``workflow`` extra.

Testing
-------

To check the installation:

.. code:: console

    pytest -m "not gpu and not snakemake"   # fast unit tests
    pytest -m "not gpu"                     # also runs the full pipeline

The ``snakemake``-marked tests build a conda environment for MMseqs2 the first time
they reach the ``cluster_target`` split, so expect that one to be slow initially.
