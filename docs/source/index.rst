PLIERS documentation
====================

PLIERS - Protein-Ligand Interaction Evaluation, Representation and Splitting - is a
collection of models and utilities focused on using residue-level protein contact graphs -
one node per residue, edges between residues whose C-alpha atoms lie within a distance
cutoff - for predicting protein–ligand interactions.

Source code: https://github.com/kalininalab/pliers

Archived releases: https://doi.org/10.5281/zenodo.24586712



.. toctree::
   :glob:
   :maxdepth: 1
   :caption: Notes

   notes/installation
   notes/quick_start
   notes/snakemake
   notes/data
   notes/training


.. toctree::
   :glob:
   :maxdepth: 1
   :caption: Package Reference

   modules/models
   modules/layers
   modules/data
   modules/utils

.. autosummary::
   :toctree: _autosummary
   :recursive:

Indices and tables
===================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
