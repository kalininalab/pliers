"""Turn an MMseqs2 all-vs-all search into a Target_ID pair -> identity table.

Separate from the clustering rule because it answers a different question: clustering
asks which proteins fall in one group, this asks how similar any two of them are, which
is what a similarity baseline needs to predict for a protein it has never seen.
"""

import pandas as pd
from cluster import parse_mmseqs_identity

if __name__ == "__main__":
    mapping = pd.read_csv(snakemake.input.mapping, sep="\t", index_col="surrogate")["Target_ID"].to_dict()
    identities = parse_mmseqs_identity(snakemake.input.search, mapping)
    out = pd.DataFrame(
        [(a, b, value) for (a, b), value in sorted(identities.items())],
        columns=["Target_ID_1", "Target_ID_2", "identity"],
    )
    out.to_csv(snakemake.output.similarity, sep="\t", index=False)
