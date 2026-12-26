"""Turn an MMseqs2 all-vs-all search into a Target_ID pair -> identity table.

Separate from the clustering rule because it answers a different question: clustering
asks which proteins fall in one group, this asks how similar any two of them are, which
is what a similarity baseline needs to predict for a protein it has never seen.
"""

import pandas as pd
from cluster import parse_mmseqs_identity


def identity_table(search: str, mapping: dict[str, str]) -> pd.DataFrame:
    """Every aligned pair, plus a self-identity row for every protein in ``mapping``.

    MMseqs' prefilter can drop a short or low-complexity sequence so completely that it
    does not even report the self-hit, and such a protein is then missing from the search
    output altogether. Left out of this table it is also missing from the matrix
    ``SimilarityKNN`` builds, so the baseline cannot find it and falls back to the
    training mean for every pair that uses it - rather than letting it be, as it must be,
    its own nearest neighbour. Identity with itself is 1 by definition and not by
    alignment, so it is filled in here instead of being trusted to the search.
    """
    identities = parse_mmseqs_identity(search, mapping)
    for name in mapping.values():
        identities.setdefault((name, name), 1.0)
    return pd.DataFrame(
        [(a, b, value) for (a, b), value in sorted(identities.items())],
        columns=["Target_ID_1", "Target_ID_2", "identity"],
    )


if __name__ == "__main__":
    mapping = pd.read_csv(snakemake.input.mapping, sep="\t", index_col="surrogate")["Target_ID"].to_dict()
    identity_table(snakemake.input.search, mapping).to_csv(snakemake.output.similarity, sep="\t", index=False)
