import numpy as np
import pandas as pd

from .base_baseline import BaseBaseline


def _tanimoto_matrix(smiles: dict[str, str]) -> tuple[dict[str, int], np.ndarray]:
    """Dense ECFP4 Tanimoto matrix over every ligand in the table.

    Dense on purpose: even KIBA has only ~1,600 ligands, so the whole matrix is a few
    megabytes, and every lookup afterwards is an array index instead of a fingerprint
    comparison. An unparseable molecule gets a zero row, which makes it similar to
    nothing and so falls back rather than silently matching everything.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ids = sorted(smiles)
    codes = {id_: i for i, id_ in enumerate(ids)}
    fingerprints = []
    for id_ in ids:
        mol = Chem.MolFromSmiles(smiles[id_])
        fingerprints.append(None if mol is None else generator.GetFingerprint(mol))

    matrix = np.zeros((len(ids), len(ids)), dtype=np.float32)
    columns = [j for j, fp in enumerate(fingerprints) if fp is not None]
    known = [fingerprints[j] for j in columns]
    for i, left in enumerate(fingerprints):
        if left is None:
            continue
        matrix[i, columns] = DataStructs.BulkTanimotoSimilarity(left, known)
    return codes, matrix


def _identity_matrix(path: str) -> tuple[dict[str, int], np.ndarray]:
    """Dense protein identity matrix from the ``prot_similarity`` table.

    A pair missing from the table is similarity 0: MMseqs2 could not align them, which
    is the answer, not a gap. The diagonal is set to 1 whatever the table says, so a
    protein is always its own nearest neighbour.
    """
    table = pd.read_csv(path, sep="\t")
    ids = sorted(set(table["Target_ID_1"]) | set(table["Target_ID_2"]))
    codes = {id_: i for i, id_ in enumerate(ids)}
    matrix = np.zeros((len(ids), len(ids)), dtype=np.float32)
    rows = table["Target_ID_1"].map(codes).to_numpy()
    cols = table["Target_ID_2"].map(codes).to_numpy()
    values = table["identity"].to_numpy(dtype=np.float32)
    matrix[rows, cols] = values
    matrix[cols, rows] = values
    np.fill_diagonal(matrix, 1.0)
    return codes, matrix


class SimilarityKNN(BaseBaseline):
    """Predict a pair from the labels of the most similar training pairs.

    The label-only baselines answer "how much of this score is dataset composition?".
    This one answers the harder question a reviewer of a leakage paper actually asks:
    how much is left once a model may also copy the label of a *similar* pair, without
    any learned representation. A pair is weighted by the product of its protein
    identity and its ligand Tanimoto similarity to the query, and the top ``k`` such
    pairs are averaged under those weights.

    The product makes the baseline adapt to the split by itself, with no special
    casing. In a random or cold-ligand split the query protein is in training, its
    self-identity is 1, and the neighbours are its own similar ligands. In a cold-protein
    split no training pair shares the protein, so only homologues contribute. In a
    doubly-cold split both factors are below 1 and the floor drops on its own.

    When nothing aligns and nothing is similar - every weight zero - the prediction
    falls back to the training mean rather than to an arbitrary neighbour.
    """

    def __init__(
        self,
        smiles: str,
        prot_similarity: str,
        k: int = 5,
        prob: bool = False,
        task: str = "class",
        **kwargs,
    ):
        super().__init__(prob, task)
        if k < 1:
            raise ValueError(f"k has to be at least 1, got {k}")
        self.k = k
        ligands = pd.read_csv(smiles, sep="\t").set_index("Drug_ID")["Drug"].to_dict()
        self.drug_codes, self.drug_sim = _tanimoto_matrix(ligands)
        self.prot_codes, self.prot_sim = _identity_matrix(prot_similarity)

    def fit(self, train: pd.DataFrame):
        """Index the training pairs; there is nothing to learn beyond their labels."""
        self.train_prot = train["Target_ID"].map(self.prot_codes).to_numpy(dtype=float)
        self.train_drug = train["Drug_ID"].map(self.drug_codes).to_numpy(dtype=float)
        self.train_y = train["Y"].to_numpy(dtype=float)
        # A training entity absent from the similarity tables cannot be a neighbour of
        # anything, so it is dropped from the index rather than mapped to code 0 - which
        # would silently make it a neighbour of whichever entity happens to sort first.
        known = ~(np.isnan(self.train_prot) | np.isnan(self.train_drug))
        self.train_prot = self.train_prot[known].astype(int)
        self.train_drug = self.train_drug[known].astype(int)
        self.train_y = self.train_y[known]
        self.fallback = float(train["Y"].mean())

    def predict_pair(self, prot_id: str, drug_id: str) -> float:
        """Weighted mean label of the ``k`` most similar training pairs."""
        prot = self.prot_codes.get(prot_id)
        drug = self.drug_codes.get(drug_id)
        if prot is None or drug is None or not len(self.train_y):
            return self.fallback

        weights = self.prot_sim[prot, self.train_prot] * self.drug_sim[drug, self.train_drug]
        if not weights.any():
            return self.fallback
        if len(weights) > self.k:
            top = np.argpartition(weights, -self.k)[-self.k :]
        else:
            top = np.arange(len(weights))
        w, y = weights[top], self.train_y[top]
        if not w.any():
            return self.fallback
        return float(np.average(y, weights=w))
