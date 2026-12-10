"""Featurise proteins as mean-pooled embeddings from any HuggingFace protein language model.

This is the sequence arm of the structure-versus-sequence comparison, so it has to be
matched with `model.prot.method: vector` - `GraphEncoder` cannot consume a lone vector.

It replaces the fair-esm script that was hardcoded to ESM-1b. The default model is still
that checkpoint (`facebook/esm1b_t33_650M_UR50S`), now loaded through `transformers`.
"""

import re

import pandas as pd
import torch

# The ProtTrans family (ProtT5, ProtBERT, ProtAlbert) was pretrained on residues separated
# by spaces, with rare amino acids collapsed to X. HuggingFace records neither convention.
SPACE_JOIN_TYPES = frozenset({"t5", "bert", "albert"})

# These families start position ids at `pad_token_id + 1`, so the first residue sits at
# position 2 and the position table's last two rows are unreachable. ESM-1b's table has
# 1026 rows and holds 1024 tokens; asking for more is an IndexError, not a truncation.
POSITION_OFFSET_TYPES = frozenset({"esm", "roberta", "xlm-roberta"})

# One of each standard residue: enough to see whether a tokenizer splits per residue.
PROBE_SEQUENCE = "ACDEFGHIKLMNPQRSTVWY"

# transformers reports `int(1e30)` as the context of a tokenizer that does not know it.
_PLACEHOLDER_LIMIT = 100_000


def needs_space_join(model_type: str, setting: bool | str = "auto") -> bool:
    """Whether residues must be space-separated before tokenizing.

    ``setting`` is the ``space_join`` config key: ``auto`` decides from the model family,
    an explicit boolean wins.
    """
    if setting == "auto":
        return model_type in SPACE_JOIN_TYPES
    if isinstance(setting, bool):
        return setting
    raise ValueError(f"space_join must be 'auto', true or false, got {setting!r}")


def prepare_text(sequence: str, space_join: bool) -> str:
    """The string actually handed to the tokenizer."""
    if not space_join:
        return sequence
    return " ".join(re.sub("[UZOB]", "X", sequence))


def tokenization_is_sane(tokenizer, space_join: bool) -> bool:
    """True if the tokenizer sees one token per residue, with no unknowns.

    This is the failure worth refusing to run past: ProtBERT and ProtT5 given a raw
    sequence tokenize it into one unknown token or a few word pieces, and the model still
    returns finite, plausible-looking vectors that mean nothing.
    """
    ids = tokenizer(prepare_text(PROBE_SEQUENCE, space_join), add_special_tokens=False)["input_ids"]
    if len(ids) < 0.9 * len(PROBE_SEQUENCE):
        return False
    unk = getattr(tokenizer, "unk_token_id", None)
    return unk is None or sum(i == unk for i in ids) <= 0.1 * len(ids)


def max_residues(
    model_max_length: int | None,
    max_position_embeddings: int | None,
    n_special: int,
    override: int | None = None,
    position_offset: int = 0,
) -> int | None:
    """The longest sequence the model accepts, in residues; ``None`` if it has no limit.

    Takes the tighter of the tokenizer's limit and the config's position table (less the
    unreachable ``position_offset`` rows), and leaves room for the special tokens. The ESM
    tokenizers report the HuggingFace placeholder, so for them it is the config that
    speaks: ESM-1b's 1026 rows, minus 2, minus cls and eos, is the 1022 residues this
    pipeline has always used.
    """
    if override is not None:
        return override
    positions = max_position_embeddings - position_offset if max_position_embeddings else None
    limits = [v for v in (model_max_length, positions) if v and v < _PLACEHOLDER_LIMIT]
    return min(limits) - n_special if limits else None


def position_offset(model_type: str, pad_token_id: int | None) -> int:
    """How many rows of the position table this family cannot reach."""
    if model_type in POSITION_OFFSET_TYPES and pad_token_id is not None:
        return pad_token_id + 1
    return 0


def truncation_report(sequences: dict[str, str], limit: int | None) -> tuple[int, int]:
    """How many sequences exceed the model's context, and by how much at worst.

    Truncation used to be silent. The structure arm builds its graph from the whole
    chain, so in the comparison this featurisation is meant to be matched against, a
    truncated protein is a confound rather than a detail - it has to be reported and
    disclosed, not discovered later.
    """
    if limit is None:
        return 0, 0
    excess = [len(seq) - limit for seq in sequences.values() if len(seq) > limit]
    return len(excess), max(excess, default=0)


def pool(hidden: torch.Tensor, attention_mask: torch.Tensor, special_tokens_mask: torch.Tensor) -> torch.Tensor:
    """Mean over the residue positions only: ``(B, T, D)`` to ``(B, D)``.

    Padding and special tokens (cls, eos, ...) are excluded, which is what indexing
    ``[1 : len + 1]`` did for ESM, but without assuming one start token and one end token.
    """
    keep = (attention_mask.bool() & ~special_tokens_mask.bool()).unsqueeze(-1)
    count = keep.sum(dim=1)
    if bool((count == 0).any()):
        raise RuntimeError("a sequence has no residue tokens to pool over")
    return (hidden * keep).sum(dim=1) / count


def batches(lengths: list[int], batch_tokens: int) -> list[list[int]]:
    """Index groups, shortest first, each holding at most ``batch_tokens`` padded tokens.

    A single sequence over the budget still gets a batch of its own.
    """
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    groups, current = [], []
    for i in order:
        if current and (len(current) + 1) * lengths[i] > batch_tokens:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    return groups


def resolve_config(model_id: str, **kwargs):
    """``AutoConfig``, rescued for checkpoints whose config.json has no ``model_type``.

    ``Rostlab/prot_bert`` is the common case: it names ``BertForMaskedLM`` under
    ``architectures`` and nothing else, which transformers 5 refuses. The type is taken
    from the longest config class name that prefixes the architecture.
    """
    from transformers import AutoConfig, PretrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    try:
        return AutoConfig.from_pretrained(model_id, **kwargs)
    except ValueError:
        raw, _ = PretrainedConfig.get_config_dict(model_id, **kwargs)
        arch = (raw.get("architectures") or [""])[0]
        known = {
            k: v.removesuffix("Config")
            for k, v in CONFIG_MAPPING_NAMES.items()
            if arch.startswith(v.removesuffix("Config"))
        }
        if raw.get("model_type") or not known:
            raise
        return AutoConfig.for_model(max(known, key=lambda k: len(known[k])), **raw)


def load_tokenizer(model_id: str, trust_remote_code: bool):
    """Tokenizer and config for ``model_id``; cheap, no weights are fetched."""
    from transformers import AutoTokenizer

    config = resolve_config(model_id, trust_remote_code=trust_remote_code)
    kwargs = {"trust_remote_code": trust_remote_code, "config": config}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    except Exception:
        # Some sentencepiece models (ProtT5) cannot be converted to a fast tokenizer on
        # every `tokenizers` version; the slow one loads the same checkpoint.
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False, **kwargs)
    return tokenizer, config


def load_encoder(model_id: str, config, trust_remote_code: bool):
    """The model, as an encoder."""
    from transformers import AutoModel, AutoModelForTextEncoding

    # An encoder-decoder (T5) must load as its encoder alone: AutoModel builds the decoder
    # too, and then cannot be called without decoder inputs.
    auto = AutoModelForTextEncoding if getattr(config, "is_encoder_decoder", False) else AutoModel
    return auto.from_pretrained(model_id, config=config, trust_remote_code=trust_remote_code).eval()


def embed(sequences: dict[str, str], params: dict) -> dict[str, torch.Tensor]:
    """One mean-pooled vector per protein, keyed like ``sequences``."""
    tokenizer, config = load_tokenizer(params["model_id"], params["trust_remote_code"])
    space_join = needs_space_join(getattr(config, "model_type", ""), params["space_join"])
    if not tokenization_is_sane(tokenizer, space_join):
        raise RuntimeError(
            f"{params['model_id']}: the tokenizer does not split a protein into one token per residue "
            f"(space_join={space_join}). Set prots.features.plm.space_join to the other value, or use a "
            "model with a per-residue vocabulary; subword tokenizers are not supported."
        )

    limit = max_residues(
        getattr(tokenizer, "model_max_length", None),
        getattr(config, "max_position_embeddings", None),
        tokenizer.num_special_tokens_to_add(pair=False),
        params["max_residues"],
        position_offset(getattr(config, "model_type", ""), getattr(config, "pad_token_id", None)),
    )
    truncated, worst = truncation_report(sequences, limit)
    if truncated:
        print(
            f"WARNING: {truncated} of {len(sequences)} sequences exceed {params['model_id']}'s "
            f"{limit}-residue context and are truncated (longest by {worst} residues). "
            "The structure arm uses the whole chain, so disclose this when comparing them."
        )

    # Only now the weights: a misconfigured tokenizer should not cost a multi-GB download.
    model = load_encoder(params["model_id"], config, params["trust_remote_code"])
    device = params["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    ids = list(sequences)
    cut = [sequences[i][:limit] for i in ids]  # `[:None]` keeps the whole chain
    texts = [prepare_text(s, space_join) for s in cut]
    layer = params["layer"]
    out = {}
    with torch.no_grad():
        for group in batches([len(s) for s in cut], params["batch_tokens"]):
            enc = tokenizer(
                [texts[i] for i in group], return_tensors="pt", padding=True, return_special_tokens_mask=True
            )
            special = enc.pop("special_tokens_mask")
            result = model(**enc.to(device), output_hidden_states=layer != "last")
            hidden = result.last_hidden_state if layer == "last" else result.hidden_states[layer]
            pooled = pool(hidden.float(), enc["attention_mask"], special.to(device)).cpu()
            for row, i in enumerate(group):
                out[ids[i]] = pooled[row]
    return out


def generate_plm(prot: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Mean-pooled representations, one ``(1, D)`` row per protein, in ``prot``'s order."""
    vectors = embed(prot["Target"].to_dict(), params)
    prot["data"] = [{"x": vectors[prot_id].unsqueeze(0)} for prot_id in prot.index]
    return prot


if __name__ == "__main__":
    prots = pd.read_csv(snakemake.input.seqs, sep="\t").set_index("Target_ID")
    prots = generate_plm(prots, dict(snakemake.params.plm))
    prots.to_pickle(snakemake.output.pickle)
