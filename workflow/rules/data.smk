final_output = sh._target("prepare_all", sh.namer(config) + ".pkl")
cluster_name = sh.namer(config["split_data"]["cluster"])
# parse_dataset (balanced filtering, over/undersampling) and split_data draw random
# numbers, so the seed has to be in their names or a re-seeded run silently reuses the
# old files. Every other stage is deterministic and stays shared across seeds.
seed = {"seed": config["seed"]}


rule parse_dataset:
    input:
        inter=sh.tables["inter"],
    output:
        inter=sh._target("parse_dataset", sh.namer({**config["parse_dataset"], **seed}) + ".tsv"),
    script:
        "../scripts/parse_dataset.py"


# Clustering is expensive and seed-independent, splitting is cheap and reseeded, so
# they are separate rules: a re-split does not re-cluster.
rule prot_fasta:
    input:
        seqs=sh.tables["prot"],
    output:
        fasta=sh._target("cluster_prots", cluster_name + ".fasta"),
        mapping=sh._target("cluster_prots", cluster_name + "_ids.tsv"),
    script:
        "../scripts/prot_fasta.py"


rule mmseqs_cluster:
    input:
        fasta=rules.prot_fasta.output.fasta,
    output:
        clusters=sh._target("cluster_prots", cluster_name + "_mmseqs_cluster.tsv"),
    params:
        prefix=lambda w, output: output.clusters[: -len("_cluster.tsv")],
        tmp=lambda w, output: output.clusters + "_tmp",
        min_seq_id=config["split_data"]["cluster"]["prot_identity"],
    log:
        sh._target("cluster_prots", cluster_name + "_mmseqs.log"),
    conda:
        "../envs/mmseqs.yaml"
    shell:
        # --threads 1 and an explicit cluster mode: mmseqs is otherwise free to vary
        # its output with the thread count, and the split seed would then no longer
        # describe the experiment.
        "mmseqs easy-cluster {input.fasta} {params.prefix} {params.tmp} "
        "--min-seq-id {params.min_seq_id} -c 0.8 --cov-mode 0 --cluster-mode 0 "
        "--threads 1 -v 1 > {log} 2>&1"


# All-vs-all identity, for the similarity baseline. Reached by `rule all` through
# `baseline`, so every build pays for the search: the similarity floor is reported for
# every split, and a floor that exists only on request is one no reader ever sees.
rule mmseqs_search:
    input:
        fasta=rules.prot_fasta.output.fasta,
    output:
        search=sh._target("prot_similarity", cluster_name + "_search.m8"),
    params:
        tmp=lambda w, output: output.search + "_tmp",
    log:
        sh._target("prot_similarity", cluster_name + "_search.log"),
    conda:
        "../envs/mmseqs.yaml"
    shell:
        # -e 10000 and --min-seq-id 0: a weak hit is still a similarity, and the
        # baseline, not the search, decides what counts as close. --threads 1 for the
        # same reproducibility reason as the clustering rule.
        "mmseqs easy-search {input.fasta} {input.fasta} {output.search} {params.tmp} "
        "--min-seq-id 0 -e 10000 --threads 1 -v 1 "
        "--format-output query,target,fident,alnlen,qlen,tlen > {log} 2>&1"


rule prot_similarity:
    input:
        search=rules.mmseqs_search.output.search,
        mapping=rules.prot_fasta.output.mapping,
    output:
        similarity=sh._target("prot_similarity", cluster_name + ".tsv"),
    script:
        "../scripts/prot_similarity.py"


rule cluster_prots:
    input:
        clusters=rules.mmseqs_cluster.output.clusters,
        mapping=rules.prot_fasta.output.mapping,
    output:
        clusters=sh._target("cluster_prots", cluster_name + ".tsv"),
    script:
        "../scripts/cluster_prots.py"


rule cluster_drugs:
    input:
        smiles=sh.tables["lig"],
    output:
        clusters=sh._target("cluster_drugs", cluster_name + ".tsv"),
    params:
        cutoff=config["split_data"]["cluster"]["drug_similarity"],
    script:
        "../scripts/cluster_drugs.py"


def split_inputs() -> dict:
    """Inputs for `split_data`, which depend on the split method.

    Declared conditionally so that a random split does not pull the MMseqs2 conda
    environment into the DAG and build it for nothing.
    """
    inputs = {"inter": rules.parse_dataset.output.inter}
    method = config["split_data"]["method"]
    if method == "cluster_target":
        inputs["clusters"] = rules.cluster_prots.output.clusters
    elif method == "cluster_drug":
        inputs["clusters"] = rules.cluster_drugs.output.clusters
    elif method == "cluster_both":
        # Doubly cold: both clusterings, so both sides can be held out at once.
        inputs["prot_clusters"] = rules.cluster_prots.output.clusters
        inputs["drug_clusters"] = rules.cluster_drugs.output.clusters
    elif method == "target":
        # Sequences, for exact-duplicate deduplication. They are not in `inter`:
        # parse_dataset leaves only Drug_ID, Target_ID and Y.
        inputs["seqs"] = sh.tables["prot"]
    elif method in ("drug", "scaffold"):
        # SMILES, for the same deduplication on the ligand side, and for the
        # Bemis-Murcko scaffolds that `scaffold` groups on.
        inputs["smiles"] = sh.tables["lig"]
    return inputs


rule split_data:
    input:
        **split_inputs(),
    output:
        split_data=sh._target(
            "split_data",
            sh.namer({**config["split_data"], **config["parse_dataset"], **seed}) + ".tsv",
        ),
    params:
        method=config["split_data"]["method"],
        train=config["split_data"]["train"],
        val=config["split_data"]["val"],
    script:
        "../scripts/split_data.py"


# Every baseline on the exact split a model is trained on: the floor every reported number
# has to clear. Both families, label-only and similarity, so that no split the workflow
# builds is missing the floor the results are read against.
rule baseline:
    input:
        split_data=rules.split_data.output.split_data,
        smiles=sh.tables["lig"],
        similarity=rules.prot_similarity.output.similarity,
    output:
        baseline=sh._target("baseline", os.path.basename(rules.split_data.output.split_data)[: -len(".tsv")] + ".json"),
    params:
        task=config["parse_dataset"]["task"],
    run:
        import json
        from pliers.models.pli.baseline.run import report

        scores = report(
            input.split_data,
            task=params.task,
            smiles=input.smiles,
            prot_similarity=input.similarity,
        )
        with open(output.baseline, "w") as handle:
            json.dump(scores, handle, indent=2)


rule prepare_all:
    input:
        drugs=rules.prepare_drugs.output.pickle,
        prots=prot_data,
        inter=rules.split_data.output.split_data,
    output:
        combined_pickle=final_output,
    script:
        "../scripts/prepare_all.py"


# The correctness gate on a finished dataset: an entity, or a whole similarity cluster,
# on both sides of the train/test boundary, or an empty val/test split, fails the build
# here rather than surfacing as a mysterious result after a GPU run. Part of `rule all`,
# so it runs on every build; cheap, since it only reads the pickle it describes.
rule dataset_stats:
    input:
        pickle=final_output,
    output:
        stats=sh._target("dataset_stats", sh.namer(config) + ".json"),
    script:
        "../scripts/dataset_stats.py"


# One self-contained page per built dataset, rendered from the two JSONs the stages above
# already wrote. No new metric is computed here; it exists so that the numbers a reader
# needs are in one place rather than spread over a pickle and two hash-named files.
rule report:
    input:
        stats=rules.dataset_stats.output.stats,
        baseline=rules.baseline.output.baseline,
    output:
        html=sh._target("report", sh.namer(config) + ".html"),
    run:
        from pliers.report import write_report

        write_report(input.stats, input.baseline, output.html)
