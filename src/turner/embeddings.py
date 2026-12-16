import argparse
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from Bio import SeqIO
from multimolecule import RnaFmModel, RnaTokenizer
from umap import UMAP

MAX_AMBIGUOUS = 0.05


def load_database_records(
    source_dir: Path, sequence_ids: set[str] | None = None
) -> dict[str, tuple[str, str]]:
    records = {}
    for fasta_path in sorted(source_dir.glob("bpRNA_*.fasta")):
        match = re.match(r"bpRNA_([^_]+)_", fasta_path.name)
        if match is None:
            continue
        with fasta_path.open() as fasta_file:
            header = fasta_file.readline().strip()
            if not header.startswith(">"):
                continue
            sequence_id = header[1:].split(None, 1)[0].split("|", 1)[0]
            if sequence_ids is not None and sequence_id not in sequence_ids:
                continue
            sequence = "".join(line.strip() for line in fasta_file).upper().replace("T", "U")
        source = match.group(1)
        previous_record = records.get(sequence_id)
        if previous_record is not None and previous_record[0] != source:
            raise ValueError(
                f"Sequence {sequence_id!r} belongs to both "
                f"{previous_record[0]} and {source}"
            )
        records[sequence_id] = (source, sequence)
    return records


def select_balanced_records(
    records: list[tuple[str, str, str]], limit: int | None, seed: int
) -> list[tuple[str, str, str]]:
    records_by_source = {}
    for record in records:
        records_by_source.setdefault(record[2], []).append(record)

    sources = sorted(records_by_source)
    if not sources:
        return []
    if limit is not None and limit < len(sources):
        raise ValueError(
            f"--limit must be at least {len(sources)} to include every database"
        )

    rng = random.Random(seed)
    if limit is None:
        target_count = min(map(len, records_by_source.values())) * len(sources)
    else:
        target_count = min(limit, sum(map(len, records_by_source.values())))
    counts = dict.fromkeys(sources, 0)
    remaining = target_count
    while remaining:
        available = [
            source
            for source in sources
            if counts[source] < len(records_by_source[source])
        ]
        share, remainder = divmod(remaining, len(available))
        if share == 0:
            for source in rng.sample(available, remainder):
                counts[source] += 1
            break
        step = min(
            share,
            min(len(records_by_source[source]) - counts[source] for source in available),
        )
        for source in available:
            counts[source] += step
        remaining -= step * len(available)

    selected = []
    for source in sources:
        selected.extend(rng.sample(records_by_source[source], counts[source]))
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fasta",
        help="Optional FASTA whose record IDs restrict the per-record files to use",
    )
    parser.add_argument(
        "--source-dir",
        default="data/fastaFiles",
        help="Per-sequence FASTA files used to identify bpRNA database sources",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum total balanced subset size (includes every database)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Selected device: {device}")
    tokenizer = RnaTokenizer.from_pretrained("multimolecule/rnafm")
    model = RnaFmModel.from_pretrained("multimolecule/rnafm").to(device)
    model.eval()

    # Conservative cap: leave room for the start/end tokens.
    max_len = min(1022, model.config.max_position_embeddings - 2)
    print(f"Max sequence length: {max_len} nt")

    sequence_ids = None
    if args.fasta:
        sequence_ids = {
            record.id.split("|", 1)[0]
            for record in SeqIO.parse(args.fasta, "fasta")
        }
    database_records = load_database_records(Path(args.source_dir), sequence_ids)
    if sequence_ids is not None:
        missing_ids = sequence_ids - database_records.keys()
        if missing_ids:
            raise ValueError(
                f"No per-record bpRNA FASTA found for {len(missing_ids)} sequence IDs; "
                f"check --source-dir ({args.source_dir}), e.g. {min(missing_ids)!r}"
            )

    records = []
    skipped = Counter()
    for sequence_id, (source, sequence) in database_records.items():
        if not sequence or len(sequence) > max_len:
            skipped["empty or too long"] += 1
            continue
        ambiguous = sum(c not in "ACGU" for c in sequence) / len(sequence)
        if ambiguous > MAX_AMBIGUOUS:
            skipped["too many ambiguous bases"] += 1
            continue
        records.append((sequence_id, sequence, source))
    print(f"Kept {len(records)} sequences; skipped {dict(skipped)}")

    if not records:
        raise RuntimeError("No usable sequences found")
    records = select_balanced_records(records, args.limit, args.seed)
    source_counts = Counter(source for _, _, source in records)
    print(
        "Balanced database sources: "
        + ", ".join(f"{source}={source_counts[source]}" for source in sorted(source_counts))
        + f" (seed {args.seed})"
    )

    sequences = [sequence for _, sequence, _ in records]
    database_names = [source for _, _, source in records]

    print("Starting embedding")
    embeddings = []
    with torch.inference_mode():
        for i, sequence in enumerate(sequences):
            tokens = tokenizer(sequence, return_tensors="pt").to(device)
            if i == 0:
                first_last = tokens["input_ids"][0][[0, -1]].tolist()
                print("First/last tokens:", tokenizer.convert_ids_to_tokens(first_last))
            hidden = model(**tokens).last_hidden_state[0]
            # Drop the start/end special tokens before pooling.
            embeddings.append(hidden[1:-1].mean(dim=0).cpu().numpy())
            if (i + 1) % 500 == 0:
                print(f"  embedded {i + 1}/{len(sequences)}")

    print(f"Got {len(embeddings)} embeddings")
    print("Starting UMAP")
    umap_embeddings = UMAP(
        n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0
    ).fit_transform(np.asarray(embeddings))
    print("Done")

    figure, source_axis = plt.subplots(figsize=(12, 8), constrained_layout=True)
    source_colors = plt.get_cmap("tab10").colors
    for index, database in enumerate(sorted(set(database_names))):
        points = [i for i, value in enumerate(database_names) if value == database]
        source_axis.scatter(
            umap_embeddings[points, 0],
            umap_embeddings[points, 1],
            s=4,
            color=source_colors[index % len(source_colors)],
            label=f"{database} (n={len(points)})",
        )
    source_axis.set_title("bpRNA database source")
    source_axis.set_xlabel("UMAP 1")
    source_axis.set_ylabel("UMAP 2")
    source_axis.legend(title="bpRNA database", fontsize="small", markerscale=2)
    figure.suptitle("RNA-FM mean-pooled embeddings by bpRNA database source")
    plt.savefig("embedding_panel.png", dpi=800)


if __name__ == "__main__":
    main()