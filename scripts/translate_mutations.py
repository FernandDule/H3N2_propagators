"""Translate nucleotide mutations on a tree into amino acid substitutions."""

import argparse
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq
from ete3 import Tree

# B and Z are resolved to the more common residue, X is dropped
AMBIGUOUS_AA = {"B": "D", "Z": "E", "J": "I", "X": None}


def parse_mutations(raw):
    mutations = []
    for token in raw.strip('"').split("."):
        if token:
            mutations.append((token[0], int(token[1:-1]) - 1, token[-1]))
    return mutations


def reconstruct_parent(seq, mutations):
    parent = list(str(seq))
    for ancestral, index, _ in mutations:
        parent[index] = ancestral
    return Seq("".join(parent))


def translate_codon_changes(seq, parent_seq, mutations, cds_length):
    # several mutations in one codon give a single substitution
    codons = sorted({i // 3 for _, i, _ in mutations if i < cds_length})
    labels = []
    for c in codons:
        new_aa = str(seq[c * 3:c * 3 + 3].translate())
        old_aa = str(parent_seq[c * 3:c * 3 + 3].translate())
        new_aa = AMBIGUOUS_AA.get(new_aa, new_aa)
        old_aa = AMBIGUOUS_AA.get(old_aa, old_aa)
        if new_aa and old_aa:
            labels.append(f"{old_aa}{c + 1}{new_aa}")
    return labels


def has_premature_stop(protein):
    stop = protein.find("*")
    return stop != -1 and stop != len(protein) - 1


def translate_mutations(tree_file, fasta_file, write_sequences=False, cds_length=1698, output_dir="."):
    tree = Tree(str(tree_file), format=1)
    sequences = {rec.name: rec.seq for rec in SeqIO.parse(str(fasta_file), "fasta")}

    with_mutations = 0
    stopped = []

    for node in tree.traverse():
        if node.name not in sequences:
            continue
        node.add_feature("seq", sequences[node.name])

        if has_premature_stop(str(node.seq.translate())):
            stopped.append(node.name)

        raw = getattr(node, "mutations", None)
        if not raw:
            continue
        mutations = parse_mutations(raw)

        parent_seq = reconstruct_parent(node.seq, mutations)
        node.add_feature("oldseq", parent_seq)

        labels = translate_codon_changes(node.seq, parent_seq, mutations, cds_length)
        if labels:
            node.add_feature("akmutations", '"' + ".".join(labels) + '"')
            with_mutations += 1

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = ["name", "conf", "date", "mutations", "akmutations"]
    if write_sequences:
        features += ["oldseq", "seq"]
    out_tree = output_dir / "treefile_translated.newick"
    tree.write(format=1, features=features, outfile=str(out_tree))

    with open(output_dir / "stopped_proteins.txt", "w") as f:
        f.writelines(name + "\n" for name in stopped)

    print(f"Nodes with substitutions: {with_mutations}")
    print(f"Proteins with premature stop: {len(stopped)}")
    return out_tree


def main():
    parser = argparse.ArgumentParser(description="Translate tree mutations into amino acid substitutions")
    parser.add_argument("treefile", help="tree in Newick format")
    parser.add_argument("sequences", help="ancestral sequences in FASTA format")
    parser.add_argument("--write_sequences", action="store_true")
    parser.add_argument("--cds_length", type=int, default=1698)
    parser.add_argument("--output_dir", default=".")
    args = parser.parse_args()

    translate_mutations(args.treefile, args.sequences, args.write_sequences, args.cds_length, args.output_dir)


if __name__ == "__main__":
    main()