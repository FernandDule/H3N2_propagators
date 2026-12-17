"""For every mutation on a tree, collect the clade of nodes that still carry it."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from ete3 import Tree
from tqdm import tqdm


def parse_attribute(raw):
    if not raw:
        return []
    return [item for item in raw.strip('"').split(".") if item]


def pair_mutations(nt_mutations, aa_mutations):
    # one aa substitution can correspond to several nt mutations in its codon
    by_codon = {int(aa[1:-1]): aa for aa in aa_mutations}
    pairs = []
    for nt in nt_mutations:
        codon = (int(nt[1:-1]) - 1) // 3 + 1
        if codon in by_codon:
            pairs.append((nt, by_codon[codon]))
    return pairs


def collect_clade(root, stop_names):
    # iterative traversal: deep trees exceed the recursion limit
    names = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.name in stop_names:
            continue
        names.append(node.name)
        stack.extend(node.children)
    return names


def generate_clades(tree_file, regime=1, output_dir="."):
    tree = Tree(str(tree_file), format=1)

    nodes = {}
    pairs_by_node = {}
    for node in tree.traverse():
        nodes[node.name] = node
        pairs_by_node[node.name] = pair_mutations(
            parse_attribute(getattr(node, "mutations", None)),
            parse_attribute(getattr(node, "akmutations", None)),
        )

    by_position = defaultdict(list)
    for name, pairs in pairs_by_node.items():
        for nt, aa in pairs:
            by_position[aa[1:-1]].append((name, nt, aa))

    rows = [
        {"mutation": nt, "akmutation": aa, "ID": name}
        for name, pairs in pairs_by_node.items()
        for nt, aa in pairs
    ]
    table = pd.DataFrame(rows, columns=["mutation", "akmutation", "ID"])

    def find_clade(row):
        root = row["ID"]
        aa = row["akmutation"]
        nt_pos = row["mutation"][1:-1]
        synonymous = aa[0] == aa[-1]

        stop_names = set()
        for name, other_nt, other_aa in by_position[aa[1:-1]]:
            if name == root:
                continue
            if not regime:
                stop_names.add(name)
            elif other_aa[0] != other_aa[-1]:
                stop_names.add(name)

        return collect_clade(nodes[root], stop_names)

    tqdm.pandas()
    table["kladochka"] = table.progress_apply(find_clade, axis=1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "clades_table.csv"
    table.to_csv(out_file, index=False)
    return out_file


def main():
    parser = argparse.ArgumentParser(description="Build clades for every mutation")
    parser.add_argument("treefile", help="tree in Newick NHX format")
    parser.add_argument(
        "--regime", type=int, choices=[0, 1], default=1,
        help="1: non-synonymous change in the codon ends the clade; "
             "0: any change in the codon ends the clade",
    )
    parser.add_argument("--output_dir", default=".")
    args = parser.parse_args()

    generate_clades(args.treefile, args.regime, args.output_dir)


if __name__ == "__main__":
    main()