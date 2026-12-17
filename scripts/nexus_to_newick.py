"""Convert a TreeTime NEXUS tree to NHX Newick and remove outlier tips."""

import argparse
import re
from pathlib import Path

import pandas as pd
from ete3 import Tree

ALWAYS_REMOVE = {"a/aichi/2/1968"}


def nexus_to_newick(input_file, treetime_format="new", output_dir=Path(".")):
    with open(input_file) as f:
        newick = next(line for line in f if "tree1" in line)

    newick = newick.replace("\ttree tree1 = [&R] ", "")
    newick = newick.replace(" Tree tree1=", "")
    newick = newick.replace("[&", "[&&NHX:")

    if treetime_format == "old":
        # branch length goes before the annotation block
        newick = re.sub(r"(\[.*?\])(:[0-9Ee.+-]*)", r"\2\1", newick)

    newick = re.sub(r"(\[.*?\])", lambda m: m.group(1).replace(",", ":"), newick)
    newick = re.sub(r'(mutations=".*?")', lambda m: m.group(1).replace(":", "."), newick)

    if treetime_format == "old":
        newick = re.sub(r":bootstrap=(Node\d*)/(\d*)", r":name=\1:conf=\2", newick)
        newick = re.sub(r':bootstrap="(.*?)"', r":name=\1", newick)

    out_path = output_dir / "timetree.newick"
    out_path.write_text(newick)
    return out_path


def run_pruning(tree_file, outliers_file, output_dir=Path("."), collapse_internal=True):
    tree = Tree(str(tree_file), format=1)

    outliers = pd.read_csv(outliers_file, sep="\t")
    column = "Unnamed: 0" if "Unnamed: 0" in outliers.columns else outliers.columns[0]
    outlier_names = set(outliers[column].astype(str))

    print(f"Nodes before: {sum(1 for _ in tree.traverse())}")
    print(f"Leaves before: {len(tree)}")

    kept = set(tree.get_leaf_names()) - outlier_names - ALWAYS_REMOVE
    if not collapse_internal:
        kept |= {n.name for n in tree.traverse() if not n.is_leaf() and n.name}

    tree.prune(kept, preserve_branch_length=True)

    out_path = output_dir / f"{Path(tree_file).stem}_without_outliers.newick"
    tree.write(format=1, features=["name", "mutations", "date"], outfile=str(out_path))

    print(f"Outliers listed: {len(outlier_names)}")
    print(f"Nodes after: {sum(1 for _ in tree.traverse())}")
    print(f"Leaves after: {len(tree)}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Convert TreeTime NEXUS to Newick and remove outliers")
    parser.add_argument("treefile", help="tree in NEXUS format")
    parser.add_argument("outliers", help="TSV with outlier tips")
    parser.add_argument("--format", dest="treetime_format", choices=["new", "old"], default="new")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--keep_internal_nodes", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    newick = nexus_to_newick(args.treefile, args.treetime_format, output_dir)
    run_pruning(newick, args.outliers, output_dir, not args.keep_internal_nodes)


if __name__ == "__main__":
    main()