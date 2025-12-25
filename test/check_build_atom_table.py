"""
Quick script to verify `_build_atom_table` works on a SMILES string.

Usage:
    python test/check_build_atom_table.py --smiles "CCO" --pretty
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure repository root is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from chemagent.str import structure_parser  # noqa: E402


def _build_and_validate_atom_table(smiles: str):
    if not structure_parser.RDKIT_AVAILABLE:
        raise RuntimeError("RDKit is not installed; install `rdkit` before running _build_atom_table.")

    mol = structure_parser.Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")

    atom_table = structure_parser._build_atom_table(mol)

    required_keys = {
        "atom_index",
        "element",
        "hybridization",
        "formal_charge",
        "lone_pairs",
        "aromatic",
        "in_ring",
        "degree",
        "total_valence",
        "atomic_num",
    }

    # Basic sanity checks to confirm output shape matches the molecule
    atom_count = mol.GetNumAtoms()
    indices_ok = sorted(a["atom_index"] for a in atom_table) == list(range(atom_count))
    keys_ok = all(required_keys.issubset(a.keys()) for a in atom_table)

    summary = {
        "smiles": smiles,
        "atom_count": atom_count,
        "record_count": len(atom_table),
        "indices_ok": indices_ok,
        "keys_ok": keys_ok,
        "atom_table": atom_table,
    }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Check chemagent.str._build_atom_table output.")
    parser.add_argument("--smiles", type=str, default="CCO", help="SMILES string to parse.")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print formatted atom table instead of JSON summary.",
    )
    args = parser.parse_args()

    summary = _build_and_validate_atom_table(args.smiles)

    if args.pretty:
        print(structure_parser.format_atom_table(summary["atom_table"]))
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    # Exit non-zero if structure looks malformed
    if not (summary["indices_ok"] and summary["keys_ok"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
