import json
from pathlib import Path
from typing import Dict, Optional


def _slugify(smiles: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in smiles)
    return safe or "molecule"


def format_output_node(
    state: Dict,
    *,
    output_path: Optional[str] = None,
    dump_json: bool = True,
):
    """LangGraph 节点：整理最终输出并可选落盘。"""
    meta = state.get("meta", {})
    smiles = state.get("smiles", "")
    output = {
        "smiles": smiles,
        "gnn_score": state.get("gnn_score"),
        "pos_report": state.get("pos_report"),
        "neg_report": state.get("neg_report"),
        "pos_conf": state.get("pos_conf"),
        "neg_conf": state.get("neg_conf"),
        "final_judgement": state.get("final_judgement"),
        "meta": meta,
    }

    if dump_json:
        if output_path:
            path = Path(output_path)
        else:
            repo_root = Path(__file__).resolve().parents[2]
            default_name = f"{_slugify(smiles)}.json" if smiles else "output.json"
            path = repo_root / "data" / "output" / default_name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        meta["output_file"] = str(path)

    return {"final_output": output, "meta": meta}
