from pathlib import Path
from typing import Dict
import sys


def _ensure_sys_path():
    repo_root = Path(__file__).resolve().parents[2]
    gnn_path = repo_root / "young-gnn"
    if str(gnn_path) not in sys.path:
        sys.path.append(str(gnn_path))


def score_node(state: Dict, *, clamp: bool = True):
    """LangGraph 节点：对 SMILES 进行 GNN 预测，输出 gnn_score。"""
    meta = state.get("meta", {})
    smiles = state.get("smiles")
    if not smiles:
        meta["score_error"] = "缺少 smiles"
        return {"meta": meta}

    try:
        _ensure_sys_path()
        from predict_smiles import predict_probability, smiles_to_data
        from core.nodes.load_gnn import get_cached_model

        model, device = get_cached_model()
        data = smiles_to_data(smiles)
        prob = predict_probability(model, data, device)
        prob_val = float(prob[0] if isinstance(prob, (list, tuple)) else prob)
        if clamp:
            prob_val = max(0.0, min(1.0, prob_val))
        return {"gnn_score": prob_val, "meta": meta}
    except Exception as exc:  # noqa: BLE001
        meta["score_error"] = str(exc)
        return {"meta": meta}
