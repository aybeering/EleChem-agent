from typing import Dict


def attach_conf_node(state: Dict, *, clamp: bool = True):
    """LangGraph 节点：根据 gnn_score 写入正反置信度。"""
    meta = state.get("meta", {})
    score = state.get("gnn_score")
    if score is None:
        meta["conf_error"] = "缺少 gnn_score"
        return {"meta": meta}

    try:
        pos_conf = float(score)
        neg_conf = 1.0 - pos_conf
        if clamp:
            pos_conf = max(0.0, min(1.0, pos_conf))
            neg_conf = max(0.0, min(1.0, neg_conf))
        return {"pos_conf": pos_conf, "neg_conf": neg_conf, "meta": meta}
    except Exception as exc:  # noqa: BLE001
        meta["conf_error"] = str(exc)
        return {"meta": meta}
