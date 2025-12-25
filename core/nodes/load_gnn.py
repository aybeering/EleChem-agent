from pathlib import Path
from typing import Dict, Optional, Tuple
import sys

_MODEL_CACHE = None
_DEVICE_CACHE = None
_CACHE_KEY: Tuple[str, str] = ("", "")


def _ensure_sys_path():
    repo_root = Path(__file__).resolve().parents[2]
    gnn_path = repo_root / "young-gnn"
    if str(gnn_path) not in sys.path:
        sys.path.append(str(gnn_path))


def _resolve_ckpt(ckpt_path: str) -> Path:
    root = Path(__file__).resolve().parents[2]
    candidate = Path(ckpt_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.expanduser().resolve()


def load_model_once(
    ckpt_path: str,
    device: Optional[str] = None,
    num_layer: int = 5,
    emb_dim: int = 300,
    num_tasks: int = 1,
    graph_pooling: str = "mean",
    gnn_type: str = "gin",
):
    """Load and cache the GNN model."""
    global _MODEL_CACHE, _DEVICE_CACHE, _CACHE_KEY

    _ensure_sys_path()
    import torch
    from predict_smiles import load_model

    resolved_ckpt = _resolve_ckpt(ckpt_path)
    requested_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_key = (str(resolved_ckpt), requested_device)

    if _MODEL_CACHE is not None and cache_key == _CACHE_KEY:
        return _MODEL_CACHE, _DEVICE_CACHE

    torch_device = torch.device(requested_device)
    if not resolved_ckpt.exists():
        raise FileNotFoundError(f"找不到模型权重: {resolved_ckpt}")

    model = load_model(
        ckpt_path=str(resolved_ckpt),
        device=torch_device,
        num_layer=num_layer,
        emb_dim=emb_dim,
        num_tasks=num_tasks,
        graph_pooling=graph_pooling,
        gnn_type=gnn_type,
    )

    _MODEL_CACHE = model
    _DEVICE_CACHE = torch_device
    _CACHE_KEY = cache_key
    return model, torch_device


def get_cached_model():
    if _MODEL_CACHE is None or _DEVICE_CACHE is None:
        raise RuntimeError("GNN 模型尚未加载，请先运行 load_gnn_node。")
    return _MODEL_CACHE, _DEVICE_CACHE


def load_gnn_node(
    state: Dict,
    *,
    ckpt_path: str = "/Users/ayang/agent/predict/young-gnn/final_model/jcesr_5l_seed0_best.pth",
    device: Optional[str] = None,
    num_layer: int = 5,
    emb_dim: int = 300,
    num_tasks: int = 1,
    graph_pooling: str = "mean",
    gnn_type: str = "gin",
):
    """LangGraph 节点：加载 GNN 模型并写入 meta。"""
    meta = state.get("meta", {})
    try:
        _, torch_device = load_model_once(
            ckpt_path=ckpt_path,
            device=device,
            num_layer=num_layer,
            emb_dim=emb_dim,
            num_tasks=num_tasks,
            graph_pooling=graph_pooling,
            gnn_type=gnn_type,
        )
        meta["gnn_device"] = str(torch_device)
        meta["gnn_ckpt"] = str(_CACHE_KEY[0])
        return {"meta": meta}
    except Exception as exc:  # noqa: BLE001
        meta["gnn_error"] = str(exc)
        return {"meta": meta}
