from __future__ import annotations
from typing import Dict, Any, List
import torch

def inspect_prothgt_pt(path: str) -> Dict[str, Any]:
    hd = torch.load(path, map_location="cpu")

    out: Dict[str, Any] = {}
    out["type"] = str(type(hd))

    try:
        node_types = list(hd.node_types)
        edge_types = list(hd.edge_types)
    except Exception as e:
        raise RuntimeError("Not a torch_geometric HeteroData object") from e

    out["node_types"] = node_types
    out["edge_types"] = [tuple(x) for x in edge_types]

    node_info: Dict[str, Any] = {}
    for nt in node_types:
        store = hd[nt]
        keys = [k for k in store.keys()]
        num_nodes = int(store.num_nodes)
        shapes: Dict[str, Any] = {}
        for k in keys:
            v = store[k]
            if hasattr(v, "shape"):
                shapes[k] = list(v.shape)
        node_info[nt] = {"num_nodes": num_nodes, "keys": keys, "shapes": shapes}
    out["node_info"] = node_info
    return out
