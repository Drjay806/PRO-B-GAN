from __future__ import annotations
import os
from typing import Dict, Tuple
import numpy as np

from .io_utils import read_tsv_triples, write_csv_triples, save_json
from .inverse_utils import remove_inverses_if_present

def _build_id_maps(train_raw: np.ndarray, val_raw: np.ndarray, test_raw: np.ndarray) -> Tuple[Dict[str,int], Dict[str,int]]:
    entities = set()
    relations = set()
    for arr in [train_raw, val_raw, test_raw]:
        entities.update(arr[:, 0].tolist())
        entities.update(arr[:, 2].tolist())
        relations.update(arr[:, 1].tolist())
    ent2id = {e: i for i, e in enumerate(sorted(list(entities)))}
    rel2id = {r: i for i, r in enumerate(sorted(list(relations)))}
    return ent2id, rel2id

def _map_triples(arr: np.ndarray, ent2id: Dict[str,int], rel2id: Dict[str,int]) -> np.ndarray:
    h = np.array([ent2id[x] for x in arr[:, 0]], dtype=np.int64)
    r = np.array([rel2id[x] for x in arr[:, 1]], dtype=np.int64)
    t = np.array([ent2id[x] for x in arr[:, 2]], dtype=np.int64)
    return np.stack([h, r, t], axis=1)

def ingest_kgbert_dataset(
    src_dir: str,
    out_dir_processed: str,
    remove_inverses_variant: bool,
    overlap_threshold: float = 0.5,
) -> Dict:
    train_path = os.path.join(src_dir, "train.tsv")
    dev_path = os.path.join(src_dir, "dev.tsv")
    if not os.path.exists(dev_path):
        dev_path = os.path.join(src_dir, "valid.tsv")
    
    test_path = os.path.join(src_dir, "test.tsv")
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing train split: {train_path}")
    if not os.path.exists(dev_path):
        raise FileNotFoundError(f"Missing dev/valid split: {dev_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Missing test split: {test_path}")


    train_raw = read_tsv_triples(train_path)
    val_raw = read_tsv_triples(dev_path)
    test_raw = read_tsv_triples(test_path)

    ent2id, rel2id = _build_id_maps(train_raw, val_raw, test_raw)
    train = _map_triples(train_raw, ent2id, rel2id)
    val = _map_triples(val_raw, ent2id, rel2id)
    test = _map_triples(test_raw, ent2id, rel2id)

    meta: Dict = {
        "source": "kg-bert",
        "src_dir": src_dir,
        "num_entities": int(len(ent2id)),
        "num_relations": int(len(rel2id)),
        "has_entity2text": os.path.exists(os.path.join(src_dir, "entity2text.txt")) or os.path.exists(os.path.join(src_dir, "entity2textlong.txt")),
        "has_relation2text": os.path.exists(os.path.join(src_dir, "relation2text.txt")),
    }

    if remove_inverses_variant:
        train2, val2, test2, inv_meta, found_any = remove_inverses_if_present(train, val, test, overlap_threshold=overlap_threshold)
        meta.update(inv_meta)
        train, val, test = train2, val2, test2
        meta["no_inverses_is_copy"] = (not found_any)

    os.makedirs(out_dir_processed, exist_ok=True)
    write_csv_triples(os.path.join(out_dir_processed, "train.csv"), train)
    write_csv_triples(os.path.join(out_dir_processed, "val.csv"), val)
    write_csv_triples(os.path.join(out_dir_processed, "test.csv"), test)

    id2entity = [None] * len(ent2id)
    for k, v in ent2id.items():
        id2entity[v] = k
    id2relation = [None] * len(rel2id)
    for k, v in rel2id.items():
        id2relation[v] = k

    with open(os.path.join(out_dir_processed, "id2entity.txt"), "w") as f:
        for i, s in enumerate(id2entity):
            f.write(f"{i}\t{s}\n")
    with open(os.path.join(out_dir_processed, "id2relation.txt"), "w") as f:
        for i, s in enumerate(id2relation):
            f.write(f"{i}\t{s}\n")

    save_json(os.path.join(out_dir_processed, "meta.json"), meta)
    return meta
