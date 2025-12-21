from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np

def _pairs_for_relation(triples: np.ndarray, r: int) -> set:
    sel = triples[triples[:, 1] == r]
    if sel.size == 0:
        return set()
    pairs = sel[:, [0, 2]]
    return set(map(tuple, pairs.tolist()))

def detect_inverse_pairs(
    triples_all: np.ndarray,
    overlap_threshold: float = 0.5,
    max_relations: int = 50000,
) -> List[Tuple[int, int, float]]:
    triples_all = triples_all.astype(np.int64)
    rels = np.unique(triples_all[:, 1])
    if rels.size > max_relations:
        raise ValueError("Too many relations for inverse detection")

    rel_to_pairs: Dict[int, set] = {}
    rel_to_swapped: Dict[int, set] = {}

    for r in rels.tolist():
        s = _pairs_for_relation(triples_all, int(r))
        rel_to_pairs[int(r)] = s
        rel_to_swapped[int(r)] = set((b, a) for (a, b) in s)

    rels_list = rels.tolist()
    out: List[Tuple[int, int, float]] = []
    for i in range(len(rels_list)):
        r1 = int(rels_list[i])
        s1 = rel_to_pairs[r1]
        if not s1:
            continue
        for j in range(i + 1, len(rels_list)):
            r2 = int(rels_list[j])
            s2s = rel_to_swapped[r2]
            if not s2s:
                continue
            inter = s1.intersection(s2s)
            if not inter:
                continue
            overlap = len(inter) / max(1, len(s1))
            if overlap >= overlap_threshold:
                out.append((r1, r2, float(overlap)))

    out.sort(key=lambda x: -x[2])
    return out

def remove_inverses_if_present(
    train: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    overlap_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict, bool]:
    train = train.astype(np.int64)
    val = val.astype(np.int64)
    test = test.astype(np.int64)

    all_tr = np.concatenate([train, val, test], axis=0)
    inv_pairs = detect_inverse_pairs(all_tr, overlap_threshold=overlap_threshold)

    if len(inv_pairs) == 0:
        meta = {
            "inverse_detection": {
                "overlap_threshold": overlap_threshold,
                "inverse_pairs": [],
                "removed_relations": [],
                "found_any": False,
            }
        }
        return train, val, test, meta, False

    remove_rels = set()
    for r1, r2, _ in inv_pairs:
        if r1 in remove_rels or r2 in remove_rels:
            continue
        remove_rels.add(int(r2))

    def filt(x: np.ndarray) -> np.ndarray:
        rr = x[:, 1].astype(np.int64)
        keep = np.array([int(v) not in remove_rels for v in rr], dtype=bool)
        return x[keep]

    meta = {
        "inverse_detection": {
            "overlap_threshold": overlap_threshold,
            "inverse_pairs": [(int(a), int(b), float(s)) for a, b, s in inv_pairs],
            "removed_relations": sorted([int(r) for r in remove_rels]),
            "found_any": True,
        }
    }
    return filt(train), filt(val), filt(test), meta, True
