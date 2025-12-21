from __future__ import annotations
import os
from typing import Dict
import numpy as np

from .io_utils import write_csv_triples, save_json
from .inverse_utils import remove_inverses_if_present

def ingest_kinship_pykeen(
    out_dir_processed: str,
    remove_inverses_variant: bool,
    overlap_threshold: float = 0.5,
) -> Dict:
    from pykeen.datasets import Kinships

    ds = Kinships()
    train_tf = ds.training
    val_tf = ds.validation
    test_tf = ds.testing

    train = train_tf.mapped_triples.cpu().numpy().astype(np.int64)
    val = val_tf.mapped_triples.cpu().numpy().astype(np.int64)
    test = test_tf.mapped_triples.cpu().numpy().astype(np.int64)

    meta: Dict = {
        "source": "pykeen",
        "dataset": "kinship",
        "num_entities": int(train_tf.num_entities),
        "num_relations": int(train_tf.num_relations),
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

    id2entity = [train_tf.entity_id_to_label[i] for i in range(train_tf.num_entities)]
    id2relation = [train_tf.relation_id_to_label[i] for i in range(train_tf.num_relations)]

    with open(os.path.join(out_dir_processed, "id2entity.txt"), "w") as f:
        for i, s in enumerate(id2entity):
            f.write(f"{i}\t{s}\n")
    with open(os.path.join(out_dir_processed, "id2relation.txt"), "w") as f:
        for i, s in enumerate(id2relation):
            f.write(f"{i}\t{s}\n")

    save_json(os.path.join(out_dir_processed, "meta.json"), meta)
    return meta
