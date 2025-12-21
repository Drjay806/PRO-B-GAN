from __future__ import annotations
import os
import shutil
from typing import Dict, Any

from .paths import DatasetPaths, ensure_dirs
from .download_utils import gdown_folder
from .io_utils import copytree_if_missing
from .ingest_kgbert import ingest_kgbert_dataset
from .ingest_kinship import ingest_kinship_pykeen
from .ingest_prothgt import ingest_prothgt_split_graphs

def _sync_raw(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    shutil.copytree(src, dst)

def prepare_all_datasets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    base_path = cfg["base_path"]
    inverse_overlap_threshold = float(cfg.get("inverse_overlap_threshold", 0.5))

    out: Dict[str, Any] = {}

    # ProtHGT
    prothgt_folder_url = cfg["prothgt_gdrive_folder_url"]
    prothgt_dataset_name = cfg.get("prothgt_dataset_name", "prothgt_prott5")
    prothgt_embed_dim = int(cfg.get("prothgt_embed_dim", 500))

    prothgt_train_pt = cfg["prothgt_train_pt"]
    prothgt_val_pt = cfg["prothgt_val_pt"]
    prothgt_test_pt = cfg["prothgt_test_pt"]

    embedding_key_map = cfg.get("prothgt_embedding_key_map", {})

    for variant in ["with_inverses", "no_inverses"]:
        dp = DatasetPaths(base_path, prothgt_dataset_name, variant)
        ensure_dirs(dp)
        gdown_folder(prothgt_folder_url, dp.raw_dir)

        meta = ingest_prothgt_split_graphs(
            train_pt=os.path.join(dp.raw_dir, prothgt_train_pt),
            val_pt=os.path.join(dp.raw_dir, prothgt_val_pt),
            test_pt=os.path.join(dp.raw_dir, prothgt_test_pt),
            out_dir_processed=dp.processed_dir,
            embed_dim=prothgt_embed_dim,
            embedding_key_map=embedding_key_map,
        )
        meta["variant"] = variant
        out[f"{prothgt_dataset_name}:{variant}"] = meta

    # KG-BERT UMLS and YAGO3-10
    kgbert_data_dir = cfg["kgbert_data_dir"]
    umls_src = os.path.join(kgbert_data_dir, "umls")

    yago_src = None
    for cand in ["YAGO3-10", "yago3-10"]:
        p = os.path.join(kgbert_data_dir, cand)
        if os.path.exists(p):
            yago_src = p
            break
    if yago_src is None:
        raise FileNotFoundError("Could not find YAGO3-10 in kgbert_data_dir")

    for name, src in [("umls", umls_src), ("yago3-10", yago_src)]:
        for variant in ["with_inverses", "no_inverses"]:
            dp = DatasetPaths(base_path, name, variant)
            ensure_dirs(dp)
            _sync_raw(src, dp.raw_dir)

            meta = ingest_kgbert_dataset(
                src_dir=dp.raw_dir,
                out_dir_processed=dp.processed_dir,
                remove_inverses_variant=(variant == "no_inverses"),
                overlap_threshold=inverse_overlap_threshold,
            )
            meta["variant"] = variant
            out[f"{name}:{variant}"] = meta

    # Kinship
    for variant in ["with_inverses", "no_inverses"]:
        dp = DatasetPaths(base_path, "kinship", variant)
        ensure_dirs(dp)
        meta = ingest_kinship_pykeen(
            out_dir_processed=dp.processed_dir,
            remove_inverses_variant=(variant == "no_inverses"),
            overlap_threshold=inverse_overlap_threshold,
        )
        meta["variant"] = variant
        out[f"kinship:{variant}"] = meta

    return out
