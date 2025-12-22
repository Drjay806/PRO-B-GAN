from __future__ import annotations

import os
import shutil
from typing import Dict, Any

from .paths import DatasetPaths, ensure_dirs
from .download_utils import gdown_folder
from .ingest_kgbert import ingest_kgbert_dataset
from .ingest_kinship import ingest_kinship_pykeen
from .ingest_prothgt import ingest_prothgt_split_graphs
from .embed_text import build_entity_semantic_embeddings_from_kgbert_folder
from .pretrain_rgcn import pretrain_rgcn

def _sync_raw(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        out_dir = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(out_dir, exist_ok=True)

        for d in dirnames:
            os.makedirs(os.path.join(out_dir, d), exist_ok=True)

        for fn in filenames:
            s = os.path.join(dirpath, fn)
            t = os.path.join(out_dir, fn)
            if not os.path.exists(t):
                shutil.copy2(s, t)


def _find_file_recursive(root: str, filename: str) -> str:
    for dirpath, _, filenames in os.walk(root):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    raise FileNotFoundError(f"Could not find {filename} under {root}")

def prepare_all_datasets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    base_path = cfg["base_path"]
    inverse_overlap_threshold = float(cfg.get("inverse_overlap_threshold", 0.5))

    out: Dict[str, Any] = {}

    # ----------------------------
    # 1) ProtHGT (from Drive folder)
    # ----------------------------
    prothgt_folder_url = cfg.get("prothgt_gdrive_folder_url", "")
    prothgt_dataset_name = cfg.get("prothgt_dataset_name", "prothgt_prott5")
    prothgt_embed_dim = int(cfg.get("prothgt_embed_dim", 500))

    prothgt_train_pt = cfg["prothgt_train_pt"]
    prothgt_val_pt = cfg["prothgt_val_pt"]
    prothgt_test_pt = cfg["prothgt_test_pt"]

    # This map is optional. If empty, ingestion tries common keys like "x".
    # Example:
    # {"protein": ["x"], "drug": ["x"], "disease": ["x"]}
    prothgt_embedding_key_map = cfg.get("prothgt_embedding_key_map", {})

    prothgt_skip_download = bool(cfg.get("prothgt_skip_download", False))

    for variant in ["with_inverses"]:
        dp = DatasetPaths(base_path, prothgt_dataset_name, variant)
        ensure_dirs(dp)

        if not prothgt_skip_download:
            gdown_folder(prothgt_folder_url, dp.raw_dir)

        train_pt = _find_file_recursive(dp.raw_dir, prothgt_train_pt)
        val_pt = _find_file_recursive(dp.raw_dir, prothgt_val_pt)
        test_pt = _find_file_recursive(dp.raw_dir, prothgt_test_pt)

        meta = ingest_prothgt_split_graphs(
            train_pt=train_pt,
            val_pt=val_pt,
            test_pt=test_pt,
            out_dir_processed=dp.processed_dir,
            embed_dim=prothgt_embed_dim,
            embedding_key_map=prothgt_embedding_key_map,
        )

        meta["variant"] = variant
        out[f"{prothgt_dataset_name}:{variant}"] = meta

    # ----------------------------
    # 2) KG-BERT datasets (UMLS + YAGO3-10)
    # ----------------------------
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

    # Text embedding knobs (shared defaults)
    build_text_embeddings = bool(cfg.get("build_text_embeddings", True))
    text_device = cfg.get("text_device", "cuda")
    text_batch_size = int(cfg.get("text_batch_size", 64))
    text_max_length = int(cfg.get("text_max_length", 64))
    prefer_entity2textlong = bool(cfg.get("prefer_entity2textlong", True))
    text_use_cls = bool(cfg.get("text_use_cls", False))

    # Dataset-specific models (you set these in scripts/prepare_datasets_colab.py)
    umls_text_model = cfg.get("umls_text_model", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    yago_text_model = cfg.get("yago3-10_text_model", "sentence-transformers/all-mpnet-base-v2")

    for name, src in [("umls", umls_src), ("yago3-10", yago_src)]:
        for variant in ["with_inverses", "no_inverses"]:
            dp = DatasetPaths(base_path, name, variant)
            ensure_dirs(dp)

            # Copy the original KG-BERT folder into raw/
            _sync_raw(src, dp.raw_dir)

            # Convert triples -> processed train/val/test and mappings
            meta = ingest_kgbert_dataset(
                src_dir=dp.raw_dir,
                out_dir_processed=dp.processed_dir,
                remove_inverses_variant=(variant == "no_inverses"),
                overlap_threshold=inverse_overlap_threshold,
            )

            # Build semantic embeddings from entity2text*.txt
            if build_text_embeddings:
                model_name = umls_text_model if name == "umls" else yago_text_model

                build_entity_semantic_embeddings_from_kgbert_folder(
                    raw_dir=dp.raw_dir,
                    processed_dir=dp.processed_dir,
                    id2entity_path=os.path.join(dp.processed_dir, "id2entity.txt"),
                    model_name=model_name,
                    batch_size=text_batch_size,
                    max_length=text_max_length,
                    device=text_device,
                    prefer_long=prefer_entity2textlong,
                    use_cls=text_use_cls,
                    output_filename="ent_semantic.pt",
                )

            meta["variant"] = variant
            out[f"{name}:{variant}"] = meta

    # ----------------------------
    # 3) Kinship (via PyKEEN)
    # ----------------------------
    for variant in ["with_inverses"]:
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
