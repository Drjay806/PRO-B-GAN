from __future__ import annotations

import os
import shutil
from typing import Dict, Any, Optional

from .paths import DatasetPaths, ensure_dirs
from .download_utils import gdown_folder
from .ingest_kgbert import ingest_kgbert_dataset
from .ingest_kinship import ingest_kinship_pykeen
from .ingest_prothgt import ingest_prothgt_split_graphs
from .embed_text import build_entity_semantic_embeddings_from_kgbert_folder
from .pretrain_rgcn import pretrain_rgcn


def _sync_raw(src: str, dst: str) -> None:
    """
    Shallow mirror-copy raw dataset directories.
    Copies only missing files (does not overwrite).
    """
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


def _maybe_copy(src_path: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.exists(dst_path):
        return
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Missing source file to copy: {src_path}")
    shutil.copy2(src_path, dst_path)


def prepare_all_datasets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepares datasets under:
      {base_path}/datasets/<dataset_name>/<variant>/{raw,processed}

    Variants:
      - with_inverses
      - no_inverses

    Key goals:
      - ProtHGT raw graphs can be shared (no duplication)
      - KG-BERT text embeddings are identical across variants -> build once, copy once
      - RGCN refinement may be run per-variant (graph differs)
    """
    base_path = cfg["base_path"]
    inverse_overlap_threshold = float(cfg.get("inverse_overlap_threshold", 0.5))
    out: Dict[str, Any] = {}

    # ----------------------------
    # Text embedding config
    # ----------------------------
    build_text_embeddings = bool(cfg.get("build_text_embeddings", True))
    text_device = cfg.get("text_device", "cuda")
    text_batch_size = int(cfg.get("text_batch_size", 64))
    text_max_length = int(cfg.get("text_max_length", 64))
    prefer_entity2textlong = bool(cfg.get("prefer_entity2textlong", True))
    text_use_cls = bool(cfg.get("text_use_cls", False))

    # Standard name for KG-BERT text embeddings (used consistently)
    kgbert_text_out = str(cfg.get("kgbert_text_output", "ent_bert.pt"))

    # ----------------------------
    # RGCN config
    # ----------------------------
    build_rgcn_embeddings = bool(cfg.get("build_rgcn_embeddings", False))
    rgcn_device = cfg.get("rgcn_device", "cuda")
    rgcn_epochs = int(cfg.get("rgcn_epochs", 30))
    rgcn_lr = float(cfg.get("rgcn_lr", 1e-3))

    rgcn_batch_size = int(cfg.get("rgcn_batch_size", 2048))
    rgcn_num_neighbors = cfg.get("rgcn_num_neighbors", [25, 15])
    rgcn_num_workers = int(cfg.get("rgcn_num_workers", 0))
    rgcn_num_bases = int(cfg.get("rgcn_num_bases", 32))
    rgcn_dropout = float(cfg.get("rgcn_dropout", 0.0))
    rgcn_fp16 = bool(cfg.get("rgcn_fp16", True))
    rgcn_pin_memory = bool(cfg.get("rgcn_pin_memory", True))

    rgcn_out_entity = str(cfg.get("rgcn_out_entity", "ent_semantic_rgcn.pt"))
    rgcn_out_rel = str(cfg.get("rgcn_out_rel", "rel_rgcn.pt"))

    # ============================================================
    # 1) ProtHGT 
    # ============================================================
    enable_prothgt = bool(cfg.get("enable_prothgt", True))

    if enable_prothgt:
        prothgt_raw_shared_dir = cfg.get("prothgt_raw_shared_dir", "")
        prothgt_folder_url = cfg.get("prothgt_gdrive_folder_url", "")
        prothgt_dataset_name = cfg.get("prothgt_dataset_name", "prothgt_prott5")
        prothgt_embed_dim = int(cfg.get("prothgt_embed_dim", 500))

        # Required names (if you enable prothgt)
        prothgt_train_pt = cfg["prothgt_train_pt"]
        prothgt_val_pt = cfg["prothgt_val_pt"]
        prothgt_test_pt = cfg["prothgt_test_pt"]

        prothgt_embedding_key_map = cfg.get("prothgt_embedding_key_map", {})
        prothgt_skip_download = bool(cfg.get("prothgt_skip_download", False))

        # If you provide a shared raw dir AND download is enabled, download ONCE to shared dir.
        if not prothgt_skip_download and prothgt_folder_url:
            download_target = prothgt_raw_shared_dir if prothgt_raw_shared_dir else None
            if download_target is None:
                # Fall back to variant raw dirs (kept for compatibility), but shared is recommended.
                download_target = os.path.join(base_path, "datasets", prothgt_dataset_name, "raw_shared")
                prothgt_raw_shared_dir = download_target

            os.makedirs(download_target, exist_ok=True)
            gdown_folder(prothgt_folder_url, download_target)

        for variant in ["with_inverses", "no_inverses"]:
            dp = DatasetPaths(base_path, prothgt_dataset_name, variant)
            ensure_dirs(dp)

            # IMPORTANT: pull from shared raw root if provided (no duplication)
            raw_root = prothgt_raw_shared_dir if prothgt_raw_shared_dir else dp.raw_dir

            train_pt = _find_file_recursive(raw_root, prothgt_train_pt)
            val_pt = _find_file_recursive(raw_root, prothgt_val_pt)
            test_pt = _find_file_recursive(raw_root, prothgt_test_pt)

            meta = ingest_prothgt_split_graphs(
                train_pt=train_pt,
                val_pt=val_pt,
                test_pt=test_pt,
                out_dir_processed=dp.processed_dir,
                embed_dim=prothgt_embed_dim,
                embedding_key_map=prothgt_embedding_key_map,
                remove_inverses_variant=(variant == "no_inverses"),
                overlap_threshold=inverse_overlap_threshold,
            )

            # RGCN on top of ProtHGT semantic init
            if build_rgcn_embeddings:
                pretrain_rgcn(
                    processed_dir=dp.processed_dir,
                    embed_dim=prothgt_embed_dim,
                    device=rgcn_device,
                    epochs=rgcn_epochs,
                    lr=rgcn_lr,
                    semantic_filename="ent_semantic.pt",
                    output_entity_filename=rgcn_out_entity,
                    output_relation_filename=rgcn_out_rel,
                    allow_random_semantic_init=False,
                    batch_size=int(cfg.get("prothgt_rgcn_batch_size", rgcn_batch_size)),
                    num_neighbors=cfg.get("prothgt_rgcn_num_neighbors", rgcn_num_neighbors),
                    num_workers=int(cfg.get("prothgt_rgcn_num_workers", rgcn_num_workers)),
                    num_bases=int(cfg.get("prothgt_rgcn_num_bases", rgcn_num_bases)),
                    dropout=float(cfg.get("prothgt_rgcn_dropout", rgcn_dropout)),
                    use_fp16=bool(cfg.get("prothgt_rgcn_fp16", rgcn_fp16)),
                    pin_memory=bool(cfg.get("prothgt_rgcn_pin_memory", rgcn_pin_memory)),
                )

            meta["variant"] = variant
            out[f"{prothgt_dataset_name}:{variant}"] = meta

    # ============================================================
    # KG-BERT datasets (UMLS + YAGO3-10) 
    # ============================================================
    enable_kgbert = bool(cfg.get("enable_kgbert", True))

    if enable_kgbert:
        kgbert_data_dir = cfg["kgbert_data_dir"]
        umls_src = os.path.join(kgbert_data_dir, "umls")

        yago_src: Optional[str] = None
        for cand in ["YAGO3-10", "yago3-10"]:
            p = os.path.join(kgbert_data_dir, cand)
            if os.path.exists(p):
                yago_src = p
                break
        if yago_src is None:
            raise FileNotFoundError("Could not find YAGO3-10 in kgbert_data_dir")

        umls_text_model = cfg.get("umls_text_model", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
        yago_text_model = cfg.get("yago3-10_text_model", "sentence-transformers/all-mpnet-base-v2")

        for name, src in [("umls", umls_src), ("yago3-10", yago_src)]:
            # Base variant folder used as source when copying text embeddings to no_inverses
            base_dp = DatasetPaths(base_path, name, "with_inverses")

            for variant in ["with_inverses", "no_inverses"]:
                dp = DatasetPaths(base_path, name, variant)
                ensure_dirs(dp)

                # This is fine to do for both variants; it only copies missing files.
                _sync_raw(src, dp.raw_dir)

                meta = ingest_kgbert_dataset(
                    src_dir=dp.raw_dir,
                    out_dir_processed=dp.processed_dir,
                    remove_inverses_variant=(variant == "no_inverses"),
                    overlap_threshold=inverse_overlap_threshold,
                )

                # Text embeddings are identical across variants (entities don't change),
                # so build once in with_inverses then copy to no_inverses.
                if build_text_embeddings:
                    model_name = umls_text_model if name == "umls" else yago_text_model

                    if variant == "with_inverses":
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
                            output_filename=kgbert_text_out,
                        )
                    else:
                        _maybe_copy(
                            os.path.join(base_dp.processed_dir, kgbert_text_out),
                            os.path.join(dp.processed_dir, kgbert_text_out),
                        )

                # RGCN refinement runs per variant by default (graph differs).
                if build_rgcn_embeddings:
                    pretrain_rgcn(
                        processed_dir=dp.processed_dir,
                        embed_dim=int(cfg.get("embed_dim", 500)),
                        device=rgcn_device,
                        epochs=rgcn_epochs,
                        lr=rgcn_lr,
                        semantic_filename=kgbert_text_out,
                        output_entity_filename=rgcn_out_entity,
                        output_relation_filename=rgcn_out_rel,
                        allow_random_semantic_init=False,
                        batch_size=rgcn_batch_size,
                        num_neighbors=rgcn_num_neighbors,
                        num_workers=rgcn_num_workers,
                        num_bases=rgcn_num_bases,
                        dropout=rgcn_dropout,
                        use_fp16=rgcn_fp16,
                        pin_memory=rgcn_pin_memory,
                    )

                meta["variant"] = variant
                out[f"{name}:{variant}"] = meta

    # ============================================================
    # Kinship
    # ============================================================
    enable_kinship = bool(cfg.get("enable_kinship", True))

    if enable_kinship:
        kinship_build_structural_init = bool(cfg.get("kinship_build_structural_init", True))
        kinship_rgcn_epochs = int(cfg.get("kinship_rgcn_epochs", rgcn_epochs))
        kinship_rgcn_lr = float(cfg.get("kinship_rgcn_lr", rgcn_lr))

        for variant in ["with_inverses", "no_inverses"]:
            dp = DatasetPaths(base_path, "kinship", variant)
            ensure_dirs(dp)

            meta = ingest_kinship_pykeen(
                out_dir_processed=dp.processed_dir,
                remove_inverses_variant=(variant == "no_inverses"),
                overlap_threshold=inverse_overlap_threshold,
            )

            if build_rgcn_embeddings and kinship_build_structural_init:
                pretrain_rgcn(
                    processed_dir=dp.processed_dir,
                    embed_dim=int(cfg.get("embed_dim", 500)),
                    device=rgcn_device,
                    epochs=kinship_rgcn_epochs,
                    lr=kinship_rgcn_lr,
                    semantic_filename="ent_semantic.pt",
                    output_entity_filename=rgcn_out_entity,
                    output_relation_filename=rgcn_out_rel,
                    allow_random_semantic_init=True,
                    batch_size=int(cfg.get("kinship_rgcn_batch_size", rgcn_batch_size)),
                    num_neighbors=cfg.get("kinship_rgcn_num_neighbors", rgcn_num_neighbors),
                    num_workers=int(cfg.get("kinship_rgcn_num_workers", rgcn_num_workers)),
                    num_bases=int(cfg.get("kinship_rgcn_num_bases", rgcn_num_bases)),
                    dropout=float(cfg.get("kinship_rgcn_dropout", rgcn_dropout)),
                    use_fp16=bool(cfg.get("kinship_rgcn_fp16", rgcn_fp16)),
                    pin_memory=bool(cfg.get("kinship_rgcn_pin_memory", rgcn_pin_memory)),
                )

            meta["variant"] = variant
            out[f"kinship:{variant}"] = meta

    return out
