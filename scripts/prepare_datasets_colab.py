from __future__ import annotations
import json
from kg_gan.ingest import prepare_all_datasets

cfg = {
    "base_path": "/content/drive/MyDrive/1282025 pro b gan",

    "prothgt_gdrive_folder_url": "PASTE_YOUR_GDRIVE_FOLDER_URL_HERE",
    "prothgt_dataset_name": "prothgt_prott5",
    "prothgt_embed_dim": 500,
    "prothgt_train_pt": "prothgt-prott5-train-graph.pt",
    "prothgt_val_pt": "prothgt-prott5-val-graph.pt",
    "prothgt_test_pt": "prothgt-prott5-test-graph.pt",
    "prothgt_embedding_key_map": {},

    "kgbert_data_dir": "/content/kg-bert/data",

    "inverse_overlap_threshold": 0.5,

    "build_text_embeddings": True,
    "text_device": "cuda",
    "text_batch_size": 64,
    "text_max_length": 64,
    "prefer_entity2textlong": True,
    "text_use_cls": False,

    "umls_text_model": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    "yago3-10_text_model": "sentence-transformers/all-mpnet-base-v2",
}

out = prepare_all_datasets(cfg)
print(json.dumps(out, indent=2))
