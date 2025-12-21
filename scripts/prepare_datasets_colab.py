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

    # Run inspect once to learn these keys, then set them here
    # Example:
    # "prothgt_embedding_key_map": {
    #   "protein": ["x", "prott5", "embedding"],
    #   "drug": ["x"],
    #   "disease": ["x"],
    # }
    "prothgt_embedding_key_map": {},

    "kgbert_data_dir": "/content/kg-bert/data",

    "inverse_overlap_threshold": 0.5,
}

out = prepare_all_datasets(cfg)
print(json.dumps(out, indent=2))
