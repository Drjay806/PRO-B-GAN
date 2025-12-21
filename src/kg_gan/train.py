from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional

from .config import build_config
from .data import load_meta, load_triples
from .trainer import KGGANTrainer


def run(config_overrides: Optional[Dict[str, Any]] = None) -> str:
    cfg = build_config(config_overrides)

    train_path = os.path.join(cfg.data_dir, cfg.train_file)
    val_path = os.path.join(cfg.data_dir, cfg.val_file)
    test_path = os.path.join(cfg.data_dir, cfg.test_file)
    meta_path = os.path.join(cfg.data_dir, cfg.meta_file) if cfg.meta_file else ""

    train_tr = load_triples(train_path)
    val_tr = load_triples(val_path)
    test_tr = load_triples(test_path)
    meta = load_meta(meta_path) if meta_path else {}

    trainer = KGGANTrainer(cfg, train_tr, val_tr, test_tr, meta)
    trainer.train()
    return cfg.output_dir


def _load_overrides_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser("kg_gan.train")
    p.add_argument("--config", type=str, default="")

    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--train-file", type=str, default="")
    p.add_argument("--val-file", type=str, default="")
    p.add_argument("--test-file", type=str, default="")
    p.add_argument("--meta-file", type=str, default="")

    p.add_argument("--base-path", type=str, default="")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--output-dir", type=str, default="")

    p.add_argument("--embed-dim", type=int, default=0)
    p.add_argument("--noise-dim", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0)

    p.add_argument("--pretrain-epochs", type=int, default=-1)
    p.add_argument("--adversarial-epochs", type=int, default=-1)

    p.add_argument("--resume-path", type=str, default="")
    p.add_argument("--device", type=str, default="")

    args = p.parse_args(argv)

    overrides: Dict[str, Any] = {}
    if args.config:
        overrides.update(_load_overrides_json(args.config))

    if args.data_dir:
        overrides["data_dir"] = args.data_dir
    if args.train_file:
        overrides["train_file"] = args.train_file
    if args.val_file:
        overrides["val_file"] = args.val_file
    if args.test_file:
        overrides["test_file"] = args.test_file
    if args.meta_file:
        overrides["meta_file"] = args.meta_file

    if args.base_path:
        overrides["base_path"] = args.base_path
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.output_dir:
        overrides["output_dir"] = args.output_dir

    if args.embed_dim > 0:
        overrides["embed_dim"] = args.embed_dim
    if args.noise_dim > 0:
        overrides["noise_dim"] = args.noise_dim
    if args.batch_size > 0:
        overrides["batch_size"] = args.batch_size

    if args.pretrain_epochs >= 0:
        overrides["pretrain_epochs"] = args.pretrain_epochs
    if args.adversarial_epochs >= 0:
        overrides["adversarial_epochs"] = args.adversarial_epochs

    if args.resume_path:
        overrides["resume_path"] = args.resume_path
    if args.device:
        overrides["device"] = args.device

    out_dir = run(overrides)
    print(f"Done. Outputs at: {out_dir}")


if __name__ == "__main__":
    main()
