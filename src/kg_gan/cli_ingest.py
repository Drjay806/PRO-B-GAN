from __future__ import annotations

import argparse
import json
import os

from kg_gan.ingest import prepare_all_datasets


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare datasets (download/copy + process + optional text embeddings).")
    p.add_argument("--config", type=str, required=True, help="Path to a JSON config file.")
    p.add_argument("--print_config", action="store_true", help="Print the loaded config and exit.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config not found: {args.config}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.print_config:
        print(json.dumps(cfg, indent=2))
        return

    out = prepare_all_datasets(cfg)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
