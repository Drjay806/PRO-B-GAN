from __future__ import annotations

__all__ = ["run", "prepare_all_datasets"]

def run(*args, **kwargs):
    # Lazy import so package import doesn't fail during ingestion.
    from .train import run as _run
    return _run(*args, **kwargs)

def prepare_all_datasets(*args, **kwargs):
    from .ingest import prepare_all_datasets as _prep
    return _prep(*args, **kwargs)
