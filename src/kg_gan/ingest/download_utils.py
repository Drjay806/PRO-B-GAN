from __future__ import annotations
import os
import subprocess

def gdown_folder(folder_url: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    subprocess.check_call(["python", "-m", "gdown", "--folder", folder_url, "-O", out_dir])
