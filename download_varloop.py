import os
os.environ["HF_HOME"] = "/homes/48/be/hf"
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="thinkingmachines/TML-d24-varloop-research",
    ignore_patterns=["mtp.safetensors"],
)
print("Downloaded varloop to:", path)
