import os
os.environ["HF_HOME"] = "/homes/48/be/hf"
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="thinkingmachines/Inkling-2-Mini",
    ignore_patterns=["mtp.safetensors"],
)
print("Downloaded to:", path)
