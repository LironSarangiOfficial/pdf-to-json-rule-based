from huggingface_hub import snapshot_download

# Surya v2 model repos used by the installed package.
repos = [
    ("datalab-to/surya-ocr-2", "./surya_models/ocr"),
    ("datalab-to/surya_layout2", "./surya_models/layout"),
]

for repo_id, local_dir in repos:
    snapshot_download(repo_id, local_dir=local_dir)
