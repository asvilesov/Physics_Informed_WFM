from huggingface_hub import snapshot_download

dataset_path = '/root/data'   # The local directory to save downloaded dataset
folder_to_download = "training_data"
# snapshot_download("nyu-visionx/pisa-experiments", local_dir=dataset_path, repo_type='dataset', allow_patterns=[f"{folder_to_download}/*"])
folder_to_download = "pisabench"
snapshot_download("nyu-visionx/pisa-experiments", local_dir=dataset_path, repo_type='dataset', allow_patterns=[f"{folder_to_download}/*"])
