import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import DATASET_DIR

videos = list(DATASET_DIR.glob("*.mp4"))

print(f"Dataset encontrado: {DATASET_DIR.exists()}")
print(f"Quantidade de vídeos: {len(videos)}")

if videos:
    print("Primeiro vídeo:", videos[0].name)