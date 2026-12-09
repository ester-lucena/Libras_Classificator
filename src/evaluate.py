import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report

from predict_csv import (
    model,
    class_names,
    mean,
    std,
    device,
    load_landmarks,
    resample_sequence,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "results" / "libras_dataset.npz"

data = np.load(DATA_PATH)

filenames = data["filenames_test"]
y_test = data["y_test"]

results = []

for filename, true_label in zip(filenames, y_test):

    csv_path = PROJECT_DIR / "features" / filename

    if not csv_path.exists():
        print(f"CSV não encontrado: {csv_path}")
        continue

    sequence = load_landmarks(csv_path)
    sequence = resample_sequence(sequence)

    sequence = (sequence - mean.reshape(1, -1)) / std.reshape(1, -1)
    sequence = np.nan_to_num(sequence)

    tensor = torch.tensor(
        sequence,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        prediction = torch.argmax(output, dim=1).item()

    results.append({
        "arquivo": filename,
        "classe_real": class_names[int(true_label)],
        "classe_prevista": class_names[prediction],
        "acertou": int(prediction == true_label),
    })

df = pd.DataFrame(results)

accuracy = accuracy_score(
    [item["classe_real"] for item in results],
    [item["classe_prevista"] for item in results],
)

print("\n===================================")
print("AVALIAÇÃO DOS VÍDEOS DE TESTE")
print("===================================")

print(f"Vídeos avaliados: {len(df)}")
print(f"Acurácia: {accuracy * 100:.2f}%")

print("\nPrimeiros resultados:")
print(df.head(20).to_string(index=False))

print("\nRelatório:")
print(classification_report(
    df["classe_real"],
    df["classe_prevista"],
    labels=class_names,
    zero_division=0,
))

output_path = PROJECT_DIR / "results" / "lstm_test_predictions.csv"
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"\nResultados salvos em: {output_path}")