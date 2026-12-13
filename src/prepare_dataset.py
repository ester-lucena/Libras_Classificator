import re
import json
import numpy as np
import pandas as pd

from pathlib import Path

# Configuracoes
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "processed_data.pkl"

RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RESULTS_DIR / "libras_dataset.npz"

METADATA_FILE = RESULTS_DIR / "metadata.json"

SEQUENCE_LENGTH = 60

FEATURES_PER_FRAME = 225

# Identificar sinalizador
def identificar_sinalizador(filename):

    match = re.search(r"Sinalizador(\d+)", filename)

    if match:
        return match.group(1)

    raise ValueError(f"Nao foi possivel identificar o sinalizador: {filename}")

# Ajustar sequencia para 60 frames
def ajustar_sequencia(landmarks):

    sequence = np.asarray(landmarks, dtype=np.float32)

    if sequence.ndim != 2:
        raise ValueError(f"Formato de landmarks invalido: {sequence.shape}")

    if sequence.shape[0] == 0:
        raise ValueError("Sequencia sem frames.")

    if sequence.shape[1] != FEATURES_PER_FRAME:
        raise ValueError(f"Esperado {FEATURES_PER_FRAME} valores por frame, "
            f"recebido {sequence.shape[1]}"
        )

    # Selecionando os 60 frames distribuidos pelo video

    # Repete frames quando o video possui menos de 60
    indices = np.linspace(0, len(sequence) - 1, SEQUENCE_LENGTH).astype(int)

    sequence = sequence[indices]

    return sequence

# Preparar dataset
def preparar_dataset():
    print("Carregando processed_data.pkl...")

    data = pd.read_pickle(INPUT_FILE)

    print("Videos encontrados:", len(data))

    # Identificar sinalizadores
    data["signer"] = data["filename"].apply(identificar_sinalizador)

    # Identificar classes e atribuir indices
    classes = sorted(data["class"].dropna().unique())

    class_to_idx = {classe: index
        for index, classe in enumerate(classes)
    }

    data["label"] = data["class"].map(class_to_idx)

    print("\nClasses:", classes)

    print("Quantidade de classes:", len(classes))

    # Converter landmarks em sequencias
    X = []
    y = []
    signers = []
    filenames = []

    print("\nPreparando sequencias...")

    for index, row in data.iterrows():
        landmarks = row["landmarks"]

        if not isinstance(landmarks, list) or len(landmarks) == 0:
            raise ValueError(f"Landmarks ausentes: {row['filename']}")

        sequence = ajustar_sequencia(landmarks)

        X.append(sequence)
        y.append(int(row["label"]))

        signers.append(row["signer"])
        filenames.append(row["filename"])

        if (index + 1) % 100 == 0:
            print(f"Processados: {index + 1}/{len(data)}")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    signers = np.asarray(signers)
    filenames = np.asarray(filenames)

    print("\nShape geral:")
    print("X:", X.shape)
    print("y:", y.shape)

    # Dividir dataset por sinalizador
    train_signers = ["01", "02", "05", "06", "08", "10"]
    val_signers = ["11"]
    test_signers = ["12"]

    train_mask = np.isin(signers, train_signers)
    val_mask = np.isin(signers, val_signers)
    test_mask = np.isin(signers, test_signers)

    X_train = X[train_mask]
    y_train = y[train_mask]

    signers_train = signers[train_mask]
    filenames_train = filenames[train_mask]

    X_val = X[val_mask]
    y_val = y[val_mask]

    signers_val = signers[val_mask]
    filenames_val = filenames[val_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    signers_test = signers[test_mask]
    filenames_test = filenames[test_mask]

    # Verificar divisao e evitar vazamento de dados
    if len(X_train) + len(X_val) + len(X_test) != len(X):
        raise ValueError("Existem videos sem divisao de sinalizador.")

    if set(signers_train) & set(signers_val):
        raise ValueError("Vazamento entre treino e validacao!")

    if set(signers_train) & set(signers_test):
        raise ValueError("Vazamento entre treino e teste!")

    if set(signers_val) & set(signers_test):
        raise ValueError("Vazamento entre validacao e teste!")

    # Mostrar resultados da divisao
    print("\n-----------------------------------")
    print("RESULTADO DA PREPARACAO")
    print("-----------------------------------")

    print("\nTreinamento:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("Sinalizadores:", np.unique(signers_train))

    print("\nValidacao:")
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)
    print("Sinalizadores:", np.unique(signers_val))

    print("\nTeste:")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)
    print("Sinalizadores:", np.unique(signers_test))

    # Salvar dataset preparado
    np.savez_compressed(OUTPUT_FILE,
        X_train=X_train,
        y_train=y_train,
        signers_train=signers_train,
        filenames_train=filenames_train,

        X_val=X_val,
        y_val=y_val,
        signers_val=signers_val,
        filenames_val=filenames_val,

        X_test=X_test,
        y_test=y_test,
        signers_test=signers_test,
        filenames_test=filenames_test
    )

    # Salvar metadados do dataset
    metadata = {"classes": classes,

        "class_to_idx": class_to_idx,

        "num_classes": len(classes),

        "sequence_length": SEQUENCE_LENGTH,

        "features_per_frame": FEATURES_PER_FRAME,

        "train_signers": train_signers,

        "val_signers": val_signers,

        "test_signers": test_signers,

        "total_videos": len(X),

        "train_videos": len(X_train),

        "val_videos": len(X_val),

        "test_videos": len(X_test)
    }

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    print("\nArquivos salvos com sucesso!")

    print(OUTPUT_FILE)
    print(METADATA_FILE)

# Executar preparacao do dataset
if __name__ == "__main__":
    preparar_dataset()