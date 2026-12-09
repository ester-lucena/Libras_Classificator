import re
import json
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter

# Caminhos
PROJECT_DIR = Path(__file__).resolve().parent.parent
FEATURES_DIR = PROJECT_DIR / "features"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Configurações
NUM_FRAMES = 60
NUM_FEATURES = 126

# Separação por sinalizador
TRAIN_SIGNERS = ["01", "02", "05", "06", "08", "10"]
VAL_SIGNERS = ["11"]
TEST_SIGNERS = ["12"]


def identificar_video(nome):

    resultado = re.match(
        r"^\d+(.+?)Sinalizador(\d+)-(\d+)\.csv$",
        nome
    )

    if not resultado:
        raise ValueError(f"Nome de arquivo inválido: {nome}")

    classe = resultado.group(1)
    sinalizador = resultado.group(2)

    return classe, sinalizador


def ajustar_sequencia(dados, num_frames=NUM_FRAMES):

    quantidade_frames = len(dados)

    if quantidade_frames == 0:
        raise ValueError("Vídeo sem frames.")

    # Índices distribuídos ao longo do vídeo
    indices = np.linspace(
        0,
        quantidade_frames - 1,
        num_frames
    )

    # Interpolação temporal
    sequencia = np.zeros(
        (num_frames, dados.shape[1]),
        dtype=np.float32
    )

    for coluna in range(dados.shape[1]):
        sequencia[:, coluna] = np.interp(
            indices,
            np.arange(quantidade_frames),
            dados[:, coluna]
        )

    return sequencia


def carregar_videos():

    X = []
    classes = []
    sinalizadores = []
    nomes_arquivos = []

    arquivos = sorted(FEATURES_DIR.glob("*.csv"))

    if not arquivos:
        raise FileNotFoundError(
            "Nenhum CSV encontrado na pasta features."
        )

    print(f"Encontrados {len(arquivos)} arquivos CSV.")

    for i, arquivo in enumerate(arquivos, start=1):

        classe, sinalizador = identificar_video(arquivo.name)

        df = pd.read_csv(arquivo)

        # Remove a coluna frame e mantém somente as coordenadas
        dados = df.iloc[:, 1:].to_numpy(dtype=np.float32)

        if dados.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"{arquivo.name}: esperado {NUM_FEATURES} "
                f"features, encontrado {dados.shape[1]}."
            )

        if not np.isfinite(dados).all():
            raise ValueError(
                f"Valores inválidos encontrados em {arquivo.name}"
            )

        # Ajusta todos os vídeos para 60 frames
        sequencia = ajustar_sequencia(dados)

        X.append(sequencia)
        classes.append(classe)
        sinalizadores.append(sinalizador)
        nomes_arquivos.append(arquivo.name)

        if i % 100 == 0:
            print(f"Vídeos carregados: {i}/{len(arquivos)}")

    return (
        np.array(X, dtype=np.float32),
        np.array(classes),
        np.array(sinalizadores),
        np.array(nomes_arquivos)
    )


def separar_dados(X, y, signers, filenames, class_names):

    conjuntos = {
        "train": TRAIN_SIGNERS,
        "val": VAL_SIGNERS,
        "test": TEST_SIGNERS
    }

    dados_separados = {}

    for nome, lista_sinalizadores in conjuntos.items():

        indices = np.where(
            np.isin(signers, lista_sinalizadores)
        )[0]

        dados_separados[f"X_{nome}"] = X[indices]
        dados_separados[f"y_{nome}"] = y[indices]
        dados_separados[f"signers_{nome}"] = signers[indices]
        dados_separados[f"filenames_{nome}"] = filenames[indices]

        print(f"\n{nome.upper()}:")
        print(f"Vídeos: {len(indices)}")
        print(f"Sinalizadores: {lista_sinalizadores}")

        classes_presentes = set(y[indices])

        classes_esperadas = set(range(len(class_names)))

        if classes_presentes != classes_esperadas:
            raise ValueError(
                f"O conjunto {nome} não possui todas as classes."
            )

    return dados_separados


def main():

    print("=== PREPARAÇÃO DO DATASET ===")

    X, classes, signers, filenames = carregar_videos()

    # Cria um número para cada classe
    class_names = sorted(set(classes))

    class_to_index = {
        nome: indice
        for indice, nome in enumerate(class_names)
    }

    y = np.array(
        [class_to_index[classe] for classe in classes],
        dtype=np.int64
    )

    print("\n=== DIMENSÕES DOS DADOS ===")
    print("X:", X.shape)
    print("y:", y.shape)
    print("Classes:", len(class_names))

    # Separa treinamento, validação e teste
    dados = separar_dados(
        X,
        y,
        signers,
        filenames,
        class_names
    )

    # Salva os conjuntos
    output_path = RESULTS_DIR / "libras_dataset.npz"

    np.savez_compressed(
        output_path,
        **dados
    )

    # Salva informações das classes
    metadata = {
        "num_classes": len(class_names),
        "class_names": class_names,
        "num_frames": NUM_FRAMES,
        "num_features": NUM_FEATURES,
        "train_signers": TRAIN_SIGNERS,
        "val_signers": VAL_SIGNERS,
        "test_signers": TEST_SIGNERS
    }

    metadata_path = RESULTS_DIR / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as arquivo:
        json.dump(
            metadata,
            arquivo,
            ensure_ascii=False,
            indent=4
        )

    print("\n=== DISTRIBUIÇÃO DAS CLASSES ===")

    for classe, quantidade in sorted(
        Counter(classes).items()
    ):
        print(f"{classe}: {quantidade} vídeos")

    print("\n=== CONCLUÍDO ===")
    print(f"Dataset salvo em: {output_path}")
    print(f"Metadados salvos em: {metadata_path}")


if __name__ == "__main__":
    main()