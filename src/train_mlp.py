import numpy as np
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT / "results" / "libras_dataset_v1.npz"
METADATA_PATH = ROOT / "results" / "metadata.json"

# Divisao dos landmarks por partes do corpo
# Pose: 33 pontos com 3 coordenadas cada
# Mao esquerda: 21 pontos com 3 coordenadas cada
# Mao direita: 21 pontos com 3 coordenadas cada

GROUPS = {"Pose": (0, 99),
    "Mao_esquerda": (99, 162),
    "Mao_direita": (162, 225)
}

PROBLEM_CLASSES = ["amarelo", "banheiro", "cinco", "maca", "medo", "esquina"]

GOOD_CLASSES = ["acontecer", "america", "barulho", "conhecer", 
                "espelho", "ruim", "sapo", "vontade"]

# Analisar a deteccao e o movimento dos landmarks de um video
def analyze_video(sequence):
    result = {}

    for group_name, (start, end) in GROUPS.items():
        data = sequence[:, start:end]

        # Identificar frames com landmarks detectados
        detected_frames = np.any(data != 0, axis=1)

        # Calcular a porcentagem de frames sem deteccao
        result[f"{group_name}_ausencia_%"] = (100 * (1 - detected_frames.mean()))

        # Calcular a porcentagem de coordenadas zeradas
        result[f"{group_name}_zeros_%"] = (100 * np.mean(data == 0))

        # Calcular o movimento medio entre frames
        movement = np.diff(data, axis=0)
        result[f"{group_name}_movimento"] = (float(np.mean(np.abs(movement))))

    # Identificar frames sem nenhuma mao detectada
    hands = sequence[:, 99:225]
    hands_detected = np.any(hands != 0, axis=1)

    result["Frames_sem_maos_%"] = (100 * (1 - hands_detected.mean()))

    # Identificar frames sem nenhum landmark detectado
    result["Frames_todos_zerados_%"] = (100 * (1 - np.any(sequence != 0, axis=1).mean()))

    return result

# Executar a analise dos videos de teste
def main():
    data = np.load(DATASET_PATH)

    X = data["X_test"]
    y = data["y_test"]
    filenames = data["filenames_test"]

    # Carregar informacoes das classes
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    classes = metadata["classes"]

    print("-" * 70)
    print("INVESTIGAÇÃO DOS LANDMARKS - MLP V1")
    print("-" * 70)

    print(f"\nFormato de X_test: {X.shape}")
    print(f"Quantidade de vídeos: {len(X)}")

    results = []

    # Analisar cada video do conjunto de teste
    for i, sequence in enumerate(X):
        class_name = classes[int(y[i])].lower()
        filename = str(filenames[i])

        metrics = analyze_video(sequence)

        results.append({
            "classe": class_name,
            "arquivo": filename,
            **metrics
        })

    # Mostrar resultados individuais das classes problematicas
    print("\n" + "=" * 90)
    print("VÍDEOS DAS CLASSES COM PIOR DESEMPENHO")
    print("=" * 90)

    for class_name in PROBLEM_CLASSES:
        print(f"\n--- {class_name.upper()} ---")

        class_videos = [r for r in results if r["classe"] == class_name]

        # Exibir metricas de cada video da classe
        for r in class_videos:
            print(f"\nArquivo: {r['arquivo']}")
            print(f"Pose ausente: {r['Pose_ausencia_%']:.1f}% | "
                f"Mão esquerda ausente: "
                f"{r['Mao_esquerda_ausencia_%']:.1f}% | "
                f"Mão direita ausente: "
                f"{r['Mao_direita_ausencia_%']:.1f}%"
            )
            print(f"Frames sem mãos: {r['Frames_sem_maos_%']:.1f}% | "
                f"Frames totalmente zerados: "
                f"{r['Frames_todos_zerados_%']:.1f}%"
            )
            print(f"Movimento pose: {r['Pose_movimento']:.5f} | "
                f"Movimento mão esquerda: "
                f"{r['Mao_esquerda_movimento']:.5f} | "
                f"Movimento mão direita: "
                f"{r['Mao_direita_movimento']:.5f}"
            )

    # Comparar as metricas das classes problematicas e das classes boas
    print("\n" + "=" * 90)
    print("COMPARAÇÃO: CLASSES PROBLEMÁTICAS X CLASSES BOAS")
    print("=" * 90)

    metrics_names = [
        "Pose_ausencia_%",
        "Mao_esquerda_ausencia_%",
        "Mao_direita_ausencia_%",
        "Frames_sem_maos_%",
        "Frames_todos_zerados_%",
        "Pose_movimento",
        "Mao_esquerda_movimento",
        "Mao_direita_movimento"
    ]

    # Definir os grupos de classes para comparacao
    groups = {
        "PROBLEMATICAS": PROBLEM_CLASSES,
        "BOAS": GOOD_CLASSES
    }

    # Calcular media e mediana das metricas de cada grupo
    for group_name, selected_classes in groups.items():
        selected = [r for r in results if r["classe"] in selected_classes]

        print(f"\n{group_name} ({len(selected)} vídeos)")

        for metric in metrics_names:
            values = [r[metric] for r in selected]

            print(f"{metric:30} "
                f"Média: {np.mean(values):10.4f} | "
                f"Mediana: {np.median(values):10.4f}"
            )

    # Mostrar os videos com maior ausencia de deteccao das maos
    print("\n" + "=" * 90)
    print("10 VÍDEOS COM MAIS FRAMES SEM MÃOS")
    print("=" * 90)

    # Ordenar os videos pela porcentagem de frames sem maos
    for r in sorted(results, key=lambda x: x["Frames_sem_maos_%"],reverse=True)[:10]:
        print(f"{r['arquivo']:40} "
            f"{r['Frames_sem_maos_%']:6.2f}%"
        )

    print("\nInvestigação concluída.")

# Executar o programa principal
if __name__ == "__main__":
    main()