import numpy as np
from contextlib import nullcontext
import cv2
import mediapipe as mp
import csv
import sys
import urllib.request

from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import DATASET_DIR, FEATURES_DIR, MODELS_DIR


# Modelo oficial do MediaPipe Hand Landmarker
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)


def baixar_modelo():
    """Baixa o modelo caso ele ainda não exista."""

    MODELS_DIR.mkdir(exist_ok=True)

    if not MODEL_PATH.exists():
        print("Baixando modelo Hand Landmarker...")

        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

        print("Modelo baixado com sucesso!")

    else:
        print("Modelo já existe.")



def extrair_landmarks(video_path, output_path=None):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Erro ao abrir vídeo: {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    print(f"\nProcessando: {video_path.name}")
    print(f"Total de frames: {total_frames}")
    print(f"FPS: {fps:.2f}")

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    num_landmarks = 21 * 3
    rows = []
    frame_idx = 0

    try:

        context = (
            open(output_path, "w", newline="", encoding="utf-8")
            if output_path is not None
            else nullcontext(None)
        )

        with HandLandmarker.create_from_options(options) as landmarker:

            with context as arquivo:

                writer = csv.writer(arquivo) if arquivo else None

                if writer:
                    header = ["frame"]

                    for lado in ["esquerda", "direita"]:
                        for i in range(21):
                            header.extend([
                                f"{lado}_x{i}",
                                f"{lado}_y{i}",
                                f"{lado}_z{i}"
                            ])

                    writer.writerow(header)

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    timestamp_ms = int(
                        frame_idx * 1000 / fps
                    )

                    resultado = landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )

                    esquerda = [0.0] * num_landmarks
                    direita = [0.0] * num_landmarks

                    if resultado.hand_landmarks:

                        for landmarks, handedness in zip(
                            resultado.hand_landmarks,
                            resultado.handedness
                        ):

                            label = handedness[0].category_name

                            pontos = []

                            for landmark in landmarks:
                                pontos.extend([
                                    landmark.x,
                                    landmark.y,
                                    landmark.z
                                ])

                            if label == "Left":
                                esquerda = pontos

                            elif label == "Right":
                                direita = pontos

                    row = [frame_idx] + esquerda + direita

                    rows.append(row)

                    if writer:
                        writer.writerow(row)

                    frame_idx += 1

                    if frame_idx % 100 == 0:
                        print(
                            f"Frames processados: {frame_idx}"
                        )

    finally:
        cap.release()

    print("\nExtração concluída!")
    print(f"Frames extraídos: {frame_idx}")

    if not rows:
        return None

    # Retorna somente as 126 características,
    # descartando o índice do frame.
    return np.array(rows, dtype=np.float32)[:, 1:]


if __name__ == "__main__":

    baixar_modelo()

    videos = sorted(DATASET_DIR.glob("*.mp4"))

    if not videos:
        print("Nenhum vídeo encontrado no dataset.")
        sys.exit(1)

    FEATURES_DIR.mkdir(exist_ok=True)

    for i, video in enumerate(videos, start=1):

        output = FEATURES_DIR / f"{video.stem}.csv"

        if output.exists():
            print(f"[{i}/{len(videos)}] Já processado: {video.name}")
            continue

        print(f"\n[{i}/{len(videos)}] Iniciando extração...")

        extrair_landmarks(video, output)

    print("\nExtração de todo o dataset concluída!")