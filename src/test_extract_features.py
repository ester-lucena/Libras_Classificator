import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request

from pathlib import Path


# Configuração dos modelos
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = PROJECT_DIR / "models"

HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"


HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)


# Baixa os modelos se necessário
def baixar_modelos():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    modelos = [
        (HAND_MODEL_PATH, HAND_MODEL_URL),
        (POSE_MODEL_PATH, POSE_MODEL_URL)
    ]

    for caminho, url in modelos:

        if not caminho.exists():
            print(f"Baixando modelo: {caminho.name}")

            urllib.request.urlretrieve(url, caminho)

            print("Download concluido!")
        else:
            print(f"Modelo ja existe: {caminho.name}")

# Cria o detector de pose
def criar_detector_pose():
    options = mp.tasks.vision.PoseLandmarkerOptions(

        base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),

        running_mode=mp.tasks.vision.RunningMode.VIDEO,

        num_poses=1,

        min_pose_detection_confidence=0.5,

        min_pose_presence_confidence=0.5,

        min_tracking_confidence=0.5
    )

    return mp.tasks.vision.PoseLandmarker.create_from_options(options)

# Cria o detector de mãos
def criar_detector_maos():
    options = mp.tasks.vision.HandLandmarkerOptions(

        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),

        running_mode=mp.tasks.vision.RunningMode.VIDEO,

        num_hands=2,

        min_hand_detection_confidence=0.01,

        min_hand_presence_confidence=0.01,

        min_tracking_confidence=0.01
    )

    return mp.tasks.vision.HandLandmarker.create_from_options(options)

# Salva as coordenadas dos landmarks no vetor
def preencher_landmarks(vetor, offset, landmarks):

    for landmark in landmarks:
        vetor[offset:offset + 3] = [landmark.x, landmark.y, landmark.z]

        offset += 3

    return offset

# Extrai os landmarks de um vídeo
def extract_landmarks_from_video(video_path):

    landmarks_list = []

    # Define a quantidade de pontos
    num_pose_landmarks = 33

    num_hand_landmarks = 21

    # Total de 75 pontos e 225 coordenadas por frame
    if not os.path.exists(video_path):

        print(f"Erro: video nao encontrado em {video_path}")

        return []

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Erro ao abrir video: {video_path}")

        return []

    # Obtém os dados do vídeo
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Define a amostragem dos frames
    sample_rate = 1

    if total_frames > 300:
        sample_rate = 2

    print(f"\nProcessando: {Path(video_path).name}")

    print(f"Total de frames: {total_frames}")

    print(f"FPS: {fps:.2f}")

    print(f"Amostragem: 1 a cada {sample_rate} frames")

    frame_count = 0
    frames_processados = 0

    # Inicializa os detectores
    with criar_detector_pose() as pose_detector:

        with criar_detector_maos() as hand_detector:

            try:
                while cap.isOpened():

                    ret, frame = cap.read()

                    if not ret:
                        break

                    frame_count += 1

                    # Seleciona os frames para processamento
                    if (frame_count - 1) % sample_rate != 0:
                        continue

                    # Converte a imagem para RGB
                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

                    # Calcula o tempo do frame
                    timestamp_ms = int((frame_count - 1) * 1000 / fps)

                    # Detecta os pontos do corpo
                    pose_results = (pose_detector.detect_for_video(mp_image, timestamp_ms))

                    # Detecta os pontos das mãos
                    hands_results = (hand_detector.detect_for_video(mp_image, timestamp_ms))

                    # Cria o vetor com todos os landmarks
                    total_landmarks = (num_pose_landmarks + 2 * num_hand_landmarks)

                    all_landmarks = np.zeros(total_landmarks * 3, dtype=np.float32)

                    offset = 0

                    # Salva os landmarks da pose
                    if pose_results.pose_landmarks:
                        pose_landmarks = (pose_results.pose_landmarks[0])

                        offset = preencher_landmarks(all_landmarks, offset, pose_landmarks)
                    else:
                        offset += (num_pose_landmarks * 3)

                    # Identifica a mão esquerda e a direita
                    left_hand_landmarks = None
                    right_hand_landmarks = None

                    if hands_results.hand_landmarks:

                        for hand_idx, hand_landmarks in enumerate(hands_results.hand_landmarks):

                            if (hand_idx < len(hands_results.handedness)):
                                handedness = (hands_results.handedness[hand_idx][0].category_name)

                                if handedness == "Left":
                                    left_hand_landmarks = (hand_landmarks)

                                elif handedness == "Right":
                                    right_hand_landmarks = (hand_landmarks)

                    # Salva os landmarks da mão esquerda
                    if left_hand_landmarks:
                        offset = preencher_landmarks(all_landmarks, offset, left_hand_landmarks)
                    else:
                        offset += (num_hand_landmarks * 3)

                    # Salva os landmarks da mão direita
                    if right_hand_landmarks:
                        offset = preencher_landmarks(all_landmarks, offset, right_hand_landmarks)
                    else:
                        offset += (num_hand_landmarks * 3)

                    # Adiciona os dados do frame à lista
                    landmarks_list.append(all_landmarks.tolist())

                    frames_processados += 1

                    # Exibe o progresso da extração
                    if frame_count % 30 == 0:

                        if total_frames > 0:
                            porcentagem = (frame_count / total_frames * 100)

                            print(f"Processando: "f"{frame_count}/{total_frames} "
                                f"frames ({porcentagem:.1f}%)", end="\r")
                        else:
                            print(f"Frames processados: "f"{frame_count}", end="\r")

            finally:
                cap.release()

    # Exibe o resultado da extração
    print(f"\nFrames processados: {frames_processados}")

    print(f"Dimensao por frame: "f"{len(landmarks_list[0]) if landmarks_list else 0}")

    return landmarks_list

# Testa a extração em um vídeo
if __name__ == "__main__":
    baixar_modelos()

    video_path = Path(r"\\wsl.localhost\Ubuntu\home\ester_lucena\projects\Libras_Classificator\dataset\MINDS-Libras\08BanheiroSinalizador12-1.mp4")

    landmarks = extract_landmarks_from_video(video_path)

    if landmarks:
        print("\nExtracao concluida!")

        print("Total de frames extraidos:", len(landmarks))

        print("Landmarks por frame:", len(landmarks[0]))

        print("Shape:", np.array(landmarks).shape)