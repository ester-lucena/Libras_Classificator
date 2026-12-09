import cv2
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_PATH = PROJECT_DIR / "results" / "webcam_capture.mp4"
PREDICT_SCRIPT = PROJECT_DIR / "src" / "predict_video.py"


def main():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Não foi possível abrir a webcam.")
        return

    gravando = False
    writer = None

    print("ESPAÇO: iniciar/finalizar gravação")
    print("Q: sair")

    while True:

        ret, imagem = cap.read()

        if not ret:
            print("Erro ao capturar imagem.")
            break

        imagem = cv2.flip(imagem, 1)

        altura, largura = imagem.shape[:2]

        if gravando:
            writer.write(imagem)
            texto = "GRAVANDO - ESPACO PARA FINALIZAR"
            cor = (0, 0, 255)
        else:
            texto = "ESPAÇO PARA INICIAR"
            cor = (0, 255, 0)

        cv2.putText(
            imagem,
            texto,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            cor,
            2
        )

        cv2.imshow("Captura de Camera", imagem)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord("q"):
            break

        elif tecla == 32:

            if not gravando:

                VIDEO_PATH.parent.mkdir(exist_ok=True)

                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0 or fps > 60:
                    fps = 30.0

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    str(VIDEO_PATH),
                    fourcc,
                    fps,
                    (largura, altura)
                )

                if not writer.isOpened():
                    print("Erro ao iniciar gravação.")
                    writer = None
                    break

                gravando = True
                print("Gravação iniciada!")

            else:

                gravando = False
                print("Gravação finalizada!")
                break

    cap.release()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()

    if gravando:
        print("Gravação interrompida.")
        return

    if VIDEO_PATH.exists() and VIDEO_PATH.stat().st_size > 0:

        print("\nReconhecendo sinal...")

        subprocess.run([
            sys.executable,
            str(PREDICT_SCRIPT),
            str(VIDEO_PATH)
        ])


if __name__ == '__main__':
    main()