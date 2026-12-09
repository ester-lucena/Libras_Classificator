import cv2

def main():
    cap = cv2.VideoCapture(0)

    while True:
        _, imagem = cap.read()

        imagem = cv2.flip(imagem, 1)

        cv2.imshow('Captura de Câmera', imagem)

        cv2.waitKey(1)

if __name__ == '__main__':
    main()