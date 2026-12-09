import subprocess
import sys
from pathlib import Path


# Diretório principal do projeto
PROJECT_DIR = Path(__file__).resolve().parent

# Diretório dos scripts
SRC_DIR = PROJECT_DIR / "src"


def executar_script(nome_script, argumentos=None):

    caminho_script = SRC_DIR / nome_script

    if not caminho_script.exists():
        print(f"\nErro: arquivo não encontrado: {caminho_script}")
        return

    comando = [sys.executable, str(caminho_script)]

    if argumentos:
        comando.extend(argumentos)

    print("\nExecutando...\n")

    subprocess.run(comando)


def reconhecer_video():

    caminho = input(
        "\nDigite o caminho completo do vídeo MP4: "
    ).strip().strip('"')

    if not caminho:
        print("\nNenhum caminho informado.")
        return

    executar_script(
        "predict_video.py",
        [caminho]
    )


def reconhecer_csv():

    caminho = input(
        "\nDigite o caminho do arquivo CSV: "
    ).strip().strip('"')

    if not caminho:
        print("\nNenhum caminho informado.")
        return

    executar_script(
        "predict_csv.py",
        [caminho]
    )


def avaliar_modelo():

    executar_script("evaluate_lstm.py")


def extrair_dataset():

    print(
        "\nA extração pode demorar, pois serão "
        "processados todos os vídeos do dataset."
    )

    resposta = input(
        "Deseja continuar? (s/n): "
    ).strip().lower()

    if resposta == "s":

        executar_script("extract_landmarks.py")

    else:
        print("\nExtração cancelada.")



def menu():

    while True:

        print("\n======================================")
        print("       LIBRAS CLASSIFICATOR")
        print("======================================")

        print("\n1 - Reconhecer sinal pela webcam")
        print("2 - Reconhecer sinal a partir de CSV")
        print("3 - Avaliar modelo LSTM")
        print("4 - Extrair landmarks do dataset")
        print("0 - Sair")

        opcao = input("\nEscolha uma opção: ").strip()

        if opcao == "1":

            executar_script("predict_webcam.py")

        elif opcao == "2":

            reconhecer_csv()

        elif opcao == "3":

            avaliar_modelo()

        elif opcao == "4":

            extrair_dataset()

        elif opcao == "0":

            print("\nEncerrando o Libras Classificator...")
            break

        else:

            print("\nOpção inválida. Tente novamente.")


if __name__ == "__main__":

    menu()