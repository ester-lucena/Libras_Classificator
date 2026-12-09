import re
from pathlib import Path
from collections import Counter

FEATURES_DIR = Path(__file__).resolve().parent.parent / "features"

classes = Counter()
sinalizadores = set()
arquivos_invalidos = []

for arquivo in FEATURES_DIR.glob("*.csv"):

    resultado = re.match(
        r"^\d+(.+?)Sinalizador(\d+)-(\d+)\.csv$",
        arquivo.name
    )

    if resultado:
        classe = resultado.group(1)
        sinalizador = resultado.group(2)

        classes[classe] += 1
        sinalizadores.add(sinalizador)

    else:
        arquivos_invalidos.append(arquivo.name)

print("TOTAL DE ARQUIVOS:", sum(classes.values()))
print("TOTAL DE CLASSES:", len(classes))
print("TOTAL DE SINALIZADORES:", len(sinalizadores))

print("\nCLASSES ENCONTRADAS:")
for classe, quantidade in sorted(classes.items()):
    print(f"{classe}: {quantidade} vídeos")

print("\nSINALIZADORES:")
print(sorted(sinalizadores))

print("\nARQUIVOS FORA DO PADRÃO:", len(arquivos_invalidos))
for arquivo in arquivos_invalidos:
    print(arquivo)