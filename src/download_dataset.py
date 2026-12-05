
import kagglehub
from pathlib import Path

# Download do dataset MINDS-Libras
dataset_path = kagglehub.dataset_download(
    "j0aopsantos/minds-libras"
)

dataset_path = Path(dataset_path)

print("Dataset baixado em:", dataset_path)

# Extensões de arquivos encontradas
extensions = {}

# Listar arquivos e contar
files = []

for file in dataset_path.rglob("*"):

    if file.is_file():

        files.append(file)

        ext = file.suffix.lower()

        extensions[ext] = extensions.get(ext, 0) + 1

print("\nTotal de arquivos:", len(files))

print("\nArquivos encontrados:")

for file in files[:20]:
    print(file.relative_to(dataset_path))

print("\nQuantidade por extensão:")

for ext, quantity in sorted(extensions.items()):
    print(f"{ext or '[sem extensão]'}: {quantity}")

print("\nDownload e verificação concluídos!")
