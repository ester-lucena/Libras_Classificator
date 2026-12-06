import kagglehub
import shutil
from pathlib import Path

# Baixa ou reutiliza o dataset já baixado
origem = Path(kagglehub.dataset_download("j0aopsantos/minds-libras"))

# Pasta de destino no projeto
destino = Path("dataset/MINDS-Libras")

print("Dataset encontrado em:", origem)
print("Copiando arquivos para:", destino)

if not destino.exists():
    shutil.copytree(origem, destino)

print("Cópia concluída!")
print("Conteúdo:", list(destino.iterdir()))