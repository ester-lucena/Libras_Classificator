import pandas as pd
import cv2
import mediapipe as mp
import os
import numpy as np
import re  

# Caminho do dataset
data_dir = r'\\wsl.localhost\Ubuntu\home\ester_lucena\projects\Libras_Classificator\dataset\MINDS-Libras'

# Identifica as classes pelos nomes dos arquivos
class_prefixes = set()

for filename in os.listdir(data_dir):

    if filename.endswith(".mp4"):
        # Extrai o nome da classe
        match = re.match(r"[0-9]{2}([A-Za-z]+)Sinalizador", filename)

        if match:
            class_prefixes.add(match.group(1).lower())

class_prefixes = list(class_prefixes) # Converte para lista
print(f"Classes identificadas: {class_prefixes}")

data = []
for filename in os.listdir(data_dir):

    if filename.endswith(".mp4"):
        class_name = "Unknown"  # Classe padrão
        for prefix in class_prefixes:

            if prefix.lower() in filename.lower(): # Verifica o nome da classe
                # Extrai o nome da classe
                parts = filename.split(prefix)
                
                if len(parts) > 1:
                    class_name = prefix.lower()
                else:
                     class_name = prefix.lower() # Trata casos especiais.

                break  # Para ao encontrar a classe
        data.append({'filename': filename, 'class': class_name})

data = pd.DataFrame(data) # Cria o DataFrame
print(data)