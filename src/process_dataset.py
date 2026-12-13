import os
import pandas as pd

from extract_features import data, data_dir
from test_extract_features import (
    extract_landmarks_from_video,
    baixar_modelos
)

# Configuração inicial
baixar_modelos()

# Copia os dados originais
data = data.copy()

# Extrçãp  dos landmarks dos vídeos

# Cria uma coluna para guardar os landmarks
data['landmarks'] = None

# Processa cada vídeo do dataset
for index, row in data.iterrows():

    video_path = os.path.join(str(data_dir), row['filename'])

    print(f"\nProcessando video {index + 1}/{len(data)}: "
        f"{row['filename']}"
    )

    data.at[index, 'landmarks'] = extract_landmarks_from_video(video_path)

    print(f"Video processado {index + 1}/{len(data)}", end='\r')

    # Salva o progresso a cada 10 vídeos
    if (index + 1) % 10 == 0:

        data.to_pickle('processed_data.pkl')

        print("\nCheckpoint salvo!")

# Salva os dados finais
data.to_pickle('processed_data.pkl')

# Verifica os resultados da extração
print("\n\nExtracao finalizada!")

print(data.head())

print("\nQuantidade de videos:", len(data))

print("\nVideos com landmarks:",
    data['landmarks'].apply(
        lambda x: isinstance(x, list) and len(x) > 0
    ).sum()
)

print("\nVideos sem landmarks:",
    data['landmarks'].apply(
        lambda x: not isinstance(x, list) or len(x) == 0
    ).sum()
)