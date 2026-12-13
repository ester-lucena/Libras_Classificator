import numpy as np
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Configuracoes
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_FILE = PROJECT_DIR / "results" / "libras_dataset_v3.npz"
METADATA_FILE = PROJECT_DIR / "results" / "metadata.json"

MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "mlp_pose_maos_v3.pth"
CONFUSION_PATH = RESULTS_DIR / "mlp_v3_confusion_matrix.npy"

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.001
PATIENCE = 15

SEQUENCE_LENGTH = 15
FEATURES_PER_FRAME = 225

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Dispositivo:", DEVICE)

# Carregar dataset
print("\nCarregando dataset...")

dataset = np.load(DATASET_FILE)

X_train = dataset["X_train"].astype(np.float32)
y_train = dataset["y_train"].astype(np.int64)

X_val = dataset["X_val"].astype(np.float32)
y_val = dataset["y_val"].astype(np.int64)

X_test = dataset["X_test"].astype(np.float32)
y_test = dataset["y_test"].astype(np.int64)

# Carregar informacoes das classes
with open(METADATA_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

NUM_CLASSES = metadata["num_classes"]
CLASSES = metadata["classes"]

print("Classes:", NUM_CLASSES)

print("Treino:", X_train.shape)
print("Validacao:", X_val.shape)
print("Teste:", X_test.shape)

# Reduzir quantidade de frames por video
def reduzir_sequencia(X):
    # Selecionar frames distribuidos ao longo do video
    indices = np.linspace(0, X.shape[1] - 1, SEQUENCE_LENGTH).astype(int)

    return X[:, indices, :]

X_train = reduzir_sequencia(X_train)
X_val = reduzir_sequencia(X_val)
X_test = reduzir_sequencia(X_test)

print("\nDepois da reducao temporal:")
print("Treino:", X_train.shape)
print("Validacao:", X_val.shape)
print("Teste:", X_test.shape)

# Normalizando os dados usando estatisticas do treinamento

# Calcular media e desvio apenas no treinamento
# Usar os mesmos valores na validacao e no teste
mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True)

# Evitar divisao por zero
std = np.maximum(std, 1e-6)

# Aplicar normalizacao nos tres conjuntos
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

# Transformar sequencias em vetores
X_train = X_train.reshape(len(X_train), -1)
X_val = X_val.reshape(len(X_val), -1)
X_test = X_test.reshape(len(X_test), -1)

INPUT_SIZE = X_train.shape[1]

print("\nEntrada final:", INPUT_SIZE)

# Criar carregadores de dados
def criar_loader(X, y, shuffle=False):
    # Converter dados em tensores
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    # Agrupar dados e classes correspondentes
    dataset = TensorDataset(X_tensor, y_tensor)

    # Criar lotes para treinamento ou avaliacao
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = criar_loader(X_train, y_train, True)
val_loader = criar_loader(X_val, y_val)
test_loader = criar_loader(X_test, y_test)

# Definir modelo MLP V2
class LibrasMLPv2(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

        self.network = nn.Sequential(nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

# Criar modelo
model = LibrasMLPv2(INPUT_SIZE, NUM_CLASSES).to(DEVICE)

print("\nParametros do modelo:", sum(p.numel() for p in model.parameters()))

# Configurar funcao de perda e otimizador
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# Reduzir taxa de aprendizado quando a validacao parar de melhorar
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

# Avaliar modelo
def avaliar(loader):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    # Desativar calculo de gradientes durante a avaliacao
    with torch.no_grad():

        for X, y in loader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            outputs = model(X)

            loss = criterion(outputs, y)

            total_loss += loss.item() * y.size(0)

            # Selecionar classe prevista pelo modelo
            predictions = outputs.argmax(dim=1)

            correct += (predictions == y).sum().item()
            total += y.size(0)

            # Guardar previsoes e classes reais
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return (total_loss / total, correct / total,
        np.array(all_labels),
        np.array(all_predictions)
    )

# Treinar modelo
best_val_accuracy = -1
best_val_loss = float("inf")
epochs_without_improvement = 0

print("\nIniciando treinamento MLP V3...\n")

for epoch in range(EPOCHS):
    model.train()

    running_loss = 0
    correct = 0
    total = 0

    # Treinar modelo com os dados em lotes
    for X, y in train_loader:
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X)

        loss = criterion(outputs, y)

        # Calcular gradientes e atualizar pesos
        loss.backward()

        optimizer.step()

        running_loss += loss.item() * y.size(0)

        # Contar previsoes corretas
        predictions = outputs.argmax(dim=1)

        correct += (predictions == y).sum().item()
        total += y.size(0)

    # Calcular metricas do treinamento
    train_loss = running_loss / total
    train_accuracy = correct / total

    # Avaliar desempenho com dados de validacao
    val_loss, val_accuracy, _, _ = avaliar(val_loader)

    # Atualizar taxa de aprendizado
    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.4f} "
        f"LR: {current_lr:.6f}"
    )

    # Salvar melhor modelo pela acuracia de validacao
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_val_loss = val_loss

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_size": INPUT_SIZE,
                "num_classes": NUM_CLASSES,
                "classes": CLASSES,
                "epoch": epoch + 1,
                "val_accuracy": val_accuracy,
                "mean": mean,
                "std": std,
                "sequence_length": SEQUENCE_LENGTH
            },
            MODEL_PATH
        )

        print("Melhor modelo salvo!")
    else:
        # Contar epocas sem melhora na validacao
        epochs_without_improvement += 1

    # Encerrar treinamento se nao houver melhora por varias epocas
    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping!")
        break

# Avaliar melhor modelo com dados de teste
print("\nCarregando melhor modelo...")

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])

test_loss, test_accuracy, labels, predictions = avaliar(test_loader)

# Gerar matriz de confusao
confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

# Contar previsoes para cada classe real
for true_label, predicted_label in zip(labels,predictions):
    confusion[true_label, predicted_label] += 1

# Salvar matriz para analise posterior
np.save(CONFUSION_PATH, confusion)

# Mostrar resultados finais
print("\n----------------------------------")
print("RESULTADO FINAL - MLP V3")
print("----------------------------------")

print("Melhor epoch:", checkpoint["epoch"])

print(f"Melhor Val Accuracy: " 
      f"{best_val_accuracy:.4f}")

print(f"Melhor Val Loss: " 
      f"{best_val_loss:.4f}")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

print("\nMatriz de confusao:")
print(confusion)

# Mostrar caminhos dos arquivos salvos
print("\nModelo salvo em:", MODEL_PATH)
print("Matriz salva em:", CONFUSION_PATH)