import numpy as np
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix

# Configuracoes
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_FILE = PROJECT_DIR / "results" / "libras_dataset_v2.npz"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FILE = MODEL_DIR / "mlp_pose_maos_v2.pth"

SEQUENCE_LENGTH = 15

FEATURES_PER_FRAME = 225

BATCH_SIZE = 32

EPOCHS = 100

LEARNING_RATE = 0.0005

WEIGHT_DECAY = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Definicao do modelo MLP
class MLP(nn.Module):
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

# Selecionar 15 frames distribuidos pelo video
def select_frames(X, sequence_length):
    indices = np.linspace(0,X.shape[1] - 1,sequence_length).astype(int)

    return X[:, indices, :]

# Normalizar os dados usando as estatisticas do treino
def normalize_data(X_train, X_val, X_test):
    # Calcular media e desvio padrao do conjunto de treino
    mean = X_train.mean(axis=(0, 1), keepdims=True)

    std = X_train.std(axis=(0, 1), keepdims=True)

    # Evitar divisao por zero
    std = np.clip(std, 1e-6, None)

    # Aplicar a mesma normalizacao nos tres conjuntos
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return (X_train, X_val,X_test,
        mean.astype(np.float32),
        std.astype(np.float32)
    )

# Avaliar o modelo e calcular as metricas
def evaluate(model, loader, criterion):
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
            total_loss += loss.item() * X.size(0)

            # Selecionar a classe com maior probabilidade
            predictions = outputs.argmax(dim=1)
            correct += (predictions == y).sum().item()

            total += y.size(0)

            # Guardar previsoes e classes reais
            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                y.cpu().numpy()
            )

    return (total_loss / total, correct / total,
        np.array(all_predictions),
        np.array(all_labels)
    )

# Executar treinamento do modelo
if __name__ == "__main__":
    print("-" * 70)
    print("TREINAMENTO MLP V2")
    print("-" * 70)

    print("Dispositivo:", DEVICE)

    # Carregar dataset preparado
    data = np.load(DATASET_FILE, allow_pickle=True)

    X_train = data["X_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.int64)

    X_val = data["X_val"].astype(np.float32)
    y_val = data["y_val"].astype(np.int64)

    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int64)

    # Carregar informacoes das classes
    with open(PROJECT_DIR / "results" / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    classes = metadata["classes"]

    print("\nDataset:")
    print("Treino:", X_train.shape)
    print("Validação:", X_val.shape)
    print("Teste:", X_test.shape)

    print("Classes:", len(classes))

    # Selecionar 15 frames de cada video
    X_train = select_frames(X_train, SEQUENCE_LENGTH)

    X_val = select_frames(X_val, SEQUENCE_LENGTH)

    X_test = select_frames(X_test, SEQUENCE_LENGTH)

    # Normalizar os dados
    (X_train, X_val, X_test, mean, std) = normalize_data(X_train, X_val, X_test)

    # Transformar sequencias em vetores para entrada do MLP
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_val = X_val.reshape(X_val.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    input_size = X_train.shape[1]

    num_classes = len(classes)

    print("\nEntrada MLP:", input_size)

    # Converter dados para tensores
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    test_dataset = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

    # Criar carregadores de dados para cada conjunto
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Criar modelo e configurar treinamento
    model = MLP(input_size, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # Otimizador com controle de taxa de aprendizado e regularizacao
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Reduzir taxa de aprendizado quando a perda de validacao parar de melhorar
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    # Acompanhar melhor resultado da validacao
    best_val_accuracy = 0
    best_val_loss = float("inf")
    best_epoch = 0

    # Treinar modelo por epocas
    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0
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

            total_loss += loss.item() * X.size(0)

            # Calcular quantidade de previsoes corretas
            predictions = outputs.argmax(dim=1)

            correct += (predictions == y).sum().item()

            total += y.size(0)

        # Calcular metricas de treinamento
        train_loss = total_loss / total
        train_accuracy = correct / total

        # Avaliar desempenho com dados de validacao
        val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion)

        # Atualizar taxa de aprendizado com base na validacao
        scheduler.step(val_loss)

        print(f"Epoch {epoch + 1:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        # Salvar modelo quando a acuracia de validacao melhorar
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_epoch = epoch + 1

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "input_size": input_size,
                    "num_classes": num_classes,
                    "classes": classes,
                    "epoch": best_epoch,
                    "val_accuracy": best_val_accuracy,
                    "val_loss": best_val_loss,
                    "mean": mean,
                    "std": std,
                    "sequence_length": SEQUENCE_LENGTH,
                    "features_per_frame": FEATURES_PER_FRAME,
                    "normalization": "shoulder_center_and_scale",
                    "model_version": "v3"
                },
                MODEL_FILE
            )

    # Avaliar melhor modelo com dados de teste
    print("\n" + "-" * 70)
    print("AVALIACAO FINAL MLP V2")
    print("-" * 70)

    # Carregar pesos do melhor modelo salvo
    checkpoint = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=False)

    model.load_state_dict(checkpoint["state_dict"])

    # Calcular metricas finais do conjunto de teste
    test_loss, test_accuracy, predictions, labels = evaluate(model, test_loader, criterion)

    print("\nMelhor epoch:", best_epoch)
    print("Melhor Val Accuracy:", best_val_accuracy)
    print("Melhor Val Loss:", best_val_loss)

    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_accuracy)

    # Gerar matriz de confusao para analisar erros
    matrix = confusion_matrix(labels, predictions, labels=np.arange(num_classes))

    print("\nMatriz de confusao:")
    print(matrix)

    # Calcular acuracia individual de cada classe
    print("\nDESEMPENHO POR CLASSE")
    print("-" * 70)

    for i, class_name in enumerate(classes):
        # Selecionar videos pertencentes a classe atual
        mask = labels == i

        class_total = mask.sum()

        # Contar previsoes corretas da classe
        class_correct = (predictions[mask] == labels[mask]).sum()

        # Calcular acuracia da classe
        accuracy = (class_correct / class_total if class_total > 0 else 0)

        print(f"{class_name:15s} | "
            f"Acertos: {class_correct}/{class_total} | "
            f"Acuracia: {accuracy * 100:.1f}%"
        )

    # Mostrar caminho do modelo salvo
    print("\nModelo salvo em:")
    print(MODEL_FILE)