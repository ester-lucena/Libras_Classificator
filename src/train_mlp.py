import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURAÇÕES
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

DATASET_PATH = RESULTS_DIR / "libras_dataset.npz"
METADATA_PATH = RESULTS_DIR / "metadata.json"

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Dispositivo utilizado:", DEVICE)


# ==================================================
# CARREGAMENTO DOS DADOS
# ==================================================

print("\nCarregando dataset...")

data = np.load(DATASET_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as arquivo:
    metadata = json.load(arquivo)

class_names = metadata["class_names"]
num_classes = len(class_names)

X_train = data["X_train"].astype(np.float32)
X_val = data["X_val"].astype(np.float32)
X_test = data["X_test"].astype(np.float32)

y_train = data["y_train"].astype(np.int64)
y_val = data["y_val"].astype(np.int64)
y_test = data["y_test"].astype(np.int64)

# Transforma cada vídeo em um único vetor
X_train = X_train.reshape(len(X_train), -1)
X_val = X_val.reshape(len(X_val), -1)
X_test = X_test.reshape(len(X_test), -1)

print("Treinamento:", X_train.shape)
print("Validação:", X_val.shape)
print("Teste:", X_test.shape)


# ==================================================
# NORMALIZAÇÃO
# ==================================================

# Calcula média e desvio somente com dados de treinamento.
# Assim, não utilizamos informações da validação ou teste.

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

std[std < 1e-6] = 1.0

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std


# ==================================================
# DATA LOADERS
# ==================================================

train_dataset = TensorDataset(
    torch.tensor(X_train),
    torch.tensor(y_train)
)

val_dataset = TensorDataset(
    torch.tensor(X_val),
    torch.tensor(y_val)
)

test_dataset = TensorDataset(
    torch.tensor(X_test),
    torch.tensor(y_test)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)


# ==================================================
# ARQUITETURA MLP
# ==================================================

class MLP(nn.Module):

    def __init__(self, input_size, num_classes):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


input_size = X_train.shape[1]

model = MLP(
    input_size=input_size,
    num_classes=num_classes
).to(DEVICE)

print("\nArquitetura:")
print(model)

total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Parâmetros treináveis:", total_params)


# ==================================================
# FUNÇÃO DE PERDA E OTIMIZADOR
# ==================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==================================================
# TREINAMENTO E VALIDAÇÃO
# ==================================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_val_loss = float("inf")

model_path = MODELS_DIR / "mlp_best.pth"

print("\n=== INICIANDO TREINAMENTO ===")

for epoch in range(EPOCHS):

    # ------------------------------
    # Treinamento
    # ------------------------------

    model.train()

    train_losses = []
    train_predictions = []
    train_targets = []

    for inputs, targets in train_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        loss.backward()

        optimizer.step()

        train_losses.append(loss.item())

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(
            predictions.cpu().numpy()
        )

        train_targets.extend(
            targets.cpu().numpy()
        )

    train_loss = np.mean(train_losses)

    train_accuracy = accuracy_score(
        train_targets,
        train_predictions
    )

    # ------------------------------
    # Validação
    # ------------------------------

    model.eval()

    val_losses = []
    val_predictions = []
    val_targets = []

    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            val_losses.append(loss.item())

            predictions = outputs.argmax(dim=1)

            val_predictions.extend(
                predictions.cpu().numpy()
            )

            val_targets.extend(
                targets.cpu().numpy()
            )

    val_loss = np.mean(val_losses)

    val_accuracy = accuracy_score(
        val_targets,
        val_predictions
    )

    # ------------------------------
    # Histórico
    # ------------------------------

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"Época [{epoch + 1}/{EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Val Loss: {val_loss:.4f} "
        f"| Train Acc: {train_accuracy:.4f} "
        f"| Val Acc: {val_accuracy:.4f}"
    )

    # Salva o melhor modelo pela perda de validação
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_size": input_size,
                "num_classes": num_classes,
                "class_names": class_names,
                "mean": mean,
                "std": std
            },
            model_path
        )

        print("  Melhor modelo salvo!")


# ==================================================
# GRÁFICOS DE TREINAMENTO
# ==================================================

plt.figure(figsize=(10, 5))

plt.plot(history["train_loss"], label="Treinamento")
plt.plot(history["val_loss"], label="Validação")

plt.title("MLP - Loss")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    RESULTS_DIR / "mlp_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(history["train_accuracy"], label="Treinamento")
plt.plot(history["val_accuracy"], label="Validação")

plt.title("MLP - Acurácia")
plt.xlabel("Épocas")
plt.ylabel("Acurácia")
plt.legend()
plt.grid(True)

plt.savefig(
    RESULTS_DIR / "mlp_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==================================================
# AVALIAÇÃO FINAL NO TESTE
# ==================================================

print("\n=== AVALIAÇÃO NO CONJUNTO DE TESTE ===")

checkpoint = torch.load(
    model_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

test_predictions = []
test_targets = []

with torch.no_grad():

    for inputs, targets in test_loader:

        inputs = inputs.to(DEVICE)

        outputs = model(inputs)

        predictions = outputs.argmax(dim=1)

        test_predictions.extend(
            predictions.cpu().numpy()
        )

        test_targets.extend(
            targets.numpy()
        )

test_accuracy = accuracy_score(
    test_targets,
    test_predictions
)

print(f"\nAcurácia no teste: {test_accuracy:.4f}")

print("\nRelatório de classificação:")

report = classification_report(
    test_targets,
    test_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0
)

print(report)

with open(
    RESULTS_DIR / "mlp_classification_report.txt",
    "w",
    encoding="utf-8"
) as arquivo:
    arquivo.write(report)

# Matriz de confusão

cm = confusion_matrix(
    test_targets,
    test_predictions,
    labels=list(range(num_classes))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(14, 14))

disp.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False
)

plt.title("MLP - Matriz de Confusão")

plt.savefig(
    RESULTS_DIR / "mlp_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n=== TREINAMENTO CONCLUÍDO ===")
print("Modelo salvo em:", model_path)
print("Gráficos salvos em:", RESULTS_DIR)