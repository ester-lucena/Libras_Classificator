import json
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# ==========================================
# CONFIGURAÇÕES
# ==========================================

SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001
PATIENCE = 10

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "results" / "libras_dataset.npz"

MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES = [
    "Acontecer",
    "Aluno",
    "Amarelo",
    "America",
    "Aproveitar",
    "Bala",
    "Banco",
    "Banheiro",
    "Barulho",
    "Cinco",
    "Conhecer",
    "Espelho",
    "Esquina",
    "Filho",
    "Maca",
    "Medo",
    "Ruim",
    "Sapo",
    "Vacina",
    "Vontade",
]


# ==========================================
# REPRODUTIBILIDADE
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Dispositivo utilizado: {device}")


# ==========================================
# CARREGAMENTO DOS DADOS
# ==========================================

print("\nCarregando dataset...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

print("Treino:", X_train.shape)
print("Validação:", X_val.shape)
print("Teste:", X_test.shape)


# ==========================================
# NORMALIZAÇÃO
# ==========================================

print("\nNormalizando os dados...")

# Média e desvio calculados somente com os dados de treino.
mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True)

std[std < 1e-6] = 1.0

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

# Evita valores inválidos.
X_train = np.nan_to_num(X_train)
X_val = np.nan_to_num(X_val)
X_test = np.nan_to_num(X_test)


# ==========================================
# CONVERSÃO PARA TENSORES
# ==========================================

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)


train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ==========================================
# MODELO LSTM
# ==========================================

class LibrasLSTM(nn.Module):

    def __init__(
        self,
        input_size=126,
        hidden_size=128,
        num_layers=2,
        num_classes=20,
        dropout=0.3,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):

        _, (hidden, _) = self.lstm(x)

        # Última camada: estados das direções
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        # Concatena as duas direções
        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1,
        )

        combined = self.dropout(combined)

        output = self.fc(combined)

        return output


model = LibrasLSTM(
    input_size=126,
    hidden_size=128,
    num_layers=2,
    num_classes=len(CLASS_NAMES),
    dropout=0.3,
).to(device)

print("\nModelo LSTM:")
print(model)


# ==========================================
# FUNÇÃO DE TREINAMENTO
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


def run_epoch(loader, training=False):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    predictions = []
    targets = []

    for inputs, labels in loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * inputs.size(0)

        predicted = torch.argmax(outputs, dim=1)

        predictions.extend(predicted.cpu().numpy())
        targets.extend(labels.cpu().numpy())

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(targets, predictions)

    return average_loss, accuracy


# ==========================================
# TREINAMENTO
# ==========================================

print("\nIniciando treinamento...\n")

history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": [],
}

best_val_acc = -1.0
best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

best_model_path = MODELS_DIR / "lstm_best.pth"

for epoch in range(EPOCHS):

    train_loss, train_acc = run_epoch(
        train_loader,
        training=True,
    )

    val_loss, val_acc = run_epoch(
        val_loader,
        training=False,
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(
        f"Época [{epoch + 1:02d}/{EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Train Acc: {train_acc * 100:.2f}% "
        f"| Val Loss: {val_loss:.4f} "
        f"| Val Acc: {val_acc * 100:.2f}%"
    )

    # Salva o melhor modelo pela perda de validação.
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_size": 126,
                "hidden_size": 128,
                "num_layers": 2,
                "num_classes": len(CLASS_NAMES),
                "class_names": CLASS_NAMES,
                "mean": mean,
                "std": std,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
            },
            best_model_path,
        )

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping ativado.")
        break


# ==========================================
# GRÁFICOS DO TREINAMENTO
# ==========================================

epochs_range = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(10, 5))

plt.plot(epochs_range, history["train_loss"], label="Treino")
plt.plot(epochs_range, history["val_loss"], label="Validação")

plt.xlabel("Época")
plt.ylabel("Loss")
plt.title("LSTM - Loss durante o treinamento")
plt.legend()
plt.grid(True)

plt.savefig(
    RESULTS_DIR / "lstm_loss.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


plt.figure(figsize=(10, 5))

plt.plot(
    epochs_range,
    np.array(history["train_acc"]) * 100,
    label="Treino",
)

plt.plot(
    epochs_range,
    np.array(history["val_acc"]) * 100,
    label="Validação",
)

plt.xlabel("Época")
plt.ylabel("Acurácia (%)")
plt.title("LSTM - Acurácia durante o treinamento")
plt.legend()
plt.grid(True)

plt.savefig(
    RESULTS_DIR / "lstm_accuracy.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ==========================================
# AVALIAÇÃO NO TESTE
# ==========================================

print("\nCarregando o melhor modelo...")

checkpoint = torch.load(
    best_model_path,
    map_location=device,
    weights_only=False,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_predictions = []
all_targets = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        predicted = torch.argmax(outputs, dim=1)

        all_predictions.extend(predicted.cpu().numpy())
        all_targets.extend(labels.numpy())


test_accuracy = accuracy_score(
    all_targets,
    all_predictions,
)

print("\n===================================")
print("RESULTADOS NO CONJUNTO DE TESTE")
print("===================================")

print(f"Melhor época: {best_epoch}")
print(f"Melhor loss de validação: {best_val_loss:.4f}")
print(f"Acurácia no teste: {test_accuracy * 100:.2f}%")


# ==========================================
# RELATÓRIO DE CLASSIFICAÇÃO
# ==========================================

report = classification_report(
    all_targets,
    all_predictions,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    zero_division=0,
)

print("\nRelatório de classificação:")
print(report)

with open(
    RESULTS_DIR / "lstm_classification_report.txt",
    "w",
    encoding="utf-8",
) as file:

    file.write("RESULTADOS DA LSTM\n\n")
    file.write(f"Melhor época: {best_epoch}\n")
    file.write(f"Acurácia no teste: {test_accuracy * 100:.2f}%\n\n")
    file.write(report)


# ==========================================
# MATRIZ DE CONFUSÃO
# ==========================================

cm = confusion_matrix(
    all_targets,
    all_predictions,
    labels=list(range(len(CLASS_NAMES))),
)

fig, ax = plt.subplots(figsize=(14, 12))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES,
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False,
)

plt.title("LSTM - Matriz de confusão")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "lstm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ==========================================
# SALVAR HISTÓRICO
# ==========================================

with open(
    RESULTS_DIR / "lstm_history.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(history, file, indent=4)


print("\n===================================")
print("TREINAMENTO CONCLUÍDO!")
print("===================================")

print(f"Modelo salvo em: {best_model_path}")
print(f"Resultados salvos em: {RESULTS_DIR}")