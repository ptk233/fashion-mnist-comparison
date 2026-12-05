# -*- coding: utf-8 -*-
"""Regresja logistyczna (model bazowy) na Fashion-MNIST oraz wygenerowanie wspólnego podziału danych.

Skrypt wykonuje dwie rzeczy:
1. Dzieli oryginalny zbiór uczący (60 000 obrazów) na trening (54 000) i walidację (6 000)
   (train_test_split, test_size=0.1, random_state=42, stratify), uczy LogisticRegression(max_iter=1000)
   i wypisuje dokładność walidacyjną, testową oraz czas uczenia; zapisuje macierz pomyłek.
2. Zapisuje indeksy podziału do pliku fashion_mnist_split.npz, używanego przez pozostałe modele
   (MLP, MobileNetV2, CNN), i sprawdza, że zbiory treningowy i walidacyjny nie mają wspólnych obrazów.

Skrypt pochodzi z notebooka Google Colab (zachowano jego kod bez zmian poza nagłówkiem i obsługą
pobierania pliku poza Colabem). Wymaga: numpy, matplotlib, seaborn, scikit-learn, tensorflow
(tylko do wczytania zbioru fashion_mnist).
"""

# ===================== IMPORTY =====================

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import fashion_mnist
from sklearn.model_selection import train_test_split

# ===================== DANE =====================
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Normalizacja wartości pikseli
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Podział danych treningowych na trening i walidację
X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.1,
    random_state=42,
    stratify=y_train
)

# Przygotowanie danych dla regresji logistycznej
X_train_flat = X_train.reshape(-1, 784)
X_val_flat = X_val.reshape(-1, 784)
X_test_flat = X_test.reshape(-1, 784)

# Nazwy kategorii
class_names = [
    'T-shirt/top', 'Trouser', 'Pullover',
    'Dress', 'Coat', 'Sandal', 'Shirt',
    'Sneaker', 'Bag', 'Ankle boot'
]

print("Trening:", X_train.shape)
print("Walidacja:", X_val.shape)
print("Test:", X_test.shape)
print("Dane dla regresji:", X_train_flat.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import time

# Utworzenie modelu
model_lr = LogisticRegression(max_iter=1000)

# Pomiar czasu trenowania
start_time = time.perf_counter()

# Trening na 54 000 obrazów
model_lr.fit(X_train_flat, y_train)

training_time_lr = time.perf_counter() - start_time

# Predykcje
y_val_pred_lr = model_lr.predict(X_val_flat)
y_test_pred_lr = model_lr.predict(X_test_flat)

# Dokładność
val_accuracy_lr = accuracy_score(y_val, y_val_pred_lr)
test_accuracy_lr = accuracy_score(y_test, y_test_pred_lr)

print(f"Validation accuracy: {val_accuracy_lr * 100:.2f}%")
print(f"Test accuracy: {test_accuracy_lr * 100:.2f}%")
print(f"Training time: {training_time_lr:.2f} seconds")

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Macierz pomyłek na zbiorze testowym
cm_lr = confusion_matrix(y_test, y_test_pred_lr)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("logistic_regression_confusion_matrix.png", dpi=300)
plt.show()

import numpy as np
from tensorflow.keras.datasets import fashion_mnist
from sklearn.model_selection import train_test_split

# Wczytujemy oryginalne etykiety
(_, y_all), (_, y_test) = fashion_mnist.load_data()

# Numery wszystkich 60 000 obrazów treningowych
indices = np.arange(len(y_all))

# Odtwarzamy nasz wcześniejszy podział
train_idx, val_idx = train_test_split(
    indices,
    test_size=0.1,
    random_state=42,
    stratify=y_all
)

# Zapisujemy indeksy do wspólnego pliku
np.savez(
    "fashion_mnist_split.npz",
    train_idx=train_idx,
    val_idx=val_idx
)

print("Trening:", len(train_idx))
print("Walidacja:", len(val_idx))
print("Test:", len(y_test))
print("Plik został utworzony!")

try:
    from google.colab import files
    files.download("fashion_mnist_split.npz")
except ImportError:
    print("Poza Colabem: plik fashion_mnist_split.npz zapisano w bieżącym katalogu.")

data = np.load("fashion_mnist_split.npz")

print("Zapisany trening:", len(data["train_idx"]))
print("Zapisana walidacja:", len(data["val_idx"]))

# Czy oba zbiory nie mają wspólnych obrazów?
overlap = np.intersect1d(
    data["train_idx"],
    data["val_idx"]
)

print("Wspólne obrazy:", len(overlap))