# Fashion-MNIST: regresja logistyczna, MLP, CNN i MobileNetV2

Projekt z przedmiotu *Głębokie sieci neuronowe* (Politechnika Wrocławska, Wydział Informatyki i Telekomunikacji,
Informatyczne Systemy Automatyki, II stopień). Analiza porównawcza czterech podejść do klasyfikacji obrazów
Fashion-MNIST na wspólnym podziale danych: regresji logistycznej (model bazowy), MLP, autorskiej sieci CNN
oraz MobileNetV2 (od zera i z wagami ImageNet).

**Autorzy:** Miłosz Kucza, Mateusz Potoczny  
**Prowadzący:** dr Andrzej Rusiecki

Pełny opis, analiza błędów i ograniczenia porównania: [`report/sprawozdanie.pdf`](report/sprawozdanie.pdf).

## Wyniki (zbiór testowy, 10 000 obrazów)

| Model | Parametry | Walidacja [%] | Test [%] |
|---|---:|---:|---:|
| Regresja logistyczna | 7 850 | 86,13 | 84,20 |
| MLP 512–256–128 | 567 434 | 90,08 | 88,84 |
| CNN 32/64 | 225 034 | 91,63 | 90,67 |
| CNN 32/64 + Dropout 0,3 | 225 034 | 92,05 | 91,05 |
| CNN 64/128 + Dropout 0,3 | 485 514 | 92,78 | 91,42 |
| MobileNetV2 od zera | 2 236 682 | 91,02 | 90,00 |
| MobileNetV2 pretrained (ImageNet) | 2 236 682 | 93,75 | 93,02 |

Pojedynczy wynik testowy ma niepewność około ±0,5–0,7 p.p. (przedział ufności 95%, wynikający wyłącznie
z rozmiaru zbioru testowego), a każdy wariant uczono raz (bazową CNN dwukrotnie). Czasów uczenia nie
podajemy tu zbiorczo, bo pomiary wykonano na różnym sprzęcie i według różnych definicji — zob. sprawozdanie.

## Struktura repozytorium

```
.
├── data/
│   └── fashion_mnist_split.npz      # wspólny podział: indeksy trening (54 000) / walidacja (6 000)
├── src/
│   ├── logistic_regression.py       # regresja logistyczna + wygenerowanie podziału danych
│   └── train_fmnist.py              # MLP i MobileNetV2 (PyTorch)
├── notebooks/
│   └── cnn_colab_rerun.ipynb        # trzy warianty CNN (Keras), Google Colab
├── results/
│   ├── logistic_regression/         # wyniki odczytane ze zrzutów ekranu (brak pliku wynikowego)
│   ├── mlp_mobilenet/               # JSON + wykresy z train_fmnist.py
│   ├── cnn/                         # JSON + wykresy z cnn_colab_rerun.ipynb
│   │   └── first_run_unseeded/      # zrzuty z pierwszego uruchomienia CNN (bez ziarna)
│   └── summary/                     # zbiorcze tabele CSV i wykres porównawczy
├── report/                          # sprawozdanie (LaTeX + PDF)
└── docs/                            # dokument początkowy projektu
```

## Dane i podział

Zbiór Fashion-MNIST jest pobierany automatycznie (torchvision / Keras) i nie jest przechowywany w repozytorium.
Plik `data/fashion_mnist_split.npz` zawiera indeksy podziału oryginalnego zbioru uczącego (60 000 obrazów):
`train_idx` (54 000) i `val_idx` (6 000), wygenerowane przez `train_test_split(test_size=0.1, random_state=42,
stratify=y)`. Zbiór testowy (10 000) jest oryginalny i używany wyłącznie do oceny końcowej.

## Jak uruchomić

### Regresja logistyczna (i ewentualne ponowne wygenerowanie podziału)

Skrypt pochodzi z notebooka Google Colab; najwygodniej uruchomić go w Colabie. Plik podziału jest już
w repozytorium, więc ponowne generowanie nie jest potrzebne.

```bash
pip install -r requirements.txt
python src/logistic_regression.py
```

### MLP i MobileNetV2 (PyTorch)

Z katalogu głównego repozytorium (polecenia odpowiadające zapisanym wynikom w `results/mlp_mobilenet/`):

```bash
python src/train_fmnist.py --model mlp --hidden 256            --split data/fashion_mnist_split.npz --out-dir results/mlp_mobilenet
python src/train_fmnist.py --model mlp --hidden 256 128        --split data/fashion_mnist_split.npz --out-dir results/mlp_mobilenet
python src/train_fmnist.py --model mlp --hidden 512 256 128    --split data/fashion_mnist_split.npz --out-dir results/mlp_mobilenet
python src/train_fmnist.py --model mobilenet                   --split data/fashion_mnist_split.npz --out-dir results/mlp_mobilenet
python src/train_fmnist.py --model mobilenet --pretrained      --split data/fashion_mnist_split.npz --out-dir results/mlp_mobilenet
```

Ustawienia domyślne: 15 epok, Adam (lr 1e-3), partia 128, ziarno 42, wejście MobileNetV2 32×32×3.
Dane pobierane są do `data/FashionMNIST/` (ten folder jest w `.gitignore`).

### CNN (Keras, Google Colab)

Otwórz `notebooks/cnn_colab_rerun.ipynb` w Google Colab, wybierz *Środowisko wykonawcze → Uruchom wszystko*
i wskaż plik `data/fashion_mnist_split.npz`, gdy pojawi się okno wyboru pliku. Notebook uczy trzy warianty CNN
(12 epok, ziarno 42, zapis wag najlepszej epoki), ocenia je na zbiorze testowym i pobiera archiwum
`cnn_results_all.zip` z plikami JSON, wykresami i wagami (`.keras`). Wagi nie są przechowywane w repozytorium
(`*.keras` jest w `.gitignore`) — można je odtworzyć uruchomieniem notebooka.

### Sprawozdanie

Najprościej wgrać zawartość folderu `report/` do Overleaf. Lokalnie (wymaga pakietu `babel-polish`):

```bash
cd report
pdflatex main.tex && pdflatex main.tex
```

## Środowiska uruchomienia

| Model | Środowisko |
|---|---|
| Regresja logistyczna | Google Colab |
| MLP | CPU (PyTorch) |
| CNN | CPU x86_64, TensorFlow 2.21.0 |
| MobileNetV2 | Apple MPS (PyTorch) |

## Uwagi o wiarygodności wyników

- Wyniki regresji logistycznej (`results/logistic_regression/`) odczytano ze zrzutów ekranu z Colaba; macierz pomyłek
  sumuje się do 1000 w każdym wierszu, a przekątna daje 84,20%.
- Pierwsze uruchomienie bazowej CNN odbyło się bez ustawionego ziarna (test 90,40%); jego zrzuty ekranu są w
  `results/cnn/first_run_unseeded/`. Wyniki w tabeli powyżej pochodzą z ponownego uruchomienia z ziarnem 42.
- Dokładność walidacyjna jest u wszystkich modeli wyższa od testowej o 0,7–1,9 p.p.
- Czasy uczenia nie są porównywalne między modelami (różny sprzęt, liczba epok i definicja czasu).

## Podział pracy

| Wykonawca | Zakres |
|---|---|
| Miłosz Kucza | regresja logistyczna jako punkt odniesienia; implementacja i trening CNN; zestawienie porównawcze |
| Mateusz Potoczny | implementacja i trening MLP; adaptacja i ewaluacja MobileNetV2; wykresy porównawcze |
| Wspólnie | podział danych, interpretacja eksperymentów, dokumentacja końcowa, repozytorium i prezentacja |
