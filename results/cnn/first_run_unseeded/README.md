# Pierwsze uruchomienie CNN (bez ziarna losowego)

Zrzuty ekranu z pierwszego uruchomienia bazowej CNN i wariantów z Dropout w Google Colab. Pierwsze uruchomienie bazowej
CNN nie miało ustawionego ziarna losowego (dokładność testowa 90,40%, odczytana z macierzy pomyłek). Wyniki ostateczne
pochodzą z ponownego uruchomienia z ziarnem 42 (`../*_results.json`); zrzuty zachowano dla przejrzystości i do
porównania zmienności między uruchomieniami (sprawozdanie, podrozdział 5.3.2).

| Plik | Zawartość |
|---|---|
| `cnn_first_run_model_summary.png` | `model.summary()` bazowej CNN (225 034 parametrów) |
| `cnn_first_run_split_shapes.png` | wczytanie podziału danych (54 000 / 6 000 / 10 000) |
| `cnn_first_run_learning_curves.png` | krzywe uczenia bazowej CNN |
| `cnn_first_run_confusion_matrix.png` | macierz pomyłek bazowej CNN na zbiorze testowym |
| `cnn_dropout_larger_first_run_log.png` | log uczenia wariantów z Dropout (32/64 i 64/128) |
