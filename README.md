# BankNoteID – Sistem Identifikasi Keaslian Uang Kertas Menggunakan K-Nearest Neighbors (KNN)

Tugas Besar Kecerdasan Buatan, Semester Ganjil 2026/2027 — Opsi 1: Pengenalan Pola berbasis Pembelajaran Mesin (klasifikasi k-NN).

## Isi repository
| File | Fungsi |
|---|---|
| `BankNoteID_KNN_v3.ipynb` | Program utama: EDA, preprocessing, pemilihan K dengan cross-validation, baseline, evaluasi, validasi tambahan, analisis prediksi salah, set mini verifikasi manual |
| `BankNote_Authentication.csv` | Dataset Banknote Authentication (UCI Machine Learning Repository), 1.372 sampel, 4 fitur, 2 kelas |
| `mini_set.csv` | Set mini (8 data latih + 3 data uji) untuk perhitungan manual (dibuat otomatis oleh notebook bagian 9) |
| `perhitungan_manual/` | Hasil perhitungan manual k-NN oleh kelompok (pindaian PDF / spreadsheet) |

## Library
Python 3.10+, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Cara menjalankan
**Google Colab**
1. Buka colab.research.google.com → File → Upload notebook → pilih `BankNoteID_KNN_v3.ipynb`.
2. Runtime → Run all.
3. Saat muncul tombol *Choose Files* di bagian 2, pilih `BankNote_Authentication.csv`.

**Lokal (Jupyter / VS Code)**
1. Letakkan `BankNoteID_KNN_v3.ipynb` dan `BankNote_Authentication.csv` di folder yang sama.
2. Jalankan semua sel (Run All). Notebook otomatis membaca CSV dari folder yang sama.

## Reproduksibilitas
- `RANDOM_STATE = 42` untuk pembagian data latih/uji (80:20, stratified) dan 5-fold CV pemilihan K.
- `random_state=0` untuk repeated stratified k-fold (5 fold × 10 pengulangan) dan uji noise.
- Dengan seed tersebut, hasil yang diharapkan: 24 duplikat dihapus (1.372 → 1.348 data), K terbaik = 3, akurasi data uji 100%, akurasi repeated CV ≈ 99,8%.

## Implementasi sendiri vs library
- **Library (scikit-learn):** StandardScaler, KNeighborsClassifier, GridSearchCV, cross-validation, metrik evaluasi, DummyClassifier (baseline).
- **Implementasi sendiri:** fungsi `euclidean()` dan `knn_manual()` di bagian 9, dipakai untuk memverifikasi hasil scikit-learn dan perhitungan manual pada set mini.
