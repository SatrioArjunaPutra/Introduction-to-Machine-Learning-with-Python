# Introduction to Machine Learning with Python

Reproduksi kode, ringkasan, dan penjelasan teori dari buku **_Introduction to Machine Learning with Python — A Guide for Data Scientists_** karya **Andreas C. Müller & Sarah Guido** (O'Reilly, 2016).

Repositori ini dibuat sebagai **Tugas 2 (Enrichment for Deep Learning Classes)** — *Code Reproduction + Theoretical Deep-Dive*. Setiap bab buku direproduksi dalam satu Jupyter Notebook yang berisi:

1. **Ringkasan bab** di awal notebook.
2. **Kode dari buku** yang dijalankan ulang dengan pustaka versi terbaru (semua output tersimpan di notebook).
3. **Penjelasan teori** untuk setiap konsep (rumus, intuisi, kelebihan/kekurangan algoritma).
4. **Interpretasi hasil** setelah sel-sel penting, termasuk penjelasan bila hasil berbeda dari buku.
5. **Kesimpulan bab** di akhir notebook.

| | |
|---|---|
| **Nama** | Satrio ArjunaPutra |
| **NIM** | 101032330178 |
| **GitHub** | [SatrioArjunaPutra](https://github.com/SatrioArjunaPutra) |

---

## Daftar Isi

| No | Notebook | Topik |
|---|---|---|
| 1 | [01_introduction.ipynb](01_introduction.ipynb) | Pengantar ML, pustaka Python, aplikasi pertama (klasifikasi iris) |
| 2 | [02_supervised_learning.ipynb](02_supervised_learning.ipynb) | k-NN, model linear, Naive Bayes, decision tree, ensemble, SVM, neural network |
| 3 | [03_unsupervised_learning_and_preprocessing.ipynb](03_unsupervised_learning_and_preprocessing.ipynb) | Scaling, PCA, NMF, t-SNE, k-Means, agglomerative, DBSCAN |
| 4 | [04_representing_data_and_engineering_features.ipynb](04_representing_data_and_engineering_features.ipynb) | One-hot encoding, binning, polinomial, transformasi, seleksi fitur |
| 5 | [05_model_evaluation_and_improvement.ipynb](05_model_evaluation_and_improvement.ipynb) | Cross-validation, grid search, metrik evaluasi |
| 6 | [06_algorithm_chains_and_pipelines.ipynb](06_algorithm_chains_and_pipelines.ipynb) | Pipeline, grid search pada pipeline, data leakage |
| 7 | [07_working_with_text_data.ipynb](07_working_with_text_data.ipynb) | Bag-of-words, tf-idf, n-grams, lemmatization, LDA |
| 8 | [08_wrapping_up.ipynb](08_wrapping_up.ipynb) | Menyelesaikan masalah ML end-to-end, estimator kustom, langkah selanjutnya |

---

## Ringkasan Setiap Bab

### Chapter 1 — Introduction
Menjelaskan apa itu machine learning dan mengapa lebih unggul daripada aturan *if/else* buatan tangan, perbedaan **supervised** (ada label) dan **unsupervised** (tanpa label), serta pentingnya memahami data dan pertanyaan yang ingin dijawab. Bab ini memperkenalkan ekosistem Python ilmiah (NumPy, SciPy, matplotlib, pandas, scikit-learn, mglearn) dan membangun aplikasi lengkap pertama: klasifikasi spesies bunga **iris** dengan **k-Nearest Neighbors** — memuat data, memisahkan *training/test set*, visualisasi *scatter matrix*, melatih model (`fit`), memprediksi (`predict`), dan mengevaluasi akurasi (`score`, ~97%).

### Chapter 2 — Supervised Learning
Bab inti buku. Dimulai dengan konsep **klasifikasi vs regresi** dan **generalisasi, overfitting, underfitting** (trade-off kompleksitas model). Kemudian membahas algoritma supervised utama beserta cara kerja, parameter, kelebihan, dan kekurangannya:
- **k-NN** (klasifikasi & regresi, metrik $R^2$),
- **Model linear** — OLS, **Ridge** (L2), **Lasso** (L1), **Logistic Regression**, **Linear SVM**, one-vs-rest,
- **Naive Bayes** (Gaussian, Bernoulli, Multinomial),
- **Decision Tree** (impurity, pruning, feature importance, keterbatasan ekstrapolasi),
- **Ensemble**: **Random Forest** dan **Gradient Boosting**,
- **Kernel SVM** (kernel trick, RBF, parameter `C` & `gamma`, pentingnya scaling),
- **Neural Network / MLP** (fungsi aktivasi, hidden layer, regularisasi `alpha`).

Ditutup dengan **estimasi ketidakpastian** (`decision_function`, `predict_proba`) dan tabel panduan memilih model.

### Chapter 3 — Unsupervised Learning and Preprocessing
Membahas **preprocessing** (`StandardScaler`, `RobustScaler`, `MinMaxScaler`, `Normalizer`) dan aturan menskalakan data latih & uji dengan cara yang sama. Lalu **dimensionality reduction & feature extraction**: **PCA** (visualisasi data kanker, *eigenfaces* untuk pengenalan wajah LFW), **NMF** (komponen non-negatif, pemisahan sinyal), dan **t-SNE** (visualisasi digit). Bagian kedua membahas **clustering**: **k-Means** (beserta kegagalannya dan pandangan *vector quantization*), **Agglomerative Clustering** (dendrogram), dan **DBSCAN** (cluster berbentuk bebas, deteksi noise), serta evaluasi clustering dengan **ARI** dan **silhouette score**, diakhiri perbandingan ketiga algoritma pada dataset wajah.

### Chapter 4 — Representing Data and Engineering Features
Membahas cara merepresentasikan data agar model bekerja optimal (*feature engineering*): **one-hot encoding** untuk fitur kategorikal (dataset Adult/Census), **binning** untuk model linear, fitur **interaksi & polinomial** (`PolynomialFeatures`), **transformasi nonlinear univariat** (log untuk data hitungan), serta **seleksi fitur otomatis** — univariat (`SelectPercentile`), berbasis model (`SelectFromModel`), dan iteratif (`RFE`). Studi kasus **Citi Bike** memperlihatkan kekuatan **pengetahuan domain**: mengganti timestamp mentah dengan fitur jam & hari menaikkan $R^2$ dari −0.04 menjadi 0.85.

### Chapter 5 — Model Evaluation and Improvement
Membahas evaluasi dan penyetelan model secara benar. **Cross-validation** (k-fold, stratified, leave-one-out, shuffle-split, GroupKFold); **grid search** dengan pemisahan training/validation/test, `GridSearchCV`, visualisasi hasil, grid non-rektangular, dan **nested cross-validation**. Bagian metrik membahas jebakan akurasi pada **data tidak seimbang**, **confusion matrix**, **precision, recall, F1**, pengaturan **threshold**, **precision-recall curve**, **ROC curve & AUC**, metrik multikelas (micro/macro), metrik regresi, dan penggunaan parameter `scoring` dalam model selection.

### Chapter 6 — Algorithm Chains and Pipelines
Memperkenalkan `Pipeline` untuk merangkai preprocessing dan model menjadi satu estimator. Menunjukkan bahaya **kebocoran informasi (data leakage)** bila preprocessing dilakukan di luar cross-validation — pada data acak murni skor palsu mencapai $R^2$ 0.91, sedangkan dengan pipeline hasil yang benar adalah −0.25. Membahas sintaks `step__param`, `make_pipeline`, `named_steps`, grid search atas parameter preprocessing (derajat polinomial + `alpha` Ridge), hingga grid search untuk **memilih model terbaik** (SVC vs Random Forest).

### Chapter 7 — Working with Text Data
Membahas pemrosesan teks dengan studi kasus **analisis sentimen review film IMDb**. Representasi **bag-of-words** (`CountVectorizer`), pembersihan vocabulary (`min_df`, **stopwords**), pembobotan **tf-idf**, interpretasi koefisien model, **n-grams** untuk menangkap urutan kata, normalisasi kata dengan **stemming** (NLTK) dan **lemmatization** (spaCy), serta **topic modeling** dengan **Latent Dirichlet Allocation (LDA)**.

### Chapter 8 — Wrapping Up
Bab penutup tanpa algoritma baru: cara **mendekati masalah ML** dari pertanyaan dan metrik bisnis, **humans in the loop**, membawa model **dari prototipe ke produksi**, **pengujian sistem produksi** (A/B testing), cara **membuat estimator sendiri** yang kompatibel dengan scikit-learn (`BaseEstimator`, `TransformerMixin`), serta rekomendasi untuk belajar lebih lanjut (teori, framework lain, ranking & recommender, probabilistic programming, deep learning, data besar, Kaggle/OpenML).

---

## Lingkungan & Cara Menjalankan

Notebook dijalankan ulang dengan **Python 3.12** dan pustaka versi terbaru:

| Pustaka | Versi |
|---|---|
| scikit-learn | 1.9.1 |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |
| mglearn | 0.2.0 |
| spaCy / NLTK (Bab 7) | 3.8.21 / 3.10.4 |

```bash
git clone https://github.com/SatrioArjunaPutra/Introduction-to-Machine-Learning-with-Python.git
cd Introduction-to-Machine-Learning-with-Python
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # hanya untuk Bab 7
jupyter notebook
```

**Dataset:** sebagian besar dataset sudah tersedia di scikit-learn atau di dalam paket `mglearn` (adult, ram_price, citibike). Dataset wajah **LFW** (Bab 3) diunduh otomatis oleh `fetch_lfw_people`, dan dataset **IMDb** (Bab 7, ~80 MB) diunduh otomatis oleh sel setup di notebook ke folder `data/` (tidak ikut di-commit).

---

## Penyesuaian terhadap Pustaka Modern

Buku ditulis untuk scikit-learn 0.18 (2016). Agar seluruh kode berjalan, dilakukan penyesuaian berikut (setiap perubahan diberi komentar di sel terkait):

| Masalah di kode buku | Penyesuaian |
|---|---|
| `load_boston` dihapus (scikit-learn 1.2) | memakai `mglearn.datasets.load_boston()` |
| `get_feature_names()` | `get_feature_names_out()` |
| `pd.scatter_matrix`, `DataFrame.ix` | `pd.plotting.scatter_matrix`, `.loc` |
| `MLPClassifier(algorithm='l-bfgs')` | `solver='lbfgs'` |
| `OneHotEncoder(sparse=False)` | `sparse_output=False` |
| `LatentDirichletAllocation(n_topics=)` | `n_components=` |
| `StratifiedShuffleSplit(n_iter=)` | `n_splits=` |
| `sklearn.metrics.scorer.SCORERS` | `get_scorer_names()` |
| `np.bool`, `Axes3D(fig)` | `bool`, `fig.add_subplot(projection="3d")` |
| `LogisticRegression(penalty="l1")` | ditambah `solver="liblinear"` |
| `make_blobs(n_samples=tuple, centers=2)` | `centers=None` (hasil acak identik) |
| Visualisasi berbasis **Graphviz** (pohon, diagram jaringan) | `sklearn.tree.plot_tree`, `export_text`, dan diagram matplotlib buatan sendiri |
| `mglearn.tools.heatmap`, `plot_kmeans_faces` tidak kompatibel | diberi patch / ditulis ulang di notebook |
| spaCy versi lama (`spacy.load('en')`, `tokens_from_list`) | `en_core_web_sm` dan `spacy.tokens.Doc` |
| `!tree`, `strftime("%s")` (tidak jalan di Windows) | diganti kode Python |

Beberapa angka berbeda dari buku karena **perubahan nilai default** (mis. `SVC(gamma="scale")`, solver `lbfgs` pada LogisticRegression, `cv=5`, `DummyClassifier(strategy="prior")`). Perbedaan tersebut dijelaskan langsung di notebook, dan bila relevan ditambahkan sel yang mereproduksi perilaku asli buku.

---

## Referensi

- Müller, A. C., & Guido, S. (2016). *Introduction to Machine Learning with Python: A Guide for Data Scientists*. O'Reilly Media.
- Kode asli penulis: [amueller/introduction_to_ml_with_python](https://github.com/amueller/introduction_to_ml_with_python)
- Dokumentasi scikit-learn: <https://scikit-learn.org/stable/>
- Maas, A. L. dkk. (2011). *Learning Word Vectors for Sentiment Analysis* (dataset IMDb).
- Huang, G. B. dkk. (2007). *Labeled Faces in the Wild* (dataset LFW).

Penjelasan teori disusun dengan bantuan LLM sebagaimana diizinkan dalam ketentuan tugas, lalu disesuaikan dengan hasil eksekusi kode.
