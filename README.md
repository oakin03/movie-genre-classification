# Movie Genre Classification with a Manual Complement Naive Bayes

Predicts a movie's genre from its plot summary using a **Complement Naive Bayes classifier implemented from scratch with NumPy**, without scikit-learn's model.
The same pipeline is evaluated on two datasets: Wikipedia movie plots and IMDb (MPST) plot synopses.

## Approach
1. **Genre selection:** keep the first genre of each movie and the 6 most frequent genres
2. **Balancing:** oversample every genre to the size of the largest one
3. **Features:** bag of words with unigrams and bigrams (`CountVectorizer`, 10,000 features, English stop words removed)
4. **Model:** `ManualComplementNB`. For each genre, word probabilities are estimated from all *other* genres (the complement) with Laplace smoothing. This makes the classifier more robust to class imbalance than standard Multinomial NB
5. **Evaluation:** stratified 70/30 split, weighted accuracy / precision / recall / F1, confusion matrix, training vs prediction time

## Results
Recorded in the notebook:

| Dataset | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Wikipedia Movie Plots | 0.680 | 0.689 | 0.680 | 0.663 |
| IMDb (MPST) | **0.779** | **0.773** | **0.779** | **0.771** |

## Data
The notebook expects two preprocessed CSV files with the columns `Plot_Cleaned` (cleaned plot text) and `Genre_Clean` (comma-separated genres):

```
data/
├── wiki_processed.csv   from Wikipedia Movie Plots
└── imdb_processed.csv   from MPST: Movie Plot Synopses with Tags
```

Raw sources (Kaggle): [Wikipedia Movie Plots](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots) and
[MPST: Movie Plot Synopses with Tags](https://www.kaggle.com/datasets/cryptexcode/mpst-movie-plot-synopses-with-tags).

## Getting started
```bash
pip install -r requirements.txt
jupyter notebook notebooks/movie_genre_complement_naive_bayes.ipynb
```

---

# Elle Yazılmış Complement Naive Bayes ile Film Türü Sınıflandırma

Bir filmin türünü konu özetinden tahmin ediyor. scikit-learn'ün hazır modeli yerine **NumPy ile sıfırdan yazılmış bir Complement Naive Bayes sınıflandırıcısı** kullanılıyor.
Aynı akış iki veri setinde değerlendirildi: Wikipedia film konuları ve IMDb (MPST) konu özetleri.

## Yöntem
1. **Tür seçimi:** her filmin ilk türü alınıyor ve en sık görülen 6 tür tutuluyor
2. **Dengeleme:** tüm türler en kalabalık türün boyutuna kadar çoğaltılıyor
3. **Öznitelikler:** tekli ve ikili kelime gruplarından (unigram ve bigram) oluşan kelime torbası (`CountVectorizer`, 10.000 öznitelik, İngilizce stop word'ler çıkarılmış)
4. **Model:** `ManualComplementNB`. Her tür için kelime olasılıkları diğer tüm türlerden (tümleyen) Laplace düzeltmesiyle hesaplanıyor. Bu sayede sınıf dengesizliğine standart Multinomial NB'den daha dayanıklı
5. **Değerlendirme:** katmanlı %70/%30 bölme, ağırlıklı doğruluk / precision / recall / F1, karmaşıklık matrisi, eğitim ve tahmin süreleri

## Sonuçlar
| Veri seti | Doğruluk | F1 |
|---|---|---|
| Wikipedia Movie Plots | 0,680 | 0,663 |
| IMDb (MPST) | **0,779** | **0,771** |

## Veri
Notebook, `Plot_Cleaned` ve `Genre_Clean` sütunlarını içeren iki ön işlenmiş CSV dosyası bekliyor (`data/wiki_processed.csv` ve `data/imdb_processed.csv`). Ham veri kaynakları yukarıdaki Kaggle bağlantılarında.

## Çalıştırma
```bash
pip install -r requirements.txt
jupyter notebook notebooks/movie_genre_complement_naive_bayes.ipynb
```
