# MNIST El Yazısı Rakam Tanıma — Evrişimli Sinir Ağı (CNN) & Canlı Demo

**[Canlı CNN demosunu aç](https://omerfgenc.github.io/cnn_with_mnist/)**

Bu proje, **MNIST** el yazısı rakam veri seti (`0–9`) üzerinde sıfırdan bir **Evrişimli Sinir Ağı (Convolutional Neural Network — CNN)** tasarlayıp eğitmeyi ve eğitilen `mnist_cnn_best.keras` modelini modern bir web arayüzüyle **GitHub Pages** üzerinden canlıya almayı amaçlar.

---

## İçindekiler

1. [Evrişimli Sinir Ağı (CNN) Nedir?](#1-evrişimli-sinir-ağı-cnn-nedir)
2. [Tasarlanan CNN Mimarisi (`cnn.py`)](#2-tasarlanan-cnn-mimarisi-cnnpy)
3. [Eğitim Stratejisi ve Callback'ler](#3-eğitim-stratejisi-ve-callbackler)
4. [Öğrenilmiş Evrişim Filtreleri](#4-öğrenilmiş-evrişim-filtreleri)
5. [Canlı Web Arayüzü & GitHub Pages](#5-canlı-web-arayüzü--github-pages)
6. [Yerelde Çalıştırma](#6-yerelde-çalıştırma)
7. [Proje Dosya Yapısı](#7-proje-dosya-yapısı)

---

## 1. Evrişimli Sinir Ağı (CNN) Nedir?

Klasik **ANN (MLP)** modelleri `28×28` piksellik görüntüyü tek boyutlu (`784`) vektöre düzleştirerek uzamsal komşuluk bilgisini kaybeder. **CNN** ise görüntüyü 2 boyutlu matris (`28×28×1`) olarak işler ve küçük filtrelerle (**kernel**) kenar, köşe, kıvrım gibi yerel görsel örüntüleri doğrudan öğrenir:

- **`Conv2D (3×3, padding="same")`:** Görüntü üzerinde kayan `3×3` filtrelerle özellik haritaları (feature maps) çıkarır.
- **`BatchNormalization`:** Ara katman çıktılarını normalize ederek eğitimi hızlandırır ve kararlı hale getirir. (Tarayıcı çıkarımı için çıkarım zamanında ağırlıklarla birleştirilmiştir.)
- **`MaxPooling2D (2×2)`:** Uzamsal boyutu yarıya indirerek (`28×28 → 14×14 → 7×7`) hesaplama maliyetini düşürür ve küçük kaymalara karşı dayanıklılık sağlar.
- **`Dropout`:** Eğitim sırasında rastgele nöronları kapatarak aşırı öğrenmeyi (**Overfitting**) önler.

---

## 2. Tasarlanan CNN Mimarisi (`cnn.py`)

![MNIST CNN Mimarisi](assets/cnn_architecture.png)

| Katman Bloğu | Katmanlar | Çıkış Boyutu | Toplam Parametre |
| :--- | :--- | :--- | :--- |
| **Girdi** | `Input((28, 28, 1))` | `(28, 28, 1)` | `0` |
| **Blok 1 (Conv)** | `Conv2D(32, 3×3)` + `BN` + `ReLU` ×2 | `(28, 28, 32)` | `9,824` |
| **Havuzlama 1** | `MaxPooling2D(2×2)` + `Dropout(0.25)` | `(14, 14, 32)` | `0` |
| **Blok 2 (Conv)** | `Conv2D(64, 3×3)` + `BN` + `ReLU` ×2 | `(14, 14, 64)` | `55,936` |
| **Havuzlama 2** | `MaxPooling2D(2×2)` + `Dropout(0.25)` | `(7, 7, 64)` | `0` |
| **Düzleştirme** | `Flatten()` | `(3136,)` | `0` |
| **Sınıflandırıcı** | `Dense(128)` + `BN` + `ReLU` + `Dropout(0.4)` | `(128,)` | `402,048` |
| **Çıkış** | `Dense(10, activation="softmax")` | `(10,)` | `1,290` |
| **Toplam** | — | — | **`469,098` toplam (`468,458` eğitilebilir)** |

---

## 3. Eğitim Stratejisi ve Callback'ler

Model `epochs=30`, `batch_size=128`, `validation_split=0.1` ve `adam` optimizer (`sparse_categorical_crossentropy` kayıp fonksiyonu) ile eğitilmiştir:

- **`ModelCheckpoint("mnist_cnn_best.keras")`:** En düşük `val_loss` değerine sahip en iyi ağırlıkları kaydeder.
- **`EarlyStopping(patience=5, restore_best_weights=True)`:** Doğrulama kaybı 5 epoch boyunca iyileşmezse eğitimi durdurur.
- **`ReduceLROnPlateau(factor=0.5, patience=2)`:** Doğrulama kaybı plato yaptığında öğrenme oranını yarıya düşürür.

Eğitim sonrasında `cnn.py` betiği doğruluk/kayıp grafiklerini çizer ve etkileşimli **Tkinter** masaüstü çizim uygulamasını açar.

---

## 4. Öğrenilmiş Evrişim Filtreleri

Aşağıda `mnist_cnn_best.keras` modelinin ilk `Conv2D(32)` katmanında öğrendiği `3×3` kenar ve doku filtreleri görülmektedir:

![Öğrenilmiş CNN Filtreleri](assets/learned_filters.png)

---

## 5. Canlı Web Arayüzü & GitHub Pages

Eğitilen `mnist_cnn_best.keras` modelinin ağırlıkları (BatchNormalization katmanları çıkarım için birleştirilerek) [weights.json](weights.json) dosyasına aktarılmıştır. [index.html](index.html) bu ağırlıkları doğrudan tarayıcıda saf JavaScript (`Conv2D → ReLU → MaxPool → Dense → Softmax`) ile çalıştırır; böylece hiçbir sunucu gerekmeden **GitHub Pages** üzerinden canlıya alınabilir.

### Çizim ve inceleme

Kare alana bir rakam çizin. Fare düğmesini bıraktığınızda veya kalemi kaldırdığınızda en olası üç rakam çizim alanının üzerinde alt alta sıralanır. Her rakamın olasılığı bir çubuk ve yüzdeyle gösterilir. **Temizle** ile yeni bir rakama başlayabilirsiniz. Çizimin altında test doğruluğu, test kaybı ve toplam parametre sayısı yer alır.

- **Veri setini gör** penceresi 10.000 MNIST test görselini sayfa başına 60 örnekle gösterir. Rakama göre filtreleyebilir ve seçtiğiniz örneği özgün piksel değerleriyle modelde deneyebilirsiniz.
- **Model mimarisi** penceresinde bir aşamayı seçerek işlevini, giriş ve çıkış boyutlarını ve parametre sayısını görebilirsiniz. Şekiller temsilîdir.

Arayüz `assets/app.js`, `assets/style.css`, `assets/architecture.js` ve `assets/model.js` dosyalarını kullanır. `assets/mnist-test.bin`, Keras MNIST test kümesinin gzip ile sıkıştırılmış kopyasıdır. İlk 10.000 bayt sınıf etiketlerini, devamındaki 10.000 × 784 bayt aynı sıradaki piksel değerlerini içerir. Dosya güncel tarayıcılarda `DecompressionStream` ile açılır. Yazı tipi Inter, [SIL OFL lisansıyla](assets/Inter-LICENSE.txt) yerelde sunulur.

---

## 6. Yerelde Çalıştırma

### Statik Web Arayüzü (GitHub Pages Modu)

```bash
python3 -m http.server 8000
```

Tarayıcıdan `http://127.0.0.1:8000` adresini açarak çizim yapabilirsiniz.

### FastAPI Sunucu Modu (`app.py`)

```bash
pip install -r requirements.txt
python3 app.py
```

---

## 7. Proje Dosya Yapısı

```text
CNN_with_mnist/
├── cnn.py                  # CNN model eğitimi, grafikler ve Tkinter masaüstü uygulaması
├── mnist_cnn_best.keras    # Eğitimden kaydedilen en iyi Keras CNN modeli
├── weights.json            # Tarayıcıda sıfır-sunucu tahmin için birleştirilmiş CNN ağırlıkları
├── index.html              # GitHub Pages uyumlu çizim ve gerçek zamanlı CNN tahmin arayüzü
├── app.py                  # Opsiyonel FastAPI backend sunucusu
├── requirements.txt        # FastAPI sunucusu için Python bağımlılıkları
├── assets/                 # Arayüz kodu, MNIST test verisi, yazı tipi ve diyagramlar
└── .gitignore
```
