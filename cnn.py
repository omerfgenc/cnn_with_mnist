# %% Kütüphaneler

import os
import json
import numpy as np
import matplotlib.pyplot as plt

from keras.datasets import mnist
from keras.models import Sequential, load_model

from keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Activation,
    Dropout,
    Flatten,
    Dense
)

from keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# %% Veri setinin yüklenmesi

np.random.seed(12)

(x_train, y_train), (x_test, y_test) = mnist.load_data()


# %% Veri ön işleme

# Görüntüleri 0-1 aralığına getiriyoruz.

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# CNN için kanal boyutu ekliyoruz.
# Yeni boyut: (60000, 28, 28, 1)

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# Eğitim ve doğrulama verisinin dengeli ayrılması için karıştırıyoruz.

indices = np.random.permutation(len(x_train))

x_train = x_train[indices]
y_train = y_train[indices]


# %% CNN modelinin oluşturulması

model = Sequential([

    Input(shape=(28, 28, 1)),

    # Birinci convolution katmanı
    Conv2D(32, kernel_size=(3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),

    Conv2D(32, kernel_size=(3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),

    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    # İkinci convolution katmanı
    Conv2D(64, kernel_size=(3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),

    Conv2D(64, kernel_size=(3, 3), padding="same"),
    BatchNormalization(),
    Activation("relu"),

    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    # Sınıflandırma katmanları
    Flatten(),

    Dense(128),
    BatchNormalization(),
    Activation("relu"),

    Dropout(0.4),

    Dense(10, activation="softmax")

])


# %% Model özeti

model.summary()


# %% Modelin derlenmesi

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# %% Callback tanımlamaları

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

MODEL_PATH = os.path.join(BASE_DIR, "mnist_cnn_best.keras")


# En iyi modelin kaydedilmesi

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)


# Gelişme durduğunda eğitimin durdurulması

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)


# Öğrenme oranının otomatik ayarlanması

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)


# %% Modelin eğitilmesi

history = model.fit(
    x_train,
    y_train,
    epochs=30,
    batch_size=128,
    validation_split=0.1,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],
    verbose=1
)


# %% En iyi modelin yüklenmesi

best_model = load_model(MODEL_PATH)


# %% Test verisi üzerinde değerlendirme

test_loss, test_accuracy = best_model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")


# %% Eğitim grafiklerinin çizdirilmesi ve kaydedilmesi

plt.figure(figsize=(12, 5))

# Accuracy grafiği

plt.subplot(1, 2, 1)

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()


# Loss grafiği

plt.subplot(1, 2, 2)

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "cnn_training_curves.png"), dpi=150, bbox_inches="tight")
plt.show()


# %% Confusion Matrix, Classification Report ve sonuçların kaydedilmesi

# Tahminler (y_test zaten 0-9 arası etiket olduğu için direkt kullanılır)
y_pred_probs = best_model.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Confusion Matrix grafiği
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
disp.plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Confusion Matrix - CNN on MNIST")
plt.savefig(os.path.join(BASE_DIR, "cnn_confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.show()

# Classification Report
report = classification_report(
    y_test,
    y_pred,
    target_names=[str(i) for i in range(10)],
    digits=4
)
print("\nClassification Report:\n", report)

# Test skorları ve Classification Report'u .txt olarak kaydetme
metrics_path = os.path.join(BASE_DIR, "cnn_evaluation_report.txt")
with open(metrics_path, "w", encoding="utf-8") as f:
    f.write(f"Test Loss: {test_loss:.6f}\n")
    f.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# Eğitim geçmişini (.json) kaydetme
with open(os.path.join(BASE_DIR, "cnn_history.json"), "w", encoding="utf-8") as f:
    json.dump(history.history, f, indent=2)


# GitHub Pages / tarayıcı çıkarımı için weights.json dışa aktarımı
def _fuse_batch_norm(w, b, bn_layer):
    """Conv2D veya Dense ağırlıklarını hemen ardından gelen BatchNormalization ile birleştirir."""
    gamma, beta, moving_mean, moving_variance = bn_layer.get_weights()
    scale = gamma / np.sqrt(moving_variance + bn_layer.epsilon)
    w_fused = w * scale
    b_fused = beta + (b - moving_mean) * scale
    return w_fused, b_fused


def export_cnn_weights_to_json(keras_model, output_path):
    """En iyi CNN modelinin ağırlıklarını (BN birleştirilmiş) weights.json formatında kaydeder."""
    weights_data = {}
    conv_idx = 0
    dense_idx = 0
    layers = keras_model.layers

    for i, layer in enumerate(layers):
        if isinstance(layer, Conv2D):
            conv_idx += 1
            key = f"conv{conv_idx}"
        elif isinstance(layer, Dense):
            dense_idx += 1
            key = f"dense{dense_idx}"
        else:
            continue

        w, b = layer.get_weights()
        if i + 1 < len(layers) and isinstance(layers[i + 1], BatchNormalization):
            w, b = _fuse_batch_norm(w, b, layers[i + 1])

        weights_data[key] = {
            "shape": list(w.shape),
            "W": w.reshape(-1).tolist(),
            "b": b.tolist(),
        }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(weights_data, f, separators=(",", ":"))


weights_json_path = os.path.join(BASE_DIR, "weights.json")
export_cnn_weights_to_json(best_model, weights_json_path)
print(f"Tarayıcı ağırlıkları güncellendi: {weights_json_path}")

print(f"\nTüm dosyalar şu dizine kaydedildi: {BASE_DIR}")


# %% Kütüphaneler

import os
import tkinter as tk
import numpy as np

from PIL import Image, ImageDraw
from keras.models import load_model


# %% Modelin yüklenmesi

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

# Önce CNN modelini, bulamazsa ANN modelini yükle.
MODEL_CANDIDATES = [
    "mnist_cnn_best.keras",
    "ann_best_model.keras"
]

MODEL_PATH = None

for file_name in MODEL_CANDIDATES:
    candidate = os.path.join(BASE_DIR, file_name)

    if os.path.isfile(candidate):
        MODEL_PATH = candidate
        break

if MODEL_PATH is None:
    raise FileNotFoundError(
        "Model dosyası bulunamadı!\n"
        "mnist_cnn_best.keras veya ann_best_model.keras "
        "dosyasını Python dosyanızla aynı klasöre koyun."
    )

model = load_model(MODEL_PATH)

print("Yüklenen model:", MODEL_PATH)
print("Model giriş boyutu:", model.input_shape)


# %% Arayüz ayarları

CANVAS_SIZE = 280
BRUSH_SIZE = 18

IMAGE_SIZE = 28


# %% Rakam tahmin uygulaması

class DigitPredictorApp:

    def __init__(self, root):

        self.root = root

        self.root.title("MNIST - Yapay Zeka Rakam Tanıma")
        self.root.resizable(False, False)

        self.root.configure(bg="#f4f6f8")

        # Ana çerçeve
        main_frame = tk.Frame(
            root,
            padx=20,
            pady=20,
            bg="#f4f6f8"
        )

        main_frame.pack()

        # --------------------------------
        # SOL PANEL - ÇİZİM ALANI
        # --------------------------------

        left_frame = tk.Frame(
            main_frame,
            bg="#f4f6f8"
        )

        left_frame.pack(side=tk.LEFT, padx=(0, 25))

        tk.Label(
            left_frame,
            text="Bir rakam çizin (0-9)",
            font=("Arial", 13, "bold"),
            bg="#f4f6f8"
        ).pack(pady=(0, 10))

        self.canvas = tk.Canvas(
            left_frame,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="cross",
            highlightthickness=2,
            highlightbackground="#444444"
        )

        self.canvas.pack()

        # PIL görüntüsü
        self.image = Image.new(
            "L",
            (CANVAS_SIZE, CANVAS_SIZE),
            color=0
        )

        self.draw = ImageDraw.Draw(self.image)

        # Fare koordinatları
        self.last_x = None
        self.last_y = None

        # Fare olayları
        self.canvas.bind(
            "<Button-1>",
            self.start_draw
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.paint
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.stop_draw
        )

        # --------------------------------
        # BUTONLAR
        # --------------------------------

        button_frame = tk.Frame(
            left_frame,
            bg="#f4f6f8"
        )

        button_frame.pack(pady=15)

        tk.Button(
            button_frame,
            text="Tahmin Et",
            command=self.predict_digit,
            bg="#2e7d32",
            fg="white",
            activebackground="#1b5e20",
            font=("Arial", 11, "bold"),
            width=13,
            height=2,
            cursor="hand2"
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            button_frame,
            text="Temizle",
            command=self.clear_canvas,
            bg="#c62828",
            fg="white",
            activebackground="#8e0000",
            font=("Arial", 11, "bold"),
            width=13,
            height=2,
            cursor="hand2"
        ).pack(side=tk.LEFT, padx=5)

        # --------------------------------
        # SAĞ PANEL - TAHMİNLER
        # --------------------------------

        right_frame = tk.Frame(
            main_frame,
            bg="#f4f6f8",
            width=230
        )

        right_frame.pack(
            side=tk.RIGHT,
            fill=tk.Y
        )

        tk.Label(
            right_frame,
            text="TAHMİN SONUÇLARI",
            font=("Arial", 13, "bold"),
            bg="#f4f6f8",
            fg="#263238"
        ).pack(pady=(0, 20))

        self.result_labels = []

        for i in range(3):

            lbl = tk.Label(
                right_frame,
                text=f"{i+1}.  —",
                font=(
                    "Consolas",
                    14,
                    "bold" if i == 0 else "normal"
                ),
                fg="#1565c0" if i == 0 else "#424242",
                bg="white",
                anchor="w",
                width=19,
                padx=10,
                pady=12,
                relief=tk.GROOVE,
                bd=1
            )

            lbl.pack(pady=7)

            self.result_labels.append(lbl)

        # Bilgilendirme
        tk.Label(
            right_frame,
            text="Model: " +
            ("CNN" if len(model.input_shape) == 4 else "ANN"),
            font=("Arial", 10, "bold"),
            bg="#f4f6f8",
            fg="#546e7a"
        ).pack(pady=(20, 5))

        tk.Label(
            right_frame,
            text="Tahmin için rakamı çizin\nveya Tahmin Et'e basın.",
            font=("Arial", 9),
            bg="#f4f6f8",
            fg="#607d8b",
            justify=tk.CENTER
        ).pack(pady=5)


    # --------------------------------
    # ÇİZİME BAŞLAMA
    # --------------------------------

    def start_draw(self, event):

        self.last_x = event.x
        self.last_y = event.y

        r = BRUSH_SIZE // 2

        # Tek tıklamayla nokta çizilmesini sağla.
        self.canvas.create_oval(
            event.x-r,
            event.y-r,
            event.x+r,
            event.y+r,
            fill="white",
            outline="white"
        )

        self.draw.ellipse(
            [
                event.x-r,
                event.y-r,
                event.x+r,
                event.y+r
            ],
            fill=255
        )


    # --------------------------------
    # RAKAM ÇİZME
    # --------------------------------

    def paint(self, event):

        if self.last_x is not None and self.last_y is not None:

            r = BRUSH_SIZE // 2

            # Canvas üzerine çiz
            self.canvas.create_line(
                self.last_x,
                self.last_y,
                event.x,
                event.y,
                width=BRUSH_SIZE,
                fill="white",
                capstyle=tk.ROUND,
                smooth=True
            )

            # PIL görüntüsüne çiz
            self.draw.line(
                [
                    self.last_x,
                    self.last_y,
                    event.x,
                    event.y
                ],
                fill=255,
                width=BRUSH_SIZE
            )

            # Uç noktaları yuvarlat
            self.draw.ellipse(
                [
                    event.x-r,
                    event.y-r,
                    event.x+r,
                    event.y+r
                ],
                fill=255
            )

        self.last_x = event.x
        self.last_y = event.y


    # --------------------------------
    # FAREYİ BIRAKMA
    # --------------------------------

    def stop_draw(self, event):

        self.last_x = None
        self.last_y = None

        # Otomatik tahmin
        self.predict_digit()


    # --------------------------------
    # CANVAS TEMİZLEME
    # --------------------------------

    def clear_canvas(self):

        self.canvas.delete("all")

        self.image = Image.new(
            "L",
            (CANVAS_SIZE, CANVAS_SIZE),
            color=0
        )

        self.draw = ImageDraw.Draw(self.image)

        for i, lbl in enumerate(self.result_labels):

            lbl.config(
                text=f"{i+1}.  —",
                fg="#424242"
            )


    # --------------------------------
    # AĞIRLIK MERKEZİNE GÖRE ORTALAMA
    # --------------------------------

    def center_image(self, image):

        arr = np.asarray(
            image,
            dtype=np.float32
        )

        total_mass = arr.sum()

        if total_mass == 0:
            return image

        y_coords, x_coords = np.indices(arr.shape)

        center_x = (
            (x_coords * arr).sum() / total_mass
        )

        center_y = (
            (y_coords * arr).sum() / total_mass
        )

        # MNIST'in merkezine yaklaştır
        shift_x = int(round(13.5 - center_x))
        shift_y = int(round(13.5 - center_y))

        shifted_image = Image.new(
            "L",
            (28, 28),
            color=0
        )

        # Görüntünün taşan kısımlarını kırp
        src_left = max(0, -shift_x)
        src_top = max(0, -shift_y)

        src_right = min(28, 28 - shift_x)
        src_bottom = min(28, 28 - shift_y)

        if src_right > src_left and src_bottom > src_top:

            cropped = image.crop(
                (
                    src_left,
                    src_top,
                    src_right,
                    src_bottom
                )
            )

            shifted_image.paste(
                cropped,
                (
                    src_left + shift_x,
                    src_top + shift_y
                )
            )

        return shifted_image


    # --------------------------------
    # GÖRÜNTÜ ÖN İŞLEME
    # --------------------------------

    def preprocess_image(self):

        # Boş alanları kırp
        bbox = self.image.getbbox()

        if bbox is None:
            return None

        cropped = self.image.crop(bbox)

        w, h = cropped.size

        # En-boy oranını koruyarak 20x20 alana sığdır
        scale = 20.0 / max(w, h)

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        resized = cropped.resize(
            (new_w, new_h),
            Image.Resampling.LANCZOS
        )

        # 28x28 siyah görüntü oluştur
        final_img = Image.new(
            "L",
            (28, 28),
            color=0
        )

        # Görüntüyü ortalayarak yerleştir
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2

        final_img.paste(
            resized,
            (paste_x, paste_y)
        )

        # Ağırlık merkezine göre düzelt
        final_img = self.center_image(final_img)

        # 0-1 aralığına dönüştür
        img_array = (
            np.asarray(
                final_img,
                dtype=np.float32
            ) / 255.0
        )

        # Model giriş boyutuna göre düzenle
        input_shape = model.input_shape

        if isinstance(input_shape, list):
            input_shape = input_shape[0]

        # CNN: (1, 28, 28, 1)
        if len(input_shape) == 4:

            if input_shape[-1] == 1:

                img_array = img_array[
                    np.newaxis, ..., np.newaxis
                ]

            elif input_shape[1] == 1:

                img_array = img_array[
                    np.newaxis, np.newaxis, ...
                ]

            else:
                raise ValueError(
                    "Modelin görüntü kanal boyutu desteklenmiyor."
                )

        # ANN: (1, 784)
        elif len(input_shape) == 2:

            img_array = img_array.reshape(
                1,
                28 * 28
            )

        else:

            raise ValueError(
                f"Desteklenmeyen model giriş boyutu: {input_shape}"
            )

        return img_array


    # --------------------------------
    # RAKAM TAHMİNİ
    # --------------------------------

    def predict_digit(self):

        processed = self.preprocess_image()

        if processed is None:
            return

        # Model tahmini
        probs = model.predict(
            processed,
            verbose=0
        )[0]

        # En yüksek olasılıklı 3 rakam
        top_3_idx = np.argsort(probs)[::-1][:3]

        # Sonuçları ekranda göster
        for i, digit in enumerate(top_3_idx):

            confidence = probs[digit] * 100

            self.result_labels[i].config(
                text=(
                    f"{i+1}.  {digit}"
                    f"     (%{confidence:5.1f})"
                )
            )


# %% Uygulamayı başlat

if __name__ == "__main__":

    root = tk.Tk()

    app = DigitPredictorApp(root)

    root.mainloop()
