import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
KERAS_MODEL_PATH = BASE_DIR / "mnist_cnn_best.keras"
WEIGHTS_JSON_PATH = BASE_DIR / "weights.json"
INDEX_PATH = BASE_DIR / "index.html"

app = FastAPI(
    title="Neural Vision — MNIST CNN Recognition API",
    description="MNIST Handwritten Digit Recognition API powered by mnist_cnn_best.keras",
    version="1.0.0",
)

app.mount("/assets", StaticFiles(directory=BASE_DIR / "assets"), name="assets")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    preprocessed: bool = False
    image: str  # Base64 PNG data URL (transparent background, drawn strokes)


class ModelRunner:
    """Loads mnist_cnn_best.keras via Keras if available, otherwise uses weights.json."""

    def __init__(self) -> None:
        self.engine = "uninitialized"
        self.keras_model = None
        self.weights: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        self._load()

    def _load(self) -> None:
        if KERAS_MODEL_PATH.exists():
            try:
                from keras.models import load_model  # type: ignore

                self.keras_model = load_model(KERAS_MODEL_PATH)
                self.engine = "Keras (mnist_cnn_best.keras)"
                return
            except Exception:
                pass

        if WEIGHTS_JSON_PATH.exists():
            with open(WEIGHTS_JSON_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.weights = {
                k: (
                    np.array(v["W"], dtype=np.float32).reshape(v["shape"]),
                    np.array(v["b"], dtype=np.float32),
                )
                for k, v in raw.items()
            }
            self.engine = "NumPy (weights.json)"
            return

        raise RuntimeError("Model dosyası (mnist_cnn_best.keras / weights.json) bulunamadı.")

    @staticmethod
    def _conv2d_same_relu(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant")
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
        # patches shape: (H, W, Cin, 3, 3); W shape: (3, 3, Cin, Cout)
        out = np.einsum("hwijk,jkio->hwo", patches, W, optimize=True) + b
        return np.maximum(0.0, out)

    @staticmethod
    def _max_pool_2x2(x: np.ndarray) -> np.ndarray:
        h, w, c = x.shape
        return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.keras_model is not None:
            return self.keras_model.predict(x, verbose=0)[0]

        assert self.weights is not None
        img = x[0]  # (28, 28, 1)
        c1 = self._conv2d_same_relu(img, *self.weights["conv1"])
        c2 = self._conv2d_same_relu(c1, *self.weights["conv2"])
        p1 = self._max_pool_2x2(c2)
        c3 = self._conv2d_same_relu(p1, *self.weights["conv3"])
        c4 = self._conv2d_same_relu(c3, *self.weights["conv4"])
        p2 = self._max_pool_2x2(c4)
        flat = p2.reshape(-1)
        w_d1, b_d1 = self.weights["dense1"]
        h1 = np.maximum(0.0, flat @ w_d1 + b_d1)
        w_d2, b_d2 = self.weights["dense2"]
        logits = h1 @ w_d2 + b_d2
        return self._softmax(logits)


runner = ModelRunner()


def center_image(image: Image.Image) -> Image.Image:
    """Shifts the 28x28 image so its center of mass aligns with MNIST center (13.5, 13.5)."""
    arr = np.asarray(image, dtype=np.float32)
    total_mass = arr.sum()
    if total_mass == 0:
        return image

    y_coords, x_coords = np.indices(arr.shape)
    center_x = (x_coords * arr).sum() / total_mass
    center_y = (y_coords * arr).sum() / total_mass

    shift_x = int(round(13.5 - center_x))
    shift_y = int(round(13.5 - center_y))

    shifted = Image.new("L", (28, 28), color=0)
    src_left = max(0, -shift_x)
    src_top = max(0, -shift_y)
    src_right = min(28, 28 - shift_x)
    src_bottom = min(28, 28 - shift_y)

    if src_right > src_left and src_bottom > src_top:
        cropped = image.crop((src_left, src_top, src_right, src_bottom))
        shifted.paste(cropped, (src_left + shift_x, src_top + shift_y))

    return shifted


def preprocess_canvas_image(data_url: str, preprocessed: bool = False) -> np.ndarray | None:
    """Extracts stroke alpha mask and applies MNIST 20x20-in-28x28 centering."""
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw_bytes = base64.b64decode(encoded)
        img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}")

    if img.mode == "RGBA":
        mask = img.split()[3]
    else:
        mask = img.convert("L")

    # Use the exact 28 × 28 mask previewed in the browser.
    if preprocessed:
        if mask.size != (28, 28):
            raise HTTPException(status_code=400, detail="Expected a 28 × 28 MNIST sample.")
        return (np.asarray(mask, dtype=np.float32) / 255.0).reshape(1, 28, 28, 1)

    bbox = mask.getbbox()
    if bbox is None:
        return None

    cropped = mask.crop(bbox)
    w, h = cropped.size
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    final_img = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    final_img.paste(resized, (paste_x, paste_y))
    final_img = center_image(final_img)

    arr = np.asarray(final_img, dtype="float32") / 255.0
    return arr[np.newaxis, ..., np.newaxis]


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model_name": "CNN_MNIST",
        "version": "1.0.0",
        "engine": runner.engine,
        "parameters": 469098,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    processed = preprocess_canvas_image(req.image, req.preprocessed)
    if processed is None:
        raise HTTPException(status_code=400, detail="Canvas is empty. Please draw a digit first.")

    probs = runner.predict(processed)
    best_digit = int(np.argmax(probs))
    best_conf = round(float(probs[best_digit]) * 100.0, 2)

    return {
        "prediction": best_digit,
        "confidence": best_conf,
        "probabilities": [round(float(p) * 100.0, 2) for p in probs],
        "engine": runner.engine,
    }


@app.get("/")
def serve_index():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    html = INDEX_PATH.read_text(encoding="utf-8")
    return HTMLResponse(html.replace("<head>", '<head><meta name="mnist-api" content="api/">'))


@app.get("/weights.json")
def serve_weights():
    if not WEIGHTS_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="weights.json not found")
    return FileResponse(str(WEIGHTS_JSON_PATH))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
