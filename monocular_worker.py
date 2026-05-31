import time
import traceback
from pathlib import Path

try:
    import torch
except Exception as exc:
    torch = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal


class MonocularDepthWorker(QThread):
    progress = pyqtSignal(int, str)
    result = pyqtSignal(str, object)
    done = pyqtSignal()
    error = pyqtSignal(str)

    _midas_model = None
    _midas_transform = None
    _depth_anything_model = None
    _depth_anything_processor = None

    def __init__(self, image_bgr, params):
        super().__init__()
        self.image = image_bgr
        self.p = params

    def run(self):
        try:
            self._process()
            self.done.emit()
        except Exception as exc:
            self.error.emit(f"{exc}\n\nTraceback:\n{traceback.format_exc()}")

    def _emit(self, key, value):
        if isinstance(value, np.ndarray):
            self.result.emit(key, np.ascontiguousarray(value.copy()))
        else:
            self.result.emit(key, value)

    def _process(self):
        if self.image is None or not isinstance(self.image, np.ndarray):
            raise ValueError("Немає вхідного зображення для монокулярної оцінки.")

        self.progress.emit(5, "Монокулярний модуль: підготовка кадру...")
        image_bgr = self._ensure_color(self.image)
        infer_size = int(self.p.get("infer_size", 384))
        model_name = self.p.get("model", "MiDaS Small")

        self._emit("mono_input", image_bgr)

        start = time.perf_counter()
        if model_name == "Depth Anything V2 Small":
            depth = self._infer_depth_anything(image_bgr, infer_size)
        else:
            depth = self._infer_midas(image_bgr, infer_size)
        elapsed = time.perf_counter() - start

        self.progress.emit(85, "Монокулярний модуль: нормалізація карти...")
        depth_norm = self._normalize_relative_depth(depth)
        colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)
        stats = {
            "model": model_name,
            "infer_size": infer_size,
            "time_s": elapsed,
            "fps": 1.0 / elapsed if elapsed > 0 else 0.0,
            "type": "relative",
        }

        self._emit("mono_depth_raw", depth.astype(np.float32))
        self._emit("mono_depth_u8", depth_norm)
        self._emit("mono_depth_colored", colored)
        self._emit("mono_stats", stats)
        self.progress.emit(100, "Монокулярна оцінка завершена")

    def _infer_midas(self, image_bgr, infer_size):
        if torch is None:
            raise RuntimeError(f"PyTorch не завантажився: {TORCH_IMPORT_ERROR}")

        self.progress.emit(15, "Завантаження MiDaS Small...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if MonocularDepthWorker._midas_model is None:
            self._trust_torch_hub_repo("rwightman_gen-efficientnet-pytorch")
            model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
            model.to(device)
            model.eval()
            transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            MonocularDepthWorker._midas_model = model
            MonocularDepthWorker._midas_transform = transforms.small_transform

        self.progress.emit(40, "MiDaS Small: inference...")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        rgb = self._resize_long_side(rgb, infer_size)
        input_batch = MonocularDepthWorker._midas_transform(rgb).to(device)

        with torch.no_grad():
            prediction = MonocularDepthWorker._midas_model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image_bgr.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        return prediction.detach().cpu().numpy()

    def _trust_torch_hub_repo(self, owner_name):
        """Avoid interactive torch.hub trust prompts inside a QThread."""
        hub_dir = Path(torch.hub.get_dir())
        hub_dir.mkdir(parents=True, exist_ok=True)
        trusted_file = hub_dir / "trusted_list"
        trusted_file.touch(exist_ok=True)
        trusted = {line.strip() for line in trusted_file.read_text(encoding="utf-8").splitlines()}
        if owner_name not in trusted:
            with trusted_file.open("a", encoding="utf-8") as fh:
                fh.write(owner_name + "\n")

    def _infer_depth_anything(self, image_bgr, infer_size):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        if torch is None:
            raise RuntimeError(f"PyTorch не завантажився: {TORCH_IMPORT_ERROR}")

        self.progress.emit(15, "Завантаження Depth Anything V2 Small...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_id = self.p.get("depth_anything_model_id", "depth-anything/Depth-Anything-V2-Small-hf")
        if MonocularDepthWorker._depth_anything_model is None:
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForDepthEstimation.from_pretrained(model_id)
            model.to(device)
            model.eval()
            MonocularDepthWorker._depth_anything_processor = processor
            MonocularDepthWorker._depth_anything_model = model

        self.progress.emit(40, "Depth Anything V2 Small: inference...")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        rgb = self._resize_long_side(rgb, infer_size)
        inputs = MonocularDepthWorker._depth_anything_processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = MonocularDepthWorker._depth_anything_model(**inputs)
            prediction = outputs.predicted_depth
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image_bgr.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        return prediction.detach().cpu().numpy()

    def _normalize_relative_depth(self, depth):
        depth = depth.astype(np.float32)
        finite = np.isfinite(depth)
        out = np.zeros(depth.shape, np.uint8)
        if not np.any(finite):
            return out

        values = depth[finite]
        lo, hi = np.percentile(values, [2, 98])
        if hi <= lo:
            lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            return out

        clipped = np.clip(depth, lo, hi)
        norm = (clipped - lo) / (hi - lo) * 255.0
        # Most monocular models produce inverse/relative depth where larger means nearer.
        out[finite] = np.clip(norm[finite], 0, 255).astype(np.uint8)
        return out

    def _resize_long_side(self, image, long_side):
        h, w = image.shape[:2]
        if long_side <= 0 or max(h, w) == long_side:
            return image
        scale = long_side / max(h, w)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    def _ensure_color(self, img):
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img.copy()
