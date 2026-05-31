import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PyQt5.QtCore import QThread, pyqtSignal


class Worker(QThread):
    progress = pyqtSignal(int, str)
    result = pyqtSignal(str, object)
    done = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, task, img_L, img_R, params):
        super().__init__()
        self.task = task
        self.L = img_L
        self.R = img_R
        self.p = params

    def run(self):
        try:
            self._process_pipeline()
            self.done.emit()
        except Exception as exc:
            msg = f"{exc}\n\nTraceback:\n{traceback.format_exc()}"
            self.error.emit(msg)

    def _emit(self, key, img):
        if isinstance(img, np.ndarray):
            self.result.emit(key, np.ascontiguousarray(img.copy()))
        else:
            self.result.emit(key, img)

    def _process_pipeline(self):
        self.progress.emit(5, "Етап 1/5: підготовка вхідних кадрів...")
        left_color, right_color, left_gray, right_gray = self._prepare_inputs()
        self._emit("source_view", left_color)

        self.progress.emit(25, "Етап 2/5: базове стереоспівставлення...")
        matcher = self._create_matcher()
        disp_raw = matcher.compute(left_gray, right_gray)
        disp_base = disp_raw.astype(np.float32) / 16.0
        base_heatmap = self._colorize_disparity_turbo(disp_base)
        self._emit("base_disparity", base_heatmap)
        self._emit("disparity_thermal", base_heatmap)
        if self.p.get("report_panels", True):
            self._emit("bm_sgbm_panel", self._build_selected_method_panel(left_color, left_gray, right_gray))
            if self.p.get("method") == "SGBM":
                self._emit("p2_panel", self._build_p2_panel(left_gray, right_gray))

        disp_filtered = disp_base.copy()
        edges = None
        if self.p.get("stage3"):
            self.progress.emit(45, "Етап 3/5: контури та edge-aware постобробка...")
            edges = self._detect_edges(left_gray)
            self._emit("edges_view", self._edge_overlay(left_color, edges))
            disp_filtered = self._filter_disparity(matcher, disp_raw, left_gray, right_gray, edges)
        else:
            self.progress.emit(45, "Етап 3/5: вимкнено, використовуємо сиру диспарантність...")

        self.progress.emit(62, "Тріангуляція: розрахунок метричної глибини...")
        depth = self._depth_from_disparity(disp_filtered)
        depth = self._stabilize_depth(depth)
        self._emit("depth_raw", depth)
        depth_color = self._colorize_depth(depth)
        self._emit("depth_colored", depth_color)

        segmentation = None
        if self.p.get("stage4"):
            self.progress.emit(78, "Етап 4/5: RGBD сегментація сцени...")
            if self.p.get("seg_method", "").startswith("Watershed"):
                segmentation, segment_labels = self._watershed_rgbd(left_color, depth)
            else:
                segmentation, segment_labels = self._kmeans_rgbd(left_color, depth)

            object_labels = self._connected_object_labels(segment_labels, depth)
            segmentation = self._draw_object_distances(segmentation, object_labels, depth)
            self._emit("segment_labels", object_labels)
            self._emit("segmentation", segmentation)
        else:
            self.progress.emit(78, "Етап 4/5: сегментацію вимкнено...")

        if self.p.get("stage5"):
            self.progress.emit(92, "Етап 5/5: аналіз текстури та маска надійності...")
            reliability_mask, heatmap = self._reliability_mask(left_gray, depth)
            masked_depth = depth_color.copy()
            masked_depth[reliability_mask == 0] = (0, 0, 0)
            if segmentation is not None:
                segmentation = segmentation.copy()
                segmentation[reliability_mask == 0] = (0, 0, 0)
            self._emit("reliability_mask", reliability_mask)
            self._emit("depth_masked", masked_depth)
            self._emit("reliability_heatmap", heatmap)
        else:
            self.progress.emit(92, "Етап 5/5: оцінку надійності вимкнено...")

        self.progress.emit(100, "Конвеєр завершено")

    def _prepare_inputs(self):
        left = self._ensure_color(self.L)
        right = self._ensure_color(self.R)

        if left.shape[:2] != right.shape[:2]:
            right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_AREA)

        left_gray = self._gray(left)
        right_gray = self._gray(right)

        if self.p.get("clahe"):
            tile = max(2, int(self.p.get("clahe_tile", 8)))
            clahe = cv2.createCLAHE(
                clipLimit=float(self.p.get("clahe_clip", 2.0)),
                tileGridSize=(tile, tile),
            )
            left_gray = clahe.apply(left_gray)
            right_gray = clahe.apply(right_gray)

        if self.p.get("bilateral"):
            d = int(self.p.get("bil_d", 9)) | 1
            sigma_color = float(self.p.get("bil_c", 75))
            sigma_space = float(self.p.get("bil_s", 75))
            left_gray = cv2.bilateralFilter(left_gray, d, sigma_color, sigma_space)
            right_gray = cv2.bilateralFilter(right_gray, d, sigma_color, sigma_space)

        return left, right, left_gray, right_gray

    def _create_matcher(self):
        num_disp = max(16, int(self.p.get("num_disp", 96)) // 16 * 16)
        block_size = max(3, int(self.p.get("block_size", 5)) | 1)
        uniqueness = int(self.p.get("uniq", 10))
        speckle_window = int(self.p.get("speck_w", 100))
        speckle_range = int(self.p.get("speck_r", 32))
        return self._make_matcher(
            self.p.get("method", "SGBM"),
            num_disp,
            block_size,
            uniqueness,
            speckle_window,
            speckle_range,
            int(self.p.get("p1_scale", 8)),
            int(self.p.get("p2_scale", 32)),
        )

    def _make_matcher(self, method, num_disp, block_size, uniqueness, speckle_window, speckle_range, p1_scale=8, p2_scale=32):
        num_disp = max(16, int(num_disp) // 16 * 16)
        block_size = max(3, int(block_size) | 1)
        if method == "BM":
            matcher = cv2.StereoBM_create(numDisparities=num_disp, blockSize=block_size)
            matcher.setUniquenessRatio(uniqueness)
            matcher.setSpeckleWindowSize(speckle_window)
            matcher.setSpeckleRange(speckle_range)
            return matcher

        p1 = int(p1_scale) * block_size * block_size
        p2 = int(p2_scale) * block_size * block_size
        return cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
            blockSize=block_size,
            P1=p1,
            P2=max(p2, p1 + 1),
            disp12MaxDiff=1,
            uniquenessRatio=uniqueness,
            speckleWindowSize=speckle_window,
            speckleRange=speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def _preview_pair(self, left_gray, right_gray, max_width=760):
        h, w = left_gray.shape[:2]
        scale = min(1.0, float(max_width) / max(1, w))
        if scale >= 1.0:
            return left_gray, right_gray
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return (
            cv2.resize(left_gray, size, interpolation=cv2.INTER_AREA),
            cv2.resize(right_gray, size, interpolation=cv2.INTER_AREA),
        )

    def _preview_color(self, color_bgr, max_width=760):
        h, w = color_bgr.shape[:2]
        scale = min(1.0, float(max_width) / max(1, w))
        if scale >= 1.0:
            return color_bgr
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return cv2.resize(color_bgr, size, interpolation=cv2.INTER_AREA)

    def _preview_disparity(self, left_gray, right_gray, method="SGBM", p2_scale=None, block_size=None, disparity_scale=1.0):
        configured_num_disp = max(16, int(self.p.get("num_disp", 128)) // 16 * 16)
        scaled_num_disp = int(round(configured_num_disp * float(disparity_scale) / 16.0)) * 16
        max_num_disp = max(16, ((left_gray.shape[1] - 8) // 16) * 16)
        num_disp = min(max(16, scaled_num_disp), max_num_disp)
        block = max(3, int(block_size if block_size is not None else self.p.get("block_size", 7)) | 1)
        matcher = self._make_matcher(
            method,
            num_disp,
            block,
            int(self.p.get("uniq", 10)),
            int(self.p.get("speck_w", 100)),
            int(self.p.get("speck_r", 32)),
            int(self.p.get("p1_scale", 8)),
            int(p2_scale if p2_scale is not None else self.p.get("p2_scale", 32)),
        )
        return matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0

    def _build_selected_method_panel(self, left_color, left_gray, right_gray):
        small_left_gray, small_right_gray = self._preview_pair(left_gray, right_gray)
        small_left_color = self._preview_color(left_color)
        preview_scale = small_left_gray.shape[1] / max(1, left_gray.shape[1])
        method = self.p.get("method", "SGBM")
        block_size = 15 if method == "BM" else 7
        disp = self._preview_disparity(
            small_left_gray,
            small_right_gray,
            method,
            block_size=block_size,
            disparity_scale=preview_scale,
        )
        return self._report_panel(
            [
                ("Лівий кадр", small_left_color),
                (f"{method}: диспарантність", self._colorize_disparity_turbo(disp)),
            ],
            image_width=360,
        )

    def _build_p2_panel(self, left_gray, right_gray):
        small_left_gray, small_right_gray = self._preview_pair(left_gray, right_gray)
        preview_scale = small_left_gray.shape[1] / max(1, left_gray.shape[1])
        items = []
        for p2 in (4, 16, 64):
            disp = self._preview_disparity(
                small_left_gray,
                small_right_gray,
                "SGBM",
                p2_scale=p2,
                block_size=7,
                disparity_scale=preview_scale,
            )
            items.append((f"Штраф P2 = {p2}", self._colorize_disparity_turbo(disp)))
        return self._report_panel(items, image_width=360)

    def _report_panel(self, items, image_width=360):
        title_h = 38
        gap = 14
        bg = np.array((30, 30, 30), dtype=np.uint8)
        font = self._ui_font(24)
        tiles = []
        for title, image in items:
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            h, w = image.shape[:2]
            scale = float(image_width) / max(1, w)
            resized = cv2.resize(image, (image_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            tile = np.empty((resized.shape[0] + title_h, image_width, 3), dtype=np.uint8)
            tile[:] = bg
            self._draw_text(tile, title, (8, 7), font, fill=(235, 235, 235))
            tile[title_h:, :] = resized
            tiles.append(tile)

        height = max(tile.shape[0] for tile in tiles)
        width = sum(tile.shape[1] for tile in tiles) + gap * (len(tiles) - 1)
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        canvas[:] = bg
        x = 0
        for tile in tiles:
            canvas[: tile.shape[0], x : x + tile.shape[1]] = tile
            x += tile.shape[1] + gap
        return canvas

    def _ui_font(self, size):
        candidates = [
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\timesbd.ttf"),
            Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        ]
        for path in candidates:
            if path.exists():
                return ImageFont.truetype(str(path), size=size)
        return ImageFont.load_default()

    def _draw_text(self, bgr_image, text, xy, font, fill=(235, 235, 235)):
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil)
        draw.text(xy, text, font=font, fill=fill)
        bgr_image[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # -------------------------------------------------------------- stage 3 ----
    def _detect_edges(self, gray):
        if self.p.get("edge_detector") == "Sobel":
            ksize = int(self.p.get("sobel_ksize", 3))
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
            mag = cv2.magnitude(gx, gy)
            mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            _, edges = cv2.threshold(mag_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            return edges

        k = int(self.p.get("gauss_k", 3)) | 1
        sigma = float(self.p.get("gauss_s", 1.0))
        blur = cv2.GaussianBlur(gray, (k, k), sigma)
        low = int(self.p.get("canny_low", 50))
        high = max(low + 1, int(self.p.get("canny_high", 150)))
        return cv2.Canny(blur, low, high)

    def _filter_disparity(self, matcher, disp_raw, left_gray, right_gray, edges):
        disp_float = disp_raw.astype(np.float32) / 16.0
        filtered = disp_float

        if self.p.get("wls"):
            filtered = self._wls_or_edge_fallback(matcher, disp_raw, left_gray, right_gray, edges)

        if self.p.get("median"):
            k = max(3, int(self.p.get("med_k", 3)) | 1)
            smooth = cv2.medianBlur(filtered.astype(np.float32), k)
            # На межах об'єктів лишаємо локальну диспарантність різкішою, щоб глибина не "стікала" через контур.
            edge_band = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1) > 0
            smooth[edge_band] = filtered[edge_band]
            filtered = smooth

        return filtered

    def _wls_or_edge_fallback(self, matcher, disp_raw, left_gray, right_gray, edges):
        if hasattr(cv2, "ximgproc"):
            try:
                right_matcher = cv2.ximgproc.createRightMatcher(matcher)
                disp_right_raw = right_matcher.compute(right_gray, left_gray)
                wls = cv2.ximgproc.createDisparityWLSFilter(matcher)
                wls.setLambda(float(self.p.get("wls_l", 8000)))
                wls.setSigmaColor(float(self.p.get("wls_s", 1.5)))

                guide = self._edge_guidance(left_gray, edges)
                filtered_raw = wls.filter(disp_raw, guide, None, disp_right_raw)
                return filtered_raw.astype(np.float32) / 16.0
            except (cv2.error, AttributeError):
                pass

        disp_float = disp_raw.astype(np.float32) / 16.0
        valid = disp_float > 0
        prepared = disp_float.copy()
        if np.any(valid):
            prepared[~valid] = np.median(prepared[valid])
        smooth = cv2.bilateralFilter(prepared.astype(np.float32), 9, 50, 50)
        edge_band = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1) > 0
        smooth[edge_band] = disp_float[edge_band]
        smooth[~valid] = 0
        return smooth

    def _kmeans_rgbd(self, color_bgr, depth):
        h, w = depth.shape[:2]
        target_max_side = 640
        scale = min(1.0, target_max_side / max(h, w))
        if scale < 1.0:
            small_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            work_color = cv2.resize(color_bgr, small_size, interpolation=cv2.INTER_AREA)
            work_depth = cv2.resize(depth, small_size, interpolation=cv2.INTER_AREA)
        else:
            work_color = color_bgr
            work_depth = depth

        rgb = cv2.cvtColor(work_color, cv2.COLOR_BGR2RGB).astype(np.float32)
        depth_feature = self._depth_feature(work_depth)
        features = np.dstack([rgb, depth_feature]).reshape((-1, 4)).astype(np.float32)

        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            min(int(self.p.get("max_iter", 100)), 60),
            float(self.p.get("eps", 0.1)),
        )
        clusters = int(np.clip(self.p.get("k_clusters", 16), 2, 64))
        attempts = min(int(self.p.get("attempts", 3)), 2)

        max_train = 50000
        if features.shape[0] > max_train:
            rng = np.random.default_rng(12345)
            train_idx = rng.choice(features.shape[0], max_train, replace=False)
            train_features = features[train_idx]
        else:
            train_features = features

        _, _, centers = cv2.kmeans(train_features, clusters, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
        labels = self._assign_nearest_centers(features, centers)

        label_img = labels.reshape(work_depth.shape[:2])
        if label_img.shape[:2] != depth.shape[:2]:
            label_img = cv2.resize(label_img.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

        label_norm = np.uint8(255 * label_img / max(1, clusters - 1))
        colored_labels = cv2.applyColorMap(label_norm, cv2.COLORMAP_TURBO)

        # Затемнюємо невалідну глибину, щоб сегментація не виглядала впевнено там, де немає даних.
        colored_labels[depth <= 0] = (0, 0, 0)
        return colored_labels, label_img.astype(np.int32) + 1

    def _assign_nearest_centers(self, features, centers, chunk_size=75000):
        labels = np.empty((features.shape[0],), np.int32)
        centers = centers.astype(np.float32)
        for start in range(0, features.shape[0], chunk_size):
            end = min(start + chunk_size, features.shape[0])
            chunk = features[start:end]
            distances = np.sum((chunk[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels[start:end] = np.argmin(distances, axis=1)
        return labels

    def _connected_object_labels(self, labels, depth):
        object_labels = np.zeros(labels.shape[:2], np.int32)
        next_id = 1
        min_area = max(60, depth.size // 1200)

        for label in np.unique(labels):
            label = int(label)
            if label <= 0:
                continue
            mask = ((labels == label) & (depth > 0) & np.isfinite(depth)).astype(np.uint8)
            if np.count_nonzero(mask) < min_area:
                continue
            count, components = cv2.connectedComponents(mask, connectivity=8)
            for idx in range(1, count):
                component = components == idx
                if np.count_nonzero(component) < min_area:
                    continue
                object_labels[component] = next_id
                next_id += 1

        return object_labels

    def _watershed_rgbd(self, color_bgr, depth):
        depth_u8 = self._depth_u8(depth)
        gray = self._gray(color_bgr)
        mix = cv2.addWeighted(gray, 0.55, depth_u8, 0.45, 0)
        mix = cv2.GaussianBlur(mix, (5, 5), 0)

        _, thresh = cv2.threshold(mix, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, float(self.p.get("dist_thr", 0.35)) * dist.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        work = color_bgr.copy()
        # Додаємо глибину в кольоровий кадр як слабкий сигнал, щоб межі краще йшли по RGBD-структурі.
        work[:, :, 1] = cv2.addWeighted(work[:, :, 1], 0.65, depth_u8, 0.35, 0)
        markers = cv2.watershed(work, markers)

        label = markers.copy()
        label[label < 0] = 0
        label_u8 = cv2.normalize(label, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        overlay = cv2.applyColorMap(label_u8, cv2.COLORMAP_TURBO)
        overlay[markers == -1] = (0, 0, 255)
        overlay[depth <= 0] = (0, 0, 0)
        return overlay, markers.astype(np.int32)

    def _draw_object_distances(self, segmentation, labels, depth):
        annotated = segmentation.copy()
        unique_labels = [int(x) for x in np.unique(labels) if int(x) > 0]
        objects = []

        min_area = max(80, depth.size // 500)
        for label in unique_labels:
            mask = (labels == label) & (depth > 0)
            area = int(np.count_nonzero(mask))
            if area < min_area:
                continue

            values = depth[mask]
            distance = float(np.median(values))
            ys, xs = np.where(mask)
            if xs.size == 0:
                continue

            cx = int(np.median(xs))
            cy = int(np.median(ys))
            objects.append((area, cx, cy, distance))

        # Підписуємо найбільші сегменти, щоб карта не перетворювалась на кашу з тексту.
        objects.sort(reverse=True, key=lambda item: item[0])
        for idx, (_area, cx, cy, distance) in enumerate(objects[:8], start=1):
            text = f"Obj {idx}: {distance:.2f} m"
            cv2.circle(annotated, (cx, cy), 5, (255, 255, 255), -1)
            cv2.circle(annotated, (cx, cy), 5, (0, 0, 0), 1)
            cv2.putText(
                annotated,
                text,
                (max(4, cx + 8), max(18, cy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                text,
                (max(4, cx + 8), max(18, cy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return annotated

    def _refine_depth_by_segments(self, left_gray, right_gray, labels, depth):
        """
        Dense SGBM/BM часто провалюється на однотонних поверхнях: всередині об'єкта
        немає текстури, тому глибина стає шумом. Для вже знайдених сегментів
        оцінюємо одну робастну диспарантність на весь зв'язний об'єкт через
        горизонтальний template matching між L/R.
        """
        if labels is None or labels.shape[:2] != depth.shape[:2]:
            return depth

        refined = depth.copy()
        focal = float(self.p.get("focal", 700.0))
        baseline = float(self.p.get("base", 0.1))
        max_depth = float(self.p.get("max_depth", 10.0))
        max_disp = max(16, int(self.p.get("num_disp", 96)))
        min_area = max(80, depth.size // 600)
        changed = False

        for label in np.unique(labels):
            label = int(label)
            if label <= 0:
                continue

            label_mask = labels == label
            count, components = cv2.connectedComponents(label_mask.astype(np.uint8), connectivity=8)
            for component_idx in range(1, count):
                component_mask = components == component_idx
                area = int(np.count_nonzero(component_mask))
                if area < min_area:
                    continue

                distance, score = self._match_component_distance(
                    left_gray, right_gray, component_mask, focal, baseline, max_depth, max_disp
                )
                if distance <= 0:
                    continue

                current = depth[component_mask]
                valid_current = current[(current > 0) & np.isfinite(current)]
                if valid_current.size:
                    dense_median = float(np.median(valid_current))
                    # Якщо dense stereo вже близьке до object-level оцінки, злегка
                    # змішуємо їх. Якщо розліт великий, довіряємо сегментному match.
                    if abs(dense_median - distance) / max(distance, 1e-6) < 0.25:
                        distance = 0.65 * distance + 0.35 * dense_median

                refined[component_mask] = distance
                changed = True

        return refined if changed else depth

    def _match_component_distance(self, left_gray, right_gray, component_mask, focal, baseline, max_depth, max_disp):
        ys, xs = np.where(component_mask)
        if xs.size == 0:
            return 0.0, 0.0

        h, w = left_gray.shape[:2]
        pad = 4
        x1 = max(0, int(xs.min()) - pad)
        x2 = min(w, int(xs.max()) + pad + 1)
        y1 = max(0, int(ys.min()) - pad)
        y2 = min(h, int(ys.max()) + pad + 1)

        template = left_gray[y1:y2, x1:x2]
        if template.shape[0] < 8 or template.shape[1] < 8:
            return 0.0, 0.0

        # Шукаємо тільки лівіше в правому кадрі, бо для rectified stereo:
        # x_right = x_left - disparity.
        search_x1 = max(0, x1 - max_disp)
        search_x2 = min(w, x2 + 6)
        search_y1 = max(0, y1 - 6)
        search_y2 = min(h, y2 + 7)
        search = right_gray[search_y1:search_y2, search_x1:search_x2]
        if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
            return 0.0, 0.0

        # Для однотонних об'єктів корисніше матчити контури, ніж голу яскравість.
        template_edges = cv2.Canny(template, 30, 100)
        search_edges = cv2.Canny(search, 30, 100)
        if np.count_nonzero(template_edges) > 12 and np.count_nonzero(search_edges) > 12:
            match_template = template_edges
            match_search = search_edges
        else:
            match_template = template
            match_search = search

        result = cv2.matchTemplate(match_search, match_template, cv2.TM_CCOEFF_NORMED)
        _, score, _, best = cv2.minMaxLoc(result)
        best_x = search_x1 + best[0]

        disparity = float(x1 - best_x)
        if disparity <= 0.5 or disparity > max_disp:
            return 0.0, score

        distance = (focal * baseline) / disparity
        if not np.isfinite(distance) or distance <= 0 or distance > max_depth:
            return 0.0, score
        return float(distance), score

    # -------------------------------------------------------------- stage 5 ----
    def _reliability_mask(self, gray, depth):
        scores = []

        # Локальна дисперсія і градієнт дають щільний сигнал текстури.
        # FFT/Harris корисні як додаткові індикатори, але самі по собі вони часто
        # занадто розріджені і можуть випадково занулити всю карту глибини.
        scores.append(self._local_variance_score(gray))
        scores.append(self._gradient_texture_score(gray))

        if self.p.get("rel_fft"):
            scores.append(self._fft_texture_score(gray))
        if self.p.get("rel_harris"):
            scores.append(self._harris_texture_score(gray))

        normalized_scores = []
        for item in scores:
            normalized = cv2.normalize(item, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_32F)
            normalized_scores.append(normalized)

        # Беремо максимум, а не середнє: якщо хоча б один аналізатор бачить текстуру,
        # піксель не треба одразу оголошувати "сліпим".
        score_f = np.maximum.reduce(normalized_scores)
        score = np.clip(score_f, 0, 255).astype(np.uint8)

        valid_depth = depth > 0
        if not np.any(valid_depth):
            heatmap = cv2.applyColorMap(score, cv2.COLORMAP_INFERNO)
            return np.zeros_like(score, np.uint8), heatmap

        valid_scores = score[valid_depth]
        blind_thr = int(self.p.get("blind_thr", 22))
        adaptive_thr = np.percentile(valid_scores, np.clip(blind_thr, 5, 85))
        absolute_floor = max(3, blind_thr * 0.35)
        threshold = min(max(absolute_floor, adaptive_thr), 250)

        reliable = (score >= threshold) & valid_depth
        reliable = reliable.astype(np.uint8) * 255

        kernel = np.ones((3, 3), np.uint8)
        reliable = cv2.morphologyEx(reliable, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Захист від "чорного екрана": якщо адаптивний поріг усе одно викинув майже
        # все, лишаємо найкращу частину валідної глибини замість повного занулення.
        reliable_ratio = np.count_nonzero(reliable) / max(1, np.count_nonzero(valid_depth))
        if reliable_ratio < 0.03:
            relaxed_thr = np.percentile(valid_scores, 10)
            reliable = ((score >= relaxed_thr) & valid_depth).astype(np.uint8) * 255

        heatmap = cv2.applyColorMap(score, cv2.COLORMAP_INFERNO)
        heatmap[~valid_depth] = (0, 0, 0)
        return reliable, heatmap

    def _fft_texture_score(self, gray):
        f = np.fft.fft2(gray)
        shifted = np.fft.fftshift(f)
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        radius = max(6, min(rows, cols) // 18)

        high_pass = np.ones((rows, cols), np.float32)
        cv2.circle(high_pass, (ccol, crow), radius, 0, -1)
        filtered = shifted * high_pass
        img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered)))
        return cv2.GaussianBlur(img_back.astype(np.float32), (0, 0), 2.0)

    def _harris_texture_score(self, gray):
        block = int(self.p.get("harris_block", 3))
        k = float(self.p.get("harris_k", 0.04))
        response = cv2.cornerHarris(np.float32(gray), block, 3, k)
        response = np.maximum(response, 0)
        return cv2.GaussianBlur(response.astype(np.float32), (0, 0), 2.0)

    def _local_variance_score(self, gray):
        win = max(3, int(self.p.get("texture_win", 15)) | 1)
        gray_f = gray.astype(np.float32)
        mean = cv2.blur(gray_f, (win, win))
        mean_sq = cv2.blur(gray_f * gray_f, (win, win))
        return np.maximum(mean_sq - mean * mean, 0)

    def _gradient_texture_score(self, gray):
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return cv2.GaussianBlur(mag, (0, 0), 1.5)

    def _gray(self, img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    def _ensure_color(self, img):
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img.copy()

    def _edge_overlay(self, color_bgr, edges):
        overlay = color_bgr.copy()
        overlay[edges > 0] = (0, 0, 255)
        return overlay

    def _edge_guidance(self, gray, edges):
        guide = gray.copy()
        guide[edges > 0] = 255
        return guide

    def _normalize_disparity(self, disp):
        valid = disp > 0
        out = np.zeros(disp.shape, np.uint8)
        if np.any(valid):
            cv2.normalize(disp, out, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U, mask=valid.astype(np.uint8))
        return out

    def _colorize_disparity_turbo(self, disp):
        # Same visualization used for the chapter artifacts:
        # normalize positive disparity to 0..255 and apply OpenCV TURBO.
        return cv2.applyColorMap(self._normalize_disparity(disp), cv2.COLORMAP_TURBO)

    def _depth_from_disparity(self, disp):
        focal = float(self.p.get("focal", 700.0))
        baseline = float(self.p.get("base", 0.1))
        doffs = float(self.p.get("doffs", 0.0))
        max_depth = float(self.p.get("max_depth", 10.0))

        depth = np.zeros_like(disp, dtype=np.float32)
        denominator = disp + doffs
        valid = (disp > 0.1) & (denominator > 0.1)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth[valid] = (focal * baseline) / denominator[valid]
        depth[~np.isfinite(depth)] = 0
        depth[(depth <= 0) | (depth > max_depth)] = 0
        return depth

    def _stabilize_depth(self, depth):
        valid = ((depth > 0) & np.isfinite(depth)).astype(np.uint8)
        if np.count_nonzero(valid) == 0:
            return depth

        min_area = max(50, depth.size // 2000)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(valid, connectivity=8)
        cleaned = depth.copy()
        for idx in range(1, count):
            if stats[idx, cv2.CC_STAT_AREA] < min_area:
                cleaned[labels == idx] = 0

        valid = (cleaned > 0) & np.isfinite(cleaned)
        if np.count_nonzero(valid) == 0:
            return cleaned

        filled = cleaned.copy()
        filled[~valid] = np.median(cleaned[valid])
        smoothed = cv2.medianBlur(filled.astype(np.float32), 5)
        smoothed = cv2.bilateralFilter(smoothed.astype(np.float32), 7, 0.35, 7)
        smoothed[~valid] = 0
        return smoothed.astype(np.float32)

    def _depth_u8(self, depth):
        valid = depth > 0
        out = np.zeros(depth.shape, np.uint8)
        if np.any(valid):
            cv2.normalize(depth, out, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U, mask=valid.astype(np.uint8))
            out = 255 - out
            out[~valid] = 0
        return out

    def _depth_feature(self, depth):
        depth_u8 = self._depth_u8(depth).astype(np.float32)
        return depth_u8[..., None]

    def _colorize_depth(self, depth):
        depth_u8 = self._depth_u8(depth)
        cmap = {
            "THERMAL": cv2.COLORMAP_TURBO,
            "TURBO": cv2.COLORMAP_TURBO,
            "JET": cv2.COLORMAP_JET,
            "PLASMA": cv2.COLORMAP_PLASMA,
            "INFERNO": cv2.COLORMAP_INFERNO,
            "HOT": cv2.COLORMAP_HOT,
        }.get(self.p.get("colormap", "TURBO"), cv2.COLORMAP_TURBO)

        colored = cv2.applyColorMap(depth_u8, cmap)
        colored[depth <= 0] = (0, 0, 0)
        return colored
