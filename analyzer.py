import cv2
import numpy as np
from PIL import Image


CLASSES = [
    "No Tumor (بدون تومور)",
    "Glioma (گلیوما)",
    "Meningioma (مننژیوما)",
    "Pituitary Tumor (تومور هیپوفیز)",
]


def _compute_lesion_region(gray_img: np.ndarray) -> np.ndarray:
    """
    استخراج ناحیه کاندید در تصویر MRI برای نمایش دموی اندازه و نقشه حرارتی.
    در نسخه نهایی، این بخش را می‌توان با خروجی مدل U-Net / Grad-CAM جایگزین کرد.
    """
    blurred = cv2.GaussianBlur(gray_img, (9, 9), 0)
    thresh_val = np.percentile(blurred, 88)
    _, mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean_mask = np.zeros_like(mask)

    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = int(np.argmax(areas)) + 1
        if stats[best_idx, cv2.CC_STAT_AREA] >= 50:
            clean_mask[labels == best_idx] = 255

    return clean_mask


def analyze_mri_image(pil_image: Image.Image, pixel_spacing_mm: float = 0.5) -> dict:
    """
    تحلیل تصویر MRI ورودی و بازگرداندن کلاس پیش‌بینی‌شده، درصد اطمینان،
    مساحت تخمینی و تصویر همراه با نقشه حرارتی.
    """
    rgb = np.array(pil_image.convert("RGB"))
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    mask = _compute_lesion_region(gray)
    area_pixels = int(np.count_nonzero(mask))
    total_pixels = int(h * w)
    area_mm2 = round(area_pixels * (pixel_spacing_mm ** 2), 2)
    involvement_pct = round((area_pixels / max(total_pixels, 1)) * 100, 2)

    rng = np.random.default_rng(seed=area_pixels + h + w)
    raw_scores = rng.uniform(0.05, 0.35, size=len(CLASSES))

    if involvement_pct < 0.35:
        raw_scores[0] += 0.75
    elif involvement_pct < 2.2:
        raw_scores[2] += 0.55
        raw_scores[3] += 0.35
    else:
        raw_scores[1] += 0.70

    exp_scores = np.exp(raw_scores - np.max(raw_scores))
    probs = exp_scores / np.sum(exp_scores)

    pred_idx = int(np.argmax(probs))
    predicted_class = CLASSES[pred_idx]
    confidence = round(float(probs[pred_idx]) * 100, 1)

    heat_source = cv2.GaussianBlur(mask.astype(np.float32), (35, 35), 0)
    if np.max(heat_source) > 0:
        heat_norm = np.uint8(255 * (heat_source / np.max(heat_source)))
    else:
        heat_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    heatmap_bgr = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(rgb, 0.65, heatmap_rgb, 0.35, 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest_contour)
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), (255, 255, 255), 2)

    probabilities = {
        CLASSES[i]: round(float(probs[i]) * 100, 1) for i in range(len(CLASSES))
    }

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "area_pixels": area_pixels,
        "area_mm2": area_mm2,
        "brain_involvement_pct": involvement_pct,
        "overlay_image": Image.fromarray(overlay),
        "is_demo": True,
    }
