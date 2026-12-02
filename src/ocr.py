"""
ocr.py: image preprocessing (OpenCV) and OCR (EasyOCR, with pytesseract as fallback).
Returns the extracted text and a 0-1 confidence used by the app's confidence gate.
"""
import io
import numpy as np
import cv2

_reader = None


def load_image(file_or_bytes) -> np.ndarray:
    """Accepts bytes, a file-like object (Streamlit upload) or a path; returns a BGR array."""
    if isinstance(file_or_bytes, (bytes, bytearray)):
        data = file_or_bytes
    elif hasattr(file_or_bytes, "read"):
        data = file_or_bytes.read()
    else:
        with open(file_or_bytes, "rb") as f:
            data = f.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the image file.")
    return img


def _deskew(gray: np.ndarray, max_angle: float = 12.0) -> np.ndarray:
    """Straighten slightly tilted text; leave the image alone if the estimate is unreliable."""
    inv = cv2.bitwise_not(gray)
    thr = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thr > 0))
    if len(coords) < 500:
        return gray
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    angle = -(90 + angle) if angle < -45 else -angle if angle > 45 else -angle
    if angle > 45:
        angle -= 90
    if abs(angle) < 0.3 or abs(angle) > max_angle:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess(img_bgr: np.ndarray, binarize: bool = False, max_side: int = 1600, min_width: int = 1000) -> np.ndarray:
    """shrink huge phone photos -> grayscale -> upscale tiny images -> CLAHE -> denoise -> deskew (-> threshold)."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:                       # phone photos are 4000+ px: this keeps memory small
        s = max_side / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < min_width:
        s = min_width / w
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    gray = _deskew(gray)
    if binarize:
        gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    return gray


def _easyocr(gray):
    global _reader
    import easyocr
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    res = _reader.readtext(gray, detail=1, paragraph=False, canvas_size=int(max(gray.shape)), batch_size=1)
    if not res:
        return "", 0.0
    # sort into reading order: top-to-bottom bands, then left-to-right
    res.sort(key=lambda r: (round(np.mean([p[1] for p in r[0]]) / 25), np.mean([p[0] for p in r[0]])))
    text = " ".join(r[1] for r in res)
    weights = np.array([max(len(r[1]), 1) for r in res], float)
    conf = float(np.average([r[2] for r in res], weights=weights))
    return text, conf


def _tesseract(gray):
    import pytesseract
    d = pytesseract.image_to_data(gray, lang="eng", config="--psm 6", output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for t, c in zip(d["text"], d["conf"]):
        t = t.strip()
        if t and float(c) >= 0:
            words.append(t)
            confs.append(float(c) / 100)
    return " ".join(words), float(np.mean(confs)) if confs else 0.0


def run_ocr(img_bgr: np.ndarray):
    """Returns (text, confidence 0-1, engine_name, processed_image).
    EasyOCR is tried first at decreasing image sizes if memory runs out; Tesseract is the fallback."""
    try:
        import easyocr  # noqa: F401
        have_easy = True
    except ImportError:
        have_easy = False

    if have_easy:
        last = None
        for max_side in (1600, 1100, 800):
            try:
                gray = preprocess(img_bgr, binarize=False, max_side=max_side)
                text, conf = _easyocr(gray)
                return text, conf, "EasyOCR", gray
            except (RuntimeError, MemoryError) as e:
                if isinstance(e, MemoryError) or "memory" in str(e).lower():
                    last = e
                    continue
                raise
        raise RuntimeError(f"Not enough memory to read this image even after shrinking it ({last}). "
                           "Close other programs or use a smaller photo.")
    try:
        gray = preprocess(img_bgr, binarize=True)
        text, conf = _tesseract(gray)
        return text, conf, "Tesseract", gray
    except Exception as e:
        raise RuntimeError("No OCR engine available. Install one: `pip install easyocr` (recommended) "
                           "or Tesseract + `pip install pytesseract`.") from e
