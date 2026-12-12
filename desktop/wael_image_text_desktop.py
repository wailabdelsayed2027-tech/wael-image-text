# -*- coding: utf-8 -*-
"""
برنامج م/ وائل عبدالسيد — فصل النص عن الصورة وتعديله
=====================================================
ملف واحد بيجمع كل المراحل:
  1) فصل الحبر (الكلام) عن الورقة  ............ OpenCV + scikit-image
  2) قراءة النص ومكان كل سطر (OCR)  ......... Tesseract / EasyOCR / PaddleOCR
  3) مسح الكلام من الورقة من غير أثر  ........ تقدير الخلفية / OpenCV / LaMa (اختياري)
  4) تصدير Word (مربعات نص فوق الخلفية) واسترجاعه بعد التعديل
  5) إعادة رسم الصورة بنفس الشكل والحدود، بأي خط (حتى فونت خط إيدك)
  6) إزالة خلفية أي صورة (rembg — اختياري)

التشغيل:  python wael_image_text.py      (بيفتح البرنامج في المتصفح لوحده)
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

APP_TITLE = "مكتب م/ وائل عبدالسيد — فصل النص عن الصورة"
PAGE_W_EMU = 7560000          # عرض صفحة الوورد = 21 سم
EMU_PER_PT = 12700
HAS_RAQM = features.check("raqm")

# ---------------------------------------------------------------- أدوات عامة

def is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]", text or ""))


def hex_to_rgb(h: str):
    h = (h or "#000000").strip().lstrip("#")
    if len(h) != 6:
        return (0, 0, 0)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, c))) for c in rgb[:3])


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def bgr_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def png_bytes(img) -> bytes:
    if isinstance(img, np.ndarray):
        img = bgr_to_pil(img) if img.ndim == 3 and img.shape[2] == 3 else Image.fromarray(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def default_font_path():
    """أول خط عربي موجود على الجهاز."""
    candidates = [
        r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\times.ttf", r"C:\Windows\Fonts\simpo.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    here = os.path.dirname(os.path.abspath(__file__))
    for name in os.listdir(here) if os.path.isdir(here) else []:
        if name.lower().endswith((".ttf", ".otf")):
            candidates.insert(0, os.path.join(here, name))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def font_family(font_path) -> str:
    try:
        return ImageFont.truetype(font_path, 20).getname()[0]
    except Exception:
        return "Arial"


# ---------------------------------------------------- 1) فصل الحبر عن الورقة

def estimate_background(bgr: np.ndarray, stroke: int = 15) -> np.ndarray:
    """لون الورقة من غير الكلام: تكبير الفاتح (dilate) بيمسح الحبر الغامق، ثم تنعيم."""
    h, w = bgr.shape[:2]
    scale = 4 if min(h, w) > 800 else 2
    small = cv2.resize(bgr, (max(1, w // scale), max(1, h // scale)), interpolation=cv2.INTER_AREA)
    k = max(3, (stroke // scale) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.dilate(small, kernel)
    bg = cv2.medianBlur(bg, max(3, (k // 2) * 2 + 1))
    bg = cv2.erode(bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, k // 2) | 1,) * 2))
    bg = cv2.GaussianBlur(bg, (0, 0), max(1.0, k / 3))
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


_LAST = {}


def _core():
    """طريقة المسح بنسيج الورق (نفس كود نسخة الـ HTML): python_core_browser.py جنب الملف ده."""
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "python_core_browser.py")
    if not os.path.exists(p):
        return None
    if "core" not in _LAST:
        spec = importlib.util.spec_from_file_location("wael_core", p)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        _LAST["core"] = m
    return _LAST["core"]


def texture_erase(bgr, erase, protect=True):
    core = _core()
    if core is None:
        return None
    H, W = bgr.shape[:2]
    key = (bgr.shape, int(bgr[::37, ::37].sum()), _LAST.get("params"))
    if _LAST.get("key") != key:
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        p = _LAST.get("params") or (31, 0.2, 25, 15)
        core.analyze(rgba.tobytes(), W, H, p[0], p[1], p[2], p[3], 3)
        _LAST["key"] = key
    region = core.dilate_bin(erase > 0, 3)
    e = core.STATE["mask"] & region                       # نفس طريقة نسخة الـ HTML بالظبط
    if protect:
        e &= ~(core.lines_mask() & ~core.dilate_bin(core._text_core(), 2))
    out = core._erase(e, grow=2, protect=protect)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def ink_mask(bgr: np.ndarray, window: int = 31, k: float = 0.2, min_contrast: int = 25,
             min_area: int = 6, stroke: int = 15):
    """ماسك الحبر (255 = كلام/خط). بيرجع (mask, background, darkness)."""
    _LAST["params"] = (int(window), float(k), int(min_contrast), int(stroke))
    from skimage.filters import threshold_sauvola

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = estimate_background(bgr, stroke)
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    darkness = cv2.subtract(bg_gray, gray)                      # قد إيه البكسل أغمق من الورقة
    window = int(window) | 1
    thr = threshold_sauvola(gray, window_size=window, k=k)
    mask = ((gray < thr) & (darkness > min_contrast)).astype(np.uint8) * 255
    if min_area > 1:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros(n, dtype=np.uint8)
        keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8) * 255
        mask = keep[lab]
    return mask, bg, darkness


def lines_mask(mask: np.ndarray, frac: int = 25) -> np.ndarray:
    """الخطوط الطويلة (حدود وجداول) عشان نحميها من المسح."""
    h, w = mask.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(80, w // frac), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(80, h // frac)))
    lines = cv2.bitwise_or(cv2.morphologyEx(mask, cv2.MORPH_OPEN, hk),
                           cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk))
    return cv2.dilate(lines, np.ones((3, 3), np.uint8))


def ink_layer_rgba(bgr: np.ndarray, mask: np.ndarray, darkness: np.ndarray) -> Image.Image:
    """طبقة الكلام لوحدها بخلفية شفافة (PNG)."""
    m = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    vals = darkness[mask > 0]
    top = float(np.percentile(vals, 90)) if vals.size else 255.0
    alpha = np.clip(darkness.astype(np.float32) * (255.0 / max(top, 1.0)), 0, 255).astype(np.uint8)
    alpha = cv2.bitwise_and(alpha, m)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def erase_ink(bgr: np.ndarray, erase: np.ndarray, bg: np.ndarray, method: str = "texture",
              grow: int = 2) -> np.ndarray:
    """يمسح البكسلات اللي في erase ويكمّل الورقة مكانها."""
    if erase is None or not erase.any():
        return bgr.copy()
    if grow > 0:
        erase = cv2.dilate(erase, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    if method == "texture":
        out = texture_erase(bgr, erase)
        if out is not None:
            return out
        method = "fast"
    if method == "lama":
        try:
            from simple_lama_inpainting import SimpleLama   # pip install simple-lama-inpainting
            out = SimpleLama()(bgr_to_pil(bgr), Image.fromarray(erase))
            out = pil_to_bgr(out).copy()
            out = cv2.resize(out, (bgr.shape[1], bgr.shape[0]))
            res = bgr.copy()
            res[erase > 0] = out[erase > 0]
            return res
        except Exception:
            method = "opencv"
    if method == "opencv":
        return cv2.inpaint(bgr, erase, 5, cv2.INPAINT_TELEA)
    # fast: لون الورقة المقدّر + شوية حُبيبات الورق عشان ما يبانش مسطّح
    res = bgr.copy()
    noise = np.random.default_rng(0).normal(0, 2.0, bgr.shape).astype(np.int16)
    fill = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    soft = cv2.GaussianBlur(erase, (0, 0), 1.0).astype(np.float32)[..., None] / 255.0
    res = (fill * soft + bgr * (1 - soft)).astype(np.uint8)
    return res


def boxes_to_mask(shape, items, pad: int = 3, use_orig: bool = True) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    H, W = shape[:2]
    for it in items:
        g = it.get("_orig", it) if use_orig else it
        x, y, w, h = (int(round(float(g[k]))) for k in ("x", "y", "w", "h"))
        cv2.rectangle(m, (max(0, x - pad), max(0, y - pad)),
                      (min(W - 1, x + w + pad), min(H - 1, y + h + pad)), 255, -1)
    return m


# ------------------------------------------------------------- 2) قراءة النص

def find_tesseract():
    exe = shutil.which("tesseract")
    if exe:
        return exe
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if os.path.exists(p):
            return p
    return None


def available_engines():
    eng = []
    if find_tesseract():
        eng.append("Tesseract")
    for name, mod in (("EasyOCR", "easyocr"), ("PaddleOCR", "paddleocr")):
        try:
            __import__(mod)
            eng.append(name)
        except Exception:
            pass
    return eng


def ocr_tesseract(bgr, langs="ara+eng", psm=3):
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = find_tesseract()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    d = pytesseract.image_to_data(rgb, lang=langs, config=f"--psm {psm}",
                                  output_type=pytesseract.Output.DICT)
    lines = {}
    for i, word in enumerate(d["text"]):
        word = (word or "").strip()
        conf = float(d["conf"][i])
        if not word or conf < 0:
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        L = lines.setdefault(key, {"words": [], "confs": [], "box": [x, y, x + w, y + h]})
        L["words"].append((x, word))
        L["confs"].append(conf)
        b = L["box"]
        L["box"] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
    out = []
    for L in lines.values():
        text = " ".join(w for _, w in L["words"])
        x0, y0, x1, y1 = L["box"]
        out.append({"text": text, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                    "conf": round(float(np.mean(L["confs"])), 1)})
    return out


def ocr_easyocr(bgr, langs=("ar", "en")):
    import easyocr
    reader = easyocr.Reader(list(langs), gpu=False)
    out = []
    for box, text, conf in reader.readtext(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        out.append({"text": text, "x": int(min(xs)), "y": int(min(ys)),
                    "w": int(max(xs) - min(xs)), "h": int(max(ys) - min(ys)),
                    "conf": round(float(conf) * 100, 1)})
    return out


def ocr_paddle(bgr, lang="ar"):
    from paddleocr import PaddleOCR
    out = []
    try:                                   # PaddleOCR 3.x
        ocr = PaddleOCR(lang=lang, use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=False)
        for res in ocr.predict(bgr):
            r = res.json.get("res", res.json) if hasattr(res, "json") else res
            for text, score, poly in zip(r["rec_texts"], r["rec_scores"], r["rec_polys"]):
                poly = np.array(poly)
                x0, y0 = poly.min(0); x1, y1 = poly.max(0)
                out.append({"text": text, "x": int(x0), "y": int(y0), "w": int(x1 - x0),
                            "h": int(y1 - y0), "conf": round(float(score) * 100, 1)})
    except TypeError:                      # PaddleOCR 2.x
        ocr = PaddleOCR(lang=lang, use_angle_cls=False, show_log=False)
        for line in (ocr.ocr(bgr, cls=False) or [[]])[0] or []:
            poly, (text, score) = np.array(line[0]), line[1]
            x0, y0 = poly.min(0); x1, y1 = poly.max(0)
            out.append({"text": text, "x": int(x0), "y": int(y0), "w": int(x1 - x0),
                        "h": int(y1 - y0), "conf": round(float(score) * 100, 1)})
    return out


def run_ocr(bgr, engine="Tesseract", upscale=2.0, **kw):
    """upscale: تكبير الصورة قبل القراءة بيحسّن الدقة مع الخط الصغير."""
    src = bgr
    if upscale and upscale != 1:
        src = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    if engine == "EasyOCR":
        raw = ocr_easyocr(src)
    elif engine == "PaddleOCR":
        raw = ocr_paddle(src)
    else:
        raw = ocr_tesseract(src, kw.get("langs", "ara+eng"), kw.get("psm", 3))
    f = upscale or 1
    for r in raw:
        r["text"] = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", r["text"]).strip()
        for k in ("x", "y", "w", "h"):
            r[k] = int(round(r[k] / f))
    raw = [r for r in raw if r["text"]]
    raw.sort(key=lambda r: (r["y"], -r["x"]))
    return raw


def enrich_items(bgr, raw, mask, font_path):
    """يضيف لكل سطر: مقاس الخط التقريبي واللون والمحاذاة."""
    items = []
    for i, r in enumerate(raw):
        x, y, w, h = int(r["x"]), int(r["y"]), max(1, int(r["w"])), max(1, int(r["h"]))
        sub_m = mask[y:y + h, x:x + w] > 0
        sub = bgr[y:y + h, x:x + w]
        color = "#000000"
        if sub_m.any():
            px = sub[sub_m]
            dark = px[np.argsort(px.sum(1))[: max(1, len(px) // 3)]]   # أغمق تلت = لون الحبر
            b, g, rr = np.median(dark, 0)
            color = rgb_to_hex((rr, g, b))
        it = {"id": i + 1, "إظهار": True, "text": r["text"], "x": x, "y": y, "w": w, "h": h,
              "size": fit_font_size(r["text"], h, font_path), "color": color,
              "align": "يمين" if is_arabic(r["text"]) else "شمال", "conf": r.get("conf", 0)}
        it["_orig"] = {k: it[k] for k in ("text", "x", "y", "w", "h", "size", "color", "align")}
        items.append(it)
    return items


# ------------------------------------------------------- 3) رسم النص من جديد

_FONT_CACHE = {}


def get_font(path, size):
    size = max(4, int(round(size)))
    key = (path, size)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size,
                                                  layout_engine=ImageFont.Layout.RAQM if HAS_RAQM
                                                  else ImageFont.Layout.BASIC)
        except Exception:
            _FONT_CACHE[key] = ImageFont.load_default(size)
    return _FONT_CACHE[key]


def shape_text(text):
    """لو مفيش raqm: تشكيل الحروف العربي يدوي."""
    if HAS_RAQM or not is_arabic(text):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def _bbox(draw, text, font):
    kw = {"direction": "rtl", "language": "ar"} if HAS_RAQM and is_arabic(text) else {}
    return draw.textbbox((0, 0), shape_text(text), font=font, anchor="ls", **kw), kw


def fit_font_size(text, box_h, font_path):
    """مقاس الخط اللي يخلّي ارتفاع السطر = ارتفاع المربع."""
    if not font_path or not text:
        return max(6, int(box_h * 0.8))
    d = ImageDraw.Draw(Image.new("L", (10, 10)))
    (l, t, r, b), _ = _bbox(d, text, get_font(font_path, 100))
    hh = max(1, b - t)
    return int(max(6, round(100 * box_h / hh)))


def draw_items(base_bgr, items, font_path, fit_width=True):
    img = bgr_to_pil(base_bgr).convert("RGB")
    draw = ImageDraw.Draw(img)
    ref = "أبجد هوز Ag"
    for it in items:
        text = str(it.get("text") or "")
        if not text.strip():
            continue
        x, y, w, h = (float(it[k]) for k in ("x", "y", "w", "h"))
        size = float(it.get("size") or fit_font_size(text, h, font_path))
        lines = text.split("\n")
        font = get_font(font_path, size)
        if fit_width:   # لو الكلام أعرض من المربع صغّره شوية
            widest = max(_bbox(draw, ln, font)[0][2] - _bbox(draw, ln, font)[0][0] for ln in lines)
            if widest > w * 1.02 and widest > 0:
                font = get_font(font_path, size * w / widest)
        (rl, rt, rr, rb), _ = _bbox(draw, ref, font)
        line_h = (rb - rt) * 1.15
        top = y + h / 2 - line_h * len(lines) / 2
        fill = hex_to_rgb(it.get("color"))
        align = it.get("align") or ("يمين" if is_arabic(text) else "شمال")
        for i, ln in enumerate(lines):
            (l, t, r, b), kw = _bbox(draw, ln, font)
            base_y = top + i * line_h - rt + (line_h - (rb - rt)) / 2
            if align == "يمين":
                px = x + w - r
            elif align == "وسط":
                px = x + w / 2 - (l + r) / 2
            else:
                px = x - l
            draw.text((px, base_y), shape_text(ln), font=font, fill=fill, anchor="ls", **kw)
    return pil_to_bgr(img)


def is_changed(it):
    o = it.get("_orig")
    if not o:
        return True
    for k in ("text", "x", "y", "w", "h", "size", "color", "align"):
        a, b = it.get(k), o.get(k)
        if k in ("x", "y", "w", "h", "size"):
            if abs(float(a or 0) - float(b or 0)) > 0.5:
                return True
        elif str(a) != str(b):
            return True
    return False


def compose(bgr, items, mask, bg, font_path, mode="preserve", erase_method="fast",
            protect_lines=True, manual_erase=None, fit_width=True):
    """
    mode = preserve : السطور اللي ما اتغيرتش تفضل بشكلها الأصلي (مناسب لخط الإيد)
    mode = rerender : كل الكلام يتمسح ويتكتب من جديد بالخط المختار (مناسب للمطبوع)
    """
    shown = [it for it in items if it.get("إظهار", True)]
    if mode == "rerender":
        to_erase = [it for it in items if it.get("_orig")]
        to_draw = shown
    else:
        to_erase = [it for it in items if it.get("_orig") and (not it.get("إظهار", True) or is_changed(it))]
        to_draw = [it for it in shown if is_changed(it)]
    region = boxes_to_mask(bgr.shape, to_erase)
    if manual_erase:
        region = cv2.bitwise_or(region, boxes_to_mask(bgr.shape, manual_erase, pad=0, use_orig=False))
    erase = cv2.bitwise_and(mask, region)
    if protect_lines:
        erase = cv2.bitwise_and(erase, cv2.bitwise_not(lines_mask(mask)))
    base = erase_ink(bgr, erase, bg, erase_method)
    return draw_items(base, to_draw, font_path, fit_width)


def preview_boxes(bgr, items):
    img = bgr.copy()
    for it in items:
        x, y, w, h = (int(float(it[k])) for k in ("x", "y", "w", "h"))
        col = (0, 160, 0) if it.get("إظهار", True) else (0, 0, 220)
        if it.get("_orig") is None:
            col = (220, 120, 0)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.putText(img, str(it.get("id", "+")), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, col, 1, cv2.LINE_AA)
    return img


# -------------------------------------------------------- 4) التصدير لوورد

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
}
_DECL = " ".join(f'xmlns:{k}="{v}"' for k, v in NS.items())


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def export_docx(background_bgr, items, font_path) -> bytes:
    """صفحة وورد بنفس نسبة الصورة: الورقة النضيفة في الخلفية + كل سطر في مربع نص بمكانه."""
    from docx import Document
    from docx.oxml import parse_xml
    from docx.shared import Emu

    H, W = background_bgr.shape[:2]
    epp = PAGE_W_EMU / W                          # EMU لكل بكسل
    page_h = int(H * epp)
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Emu(PAGE_W_EMU), Emu(page_h)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin",
                 "header_distance", "footer_distance"):
        setattr(sec, side, Emu(0))
    doc.core_properties.comments = json.dumps({"wael_img": 1, "w": W, "h": H, "epp": epp})
    fam = font_family(font_path) if font_path else "Arial"

    p = doc.paragraphs[0] if doc.paragraphs else doc.add_paragraph()
    rid, _ = doc.part.get_or_add_image(io.BytesIO(png_bytes(background_bgr)))
    bg_xml = f'''<w:r {_DECL}><w:drawing><wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0"
 relativeHeight="1" behindDoc="1" locked="1" layoutInCell="1" allowOverlap="1">
 <wp:simplePos x="0" y="0"/>
 <wp:positionH relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionH>
 <wp:positionV relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionV>
 <wp:extent cx="{PAGE_W_EMU}" cy="{page_h}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/>
 <wp:docPr id="1" name="WAEL_BG"/><wp:cNvGraphicFramePr/>
 <a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
 <pic:pic><pic:nvPicPr><pic:cNvPr id="1" name="background.png"/><pic:cNvPicPr/></pic:nvPicPr>
 <pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
 <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{PAGE_W_EMU}" cy="{page_h}"/></a:xfrm>
 <a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>
 </a:graphicData></a:graphic></wp:anchor></w:drawing></w:r>'''
    p._p.append(parse_xml(bg_xml))

    for n, it in enumerate([i for i in items if i.get("إظهار", True)], start=2):
        x, y = int(float(it["x"]) * epp), int(float(it["y"]) * epp)
        cx, cy = max(1, int(float(it["w"]) * epp)), max(1, int(float(it["h"]) * epp))
        size_px = float(it.get("size") or fit_font_size(it["text"], it["h"], font_path))
        half_pt = max(2, int(round(size_px * epp / EMU_PER_PT * 2)))
        rtl = is_arabic(it["text"])
        jc = {"يمين": "right", "وسط": "center", "شمال": "left"}.get(it.get("align"), "right")
        if rtl and jc in ("right", "left"):        # في الفقرة العربي وورد بيعكس اليمين والشمال
            jc = "left" if jc == "right" else "right"
        color = (it.get("color") or "#000000").lstrip("#")
        paras = ""
        for line in str(it["text"]).split("\n"):
            paras += (f'<w:p><w:pPr>{"<w:bidi/>" if rtl else ""}<w:jc w:val="{jc}"/>'
                      f'<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
                      f'<w:r><w:rPr><w:rFonts w:ascii="{_esc(fam)}" w:hAnsi="{_esc(fam)}" w:cs="{_esc(fam)}"/>'
                      f'<w:color w:val="{color}"/><w:sz w:val="{half_pt}"/><w:szCs w:val="{half_pt}"/>'
                      f'{"<w:rtl/>" if rtl else ""}</w:rPr><w:t xml:space="preserve">{_esc(line)}</w:t></w:r></w:p>')
        tb = f'''<w:r {_DECL}><w:drawing><wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0"
 relativeHeight="{n + 10}" behindDoc="0" locked="0" layoutInCell="1" allowOverlap="1">
 <wp:simplePos x="0" y="0"/>
 <wp:positionH relativeFrom="page"><wp:posOffset>{x}</wp:posOffset></wp:positionH>
 <wp:positionV relativeFrom="page"><wp:posOffset>{y}</wp:posOffset></wp:positionV>
 <wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/>
 <wp:docPr id="{n}" name="WT_{it.get('id') or 'new'}"/><wp:cNvGraphicFramePr/>
 <a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape">
 <wps:wsp><wps:cNvSpPr txBox="1"/><wps:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
 <a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></wps:spPr>
 <wps:txbx><w:txbxContent>{paras}</w:txbxContent></wps:txbx>
 <wps:bodyPr rot="0" vert="horz" wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"><a:noAutofit/></wps:bodyPr>
 </wps:wsp></a:graphicData></a:graphic></wp:anchor></w:drawing></w:r>'''
        p._p.append(parse_xml(tb))
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def import_docx(data: bytes, old_items=None):
    """يقرا الوورد بعد ما عدّلته: النص والمكان والمقاس واللون لكل مربع."""
    from docx import Document
    doc = Document(io.BytesIO(data))
    try:
        meta = json.loads(doc.core_properties.comments or "{}")
    except Exception:
        meta = {}
    W = meta.get("w")
    epp = meta.get("epp") or (PAGE_W_EMU / W if W else None)
    if not epp:
        epp = doc.sections[0].page_width / 1000.0       # ملف مش من البرنامج: افترض عرض 1000 بكسل
    old = {str(it.get("id")): it for it in (old_items or [])}
    q = lambda t: "{%s}%s" % (NS[t.split(":")[0]], t.split(":")[1])
    items, new_id = [], 10000
    for anc in doc.element.body.iter(q("wp:anchor")):
        if any(a.tag == q("mc:Fallback") for a in anc.iterancestors()):
            continue
        txbx = anc.find(".//" + q("wps:txbx"))
        if txbx is None:
            continue
        docpr = anc.find(q("wp:docPr"))
        name = docpr.get("name", "") if docpr is not None else ""

        def off(tag):
            el = anc.find(q(tag))
            o = el.find(q("wp:posOffset")) if el is not None else None
            return int(o.text) if o is not None and o.text else 0

        ext = anc.find(q("wp:extent"))
        paras = []
        for p in txbx.iter(q("w:p")):
            paras.append("".join(t.text or "" for t in p.iter(q("w:t"))))
        text = "\n".join(paras).strip("\n")
        sz = txbx.find(".//" + q("w:sz"))
        col = txbx.find(".//" + q("w:color"))
        jc = txbx.find(".//" + q("w:jc"))
        bidi = txbx.find(".//" + q("w:bidi")) is not None
        jv = jc.get(q("w:val")) if jc is not None else ("left" if bidi else "left")
        if bidi and jv in ("left", "right"):
            jv = "right" if jv == "left" else "left"
        align = {"right": "يمين", "center": "وسط", "left": "شمال", "start": "يمين" if bidi else "شمال",
                 "end": "شمال" if bidi else "يمين"}.get(jv, "يمين")
        size_px = (int(sz.get(q("w:val"))) / 2 * EMU_PER_PT / epp) if sz is not None else None
        m = re.match(r"WT_(\d+)$", name)
        iid = int(m.group(1)) if m else None
        if iid is None:
            new_id += 1
            iid = new_id
        it = {"id": iid, "إظهار": True, "text": text,
              "x": round(off("wp:positionH") / epp, 1), "y": round(off("wp:positionV") / epp, 1),
              "w": round(int(ext.get("cx")) / epp, 1), "h": round(int(ext.get("cy")) / epp, 1),
              "size": round(size_px, 1) if size_px else None,
              "color": "#" + col.get(q("w:val")) if col is not None and col.get(q("w:val")) not in (None, "auto") else "#000000",
              "align": align, "conf": 100}
        if str(iid) in old and old[str(iid)].get("_orig"):
            it["_orig"] = old[str(iid)]["_orig"]
        items.append(it)
    found = {str(i["id"]) for i in items}
    for k, o in old.items():                # مربع اتمسح في الوورد = سطر يتشال
        if k not in found and o.get("_orig"):
            gone = dict(o); gone["إظهار"] = False
            items.append(gone)
    return items


# ------------------------------------------------------ 5) إزالة الخلفية

def remove_background(pil_img):
    from rembg import remove        # pip install rembg
    return remove(pil_img)


# ============================================================ واجهة البرنامج

def ui():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.markdown("""<style>
      html, body, [class*="css"], .stMarkdown, .stTextInput, label, p, h1, h2, h3 {direction: rtl; text-align: right;}
      .stTabs [data-baseweb="tab-list"] {direction: rtl;}
    </style>""", unsafe_allow_html=True)
    st.title(APP_TITLE)

    ss = st.session_state
    with st.sidebar:
        st.header("الصورة والخط")
        up = st.file_uploader("ارفع صورة الورقة", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"])
        fup = st.file_uploader("الخط (TTF) — ممكن فونت خط إيدك", type=["ttf", "otf"])
        if fup is not None:
            fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_font_" + fup.name)
            with open(fp, "wb") as f:
                f.write(fup.getvalue())
            ss.font_path = fp
        font_path = ss.get("font_path") or default_font_path()
        st.caption(f"الخط الحالي: {font_family(font_path) if font_path else 'افتراضي'}")
        st.divider()
        st.subheader("ضبط فصل الحبر")
        window = st.slider("حجم النافذة", 11, 101, 31, 2)
        kval = st.slider("الحساسية (k)", 0.05, 0.5, 0.2, 0.01)
        contrast = st.slider("أقل فرق عن لون الورقة", 5, 100, 25)
        min_area = st.slider("تجاهل النقط الأصغر من (بكسل)", 1, 100, 6)
        stroke = st.slider("أقصى سُمك للخط", 5, 61, 15, 2)
        erase_method = st.selectbox("طريقة المسح", ["texture", "fast", "opencv", "lama"],
                                    format_func={"texture": "نسيج الورق + تكميل السطور (الأفضل)",
                                                 "fast": "سريع (لون واحد)", "opencv": "OpenCV",
                                                 "lama": "ذكاء اصطناعي LaMa (لو متسطب)"}.get)
        protect = st.checkbox("حماية الحدود والجداول من المسح", True)

    if up is None:
        st.info("ارفع صورة الورقة من الشريط الجانبي عشان تبدأ.")
        return
    raw_bytes = up.getvalue()
    if ss.get("img_key") != (up.name, len(raw_bytes)):
        ss.img_key = (up.name, len(raw_bytes))
        ss.rows = []
        ss.manual = []
    bgr = pil_to_bgr(Image.open(io.BytesIO(raw_bytes)))

    @st.cache_data(show_spinner="بفصل الحبر عن الورقة…")
    def _mask(b, window, kval, contrast, min_area, stroke):
        img = pil_to_bgr(Image.open(io.BytesIO(b)))
        return ink_mask(img, window, kval, contrast, min_area, stroke)

    mask, bg, dark = _mask(raw_bytes, window, kval, contrast, min_area, stroke)

    t1, t2, t3, t4 = st.tabs(["① فصل الكلام عن الورقة", "② قراءة النص وتعديله",
                              "③ وورد: تصدير واسترجاع", "④ إزالة خلفية صورة"])

    # ---------------- ① فصل
    with t1:
        all_erase = mask if not protect else cv2.bitwise_and(mask, cv2.bitwise_not(lines_mask(mask)))
        clean = erase_ink(bgr, all_erase, bg, erase_method)
        layer = ink_layer_rgba(bgr, mask, dark)
        c1, c2, c3 = st.columns(3)
        c1.image(bgr_to_pil(bgr), caption="الأصل", width="stretch")
        c2.image(layer, caption="الكلام لوحده (خلفية شفافة)", width="stretch")
        c3.image(bgr_to_pil(clean), caption="الورقة من غير كلام", width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("تحميل طبقة الكلام PNG", png_bytes(layer), "ink_layer.png", "image/png")
        d2.download_button("تحميل الورقة النضيفة PNG", png_bytes(clean), "clean_paper.png", "image/png")
        st.caption("لو فيه كلام ما اتمسحش: زوّد «أقصى سُمك للخط» أو قلّل «أقل فرق». لو الورقة نفسها بتتمسح: زوّد «أقل فرق».")

    # ---------------- ② OCR وتعديل
    with t2:
        engines = available_engines()
        if not engines:
            st.error("مفيش محرك قراءة متسطب. سطّب Tesseract (بالعربي) أو: pip install easyocr")
        c1, c2, c4, c3 = st.columns([2, 1, 1, 1])
        engine = c1.selectbox("محرك القراءة", engines or ["Tesseract"])
        up_f = c4.selectbox("تكبير قبل القراءة", [1.0, 1.5, 2.0, 3.0], index=2)
        psm = c2.selectbox("نوع الصفحة (Tesseract)", [3, 4, 6, 11], format_func={
            3: "تلقائي", 4: "أعمدة", 6: "كتلة واحدة", 11: "كلام متفرّق"}.get)
        if c3.button("اقرا النص", type="primary", disabled=not engines):
            with st.spinner("بقرا النص…"):
                raw = run_ocr(bgr, engine, upscale=up_f, psm=psm)
                ss.rows = enrich_items(bgr, raw, mask, font_path)

        if ss.get("rows"):
            cols = ["id", "إظهار", "text", "x", "y", "w", "h", "size", "color", "align", "conf"]
            df = pd.DataFrame([{k: it.get(k) for k in cols} for it in ss.rows])
            st.caption("عدّل النص أو المكان أو المقاس. شيل علامة «إظهار» عشان تمسح السطر. "
                       "ضيف صف جديد تحت عشان تكتب كلام جديد (حط x وy وw وh). استخدم \\n لسطر جديد.")
            ed = st.data_editor(df, num_rows="dynamic", width="stretch", key="ed_" + str(ss.img_key),
                                column_config={
                                    "id": st.column_config.NumberColumn("رقم", disabled=True),
                                    "text": st.column_config.TextColumn("النص", width="large"),
                                    "align": st.column_config.SelectboxColumn("المحاذاة", options=["يمين", "وسط", "شمال"]),
                                    "conf": st.column_config.NumberColumn("الثقة %", disabled=True),
                                })
            origs = {it["id"]: it.get("_orig") for it in ss.rows}
            items = []
            for _, row in ed.iterrows():
                r = {k: (None if pd.isna(v) else v) for k, v in row.items()}
                if r.get("x") is None or r.get("y") is None or not r.get("w") or not r.get("h"):
                    continue
                r["text"] = str(r.get("text") or "").replace("\\n", "\n")
                r["إظهار"] = bool(r.get("إظهار", True)) if r.get("إظهار") is not None else True
                r["color"] = r.get("color") or "#000000"
                if r.get("id") is not None and int(r["id"]) in origs:
                    r["id"] = int(r["id"]); r["_orig"] = origs[r["id"]]
                else:
                    r["id"] = None; r["_orig"] = None
                items.append(r)
            # سطور اتمسحت من الجدول = تتشال من الصورة
            kept = {it["id"] for it in items if it["id"] is not None}
            for it in ss.rows:
                if it.get("_orig") and it["id"] not in kept:
                    g = dict(it); g["إظهار"] = False; items.append(g)

            st.markdown("**مسح يدوي لأي منطقة** (مستطيل بالبكسل)")
            man = st.data_editor(pd.DataFrame(ss.get("manual") or [], columns=["x", "y", "w", "h"]),
                                 num_rows="dynamic", key="man_" + str(ss.img_key))
            manual = [dict(r) for _, r in man.dropna().iterrows()]

            m1, m2 = st.columns(2)
            mode = m1.radio("طريقة إعادة الرسم", ["preserve", "rerender"], horizontal=True, format_func={
                "preserve": "حافظ على الأصل وغيّر المعدّل بس (خط إيد)",
                "rerender": "اكتب كل الكلام من جديد بالخط (مطبوع)"}.get)
            fitw = m2.checkbox("صغّر الكلام لو أعرض من المربع", True)
            out = compose(bgr, items, mask, bg, font_path, mode, erase_method, protect, manual, fitw)
            ss.cur_items = items
            c1, c2 = st.columns(2)
            c1.image(bgr_to_pil(preview_boxes(bgr, items)), caption="السطور المقروءة (أخضر=ظاهر، أحمر=هيتمسح، أزرق=جديد)",
                     width="stretch")
            c2.image(bgr_to_pil(out), caption="النتيجة", width="stretch")
            st.download_button("تحميل الصورة النهائية PNG", png_bytes(out), "result.png", "image/png", type="primary")

    # ---------------- ③ وورد
    with t3:
        items = ss.get("cur_items") or ss.get("rows") or []
        if not items:
            st.info("اقرا النص الأول من التاب ②.")
        else:
            region = cv2.bitwise_and(mask, boxes_to_mask(bgr.shape, [i for i in items if i.get("_orig")]))
            if protect:
                region = cv2.bitwise_and(region, cv2.bitwise_not(lines_mask(mask)))
            background = erase_ink(bgr, region, bg, erase_method)
            st.download_button("① تحميل ملف وورد للتعديل", export_docx(background, items, font_path),
                               "editable.docx",
                               "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                               type="primary")
            st.caption("افتح الملف في وورد: كل سطر في مربع نص تقدر تحرّكه وتكبّره وتغيّر كلامه. "
                       "احفظه وارفعه هنا تاني.")
            back = st.file_uploader("② ارفع ملف الوورد بعد التعديل", type=["docx"], key="docx_back")
            if back is not None:
                new_items = import_docx(back.getvalue(), ss.get("rows"))
                mode2 = st.radio("طريقة إعادة الرسم ", ["preserve", "rerender"], horizontal=True, format_func={
                    "preserve": "حافظ على الأصل وغيّر المعدّل بس", "rerender": "اكتب كل الكلام من جديد"}.get)
                out2 = compose(bgr, new_items, mask, bg, font_path, mode2, erase_method, protect)
                st.image(bgr_to_pil(out2), caption="الصورة بعد تعديلات الوورد", width="stretch")
                st.download_button("③ تحميل الصورة PNG", png_bytes(out2), "result_from_word.png", "image/png")

    # ---------------- ④ إزالة خلفية
    with t4:
        st.caption("لأي صورة (شخص، شعار، منتج): بيشيل الخلفية ويسيب الموضوع. يحتاج: pip install rembg")
        if st.button("شيل الخلفية"):
            try:
                with st.spinner("بشيل الخلفية… (أول مرة بينزّل الموديل)"):
                    cut = remove_background(Image.open(io.BytesIO(raw_bytes)))
                st.image(cut, width="stretch")
                st.download_button("تحميل PNG شفاف", png_bytes(cut), "no_background.png", "image/png")
            except ImportError:
                st.error("سطّب الأول: pip install rembg")


def _in_streamlit():
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if _in_streamlit():
    ui()
elif __name__ == "__main__":
    subprocess.call([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__),
                     "--server.maxUploadSize", "200"])
