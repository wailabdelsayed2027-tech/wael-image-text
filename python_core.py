# -*- coding: utf-8 -*-
# قلب البرنامج بلغة بايثون — بيشتغل جوه المتصفح (Pyodide) ومحتاج numpy بس
import io, json, re, zipfile
import xml.etree.ElementTree as ET
import numpy as np

STATE = {}
PAGE_W_EMU = 7560000      # 21 سم
EMU_PER_PT = 12700


def _b(x):
    """بيانات جاية من الجافاسكريبت (Uint8Array) → bytes."""
    if hasattr(x, "to_bytes"):
        return x.to_bytes()
    if hasattr(x, "to_py"):
        return bytes(x.to_py())
    return bytes(x)


def font_family_name(data):
    """اسم عائلة الخط من ملف TTF/OTF (عشان وورد يلاقي نفس الخط)."""
    import struct
    d = _b(data)
    try:
        num = struct.unpack(">H", d[4:6])[0]
        for i in range(num):
            tag, _, off, ln = struct.unpack(">4sIII", d[12 + 16 * i: 28 + 16 * i])
            if tag != b"name":
                continue
            fmt, cnt, so = struct.unpack(">HHH", d[off:off + 6])
            best = None
            for j in range(cnt):
                pid, eid, lid, nid, l2, o2 = struct.unpack(">HHHHHH", d[off + 6 + 12 * j: off + 18 + 12 * j])
                if nid not in (1, 16):
                    continue
                raw = d[off + so + o2: off + so + o2 + l2]
                txt = raw.decode("utf-16-be", "ignore") if pid in (0, 3) else raw.decode("latin-1", "ignore")
                score = (nid == 1) * 2 + (pid == 3) + (lid in (0x409, 0))
                if txt and (best is None or score > best[0]):
                    best = (score, txt)
            return best[1] if best else ""
    except Exception:
        pass
    return ""


# ------------------------------------------------------------ أدوات numpy
def _integral(a):
    c = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    return c


def box_mean(a, r):
    """متوسط نافذة (2r+1) حوالين كل بكسل."""
    H, W = a.shape
    c = _integral(a.astype(np.float64))
    y0 = np.clip(np.arange(H) - r, 0, H); y1 = np.clip(np.arange(H) + r + 1, 0, H)
    x0 = np.clip(np.arange(W) - r, 0, W); x1 = np.clip(np.arange(W) + r + 1, 0, W)
    s = c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]
    n = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return s / n


def _shift_reduce(a, r, fn, axis):
    out = a.copy()
    n = a.shape[axis]
    for d in range(1, r + 1):
        if d >= n:
            break
        sl_a = [slice(None)] * a.ndim; sl_b = [slice(None)] * a.ndim
        sl_a[axis] = slice(d, None); sl_b[axis] = slice(None, -d)
        out[tuple(sl_a)] = fn(out[tuple(sl_a)], a[tuple(sl_b)])
        out[tuple(sl_b)] = fn(out[tuple(sl_b)], a[tuple(sl_a)])
    return out


def max_filter(a, r):
    return _shift_reduce(_shift_reduce(a, r, np.maximum, 0), r, np.maximum, 1)


def downscale(a, s):
    H, W = a.shape[:2]
    h, w = H // s, W // s
    a = a[:h * s, :w * s].astype(np.float32)
    return a.reshape(h, s, w, s, *a.shape[2:]).mean((1, 3))


def upscale(a, H, W):
    """تكبير خطّي (bilinear) لصورة 2D أو 3D."""
    h, w = a.shape[:2]
    ys = np.clip((np.arange(H) + 0.5) * h / H - 0.5, 0, h - 1)
    xs = np.clip((np.arange(W) + 0.5) * w / W - 0.5, 0, w - 1)
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, w - 1)
    fy = (ys - y0).astype(np.float32).reshape((H, 1) + (1,) * (a.ndim - 2))
    fx = (xs - x0).astype(np.float32).reshape((1, W) + (1,) * (a.ndim - 2))
    rows = a[y0] * (1 - fy) + a[y1] * fy
    return rows[:, x0] * (1 - fx) + rows[:, x1] * fx


def dilate_bin(m, r):
    if r <= 0:
        return m
    return box_mean(m.astype(np.float32), r) > 1e-6


def runs_mask(m, L, axis):
    """البكسلات اللي جزء من خط مستقيم طوله ≥ L (حدود وجداول)."""
    a = m if axis == 1 else m.T
    H, W = a.shape
    if L > W:
        return np.zeros_like(m)
    c = np.zeros((H, W + 1), np.int32); c[:, 1:] = a.cumsum(1)
    starts = np.zeros((H, W), bool)
    starts[:, :W - L + 1] = (c[:, L:] - c[:, :W - L + 1]) == L
    cs = np.zeros((H, W + 1), np.int32); cs[:, 1:] = starts.cumsum(1)
    idx = np.arange(W)
    lo = np.maximum(0, idx - L + 1)
    cov = (cs[:, idx + 1] - cs[:, lo]) > 0
    return cov if axis == 1 else cov.T


# ------------------------------------------------------- فصل الحبر عن الورقة
def estimate_background(img, stroke=15):
    H, W = img.shape[:2]
    s = 4 if min(H, W) > 800 else 2
    small = downscale(img, s)
    r = max(1, stroke // s)
    # إغلاق مورفولوجي (تكبير الفاتح ثم الغامق): بيشيل الحبر من غير ما يفتّح لون الورقة
    bg = np.stack([-max_filter(-max_filter(small[..., c], r), r) for c in range(3)], -1)
    bg = np.stack([box_mean(bg[..., c], max(1, r // 2)) for c in range(3)], -1).astype(np.float32)
    return np.clip(upscale(bg, H, W), 0, 255).astype(np.uint8)


def analyze(buf, W, H, window=31, k=0.2, contrast=25, stroke=15, min_nb=3):
    rgba = np.frombuffer(_b(buf), np.uint8).reshape(H, W, 4)
    img = rgba[..., :3].copy()
    gray = (img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114).astype(np.float32)
    bg = estimate_background(img, int(stroke))
    bg_gray = (bg[..., 0] * 0.299 + bg[..., 1] * 0.587 + bg[..., 2] * 0.114).astype(np.float32)
    dark = np.clip(bg_gray - gray, 0, 255)
    r = int(window) // 2
    m = box_mean(gray, r); sq = box_mean(gray * gray, r)
    sd = np.sqrt(np.maximum(sq - m * m, 0))
    thr = m * (1 + float(k) * (sd / 128.0 - 1))
    mask = (gray < thr) & (dark > float(contrast))
    if min_nb > 1:     # شيل النقط الصغيرة (وسخ/حبيبات الورق)
        mask &= box_mean(mask.astype(np.float32), 1) * 9 >= min_nb - 0.5
    STATE.update(img=img, bg=bg, dark=dark, mask=mask, W=W, H=H, stroke=int(stroke))
    weak = dark > max(6.0, 0.35 * float(contrast))      # حتى السطور الفاتحة (سطور الكراسة) وأطراف الحروف الباهتة
    STATE["weak"] = weak
    Lh, Lv = max(80, W // 25), max(80, H // 25)
    hl = runs_mask(weak, Lh, 1); vl = runs_mask(weak, Lv, 0)
    STATE.update(hl=_shift(hl, 1, 0) | hl | _shift(hl, -1, 0), vl=_shift(vl, 0, 1) | vl | _shift(vl, 0, -1))
    _detect_dotted(mask | weak, int(stroke))
    try:
        _detect_rules(int(stroke), float(contrast))
    except Exception:
        STATE.update(rules=[], rband=np.zeros_like(mask), rl=np.zeros_like(mask))
    return int(mask.sum())


def _close_h(m, g):
    """قفل أفقي: يوصّل النقط اللي بينها مسافة أقل من g."""
    if g <= 0:
        return m
    d = m.copy()
    for k in range(1, g + 1):
        d[:, k:] |= m[:, :-k]
    e = d.copy()
    for k in range(1, g + 1):
        e[:, :-k] &= d[:, k:]
    return e


def _detect_dotted(ink, s):
    """
    يلاقي السطور المنقّطة (..........) ويحسب المسافة بين النقط (الإيقاع)،
    عشان لما الكلام اللي فوقها يتمسح، النقط تتكمّل بنفس الإيقاع ومكانها بالظبط.
    """
    H, W = ink.shape
    s = max(4, s)
    L = max(120, W // 8)
    cand = runs_mask(_close_h(ink, min(3 * s, 40)), L, 1)
    thick = runs_mask(cand, max(5, int(0.7 * s)), 0)          # الكلام بيبقى سميك، النقط رفيعة
    thin = cand & ~thick & ~STATE["hl"]
    rows = thin.sum(1) >= 0.5 * L
    dper = np.zeros((H, W), np.int16)
    dl = np.zeros((H, W), bool)
    bands = []
    y = 0
    while y < H:
        if not rows[y]:
            y += 1
            continue
        y0 = y
        while y < H and rows[y]:
            y += 1
        y1 = y
        if y1 - y0 > max(10, s):                                  # أعرض من سطر نقط
            continue
        Y0, Y1 = max(0, y0 - 2), min(H, y1 + 2)
        cols = np.where(thin[y0:y1].any(0))[0]
        if len(cols) < L * 0.5:
            continue
        X0, X1 = int(cols.min()), int(cols.max()) + 1
        txt = dilate_bin(thick[Y0:Y1, X0:X1], 2).any(0)          # أعمدة فيها كلام راكب على النقط
        prof = ink[Y0:Y1, X0:X1].any(0).astype(np.float32)
        best, P = 0.0, 0
        for lag in range(5, min(4 * s, 80)):
            a, b = prof[:-lag], prof[lag:]
            ok = ~(txt[:-lag] | txt[lag:])
            if ok.sum() < 50:
                continue
            sc = float((a * b)[ok].mean() / max(1e-6, a[ok].mean()))
            if sc > best + 0.02:
                best, P = sc, lag
        def score(lag):
            a_, b_ = prof[:-lag], prof[lag:]; ok_ = ~(txt[:-lag] | txt[lag:])
            return float((a_ * b_)[ok_].mean() / max(1e-6, a_[ok_].mean())) if ok_.sum() > 30 else 0.0
        if P:                                                     # الإيقاع الأساسي (مش مضاعفه)
            for dv in (6, 5, 4, 3, 2):
                if P % dv == 0 and P // dv >= 5 and score(P // dv) >= best - 0.12:
                    P = P // dv; best = score(P); break
        nt = prof[~txt]
        runs = int(((nt[1:] > 0) & (nt[:-1] == 0)).sum()) if nt.size > 1 else 0
        if P and (runs < 0.5 * nt.size / P or runs < 12):
            continue                                              # النقط لازم تبقى كتير ومتكررة
        # النقط منتظمة: أطوال النقط والمسافات بينها متقاربة (الكلام مش كده)
        ntc = (nt > 0).astype(np.int8)
        e0 = np.flatnonzero(np.diff(np.r_[0, ntc, 0]))
        for st_, en_ in zip(e0[0::2], e0[1::2]):                  # شيل النقط الصغيرة أوي (وسخ)
            if en_ - st_ <= 2:
                ntc[st_:en_] = 0
        edges = np.flatnonzero(np.diff(np.r_[0, ntc, 0]))
        on = edges[1::2] - edges[0::2]
        off = edges[2::2] - edges[1:-1:2] if len(edges) > 2 else np.array([1])
        off = off[off < 3 * P] if P else off
        def regular(v):
            if len(v) < 6:
                return 0.0
            md = float(np.median(v))
            return float((np.abs(v - md) <= max(1.5, 0.4 * md)).mean())
        if regular(on) < 0.65 or regular(off) < 0.65:
            continue
        duty = float(prof[~txt].mean()) if (~txt).sum() else 1.0
        if P >= 4:                                                # النقط: عند نص المسافة المفروض مفيش تطابق
            h2 = P // 2; a2, b2 = prof[:-h2], prof[h2:]; ok2 = ~(txt[:-h2] | txt[h2:])
            half = float((a2 * b2)[ok2].mean() / max(1e-6, a2[ok2].mean())) if ok2.sum() else 1.0
            if best - half < 0.3:
                continue
        if P == 0 or best < 0.6 or (~txt).sum() < 0.4 * len(txt) or not (0.08 < duty < 0.75):
            continue                                              # مش سطر نقط (غالبًا جزء من الكلام)
        dper[Y0:Y1, X0:X1] = P
        dl[Y0:Y1, X0:X1] = ink[Y0:Y1, X0:X1] & ~dilate_bin(thick[Y0:Y1, X0:X1], 1)
        bands.append((Y0, Y1, X0, X1, P))
    STATE.update(dper=dper, dl=dl, dbands=bands)


def lines_mask(frac=25):
    return STATE["hl"] | STATE["vl"] | STATE.get("dl", False) | STATE.get("rl", False)


def _rgba(rgb, alpha=None):
    H, W = rgb.shape[:2]
    a = np.full((H, W, 1), 255, np.uint8) if alpha is None else alpha.reshape(H, W, 1).astype(np.uint8)
    return np.concatenate([rgb.astype(np.uint8), a], -1).tobytes()


def ink_rgba():
    mask, dark, img = STATE["mask"], STATE["dark"], STATE["img"]
    vals = dark[mask]
    top = float(np.percentile(vals, 90)) if vals.size else 255.0
    alpha = np.clip(dark * (255.0 / max(top, 1.0)), 0, 255) * dilate_bin(mask, 1)
    return _rgba(img, alpha)


def _shift(a, dy, dx, fill=0):
    """إزاحة مصفوفة بمقدار (dy, dx) بكسل."""
    out = np.full_like(a, fill)
    H, W = a.shape[:2]
    if abs(dy) >= H or abs(dx) >= W:
        return out
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = a[ys, xs]
    return out


def _borrow(target, valid, resid, fill, offsets):
    """لكل بكسل في target: خُد قيمة resid من أقرب إزاحة مصدرها valid."""
    todo = target.copy()
    for dy, dx in offsets:
        if not todo.any():
            break
        ok = todo & _shift(valid, dy, dx, fill=False)
        if ok.any():
            fill[ok] = _shift(resid, dy, dx)[ok]
            todo &= ~ok
    return todo


def _erase(erase, grow=None, protect=True, halo=True):
    """نفس المسح، بس على الحتة اللي فيها مسح وحواليها (أسرع بكتير)، ومع التقاط الأطراف الباهتة."""
    if not erase.any():
        return STATE["img"].copy()
    s = max(4, int(STATE.get("stroke", 15)))
    if grow is None:
        grow = max(2, s // 6)
    # أطراف الحروف الباهتة (ضغط JPEG / غباشة): بكسل باهت لازق في الحبر = جزء منه
    if halo:
        erase = erase | (STATE["weak"] & dilate_bin(erase, grow + 2) & ~(STATE["hl"] | STATE["vl"]))
    H, W = erase.shape
    ys, xs = np.where(erase)
    P = 31 * s + 16
    y0, y1 = max(0, ys.min() - P), min(H, ys.max() + P + 1)
    x0, x1 = max(0, xs.min() - P), min(W, xs.max() + P + 1)
    if (y1 - y0) * (x1 - x0) > 0.8 * H * W:
        return _erase_full(erase, grow, protect)
    keys = ("img", "bg", "mask", "hl", "vl", "weak", "dper", "dl", "rband")
    full = {k: STATE[k] for k in keys}
    try:
        for k in keys:
            STATE[k] = full[k][y0:y1, x0:x1]
        STATE["_off"] = (int(y0), int(x0))
        part = _erase_full(erase[y0:y1, x0:x1], grow, protect)
        mod_part = STATE.get("_modified")
    finally:
        STATE.update(full)
        STATE["_off"] = (0, 0)
    out = full["img"].copy()
    out[y0:y1, x0:x1] = part
    mod = np.zeros((H, W), bool); mod[y0:y1, x0:x1] = mod_part
    STATE["_modified"] = mod
    return out


def _erase_full(erase, grow=None, protect=True):
    """
    يمسح البكسلات ويكمّل الورقة مكانها بنسيج الورقة الحقيقي:
    - الحُبيبات بتتاخد من مكان نضيف قريب وتتركّب على لون الورقة المحسوب.
    - لو الكلام كان راكب على سطر كراسة أو خط جدول، السطر بيتكمّل من الحتة النضيفة اللي جنبه.
    - أي بكسل برّه منطقة المسح بيفضل زي الأصل بالظبط (من غير أي ضغط أو تصغير).
    """
    img, bg, mask = STATE["img"], STATE["bg"], STATE["mask"]
    if not erase.any():
        return img.copy()
    if grow is None:
        grow = max(2, int(STATE.get("stroke", 15)) // 6)
    erase = dilate_bin(erase, grow)
    hl, vl = STATE["hl"], STATE["vl"]
    resid = img.astype(np.int16) - bg.astype(np.int16)
    fill = np.zeros_like(resid)
    s = max(4, int(STATE.get("stroke", 15)))
    steps = [k * s for k in (1, 2, 3, 4, 6, 8, 11, 15, 20, 30)]
    rest = erase.copy()
    if protect and STATE.get("rules"):
        oy, ox = STATE.get("_off", (0, 0))
        tgt = rest & STATE["rband"]
        drawn = _render_rules(tgt, fill, oy, ox)
        rest &= ~drawn
    if protect:
        # 1) السطور الأفقية: كمّلها أفقيًا من السطر نفسه
        tgt = erase & hl
        left = _borrow(tgt, hl & ~erase, resid, fill, [o for d in steps for o in ((0, d), (0, -d))])
        rest &= ~(tgt & ~left)
        # 2) الخطوط الرأسية: كمّلها رأسيًا
        tgt = rest & vl
        left = _borrow(tgt, vl & ~erase, resid, fill, [o for d in steps for o in ((d, 0), (-d, 0))])
        rest &= ~(tgt & ~left)
        # 3) السطور المنقّطة: كمّل النقط بنفس الإيقاع (مضاعفات المسافة بين النقط) فتيجي في مكانها بالظبط
        dper = STATE.get("dper")
        if dper is not None and dper.any():
            for P in np.unique(dper[rest]):
                if P <= 0:
                    continue
                band = dper == P
                tgt = rest & band
                left = _borrow(tgt, band & ~erase, resid, fill, [o for k in range(1, 80) for o in ((0, int(k * P)), (0, -int(k * P)))])
                rest &= ~(tgt & ~left)
    # 3) باقي المكان: حُبيبات ورق من مكان نضيف (مش حبر ومش سطر)
    bad = erase | dilate_bin(mask, max(3, s // 2)) | dilate_bin(hl | vl, 1) | dilate_bin(STATE.get("dper", np.zeros(1)) > 0, 1) if STATE.get("dper") is not None else erase | dilate_bin(mask, max(3, s // 2)) | dilate_bin(hl | vl, 1)   # بعيد عن الحروف (ألوان الضغط حواليها)
    offs = []
    for d in steps[:8]:
        offs += [(-d, 0), (d, 0), (0, d), (0, -d), (-d, d), (d, -d)]
    tex = rest.copy()                      # البكسلات اللي اتكمّلت بنسيج الورق (مش من السطور)
    left = _borrow(rest, ~bad, resid, fill, offs)
    if left.any():
        fill[left] = np.random.default_rng(0).normal(0, 2.0, (int(left.sum()), 3)).astype(np.int16)
    patched = np.clip(bg.astype(np.int16) + fill, 0, 255).astype(np.float32)
    # مطابقة الإضاءة واللون مع الورقة اللي حوالين المسح عشان مكان المسح ما يبانش
    ring = dilate_bin(erase, max(3, s // 3)) & ~erase & ~dilate_bin(mask, 1)
    R = max(6, s)
    rw = box_mean(ring.astype(np.float32), R)
    ew = box_mean(tex.astype(np.float32), R)
    ok = (rw > 0.02) & (ew > 0.02)
    for c in range(3):
        mr = box_mean(img[..., c].astype(np.float32) * ring, R) / np.maximum(rw, 1e-6)
        mf = box_mean(patched[..., c] * tex, R) / np.maximum(ew, 1e-6)
        corr = np.where(ok, mr - mf, 0)
        patched[..., c] = np.where(tex, patched[..., c] + corr, patched[..., c])
    patched = np.clip(patched, 0, 255)
    soft = box_mean(erase.astype(np.float32), 1)[..., None]
    out = (patched * soft + img * (1 - soft) + 0.5).astype(np.uint8)
    keep = ~dilate_bin(erase, 1)
    out[keep] = img[keep]
    STATE["_modified"] = ~keep
    return out


def _text_core():
    """حبر الكلام نفسه (من غير السطور الطويلة)."""
    return STATE["mask"] & ~(STATE["hl"] | STATE["vl"] | STATE.get("dl", False) | STATE.get("rl", False))


def clean_rgba(protect=True):
    erase = STATE["mask"].copy()
    if protect:                       # الحبر اللي هو سطر بس (مش كلام راكب عليه) يفضل
        erase &= ~(lines_mask() & ~dilate_bin(_text_core(), 2))
    return _rgba(_erase(erase, protect=protect))


def boxes_mask(boxes, pad=3):
    H, W = STATE["H"], STATE["W"]
    m = np.zeros((H, W), bool)
    for b in boxes:
        x, y, w, h = (int(round(float(b[k]))) for k in ("x", "y", "w", "h"))
        m[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)] = True
    return m


def _grow_strokes(seed, core, max_iter=400):
    """الاستيكة الذكية: من النقط اللي لمستها، كمّل على الحرف/الكلمة كلها (الحبر المتصل بيها)."""
    H, W = core.shape
    ys, xs = np.where(seed)
    s = max(4, int(STATE.get("stroke", 15)))
    P = 12 * s
    y0, y1 = max(0, ys.min() - P), min(H, ys.max() + P + 1)
    x0, x1 = max(0, xs.min() - P), min(W, xs.max() + P + 1)
    c = core[y0:y1, x0:x1]
    cur = seed[y0:y1, x0:x1] & c
    for _ in range(max_iter):
        nxt = cur.copy()
        nxt[1:] |= cur[:-1]; nxt[:-1] |= cur[1:]; nxt[:, 1:] |= cur[:, :-1]; nxt[:, :-1] |= cur[:, 1:]
        nxt[1:, 1:] |= cur[:-1, :-1]; nxt[:-1, :-1] |= cur[1:, 1:]; nxt[1:, :-1] |= cur[:-1, 1:]; nxt[:-1, 1:] |= cur[1:, :-1]
        nxt &= c
        if nxt.sum() == cur.sum():
            break
        cur = nxt
    out = np.zeros_like(seed)
    out[y0:y1, x0:x1] = cur
    return out


def _brush(brush):
    """فرشة المستخدم: 1 = استيكة للكلام بس (الورقة تفضل)، 2 = امسح كل حاجة تحت الفرشة،
    3 = استيكة ذكية (بتمسح الكلمة كلها اللي لمستها)."""
    if brush is None or type(brush).__name__ in ("JsNull", "JsUndefined") or not hasattr(brush, "__len__") and not hasattr(brush, "to_bytes"):
        return None, None
    b = np.frombuffer(_b(brush), np.uint8).reshape(STATE["H"], STATE["W"])
    if not b.any():
        return None, None
    ink = b == 1
    smart = b == 3
    if smart.any():
        ink = ink | _grow_strokes(dilate_bin(smart, 1), dilate_bin(_text_core(), 1))
    return ink, b == 2


def _erase_from(boxes_json, protect, brush=None):
    boxes = json.loads(boxes_json)
    region = boxes_mask([b for b in boxes if not b.get("manual")]) | \
        boxes_mask([b for b in boxes if b.get("manual")], pad=0)
    b_ink, b_all = _brush(brush)
    if b_ink is not None:
        region |= b_ink
    erase = STATE["mask"] & region
    if protect:
        erase &= ~(lines_mask() & ~dilate_bin(_text_core(), 2))
    if b_all is not None:
        erase |= b_all
    return erase


def erase_boxes_rgba(boxes_json, protect=True, brush=None):
    """يمسح الحبر جوه المربعات وتحت الاستيكة، ويسيب الورقة والحدود."""
    return _rgba(_erase(_erase_from(boxes_json, protect, brush), protect=protect))


def box_colors(boxes_json):
    img, mask = STATE["img"], STATE["mask"]
    out = []
    for b in json.loads(boxes_json):
        x, y, w, h = (int(round(float(b[k]))) for k in ("x", "y", "w", "h"))
        sub, sm = img[y:y + h, x:x + w], mask[y:y + h, x:x + w]
        col = "#000000"
        if sm.any():
            px = sub[sm].astype(int)
            dark = px[np.argsort(px.sum(1))[:max(1, len(px) // 3)]]
            col = "#%02x%02x%02x" % tuple(int(v) for v in np.median(dark, 0))
        out.append(col)
    return json.dumps(out)


def remove_bg_rgba(tol=40, soft=20):
    """إزالة خلفية بلون واحد (لون الأطراف): للصور اللي خلفيتها سادة."""
    img = STATE["img"].astype(np.float32)
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    c = np.median(border, 0)
    dist = np.sqrt(((img - c) ** 2).sum(-1))
    alpha = np.clip((dist - float(tol)) * 255.0 / max(1.0, float(soft)), 0, 255)
    return _rgba(STATE["img"], alpha)


# -------------------------------------------------------------- ملف وورد
def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def _is_ar(t):
    return bool(re.search(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]", t or ""))


NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
}


def build_docx(bg_png, items_json, font_family, W, H):
    """وورد بنفس نسبة الصورة: الورقة النضيفة خلفية + كل سطر في مربع نص بمكانه."""
    items = json.loads(items_json)
    epp = PAGE_W_EMU / W
    page_h = int(H * epp)
    fam = _esc(font_family or "Arial")
    decl = " ".join('xmlns:%s="%s"' % kv for kv in NS.items())
    runs = [f'''<w:r><w:drawing><wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="1" behindDoc="1" locked="1" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/><wp:positionH relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionH><wp:positionV relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionV><wp:extent cx="{PAGE_W_EMU}" cy="{page_h}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/><wp:docPr id="1" name="WAEL_BG"/><wp:cNvGraphicFramePr/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="1" name="background.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="rIdBg"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{PAGE_W_EMU}" cy="{page_h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:anchor></w:drawing></w:r>''']
    n = 1
    for it in items:
        if not it.get("show", True) or not str(it.get("text", "")).strip():
            continue
        n += 1
        x, y = int(float(it["x"]) * epp), int(float(it["y"]) * epp)
        cx, cy = max(1, int(float(it["w"]) * epp)), max(1, int(float(it["h"]) * epp))
        half = max(2, int(round(float(it.get("size") or it["h"] * 0.7) * epp / EMU_PER_PT * 2)))
        rtl = _is_ar(it["text"])
        jc = {"right": "right", "center": "center", "left": "left"}.get(it.get("align"), "right")
        if rtl and jc in ("right", "left"):          # الفقرة العربي: وورد بيعكس اليمين والشمال
            jc = "left" if jc == "right" else "right"
        color = (it.get("color") or "#000000").lstrip("#")
        paras = ""
        for line in str(it["text"]).split("\n"):
            paras += (f'<w:p><w:pPr>{"<w:bidi/>" if rtl else ""}<w:jc w:val="{jc}"/><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
                      f'<w:r><w:rPr><w:rFonts w:ascii="{fam}" w:hAnsi="{fam}" w:cs="{fam}"/><w:color w:val="{color}"/>'
                      f'<w:sz w:val="{half}"/><w:szCs w:val="{half}"/>{"<w:rtl/>" if rtl else ""}</w:rPr>'
                      f'<w:t xml:space="preserve">{_esc(line)}</w:t></w:r></w:p>')
        runs.append(f'''<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="{n + 10}" behindDoc="0" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/><wp:positionH relativeFrom="page"><wp:posOffset>{x}</wp:posOffset></wp:positionH><wp:positionV relativeFrom="page"><wp:posOffset>{y}</wp:posOffset></wp:positionV><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/><wp:docPr id="{n}" name="WT_{it.get('id') or 'new'}"/><wp:cNvGraphicFramePr/><a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"><wps:wsp><wps:cNvSpPr txBox="1"/><wps:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></wps:spPr><wps:txbx><w:txbxContent>{paras}</w:txbxContent></wps:txbx><wps:bodyPr rot="0" vert="horz" wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr"><a:noAutofit/></wps:bodyPr></wps:wsp></a:graphicData></a:graphic></wp:anchor></w:drawing></mc:Choice></mc:AlternateContent></w:r>''')
    tw_w, tw_h = PAGE_W_EMU // 635, page_h // 635
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:document {decl} mc:Ignorable="">'
                f'<w:body><w:p>{"".join(runs)}</w:p><w:sectPr><w:pgSz w:w="{tw_w}" w:h="{tw_h}"/>'
                f'<w:pgMar w:top="0" w:right="0" w:bottom="0" w:left="0" w:header="0" w:footer="0" w:gutter="0"/></w:sectPr></w:body></w:document>')
    meta = _esc(json.dumps({"wael_img": 1, "w": W, "h": H, "epp": epp}))
    files = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>',
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>',
        "word/_rels/document.xml.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdBg" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/background.png"/></Relationships>',
        "docProps/core.xml": f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Wael Image Text</dc:title><dc:description>{meta}</dc:description></cp:coreProperties>',
        "word/document.xml": document,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr("word/media/background.png", _b(bg_png))
    return buf.getvalue()


def read_docx(data):
    """يقرا الوورد بعد التعديل: نص ومكان ومقاس ولون كل مربع."""
    z = zipfile.ZipFile(io.BytesIO(_b(data)))
    meta = {}
    try:
        core = ET.fromstring(z.read("docProps/core.xml"))
        d = core.find("{http://purl.org/dc/elements/1.1/}description")
        meta = json.loads(d.text) if d is not None and d.text else {}
    except Exception:
        pass
    root = ET.fromstring(z.read("word/document.xml"))
    q = lambda t: "{%s}%s" % (NS[t.split(":")[0]], t.split(":")[1])
    epp = meta.get("epp")
    if not epp:
        pg = root.find(".//" + q("w:pgSz"))
        epp = (int(pg.get(q("w:w"))) * 635 / 1000.0) if pg is not None else PAGE_W_EMU / 1000.0
    parent = {c: p for p in root.iter() for c in p}
    items, new_id = [], 10000
    for anc in root.iter(q("wp:anchor")):
        p, fallback = anc, False
        while p in parent:
            p = parent[p]
            if p.tag == q("mc:Fallback"):
                fallback = True; break
        if fallback:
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
        text = "\n".join("".join(t.text or "" for t in pp.iter(q("w:t"))) for pp in txbx.iter(q("w:p"))).strip("\n")
        sz = txbx.find(".//" + q("w:sz")); col = txbx.find(".//" + q("w:color")); jc = txbx.find(".//" + q("w:jc"))
        bidi = txbx.find(".//" + q("w:bidi")) is not None
        jv = jc.get(q("w:val")) if jc is not None else "left"
        if bidi and jv in ("left", "right"):
            jv = "right" if jv == "left" else "left"
        align = {"start": "right" if bidi else "left", "end": "left" if bidi else "right"}.get(jv, jv)
        m = re.match(r"WT_(\d+)$", name)
        if m:
            iid = int(m.group(1))
        else:
            new_id += 1; iid = new_id
        cval = col.get(q("w:val")) if col is not None else None
        items.append({
            "id": iid, "show": True, "text": text,
            "x": round(off("wp:positionH") / epp, 1), "y": round(off("wp:positionV") / epp, 1),
            "w": round(int(ext.get("cx")) / epp, 1), "h": round(int(ext.get("cy")) / epp, 1),
            "size": round(int(sz.get(q("w:val"))) / 2 * EMU_PER_PT / epp, 1) if sz is not None else None,
            "color": "#" + cval if cval and cval != "auto" else "#000000",
            "align": align if align in ("right", "center", "left") else "right",
            "fromWord": not bool(m),
        })
    return json.dumps(items, ensure_ascii=False)


# ------------------------------------------------------------ الختم
def erase_mask_bytes(boxes_json, protect=True, brush=None):
    """ماسك المسح (0/255) — للمسح بالذكاء الاصطناعي في المتصفح."""
    erase = _erase_from(boxes_json, protect, brush)
    if erase.any():
        erase |= STATE["weak"] & dilate_bin(erase, 3) & ~(STATE["hl"] | STATE["vl"])
    r = max(4, int(STATE.get("stroke", 15)) // 3)        # الذكاء الاصطناعي لازم ما يشوفش أي بقايا من الحروف
    return (dilate_bin(erase, r).astype(np.uint8) * 255).tobytes()


def stamp_extract(x, y, w, h, px=-1, py=-1, thr=0.06, target=""):
    """
    يفصل الختم (لون مختلف عن الكلام) جوه المستطيل بطريقة فصل الألوان:
    كل بكسل = ورقة × (حبر الختم) × (حبر الكلام). بنحسب نسبة كل حبر،
    فنطلع الختم لوحده (PNG شفاف) والورقة من غير الختم والكلام اللي تحته سليم.
    """
    img, bg = STATE["img"], STATE["bg"]
    H, W = img.shape[:2]
    x, y = max(0, int(x)), max(0, int(y))
    w, h = min(int(w), W - x), min(int(h), H - y)
    p = img[y:y + h, x:x + w].astype(np.float32)
    b = np.maximum(bg[y:y + h, x:x + w].astype(np.float32), 1)
    v = np.clip(1 - p / b, 0, 1)
    mag = np.linalg.norm(v, axis=-1) + 1e-6
    chroma = v.max(-1) - v.min(-1)
    if px >= x and py >= y and px < x + w and py < y + h:      # المستخدم داس على لون الختم
        vp = v[int(py) - y - 2:int(py) - y + 3, int(px) - x - 2:int(px) - x + 3].reshape(-1, 3)
        d = vp[np.argmax(np.linalg.norm(vp, axis=-1))]
        d = d / (np.linalg.norm(d) + 1e-6)
        sel = ((v / mag[..., None]) @ d > 0.97) & (mag > 0.1)
    elif target:                                                # لون الختم المختار (أزرق مثلًا)
        t = np.array([int(target.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
        d = 1 - t / 255.0; d /= np.linalg.norm(d) + 1e-6
        u = v / mag[..., None]
        sel = (u @ d > 0.93) & (mag > 0.12) & (chroma > 0.10)
        if sel.sum() < 60:
            return json.dumps({"ok": False, "msg": "مش لاقي ختم باللون ده في الصورة"})
        d = np.median(u[sel], 0); d /= np.linalg.norm(d)
        sel = (u @ d > 0.96) & (mag > 0.12)
    else:                                                       # تلقائي: أكتر لون ملوّن في المستطيل
        sel = (chroma > 0.15) & (mag > 0.2)
        if sel.sum() < 30:
            return json.dumps({"ok": False, "msg": "مش لاقي ختم ملوّن هنا — داس على لون الختم نفسه"})
        d = np.median(v[sel] / mag[sel, None], 0); d /= np.linalg.norm(d)
    proj = v @ d
    full = float(np.percentile(proj[sel], 95)) if sel.any() else float(proj.max())
    inkv = d * max(full, 0.05)                                  # (1 - لون الحبر)
    # لون حبر الكلام: من الحبر اللي مش شبه الختم (ممكن يكون قلم أزرق غامق)
    u_all = v / mag[..., None]
    other = (mag > 0.25) & (u_all @ d < 0.9)
    if other.sum() > 200:
        tv = np.median(v[other], 0).astype(np.float32)
        tv = tv / (np.linalg.norm(tv) + 1e-6) * 1.4
    else:
        tv = np.array([0.92, 0.92, 0.92], np.float32)
    pinv = np.linalg.pinv(np.stack([inkv, tv], 1))
    ab = v @ pinv.T
    a_s = np.clip((np.clip(ab[..., 0], 0, 1) - thr) / (1 - thr), 0, 1)
    a_t = np.clip(ab[..., 1], 0, 1)
    lines_here = (STATE["hl"] | STATE["vl"])[y:y + h, x:x + w]
    a_s = np.where(lines_here & (a_s < 0.6), 0, a_s)            # سطور الكراسة مش جزء من الختم
    a_s = np.where((a_t > 0.35) & (a_s < 0.35), 0, a_s)         # حبر الكلام الغامق مش ختم
    # 1) نشيل الختم بالقسمة (بيسيب الكلام اللي تحته والنسيج)
    den = np.maximum(1 - a_s[..., None] * inkv, 0.12)
    removed = img.copy()
    # شيل الختم من غير ما البكسل يبقى أفتح من الورقة (ده اللي بيعمل حواف بيضا)
    removed[y:y + h, x:x + w] = np.clip(np.minimum(p / den, np.maximum(b * 1.01, p)) + 0.5, 0, 255).astype(np.uint8)
    # 2) الحتت اللي فيها ختم بس (من غير كلام تحته): نكمّلها بنسيج الورق عشان ما يفضلش ظل
    only = np.zeros((H, W), bool)
    textp = a_t > 0.25
    # حروف الكلام = حبر لونه مش شبه الختم (حتى اللي تحت الختم)
    textink = STATE["mask"][y:y + h, x:x + w] & ((u_all @ d) < 0.9) & (mag > 0.2)
    only[y:y + h, x:x + w] = dilate_bin(a_s > 0.06, 2) & ~dilate_bin(textink | textp, 2)
    keep_img = STATE["img"]
    STATE["img"] = removed
    try:
        removed = _erase(only & ~dilate_bin(np.pad(textink | textp, ((y, H - y - h), (x, W - x - w))), 1), grow=0, protect=False, halo=False)
    finally:
        STATE["img"] = keep_img
    # قصّ طبقة الختم على حدوده
    a_s = np.where(box_mean((a_s > 0.12).astype(np.float32), 2) > 0.04, a_s, 0)   # شيل الحبيبات المتفرقة
    ys, xs = np.where(a_s > 0.12)
    if len(ys) == 0:
        return json.dumps({"ok": False, "msg": "مش لاقي ختم"})
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    k = np.clip((1 - inkv) * 255, 0, 255)
    STATE["stamp"] = {"alpha": a_s[y0:y1, x0:x1], "ink": k}
    STATE["unstamped"] = removed
    return json.dumps({"ok": True, "x": int(x + x0), "y": int(y + y0), "w": int(x1 - x0), "h": int(y1 - y0),
                       "ink": "#%02x%02x%02x" % tuple(int(c) for c in k)})


def stamp_layer_rgba():
    st = STATE["stamp"]; a = st["alpha"]
    rgb = np.empty(a.shape + (3,), np.uint8); rgb[:] = st["ink"].astype(np.uint8)
    return _rgba(rgb, np.clip(a * 255 + 0.5, 0, 255))


def unstamped_rgba():
    return _rgba(STATE["unstamped"])


def mask_overlay_rgba():
    """الأصل وعليه اللي البرنامج شايفه كلام (أحمر) — عشان تظبط الحساسية."""
    img = STATE["img"].astype(np.float32).copy()
    m = STATE["mask"]
    img[m] = img[m] * 0.35 + np.array([230, 30, 30], np.float32) * 0.65
    lm = lines_mask() & m
    img[lm] = img[lm] * 0.35 + np.array([30, 120, 230], np.float32) * 0.65
    return _rgba(img.astype(np.uint8))


# ------------------------------------------------------------ الطبقات
def paper_rgba(protect=True, brush=None, renew=False, repairs="[]"):
    """
    طبقة الورقة: كل الكلام ممسوح مرة واحدة (الحدود محمية).
    renew=True → كمان بيعيد رسم السطور المنقّطة/المسطّرة على طول الصفحة من النموذج (نقط منتظمة وواضحة).
    """
    erase = STATE["mask"].copy()
    if protect:
        erase &= ~(lines_mask() & ~dilate_bin(_text_core(), 2))
    _, b_all = _brush(brush)
    if b_all is not None:
        erase |= b_all
    force = np.zeros_like(erase)
    keep_text = ~dilate_bin(_text_core() | STATE.get("rtext", False), 1) if STATE.get("rules") else None
    if renew and STATE.get("rules"):
        force = STATE["rband"] & keep_text
    try:
        rects = json.loads(repairs) if isinstance(repairs, str) else []
    except Exception:
        rects = []
    if rects and STATE.get("rules"):
        # «إصلاح النقط»: جوه المستطيل، السطر بيترسم من النموذج (النقط في مكانها وبنفس الإيقاع)
        rm = boxes_mask(rects, pad=0)
        force |= STATE["rband"] & rm & keep_text
    if force.any():
        erase |= force
    out = _erase(erase, protect=protect, halo=not (renew or rects))
    STATE["paper_modified"] = STATE.get("_modified", np.zeros_like(erase)) | force
    STATE["force_paper"] = force
    return _rgba(out)


def force_mask_bytes():
    """البكسلات اللي لازم تتاخد من طبقة الورقة دايمًا (السطور المتجددة)."""
    return STATE.get("force_paper", np.zeros((STATE["H"], STATE["W"]), bool)).astype(np.uint8).tobytes()


def layer_masks_bytes():
    """[المنطقة اللي اتغيرت في الورقة] + [حبر الكلام نفسه للاستيكة الذكية] — كل واحد W×H."""
    mod = STATE["paper_modified"].astype(np.uint8)
    core = dilate_bin(_text_core(), 1).astype(np.uint8)
    return np.concatenate([mod.ravel(), core.ravel()]).tobytes()


def core_mask_bytes():
    """حبر الكلام نفسه (من غير السطور) — للاستيكة الذكية في المتصفح."""
    return dilate_bin(_text_core(), 1).astype(np.uint8).tobytes()


def paper_mask_bytes(protect=True):
    """المنطقة اللي هتتمسح في طبقة الورقة (للذكاء الاصطناعي)."""
    erase = STATE["mask"].copy()
    if protect:
        erase &= ~(lines_mask() & ~dilate_bin(_text_core(), 2))
    s = max(4, int(STATE.get("stroke", 15)))
    erase = dilate_bin(erase, max(2, s // 6))
    erase |= STATE["weak"] & dilate_bin(erase, 3) & ~(STATE["hl"] | STATE["vl"])
    return (dilate_bin(erase, max(4, s // 3)).astype(np.uint8) * 255).tobytes()


# ------------------------------------------------------------ السطور الباهتة والمكسّرة (نموذج ثابت للسطر)
def _detect_rules(s, contrast):
    """
    يلاقي سطور الكراسة/الفورم (منقّطة أو مسطّرة) حتى لو باهتة ومكسّرة:
    بيدوّر على الصفوف اللي أغمق شوية على طول الأماكن الفاضية من الكلام (مش لازم تكون متصلة).
    ولكل سطر بيعمل «نموذج» من النقط السليمة (متوسط عشرات النقط) بالإيقاع الحقيقي حتى لو مش رقم صحيح،
    فلما الكلام اللي فوقه يتمسح، النقط اللي تحته بتترسم من النموذج في مكانها بالظبط.
    """
    img, bg, dark, mask = STATE["img"], STATE["bg"], STATE["dark"], STATE["mask"]
    H, W = dark.shape
    s = max(3, min(s, max(4, H // 45)))                         # الصور الصغيرة: مقاييس أصغر
    vr = runs_mask(mask, max(4, int(0.6 * s)), 0)              # حروف الكلام (ليها طول رأسي)
    textcol = dilate_bin(vr, max(2, s // 2))
    D = np.where(textcol, np.nan, dark.astype(np.float32))
    with np.errstate(all="ignore"):
        prof = np.nan_to_num(np.nanmean(D, 1))
    r = max(3, s)
    pad = np.pad(prof, r, mode="edge")
    loc = np.array([np.median(pad[i:i + 2 * r + 1]) for i in range(H)])
    peak = prof - loc
    thr = max(1.0, 0.06 * float(contrast))
    seg = max(16, W // 24)
    cand = []
    for y in range(1, H - 1):
        if not (peak[y] > thr and peak[y] >= peak[y - 1] and peak[y] >= peak[y + 1]):
            continue
        ys, free = [], 0
        for x0 in range(0, W - seg + 1, seg):
            cols = ~textcol[max(0, y - r):y + r + 1, x0:x0 + seg].any(0)
            if cols.sum() < seg * 0.4:
                ys.append(np.nan); continue
            free += 1
            blk = dark[max(0, y - r):y + r + 1, x0:x0 + seg][:, cols].astype(np.float32).mean(1)
            k = int(np.argmax(blk))
            ys.append(max(0, y - r) + k if blk[k] - np.median(blk) > thr * 0.7 and abs(max(0, y - r) + k - y) <= 2 else np.nan)
        ys = np.array(ys, np.float32); good = ~np.isnan(ys)
        if free >= 4 and good.sum() >= 0.65 * free:
            xs = (np.arange(len(ys)) * seg + seg / 2)[good]
            coef = np.polyfit(xs, ys[good], 1) if good.sum() >= 2 else (0.0, float(y))
            cand.append((float(peak[y]), y, coef))
    cand.sort(key=lambda c: -c[0])
    rules = []
    for pk, y, coef in cand:                                     # شيل التكرار (سطرين جنب بعض)
        if any(abs(y - R["y0"]) < max(4, 0.8 * s) for R in rules):
            continue
        yc = (coef[0] * np.arange(W) + coef[1]).astype(np.float32)
        rules.append({"yc": yc, "y0": int(y)})
    # لكل سطر: سُمكه، الإيقاع، والنموذج
    for R in rules:
        yc = R["yc"]
        hh = 1
        for h_ in range(1, max(2, s // 2) + 1):
            rows = np.clip(np.round(yc)[None, :] + np.array([[-h_], [h_]]), 0, H - 1).astype(int)
            v = dark[rows, np.arange(W)[None, :]].astype(np.float32)
            v = v[:, ~textcol[np.clip(np.round(yc).astype(int), 0, H - 1), np.arange(W)]]
            if v.size and float(np.mean(v)) > thr * 0.6:
                hh = h_ + 0
            else:
                break
        hh = min(hh + 1, max(2, s // 2))
        R["hh"] = hh
        cx = np.arange(W)
        yi = np.round(yc).astype(int)
        okc = ~textcol[np.clip(yi, 0, H - 1), cx]
        for d_ in range(-hh, hh + 1):
            okc &= ~textcol[np.clip(yi + d_, 0, H - 1), cx]
        sig = np.zeros(W, np.float32)
        for d_ in range(-hh, hh + 1):
            sig += dark[np.clip(yi + d_, 0, H - 1), cx]
        R["ok"] = okc
        sg = np.where(okc, sig - sig[okc].mean() if okc.any() else 0, 0)
        cs = []
        for lag in range(1, min(60, W // 6)):
            a, b = sg[:-lag], sg[lag:]; m = okc[:-lag] & okc[lag:]
            cs.append(float((a * b)[m].mean() / (np.sqrt((a[m] ** 2).mean() * (b[m] ** 2).mean()) + 1e-6)) if m.sum() >= 40 else 0.0)
        cs = np.array(cs); best, Pi = 0.0, 0
        v = int(np.argmax(np.diff(cs) > 0)) if (np.diff(cs) > 0).any() else len(cs) - 1   # أول قاع
        if v + 1 < len(cs):
            j = v + int(np.argmax(cs[v:]))
            best, Pi = float(cs[j]), j + 1
            for dv in range(10, 1, -1):                              # الإيقاع الأساسي مش مضاعفه
                q = Pi / dv
                if q >= 3 and cs[int(round(q)) - 1] >= 0.55 * best:
                    Pi = int(round(q)); best = float(cs[Pi - 1]); break
        P = 0.0
        if Pi and best > 0.25:
            # الإيقاع الحقيقي (بكسور) بأعلى وضوح للنقط لما نطبّقها فوق بعض
            bestv = -1
            for Pc in np.arange(max(2.5, Pi - 0.8), Pi + 0.8, 0.02):
                ph = (cx[okc] % Pc) / Pc
                nb = max(6, int(Pi * 2))
                bins = np.minimum((ph * nb).astype(int), nb - 1)
                cnt = np.bincount(bins, minlength=nb)
                if (cnt == 0).any():
                    continue
                mv = np.bincount(bins, weights=sig[okc], minlength=nb) / cnt
                v_ = float(mv.var())
                if v_ > bestv:
                    bestv, P = v_, float(Pc)
        if P:                                                    # لو مفيش إيقاع واضح = سطر متصل (مش منقّط)
            nb_ = max(6, int(P * 2)); ph = (cx[okc] % P) / P
            bins_ = np.minimum((ph * nb_).astype(int), nb_ - 1); cnt = np.bincount(bins_, minlength=nb_)
            mv = np.bincount(bins_, weights=sig[okc], minlength=nb_) / np.maximum(cnt, 1)
            if float(mv.var()) < 0.2 * float(sig[okc].var() + 1e-6) or P < 3.5:
                P = 0.0
        R["P"] = P
        R["yi"] = yi
    # كل السطور في نفس الورقة غالبًا ليها نفس الإيقاع: السطر اللي معظمه مغطّي بالكلام ياخد إيقاع السطور السليمة
    good = [R["P"] for R in rules if R["P"] and R["ok"].sum() >= 0.3 * W]
    dotted_page = len(good) >= max(1, len([R for R in rules if R["ok"].sum() >= 0.3 * W]) // 2)
    if good:
        Pg = float(np.median(good))
        for R in rules:
            if (R["ok"].sum() < 0.35 * W or abs(R["P"] - Pg) > 0.025 * Pg) and (R["P"] or dotted_page):
                R["P"] = Pg
    resid = img.astype(np.float32) - bg.astype(np.float32)
    cx = np.arange(W)
    for R in rules:
        P, hh, yi, okc = R["P"], R["hh"], R["yi"], R["ok"]
        # النموذج: لكل صف في السطر ولكل مرحلة من الإيقاع → شكل النقطة السليمة (الصورة − لون الورقة)
        nb = max(8, int(round(P * 3))) if P else 1
        R["nb"] = nb
        T = np.zeros((2 * hh + 1, nb, 3), np.float32)
        xs_ok = cx[okc]
        bins = np.minimum(((xs_ok % P) / P * nb).astype(int), nb - 1) if P else np.zeros(len(xs_ok), int)
        for k, d_ in enumerate(range(-hh, hh + 1)):
            vals = resid[np.clip(yi[okc] + d_, 0, H - 1), xs_ok]
            for c in range(3):
                for b_ in range(nb):
                    sel = vals[bins == b_, c]
                    T[k, b_, c] = float(np.percentile(sel, 30)) if sel.size else 0.0
        if P and len(xs_ok) > 20:
            g_ = resid[np.clip(yi[okc], 0, H - 1), xs_ok].mean(1)
            win = max(3, int(round(P)))
            mins = [g_[i:i + win].min() for i in range(0, len(g_) - win, win)]
            depth = float(np.median(mins)) if mins else float(T.min())
            T = np.maximum(T, 1.15 * depth)
        R["T"] = T
    STATE["rules"] = rules
    band = np.zeros((H, W), bool)
    for R in rules:
        yi = np.round(R["yc"]).astype(int)
        for d_ in range(-R["hh"], R["hh"] + 1):
            band[np.clip(yi + d_, 0, H - 1), np.arange(W)] = True
    STATE["rband"] = band
    STATE["rules"] = rules
    # الحبر جوه السطر اللي أغمق بوضوح من النقطة العادية = حرف من الكلام (مش نقطة)
    exp = np.zeros((H, W, 3), np.int16)
    _render_rules(band.copy(), exp)
    eg = exp.mean(-1).astype(np.float32)
    rg = (img.astype(np.float32) - bg.astype(np.float32)).mean(-1)
    depth = min([float(R["T"].mean(-1).min()) for R in rules] or [-20.0])
    textlike = band & (rg < eg - max(12.0, 0.35 * abs(depth)))
    STATE["rtext"] = textlike
    ink = mask | STATE["weak"]
    STATE["rl"] = ink & band & ~dilate_bin(vr, 1) & ~dilate_bin(textlike, 1)   # نقط السطر نفسها (مش الكلام)


def _render_rules(target, fill, offy=0, offx=0):
    """يرسم السطور من النموذج في البكسلات المطلوبة (target) ويرجّع اللي اترسم."""
    done = np.zeros_like(target)
    if not STATE.get("rules"):
        return done
    h, w = target.shape
    ys, xs = np.where(target)
    if not len(ys):
        return done
    Y, X = ys + offy, xs + offx
    for R in STATE["rules"]:
        yc = R["yc"][np.clip(X, 0, len(R["yc"]) - 1)]
        d = np.round(Y - yc).astype(int)
        sel = (np.abs(d) <= R["hh"]) & ~done[ys, xs]
        if not sel.any():
            continue
        k = d[sel] + R["hh"]
        if R["P"]:
            ph = (X[sel] % R["P"]) / R["P"] * R["nb"]
            b0 = np.floor(ph).astype(int) % R["nb"]; b1 = (b0 + 1) % R["nb"]; f = (ph - np.floor(ph))[:, None]
            val = R["T"][k, b0] * (1 - f) + R["T"][k, b1] * f
        else:
            val = R["T"][k, 0]
        fill[ys[sel], xs[sel]] = val.astype(fill.dtype)
        done[ys[sel], xs[sel]] = True
    return done



def rules_json():
    """السطور اللي اتعرفت (للصفحة): الميل، المكان، السُمك، والمسافة بين النقط."""
    out = []
    for R in STATE.get("rules", []):
        yc = R["yc"]; n = len(yc)
        a = float((yc[-1] - yc[0]) / max(1, n - 1)); b = float(yc[0])
        out.append({"a": a, "b": b, "hh": int(R["hh"]), "P": float(R["P"])})
    return json.dumps(out)
