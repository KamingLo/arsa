import os
import argparse
import json
import time
import base64
from datetime import datetime
from itertools import combinations
from typing import Dict, Optional
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLS_PTH = os.path.join(BASE_DIR, "models", "mobilenet_ljk_v2.pth")
WEB_DIR = os.path.join(BASE_DIR, "web")
CERT_DIR = os.path.join(BASE_DIR, "certs")
DATASET_DIR = os.path.join(BASE_DIR, "dataset_baru")
MASTER_KEY_PATH = os.path.join(BASE_DIR, "master_kunci.json")
SAVE_DATASET_ENABLED = os.environ.get("OMR_SAVE_DATASET", "").lower() in ("1", "true", "yes")

# Ukuran warp per 1 blok tabel (3 blok x 600 = 1800x1200 untuk crop tajam)
BLOCK_W, BLOCK_H = 600, 1200
ROWS_PER_BLOCK = 15
COLS_PER_BLOCK = 6  # 1 kolom Nomor + 5 kolom A-E
OPTIONS = ["A", "B", "C", "D", "E"]
CELL_PAD = 0.03

# Load Model Classifier (.pth) di GPU MPS
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ckpt = torch.load(CLS_PTH, map_location="cpu")
CLASSES = ckpt.get("classes", ["0_kosong", "1_silang", "2_batal"])
NUM_CLASSES = len(CLASSES)

cls_model = models.mobilenet_v3_small(weights=None)
cls_model.classifier[3] = nn.Linear(cls_model.classifier[3].in_features, NUM_CLASSES)
cls_model.load_state_dict(ckpt["model_state_dict"])
cls_model.to(device).eval()

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

app = FastAPI(title="OMR v2 API (OpenCV 3-Block)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Urutkan 4 titik sudut menjadi [TL, TR, BR, BL]."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    return np.array([
        pts[np.argmin(s)],     # TL
        pts[np.argmin(diff)],  # TR
        pts[np.argmax(s)],     # BR
        pts[np.argmax(diff)],  # BL
    ], dtype=np.float32)


def detect_three_blocks_opencv(img_bgr: np.ndarray):
    """Deteksi 3 blok tabel pilihan ganda secara langsung tanpa model pose."""
    h, w = img_bgr.shape[:2]
    img_area = h * w

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold agar tahan terhadap bayangan / cahaya tidak merata
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Tiap blok tabel kira-kira 1.5% - 22% dari total luas frame
        if area < img_area * 0.015 or area > img_area * 0.22:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = order_quad(approx)
        else:
            # Fallback jika sudut sedikit membulat/terputus: cek kekotakan minAreaRect
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw < 10 or rh < 10:
                continue
            rectangularity = area / (rw * rh)
            if rectangularity < 0.85:
                continue
            quad = order_quad(cv2.boxPoints(rect))

        bw = 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3]))
        bh = 0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1]))
        if bh < 30 or bw < 20:
            continue

        # Rasio blok tabel (6 kolom x 15 baris) berbentuk vertikal (w/h ~ 0.35 - 1.05)
        aspect = bw / bh
        if not (0.35 <= aspect <= 1.05):
            continue

        center = quad.mean(axis=0)
        candidates.append({
            "quad": quad,
            "area": area,
            "cx": float(center[0]),
            "cy": float(center[1]),
            "bw": float(bw),
            "bh": float(bh),
        })

    if len(candidates) < 3:
        return None

    # Deduplikasi kontur ganda (garis luar vs garis dalam pada blok yang sama)
    candidates.sort(key=lambda c: c["area"], reverse=True)
    dedup = []
    for c in candidates:
        is_dup = False
        for kept in dedup:
            if abs(c["cx"] - kept["cx"]) < kept["bw"] * 0.5 and abs(c["cy"] - kept["cy"]) < kept["bh"] * 0.5:
                is_dup = True
                break
        if not is_dup:
            dedup.append(c)

    if len(dedup) < 3:
        return None

    # Ambil top 10 kandidat terbesar, lalu cari kombinasi 3 blok yang paling sejajar & seragam
    top_cands = dedup[:10]
    best_triplet = None
    best_cost = float("inf")

    for trio in combinations(top_cands, 3):
        trio_sorted = sorted(trio, key=lambda c: c["cx"])
        areas = [c["area"] for c in trio_sorted]
        avg_area = sum(areas) / 3.0
        area_diff = (max(areas) - min(areas)) / avg_area

        avg_h = sum(c["bh"] for c in trio_sorted) / 3.0
        avg_w = sum(c["bw"] for c in trio_sorted) / 3.0

        # Cek kesejajaran vertikal (ketiga blok berada pada baris yang sama)
        y_spread = (max(c["cy"] for c in trio_sorted) - min(c["cy"] for c in trio_sorted)) / avg_h

        # Cek tidak saling tumpang tindih secara horizontal
        gap1 = trio_sorted[1]["cx"] - trio_sorted[0]["cx"]
        gap2 = trio_sorted[2]["cx"] - trio_sorted[1]["cx"]
        if gap1 < avg_w * 0.85 or gap2 < avg_w * 0.85:
            continue

        # Cek jarak antar blok relatif simetris
        gap_diff = abs(gap1 - gap2) / max(gap1, gap2)

        if area_diff > 0.35 or y_spread > 0.25 or gap_diff > 0.30:
            continue

        cost = area_diff + y_spread + gap_diff
        if cost < best_cost:
            best_cost = cost
            best_triplet = trio_sorted

    if best_triplet is None:
        return None

    return [c["quad"] for c in best_triplet]


class MasterKeyPayload(BaseModel):
    name: str = "Master Kunci"
    max_score: float = 100.0
    answers: Dict[str, str] = {}


def sanitize_key_answers(raw_answers: Dict[str, str]) -> Dict[str, str]:
    cleaned: Dict[str, str] = {}
    for k, v in (raw_answers or {}).items():
        try:
            q_num = int(k)
        except (TypeError, ValueError):
            continue
        if 1 <= q_num <= ROWS_PER_BLOCK * 3 and isinstance(v, str):
            val = v.strip().upper()
            if val in OPTIONS:
                cleaned[str(q_num)] = val
    return dict(sorted(cleaned.items(), key=lambda kv: int(kv[0])))


def load_master_key() -> dict:
    if not os.path.exists(MASTER_KEY_PATH):
        return {
            "name": "",
            "max_score": 100.0,
            "updated_at": None,
            "answers": {},
        }
    try:
        with open(MASTER_KEY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        answers = sanitize_key_answers(data.get("answers", {}))
        max_score = float(data.get("max_score", 100.0) or 100.0)
        return {
            "name": str(data.get("name", "Master Kunci") or "Master Kunci"),
            "max_score": max_score if max_score > 0 else 100.0,
            "updated_at": data.get("updated_at"),
            "answers": answers,
        }
    except Exception:
        return {
            "name": "",
            "max_score": 100.0,
            "updated_at": None,
            "answers": {},
        }


def save_master_key(name: str, max_score: float, answers: Dict[str, str]) -> dict:
    cleaned = sanitize_key_answers(answers)
    safe_max = float(max_score) if max_score and float(max_score) > 0 else 100.0
    payload = {
        "name": (name or "Master Kunci").strip() or "Master Kunci",
        "max_score": safe_max,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "answers": cleaned,
    }
    with open(MASTER_KEY_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def run_omr_pipeline(img_bgr: np.ndarray, master_key: Optional[dict] = None):
    blocks = detect_three_blocks_opencv(img_bgr)
    if blocks is None:
        return None

    dst_pts = np.array(
        [[0, 0], [BLOCK_W - 1, 0], [BLOCK_W - 1, BLOCK_H - 1], [0, BLOCK_H - 1]],
        dtype=np.float32,
    )

    # Warp tiap blok secara independen lalu susun berdampingan
    warped_blocks_bgr = []
    crops = []
    boxes_meta = []
    cell_w = BLOCK_W / COLS_PER_BLOCK
    cell_h = BLOCK_H / ROWS_PER_BLOCK

    for b, quad in enumerate(blocks):
        M = cv2.getPerspectiveTransform(quad, dst_pts)
        wb_bgr = cv2.warpPerspective(img_bgr, M, (BLOCK_W, BLOCK_H))
        # Normalisasi pencahayaan & warna kertas agar tahan lampu kuning/bayangan
        wb_gray = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2GRAY)
        wb_bg = cv2.GaussianBlur(wb_gray, (0, 0), 25)
        wb_norm = np.clip(
            (wb_gray.astype(np.float32) / (wb_bg.astype(np.float32) + 1e-5)) * 220.0,
            0,
            255,
        ).astype(np.uint8)
        wb_rgb = cv2.cvtColor(wb_norm, cv2.COLOR_GRAY2RGB)
        warped_blocks_bgr.append(wb_bgr)

        for r in range(ROWS_PER_BLOCK):
            for opt in range(5):
                x0 = int((opt + 1 + CELL_PAD) * cell_w)
                x1 = int((opt + 2 - CELL_PAD) * cell_w)
                y0 = int((r + CELL_PAD) * cell_h)
                y1 = int((r + 1 - CELL_PAD) * cell_h)

                crop = cv2.resize(wb_rgb[y0:y1, x0:x1], (224, 224), interpolation=cv2.INTER_LINEAR)
                crop = (crop.astype(np.float32) / 255.0 - MEAN) / STD
                crops.append(np.transpose(crop, (2, 0, 1)))
                boxes_meta.append((b * BLOCK_W + x0, y0, b * BLOCK_W + x1, y1))

    # Gabungkan 3 blok yang sudah lurus sempurna menjadi 900x600 untuk preview
    debug_vis = np.hstack(warped_blocks_bgr)

    # 1 batch penuh [225, 3, 224, 224] di GPU MPS
    batch_tensor = torch.from_numpy(np.stack(crops)).to(device)
    with torch.no_grad():
        logits = cls_model(batch_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    key_answers = (master_key or {}).get("answers", {})
    has_key = len(key_answers) > 0
    max_score = float((master_key or {}).get("max_score", 100.0) or 100.0)

    answers = []
    detected_count = 0
    correct_count = 0
    wrong_count = 0

    for b in range(3):
        for r in range(ROWS_PER_BLOCK):
            q_num = b * ROWS_PER_BLOCK + r + 1
            flat_q = b * ROWS_PER_BLOCK + r
            picked = []
            key_opt = key_answers.get(str(q_num)) if has_key else None

            opt_states = []
            for opt in range(5):
                idx = flat_q * 5 + opt
                # Abaikan kelas batal: gabungkan semua probabilitas non-kosong (1 - p_kosong)
                p_marked = 1.0 - float(probs[idx, 0])
                if p_marked > 0.6:
                    picked.append(OPTIONS[opt])
                    opt_states.append("silang")
                else:
                    opt_states.append("none")

            label = picked[0] if len(picked) == 1 else (",".join(picked) + " (!)" if len(picked) > 1 else "-")
            if len(picked) == 1:
                detected_count += 1

            status = "ungraded"
            if has_key:
                if key_opt is None:
                    status = "inactive"
                elif len(picked) == 1 and picked[0] == key_opt:
                    status = "correct"
                    correct_count += 1
                else:
                    status = "wrong"
                    wrong_count += 1

            for opt in range(5):
                idx = flat_q * 5 + opt
                x0, y0, x1, y1 = boxes_meta[idx]
                st = opt_states[opt]
                opt_char = OPTIONS[opt]

                if st == "silang":
                    if has_key and key_opt is not None:
                        color = (0, 255, 0) if (len(picked) == 1 and opt_char == key_opt) else (0, 0, 255)
                        cv2.rectangle(debug_vis, (x0, y0), (x1, y1), color, 4)
                    else:
                        cv2.rectangle(debug_vis, (x0, y0), (x1, y1), (0, 255, 0), 4)
                else:
                    if has_key and key_opt is not None and opt_char == key_opt and status != "correct":
                        cv2.rectangle(debug_vis, (x0, y0), (x1, y1), (255, 210, 0), 4)
                    else:
                        cv2.rectangle(debug_vis, (x0, y0), (x1, y1), (180, 180, 180), 2)

            answers.append({
                "no": q_num,
                "answer": label,
                "warn": len(picked) > 1,
                "key": key_opt,
                "status": status,
            })

    debug_vis_small = cv2.resize(debug_vis, (900, 600), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", debug_vis_small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    preview_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")

    outer_corners = [
        blocks[0][0].tolist(),
        blocks[2][1].tolist(),
        blocks[2][2].tolist(),
        blocks[0][3].tolist(),
    ]

    total_key = len(key_answers)
    score = round((correct_count / total_key) * max_score, 2) if total_key > 0 else None
    grading = {
        "active": has_key,
        "name": (master_key or {}).get("name", ""),
        "correct": correct_count,
        "wrong": wrong_count,
        "total_key": total_key,
        "max_score": max_score,
        "score": score,
    }

    return {
        "detected_count": detected_count,
        "corners": outer_corners,
        "answers": answers,
        "warped_preview": preview_b64,
        "grading": grading,
    }


@app.get("/api/config")
async def get_config():
    return {
        "ok": True,
        "save_dataset_enabled": SAVE_DATASET_ENABLED,
    }


@app.get("/api/master-key")
async def get_master_key():
    mk = load_master_key()
    return {"ok": True, **mk}


@app.post("/api/master-key")
async def update_master_key(payload: MasterKeyPayload):
    saved = save_master_key(payload.name, payload.max_score, payload.answers)
    return {"ok": True, **saved}


@app.delete("/api/master-key")
async def clear_master_key():
    if os.path.exists(MASTER_KEY_PATH):
        os.remove(MASTER_KEY_PATH)
    return {"ok": True, "name": "", "max_score": 100.0, "updated_at": None, "answers": {}}


@app.post("/api/master-key/scan")
async def scan_master_key(
    file: UploadFile = File(...),
    auto_save: bool = Form(False),
    name: str = Form("Master Kunci"),
    max_score: float = Form(100.0),
):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return {"ok": False, "error": "Gambar tidak valid"}

    result = run_omr_pipeline(img_bgr, master_key=None)
    if result is None:
        return {
            "ok": False,
            "error": "3 Blok tabel tidak ditemukan. Pastikan foto LJK master kunci jelas dan lurus.",
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    extracted = {}
    warnings = []
    for item in result["answers"]:
        ans = item["answer"]
        if ans in OPTIONS:
            extracted[str(item["no"])] = ans
        elif ans != "-":
            warnings.append(item["no"])

    if auto_save:
        save_master_key(name, max_score, extracted)

    return {
        "ok": True,
        "answers": extracted,
        "detected_count": len(extracted),
        "warnings": warnings,
        "warped_preview": result["warped_preview"],
        "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/api/scan")
async def scan_ljk(
    file: UploadFile = File(...),
    save_dataset: bool = Form(False),
    use_master_key: bool = Form(True),
):
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return {"ok": False, "error": "Gambar tidak valid"}

    saved_file = None
    if SAVE_DATASET_ENABLED and save_dataset:
        os.makedirs(DATASET_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"ljk_{ts}.jpg"
        save_path = os.path.join(DATASET_DIR, filename)
        if cv2.imwrite(save_path, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            saved_file = filename

    master_key = load_master_key() if use_master_key else None
    result = run_omr_pipeline(img_bgr, master_key=master_key)
    if result is None:
        return {
            "ok": False,
            "status": "Mencari 3 Blok Tabel (OpenCV)...",
            "pose_conf": 0.0,
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
            "saved_file": saved_file,
        }

    dt_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "ok": True,
        "device": f"OpenCV+{device}",
        "pose_conf": 1.0,
        "inference_ms": dt_ms,
        "detected_count": result["detected_count"],
        "corners": result["corners"],
        "answers": result["answers"],
        "warped_preview": result["warped_preview"],
        "grading": result["grading"],
        "saved_file": saved_file,
    }


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OMR v2 FastAPI Scanner")
    parser.add_argument(
        "--save-dataset",
        action="store_true",
        help="Aktifkan mode simpan foto hasil jepretan/upload ke folder dataset_baru/",
    )
    parser.add_argument("--port", type=int, default=8000, help="Port server (default: 8000)")
    args = parser.parse_args()

    if args.save_dataset:
        SAVE_DATASET_ENABLED = True
        os.makedirs(DATASET_DIR, exist_ok=True)

    cert_file = os.path.join(CERT_DIR, "cert.pem")
    key_file = os.path.join(CERT_DIR, "key.pem")
    ssl_kwargs = (
        {"ssl_certfile": cert_file, "ssl_keyfile": key_file}
        if os.path.exists(cert_file) and os.path.exists(key_file)
        else {}
    )
    save_mode_str = "ON (dataset_baru/)" if SAVE_DATASET_ENABLED else "OFF"
    print(f"[OMR API - OpenCV 3-Block] Device: {device} | Classes: {CLASSES} | Save Dataset: {save_mode_str}")
    uvicorn.run(app, host="0.0.0.0", port=args.port, **ssl_kwargs)