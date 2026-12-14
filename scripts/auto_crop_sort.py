import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# ================= KONFIGURASI =================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "mobilenet_ljk.pth")
INPUT_DIR = os.path.join(BASE_DIR, "raw_sheets")
OUTPUT_DIR = os.path.join(BASE_DIR, "sorted_dataset")
DEBUG_DIR = os.path.join(BASE_DIR, "debug_preview")

NUM_OPTIONS = 5         # 5 untuk pilihan A-E (total 6 kotak/baris termasuk kolom Nomor)
CONF_THRESHOLD = 0.82   # Keyakinan AI < 82% masuk ke 2_batal untuk dicek
INK_THRESHOLD = 0.36    # Kepadatan tinta tengah > 36% masuk ke 2_batal
IMAGE_SIZE = 224        # Ubah ke 128 jika model v1 dilatih dengan ukuran 128x128
# ===============================================

OPTION_LABELS = ["A", "B", "C", "D", "E"][:NUM_OPTIONS]

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan di: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    else:
        checkpoint.eval()
        return checkpoint.to(device), 3

    num_classes = state_dict["classifier.3.weight"].shape[0]
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, num_classes


def hitung_rasio_tinta_tengah(pil_img):
    gray = np.array(pil_img.convert("L"))
    h, w = gray.shape
    mh, mw = int(h * 0.16), int(w * 0.16)
    center = gray[mh:h - mh, mw:w - mw]
    if center.size == 0:
        return 0.0
    thresh = min(145, np.mean(center) * 0.76)
    return float(np.sum(center < thresh) / center.size)


def deteksi_kotak_jawaban(img_bgr):
    """
    Mendeteksi grid kotak LJK, memisahkan per baris & blok,
    membuang kolom nomor soal (indeks 0), dan mengembalikan list kotak A-E.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape

    # Binarisasi adaptif agar garis tabel terlihat jelas
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )

    # Perkuat garis horizontal & vertikal untuk menutup garis tabel yang putus tipis
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, img_w // 60), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, img_h // 60)))
    horiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
    vert = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
    grid = cv2.add(horiz, vert)
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(h + 1e-5)
        # Filter ukuran kotak sel standar (bukan kotak header besar / titik noise)
        if (img_w * 0.012) < w < (img_w * 0.08) and (img_h * 0.01) < h < (img_h * 0.06):
            if 0.6 <= aspect <= 1.7:
                raw_boxes.append((x, y, w, h))

    if not raw_boxes:
        return [], []

    # Ambil ukuran median kotak untuk membuang outlier & deduplikasi kotak ganda
    med_w = np.median([b[2] for b in raw_boxes])
    med_h = np.median([b[3] for b in raw_boxes])
    filtered = [
        b for b in raw_boxes
        if (0.7 * med_w <= b[2] <= 1.35 * med_w) and (0.7 * med_h <= b[3] <= 1.35 * med_h)
    ]

    # Deduplikasi bounding box yang titik tengahnya bertumpuk
    unique_boxes = []
    for b in sorted(filtered, key=lambda item: (item[1], item[0])):
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        if not any(abs(cx - (u[0] + u[2] / 2)) < med_w * 0.5 and abs(cy - (u[1] + u[3] / 2)) < med_h * 0.5 for u in unique_boxes):
            unique_boxes.append(b)

    # Kelompokkan kotak ke dalam baris horizontal (berdasarkan koordinat Y)
    rows = []
    for b in sorted(unique_boxes, key=lambda item: item[1]):
        cy = b[1] + b[3] / 2
        placed = False
        for row in rows:
            row_cy = np.mean([item[1] + item[3] / 2 for item in row])
            if abs(cy - row_cy) < med_h * 0.5:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    answer_boxes = []   # (block_idx, row_idx, opt_label, (x, y, w, h))
    ignored_boxes = []  # Kolom nomor soal yang dibuang

    expected_cols = 1 + NUM_OPTIONS  # 1 kolom Nomor + 5 kolom Jawaban (A-E)

    for r_idx, row in enumerate(rows):
        row_sorted = sorted(row, key=lambda item: item[0])

        # Pisahkan jika dalam 1 baris ada beberapa blok soal (misal kolom 1-15, 16-30, 31-45)
        blocks = []
        curr_block = [row_sorted[0]]
        for b in row_sorted[1:]:
            prev = curr_block[-1]
            gap = b[0] - (prev[0] + prev[2])
            if gap < med_w * 0.8:
                curr_block.append(b)
            else:
                blocks.append(curr_block)
                curr_block = [b]
        blocks.append(curr_block)

        for b_idx, blk in enumerate(blocks):
            if len(blk) == expected_cols:
                # Indeks 0 = Nomor Soal (ABAIKAN), Indeks 1..5 = A, B, C, D, E
                ignored_boxes.append(blk[0])
                for opt_i, box in enumerate(blk[1:]):
                    answer_boxes.append((b_idx + 1, r_idx + 1, OPTION_LABELS[opt_i], box))

    return answer_boxes, ignored_boxes


def main():
    for cls in ["0_kosong", "1_silang", "2_batal"]:
        os.makedirs(os.path.join(OUTPUT_DIR, cls), exist_ok=True)
    os.makedirs(DEBUG_DIR, exist_ok=True)

    model, num_classes = load_model(MODEL_PATH)
    print(f"[INFO] Device aktif : {device}")
    print(f"[INFO] Model kelas  : {num_classes} kelas")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    valid_ext = (".jpg", ".jpeg", ".png", ".webp")
    sheet_files = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_ext)])

    if not sheet_files:
        print(f"[PERINGATAN] Masukkan foto lembar LJK utuh ke: {INPUT_DIR}")
        return

    counts = {"0_kosong": 0, "1_silang": 0, "2_batal": 0}

    with torch.no_grad():
        for sheet_name in sheet_files:
            sheet_path = os.path.join(INPUT_DIR, sheet_name)
            img_bgr = cv2.imread(sheet_path)
            if img_bgr is None:
                continue

            base_name = os.path.splitext(sheet_name)[0]
            answer_boxes, ignored_boxes = deteksi_kotak_jawaban(img_bgr)
            debug_img = img_bgr.copy()

            # Tandai kotak nomor yang diabaikan dengan warna MERAH di debug_preview
            for (x, y, w, h) in ignored_boxes:
                cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 0, 255), 2)

            for (blk_id, row_id, opt_label, (x, y, w, h)) in answer_boxes:
                # Tandai kotak A-E yang diambil dengan warna HIJAU di debug_preview
                cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 220, 0), 2)

                crop_bgr = img_bgr[y:y + h, x:x + w]
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                pil_crop = Image.fromarray(crop_rgb)

                ink_ratio = hitung_rasio_tinta_tengah(pil_crop)
                tensor = transform(pil_crop).unsqueeze(0).to(device)
                probs = F.softmax(model(tensor), dim=1)[0]
                conf, pred_idx = torch.max(probs, dim=0)
                conf = float(conf.item())
                pred_idx = int(pred_idx.item())

                if num_classes >= 3:
                    target_class = ["0_kosong", "1_silang", "2_batal"][pred_idx] if conf >= CONF_THRESHOLD else "2_batal"
                else:
                    if ink_ratio > INK_THRESHOLD or conf < CONF_THRESHOLD:
                        target_class = "2_batal"
                    else:
                        target_class = "0_kosong" if pred_idx == 0 else "1_silang"

                out_filename = f"{conf:.2f}_{base_name}_B{blk_id}_R{row_id:02d}_{opt_label}.jpg"
                pil_crop.save(os.path.join(OUTPUT_DIR, target_class, out_filename), quality=95)
                counts[target_class] += 1

            cv2.imwrite(os.path.join(DEBUG_DIR, f"preview_{sheet_name}"), debug_img)
            print(f"[OK] {sheet_name}: {len(answer_boxes)} kotak A-E terpotong ({len(ignored_boxes)} nomor diabaikan)")

    print("\n=== HASIL AUTO-CROP & SORT ===")
    for k, v in counts.items():
        print(f"- {k:10s}: {v} kotak")
    print(f"Cek visual kotak terpotong di : {DEBUG_DIR}")
    print(f"Sortir dataset akhir di       : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()