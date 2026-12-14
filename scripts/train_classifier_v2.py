import os
import copy
import onnx
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

# Guard keras: wajib GPU Apple Silicon (MPS), tolak CPU
if not torch.backends.mps.is_available():
    raise RuntimeError("GPU Apple Silicon (MPS) tidak aktif! Proses dibatalkan untuk mencegah pemakaian CPU.")

device = torch.device("mps")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "sorted_dataset")
V1_PTH = os.path.join(BASE_DIR, "models", "mobilenet_ljk.pth")
V2_PTH = os.path.join(BASE_DIR, "models", "mobilenet_ljk_v2.pth")
WEB_ONNX = os.path.join(BASE_DIR, "web", "models", "mobilenet_ljk.onnx")

EPOCHS = 25
BATCH_SIZE = 32
LR = 3e-4
IMAGE_SIZE = 224
SEED = 42


def main():
    torch.manual_seed(SEED)

    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.92, 1.08), shear=4),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_train_ds = datasets.ImageFolder(DATA_DIR, transform=train_tf)
    full_val_ds = datasets.ImageFolder(DATA_DIR, transform=val_tf)

    class_names = full_train_ds.classes
    num_classes = len(class_names)
    print(f"[INFO] Kelas terdeteksi ({num_classes}): {class_names}")
    if num_classes < 3:
        raise ValueError("Folder sorted_dataset harus memiliki 3 kelas: 0_kosong, 1_silang, 2_batal.")

    # Split 85% train / 15% val secara acak tapi deterministik
    total_len = len(full_train_ds)
    indices = torch.randperm(total_len).tolist()
    val_size = max(1, int(0.15 * total_len))
    val_idx, train_idx = indices[:val_size], indices[val_size:]

    train_ds = Subset(full_train_ds, train_idx)
    val_ds = Subset(full_val_ds, val_idx)

    # Hitung bobot kelas otomatis agar kelas dengan sampel lebih sedikit tidak kalah suara
    targets = [full_train_ds.targets[i] for i in train_idx]
    class_counts = [max(1, targets.count(c)) for c in range(num_classes)]
    weights = [sum(class_counts) / (num_classes * c) for c in class_counts]
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    for c_name, cnt in zip(class_names, class_counts):
        print(f"  - {c_name:10s}: {cnt} sampel latih")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Inisialisasi MobileNetV3-Small & transfer bobot backbone dari v1 jika tersedia
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    if os.path.exists(V1_PTH):
        ckpt = torch.load(V1_PTH, map_location="cpu")
        sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt.state_dict()
        backbone_sd = {k: v for k, v in sd.items() if not k.startswith("classifier.3.")}
        model.load_state_dict(backbone_sd, strict=False)
        print("[INFO] Backbone ditransfer dari mobilenet_ljk.pth (v1)")

    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print(f"\n[GPU MPS AKTIF] Memulai fine-tuning {EPOCHS} epoch...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_correct += (out.argmax(dim=1) == labels).sum().item()
            train_total += imgs.size(0)

        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                val_correct += (out.argmax(dim=1) == labels).sum().item()
                val_total += imgs.size(0)

        train_acc = (train_correct / train_total) * 100
        val_acc = (val_correct / val_total) * 100

        if val_acc >= best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {train_loss/train_total:.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%")

    # Simpan model terbaik (.pth)
    os.makedirs(os.path.dirname(V2_PTH), exist_ok=True)
    model.load_state_dict(best_weights)
    torch.save({"model_state_dict": best_weights, "classes": class_names}, V2_PTH)
    print(f"\n[OK] Model v2 terbaik (Val Acc: {best_acc:.2f}%) tersimpan di: {V2_PTH}")

    # Langsung export single-file ONNX ke web/models/mobilenet_ljk.onnx
    os.makedirs(os.path.dirname(WEB_ONNX), exist_ok=True)
    data_file = WEB_ONNX + ".data"
    for f in (WEB_ONNX, data_file):
        if os.path.exists(f):
            os.remove(f)

    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    torch.onnx.export(
        model,
        dummy,
        WEB_ONNX,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    onnx_model = onnx.load(WEB_ONNX, load_external_data=True)
    if os.path.exists(WEB_ONNX):
        os.remove(WEB_ONNX)
    if os.path.exists(data_file):
        os.remove(data_file)
    onnx.save_model(onnx_model, WEB_ONNX, save_as_external_data=False)

    size_mb = os.path.getsize(WEB_ONNX) / (1024 * 1024)
    print(f"[ONNX SIAP] {WEB_ONNX} ({num_classes} kelas, {size_mb:.2f} MB, single-file)")


if __name__ == "__main__":
    main()