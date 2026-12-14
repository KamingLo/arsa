import os
import onnx
import torch
import torch.nn as nn
from torchvision import models

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2_PTH = os.path.join(BASE_DIR, "models", "mobilenet_ljk_v2.pth")
WEB_ONNX = os.path.join(BASE_DIR, "web", "models", "mobilenet_ljk.onnx")
BATCH_SIZE = 1  # Static batch 1 agar aman dari bug batch > 1 di WebGPU


def main():
    if not os.path.exists(V2_PTH):
        raise FileNotFoundError(f"Model v2 tidak ditemukan di: {V2_PTH}")

    ckpt = torch.load(V2_PTH, map_location="cpu")
    state_dict = ckpt["model_state_dict"]
    classes = ckpt.get("classes", ["0_kosong", "1_silang", "2_batal"])
    num_classes = len(classes)

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    model.load_state_dict(state_dict)
    model.to("cpu").eval()

    data_file = WEB_ONNX + ".data"
    for f in (WEB_ONNX, data_file):
        if os.path.exists(f):
            os.remove(f)

    dummy = torch.randn(BATCH_SIZE, 3, 224, 224, device="cpu")
    torch.onnx.export(
        model,
        dummy,
        WEB_ONNX,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
    )

    onnx_model = onnx.load(WEB_ONNX, load_external_data=True)
    if os.path.exists(WEB_ONNX):
        os.remove(WEB_ONNX)
    if os.path.exists(data_file):
        os.remove(data_file)
    onnx.save_model(onnx_model, WEB_ONNX, save_as_external_data=False)

    checked = onnx.load(WEB_ONNX)
    onnx.checker.check_model(checked)
    in_shape = [d.dim_value for d in checked.graph.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in checked.graph.output[0].type.tensor_type.shape.dim]
    print(f"[CPU EXPORT OK] mobilenet_ljk.onnx siap! Input: {in_shape} -> Output: {out_shape} | Kelas: {classes}")


if __name__ == "__main__":
    main()