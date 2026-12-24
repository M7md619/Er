import argparse
import os
import zipfile
from ultralytics import YOLO


def extract_dataset(zip_path: str, extract_to: str = "dataset_out") -> str:
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    return os.path.join(extract_to, "data.yaml")


def train_and_export(data_yaml: str, model_name: str = "yolo11n.pt", epochs: int = 100):
    model = YOLO(model_name)

    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=-1,
        patience=20,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        amp=True,
        mosaic=1.0,
        mixup=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project="runs/train",
        name="custom_model",
        exist_ok=True,
        plots=True,
    )

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")

    best_pt = "runs/train/custom_model/weights/best.pt"
    best_model = YOLO(best_pt)
    onnx_path = best_model.export(
        format="onnx",
        opset=17,
        simplify=True,
        dynamic=False,
        imgsz=640,
    )

    print(f"[DONE] PyTorch model: {best_pt}")
    print(f"[DONE] ONNX model:    {onnx_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLO and export .pt & .onnx")
    parser.add_argument("--zip", type=str, required=True, help="Path to dataset.zip exported from the Android app")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base pretrained model")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    args = parser.parse_args()

    yaml_path = extract_dataset(args.zip)
    train_and_export(yaml_path, model_name=args.model, epochs=args.epochs)
