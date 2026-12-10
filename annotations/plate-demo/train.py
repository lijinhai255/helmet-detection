"""在 Apple Silicon 上从分割权重微调餐盘模型，输出 PyTorch 和 ONNX。"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="FoodSeg103 的 .pt 初始权重")
    parser.add_argument("output", type=Path, help="训练记录和权重的输出目录")
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / "yolo/data.yaml"
    model = YOLO(args.weights.resolve(), task="segment")
    model.train(
        data=str(data), project=str(args.output.resolve()), name="plate",
        device="mps", imgsz=448, epochs=240, batch=3, nbs=3, workers=0,
        optimizer="AdamW", lr0=0.0015, lrf=0.08, warmup_epochs=0, freeze=8,
        mosaic=0, degrees=12, translate=0.12, scale=0.20, mask_ratio=2,
        amp=False, seed=19, deterministic=False, patience=0, val=False, plots=False,
    )
    # 验证集只有豆类。使用预定轮数的最终权重，不用这张图为酱汁类别挑选轮次。
    checkpoint = model.trainer.last
    YOLO(checkpoint).export(format="onnx", imgsz=448, device="cpu", dynamic=False,
                            opset=12, simplify=True, nms=False)


if __name__ == "__main__":
    main()
