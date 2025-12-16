import os
import glob
import time
import cv2
from ultralytics import YOLO
from panel import draw_panel

def run_folder_inference(
    model_path,
    folder_path,
    output_dir="output",
    imgsz=960
):
    os.makedirs(output_dir, exist_ok=True)

    model = YOLO(model_path)

    image_paths = sorted(
        glob.glob(os.path.join(folder_path, "*.jpg")) +
        glob.glob(os.path.join(folder_path, "*.png")) +
        glob.glob(os.path.join(folder_path, "*.jpeg"))
    )

    if not image_paths:
        print("[WARNING] No images found")
        return

    model_tag = os.path.splitext(os.path.basename(model_path))[0]

    for img_path in image_paths:
        img = cv2.imread(img_path)

        start = time.time()
        result = model(img, imgsz=imgsz, verbose=False)[0]
        infer_time_ms = (time.time() - start) * 1000

        annotated = result.plot(
            labels=True,
            conf=True,
            line_width=1
        )

        final_img = draw_panel(
            result,
            annotated.copy(),
            infer_time_ms=infer_time_ms
        )

        name, ext = os.path.splitext(os.path.basename(img_path))
        save_path = os.path.join(
            output_dir,
            f"{name}_{model_tag}{ext}"
        )

        cv2.imwrite(save_path, final_img)
        print(f"[SAVED] {save_path} | {infer_time_ms:.1f} ms")


def main():
    run_folder_inference(
        model_path="test_models/FineT_Rbest.pt",
        folder_path="test_img",
        output_dir="output"
    )


if __name__ == "__main__":
    main()
