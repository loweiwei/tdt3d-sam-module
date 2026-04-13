import json
import cv2
import numpy as np
from sam_module import SAMSegmenter

RGB_PATH = "data/00150.jpg"
JSON_PATH = "data/00150.json"
CHECKPOINT_PATH = "checkpoints/SAM/sam_vit_h_4b8939.pth"

def main():
    image_bgr = cv2.imread(RGB_PATH)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    objects = data["result_response"]["data"]["result"]["objects"]

    segmenter = SAMSegmenter(
        checkpoint_path=CHECKPOINT_PATH,
        model_type="vit_h",
        device="cpu",
    )

    idx = 0
    for obj in objects:
        if obj["category"] != "window":
            continue

        box_xyxy = [int(v) for v in obj["bbox"]]
        score = obj["score"]

        print(f"window {idx}: box={box_xyxy}, score={score:.3f}")

        mask = segmenter.segment_from_box(image_rgb, box_xyxy)

        cv2.imwrite(f"mask_window_{idx}.png", mask * 255)

        vis = image_bgr.copy()
        x1, y1, x2, y2 = box_xyxy
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite(f"box_window_{idx}.png", vis)

        overlay = image_bgr.copy()
        overlay[mask > 0] = (
            0.5 * overlay[mask > 0] + 0.5 * np.array([0, 0, 255])
        ).astype(np.uint8)
        cv2.imwrite(f"overlay_window_{idx}.png", overlay)

        idx += 1

if __name__ == "__main__":
    main()