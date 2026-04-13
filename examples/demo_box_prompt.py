import cv2
from sam_module import SAMSegmenter

RGB_PATH = "sample.jpg"
CHECKPOINT_PATH = "checkpoints/SAM/sam_vit_h_4b8939.pth"

def main():
    image_bgr = cv2.imread(RGB_PATH)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {RGB_PATH}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    segmenter = SAMSegmenter(
        checkpoint_path=CHECKPOINT_PATH,
        model_type="vit_h",
        device="cpu",
    )

    box_xyxy = [350, 200, 500, 420]
    mask = segmenter.segment_from_box(image_rgb, box_xyxy)

    cv2.imwrite("mask_box.png", mask * 255)
    print("Saved mask to mask_box.png")

if __name__ == "__main__":
    main()
