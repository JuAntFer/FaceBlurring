import os
import cv2
from ultralytics import YOLO
import torch

# Load YOLOv8 small face model
device = 0 if torch.cuda.is_available() else "cpu"  # use GPU if available
model = YOLO("yolov8n.pt").to(device)

def blur_faces(img, blur_strength=51):
    results = model(img, verbose=False, device=device)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # face bounding box
        face = img[y1:y2, x1:x2]

        if face.size == 0:  # skip if invalid bbox
            continue

        # Gaussian blur (must be odd numbers)
        blurred = cv2.GaussianBlur(face, (blur_strength, blur_strength), 30)
        img[y1:y2, x1:x2] = blurred

    return img

def main():
    img_path = "./data/testImage.jpg"
    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(img_path):
        print("Image doesn't exist")
        return
    
    img = cv2.imread(img_path)
    print("Original size:", img.shape)

    img = blur_faces(img, blur_strength=51)

    # Show result
    cv2.imshow("Blurred Faces", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save result
    cv2.imwrite(os.path.join(output_dir, "blurred_testImage_yolo.png"), img)
    print("Saved blurred image!")

if __name__ == "__main__":
    main()
