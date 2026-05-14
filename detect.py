import torch
import cv2
import os
import numpy as np
import torchvision.transforms as T
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.ssdlite import SSDLite320_MobileNet_V3_Large_Weights

# ================= SETTINGS =================
MODEL_PATH = "damage_model.pth"
DATASET_DIR = "roaddamage"
CONF = 0.25

CLASS_NAMES = [
    "background",
    "crack",
    "pothole",
    "hole"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

# ================= LOAD SSD MODEL =================
weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
model = ssdlite320_mobilenet_v3_large(weights=weights)

num_classes = len(CLASS_NAMES)
model.head.classification_head.num_classes = num_classes

state_dict = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state_dict)

model.to(device)
model.eval()
print("Model loaded successfully!")

# ================= TRANSFORM =================
transform = T.Compose([
    T.ToTensor()
])

# ================= FOG ENHANCEMENT FUNCTION =================
def enhance_fog(img):

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # CLAHE enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Sharpening kernel
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]], dtype=np.float32)

    enhanced = cv2.filter2D(enhanced, -1, kernel)

    return enhanced


# ================= TEST FOLDERS =================
folders = ["train", "val"]

for folder in folders:

    folder_path = os.path.join(DATASET_DIR, folder)

    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        continue

    print(f"\n===== Checking Folder: {folder} =====")

    for file in os.listdir(folder_path):

        if not file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(folder_path, file)
        img = cv2.imread(img_path)

        if img is None:
            print("Error reading:", file)
            continue

        original = img.copy()

        # ================= IMAGE ENHANCEMENT =================
        img = enhance_fog(img)

        # Convert BGR → RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = transform(img_rgb).to(device)

        # ================= PREDICTION =================
        with torch.no_grad():
            outputs = model([img_tensor])[0]

        boxes = outputs["boxes"]
        scores = outputs["scores"]
        labels = outputs["labels"]

        print(f"\nImage: {file}")

        if len(scores) == 0 or scores.max().item() < CONF:
            print("Result: NO DAMAGE DETECTED")
            cv2.putText(original, "No Damage", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        else:

            max_score = scores.max().item()
            print(f"Highest Confidence: {max_score:.2f}")

            for box, score, label in zip(boxes, scores, labels):

                if score < CONF:
                    continue

                x1, y1, x2, y2 = map(int, box)
                damage_type = CLASS_NAMES[label] if label < len(CLASS_NAMES) else "damage"

                print(f"Detected: {damage_type} | Confidence: {score:.2f}")

                cv2.rectangle(original, (x1, y1), (x2, y2), (0, 255, 0), 2)

                text = f"{damage_type} ({score:.2f})"
                cv2.putText(original, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)

        cv2.imshow("Road Damage Detection (SSD)", original)
        key = cv2.waitKey(0)

        if key == 27:
            break

cv2.destroyAllWindows()