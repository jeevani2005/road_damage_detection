import cv2
import os

# ===== Dataset Folder =====
DATASET_DIR = r"C:\Users\JJVEERA\PycharmProjects\Road_Damage_2\roaddamage\train"

# ===== SIFT Detector =====
sift = cv2.SIFT_create()

for file in os.listdir(DATASET_DIR):

    if not file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(DATASET_DIR, file)

    img = cv2.imread(img_path)

    if img is None:
        print("Cannot read:", img_path)
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect crack edges
    edges = cv2.Canny(gray, 50, 150)

    # Apply SIFT
    keypoints, descriptors = sift.detectAndCompute(edges, None)

    # Draw keypoints
    output = cv2.drawKeypoints(
        img,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    cv2.imshow("SIFT Crack Detection", output)

    key = cv2.waitKey(0)

    if key == 27:   # ESC key to exit
        break

cv2.destroyAllWindows()