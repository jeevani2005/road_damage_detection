import cv2
import numpy as np

# Create a blank image (500x500, white)
image = np.ones((500, 500, 3), dtype=np.uint8) * 255

# Bounding box coordinates
x1, y1 = 100, 100
x2, y2 = 300, 300

# Label and confidence
label = "synthetic_target"
confidence = 0.9
text = f"{label}: {confidence:.1f}"

# Draw bounding box
cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

# Put label text above the box
cv2.putText(image, text, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# Show image
cv2.imshow("Bounding Box", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save image
cv2.imwrite("synthetic_bbox.png", image)