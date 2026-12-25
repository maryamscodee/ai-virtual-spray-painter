
import cv2
import numpy as np

# Create a white painting canvas
canvas = np.ones((600, 900, 3), dtype=np.uint8) * 255

# Window settings
cv2.namedWindow("Virtual Spray Painter")

# Display canvas
while True:
    cv2.imshow("Virtual Spray Painter", canvas)

    key = cv2.waitKey(1) & 0xFF

    # Press C to clear canvas
    if key == ord('c'):
        canvas[:] = 255

    # Press Q to quit
    elif key == ord('q'):
        break

cv2.destroyAllWindows()
