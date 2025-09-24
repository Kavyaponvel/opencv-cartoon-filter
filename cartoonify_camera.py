import cv2
import numpy as np

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame (mirror view)
    frame = cv2.flip(frame, 1)

    # Resize (optional for performance)
    frame = cv2.resize(frame, (640, 480))

    # Step 1: Grayscale + slight blur
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)  # smaller blur for clarity

    # Step 2: Edge detection (sharper outlines)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9, 9
    )

    # Step 3: Smooth colors (only once to avoid over-blur)
    color = cv2.bilateralFilter(frame, d=9, sigmaColor=150, sigmaSpace=150)

    # Step 4: Combine edges + color
    cartoon = cv2.bitwise_and(color, color, mask=edges)

    # Step 5: Blend with original to keep clarity
    cartoon = cv2.addWeighted(frame, 0.3, cartoon, 0.7, 0)

    # Show outputs
    cv2.imshow("Cartoon Effect (Clear)", cartoon)
    cv2.imshow("Original", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
