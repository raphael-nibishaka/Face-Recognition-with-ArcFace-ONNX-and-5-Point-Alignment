"""
camera.py - Video capture testing and FPS monitoring
Responsibility: Test video capture functionality and measure frame rate
"""
import cv2
import time
import os

class Camera:
    def __init__(self, source=1, width=640, height=480):
        if os.name == 'nt':
            # On Windows, CAP_DSHOW is often faster/more reliable
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(source)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            print(f"[Camera] Error: Could not open camera source {source}")
            raise RuntimeError(f"Could not open camera {source}")
        else:
            print(f"[Camera] Successfully opened camera source {source}")

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        # Convert to RGB immediately as our pipeline expects RGB
        if frame is None or frame.size == 0:
            return None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame_rgb

    def release(self):
        self.cap.release()


def test_camera():
    """Test camera capture and measure FPS"""
    print("=== Camera Test ===")
    print("Press 'q' to quit")

    camera = Camera()

    frame_count = 0
    start_time = time.time()

    cv2.namedWindow("Camera Test", cv2.WINDOW_AUTOSIZE)

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            print("Failed to get frame")
            break

        # Convert back to BGR for display
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        # Calculate FPS
        frame_count += 1
        elapsed = time.time() - start_time
        if elapsed > 0:
            fps = frame_count / elapsed
            cv2.putText(frame_bgr, f"FPS: {fps:.2f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Camera Test", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

    print(f"\nTotal frames: {frame_count}")
    print(f"Average FPS: {frame_count / elapsed:.2f}")


if __name__ == "__main__":
    test_camera()
