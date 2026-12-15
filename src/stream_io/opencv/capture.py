"""OpenCV webcam and network/file capture."""
import cv2


def open_capture(source: str | int) -> cv2.VideoCapture | None:
    """Use native webcam capture for indices and the FFmpeg backend otherwise."""
    if isinstance(source, int):
        return cv2.VideoCapture(source)

    cap = cv2.VideoCapture()
    for prop, ms in (
        (cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000),
        (cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000),
    ):
        try:
            _ = cap.set(prop, ms)
        except cv2.error:
            pass  # build without this prop support
    if not cap.open(source, cv2.CAP_FFMPEG):
        cap.release()
        return None
    return cap
