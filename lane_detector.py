# lane_detector.py

import cv2
import numpy as np
import warnings


def canny_edge_detector(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
    canny_image = cv2.Canny(blurred_image, 50, 150)
    return canny_image


def region_of_interest(image):
    height = image.shape[0]
    polygons = np.array([
        [(100, height), (1200, height), (600, 300)]
    ])
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            try:
                x1, y1, x2, y2 = line.reshape(4)
                cv2.line(line_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 10)
            except (OverflowError, ValueError):
                continue
    return line_image


def make_coordinates(image, line_parameters):
    slope, intercept = line_parameters
    y1 = image.shape[0]
    y2 = int(y1 * (3 / 5))
    if slope == 0:
        slope = 0.0001
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])


def average_slope_intercept(image, lines):
    left_fit = []
    right_fit = []
    if lines is None:
        return None
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if abs(x1 - x2) < 5:
            continue
        try:
            parameters = np.polyfit((x1, x2), (y1, y2), 1)
            slope = parameters[0]
            intercept = parameters[1]
            if np.isfinite(slope) and np.isfinite(intercept):
                if slope < 0:
                    left_fit.append((slope, intercept))
                else:
                    right_fit.append((slope, intercept))
        except np.linalg.LinAlgError:
            # This can happen with poorly conditioned data
            continue

    left_line, right_line = None, None
    if left_fit:
        left_fit_average = np.average(left_fit, axis=0)
        try:
            left_line = make_coordinates(image, left_fit_average)
        except (OverflowError, ZeroDivisionError):
            left_line = None
    if right_fit:
        right_fit_average = np.average(right_fit, axis=0)
        try:
            right_line = make_coordinates(image, right_fit_average)
        except (OverflowError, ZeroDivisionError):
            right_line = None

    valid_lines = [line for line in [left_line, right_line] if line is not None]
    return np.array(valid_lines) if valid_lines else None


def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return None

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    output_path = 'static/uploads/output_video.mp4'

    # FINAL FIX: Use a different H.264 codec identifier.
    fourcc = cv2.VideoWriter_fourcc(*'H264')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # Check if the VideoWriter was successfully initialized
    if not out.isOpened():
        print("Error: Could not open VideoWriter. Trying a fallback codec 'mp4v'.")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        if not out.isOpened():
            print("Fatal: Fallback codec also failed. Video saving will not work.")
            return None

    while (cap.isOpened()):
        ret, frame = cap.read()
        if not ret:
            break
        try:
            canny = canny_edge_detector(frame)
            cropped_image = region_of_interest(canny)
            lines = cv2.HoughLinesP(cropped_image, 2, np.pi / 180, 100, np.array([]), minLineLength=40, maxLineGap=5)
            averaged_lines = average_slope_intercept(frame, lines)

            final_image = frame
            if averaged_lines is not None and len(averaged_lines) > 0:
                line_image = display_lines(frame, averaged_lines)
                final_image = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
        except Exception as e:
            print(f"Skipping a problematic frame due to error: {e}")
            final_image = frame

        out.write(final_image)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    return output_path
