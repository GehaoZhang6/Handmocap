import numpy as np
from collections import namedtuple
import models.depthai_hand_tracker.mediapipe_utils as mpu
import cv2
from pathlib import Path
from models.depthai_hand_tracker.FPS import FPS, now
import time
import sys
from math import sin, cos

SCRIPT_DIR = Path(__file__).resolve().parent

PALM_DETECTION_MODEL = str(SCRIPT_DIR / "models/palm_detection_sh4.blob")
LANDMARK_MODEL_FULL = str(SCRIPT_DIR / "models/hand_landmark_full_sh4.blob")
LANDMARK_MODEL_LITE = str(SCRIPT_DIR / "models/hand_landmark_lite_sh4.blob")
LANDMARK_MODEL_SPARSE = str(SCRIPT_DIR / "models/hand_landmark_sparse_sh4.blob")


def to_planar(arr: np.ndarray, shape: tuple) -> np.ndarray:
    return cv2.resize(arr, shape).transpose(2, 0, 1)


class HandTracker:
    """
    Arguments:
    - input_src: frame source,
                    - a file path of an image or a video (e.g., "video.mp4"),
                    - an integer (eg 0) for a webcam id,
    - pd_score: confidence score to determine whether a detection is reliable (a float between 0 and 1).
    - use_lm: boolean. When True, run landmark model. Otherwise, only palm detection model is run
    - lm_score_thresh : confidence score to determine whether landmarks prediction is reliable (a float between 0 and 1).
    - solo: boolean, when True detect one hand max
    - crop : boolean which indicates if square cropping on source images is applied or not
    - use_gesture : boolean, when True, recognize hand poses from a predefined set of poses
    - use_handedness_average : boolean, when True the handedness is the average of the last collected handednesses.
    - single_hand_tolerance_thresh (Duo mode only) : tolerance threshold for single hand detection
    - stats : boolean, when True, display some statistics when exiting.
    - trace : int, 0 = no trace, otherwise print some debug messages


    """

    def __init__(self, input_src=None,
                 pd_score_thresh=0.5,
                 pd_nms_thresh=0.3,
                 use_lm=True,
                 lm_score_thresh=0.5,
                 solo=False,
                 crop=False,
                 use_gesture=False,
                 use_handedness_average=True,
                 single_hand_tolerance_thresh=10,
                 stats=False,
                 trace=0,
                 ):

        print("=" * 60)
        print("Hand Tracker - Video Processing Mode (No DepthAI Device)")
        print("=" * 60)

        self.pd_score_thresh = pd_score_thresh
        self.pd_nms_thresh = pd_nms_thresh
        self.use_lm = use_lm
        self.lm_score_thresh = lm_score_thresh

        if not use_lm and solo:
            print("Warning: solo mode deactivated when not using landmarks")
            self.solo = False
        else:
            self.solo = solo

        if self.use_lm:
            self.max_hands = 1 if self.solo else 2
        else:
            self.max_hands = 20

        self.crop = crop
        self.stats = stats
        self.trace = trace
        self.use_gesture = use_gesture
        self.use_handedness_average = use_handedness_average
        self.single_hand_tolerance_thresh = single_hand_tolerance_thresh

        if input_src is None:
            print("Error: input_src cannot be None in video processing mode")
            print("Please provide a video file path or webcam ID (e.g., 0)")
            sys.exit(1)

        if isinstance(input_src, str) and (input_src.endswith('.jpg') or input_src.endswith('.png')):
            self.input_type = "image"
            self.img = cv2.imread(input_src)
            if self.img is None:
                print(f"Error: Cannot read image from {input_src}")
                sys.exit(1)
            self.video_fps = 25
            self.img_h, self.img_w = self.img.shape[:2]
            print(f"Image loaded: {input_src}")
            print(f"  - Size: {self.img_w}x{self.img_h}")
        else:
            self.input_type = "video"
            if isinstance(input_src, str) and input_src.isdigit():
                input_src = int(input_src)

            if isinstance(input_src, int):
                print(f"Using webcam {input_src}")
            else:
                print(f"Reading video from: {input_src}")

            self.cap = cv2.VideoCapture(input_src)
            if not self.cap.isOpened():
                print(f"Error: Cannot open video source {input_src}")
                sys.exit(1)

            self.video_fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            self.img_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.img_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

            print("Video properties:")
            print(f"  - Resolution: {self.img_w}x{self.img_h}")
            print(f"  - FPS: {self.video_fps}")
            if total_frames > 0:
                print(f"  - Total frames: {total_frames}")
                duration = total_frames / self.video_fps if self.video_fps > 0 else 0
                print(f"  - Duration: {duration:.2f} seconds")

        print(f"\nOriginal frame size: {self.img_w}x{self.img_h}")
        if self.crop:
            self.frame_size = min(self.img_w, self.img_h)
        else:
            self.frame_size = max(self.img_w, self.img_h)

        self.crop_w = max((self.img_w - self.frame_size) // 2, 0)
        if self.crop_w: print(f"Cropping on width : {self.crop_w}")
        self.crop_h = max((self.img_h - self.frame_size) // 2, 0)
        if self.crop_h: print(f"Cropping on height : {self.crop_h}")

        self.pad_w = max((self.frame_size - self.img_w) // 2, 0)
        if self.pad_w: print(f"Padding on width : {self.pad_w}")
        self.pad_h = max((self.frame_size - self.img_h) // 2, 0)
        if self.pad_h: print(f"Padding on height : {self.pad_h}")

        if self.crop:
            self.img_h = self.img_w = self.frame_size
        print(f"Frame working size: {self.img_w}x{self.img_h}")

        self.pd_input_length = 128
        self.anchors = mpu.generate_handtracker_anchors(self.pd_input_length, self.pd_input_length)
        self.nb_anchors = self.anchors.shape[0]
        print(f"\n{self.nb_anchors} anchors created for palm detection")

        try:
            import mediapipe as mp
            self.mp_hands = mp.solutions.hands
            self.hands_detector = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                min_detection_confidence=self.pd_score_thresh,
                min_tracking_confidence=self.lm_score_thresh
            )
            self.use_mediapipe = True
            print("\nMediaPipe initialized successfully")
        except ImportError:
            print("\nWarning: MediaPipe not available. Install with: pip install mediapipe")
            print("Running in dummy mode (no actual hand detection)")
            self.use_mediapipe = False

        self.fps = FPS()

        self.nb_frames_pd_inference = 0
        self.nb_frames_lm_inference = 0
        self.nb_lm_inferences = 0
        self.nb_failed_lm_inferences = 0
        self.nb_frames_lm_inference_after_landmarks_ROI = 0
        self.nb_frames_no_hand = 0
        self.glob_pd_rtrip_time = 0
        self.glob_lm_rtrip_time = 0

        self.use_previous_landmarks = False
        self.nb_hands_in_previous_frame = 0
        if not self.solo:
            self.single_hand_count = 0

        if use_handedness_average:
            self.handedness_avg = [mpu.HandednessAverage() for i in range(self.max_hands)]

        print("\n" + "=" * 60)
        print("Initialization complete. Starting processing...")
        print("=" * 60 + "\n")

    def process_mediapipe_results(self, results, frame_shape):
        hands = []

        if results.multi_hand_landmarks:
            for idx, (hand_landmarks, handedness) in enumerate(zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
            )):

                hand = mpu.HandRegion()
                hand.lm_score = handedness.classification[0].score
                hand.handedness = 1.0 if handedness.classification[0].label == "Right" else 0.0
                hand.label = "right" if hand.handedness > 0.5 else "left"

                h, w = frame_shape[:2]
                landmarks = []
                for lm in hand_landmarks.landmark:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    landmarks.append([x, y])
                hand.landmarks = np.array(landmarks, dtype=np.int32)

                x_coords = hand.landmarks[:, 0]
                y_coords = hand.landmarks[:, 1]
                x_min, x_max = x_coords.min(), x_coords.max()
                y_min, y_max = y_coords.min(), y_coords.max()

                margin = 20
                x_min = max(0, x_min - margin)
                y_min = max(0, y_min - margin)
                x_max = min(w, x_max + margin)
                y_max = min(h, y_max + margin)

                hand.rect_points = np.array([
                    [x_min, y_max],
                    [x_max, y_max],
                    [x_max, y_min],
                    [x_min, y_min]
                ], dtype=np.float32)

                if self.use_gesture:
                    mpu.recognize_gesture(hand)

                hands.append(hand)

        return hands

    def next_frame(self):
        bag = {}
        self.fps.update()

        if self.input_type == "image":
            frame = self.img.copy()
        else:
            ok, frame = self.cap.read()
            if not ok:
                return None, None, None

        video_frame = frame[self.crop_h:self.crop_h + self.frame_size,
                      self.crop_w:self.crop_w + self.frame_size]

        if self.pad_h or self.pad_w:
            square_frame = cv2.copyMakeBorder(
                video_frame,
                self.pad_h, self.pad_h,
                self.pad_w, self.pad_w,
                cv2.BORDER_CONSTANT
            )
        else:
            square_frame = video_frame

        if self.use_mediapipe:
            start_time = now()

            rgb_frame = cv2.cvtColor(square_frame, cv2.COLOR_BGR2RGB)
            results = self.hands_detector.process(rgb_frame)

            detection_time = now() - start_time
            self.glob_pd_rtrip_time += detection_time
            self.nb_frames_pd_inference += 1

            self.hands = self.process_mediapipe_results(results, square_frame.shape)

            if self.trace & 1:
                print(f"Detection - nb hands detected: {len(self.hands)}")

            bag["pd_inference"] = 1
            if self.use_lm:
                bag["lm_inference"] = len(self.hands)
                self.nb_frames_lm_inference += 1
                self.nb_lm_inferences += len(self.hands)
        else:
            self.hands = []
            self.nb_frames_pd_inference += 1

        if len(self.hands) == 0:
            self.nb_frames_no_hand += 1

        nb_hands = len(self.hands)
        safe_n = min(nb_hands, self.max_hands, len(self.handedness_avg))
        if self.use_lm and self.use_handedness_average and nb_hands > 0:
            if not self.use_previous_landmarks or self.nb_hands_in_previous_frame != nb_hands:
                for i in range(safe_n):
                    self.handedness_avg[i].reset()

            for i in range(safe_n):
                val = getattr(self.hands[i], "handedness", None)
                if val is None:
                    continue
                self.hands[i].handedness = self.handedness_avg[i].update(val)
                self.hands[i].label = "right" if self.hands[i].handedness > 0.5 else "left"

        if not self.solo and nb_hands == 2:
            if (self.hands[0].handedness - 0.5) * (self.hands[1].handedness - 0.5) > 0:
                self.hands = [self.hands[0]]
                nb_hands = 1
                if self.trace & 1:
                    print("!!! Removing one hand because same handedness")

        if not self.solo:
            if nb_hands == 1:
                self.single_hand_count += 1
            else:
                self.single_hand_count = 0

        if nb_hands > 0 and hasattr(self.hands[0], 'landmarks'):
            for hand in self.hands:
                if self.pad_h > 0:
                    hand.landmarks[:, 1] -= self.pad_h
                    if hasattr(hand, 'rect_points'):
                        hand.rect_points[:, 1] -= self.pad_h
                if self.pad_w > 0:
                    hand.landmarks[:, 0] -= self.pad_w
                    if hasattr(hand, 'rect_points'):
                        hand.rect_points[:, 0] -= self.pad_w

        self.nb_hands_in_previous_frame = nb_hands

        return video_frame, self.hands, bag

    def exit(self):
        if self.input_type == "video":
            self.cap.release()

        if self.use_mediapipe:
            self.hands_detector.close()

        if self.stats:
            nb_frames = self.fps.nb_frames()
            print("\n" + "=" * 60)
            print("Statistics:")
            print("=" * 60)
            print(f"FPS : {self.fps.get_global():.1f} f/s (# frames = {nb_frames})")
            print(
                f"# frames w/ no hand           : {self.nb_frames_no_hand} ({100 * self.nb_frames_no_hand / nb_frames:.1f}%)")
            print(
                f"# frames w/ detection         : {self.nb_frames_pd_inference} ({100 * self.nb_frames_pd_inference / nb_frames:.1f}%)")

            if self.use_lm:
                print(
                    f"# frames w/ landmark inference : {self.nb_frames_lm_inference} ({100 * self.nb_frames_lm_inference / nb_frames:.1f}%)")
                if not self.solo and self.nb_frames_lm_inference > 0:
                    print(
                        f"Average landmarks inferences/frame: {self.nb_lm_inferences / self.nb_frames_lm_inference:.2f}")
                if self.nb_lm_inferences > 0:
                    print(f"# lm inferences: {self.nb_lm_inferences}")

            if self.nb_frames_pd_inference > 0:
                print(f"Average detection time: {self.glob_pd_rtrip_time / self.nb_frames_pd_inference * 1000:.1f} ms")

            print("=" * 60)