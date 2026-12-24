"""Оценка концентрации по положению головы и направлению взгляда."""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class FocusMetrics:
    """Метрики состояния пользователя."""

    head_pose: Tuple[float, float, float]
    gaze_direction: str
    is_distracted: bool
    confidence: float


class FocusDetector:
    """Детектор на основе MediaPipe FaceMesh и геометрии лица."""

    FACE_3D_MODEL = np.array(
        [
            [-0.1, 0.0, -0.1],
            [0.1, 0.0, -0.1],
            [0.0, 0.0, 0.1],
            [-0.05, -0.1, 0.0],
            [0.05, -0.1, 0.0],
        ],
        dtype=np.float32,
    )
    FACE_INDICES = [33, 263, 1, 61, 291]

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.calibrated_center_yaw = 0.0
        self.calibrated_center_pitch = 0.0
        self.is_calibrated = False
        self.focal_length: Optional[float] = None
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float32)

    def _get_head_pose(self, landmarks, img_w: int, img_h: int):
        """Возвращает yaw, pitch и roll в градусах."""
        image_points = np.array(
            [[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in self.FACE_INDICES],
            dtype=np.float32,
        )

        if self.focal_length is None:
            self.focal_length = float(img_w)
            center = (img_w / 2.0, img_h / 2.0)
            self.camera_matrix = np.array(
                [
                    [self.focal_length, 0, center[0]],
                    [0, self.focal_length, center[1]],
                    [0, 0, 1],
                ],
                dtype=np.float32,
            )

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.FACE_3D_MODEL,
            image_points,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return 0.0, 0.0, 0.0

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        projection_matrix = cv2.hconcat((rotation_matrix, translation_vector))
        *_, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)

        yaw = float(euler_angles[1][0])
        pitch = float(euler_angles[0][0])
        roll = float(euler_angles[2][0])
        return yaw, pitch, roll

    def _estimate_gaze(self, landmarks, head_yaw: float) -> str:
        """Приближённо определяет направление взгляда по положению радужки."""
        left_iris = landmarks[468]
        right_iris = landmarks[473]
        left_outer, left_inner = landmarks[33], landmarks[133]
        right_outer, right_inner = landmarks[362], landmarks[263]

        left_width = abs(left_outer.x - left_inner.x)
        right_width = abs(right_outer.x - right_inner.x)
        left_norm = (
            (left_iris.x - left_inner.x) / left_width if left_width > 0 else 0.5
        )
        right_norm = (
            (right_iris.x - right_inner.x) / right_width if right_width > 0 else 0.5
        )
        gaze_x = (left_norm + (1.0 - right_norm)) / 2.0
        compensated_gaze = gaze_x + (head_yaw / 45.0) * 0.3

        if compensated_gaze < 0.35:
            return "left"
        if compensated_gaze > 0.65:
            return "right"

        vertical_denominator = landmarks[153].y - landmarks[144].y
        if abs(vertical_denominator) > 1e-6:
            vertical_ratio = (landmarks[159].y - landmarks[145].y) / vertical_denominator
            if vertical_ratio < 0.4:
                return "down"
        return "center"

    def calibrate(self, frame: np.ndarray) -> bool:
        """Сохраняет нейтральное положение головы по текущему кадру."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        if not results.multi_face_landmarks:
            return False

        height, width = frame.shape[:2]
        landmarks = results.multi_face_landmarks[0].landmark
        yaw, pitch, _ = self._get_head_pose(landmarks, width, height)
        self.calibrated_center_yaw = yaw
        self.calibrated_center_pitch = pitch
        self.is_calibrated = True
        return True

    def process_frame(self, frame: np.ndarray):
        """Обрабатывает кадр и возвращает изображение с метриками."""
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        metrics = None

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            yaw, pitch, roll = self._get_head_pose(landmarks, width, height)
            gaze = self._estimate_gaze(landmarks, yaw)

            if self.is_calibrated:
                distracted = (
                    abs(yaw - self.calibrated_center_yaw) > 20
                    or abs(pitch - self.calibrated_center_pitch) > 15
                    or gaze in ("left", "right", "down")
                )
            else:
                distracted = (
                    abs(yaw) > 25 or abs(pitch) > 20 or gaze != "center"
                )

            metrics = FocusMetrics(
                head_pose=(yaw, pitch, roll),
                gaze_direction=gaze,
                is_distracted=distracted,
                confidence=0.95,
            )
            self._draw_landmarks(frame, landmarks, width, height)
            self._draw_head_pose_info(frame, yaw, pitch, roll)

        return frame, metrics

    @staticmethod
    def _draw_landmarks(frame, landmarks, width: int, height: int) -> None:
        for landmark in landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

    @staticmethod
    def _draw_head_pose_info(frame, yaw: float, pitch: float, roll: float) -> None:
        for label, value, y in (
            ("Yaw", yaw, 50),
            ("Pitch", pitch, 80),
            ("Roll", roll, 110),
        ):
            cv2.putText(
                frame,
                f"{label}: {value:.1f}",
                (30, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
            )

    def close(self) -> None:
        """Освобождает ресурсы MediaPipe."""
        self.face_mesh.close()
