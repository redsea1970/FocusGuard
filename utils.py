"""Звуковые уведомления, статистика и отрисовка предупреждений."""

import time
from typing import Optional

import cv2
import numpy as np
import pygame


class SoundManager:
    """Менеджер звуковых уведомлений с защитой от частых повторов."""

    def __init__(self, sound_file: Optional[str] = None) -> None:
        self.sound_file = sound_file
        self.last_alert_time = 0.0
        self.alert_cooldown = 2.0
        self.sound = None
        self.use_beep = True

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(
                    frequency=22050, size=-16, channels=2, buffer=512
                )
            if sound_file:
                self.sound = pygame.mixer.Sound(sound_file)
                self.use_beep = False
        except (pygame.error, OSError):
            self.use_beep = True

    def play_alert(self) -> None:
        current_time = time.time()
        if current_time - self.last_alert_time <= self.alert_cooldown:
            return

        try:
            if self.use_beep:
                self._beep()
            elif self.sound is not None:
                self.sound.play()
            self.last_alert_time = current_time
        except pygame.error:
            self.use_beep = True

    @staticmethod
    def _beep() -> None:
        duration = 0.3
        frequency = 880
        sample_rate = 22050
        frames = int(duration * sample_rate)
        samples = (
            4096
            * np.sin(2.0 * np.pi * frequency * np.arange(frames) / sample_rate)
        ).astype(np.int16)
        stereo = np.repeat(samples.reshape(frames, 1), 2, axis=1)
        pygame.sndarray.make_sound(stereo).play()


class StatisticsTracker:
    """Считает время в сфокусированном и отвлечённом состояниях."""

    def __init__(self) -> None:
        self.total_focused_time = 0.0
        self.total_distracted_time = 0.0
        self.last_state = None
        self.last_state_start = None

    def update(self, is_distracted: bool) -> None:
        now = time.time()
        if self.last_state is None:
            self.last_state = is_distracted
            self.last_state_start = now
            return

        if is_distracted != self.last_state:
            duration = now - self.last_state_start
            if self.last_state:
                self.total_distracted_time += duration
            else:
                self.total_focused_time += duration
            self.last_state = is_distracted
            self.last_state_start = now

    def get_stats(self) -> dict:
        focused = self.total_focused_time
        distracted = self.total_distracted_time

        if self.last_state is not None and self.last_state_start is not None:
            duration = time.time() - self.last_state_start
            if self.last_state:
                distracted += duration
            else:
                focused += duration

        total = focused + distracted
        return {
            "focused_seconds": focused,
            "distracted_seconds": distracted,
            "total_seconds": total,
            "focus_percentage": focused / total * 100 if total else 0.0,
        }

    def reset(self) -> None:
        self.__init__()


def draw_alert(
    frame: np.ndarray,
    message: str = "Вернись к работе!",
    color=(0, 0, 255),
) -> np.ndarray:
    """Добавляет полупрозрачное предупреждение на кадр."""
    overlay = frame.copy()
    height, width = frame.shape[:2]
    cv2.rectangle(overlay, (0, 0), (width, height), color, -1)
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(message, font, 1.5, 3)[0]
    text_x = (width - text_size[0]) // 2
    text_y = (height - text_size[1]) // 2
    cv2.putText(
        frame, message, (text_x, text_y), font, 1.5, (255, 255, 255), 3
    )
    cv2.putText(frame, message, (text_x, text_y), font, 1.5, color, 2)
    return frame
