"""Streamlit-интерфейс FocusGuard."""

import queue
import time

import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from detector import FocusDetector
from utils import SoundManager, StatisticsTracker, draw_alert


st.set_page_config(
    page_title="FocusGuard - AI Assistant for Concentration",
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header {font-size: 2.5rem; color: #4CAF50; text-align: center;}
    .metric-card {background: #f0f2f6; border-radius: 10px;
                  padding: 20px; text-align: center;}
    .distracted {color: #ff4b4b; font-weight: bold;}
    .focused {color: #4CAF50; font-weight: bold;}
    </style>
    """,
    unsafe_allow_html=True,
)


if "detector" not in st.session_state:
    st.session_state.detector = FocusDetector()
if "stats" not in st.session_state:
    st.session_state.stats = StatisticsTracker()
if "sound_manager" not in st.session_state:
    st.session_state.sound_manager = SoundManager()
if "calibrated" not in st.session_state:
    st.session_state.calibrated = False


class VideoProcessor(VideoProcessorBase):
    """Обработчик видеокадров для streamlit-webrtc."""

    def __init__(self) -> None:
        self.detector = st.session_state.detector
        self.stats = st.session_state.stats
        self.sound_manager = st.session_state.sound_manager
        self.distracted_start = None
        self.frame_queue = queue.Queue(maxsize=1)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        processed, metrics = self.detector.process_frame(image)

        if metrics is not None:
            self.stats.update(metrics.is_distracted)
            if metrics.is_distracted:
                if self.distracted_start is None:
                    self.distracted_start = time.time()
                elif time.time() - self.distracted_start > 3.0:
                    processed = draw_alert(processed)
                    self.sound_manager.play_alert()
            else:
                self.distracted_start = None

            state = "ОТВЛЁКСЯ" if metrics.is_distracted else "ФОКУС"
            color = (0, 0, 255) if metrics.is_distracted else (0, 255, 0)
            cv2.putText(
                processed, state, (processed.shape[1] - 190, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
            )
            cv2.putText(
                processed, f"Gaze: {metrics.gaze_direction}",
                (processed.shape[1] - 190, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
            )

        # Храним только последний кадр для калибровки, чтобы очередь не росла.
        try:
            self.frame_queue.put_nowait(processed.copy())
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            self.frame_queue.put_nowait(processed.copy())

        return av.VideoFrame.from_ndarray(processed, format="bgr24")


st.markdown("<h1 class='main-header'>🎯 FocusGuard</h1>", unsafe_allow_html=True)
st.markdown("#### AI-ассистент для мониторинга концентрации")

column_video, column_stats = st.columns([2, 1])

with column_video:
    st.markdown("### 📹 Видеопоток")
    context = webrtc_streamer(
        key="focusguard",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    button_calibrate, button_reset = st.columns(2)
    with button_calibrate:
        if st.button("📸 Калибровка", use_container_width=True):
            processor = context.video_processor
            if processor is None:
                st.warning("Сначала включите видеопоток.")
            else:
                try:
                    calibration_frame = processor.frame_queue.get(timeout=1)
                    if st.session_state.detector.calibrate(calibration_frame):
                        st.session_state.calibrated = True
                        st.success("Калибровка успешна.")
                    else:
                        st.error("Лицо не найдено. Посмотрите в камеру.")
                except queue.Empty:
                    st.error("Не удалось получить кадр для калибровки.")

    with button_reset:
        if st.button("🔄 Сброс статистики", use_container_width=True):
            st.session_state.stats.reset()
            st.rerun()

with column_stats:
    st.markdown("### 📊 Статистика сессии")
    stats = st.session_state.stats.get_stats()
    st.markdown(
        f"""
        <div class='metric-card'>
          <h3>Фокус</h3>
          <p class='focused' style='font-size: 2rem;'>
            {stats['focus_percentage']:.1f}%
          </p>
          <p>Сфокусировано: {stats['focused_seconds']:.0f} с</p>
          <p>Отвлечений: {stats['distracted_seconds']:.0f} с</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if stats["total_seconds"] > 0:
        st.progress(stats["focus_percentage"] / 100, text="Фокус")

    if st.session_state.calibrated:
        st.success("✅ Откалибровано")
    else:
        st.warning("⚠️ Требуется калибровка")

    with st.expander("ℹ️ Как это работает"):
        st.markdown(
            """
            **Технологии**
            - MediaPipe FaceMesh — ключевые точки лица и радужки.
            - Head Pose Estimation — оценка позы головы через PnP.
            - Gaze approximation — геометрическая оценка направления взгляда.

            **Критерии отвлечения**
            - Поворот головы относительно калибровки более чем на 20°.
            - Наклон головы относительно калибровки более чем на 15°.
            - Взгляд в сторону или вниз.
            - Предупреждение показывается после непрерывного отвлечения
              более 3 секунд.
            """
        )

with st.sidebar:
    st.markdown("## 🎯 FocusGuard")
    st.markdown("### Digital Wellbeing Assistant")
    st.markdown("---")
    st.markdown("**Статус камеры:**")
    if context.video_processor:
        st.success("🟢 Видеопоток активен")
    else:
        st.error("🔴 Видеопоток не активен")
