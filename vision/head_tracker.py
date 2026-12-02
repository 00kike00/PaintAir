import time
import math
import cv2
import mediapipe as mp
import numpy as np
from vision.hand_tracker import OneEuroFilter


class HeadPoseTracker:
    def __init__(self, max_yaw=16.0, max_pitch=13.0, zona_muerta=2.2):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.max_yaw = max_yaw
        self.max_pitch = max_pitch
        self.zona_muerta = zona_muerta

        self.yaw_neutro = 0.0
        self.pitch_neutro = 0.0
        self._muestras_calibracion = []

        self._rvec = None
        self._tvec = None

        self._puntos_modelo_3d = np.array([
            (0.0, 0.0, 0.0),           # Punta de la nariz (1)
            (0.0, -330.0, -65.0),      # Barbilla (152)
            (-225.0, 170.0, -135.0),   # Comisura exterior ojo izquierdo (33)
            (225.0, 170.0, -135.0),    # Comisura exterior ojo derecho (263)
            (-150.0, -150.0, -125.0),  # Comisura izquierda boca (61)
            (150.0, -150.0, -125.0),   # Comisura derecha boca (291)
        ], dtype=np.float64)

        self._indices_landmarks = [1, 152, 33, 263, 61, 291]

        self.filtro_yaw = OneEuroFilter(min_cutoff=0.35, beta=0.008)
        self.filtro_pitch = OneEuroFilter(min_cutoff=0.35, beta=0.008)

    def resetear_filtros(self):
        self.filtro_yaw.reset()
        self.filtro_pitch.reset()
        self._rvec = None
        self._tvec = None

    def _calcular_angulos_cabeza(self, frame, landmarks):
        """Estima (yaw_deg, pitch_deg) usando la pose del frame anterior."""
        h, w, _ = frame.shape
        lm = landmarks.landmark

        puntos_2d = np.array(
            [(lm[idx].x * w, lm[idx].y * h) for idx in self._indices_landmarks],
            dtype=np.float64,
        )

        focal_length = float(w)
        cam_matrix = np.array([
            [focal_length, 0.0, w / 2.0],
            [0.0, focal_length, h / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        if self._rvec is not None and self._tvec is not None:
            ok, rvec, tvec = cv2.solvePnP(
                self._puntos_modelo_3d,
                puntos_2d,
                cam_matrix,
                dist_coeffs,
                rvec=self._rvec.copy(),
                tvec=self._tvec.copy(),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        else:
            ok, rvec, tvec = cv2.solvePnP(
                self._puntos_modelo_3d,
                puntos_2d,
                cam_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

        if not ok:
            self._rvec = None
            self._tvec = None
            return None

        self._rvec = rvec
        self._tvec = tvec

        rmat, _ = cv2.Rodrigues(rvec)
        v_frontal = rmat @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

        yaw_deg = math.degrees(math.asin(np.clip(v_frontal[0], -1.0, 1.0)))
        pitch_deg = math.degrees(math.asin(np.clip(v_frontal[1], -1.0, 1.0)))
        return yaw_deg, pitch_deg

    def _mapear_con_zona_muerta(self, delta_deg, max_deg):
        """Ancla el cursor en el centro ante micro-movimientos y suaviza la salida hacia los bordes."""
        if abs(delta_deg) <= self.zona_muerta:
            return 0.0

        signo = 1.0 if delta_deg > 0.0 else -1.0
        recorrido = (abs(delta_deg) - self.zona_muerta) / max(max_deg - self.zona_muerta, 1.0)
        return signo * min(1.0, recorrido)

    def acumular_calibracion(self, frame, frame_rgb=None):
        """Recoge muestras de la postura neutra de cabeza durante la calibración."""
        if frame_rgb is None:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        if results and results.multi_face_landmarks:
            angulos = self._calcular_angulos_cabeza(frame, results.multi_face_landmarks[0])
            if angulos is not None:
                self._muestras_calibracion.append(angulos)

    def finalizar_calibracion(self):
        """Fija los ángulos neutros usando la mediana de las muestras."""
        if len(self._muestras_calibracion) >= 5:
            arr = np.array(self._muestras_calibracion, dtype=np.float32)
            self.yaw_neutro = float(np.median(arr[:, 0]))
            self.pitch_neutro = float(np.median(arr[:, 1]))
            print(f"[CABEZA CALIBRADA] Neutro: yaw={self.yaw_neutro:.1f}°, pitch={self.pitch_neutro:.1f}°")
        self._muestras_calibracion.clear()
        self.resetear_filtros()

    def recentrar_ahora(self, frame, frame_rgb=None) -> bool:
        """Recentra la postura neutra al instante (tecla 'g'). Devuelve False si no ve el rostro."""
        self._rvec = None
        self._tvec = None
        if frame_rgb is None:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)
        if results and results.multi_face_landmarks:
            angulos = self._calcular_angulos_cabeza(frame, results.multi_face_landmarks[0])
            if angulos is not None:
                self.yaw_neutro, self.pitch_neutro = angulos
                self.resetear_filtros()
                print(f"[CABEZA RECALIBRADA] yaw={self.yaw_neutro:.1f}°, pitch={self.pitch_neutro:.1f}°")
                return True
        return False

    def procesar(self, frame, frame_rgb=None):
        """Devuelve el punto (hx, hy) estabilizado en pantalla, o None si pierde el rostro."""
        h, w, _ = frame.shape
        if frame_rgb is None:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)

        if not results or not results.multi_face_landmarks:
            self._rvec = None
            self._tvec = None
            return None

        angulos = self._calcular_angulos_cabeza(frame, results.multi_face_landmarks[0])
        if angulos is None:
            return None

        t_ahora = time.time()
        yaw_suave = self.filtro_yaw(angulos[0], t_ahora)
        pitch_suave = self.filtro_pitch(angulos[1], t_ahora)

        desplaz_x = self._mapear_con_zona_muerta(yaw_suave - self.yaw_neutro, self.max_yaw)
        desplaz_y = self._mapear_con_zona_muerta(pitch_suave - self.pitch_neutro, self.max_pitch)

        norm_x = max(0.0, min(1.0, 0.5 + 0.5 * desplaz_x))
        norm_y = max(0.0, min(1.0, 0.5 + 0.5 * desplaz_y))

        return (int(norm_x * w), int(norm_y * h))