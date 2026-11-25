import time
import math
import cv2
import mediapipe as mp
import numpy as np


class OneEuroFilter:
    """Filtro adaptativo: elimina vibración en movimientos lentos sin añadir lag en trazos rápidos."""
    def __init__(self, min_cutoff=1.2, beta=0.04, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t=None):
        if t is None:
            t = time.time()
        if self.t_prev is None or self.x_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x

        dt = max(t - self.t_prev, 1e-5)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class HandTracker:
    def __init__(self, max_hands=2, detection_con=0.6, track_con=0.4):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=1,
            min_detection_confidence=detection_con,
            min_tracking_confidence=track_con
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None

        # Filtros independientes por mano ('Left' / 'Right') para estabilizar el cursor
        self.filtros_cursor = {
            "Left": (OneEuroFilter(min_cutoff=1.2, beta=0.04), OneEuroFilter(min_cutoff=1.2, beta=0.04)),
            "Right": (OneEuroFilter(min_cutoff=1.2, beta=0.04), OneEuroFilter(min_cutoff=1.2, beta=0.04)),
        }
        # Estado previo de pellizco por mano para aplicar histéresis
        self.estado_pellizco = {"Left": False, "Right": False}

    def resetear_filtros(self, etiqueta_mano=None):
        if etiqueta_mano in self.filtros_cursor:
            self.filtros_cursor[etiqueta_mano][0].reset()
            self.filtros_cursor[etiqueta_mano][1].reset()
            self.estado_pellizco[etiqueta_mano] = False
        else:
            for k in self.filtros_cursor:
                self.filtros_cursor[k][0].reset()
                self.filtros_cursor[k][1].reset()
                self.estado_pellizco[k] = False

    def procesar_frame(self, frame):
        """Convierte la imagen a RGB y procesa la detección de manos."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(frame_rgb)
        return self.results

    def dibujar_puntos(self, frame):
        """Dibuja el esqueleto de las manos sobre el frame."""
        if self.results and self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )
        return frame

    def obtener_coordenadas_punto(self, frame, hand_landmarks, id_punto):
        """Obtiene las coordenadas (X, Y) en píxeles de un landmark concreto."""
        h, w, _ = frame.shape
        lm = hand_landmarks.landmark[id_punto]
        return int(lm.x * w), int(lm.y * h)

    def obtener_etiqueta_mano(self, index):
        """Retorna 'Right' o 'Left' según la clasificación de MediaPipe."""
        if self.results and self.results.multi_handedness:
            if index < len(self.results.multi_handedness):
                return self.results.multi_handedness[index].classification[0].label
        return None

    def detectar_pellizco(self, frame, hand_landmarks, etiqueta_mano="Right", umbral_activar=0.25, umbral_soltar=0.34):
        """
        Detecta pellizco de forma INDEPENDIENTE A LA DISTANCIA normalizando la separación
        pulgar-índice (4-8) respecto al tamaño de la palma (muñeca 0 a nudillo medio 9).
        Aplica histéresis y suavizado One-Euro al punto resultante.
        """
        x4, y4 = self.obtener_coordenadas_punto(frame, hand_landmarks, 4)
        x8, y8 = self.obtener_coordenadas_punto(frame, hand_landmarks, 8)
        x0, y0 = self.obtener_coordenadas_punto(frame, hand_landmarks, 0)
        x9, y9 = self.obtener_coordenadas_punto(frame, hand_landmarks, 9)

        distancia_dedos = math.hypot(x8 - x4, y8 - y4)
        escala_palma = max(math.hypot(x9 - x0, y9 - y0), 1.0)
        ratio = distancia_dedos / escala_palma

        # Histéresis: umbral más estricto para iniciar que para mantener
        estaba_activo = self.estado_pellizco.get(etiqueta_mano, False)
        umbral_actual = umbral_soltar if estaba_activo else umbral_activar
        es_pellizco = ratio < umbral_actual
        self.estado_pellizco[etiqueta_mano] = es_pellizco

        cx_raw = (x4 + x8) / 2.0
        cy_raw = (y4 + y8) / 2.0

        # Aplicar filtro One-Euro para eliminar temblor a larga distancia
        if etiqueta_mano in self.filtros_cursor:
            fx, fy = self.filtros_cursor[etiqueta_mano]
            t_ahora = time.time()
            cx = int(fx(cx_raw, t_ahora))
            cy = int(fy(cy_raw, t_ahora))
        else:
            cx, cy = int(cx_raw), int(cy_raw)

        return es_pellizco, (cx, cy)

    def calcular_normal_palma(self, hand_landmarks):
        """Calcula el vector normal unitario de la palma mediante producto vectorial."""
        p0 = hand_landmarks.landmark[0]
        p5 = hand_landmarks.landmark[5]
        p17 = hand_landmarks.landmark[17]

        v1 = np.array([p5.x - p0.x, p5.y - p0.y, p5.z - p0.z], dtype=np.float32)
        v2 = np.array([p17.x - p0.x, p17.y - p0.y, p17.z - p0.z], dtype=np.float32)

        normal = np.cross(v1, v2)
        norma = np.linalg.norm(normal)
        if norma < 1e-6:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

        return normal / norma

    def es_palma_abierta(self, hand_landmarks, etiqueta_mano, umbral_normal=0.60):
        """Verifica dedos extendidos y normal de palma apuntando hacia la cámara."""
        puntas = [8, 12, 16, 20]
        articulaciones = [6, 10, 14, 18]

        dedos_extendidos = 0
        for tip, pip in zip(puntas, articulaciones):
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                dedos_extendidos += 1

        if dedos_extendidos < 4:
            return False

        normal = self.calcular_normal_palma(hand_landmarks)
        nz = float(normal[2])

        if etiqueta_mano == "Right":
            return nz > umbral_normal
        elif etiqueta_mano == "Left":
            return nz < -umbral_normal

        return abs(nz) > umbral_normal

    def detectar_pulgar_abajo_derecha(self, frame, hand_landmarks, etiqueta_mano):
        """
        Detecta pulgar abajo exclusivamente con la mano derecha
        """
        if etiqueta_mano != "Right":
            return False

        x0, y0 = self.obtener_coordenadas_punto(frame, hand_landmarks, 0)    # Muñeca
        x9, y9 = self.obtener_coordenadas_punto(frame, hand_landmarks, 9)    # Nudillo medio
        escala = max(math.hypot(x9 - x0, y9 - y0), 1.0)

        x2, y2 = self.obtener_coordenadas_punto(frame, hand_landmarks, 2)    # Base pulgar
        x3, y3 = self.obtener_coordenadas_punto(frame, hand_landmarks, 3)    # Articulación pulgar
        x4, y4 = self.obtener_coordenadas_punto(frame, hand_landmarks, 4)    # Punta pulgar
        _, y17 = self.obtener_coordenadas_punto(frame, hand_landmarks, 17)   # Nudillo meñique

        # 1. El vector del pulgar (base -> punta) debe apuntar claramente hacia abajo
        dx_pulgar = x4 - x2
        dy_pulgar = y4 - y2
        pulgar_abajo = (
            dy_pulgar > 0.35 * escala
            and dy_pulgar > abs(dx_pulgar) * 1.1
            and y4 > y3
            and y4 > y17
        )
        if not pulgar_abajo:
            return False

        # 2. Al menos 3 de los 4 dedos principales deben estar plegados hacia la muñeca
        pares_dedos = [(8, 6), (12, 10), (16, 14), (20, 18)]
        dedos_recogidos = 0
        for tip_id, pip_id in pares_dedos:
            xt, yt = self.obtener_coordenadas_punto(frame, hand_landmarks, tip_id)
            xp, yp = self.obtener_coordenadas_punto(frame, hand_landmarks, pip_id)

            dist_punta = math.hypot(xt - x0, yt - y0)
            dist_media = math.hypot(xp - x0, yp - y0)
            if dist_punta < dist_media + (0.12 * escala):
                dedos_recogidos += 1

        return dedos_recogidos >= 3