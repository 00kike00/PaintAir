import cv2
import mediapipe as mp
import math
import numpy as np


class HandTracker:
    def __init__(self, max_hands=2, detection_con=0.8, track_con=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_con,
            min_tracking_confidence=track_con
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None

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

    def detectar_pellizco(self, frame, hand_landmarks, umbral_pixeles=30):
        """Calcula la distancia entre el pulgar (4) y el índice (8)."""
        x1, y1 = self.obtener_coordenadas_punto(frame, hand_landmarks, 4)
        x2, y2 = self.obtener_coordenadas_punto(frame, hand_landmarks, 8)

        distancia = math.hypot(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        es_pellizco = distancia < umbral_pixeles
        return es_pellizco, (cx, cy)

    def calcular_normal_palma(self, hand_landmarks):
        """
        Calcula el vector normal unitario de la palma mediante el producto vectorial:
        v1 = base_indice (5) - muneca (0)
        v2 = base_menique (17) - muneca (0)
        normal = v1 x v2
        """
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

    def es_palma_abierta(self, hand_landmarks, etiqueta_mano, umbral_normal=0.90):
        """
        Verifica que:
        1. Los 4 dedos principales estén extendidos.
        2. La normal de la palma (producto vectorial) apunte hacia la cámara
           superando `umbral_normal` (evita aperturas accidentales de lado o de dorso).
        """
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

        # En imagen espejada:
        # - Palma derecha mirando a cámara => nz > +umbral_normal
        # - Palma izquierda mirando a cámara => nz < -umbral_normal
        if etiqueta_mano == "Right":
            return nz > umbral_normal
        elif etiqueta_mano == "Left":
            return nz < -umbral_normal

        return abs(nz) > umbral_normal