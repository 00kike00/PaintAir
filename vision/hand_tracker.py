import time
import math
from collections import deque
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
    def __init__(self, max_hands=2, detection_con=0.70, track_con=0.25):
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

        # Filtros independientes por mano ('Left' / 'Right') calibrados a coordenadas en píxeles
        self.filtros_cursor = {
            "Left": (OneEuroFilter(min_cutoff=1.0, beta=0.0015), OneEuroFilter(min_cutoff=1.0, beta=0.0015)),
            "Right": (OneEuroFilter(min_cutoff=1.0, beta=0.0015), OneEuroFilter(min_cutoff=1.0, beta=0.0015)),
        }
        # Estado previo de pellizco por mano para aplicar histéresis
        self.estado_pellizco = {"Left": False, "Right": False}

        # Buffer temporal y estado para detectar el gesto de barrido (deshacer)
        self.historial_swipe = deque(maxlen=15)
        self.frames_swipe_invalidos = 0
        self.ultimo_tiempo_pellizco = 0.0

        # Memoria espacial para evitar parpadeos de etiqueta ('Left' / 'Right')
        self.ultima_pos_mano = {"Left": None, "Right": None}
        self.ultimo_tiempo_mano = {"Left": 0.0, "Right": 0.0}
        self.etiquetas_frame = []

    def resetear_filtros(self, etiqueta_mano=None):
        if etiqueta_mano in self.filtros_cursor:
            self.filtros_cursor[etiqueta_mano][0].reset()
            self.filtros_cursor[etiqueta_mano][1].reset()
            self.estado_pellizco[etiqueta_mano] = False
            self.ultima_pos_mano[etiqueta_mano] = None
            self.ultimo_tiempo_mano[etiqueta_mano] = 0.0
        else:
            for k in self.filtros_cursor:
                self.filtros_cursor[k][0].reset()
                self.filtros_cursor[k][1].reset()
                self.estado_pellizco[k] = False
            self.ultima_pos_mano = {"Left": None, "Right": None}
            self.ultimo_tiempo_mano = {"Left": 0.0, "Right": 0.0}

    def procesar_frame(self, frame, frame_rgb=None):
        """Procesa la detección de manos reutilizando `frame_rgb` si ya fue convertido."""
        if frame_rgb is None:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(frame_rgb)
        self._resolver_etiquetas_estables()
        return self.results

    def _resolver_etiquetas_estables(self):
        """
        Mantiene la identidad ('Right' / 'Left') de una mano rastreada de forma continua,
        impidiendo que cambie de etiqueta mientras tenga un pellizco activo.
        """
        self.etiquetas_frame = []
        if not self.results or not self.results.multi_hand_landmarks or not self.results.multi_handedness:
            return

        ahora = time.time()
        usadas = set()

        for idx, hand_lms in enumerate(self.results.multi_hand_landmarks):
            if idx >= len(self.results.multi_handedness):
                self.etiquetas_frame.append(None)
                continue

            clasif = self.results.multi_handedness[idx].classification[0]
            etiqueta_raw = clasif.label
            score = clasif.score

            wx = hand_lms.landmark[0].x
            wy = hand_lms.landmark[0].y

            mejor_match = None
            mejor_dist = 0.30

            for candidata in ("Right", "Left"):
                if candidata in usadas:
                    continue
                pos_prev = self.ultima_pos_mano[candidata]
                if pos_prev is not None and (ahora - self.ultimo_tiempo_mano[candidata]) < 0.50:
                    dist = math.hypot(wx - pos_prev[0], wy - pos_prev[1])
                    if dist < mejor_dist:
                        mejor_dist = dist
                        mejor_match = candidata

            pellizco_previo = self.estado_pellizco.get(mejor_match, False) if mejor_match else False

            if mejor_match is not None and (pellizco_previo or mejor_match == etiqueta_raw or score < 0.80):
                etiqueta_final = mejor_match
            else:
                etiqueta_final = etiqueta_raw

            usadas.add(etiqueta_final)
            self.ultima_pos_mano[etiqueta_final] = (wx, wy)
            self.ultimo_tiempo_mano[etiqueta_final] = ahora
            self.etiquetas_frame.append(etiqueta_final)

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

    def obtener_confianza_mano(self, index):
        """Retorna la confianza [0.0, 1.0] de la clasificación de mano de MediaPipe."""
        if self.results and self.results.multi_handedness:
            if index < len(self.results.multi_handedness):
                return float(self.results.multi_handedness[index].classification[0].score)
        return 0.0

    def obtener_etiqueta_mano(self, index):
        """Retorna 'Right' o 'Left' estabilizada temporal y espacialmente."""
        if 0 <= index < len(self.etiquetas_frame):
            return self.etiquetas_frame[index]
        return None

    def detectar_pellizco(self, frame, hand_landmarks, etiqueta_mano="Right", umbral_activar=0.28, umbral_soltar=0.46):
        """
        Detecta pellizco en espacio 3D (x, y, z) normalizado respecto al tamaño
        real de la palma, evitando cortes al inclinar la mano hacia delante o atrás.
        """
        h, w, _ = frame.shape
        lm = hand_landmarks.landmark

        p4 = (lm[4].x * w, lm[4].y * h, lm[4].z * w)
        p8 = (lm[8].x * w, lm[8].y * h, lm[8].z * w)
        p0 = (lm[0].x * w, lm[0].y * h, lm[0].z * w)
        p5 = (lm[5].x * w, lm[5].y * h, lm[5].z * w)
        p9 = (lm[9].x * w, lm[9].y * h, lm[9].z * w)
        p17 = (lm[17].x * w, lm[17].y * h, lm[17].z * w)

        distancia_dedos = math.dist(p8, p4)
        largo_palma = math.dist(p9, p0)
        ancho_palma = math.dist(p17, p5) * 1.35
        escala_palma = max(largo_palma, ancho_palma, 1.0)
        ratio = distancia_dedos / escala_palma

        estaba_activo = self.estado_pellizco.get(etiqueta_mano, False)
        umbral_actual = umbral_soltar if estaba_activo else umbral_activar
        es_pellizco = ratio < umbral_actual
        self.estado_pellizco[etiqueta_mano] = es_pellizco

        cx_raw = (p4[0] + p8[0]) / 2.0
        cy_raw = (p4[1] + p8[1]) / 2.0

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
        """Verifica palma abierta rechazando cualquier postura de pellizco."""
        lm = hand_landmarks.landmark
        escala = max(math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y), 1e-4)

        dist_pinza = math.hypot(lm[8].x - lm[4].x, lm[8].y - lm[4].y)
        if dist_pinza < 0.50 * escala:
            return False

        puntas = [8, 12, 16, 20]
        articulaciones = [6, 10, 14, 18]

        dedos_extendidos = 0
        for tip, pip in zip(puntas, articulaciones):
            if lm[tip].y < lm[pip].y:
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

    def detectar_pulgar_abajo(self, frame, hand_landmarks, etiqueta_mano, mano_objetivo):
        """Detecta pulgar hacia abajo para `mano_objetivo` ('Right' o 'Left')."""
        if etiqueta_mano != mano_objetivo:
            return False

        x0, y0 = self.obtener_coordenadas_punto(frame, hand_landmarks, 0)
        x9, y9 = self.obtener_coordenadas_punto(frame, hand_landmarks, 9)
        escala = max(math.hypot(x9 - x0, y9 - y0), 1.0)

        x2, y2 = self.obtener_coordenadas_punto(frame, hand_landmarks, 2)
        _, y3 = self.obtener_coordenadas_punto(frame, hand_landmarks, 3)
        x4, y4 = self.obtener_coordenadas_punto(frame, hand_landmarks, 4)
        _, y17 = self.obtener_coordenadas_punto(frame, hand_landmarks, 17)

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

        pares_dedos = [(8, 6), (12, 10), (16, 14), (20, 18)]
        dedos_recogidos = 0
        for tip_id, pip_id in pares_dedos:
            xt, yt = self.obtener_coordenadas_punto(frame, hand_landmarks, tip_id)
            xp, yp = self.obtener_coordenadas_punto(frame, hand_landmarks, pip_id)

            if math.hypot(xt - x0, yt - y0) < math.hypot(xp - x0, yp - y0) + (0.12 * escala):
                dedos_recogidos += 1

        return dedos_recogidos >= 3

    def resetear_swipe(self):
        """Limpia el buffer de trayectoria sin borrar el cooldown post-pellizco."""
        self.historial_swipe.clear()
        self.frames_swipe_invalidos = 0

    def _mano_abierta_rotacion_invariante(self, frame, hand_landmarks, escala_palma):
        """Comprueba que la mano esté abierta/extendida tolerando inclinación y desenfoque."""
        x0, y0 = self.obtener_coordenadas_punto(frame, hand_landmarks, 0)
        x4, y4 = self.obtener_coordenadas_punto(frame, hand_landmarks, 4)
        x8, y8 = self.obtener_coordenadas_punto(frame, hand_landmarks, 8)

        if math.hypot(x8 - x4, y8 - y4) < 0.40 * escala_palma:
            return False

        pares_dedos = [(8, 6), (12, 10), (16, 14), (20, 18)]
        dedos_extendidos = 0
        for tip_id, pip_id in pares_dedos:
            xt, yt = self.obtener_coordenadas_punto(frame, hand_landmarks, tip_id)
            xp, yp = self.obtener_coordenadas_punto(frame, hand_landmarks, pip_id)
            if math.hypot(xt - x0, yt - y0) > math.hypot(xp - x0, yp - y0) * 1.08:
                dedos_extendidos += 1

        return dedos_extendidos >= 2

    def detectar_swipe_deshacer(self, frame, hand_landmarks, mano_dominante, pellizco_activo):
        """Detecta un barrido horizontal con la mano dominante abierta hacia el lado contrario."""
        ahora = time.time()

        if pellizco_activo or mano_dominante not in ("Right", "Left"):
            if pellizco_activo:
                self.ultimo_tiempo_pellizco = ahora
            self.resetear_swipe()
            return False

        # Cooldown breve tras soltar un trazo para evitar deshacer accidentalmente al abrir la mano
        if (ahora - self.ultimo_tiempo_pellizco) < 0.35:
            self.resetear_swipe()
            return False

        # Descartar trayectoria si hubo una pausa larga sin tracking
        if self.historial_swipe and (ahora - self.historial_swipe[-1][0]) > 0.35:
            self.resetear_swipe()

        x0, y0 = self.obtener_coordenadas_punto(frame, hand_landmarks, 0)
        cx, cy = self.obtener_coordenadas_punto(frame, hand_landmarks, 9)
        escala = max(math.hypot(cx - x0, cy - y0), 1.0)

        if not self._mano_abierta_rotacion_invariante(frame, hand_landmarks, escala):
            self.frames_swipe_invalidos += 1
            if self.frames_swipe_invalidos > 4:
                self.resetear_swipe()
            return False

        self.frames_swipe_invalidos = 0
        self.historial_swipe.append((ahora, cx, cy, escala))

        # Ventana de 0.45 s para capturar el barrido completo de antebrazo/muñeca
        while self.historial_swipe and (ahora - self.historial_swipe[0][0]) > 0.45:
            self.historial_swipe.popleft()

        if len(self.historial_swipe) < 3:
            return False

        t_ini, x_ini, y_ini, esc_ini = self.historial_swipe[0]
        dt_total = ahora - t_ini
        if dt_total < 0.05:
            return False

        dx = cx - x_ini
        dy = cy - y_ini
        escala_media = 0.5 * (esc_ini + escala)

        # Amplitud mínima horizontal (0.90x palma) y predominio horizontal frente a vertical
        if abs(dx) < 1.40 * escala_media:
            return False

        if abs(dx) < abs(dy) * 1.80:
            return False

        longitud_camino = 0.0
        vel_pico_norm = 0.0
        puntos = list(self.historial_swipe)
        for i in range(1, len(puntos)):
            t1, px1, py1, _ = puntos[i - 1]
            t2, px2, py2, _ = puntos[i]
            step_dx = px2 - px1
            step_dy = py2 - py1
            longitud_camino += math.hypot(step_dx, step_dy)

            dt_step = max(t2 - t1, 1e-3)
            vel_h = abs(step_dx) / (dt_step * escala_media)
            if vel_h > vel_pico_norm:
                vel_pico_norm = vel_h

        rectitud = abs(dx) / max(longitud_camino, 1.0)
        if rectitud < 0.90 or vel_pico_norm < 4.2:
            return False

        swipe_valido = (
            (mano_dominante == "Right" and dx < 0)
            or (mano_dominante == "Left" and dx > 0)
        )

        if swipe_valido:
            self.resetear_swipe()
            return True

        return False