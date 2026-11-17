import cv2
import mediapipe as mp
import math

class HandTracker:
    def __init__(self, max_hands=2, detection_con=0.7, track_con=0.5):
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
        """Dibuja el esqueleto de las manos sobre el frame devuelto."""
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
        """
        Retorna 'Right' o 'Left' según la clasificación de MediaPipe para el índice de mano dado.
        """
        if self.results and self.results.multi_handedness:
            if index < len(self.results.multi_handedness):
                return self.results.multi_handedness[index].classification[0].label
        return None
    
    def detectar_pellizco(self, frame, hand_landmarks, umbral_pixeles=30):
        """
        Calcula la distancia entre el pulgar (4) y el índice (8).
        Retorna True si hay pellizco y las coordenadas medias entre los dedos.
        """
        x1, y1 = self.obtener_coordenadas_punto(frame, hand_landmarks, 4)
        x2, y2 = self.obtener_coordenadas_punto(frame, hand_landmarks, 8)
        
        distancia = math.hypot(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        
        es_pellizco = distancia < umbral_pixeles
        return es_pellizco, (cx, cy)

    # --- Añadir dentro de la clase HandTracker en vision/hand_tracker.py ---

    def es_palma_abierta(self, hand_landmarks):
        """
        Verifica si los 4 dedos principales (índice, medio, anular, meñique) están extendidos.
        """
        puntas = [8, 12, 16, 20]
        articulaciones = [6, 10, 14, 18]
        
        dedos_extendidos = 0
        for tip, pip in zip(puntas, articulaciones):
            # En coordenadas Y normalizadas de MediaPipe, menor valor significa más arriba en pantalla
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
                dedos_extendidos += 1
                
        return dedos_extendidos >= 4

# --- BLOQUE DE PRUEBA RÁPIDA ---
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    tracker = HandTracker()

    print("Presiona 'q' para salir de la prueba.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Espejar la imagen para que el movimiento sea intuitivo
        frame = cv2.flip(frame, 1)
        
        tracker.procesar_frame(frame)
        
        if tracker.results and tracker.results.multi_hand_landmarks:
            for hand_lms in tracker.results.multi_hand_landmarks:
                tracker.dibujar_puntos(frame)
                
                # Probar detección de pellizco en vivo
                pellizco, centro = tracker.detectar_pellizco(frame, hand_lms)
                if pellizco:
                    cv2.circle(frame, centro, 10, (0, 255, 0), cv2.FILLED)

        cv2.imshow("Prueba HandTracker", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()