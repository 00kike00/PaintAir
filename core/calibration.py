import cv2
from core.app_state import AppMode

class CalibrationManager:
    def __init__(self, frames_confirmacion=45):
        self.frames_confirmacion = frames_confirmacion
        self.contador_frames = 0
        self.mano_detectada_temporal = None

    def procesar(self, frame, tracker, estado):
        """
        Muestra la interfaz de calibración y detecta la mano dominante.
        Transiciona el estado a AppMode.DRAWING cuando se confirma la mano.
        """
        h, w, _ = frame.shape

        # Overlay semi-transparente oscuro
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Recuadro central para instrucciones
        box_w, box_h = 550, 250
        x1, y1 = (w - box_w) // 2, (h - box_h) // 2
        cv2.rectangle(frame, (x1, y1), (x1 + box_w, y1 + box_h), (50, 50, 50), -1)
        cv2.rectangle(frame, (x1, y1), (x1 + box_w, y1 + box_h), (0, 255, 255), 2)

        # Texto de instrucciones
        cv2.putText(frame, "CALIBRACION DE MANO DOMINANTE", (x1 + 40, y1 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "Levanta SOLO tu mano dominante frente a la camara", (x1 + 30, y1 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Si hay detección de manos
        if tracker.results and tracker.results.multi_hand_landmarks:
            # Pedimos que levante solo 1 mano para calibrar
            if len(tracker.results.multi_hand_landmarks) == 1:
                etiqueta = tracker.obtener_etiqueta_mano(0)

                mano_real = "Izquierda" if etiqueta == "Left" else "Derecha"

                if self.mano_detectada_temporal == mano_real:
                    self.contador_frames += 1
                else:
                    self.mano_detectada_temporal = mano_real
                    self.contador_frames = 0

                # Barra de progreso visual
                progreso = int((self.contador_frames / self.frames_confirmacion) * (box_w - 60))
                cv2.rectangle(frame, (x1 + 30, y1 + 180), (x1 + 30 + progreso, y1 + 200), (0, 255, 0), -1)
                cv2.rectangle(frame, (x1 + 30, y1 + 180), (x1 + box_w - 30, y1 + 200), (255, 255, 255), 2)

                cv2.putText(frame, f"Mano detectada: {mano_real} ({int((self.contador_frames/self.frames_confirmacion)*100)}%)",
                            (x1 + 30, y1 + 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Confirmación completada
                if self.contador_frames >= self.frames_confirmacion:
                    estado.mano_dominante = 'Right' if mano_real == "Derecha" else 'Left'
                    estado.activar_modo_dibujo()
                    print(f"[CALIBRACION EXITOSA] Mano dominante fijada en: {estado.mano_dominante}")
            else:
                self.contador_frames = 0
                cv2.putText(frame, "Por favor, muestra SOLO UNA mano en pantalla", (x1 + 60, y1 + 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        else:
            self.contador_frames = 0
            cv2.putText(frame, "Buscando mano...", (x1 + 190, y1 + 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return frame