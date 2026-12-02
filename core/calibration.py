import cv2


class CalibrationManager:
    def __init__(self, frames_confirmacion=45):
        self.frames_confirmacion = frames_confirmacion
        self.contador_frames = 0
        self.mano_detectada_temporal = None

    def procesar(self, frame, tracker, estado, head_tracker=None, frame_rgb=None):
        """
        Muestra la interfaz de calibración, detecta la mano dominante
        y calibra el centro neutro de la mirada simultáneamente.
        """
        h, w, _ = frame.shape

        if head_tracker is not None:
            head_tracker.acumular_calibracion(frame, frame_rgb=frame_rgb)

        # Oscurecer fondo en una sola pasada sin duplicar el frame en memoria
        cv2.convertScaleAbs(frame, dst=frame, alpha=0.25, beta=15)

        # Recuadro central para instrucciones
        box_w, box_h = 580, 260
        x1, y1 = (w - box_w) // 2, (h - box_h) // 2
        cv2.rectangle(frame, (x1, y1), (x1 + box_w, y1 + box_h), (50, 50, 50), -1)
        cv2.rectangle(frame, (x1, y1), (x1 + box_w, y1 + box_h), (0, 255, 255), 2)

        cv2.putText(frame, "CALIBRACION INICIAL", (x1 + 165, y1 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.putText(frame, "Mira al centro y levanta SOLO tu mano dominante", (x1 + 45, y1 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)

        if tracker.results and tracker.results.multi_hand_landmarks:
            if len(tracker.results.multi_hand_landmarks) == 1:
                if tracker.obtener_confianza_mano(0) < 0.82:
                    self.contador_frames = max(0, self.contador_frames - 1)
                    cv2.putText(frame, "Muestra la palma abierta hacia la camara...", (x1 + 75, y1 + 145),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
                    return frame

                etiqueta = tracker.obtener_etiqueta_mano(0)
                mano_real = "Izquierda" if etiqueta == "Left" else "Derecha"

                if self.mano_detectada_temporal == mano_real:
                    self.contador_frames += 1
                else:
                    self.mano_detectada_temporal = mano_real
                    self.contador_frames = 0

                progreso = int((self.contador_frames / self.frames_confirmacion) * (box_w - 60))
                cv2.rectangle(frame, (x1 + 30, y1 + 185), (x1 + 30 + progreso, y1 + 205), (0, 255, 0), -1)
                cv2.rectangle(frame, (x1 + 30, y1 + 185), (x1 + box_w - 30, y1 + 205), (255, 255, 255), 2)

                cv2.putText(frame, f"Mano detectada: {mano_real} ({int((self.contador_frames/self.frames_confirmacion)*100)}%)",
                            (x1 + 30, y1 + 145), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                if self.contador_frames >= self.frames_confirmacion:
                    estado.mano_dominante = 'Right' if mano_real == "Derecha" else 'Left'
                    if head_tracker is not None:
                        head_tracker.finalizar_calibracion()
                    estado.activar_modo_dibujo()
                    print(f"[CALIBRACION EXITOSA] Mano dominante fijada en: {estado.mano_dominante}")
            else:
                self.contador_frames = 0
                cv2.putText(frame, "Por favor, muestra SOLO UNA mano en pantalla", (x1 + 60, y1 + 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        else:
            self.contador_frames = 0
            cv2.putText(frame, "Buscando mano...", (x1 + 195, y1 + 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return frame