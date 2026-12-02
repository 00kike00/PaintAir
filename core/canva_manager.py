import os
from collections import deque
import numpy as np
import cv2
from core.shape_recognizer import ShapeRecognizer


class Canvas:
    def __init__(self, width: int, height: int, color_inicial: tuple = (1, 1, 1), grosor: int = 12, max_historial: int = 20):
        self.width = width
        self.height = height

        # Matriz BGR premultiplicada y canal alfa independiente (0..255) para antialiasing sin halos
        self.matriz_lienzo = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.alfa_lienzo = np.zeros((self.height, self.width), dtype=np.uint8)

        # Pila de historial de instantáneas (color, alfa) para Deshacer
        self.historial = deque(maxlen=max_historial)

        # Coordenadas previas para trazo continuo (None evita cortar trazos que pasen por (0, 0))
        self.xp = None
        self.yp = None

        # Propiedades unificadas de color y grosor
        self.color = color_inicial
        self.grosor = grosor

        # Estado de selección y arrastre
        self.area_coords = None
        self.recorte_seleccion = None
        self.recorte_alfa = None
        self.arrastrando = False
        self.offset_arrastre = (0, 0)

    def guardar_estado(self):
        """Guarda una copia del lienzo y su canal alfa en el historial antes de modificarlo."""
        if len(self.historial) > 0:
            prev_color, prev_alfa = self.historial[-1]
            if np.array_equal(prev_alfa, self.alfa_lienzo) and np.array_equal(prev_color, self.matriz_lienzo):
                return
        self.historial.append((self.matriz_lienzo.copy(), self.alfa_lienzo.copy()))

    def deshacer(self) -> bool:
        """Restaura el estado anterior del lienzo desde el historial."""
        if not self.historial:
            return False

        self.area_coords = None
        self.recorte_seleccion = None
        self.recorte_alfa = None
        self.arrastrando = False
        self.reset_posicion()

        self.matriz_lienzo, self.alfa_lienzo = self.historial.pop()
        return True

    def reemplazar_ultimo_trazo_con_primitiva(self, primitiva):
        """
        Sustituye el trazo a mano alzada recién terminado por la primitiva limpia,
        conservando el trazo libre en el historial por si se desea deshacer el ajuste.
        """
        if primitiva is None or not self.historial:
            return

        estado_mano_alzada = (self.matriz_lienzo.copy(), self.alfa_lienzo.copy())
        prev_color, prev_alfa = self.historial[-1]
        self.matriz_lienzo = prev_color.copy()
        self.alfa_lienzo = prev_alfa.copy()
        self.historial.append(estado_mano_alzada)

        ShapeRecognizer.dibujar_primitiva(self.matriz_lienzo, primitiva, self.color, self.grosor)
        ShapeRecognizer.dibujar_primitiva(self.alfa_lienzo, primitiva, 255, self.grosor)

    def reset_posicion(self):
        """Resetea las coordenadas previas al soltar el pellizco."""
        self.xp = None
        self.yp = None

    def dibujar(self, x, y):
        """Dibuja una línea suavizada desde el punto anterior hasta (x, y)."""
        if self.xp is None or self.yp is None:
            self.xp, self.yp = x, y

        cv2.line(self.matriz_lienzo, (self.xp, self.yp), (x, y), self.color, self.grosor, lineType=cv2.LINE_AA)
        cv2.line(self.alfa_lienzo, (self.xp, self.yp), (x, y), 255, self.grosor, lineType=cv2.LINE_AA)
        self.xp, self.yp = x, y

    def borrar(self, x, y):
        """Borra trazos y máscara alfa usando el mismo grosor unificado que el pincel."""
        if self.xp is None or self.yp is None:
            self.xp, self.yp = x, y

        cv2.line(self.matriz_lienzo, (self.xp, self.yp), (x, y), (0, 0, 0), self.grosor, lineType=cv2.LINE_AA)
        cv2.line(self.alfa_lienzo, (self.xp, self.yp), (x, y), 0, self.grosor, lineType=cv2.LINE_AA)
        self.xp, self.yp = x, y

    def limpiar_todo(self) -> bool:
        """Guarda el estado actual y resetea todo el lienzo. Devuelve False si ya estaba vacío."""
        if not np.any(self.alfa_lienzo) and self.area_coords is None:
            return False
        if np.any(self.alfa_lienzo):
            self.guardar_estado()
        self.matriz_lienzo.fill(0)
        self.alfa_lienzo.fill(0)
        self.reset_posicion()
        self.deseleccionar()
        return True

    def exportar_png(self, ruta_archivo: str, fondo_blanco: bool = False) -> bool:
        """
        Exporta el lienzo actual a PNG con canal alfa transparente (BGRA),
        despremultiplicando el color para conservar el antialiasing sin halos.
        """
        bgr_export = self.matriz_lienzo.copy()
        alfa_export = self.alfa_lienzo.copy()

        if self.arrastrando and self.area_coords is not None and self.recorte_seleccion is not None:
            x1, y1, x2, y2 = self.area_coords
            self._mezclar_premultiplicado(
                bgr_export[y1:y2, x1:x2],
                alfa_export[y1:y2, x1:x2],
                self.recorte_seleccion,
                self.recorte_alfa,
            )

        if not np.any(alfa_export):
            return False

        os.makedirs(os.path.dirname(ruta_archivo) or ".", exist_ok=True)

        if fondo_blanco:
            inv_alfa = (255 - alfa_export)[:, :, None].astype(np.uint16)
            img_salida = (((np.full_like(bgr_export, 255, dtype=np.uint16) * inv_alfa) >> 8) + bgr_export)
            img_salida = np.clip(img_salida, 0, 255).astype(np.uint8)
        else:
            alfa_safe = np.maximum(alfa_export, 1)[:, :, None].astype(np.uint16)
            bgr_recto = np.minimum(255, (bgr_export.astype(np.uint16) * 255) // alfa_safe).astype(np.uint8)
            bgr_recto[alfa_export == 0] = 0
            img_salida = np.dstack((bgr_recto, alfa_export))

        return bool(cv2.imwrite(ruta_archivo, img_salida))
    
    def seleccionar_area(self, p1: tuple, p2: tuple):
        """Normaliza los puntos del rectángulo y captura los trazos contenidos."""
        x1 = max(0, min(p1[0], p2[0]))
        y1 = max(0, min(p1[1], p2[1]))
        x2 = min(self.width, max(p1[0], p2[0]))
        y2 = min(self.height, max(p1[1], p2[1]))

        if x2 - x1 < 5 or y2 - y1 < 5:
            self.deseleccionar()
            return None

        self.area_coords = (x1, y1, x2, y2)
        self.recorte_seleccion = self.matriz_lienzo[y1:y2, x1:x2].copy()
        self.recorte_alfa = self.alfa_lienzo[y1:y2, x1:x2].copy()
        self.arrastrando = False
        return self.area_coords

    def punto_dentro_seleccion(self, x: int, y: int) -> bool:
        if self.area_coords is None:
            return False
        x1, y1, x2, y2 = self.area_coords
        return (x1 <= x <= x2) and (y1 <= y <= y2)

    def iniciar_arrastre(self, x: int, y: int):
        """Guarda historial y levanta los trazos seleccionados para moverlos."""
        if self.area_coords is None or self.recorte_seleccion is None:
            return
        self.guardar_estado()
        x1, y1, x2, y2 = self.area_coords
        self.recorte_seleccion = self.matriz_lienzo[y1:y2, x1:x2].copy()
        self.recorte_alfa = self.alfa_lienzo[y1:y2, x1:x2].copy()
        self.matriz_lienzo[y1:y2, x1:x2] = 0
        self.alfa_lienzo[y1:y2, x1:x2] = 0
        self.offset_arrastre = (x - x1, y - y1)
        self.arrastrando = True

    def actualizar_arrastre(self, x: int, y: int):
        if not self.arrastrando or self.area_coords is None:
            return
        x1, y1, x2, y2 = self.area_coords
        w_sel = x2 - x1
        h_sel = y2 - y1

        nx1 = max(0, min(self.width - w_sel, x - self.offset_arrastre[0]))
        ny1 = max(0, min(self.height - h_sel, y - self.offset_arrastre[1]))
        self.area_coords = (nx1, ny1, nx1 + w_sel, ny1 + h_sel)

    @staticmethod
    def _mezclar_premultiplicado(dst_bgr, dst_alfa, src_bgr, src_alfa):
        """Combina un recorte premultiplicado (src) sobre el destino (dst) sin halos."""
        inv_alfa = (255 - src_alfa).astype(np.uint16)
        dst_bgr[:] = ((dst_bgr.astype(np.uint16) * inv_alfa[:, :, None]) >> 8).astype(np.uint8)
        cv2.add(dst_bgr, src_bgr, dst=dst_bgr)

        dst_alfa[:] = ((dst_alfa.astype(np.uint16) * inv_alfa) >> 8).astype(np.uint8)
        cv2.add(dst_alfa, src_alfa, dst=dst_alfa)

    def finalizar_arrastre(self):
        if not self.arrastrando or self.area_coords is None or self.recorte_seleccion is None:
            self.arrastrando = False
            return

        x1, y1, x2, y2 = self.area_coords
        self._mezclar_premultiplicado(
            self.matriz_lienzo[y1:y2, x1:x2],
            self.alfa_lienzo[y1:y2, x1:x2],
            self.recorte_seleccion,
            self.recorte_alfa,
        )
        self.arrastrando = False

    def borrar_area_seleccionada(self) -> bool:
        """Guarda historial y elimina los trazos dentro del área seleccionada."""
        if self.area_coords is None:
            return False
        if not self.arrastrando:
            self.guardar_estado()
            x1, y1, x2, y2 = self.area_coords
            self.matriz_lienzo[y1:y2, x1:x2] = 0
            self.alfa_lienzo[y1:y2, x1:x2] = 0
        self.arrastrando = False
        self.area_coords = None
        self.recorte_seleccion = None
        self.recorte_alfa = None
        return True

    def deseleccionar(self):
        if self.arrastrando:
            self.finalizar_arrastre()
        self.area_coords = None
        self.recorte_seleccion = None
        self.recorte_alfa = None
        self.arrastrando = False

    def dibujar_guia_seleccion(self, frame, p1: tuple, p2: tuple):
        x1 = max(0, min(p1[0], p2[0]))
        y1 = max(0, min(p1[1], p2[1]))
        x2 = min(self.width, max(p1[0], p2[0]))
        y2 = min(self.height, max(p1[1], p2[1]))
        if x2 > x1 and y2 > y1:
            roi = frame[y1:y2, x1:x2]
            tinte = np.full_like(roi, (255, 165, 0))
            cv2.addWeighted(tinte, 0.20, roi, 0.80, 0.0, dst=roi)
        cv2.rectangle(frame, p1, p2, (255, 165, 0), 2)

    def fusionar(self, frame):
        """Compone el lienzo sobre el frame de cámara usando alfa premultiplicado."""
        if np.any(self.alfa_lienzo):
            inv_alfa = (255 - self.alfa_lienzo)[:, :, None].astype(np.uint16)
            frame_final = ((frame.astype(np.uint16) * inv_alfa) >> 8).astype(np.uint8)
            cv2.add(frame_final, self.matriz_lienzo, dst=frame_final)
        else:
            frame_final = frame.copy()

        if self.arrastrando and self.area_coords is not None and self.recorte_seleccion is not None:
            x1, y1, x2, y2 = self.area_coords
            roi_frame = frame_final[y1:y2, x1:x2]
            inv_rec = (255 - self.recorte_alfa)[:, :, None].astype(np.uint16)
            roi_frame[:] = ((roi_frame.astype(np.uint16) * inv_rec) >> 8).astype(np.uint8)
            cv2.add(roi_frame, self.recorte_seleccion, dst=roi_frame)

        if self.area_coords is not None:
            x1, y1, x2, y2 = self.area_coords
            color_marco = (0, 255, 0) if self.arrastrando else (0, 255, 255)
            roi = frame_final[y1:y2, x1:x2]
            tinte = np.full_like(roi, color_marco)
            cv2.addWeighted(tinte, 0.16, roi, 0.84, 0.0, dst=roi)
            cv2.rectangle(frame_final, (x1, y1), (x2, y2), color_marco, 2)

        return frame_final