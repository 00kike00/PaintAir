import numpy as np
import cv2


class Canvas:
    def __init__(self, width: int, height: int, color_inicial: tuple = (1, 1, 1), grosor: int = 12):
        self.width = width
        self.height = height

        # Matriz negra donde se guardan los trazos (3 canales BGR, 8 bits)
        self.matriz_lienzo = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Coordenadas previas para trazo continuo
        self.xp, self.yp = 0, 0

        # Propiedades unificadas de color y grosor
        self.color = color_inicial
        self.grosor = grosor

        # Estado de selección y arrastre
        self.area_coords = None          # (x1, y1, x2, y2)
        self.recorte_seleccion = None    # Submatriz BGR capturada
        self.arrastrando = False
        self.offset_arrastre = (0, 0)

    def reset_posicion(self):
        """Resetea las coordenadas previas al soltar el pellizco."""
        self.xp, self.yp = 0, 0

    def dibujar(self, x, y):
        """Dibuja una línea desde el punto anterior hasta (x, y)."""
        if (self.xp, self.yp) == (0, 0):
            self.xp, self.yp = x, y

        cv2.line(self.matriz_lienzo, (self.xp, self.yp), (x, y), self.color, self.grosor)
        self.xp, self.yp = x, y

    def borrar(self, x, y):
        """Pinta de negro (0,0,0) usando el mismo grosor unificado que el pincel."""
        if (self.xp, self.yp) == (0, 0):
            self.xp, self.yp = x, y

        cv2.line(self.matriz_lienzo, (self.xp, self.yp), (x, y), (0, 0, 0), self.grosor)
        self.xp, self.yp = x, y

    def limpiar_todo(self):
        """Resetea todo el lienzo a negro."""
        self.matriz_lienzo = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.reset_posicion()
        self.deseleccionar()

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
        self.arrastrando = False
        return self.area_coords

    def punto_dentro_seleccion(self, x: int, y: int) -> bool:
        """Comprueba si un punto cae dentro del rectángulo actualmente seleccionado."""
        if self.area_coords is None:
            return False
        x1, y1, x2, y2 = self.area_coords
        return (x1 <= x <= x2) and (y1 <= y <= y2)

    def iniciar_arrastre(self, x: int, y: int):
        """Levanta los trazos seleccionados del lienzo para moverlos libremente."""
        if self.area_coords is None or self.recorte_seleccion is None:
            return
        x1, y1, x2, y2 = self.area_coords
        self.recorte_seleccion = self.matriz_lienzo[y1:y2, x1:x2].copy()
        self.matriz_lienzo[y1:y2, x1:x2] = 0
        self.offset_arrastre = (x - x1, y - y1)
        self.arrastrando = True

    def actualizar_arrastre(self, x: int, y: int):
        """Desplaza el marco de selección manteniendo sus dimensiones dentro del lienzo."""
        if not self.arrastrando or self.area_coords is None:
            return
        x1, y1, x2, y2 = self.area_coords
        w_sel = x2 - x1
        h_sel = y2 - y1

        nx1 = max(0, min(self.width - w_sel, x - self.offset_arrastre[0]))
        ny1 = max(0, min(self.height - h_sel, y - self.offset_arrastre[1]))
        self.area_coords = (nx1, ny1, nx1 + w_sel, ny1 + h_sel)

    def finalizar_arrastre(self):
        """Estampa el recorte flotante de vuelta en `matriz_lienzo` respetando transparencia."""
        if not self.arrastrando or self.area_coords is None or self.recorte_seleccion is None:
            self.arrastrando = False
            return

        x1, y1, x2, y2 = self.area_coords
        roi = self.matriz_lienzo[y1:y2, x1:x2]

        recorte_gray = cv2.cvtColor(self.recorte_seleccion, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(recorte_gray, 0, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)

        fondo_limpio = cv2.bitwise_and(roi, mask_inv)
        self.matriz_lienzo[y1:y2, x1:x2] = cv2.bitwise_or(fondo_limpio, self.recorte_seleccion)
        self.arrastrando = False

    def borrar_area_seleccionada(self):
        """Elimina los trazos dentro del área seleccionada y limpia la selección."""
        if self.area_coords is not None:
            if not self.arrastrando:
                x1, y1, x2, y2 = self.area_coords
                self.matriz_lienzo[y1:y2, x1:x2] = 0
            self.deseleccionar()

    def deseleccionar(self):
        """Limpia la selección activa."""
        if self.arrastrando:
            self.finalizar_arrastre()
        self.area_coords = None
        self.recorte_seleccion = None
        self.arrastrando = False

    def dibujar_guia_seleccion(self, frame, p1: tuple, p2: tuple):
        """Dibuja el rectángulo guía POR ENCIMA de los trazos mientras se define el área."""
        overlay = frame.copy()
        cv2.rectangle(overlay, p1, p2, (255, 165, 0), -1)
        cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)
        cv2.rectangle(frame, p1, p2, (255, 165, 0), 2)

    def fusionar(self, frame):
        """
        Superpone los trazos, el recorte flotante (si se está arrastrando) y el marco
        de selección siempre POR ENCIMA del dibujo.
        """
        img_gray = cv2.cvtColor(self.matriz_lienzo, cv2.COLOR_BGR2GRAY)
        _, mask_inv = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)

        frame_bg = cv2.bitwise_and(frame, mask_inv)
        frame_final = cv2.bitwise_or(frame_bg, self.matriz_lienzo)

        # Renderizar el recorte flotante mientras el usuario lo arrastra
        if self.arrastrando and self.area_coords is not None and self.recorte_seleccion is not None:
            x1, y1, x2, y2 = self.area_coords
            roi_frame = frame_final[y1:y2, x1:x2]

            rec_gray = cv2.cvtColor(self.recorte_seleccion, cv2.COLOR_BGR2GRAY)
            _, rec_mask_inv = cv2.threshold(rec_gray, 0, 255, cv2.THRESH_BINARY_INV)
            rec_mask_inv = cv2.cvtColor(rec_mask_inv, cv2.COLOR_GRAY2BGR)

            roi_bg = cv2.bitwise_and(roi_frame, rec_mask_inv)
            frame_final[y1:y2, x1:x2] = cv2.bitwise_or(roi_bg, self.recorte_seleccion)

        # Marco de selección siempre por encima
        if self.area_coords is not None:
            x1, y1, x2, y2 = self.area_coords
            color_marco = (0, 255, 0) if self.arrastrando else (0, 255, 255)
            overlay = frame_final.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color_marco, -1)
            cv2.addWeighted(overlay, 0.16, frame_final, 0.84, 0, frame_final)
            cv2.rectangle(frame_final, (x1, y1), (x2, y2), color_marco, 2)

        return frame_final