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

        # Propiedades unificadas de color y grosor (dibujo y borrado comparten grosor)
        self.color = color_inicial
        self.grosor = grosor

        # Estado de selección de área
        self.area_coords = None
        self.recorte_seleccion = None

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
        return self.area_coords

    def borrar_area_seleccionada(self):
        """Elimina los trazos dentro del área seleccionada."""
        if self.area_coords is not None:
            x1, y1, x2, y2 = self.area_coords
            self.matriz_lienzo[y1:y2, x1:x2] = 0
            self.deseleccionar()

    def deseleccionar(self):
        """Limpia la selección activa."""
        self.area_coords = None
        self.recorte_seleccion = None

    def dibujar_guia_seleccion(self, frame, p1: tuple, p2: tuple):
        """Dibuja el rectángulo guía POR ENCIMA de los trazos mientras se arrastra."""
        overlay = frame.copy()
        cv2.rectangle(overlay, p1, p2, (255, 165, 0), -1)
        cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)
        cv2.rectangle(frame, p1, p2, (255, 165, 0), 2)

    def fusionar(self, frame):
        """
        Superpone los trazos sobre el video de la cámara y dibuja el área seleccionada
        POR ENCIMA de lo dibujado (nunca por debajo).
        """
        img_gray = cv2.cvtColor(self.matriz_lienzo, cv2.COLOR_BGR2GRAY)

        # Umbral 0: el negro (1,1,1) se renderiza opaco; solo (0,0,0) queda transparente
        _, mask_inv = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)

        frame_bg = cv2.bitwise_and(frame, mask_inv)
        frame_final = cv2.bitwise_or(frame_bg, self.matriz_lienzo)

        # Capa de selección renderizada DESPUÉS de fusionar el dibujo
        if self.area_coords is not None:
            x1, y1, x2, y2 = self.area_coords
            overlay = frame_final.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), -1)
            cv2.addWeighted(overlay, 0.18, frame_final, 0.82, 0, frame_final)
            cv2.rectangle(frame_final, (x1, y1), (x2, y2), (0, 255, 255), 2)

        return frame_final