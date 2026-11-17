import numpy as np
import cv2

class Canvas:
    def __init__(self, width: int, height: int, color_inicial: list=(255,0,0), grosor_pincel: int=15, grosor_borrador: int=50):
        self.width = width
        self.height = height
        
        # Matriz negra donde se guardan los trazos (3 canales BGR, 8 bits)
        self.matriz_lienzo = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Coordenadas previas para trazo continuo (0,0 indica que no hay trazo activo)
        self.xp, self.yp = 0, 0

        # Propiedades del pincel/borrador
        self.color = color_inicial
        self.pincel = grosor_pincel
        self.borrador = grosor_borrador

    def reset_posicion(self):
        """
        Resetea las coordenadas previas al soltar el pellizco.
        Evita que se dibuje una línea recta no deseada al volver a pellizcar en otro punto.
        """
        self.xp, self.yp = 0, 0

    def dibujar(self, x, y):
        """Dibuja una línea desde el punto anterior hasta (x, y)."""
        if (self.xp, self.yp) == (0, 0):
            self.xp, self.yp = x, y

        cv2.line(self.matriz_lienzo, (self.xp, self.yp), (x, y), self.color, self.pincel)
        self.xp, self.yp = x, y

    def borrar(self, x, y):
        """Pinta de negro en las coordenadas (x, y) actuando como goma."""
        if self.xp == 0 and self.yp == 0:
            self.xp, self.yp = x, y

        cv2.line(self.matriz_lienzo, (self.xp, self.yp), (x, y), (0, 0, 0), self.grosor_borrador)
        self.xp, self.yp = x, y

    def limpiar_todo(self):
        """Resetea todo el lienzo a negro."""
        self.matriz_lienzo = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.reset_posicion()

    def fusionar(self, frame):
        """
        Superpone los trazos sobre el video de la cámara usando máscaras de OpenCV.
        """
        # Convertir lienzo a escala de grises
        img_gray = cv2.cvtColor(self.matriz_lienzo, cv2.COLOR_BGR2GRAY)

        # Crear máscara invertida: los píxeles sin pintar se vuelven blancos (255)
        _, mask_inv = cv2.threshold(img_gray, 20, 255, cv2.THRESH_BINARY_INV)
        mask_inv = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR)

        # Recortar del video de la cámara las zonas donde hay pintura
        frame_bg = cv2.bitwise_and(frame, mask_inv)

        # Sumar la capa de pintura sobre el video
        frame_final = cv2.bitwise_or(frame_bg, self.matriz_lienzo)
        return frame_final