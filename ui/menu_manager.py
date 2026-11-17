import cv2
from core.app_state import AppMode

class MenuManager:
    def __init__(self):
        # Definición de los 4 cuadrantes fijos
        self.opciones = [
            {"id": "azul", "label": "Pincel (Azul)", "modo": AppMode.DRAWING, "color_bgr": (255, 0, 0), "quad": 0},
            {"id": "rojo", "label": "Pincel (Rojo)", "modo": AppMode.DRAWING, "color_bgr": (0, 0, 255), "quad": 1},
            {"id": "goma", "label": "Goma Borrar", "modo": AppMode.ERASING, "color_bgr": None, "quad": 2},
            {"id": "seleccion", "label": "Seleccionar Área", "modo": AppMode.SELECTING, "color_bgr": None, "quad": 3},
        ]
        self.cooldown_seleccion = 0

    def obtener_cuadrante(self, x, y, width, height):
        """
        Retorna el índice del cuadrante (0 a 3) según las coordenadas (x, y):
        0: Top-Left  |  1: Top-Right
        2: Bot-Left  |  3: Bot-Right
        """
        es_derecha = x >= (width // 2)
        es_abajo = y >= (height // 2)

        if not es_derecha and not es_abajo:
            return 0  # Top-Left
        elif es_derecha and not es_abajo:
            return 1  # Top-Right
        elif not es_derecha and es_abajo:
            return 2  # Bottom-Left
        else:
            return 3  # Bottom-Right

    def dibujar_menu(self, frame, pos_cursor=None):
        """
        Dibuja los 4 cuadrantes estáticos en pantalla con capas semi-transparentes.
        Si se pasa pos_cursor, ilumina el cuadrante en el que está la mano dominante.
        """
        h, w, _ = frame.shape
        half_w, half_h = w // 2, h // 2

        cuadrante_activo = None
        if pos_cursor:
            cuadrante_activo = self.obtener_cuadrante(pos_cursor[0], pos_cursor[1], w, h)

        overlay = frame.copy()

        # Definir los límites de los 4 cuadrantes
        limites = [
            (0, 0, half_w, half_h),           # Q0: Arriba-Izquierda
            (half_w, 0, w, half_h),           # Q1: Arriba-Derecha
            (0, half_h, half_w, h),           # Q2: Abajo-Izquierda
            (half_w, half_h, w, h)            # Q3: Abajo-Derecha
        ]

        colores_cuadrantes = [
            (255, 0, 0),    # Azul
            (0, 0, 255),    # Rojo
            (100, 100, 100),# Gris (Goma)
            (255, 165, 0)   # Naranja (Selección)
        ]

        for opt in self.opciones:
            q = opt["quad"]
            x1, y1, x2, y2 = limites[q]
            es_hover = (q == cuadrante_activo)

            # Transparencia: más opaca si el cursor está sobre la zona
            alpha = 0.45 if es_hover else 0.20
            cv2.rectangle(overlay, (x1, y1), (x2, y2), colores_cuadrantes[q], -1)

            # Fusionar capa semi-transparente
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            overlay = frame.copy()

            # Marco divisorio del cuadrante
            grosor_borde = 4 if es_hover else 1
            color_borde = (255, 255, 255) if es_hover else (150, 150, 150)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_borde, grosor_borde)

            # Texto centrado dentro del cuadrante
            centro_x = x1 + (half_w // 2) - 80
            centro_y = y1 + (half_h // 2)
            cv2.putText(frame, opt["label"], (centro_x, centro_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Líneas de división principal en cruz
        cv2.line(frame, (half_w, 0), (half_w, h), (255, 255, 255), 2)
        cv2.line(frame, (0, half_h), (w, half_h), (255, 255, 255), 2)

        if self.cooldown_seleccion > 0:
            self.cooldown_seleccion -= 1

        return frame

    def verificar_seleccion(self, punto_cursor, width, height, estado):
        """
        Selecciona la herramienta según el cuadrante en el que se realice el pellizco.
        """
        if self.cooldown_seleccion > 0 or not punto_cursor:
            return False

        q_idx = self.obtener_cuadrante(punto_cursor[0], punto_cursor[1], width, height)
        opt = next(item for item in self.opciones if item["quad"] == q_idx)

        # Aplicar la configuración al estado global
        if opt["modo"] == AppMode.DRAWING:
            if opt["color_bgr"]:
                estado.color_actual = opt["color_bgr"]
            estado.activar_modo_dibujo()
        elif opt["modo"] == AppMode.ERASING:
            estado.activar_modo_borrado()
        elif opt["modo"] == AppMode.SELECTING:
            estado.activar_modo_seleccion()

        self.cooldown_seleccion = 20  # Cooldown para evitar múltiples selecciones
        print(f"[MENU] Zona {q_idx} seleccionada: {opt['label']}")
        return True