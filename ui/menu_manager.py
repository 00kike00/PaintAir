import time
import cv2


class MenuManager:
    def __init__(self, frames_confirmacion=20):
        self.frames_confirmacion = frames_confirmacion
        self.contador_frames = 0
        self.zona_actual_key = None

        self.vista_actual = "PRINCIPAL"  # "PRINCIPAL", "COLOR", "GROSOR"
        self.tiempo_bloqueo_interno = 0.0

        # 5 opciones principales
        self.opciones_principales = [
            {"id": "dibujar", "label": "DIBUJAR", "color": (60, 160, 60)},
            {"id": "borrar", "label": "BORRAR", "color": (90, 90, 90)},
            {"id": "area", "label": "ESCOGER AREA", "color": (200, 130, 20)},
            {"id": "sub_color", "label": "CAMBIAR COLOR", "color": (180, 60, 140)},
            {"id": "sub_grosor", "label": "CAMBIAR GROSOR", "color": (40, 120, 180)},
        ]

        # Submenú de grosores (4 zonas grandes)
        self.opciones_grosor = [
            {"label": "FINO (5 px)", "valor": 5},
            {"label": "MEDIO (12 px)", "valor": 12},
            {"label": "GRUESO (25 px)", "valor": 25},
            {"label": "EXTRA (40 px)", "valor": 40},
        ]

    def resetear_progreso(self):
        self.contador_frames = 0
        self.zona_actual_key = None

    def resetear_a_principal(self):
        self.vista_actual = "PRINCIPAL"
        self.resetear_progreso()
        self.tiempo_bloqueo_interno = time.time() + 0.35

    def _calcular_zonas(self, width, height, estado):
        """Genera la lista de rectángulos (x1, y1, x2, y2, datos_opcion) según la vista activa."""
        zonas = []
        top_offset = 45
        h_util = height - top_offset

        if self.vista_actual == "PRINCIPAL":
            mid_y = top_offset + (h_util // 2)
            w3 = width // 3
            w2 = width // 2

            rects = [
                (0, top_offset, w3, mid_y),
                (w3, top_offset, w3 * 2, mid_y),
                (w3 * 2, top_offset, width, mid_y),
                (0, mid_y, w2, height),
                (w2, mid_y, width, height),
            ]
            for rect, opt in zip(rects, self.opciones_principales):
                zonas.append((*rect, opt))

        elif self.vista_actual == "COLOR":
            nombres = list(estado.COLORES.keys())
            cols, rows = 4, 2
            cw = width // cols
            ch = h_util // rows
            for idx, nombre in enumerate(nombres):
                r = idx // cols
                c = idx % cols
                x1 = c * cw
                y1 = top_offset + r * ch
                x2 = width if c == cols - 1 else (c + 1) * cw
                y2 = height if r == rows - 1 else top_offset + (r + 1) * ch
                bgr = estado.COLORES[nombre]
                opt = {"id": "set_color", "label": nombre, "color": bgr}
                zonas.append((x1, y1, x2, y2, opt))

        elif self.vista_actual == "GROSOR":
            cols, rows = 2, 2
            cw = width // cols
            ch = h_util // rows
            for idx, item in enumerate(self.opciones_grosor):
                r = idx // cols
                c = idx % cols
                x1 = c * cw
                y1 = top_offset + r * ch
                x2 = width if c == cols - 1 else (c + 1) * cw
                y2 = height if r == rows - 1 else top_offset + (r + 1) * ch
                opt = {
                    "id": "set_grosor",
                    "label": item["label"],
                    "valor": item["valor"],
                    "color": (60, 100, 140),
                }
                zonas.append((x1, y1, x2, y2, opt))

        return zonas

    def dibujar_menu(self, frame, pos_cursor=None, estado=None):
        """Dibuja la interfaz de zonas fijas, la barra de progreso por cuadrante y la cuenta atrás."""
        h, w, _ = frame.shape
        zonas = self._calcular_zonas(w, h, estado)

        for idx, (x1, y1, x2, y2, opt) in enumerate(zonas):
            es_hover = False
            if pos_cursor is not None:
                cx, cy = pos_cursor
                es_hover = (x1 <= cx <= x2) and (y1 <= cy <= y2)

            esta_cargando = (self.zona_actual_key == (self.vista_actual, idx)) and (self.contador_frames > 0)

            overlay = frame.copy()
            alpha = 0.55 if es_hover else 0.28
            cv2.rectangle(overlay, (x1, y1), (x2, y2), opt["color"], -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            # Borde de zona
            grosor_borde = 4 if es_hover else 2
            color_borde = (0, 255, 0) if esta_cargando else ((0, 255, 255) if es_hover else (220, 220, 220))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_borde, grosor_borde)

            # Barra de progreso en la parte inferior del cuadrante mientras se sostiene el gesto
            if esta_cargando:
                progreso = min(1.0, self.contador_frames / self.frames_confirmacion)
                ancho_barra = int((x2 - x1) * progreso)
                cv2.rectangle(frame, (x1, y2 - 14), (x1 + ancho_barra, y2), (0, 255, 0), -1)

            # Muestra visual de grosor en el submenú correspondiente
            cx_zona = (x1 + x2) // 2
            cy_zona = (y1 + y2) // 2
            if self.vista_actual == "GROSOR":
                cv2.circle(frame, (cx_zona, cy_zona - 22), opt["valor"] // 2, (255, 255, 255), -1)
                cy_texto = cy_zona + 25
            else:
                cy_texto = cy_zona

            # Centrar etiqueta
            (tw, th), _ = cv2.getTextSize(opt["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            tx = cx_zona - (tw // 2)
            ty = cy_texto + (th // 2)

            cv2.putText(frame, opt["label"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, opt["label"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # Anillo de carga alrededor del cursor
        if pos_cursor is not None and self.contador_frames > 0:
            angulo = int(min(1.0, self.contador_frames / self.frames_confirmacion) * 360)
            cv2.ellipse(frame, pos_cursor, (20, 20), -90, 0, angulo, (0, 255, 0), 4)

        # Barra superior de cuenta regresiva (10s)
        if estado is not None:
            restante = estado.tiempo_restante_menu()
            ratio = restante / estado.duracion_max_menu
            cv2.rectangle(frame, (0, 0), (w, 45), (25, 25, 25), -1)
            cv2.rectangle(frame, (0, 38), (int(w * ratio), 45), (0, 255, 255), -1)

            if restante <= 0.0 and self.esta_seleccionando():
                titulo = f"MENU ({self.vista_actual}) - Esperando confirmacion (suelta para cerrar)"
            else:
                titulo = f"MENU ({self.vista_actual}) - {restante:.1f}s | Manten pellizco en una zona"

            cv2.putText(frame, titulo, (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        return frame

    def verificar_seleccion(self, punto_cursor, pellizco_activo, width, height, estado):
        """
        Acumula frames mientras el usuario mantiene el pellizco dentro del mismo cuadrante.
        Confirma la acción al alcanzar `self.frames_confirmacion`.
        """
        if not pellizco_activo or punto_cursor is None or time.time() < self.tiempo_bloqueo_interno:
            self.resetear_progreso()
            return False

        cx, cy = punto_cursor
        zonas = self._calcular_zonas(width, height, estado)

        zona_encontrada = None
        for idx, (x1, y1, x2, y2, opt) in enumerate(zonas):
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                zona_encontrada = (idx, opt)
                break

        if zona_encontrada is None:
            self.resetear_progreso()
            return False

        idx, opt = zona_encontrada
        clave_zona = (self.vista_actual, idx)

        if clave_zona == self.zona_actual_key:
            self.contador_frames += 1
        else:
            self.zona_actual_key = clave_zona
            self.contador_frames = 1

        # Aún no alcanza el tiempo mínimo de permanencia
        if self.contador_frames < self.frames_confirmacion:
            return False

        # Confirmado: reseteamos el contador y ejecutamos la opción
        self.resetear_progreso()
        opt_id = opt["id"]

        if opt_id == "dibujar":
            estado.activar_modo_dibujo()
            estado.cerrar_menu(activar_refractario=True)
            print("[MENU] Modo: DIBUJAR")
            return True

        elif opt_id == "borrar":
            estado.activar_modo_borrado()
            estado.cerrar_menu(activar_refractario=True)
            print("[MENU] Modo: BORRAR")
            return True

        elif opt_id == "area":
            estado.activar_modo_seleccion()
            estado.cerrar_menu(activar_refractario=True)
            print("[MENU] Modo: ESCOGER AREA")
            return True

        elif opt_id == "sub_color":
            self.vista_actual = "COLOR"
            self.tiempo_bloqueo_interno = time.time() + 0.35
            estado.reiniciar_timer_menu()
            return False

        elif opt_id == "sub_grosor":
            self.vista_actual = "GROSOR"
            self.tiempo_bloqueo_interno = time.time() + 0.35
            estado.reiniciar_timer_menu()
            return False

        elif opt_id == "set_color":
            estado.seleccionar_color(opt["label"])
            estado.cerrar_menu(activar_refractario=True)
            print(f"[MENU] Color elegido: {opt['label']}")
            return True

        elif opt_id == "set_grosor":
            estado.establecer_grosor(opt["valor"])
            estado.cerrar_menu(activar_refractario=True)
            print(f"[MENU] Grosor elegido: {opt['valor']} px")
            return True

        return False

    def esta_seleccionando(self):
        """Retorna True si el usuario está manteniendo el gesto dentro de una zona."""
        return self.contador_frames > 0