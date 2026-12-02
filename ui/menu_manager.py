import time
import cv2
import numpy as np


class MenuManager:
    def __init__(self, frames_confirmacion=20):
        self.frames_confirmacion = frames_confirmacion
        self.contador_frames = 0
        self.zona_actual_key = None

        self.vista_actual = "PRINCIPAL"  # "PRINCIPAL", "COLOR", "GROSOR"
        self.tiempo_bloqueo_interno = 0.0
        self.esperar_soltar_pellizco = False

        # Buffer reutilizable para evitar copias completas de frame en cada botón
        self._overlay_buf = None

        # 4 cuadrantes exteriores + 1 zona central (índice 4)
        self.opciones_principales = [
            {"id": "sub_color", "label": "CAMBIAR COLOR", "color": (180, 60, 140)},   # Q0: Arriba-Izquierda
            {"id": "sub_grosor", "label": "CAMBIAR GROSOR", "color": (40, 120, 180)}, # Q1: Arriba-Derecha
            {"id": "borrar", "label": "BORRAR", "color": (90, 90, 90)},               # Q2: Abajo-Izquierda
            {"id": "area", "label": "ESCOGER AREA", "color": (200, 130, 20)},         # Q3: Abajo-Derecha
            {"id": "dibujar", "label": "DIBUJAR", "color": (60, 160, 60)},            # Centro
        ]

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
        self.esperar_soltar_pellizco = True
        self.tiempo_bloqueo_interno = time.time() + 0.25

    def esta_seleccionando(self):
        return self.contador_frames > 0

    def _calcular_zonas(self, width, height, estado):
        """
        Devuelve lista de tuplas: (x1, y1, x2, y2, label_x, label_y, datos_opcion, es_centro)
        """
        zonas = []
        top_offset = 72  # 28px barra fija de comandos + 44px cabecera del menú
        h_util = height - top_offset

        if self.vista_actual == "PRINCIPAL":
            cx = width // 2
            cy = top_offset + (h_util // 2)

            cw = int(width * 0.40)
            ch = int(h_util * 0.42)
            cx1, cy1 = cx - (cw // 2), cy - (ch // 2)
            cx2, cy2 = cx + (cw // 2), cy + (ch // 2)

            definiciones = [
                (0, top_offset, cx, cy, (0 + cx1) // 2, (top_offset + cy1) // 2, False),         # Q0: Arriba-Izq
                (cx, top_offset, width, cy, (cx2 + width) // 2, (top_offset + cy1) // 2, False), # Q1: Arriba-Der
                (0, cy, cx, height, (0 + cx1) // 2, (cy2 + height) // 2, False),                 # Q2: Abajo-Izq
                (cx, cy, width, height, (cx2 + width) // 2, (cy2 + height) // 2, False),         # Q3: Abajo-Der
                (cx1, cy1, cx2, cy2, cx, cy, True),                                              # Centro: Dibujar
            ]

            for (x1, y1, x2, y2, lx, ly, es_centro), opt in zip(definiciones, self.opciones_principales):
                zonas.append((x1, y1, x2, y2, lx, ly, opt, es_centro))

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
                opt = {"id": "set_color", "label": nombre, "color": estado.COLORES[nombre]}
                zonas.append((x1, y1, x2, y2, (x1 + x2) // 2, (y1 + y2) // 2, opt, False))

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
                zonas.append((x1, y1, x2, y2, (x1 + x2) // 2, (y1 + y2) // 2, opt, False))

        return zonas

    def _detectar_zona_activa(self, pos_cursor, zonas):
        """
        Devuelve el índice de la zona bajo `pos_cursor`.
        Evalúa primero las zonas centrales superpuestas para que tengan prioridad sobre las esquinas.
        """
        if pos_cursor is None:
            return None
        cx, cy = pos_cursor

        for idx, (x1, y1, x2, y2, _, _, _, es_centro) in enumerate(zonas):
            if es_centro and (x1 <= cx <= x2) and (y1 <= cy <= y2):
                return idx

        for idx, (x1, y1, x2, y2, _, _, _, es_centro) in enumerate(zonas):
            if not es_centro and (x1 <= cx <= x2) and (y1 <= cy <= y2):
                return idx

        return None

    def dibujar_menu(self, frame, pos_cursor=None, estado=None, usando_fallback_mano=False):
        """Dibuja los cuadrantes, la opción central superpuesta y el progreso de selección."""
        h, w, _ = frame.shape
        if self._overlay_buf is None or self._overlay_buf.shape != frame.shape:
            self._overlay_buf = np.empty_like(frame)

        zonas = self._calcular_zonas(w, h, estado)
        idx_hover = self._detectar_zona_activa(pos_cursor, zonas)

        for idx, (x1, y1, x2, y2, lx, ly, opt, es_centro) in enumerate(zonas):
            es_hover = (idx == idx_hover)
            esta_cargando = (self.zona_actual_key == (self.vista_actual, idx)) and (self.contador_frames > 0)

            if es_centro:
                alpha = 0.78 if es_hover else 0.58
            else:
                alpha = 0.55 if es_hover else 0.26

            sub_overlay = self._overlay_buf[y1:y2, x1:x2]
            sub_overlay[:] = opt["color"]
            roi = frame[y1:y2, x1:x2]
            cv2.addWeighted(sub_overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

            grosor_borde = 4 if (es_hover or es_centro) else 2
            color_borde = (0, 255, 0) if esta_cargando else ((0, 255, 255) if es_hover else (230, 230, 230))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_borde, grosor_borde)

            if esta_cargando:
                progreso = min(1.0, self.contador_frames / self.frames_confirmacion)
                ancho_barra = int((x2 - x1) * progreso)
                cv2.rectangle(frame, (x1, y2 - 14), (x1 + ancho_barra, y2), (0, 255, 0), -1)

            if self.vista_actual == "GROSOR":
                cv2.circle(frame, (lx, ly - 22), opt["valor"] // 2, (255, 255, 255), -1)
                cy_texto = ly + 25
            else:
                cy_texto = ly

            (tw, th), _ = cv2.getTextSize(opt["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            tx = lx - (tw // 2)
            ty = cy_texto + (th // 2)

            cv2.putText(frame, opt["label"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, opt["label"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        if pos_cursor is not None and self.contador_frames > 0:
            angulo = int(min(1.0, self.contador_frames / self.frames_confirmacion) * 360)
            cv2.ellipse(frame, pos_cursor, (22, 22), -90, 0, angulo, (0, 255, 0), 4)

        # Cabecera del menú debajo de la barra superior de comandos (y=28..72)
        if estado is not None:
            restante = estado.tiempo_restante_menu()
            ratio = restante / estado.duracion_max_menu
            cv2.rectangle(frame, (0, 28), (w, 72), (28, 28, 28), -1)
            color_barra = (0, 165, 255) if usando_fallback_mano else (0, 255, 255)
            cv2.rectangle(frame, (0, 66), (int(w * ratio), 72), color_barra, -1)

            if restante <= 0.0 and self.esta_seleccionando():
                titulo = f"MENU ({self.vista_actual}) | Manteniendo seleccion... (suelta pellizco para cerrar)"
            elif self.vista_actual in ("COLOR", "GROSOR"):
                titulo = f"MENU ({self.vista_actual}) - {restante:.1f}s | APUNTA CON TU MANO y PELLIZCA para elegir"
            elif usando_fallback_mano:
                titulo = f"MENU ({self.vista_actual}) - {restante:.1f}s | Rostro no detectado: apunta y PELLIZCA con tu mano"
            else:
                titulo = f"MENU ({self.vista_actual}) - {restante:.1f}s | GIRA LA CABEZA para apuntar y PELLIZCA para seleccionar"

            cv2.putText(frame, titulo, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        return frame

    def verificar_seleccion(self, punto_cursor, pellizco_activo, width, height, estado):
        if not pellizco_activo:
            self.esperar_soltar_pellizco = False
            self.resetear_progreso()
            return False

        if self.esperar_soltar_pellizco or punto_cursor is None or time.time() < self.tiempo_bloqueo_interno:
            self.resetear_progreso()
            return False
        
        zonas = self._calcular_zonas(width, height, estado)
        idx = self._detectar_zona_activa(punto_cursor, zonas)

        if idx is None:
            self.resetear_progreso()
            return False

        _, _, _, _, _, _, opt, _ = zonas[idx]
        clave_zona = (self.vista_actual, idx)

        if clave_zona == self.zona_actual_key:
            self.contador_frames += 1
        else:
            self.zona_actual_key = clave_zona
            self.contador_frames = 1

        if self.contador_frames < self.frames_confirmacion:
            return False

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
            self.esperar_soltar_pellizco = True
            self.tiempo_bloqueo_interno = time.time() + 0.25
            estado.reiniciar_timer_menu()
            return False

        elif opt_id == "sub_grosor":
            self.vista_actual = "GROSOR"
            self.esperar_soltar_pellizco = True
            self.tiempo_bloqueo_interno = time.time() + 0.25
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