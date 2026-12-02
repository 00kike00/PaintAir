import os
import time
import math
import threading
from datetime import datetime
from collections import deque
import cv2
import numpy as np
from vision.hand_tracker import HandTracker
from vision.head_tracker import HeadPoseTracker
from core.canva_manager import Canvas
from core.app_state import AppState, AppMode
from core.calibration import CalibrationManager
from core.shape_recognizer import ShapeRecognizer
from ui.menu_manager import MenuManager


class CameraStream:
    """Captura frames de cámara en un hilo separado para eliminar latencia de E/S y buffer."""
    def __init__(self, src=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps

        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._ret, self._frame = self.cap.read()
        self._running = self._ret
        self._thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        if self._running:
            self._thread.start()
        return self

    def _update(self):
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                self._running = False
                self._new_frame_event.set()
                break
            with self._lock:
                self._ret = ret
                self._frame = frame
            self._new_frame_event.set()

    def read(self, timeout=0.08):
        if not self._new_frame_event.wait(timeout=timeout) and not self._running:
            return False, None
        self._new_frame_event.clear()
        with self._lock:
            if not self._ret or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def is_opened(self):
        return self._running and self.cap.isOpened()

    def release(self):
        self._running = False
        self._new_frame_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self.cap.release()


def dibujar_barra_comandos_superior(img):
    """Dibuja la barra fija de comandos en la parte más alta de la ventana"""
    _, w, _ = img.shape
    cv2.rectangle(img, (0, 0), (w, 28), (18, 18, 18), -1)
    cv2.line(img, (0, 28), (w, 28), (70, 70, 70), 1)
    texto_comandos = (
        "COMANDOS:  [Z] Deshacer   |   [S] Guardar PNG   |   [X] Borrar area   |   "
        "[C] Limpiar todo   |   [G] Recentrar cabeza   |   [+/-] Grosor   |   [Q] Salir"
    )
    cv2.putText(img, texto_comandos, (16, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1, cv2.LINE_AA)


def dibujar_guia_post_calibracion(img, mano_dominante, segundos_restantes, duracion_total=3.0):
    """Muestra durante 3 segundos una tarjeta semitransparente con los gestos principales."""
    h, w, _ = img.shape
    mano_dom_txt = "DERECHA" if mano_dominante == "Right" else "IZQUIERDA"
    mano_menu_txt = "IZQUIERDA" if mano_dominante == "Right" else "DERECHA"
    dir_swipe_txt = "IZQUIERDA" if mano_dominante == "Right" else "DERECHA"

    box_w, box_h = 840, 320
    x1, y1 = (w - box_w) // 2, (h - box_h) // 2
    x2, y2 = x1 + box_w, y1 + box_h

    roi = img[y1:y2, x1:x2]
    fondo = np.full_like(roi, (22, 24, 30))
    cv2.addWeighted(fondo, 0.84, roi, 0.16, 0.0, dst=roi)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)

    cv2.putText(
        img,
        f"CALIBRACION COMPLETADA (Mano dominante: {mano_dom_txt})",
        (x1 + 32, y1 + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    lineas = [
        (f"1. ABRIR MENU: Muestra la palma abierta de tu mano {mano_menu_txt} frente a la camara.", (255, 255, 255)),
        ("2. ELEGIR OPCION: Cabeza + pellizco en menu principal; mano + pellizco en color/grosor.", (0, 255, 180)),
        (f"3. DIBUJAR / BORRAR / MOVER: Haz PELLIZCO con tu mano {mano_dom_txt} (manten 0.5s al dibujar).", (255, 255, 255)),
        (f"4. DESHACER Y BORRAR AREA: Barrido hacia la {dir_swipe_txt} = Deshacer | Pulgar abajo = Borrar area.", (210, 210, 210)),
    ]

    for idx, (texto, color) in enumerate(lineas):
        cv2.putText(
            img,
            texto,
            (x1 + 32, y1 + 98 + idx * 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            1,
            cv2.LINE_AA,
        )

    progreso = max(0.0, min(1.0, segundos_restantes / duracion_total))
    bx1, by1, bx2, by2 = x1 + 32, y2 - 36, x2 - 32, y2 - 22
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (70, 70, 80), -1)
    cv2.rectangle(img, (bx1, by1), (bx1 + int((bx2 - bx1) * progreso), by2), (0, 255, 255), -1)
    cv2.putText(
        img,
        f"Comenzando en {segundos_restantes:.1f}s...",
        (bx1, by1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def mostrar_pantalla_error_camara(titulo, detalle, lienzo=None, width=1280, height=720):
    """Muestra un aviso visual claro si falla la cámara y permite salvar el dibujo antes de cerrar."""
    pantalla = np.zeros((height, width, 3), dtype=np.uint8)
    pantalla[:] = (22, 22, 28)

    box_w, box_h = 780, 240
    x1, y1 = (width - box_w) // 2, (height - box_h) // 2
    cv2.rectangle(pantalla, (x1, y1), (x1 + box_w, y1 + box_h), (38, 38, 46), -1)
    cv2.rectangle(pantalla, (x1, y1), (x1 + box_w, y1 + box_h), (0, 0, 255), 2)

    cv2.putText(pantalla, titulo, (x1 + 35, y1 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 80, 255), 2, cv2.LINE_AA)
    cv2.putText(pantalla, detalle, (x1 + 35, y1 + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)

    puede_guardar = lienzo is not None and np.any(lienzo.alfa_lienzo)
    if puede_guardar:
        pie = "Pulsa [S] para guardar tu dibujo en PNG o [Q] / cualquier tecla para salir."
    else:
        pie = "Comprueba que la webcam no este bloqueada por otra app y pulsa una tecla para salir."
    cv2.putText(pantalla, pie, (x1 + 35, y1 + 165), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)

    while True:
        cv2.imshow("PaintAir", pantalla)
        key = cv2.waitKey(50) & 0xFF
        if key in (ord('s'), ord('S')) and puede_guardar:
            nombre = f"paintair_recuperado_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            ruta = os.path.join("exportaciones", nombre)
            if lienzo.exportar_png(ruta):
                cv2.putText(
                    pantalla,
                    f"Dibujo guardado en: {ruta}",
                    (x1 + 35, y1 + 205),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                puede_guardar = False
        elif key != 255:
            break


def main():
    cam = CameraStream(src=0, width=1280, height=720, fps=30).start()
    if not cam.is_opened():
        mostrar_pantalla_error_camara(
            "ERROR DE HARDWARE: CAMARA NO DETECTADA",
            "No se pudo abrir la webcam (indice 0). Verifica permisos de Windows o cierra otras apps.",
        )
        cam.release()
        cv2.destroyAllWindows()
        return

    width, height = cam.width, cam.height
    print(f"[CAMARA] Resolucion real: {width}x{height} @ {cam.fps:.0f} FPS")

    tracker = HandTracker()
    head_tracker = HeadPoseTracker(max_yaw=9.0, max_pitch=7.0)
    lienzo = Canvas(width=width, height=height, color_inicial=(1, 1, 1), grosor=12, max_historial=20)
    estado = AppState()
    calibrador = CalibrationManager(frames_confirmacion=40)
    menu = MenuManager(frames_confirmacion=10)

    # --- Parámetros de fluidez, retardo de inicio (0.5s) y tolerancia de trazo ---
    RETARDO_INICIO_DIBUJO = 0.5
    FRAMES_RECORTE_FINAL = 3
    MAX_FRAMES_GRACIA_TRAZO = 6
    FRAMES_CONFIRMAR_BORRADO_SEL = 18
    FRAMES_CONFIRMAR_MENU = 4
    frames_palma_menu = 0

    inicio_gesto_dibujo = None
    dibujo_activo = False
    borrado_activo = False
    frames_sin_pellizco = 0
    ultimo_punto_valido = None
    buffer_trazo = deque()
    puntos_trazo_actual = []

    # Contadores y refractancia para selección en dos pellizcos y arrastre
    frames_sin_pellizco_arrastre = 0
    frames_borrado_seleccion = 0
    tiempo_bloqueo_seleccion = 0.0

    # Aviso visual temporal en pantalla (tipo: 'info' | 'warn')
    mensaje_aviso = ""
    tipo_aviso = "info"
    tiempo_fin_aviso = 0.0
    ultimo_aviso_mano_incorrecta = 0.0
    DURACION_GUIA_INICIAL = 7.0
    guia_inicial_mostrada = False
    tiempo_fin_guia_inicial = 0.0

    def mostrar_aviso(texto, duracion=1.6, tipo="info"):
        nonlocal mensaje_aviso, tiempo_fin_aviso, tipo_aviso
        mensaje_aviso = texto
        tipo_aviso = tipo
        tiempo_fin_aviso = time.time() + duracion

    def dibujar_cursor_previo(img, pos, grosor, color, es_borrador=False):
        """Dibuja una bola semitransparente del tamaño real del pincel/borrador."""
        cx, cy = pos
        radio = max(3, grosor // 2)
        pad = radio + 3

        x1 = max(0, cx - pad)
        y1 = max(0, cy - pad)
        x2 = min(width, cx + pad + 1)
        y2 = min(height, cy + pad + 1)
        if x2 <= x1 or y2 <= y1:
            return

        color_relleno = (230, 230, 230) if es_borrador else color
        alpha = 0.32 if es_borrador else 0.45

        roi = img[y1:y2, x1:x2]
        overlay_roi = roi.copy()
        cv2.circle(overlay_roi, (cx - x1, cy - y1), radio, color_relleno, -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay_roi, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

        if es_borrador:
            color_borde = (255, 255, 255)
        else:
            luminancia = sum(color)
            color_borde = (220, 220, 220) if luminancia < 180 else (40, 40, 40)

        cv2.circle(img, (cx, cy), radio, color_borde, 1, lineType=cv2.LINE_AA)

    def finalizar_y_evaluar_trazo():
        """Evalúa si el trazo terminado es una primitiva y resetea el pipeline."""
        nonlocal inicio_gesto_dibujo, dibujo_activo, frames_sin_pellizco, ultimo_punto_valido
        if dibujo_activo and len(puntos_trazo_actual) >= 12:
            primitiva = ShapeRecognizer.reconocer_primitiva(puntos_trazo_actual)
            if primitiva is not None:
                lienzo.reemplazar_ultimo_trazo_con_primitiva(primitiva)
                mostrar_aviso(f"FORMA AJUSTADA: {primitiva['tipo']}", tipo="info")

        inicio_gesto_dibujo = None
        dibujo_activo = False
        frames_sin_pellizco = 0
        ultimo_punto_valido = None
        buffer_trazo.clear()
        puntos_trazo_actual.clear()
        lienzo.reset_posicion()
        tracker.resetear_swipe()

    def cancelar_pipeline_dibujo():
        nonlocal inicio_gesto_dibujo, dibujo_activo, frames_sin_pellizco, ultimo_punto_valido
        inicio_gesto_dibujo = None
        dibujo_activo = False
        frames_sin_pellizco = 0
        ultimo_punto_valido = None
        buffer_trazo.clear()
        puntos_trazo_actual.clear()
        lienzo.reset_posicion()

    desconexion_camara = False
    latencias_lienzo = []
    latencias_menu = []

    try:
        while cam.is_opened():
            ret, frame = cam.read()
            if not ret:
                desconexion_camara = True
                break

            t_inicio_frame = time.perf_counter()

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = tracker.procesar_frame(frame, frame_rgb=frame_rgb)

            # -------------------------------------------------------------
            # FASE 1: CALIBRACIÓN
            # -------------------------------------------------------------
            if estado.modo_actual == AppMode.CALIBRATING:
                frame_salida = calibrador.procesar(
                    frame, tracker, estado, head_tracker=head_tracker, frame_rgb=frame_rgb
                )
                dibujar_barra_comandos_superior(frame_salida)

            # -------------------------------------------------------------
            # FASE 2: EJECUCIÓN PRINCIPAL
            # -------------------------------------------------------------
            else:
                if not guia_inicial_mostrada:
                    guia_inicial_mostrada = True
                    tiempo_fin_guia_inicial = time.time() + DURACION_GUIA_INICIAL
                    estado.activar_refractario(DURACION_GUIA_INICIAL)

                en_guia_inicial = time.time() < tiempo_fin_guia_inicial
                pos_cursor_dominante = None
                pellizco_dominante = False
                pellizco_no_dominante = False
                palma_menu_detectada = False
                pulgar_abajo_dominante = False
                pos_pulgar_dominante = None
                swipe_deshacer_detectado = False
                indicador_inicio_dibujo = None
                indicador_borrador = None

                manos_vistas = set()

                if results and results.multi_hand_landmarks:
                    for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                        mano_detectada = tracker.obtener_etiqueta_mano(idx)
                        if mano_detectada:
                            manos_vistas.add(mano_detectada)

                        # Mano NO dominante -> Abrir menú (y detectar si intenta pellizcar por error)
                        if mano_detectada != estado.mano_dominante:
                            if tracker.es_palma_abierta(hand_lms, mano_detectada, umbral_normal=0.60):
                                palma_menu_detectada = True
                            else:
                                pellizco_nd, _ = tracker.detectar_pellizco(
                                    frame, hand_lms, etiqueta_mano=mano_detectada
                                )
                                if pellizco_nd:
                                    pellizco_no_dominante = True

                        # Mano DOMINANTE -> Todas las acciones (cursor, pellizco, borrar área, deshacer)
                        elif mano_detectada == estado.mano_dominante:
                            pellizco_dominante, pos_cursor_dominante = tracker.detectar_pellizco(
                                frame, hand_lms, etiqueta_mano=mano_detectada
                            )
                            if tracker.detectar_pulgar_abajo(
                                frame, hand_lms, mano_detectada, mano_objetivo=estado.mano_dominante
                            ):
                                pulgar_abajo_dominante = True
                                pos_pulgar_dominante = tracker.obtener_coordenadas_punto(frame, hand_lms, 4)

                            if not estado.menu_abierto and not estado.en_periodo_refractario():
                                if tracker.detectar_swipe_deshacer(
                                    frame, hand_lms, estado.mano_dominante, pellizco_dominante
                                ):
                                    swipe_deshacer_detectado = True

                for etiqueta in ("Left", "Right"):
                    if etiqueta not in manos_vistas:
                        tracker.resetear_filtros(etiqueta)

                # Aviso si intenta accionar con la mano no dominante
                if (
                    pellizco_no_dominante
                    and not pellizco_dominante
                    and not estado.menu_abierto
                    and (time.time() - ultimo_aviso_mano_incorrecta) > 2.5
                ):
                    mano_txt = "DERECHA" if estado.mano_dominante == "Right" else "IZQUIERDA"
                    mostrar_aviso(f"USA TU MANO DOMINANTE ({mano_txt}) PARA ACCIONES", duracion=1.8, tipo="warn")
                    ultimo_aviso_mano_incorrecta = time.time()

                # --- Gestión de apertura del menú ---
                accion_dominante_en_curso = (
                    dibujo_activo
                    or borrado_activo
                    or lienzo.arrastrando
                    or (estado.punto_inicio_seleccion is not None)
                    or (inicio_gesto_dibujo is not None)
                )

                if not estado.menu_abierto:
                    if (
                        palma_menu_detectada
                        and not accion_dominante_en_curso
                        and not estado.en_periodo_refractario()
                    ):
                        frames_palma_menu += 1
                        if frames_palma_menu >= FRAMES_CONFIRMAR_MENU:
                            frames_palma_menu = 0
                            menu.resetear_a_principal()
                            head_tracker.resetear_filtros()
                            tracker.resetear_swipe()
                            estado.abrir_menu()
                    else:
                        frames_palma_menu = 0
                else:
                    frames_palma_menu = 0

                # --- Bloqueo por menú abierto o periodo refractario ---
                en_refractario = estado.en_periodo_refractario()
                guia_seleccion_activa = None

                if estado.menu_abierto or en_refractario:
                    cancelar_pipeline_dibujo()
                    tracker.resetear_swipe()
                    borrado_activo = False
                    frames_borrado_seleccion = 0
                    if estado.menu_abierto:
                        estado.punto_inicio_seleccion = None
                        estado.punto_fin_seleccion = None
                else:
                    # --- Gesto Deshacer (Barrido mano dominante hacia el lado contrario) ---
                    if (
                        swipe_deshacer_detectado
                        and not dibujo_activo
                        and not borrado_activo
                        and not lienzo.arrastrando
                    ):
                        if lienzo.deshacer():
                            estado.limpiar_seleccion()
                            estado.activar_refractario(0.8)
                            mostrar_aviso("DESHECHO", tipo="info")
                        else:
                            estado.activar_refractario(0.5)
                            mostrar_aviso("NADA QUE DESHACER", tipo="warn")

                    # --- Borrado de área seleccionada con pulgar abajo (mano dominante) ---
                    if lienzo.area_coords is not None and pulgar_abajo_dominante:
                        frames_borrado_seleccion += 1
                        if frames_borrado_seleccion >= FRAMES_CONFIRMAR_BORRADO_SEL:
                            lienzo.borrar_area_seleccionada()
                            estado.limpiar_seleccion()
                            frames_borrado_seleccion = 0
                            estado.activar_refractario(0.6)
                            mostrar_aviso("AREA ELIMINADA", tipo="info")
                    else:
                        frames_borrado_seleccion = max(0, frames_borrado_seleccion - 2)

                    # MODO DIBUJO
                    if estado.modo_actual == AppMode.DRAWING:
                        borrado_activo = False
                        if pellizco_dominante and pos_cursor_dominante is not None:
                            frames_sin_pellizco = 0
                            tracker.resetear_swipe()

                            if not dibujo_activo:
                                if inicio_gesto_dibujo is None:
                                    inicio_gesto_dibujo = time.time()

                                transcurrido = time.time() - inicio_gesto_dibujo
                                if transcurrido < RETARDO_INICIO_DIBUJO:
                                    angulo = int((transcurrido / RETARDO_INICIO_DIBUJO) * 360)
                                    indicador_inicio_dibujo = (pos_cursor_dominante, angulo)
                                else:
                                    lienzo.guardar_estado()
                                    dibujo_activo = True
                                    ultimo_punto_valido = pos_cursor_dominante
                                    buffer_trazo.append(pos_cursor_dominante)
                            else:
                                dist_mov = math.hypot(
                                    pos_cursor_dominante[0] - ultimo_punto_valido[0],
                                    pos_cursor_dominante[1] - ultimo_punto_valido[1],
                                )
                                if dist_mov >= 2.5:
                                    pt_suave = (
                                        int(round(0.35 * ultimo_punto_valido[0] + 0.65 * pos_cursor_dominante[0])),
                                        int(round(0.35 * ultimo_punto_valido[1] + 0.65 * pos_cursor_dominante[1])),
                                    )
                                    ultimo_punto_valido = pt_suave
                                    buffer_trazo.append(pt_suave)

                                    lienzo.color = estado.color_actual
                                    lienzo.grosor = estado.grosor
                                    while len(buffer_trazo) > FRAMES_RECORTE_FINAL:
                                        pt_confirmado = buffer_trazo.popleft()
                                        lienzo.dibujar(pt_confirmado[0], pt_confirmado[1])
                                        puntos_trazo_actual.append(pt_confirmado)

                        else:
                            if dibujo_activo:
                                frames_sin_pellizco += 1
                                if estado.mano_dominante not in manos_vistas:
                                    mostrar_aviso("MANO PERDIDA - RECOLOCA LA MANO", duracion=0.8, tipo="warn")
                                if frames_sin_pellizco > MAX_FRAMES_GRACIA_TRAZO:
                                    finalizar_y_evaluar_trazo()
                            else:
                                cancelar_pipeline_dibujo()

                    # MODO BORRADO
                    elif estado.modo_actual == AppMode.ERASING:
                        cancelar_pipeline_dibujo()
                        if pellizco_dominante and pos_cursor_dominante is not None:
                            tracker.resetear_swipe()
                            if not borrado_activo:
                                lienzo.guardar_estado()
                                borrado_activo = True
                            indicador_borrador = (pos_cursor_dominante, max(4, estado.grosor // 2))
                            lienzo.grosor = estado.grosor
                            lienzo.borrar(pos_cursor_dominante[0], pos_cursor_dominante[1])
                        else:
                            if borrado_activo:
                                tracker.resetear_swipe()
                            borrado_activo = False
                            lienzo.reset_posicion()

                    # MODO SELECCIÓN DE ÁREA (2 pellizcos para encuadrar; mantener pellizco dentro para arrastrar)
                    elif estado.modo_actual == AppMode.SELECTING:
                        cancelar_pipeline_dibujo()
                        borrado_activo = False
                        if not pulgar_abajo_dominante:
                            ahora_sel = time.time()

                            # Arrastrar selección existente (manteniendo pellizco)
                            if lienzo.arrastrando:
                                tracker.resetear_swipe()
                                if pellizco_dominante and pos_cursor_dominante is not None:
                                    frames_sin_pellizco_arrastre = 0
                                    lienzo.actualizar_arrastre(pos_cursor_dominante[0], pos_cursor_dominante[1])
                                else:
                                    frames_sin_pellizco_arrastre += 1
                                    if estado.mano_dominante not in manos_vistas:
                                        mostrar_aviso("MANO PERDIDA - RECOLOCA LA MANO", duracion=0.8, tipo="warn")
                                    if frames_sin_pellizco_arrastre > MAX_FRAMES_GRACIA_TRAZO:
                                        lienzo.finalizar_arrastre()
                                        estado.area_seleccionada = lienzo.area_coords
                                        frames_sin_pellizco_arrastre = 0

                            # Primera esquina ya fijada -> mover libremente y cerrar con 2.º pellizco
                            elif estado.punto_inicio_seleccion is not None:
                                if pos_cursor_dominante is not None:
                                    estado.punto_fin_seleccion = pos_cursor_dominante
                                guia_seleccion_activa = (estado.punto_inicio_seleccion, estado.punto_fin_seleccion)

                                if (
                                    pellizco_dominante
                                    and pos_cursor_dominante is not None
                                    and ahora_sel >= tiempo_bloqueo_seleccion
                                ):
                                    coords = lienzo.seleccionar_area(
                                        estado.punto_inicio_seleccion, pos_cursor_dominante
                                    )
                                    if coords is None:
                                        mostrar_aviso("AREA DEMASIADO PEQUENA", duracion=1.2, tipo="warn")
                                    else:
                                        mostrar_aviso("AREA LISTA (PELLIZCA DENTRO PARA MOVER)", duracion=1.4, tipo="info")
                                    estado.area_seleccionada = coords
                                    estado.punto_inicio_seleccion = None
                                    estado.punto_fin_seleccion = None
                                    guia_seleccion_activa = None
                                    tiempo_bloqueo_seleccion = ahora_sel + 0.50
                                    tracker.resetear_swipe()

                            # Esperando acción: pellizco dentro = arrastrar | pellizco fuera = 1.ª esquina
                            else:
                                if (
                                    pellizco_dominante
                                    and pos_cursor_dominante is not None
                                    and ahora_sel >= tiempo_bloqueo_seleccion
                                ):
                                    tracker.resetear_swipe()
                                    if lienzo.punto_dentro_seleccion(pos_cursor_dominante[0], pos_cursor_dominante[1]):
                                        lienzo.iniciar_arrastre(pos_cursor_dominante[0], pos_cursor_dominante[1])
                                        frames_sin_pellizco_arrastre = 0
                                    else:
                                        lienzo.deseleccionar()
                                        estado.area_seleccionada = None
                                        estado.punto_inicio_seleccion = pos_cursor_dominante
                                        estado.punto_fin_seleccion = pos_cursor_dominante
                                        guia_seleccion_activa = (estado.punto_inicio_seleccion, estado.punto_fin_seleccion)
                                        tiempo_bloqueo_seleccion = ahora_sel + 0.45
                                        mostrar_aviso("ESQUINA 1 FIJADA - PELLIZCA PARA CERRAR AREA", duracion=1.4, tipo="info")

                # Procesar cabeza solo en el menú principal (en color/grosor se apunta con la mano)
                usar_cabeza_menu = estado.menu_abierto and (menu.vista_actual == "PRINCIPAL")
                pos_cabeza = head_tracker.procesar(frame, frame_rgb=frame_rgb) if usar_cabeza_menu else None
                tracker.dibujar_puntos(frame)

                # --- Fusionar lienzo con cámara ---
                frame_salida = lienzo.fusionar(frame)

                # Bola de previsualización del trazo/borrador
                if (
                    not estado.menu_abierto
                    and not en_refractario
                    and pos_cursor_dominante is not None
                    and not pulgar_abajo_dominante
                ):
                    if estado.modo_actual == AppMode.DRAWING and not dibujo_activo:
                        dibujar_cursor_previo(
                            frame_salida, pos_cursor_dominante, estado.grosor, estado.color_actual, es_borrador=False
                        )
                    elif estado.modo_actual == AppMode.ERASING and not borrado_activo:
                        dibujar_cursor_previo(
                            frame_salida, pos_cursor_dominante, estado.grosor, estado.color_actual, es_borrador=True
                        )

                # Indicadores HUD sobre `frame_salida`
                if indicador_inicio_dibujo is not None:
                    radio_anillo = max(14, (estado.grosor // 2) + 6)
                    cv2.ellipse(
                        frame_salida,
                        indicador_inicio_dibujo[0],
                        (radio_anillo, radio_anillo),
                        -90,
                        0,
                        indicador_inicio_dibujo[1],
                        (0, 255, 255),
                        3,
                        lineType=cv2.LINE_AA,
                    )

                if indicador_borrador is not None:
                    cv2.circle(frame_salida, indicador_borrador[0], indicador_borrador[1], (255, 255, 255), 2)

                if guia_seleccion_activa is not None:
                    lienzo.dibujar_guia_seleccion(frame_salida, guia_seleccion_activa[0], guia_seleccion_activa[1])

                if frames_borrado_seleccion > 0 and lienzo.area_coords is not None:
                    progreso = min(1.0, frames_borrado_seleccion / FRAMES_CONFIRMAR_BORRADO_SEL)
                    if pos_pulgar_dominante is not None:
                        cv2.ellipse(frame_salida, pos_pulgar_dominante, (24, 24), -90, 0, int(progreso * 360), (0, 0, 255), 4)
                    x1, y1, x2, y2 = lienzo.area_coords
                    cv2.rectangle(frame_salida, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(
                        frame_salida,
                        f"BORRANDO ({int(progreso * 100)}%)",
                        (x1, max(38, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

                if dibujo_activo and len(buffer_trazo) > 0:
                    cv2.circle(frame_salida, buffer_trazo[-1], max(3, estado.grosor // 2), estado.color_actual, cv2.FILLED)

                # --- Barra superior permanente de comandos ---
                dibujar_barra_comandos_superior(frame_salida)
                if en_guia_inicial:
                    dibujar_guia_post_calibracion(
                        frame_salida,
                        estado.mano_dominante,
                        tiempo_fin_guia_inicial - time.time(),
                        DURACION_GUIA_INICIAL,
                    )

                # --- Renderizar menú si está abierto ---
                if estado.menu_abierto:
                    if menu.vista_actual == "PRINCIPAL":
                        usando_fallback_mano = (pos_cabeza is None and pos_cursor_dominante is not None)
                        cursor_menu = pos_cabeza if pos_cabeza is not None else pos_cursor_dominante
                    else:
                        usando_fallback_mano = False
                        cursor_menu = pos_cursor_dominante

                    menu.verificar_seleccion(cursor_menu, pellizco_dominante, width, height, estado)

                    if estado.menu_abierto and estado.tiempo_restante_menu() <= 0.0 and not menu.esta_seleccionando():
                        menu.resetear_progreso()
                        estado.cerrar_menu(activar_refractario=True)

                    if estado.menu_abierto:
                        frame_salida = menu.dibujar_menu(
                            frame_salida,
                            pos_cursor=cursor_menu,
                            estado=estado,
                            usando_fallback_mano=usando_fallback_mano,
                        )
                        if cursor_menu is not None:
                            color_cursor = (0, 255, 0) if pellizco_dominante else (0, 255, 255)
                            cv2.circle(frame_salida, cursor_menu, 14, color_cursor, 2)
                            cv2.circle(frame_salida, cursor_menu, 4, color_cursor, cv2.FILLED)

                # --- Banner de estado y notificaciones debajo de la barra superior ---
                if not estado.menu_abierto:
                    if en_refractario:
                        txt_estado = "ESPERA..."
                        color_banner = (0, 165, 255)
                    else:
                        dir_swipe = "izquierda" if estado.mano_dominante == "Right" else "derecha"
                        txt_estado = (
                            f"Modo: {estado.modo_actual.name} | Grosor: {estado.grosor}px | "
                            f"Historial: {len(lienzo.historial)} (barrido hacia {dir_swipe} = deshacer)"
                            f"(pulgar hacia abajo = borrar selección)"
                        )
                        color_banner = (0, 255, 0)
                    cv2.putText(frame_salida, txt_estado, (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color_banner, 2, cv2.LINE_AA)

                    if time.time() < tiempo_fin_aviso and mensaje_aviso:
                        color_aviso = (0, 140, 255) if tipo_aviso == "warn" else (0, 255, 255)
                        cv2.putText(
                            frame_salida,
                            mensaje_aviso,
                            (20, 84),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.62,
                            color_aviso,
                            2,
                            cv2.LINE_AA,
                        )

            cv2.imshow("PaintAir", frame_salida)

            if estado.modo_actual != AppMode.CALIBRATING:
                dt_ms = (time.perf_counter() - t_inicio_frame) * 1000.0
                if estado.menu_abierto:
                    latencias_menu.append(dt_ms)
                else:
                    latencias_lienzo.append(dt_ms)

            if cv2.getWindowProperty("PaintAir", cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key in (ord('z'), ord('Z')):
                cancelar_pipeline_dibujo()
                if lienzo.deshacer():
                    estado.limpiar_seleccion()
                    mostrar_aviso("DESHECHO", tipo="info")
                else:
                    mostrar_aviso("NADA QUE DESHACER", tipo="warn")
            elif key in (ord('s'), ord('S')):
                nombre_archivo = f"paintair_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                ruta_salida = os.path.join("exportaciones", nombre_archivo)
                if lienzo.exportar_png(ruta_salida):
                    mostrar_aviso(f"GUARDADO: {nombre_archivo}", tipo="info")
                else:
                    mostrar_aviso("LIENZO VACIO - NADA QUE GUARDAR", tipo="warn")
            elif key in (ord('c'), ord('C')):
                cancelar_pipeline_dibujo()
                if lienzo.limpiar_todo():
                    estado.limpiar_seleccion()
                    mostrar_aviso("LIENZO LIMPIADO", tipo="info")
                else:
                    mostrar_aviso("EL LIENZO YA ESTA VACIO", tipo="warn")
            elif key in (ord('g'), ord('G')):
                if head_tracker.recentrar_ahora(frame, frame_rgb=frame_rgb):
                    mostrar_aviso("CABEZA RECENTRADA", tipo="info")
                else:
                    mostrar_aviso("NO SE DETECTA ROSTRO PARA RECENTRAR", tipo="warn")
            elif key in (ord('x'), ord('X')):
                if lienzo.borrar_area_seleccionada():
                    estado.limpiar_seleccion()
                    mostrar_aviso("AREA ELIMINADA", tipo="info")
                else:
                    mostrar_aviso("NO HAY AREA SELECCIONADA", tipo="warn")
            elif key == ord('+'):
                estado.cambiar_grosor(3)
                mostrar_aviso(f"GROSOR: {estado.grosor} px", duracion=1.0, tipo="info")
            elif key == ord('-'):
                estado.cambiar_grosor(-3)
                mostrar_aviso(f"GROSOR: {estado.grosor} px", duracion=1.0, tipo="info")

        if desconexion_camara:
            mostrar_pantalla_error_camara(
                "CONEXION CON LA CAMARA PERDIDA",
                "Se interrumpio la senal de video durante la ejecucion.",
                lienzo=lienzo,
                width=width,
                height=height,
            )
    finally:
        cam.release()
        cv2.destroyAllWindows()
        for modo, datos in [("Lienzo activo", latencias_lienzo), ("Menu abierto", latencias_menu)]:
            if datos:
                arr = np.array(datos)
                print(
                    f"[LATENCIA] {modo}: media={arr.mean():.2f} ms | "
                    f"p95={np.percentile(arr, 95):.2f} ms | "
                    f"capacidad_cpu={1000.0 / arr.mean():.1f} FPS"
                )


if __name__ == "__main__":
    main()