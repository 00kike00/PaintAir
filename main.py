import time
from collections import deque
import cv2
from vision.hand_tracker import HandTracker
from core.canva_manager import Canvas
from core.app_state import AppState, AppMode
from core.calibration import CalibrationManager
from ui.menu_manager import MenuManager


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracker = HandTracker()
    lienzo = Canvas(width=width, height=height, color_inicial=(1, 1, 1), grosor=12)
    estado = AppState()
    calibrador = CalibrationManager(frames_confirmacion=40)
    menu = MenuManager(frames_confirmacion=20)

    # --- Parámetros de fluidez, retardo de inicio (0.5s) y recorte final (3 frames) ---
    RETARDO_INICIO_DIBUJO = 0.5
    FRAMES_RECORTE_FINAL = 3
    FRAMES_CONFIRMAR_BORRADO_SEL = 18

    inicio_gesto_dibujo = None
    dibujo_activo = False
    frames_sin_pellizco = 0
    ultimo_punto_valido = None
    velocidad_previa = (0, 0)
    buffer_trazo = deque()

    # Contadores para arrastre y borrado por pulgar abajo derecho
    frames_sin_pellizco_arrastre = 0
    frames_borrado_seleccion = 0

    def resetear_pipeline_dibujo():
        nonlocal inicio_gesto_dibujo, dibujo_activo, frames_sin_pellizco, ultimo_punto_valido, velocidad_previa
        inicio_gesto_dibujo = None
        dibujo_activo = False
        frames_sin_pellizco = 0
        ultimo_punto_valido = None
        velocidad_previa = (0, 0)
        buffer_trazo.clear()
        lienzo.reset_posicion()

    print("=== PaintAir Listo ===")
    print("Teclas: 'c' limpiar | 'x' borrar area seleccionada | '+'/'-' grosor | 'q' salir")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        results = tracker.procesar_frame(frame)

        # -------------------------------------------------------------
        # FASE 1: CALIBRACIÓN
        # -------------------------------------------------------------
        if estado.modo_actual == AppMode.CALIBRATING:
            frame_salida = calibrador.procesar(frame, tracker, estado)

        # -------------------------------------------------------------
        # FASE 2: EJECUCIÓN PRINCIPAL
        # -------------------------------------------------------------
        else:
            pos_cursor_dominante = None
            pellizco_dominante = False
            palma_menu_detectada = False
            pulgar_abajo_derecha = False
            pos_pulgar_derecha = None

            manos_vistas = set()

            if results and results.multi_hand_landmarks:
                for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                    mano_detectada = tracker.obtener_etiqueta_mano(idx)
                    if mano_detectada:
                        manos_vistas.add(mano_detectada)
                    tracker.dibujar_puntos(frame)

                    # Detectar gesto de borrado de selección exclusivamente con la mano DERECHA
                    if mano_detectada == "Right":
                        if tracker.detectar_pulgar_abajo_derecha(frame, hand_lms, mano_detectada):
                            pulgar_abajo_derecha = True
                            pos_pulgar_derecha = tracker.obtener_coordenadas_punto(frame, hand_lms, 4)

                    # Mano no dominante: activa el menú mediante producto vectorial de la palma
                    if mano_detectada != estado.mano_dominante:
                        if tracker.es_palma_abierta(hand_lms, mano_detectada, umbral_normal=0.60):
                            palma_menu_detectada = True

                    # Mano dominante: cursor / gesto de acción
                    elif mano_detectada == estado.mano_dominante:
                        pellizco_dominante, pos_cursor_dominante = tracker.detectar_pellizco(
                            frame, hand_lms, etiqueta_mano=mano_detectada
                        )

            for etiqueta in ("Left", "Right"):
                if etiqueta not in manos_vistas:
                    tracker.resetear_filtros(etiqueta)

            # --- Gestión de apertura del menú ---
            if not estado.menu_abierto:
                if palma_menu_detectada and not estado.en_periodo_refractario():
                    resetear_pipeline_dibujo()
                    if lienzo.arrastrando:
                        lienzo.finalizar_arrastre()
                    menu.resetear_a_principal()
                    estado.abrir_menu()

            # --- Bloqueo por menú abierto o periodo refractario (1.0s) ---
            en_refractario = estado.en_periodo_refractario()
            guia_seleccion_activa = None

            if estado.menu_abierto or en_refractario:
                resetear_pipeline_dibujo()
                frames_borrado_seleccion = 0
            else:
                # --- Borrado de área seleccionada con pulgar abajo (mano derecha) ---
                if lienzo.area_coords is not None and pulgar_abajo_derecha:
                    frames_borrado_seleccion += 1
                    if frames_borrado_seleccion >= FRAMES_CONFIRMAR_BORRADO_SEL:
                        lienzo.borrar_area_seleccionada()
                        estado.limpiar_seleccion()
                        frames_borrado_seleccion = 0
                        estado.activar_refractario(0.6)
                        print("[SELECCION] Area eliminada con gesto de pulgar abajo derecho")
                else:
                    frames_borrado_seleccion = max(0, frames_borrado_seleccion - 2)

                # MODO DIBUJO
                if estado.modo_actual == AppMode.DRAWING:
                    if pellizco_dominante and pos_cursor_dominante is not None:
                        frames_sin_pellizco = 0

                        if not dibujo_activo:
                            if inicio_gesto_dibujo is None:
                                inicio_gesto_dibujo = time.time()

                            transcurrido = time.time() - inicio_gesto_dibujo
                            if transcurrido < RETARDO_INICIO_DIBUJO:
                                angulo = int((transcurrido / RETARDO_INICIO_DIBUJO) * 360)
                                cv2.ellipse(frame, pos_cursor_dominante, (16, 16), -90, 0, angulo, (0, 255, 255), 3)
                            else:
                                dibujo_activo = True
                                ultimo_punto_valido = pos_cursor_dominante
                                velocidad_previa = (0, 0)
                                buffer_trazo.append(pos_cursor_dominante)
                        else:
                            if ultimo_punto_valido is not None:
                                velocidad_previa = (
                                    pos_cursor_dominante[0] - ultimo_punto_valido[0],
                                    pos_cursor_dominante[1] - ultimo_punto_valido[1],
                                )
                            ultimo_punto_valido = pos_cursor_dominante
                            buffer_trazo.append(pos_cursor_dominante)

                            lienzo.color = estado.color_actual
                            lienzo.grosor = estado.grosor
                            while len(buffer_trazo) > FRAMES_RECORTE_FINAL:
                                pt_confirmado = buffer_trazo.popleft()
                                lienzo.dibujar(pt_confirmado[0], pt_confirmado[1])

                    else:
                        if dibujo_activo:
                            frames_sin_pellizco += 1
                            if frames_sin_pellizco <= 2 and ultimo_punto_valido is not None:
                                if pos_cursor_dominante is not None:
                                    pt_interp = (
                                        (ultimo_punto_valido[0] + pos_cursor_dominante[0]) // 2,
                                        (ultimo_punto_valido[1] + pos_cursor_dominante[1]) // 2,
                                    )
                                else:
                                    pt_interp = (
                                        max(0, min(width - 1, ultimo_punto_valido[0] + int(velocidad_previa[0] * 0.5))),
                                        max(0, min(height - 1, ultimo_punto_valido[1] + int(velocidad_previa[1] * 0.5))),
                                    )
                                ultimo_punto_valido = pt_interp
                                buffer_trazo.append(pt_interp)

                                lienzo.color = estado.color_actual
                                lienzo.grosor = estado.grosor
                                while len(buffer_trazo) > FRAMES_RECORTE_FINAL:
                                    pt_confirmado = buffer_trazo.popleft()
                                    lienzo.dibujar(pt_confirmado[0], pt_confirmado[1])
                            else:
                                resetear_pipeline_dibujo()
                        else:
                            resetear_pipeline_dibujo()

                # MODO BORRADO
                elif estado.modo_actual == AppMode.ERASING:
                    resetear_pipeline_dibujo()
                    if pellizco_dominante and pos_cursor_dominante is not None:
                        cv2.circle(frame, pos_cursor_dominante, estado.grosor // 2, (255, 255, 255), 2)
                        lienzo.grosor = estado.grosor
                        lienzo.borrar(pos_cursor_dominante[0], pos_cursor_dominante[1])
                    else:
                        lienzo.reset_posicion()

                # MODO SELECCIÓN DE ÁREA (Definir rectángulo o arrastrar selección existente)
                elif estado.modo_actual == AppMode.SELECTING:
                    resetear_pipeline_dibujo()
                    if not pulgar_abajo_derecha:
                        if lienzo.arrastrando:
                            if pellizco_dominante and pos_cursor_dominante is not None:
                                frames_sin_pellizco_arrastre = 0
                                lienzo.actualizar_arrastre(pos_cursor_dominante[0], pos_cursor_dominante[1])
                            else:
                                frames_sin_pellizco_arrastre += 1
                                if frames_sin_pellizco_arrastre > 2:
                                    lienzo.finalizar_arrastre()
                                    estado.area_seleccionada = lienzo.area_coords
                                    frames_sin_pellizco_arrastre = 0
                        else:
                            if pellizco_dominante and pos_cursor_dominante is not None:
                                if (
                                    estado.punto_inicio_seleccion is None
                                    and lienzo.punto_dentro_seleccion(pos_cursor_dominante[0], pos_cursor_dominante[1])
                                ):
                                    # Pellizco dentro de una selección activa -> iniciar arrastre
                                    lienzo.iniciar_arrastre(pos_cursor_dominante[0], pos_cursor_dominante[1])
                                    frames_sin_pellizco_arrastre = 0
                                else:
                                    # Pellizco fuera -> dibujar nueva selección
                                    if estado.punto_inicio_seleccion is None:
                                        estado.punto_inicio_seleccion = pos_cursor_dominante
                                        lienzo.deseleccionar()
                                    estado.punto_fin_seleccion = pos_cursor_dominante
                                    guia_seleccion_activa = (estado.punto_inicio_seleccion, estado.punto_fin_seleccion)
                            else:
                                if estado.punto_inicio_seleccion is not None:
                                    coords = lienzo.seleccionar_area(
                                        estado.punto_inicio_seleccion, estado.punto_fin_seleccion
                                    )
                                    estado.area_seleccionada = coords
                                    estado.punto_inicio_seleccion = None
                                    estado.punto_fin_seleccion = None

            # --- Fusionar lienzo con cámara ---
            frame_salida = lienzo.fusionar(frame)

            # Dibujar guía de arrastre de selección POR ENCIMA del lienzo fusionado
            if guia_seleccion_activa is not None:
                lienzo.dibujar_guia_seleccion(frame_salida, guia_seleccion_activa[0], guia_seleccion_activa[1])

            # Indicador visual de progreso cuando se mantiene el pulgar abajo derecho para borrar
            if frames_borrado_seleccion > 0 and lienzo.area_coords is not None:
                progreso = min(1.0, frames_borrado_seleccion / FRAMES_CONFIRMAR_BORRADO_SEL)
                if pos_pulgar_derecha is not None:
                    cv2.ellipse(frame_salida, pos_pulgar_derecha, (24, 24), -90, 0, int(progreso * 360), (0, 0, 255), 4)
                x1, y1, x2, y2 = lienzo.area_coords
                cv2.rectangle(frame_salida, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(
                    frame_salida,
                    f"BORRANDO ({int(progreso * 100)}%)",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            # Previsualizar puntos pendientes en el buffer
            if dibujo_activo and len(buffer_trazo) > 0:
                cv2.circle(frame_salida, buffer_trazo[-1], max(3, estado.grosor // 2), estado.color_actual, cv2.FILLED)

            # --- Renderizar menú si está abierto ---
            if estado.menu_abierto:
                menu.verificar_seleccion(pos_cursor_dominante, pellizco_dominante, width, height, estado)

                if estado.menu_abierto and estado.tiempo_restante_menu() <= 0.0 and not menu.esta_seleccionando():
                    menu.resetear_progreso()
                    estado.cerrar_menu(activar_refractario=True)

                if estado.menu_abierto:
                    frame_salida = menu.dibujar_menu(frame_salida, pos_cursor=pos_cursor_dominante, estado=estado)
                    if pos_cursor_dominante is not None:
                        color_cursor = (0, 255, 0) if pellizco_dominante else (0, 255, 255)
                        cv2.circle(frame_salida, pos_cursor_dominante, 10, color_cursor, cv2.FILLED)

            # --- Banner superior ---
            if not estado.menu_abierto:
                if en_refractario:
                    txt_estado = "ESPERA (1s)..."
                    color_banner = (0, 165, 255)
                else:
                    txt_estado = f"Modo: {estado.modo_actual.name} | Grosor: {estado.grosor}px | Palma no dom. para menu"
                    color_banner = (0, 255, 0)
                cv2.putText(frame_salida, txt_estado, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_banner, 2)

        cv2.imshow("PaintAir", frame_salida)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            resetear_pipeline_dibujo()
            lienzo.limpiar_todo()
            estado.limpiar_seleccion()
        elif key == ord('x'):
            lienzo.borrar_area_seleccionada()
            estado.limpiar_seleccion()
        elif key == ord('+'):
            estado.cambiar_grosor(3)
        elif key == ord('-'):
            estado.cambiar_grosor(-3)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()