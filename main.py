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

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracker = HandTracker()
    lienzo = Canvas(width=width, height=height, color_inicial=(1, 1, 1), grosor=12)
    estado = AppState()
    calibrador = CalibrationManager(frames_confirmacion=40)
    menu = MenuManager()

    # --- Variables de fluidez, retardo de inicio (0.5s) y recorte final (3 frames) ---
    RETARDO_INICIO_DIBUJO = 0.5   # Segundos sosteniendo el pellizco antes de pintar
    FRAMES_RECORTE_FINAL = 3      # Últimos frames descartados al soltar para evitar trazos no deseados

    inicio_gesto_dibujo = None
    dibujo_activo = False
    frames_sin_pellizco = 0
    ultimo_punto_valido = None
    velocidad_previa = (0, 0)
    buffer_trazo = deque()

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

            if results and results.multi_hand_landmarks:
                for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                    mano_detectada = tracker.obtener_etiqueta_mano(idx)
                    tracker.dibujar_puntos(frame)

                    # Mano no dominante: activa el menú mediante producto vectorial de la palma
                    if mano_detectada != estado.mano_dominante:
                        if tracker.es_palma_abierta(hand_lms, mano_detectada, umbral_normal=0.65):
                            palma_menu_detectada = True

                    # Mano dominante: cursor / gesto de acción
                    elif mano_detectada == estado.mano_dominante:
                        pellizco_dominante, pos_cursor_dominante = tracker.detectar_pellizco(frame, hand_lms)

            # --- Gestión de apertura/cierre persistente del menú (10s) ---
            if not estado.menu_abierto:
                if palma_menu_detectada and not estado.en_periodo_refractario():
                    resetear_pipeline_dibujo()
                    menu.resetear_a_principal()
                    estado.abrir_menu()
            else:
                # El menú NO se cierra si ocultas la mano no dominante; solo tras 10s o al elegir
                if estado.tiempo_restante_menu() <= 0.0:
                    estado.cerrar_menu(activar_refractario=True)

            # --- Bloqueo por menú abierto o periodo refractario (1.0s) ---
            en_refractario = estado.en_periodo_refractario()
            guia_seleccion_activa = None

            if estado.menu_abierto or en_refractario:
                resetear_pipeline_dibujo()
            else:
                # 1. MODO DIBUJO (con retardo 0.5s, tolerancia 1 frame + interpolación, y recorte 3 frames)
                if estado.modo_actual == AppMode.DRAWING:
                    if pellizco_dominante and pos_cursor_dominante is not None:
                        frames_sin_pellizco = 0

                        if not dibujo_activo:
                            if inicio_gesto_dibujo is None:
                                inicio_gesto_dibujo = time.time()

                            transcurrido = time.time() - inicio_gesto_dibujo
                            if transcurrido < RETARDO_INICIO_DIBUJO:
                                # Indicador visual de carga antes de iniciar el trazo
                                angulo = int((transcurrido / RETARDO_INICIO_DIBUJO) * 360)
                                cv2.ellipse(frame, pos_cursor_dominante, (16, 16), -90, 0, angulo, (0, 255, 255), 3)
                            else:
                                dibujo_activo = True
                                ultimo_punto_valido = pos_cursor_dominante
                                velocidad_previa = (0, 0)
                                buffer_trazo.append(pos_cursor_dominante)
                        else:
                            # Actualizar velocidad y encolar punto en el buffer
                            if ultimo_punto_valido is not None:
                                velocidad_previa = (
                                    pos_cursor_dominante[0] - ultimo_punto_valido[0],
                                    pos_cursor_dominante[1] - ultimo_punto_valido[1],
                                )
                            ultimo_punto_valido = pos_cursor_dominante
                            buffer_trazo.append(pos_cursor_dominante)

                            # Volcar al lienzo solo los puntos más antiguos que FRAMES_RECORTE_FINAL (3)
                            lienzo.color = estado.color_actual
                            lienzo.grosor = estado.grosor
                            while len(buffer_trazo) > FRAMES_RECORTE_FINAL:
                                pt_confirmado = buffer_trazo.popleft()
                                lienzo.dibujar(pt_confirmado[0], pt_confirmado[1])

                    else:
                        # No se detectó pellizco en este frame
                        if dibujo_activo:
                            frames_sin_pellizco += 1
                            if frames_sin_pellizco == 1 and ultimo_punto_valido is not None:
                                # Tolerancia de 1 frame: interpolar punto para mantener fluidez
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
                                # Confirmado fin de trazo: descartamos los últimos 3 frames acumulados en buffer_trazo
                                resetear_pipeline_dibujo()
                        else:
                            resetear_pipeline_dibujo()

                # 2. MODO BORRADO (mismo grosor unificado que dibujar)
                elif estado.modo_actual == AppMode.ERASING:
                    resetear_pipeline_dibujo()
                    if pellizco_dominante and pos_cursor_dominante is not None:
                        cv2.circle(frame, pos_cursor_dominante, estado.grosor // 2, (255, 255, 255), 2)
                        lienzo.grosor = estado.grosor
                        lienzo.borrar(pos_cursor_dominante[0], pos_cursor_dominante[1])
                    else:
                        lienzo.reset_posicion()

                # 3. MODO SELECCIÓN DE ÁREA
                elif estado.modo_actual == AppMode.SELECTING:
                    resetear_pipeline_dibujo()
                    if pellizco_dominante and pos_cursor_dominante is not None:
                        if estado.punto_inicio_seleccion is None:
                            estado.punto_inicio_seleccion = pos_cursor_dominante
                            lienzo.deseleccionar()
                        estado.punto_fin_seleccion = pos_cursor_dominante
                        guia_seleccion_activa = (estado.punto_inicio_seleccion, estado.punto_fin_seleccion)
                    else:
                        if estado.punto_inicio_seleccion is not None:
                            coords = lienzo.seleccionar_area(estado.punto_inicio_seleccion, estado.punto_fin_seleccion)
                            estado.area_seleccionada = coords
                            estado.punto_inicio_seleccion = None
                            estado.punto_fin_seleccion = None

            # --- Fusionar lienzo con cámara (incluye área confirmada POR ENCIMA de lo dibujado) ---
            frame_salida = lienzo.fusionar(frame)

            # Dibujar guía de arrastre de selección POR ENCIMA del lienzo fusionado
            if guia_seleccion_activa is not None:
                lienzo.dibujar_guia_seleccion(frame_salida, guia_seleccion_activa[0], guia_seleccion_activa[1])

            # Previsualizar puntos pendientes en el buffer (aún no volcados por el recorte de 3 frames)
            if dibujo_activo and len(buffer_trazo) > 0:
                cv2.circle(frame_salida, buffer_trazo[-1], max(3, estado.grosor // 2), estado.color_actual, cv2.FILLED)

            # --- Renderizar menú si está abierto ---
            if estado.menu_abierto:
                menu.verificar_seleccion(pos_cursor_dominante, pellizco_dominante, width, height, estado)
                if estado.menu_abierto:
                    frame_salida = menu.dibujar_menu(frame_salida, pos_cursor=pos_cursor_dominante, estado=estado)
                    if pos_cursor_dominante is not None:
                        color_cursor = (0, 255, 0) if pellizco_dominante else (0, 255, 255)
                        cv2.circle(frame_salida, pos_cursor_dominante, 10, color_cursor, cv2.FILLED)

            # --- Banner superior cuando el menú no tapa esa franja ---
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