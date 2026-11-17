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
    lienzo = Canvas(width=width, height=height)
    estado = AppState()
    calibrador = CalibrationManager(frames_confirmacion=40)
    menu = MenuManager()

    print("=== PaintAir Listo ===")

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
        # FASE 2: EXECUCIÓN PRINCIPAL CON 2 MANOS
        # -------------------------------------------------------------
        else:
            pos_mano_no_dominante = None
            pos_cursor_dominante = None
            pellizco_dominante = False
            menu_desplegado = False

            if results and results.multi_hand_landmarks:
                for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                    mano_detectada = tracker.obtener_etiqueta_mano(idx)
                    tracker.dibujar_puntos(frame)

                    # --- MANO NO DOMINANTE (Control de Menú) ---
                    if mano_detectada != estado.mano_dominante:
                        if tracker.es_palma_abierta(hand_lms):
                            menu_desplegado = True
                            # Obtener coordenadas del centro de la palma (punto 9)
                            pos_mano_no_dominante = tracker.obtener_coordenadas_punto(frame, hand_lms, 9)

                    # --- MANO DOMINANTE (Pincel / Cursor) ---
                    elif mano_detectada == estado.mano_dominante:
                        pellizco_dominante, pos_cursor_dominante = tracker.detectar_pellizco(frame, hand_lms)

            # --- DIBUJAR MENÚ SI LA MANO NO DOMINANTE MOSTRÓ LA PALMA ---
            if menu_desplegado:
                frame = menu.dibujar_menu(frame, pos_mano_no_dominante)

                # Si con la mano dominante hacemos pellizco sobre una opción del menú:
                if pellizco_dominante and pos_cursor_dominante:
                    cv2.circle(frame, pos_cursor_dominante, 10, (255, 255, 0), cv2.FILLED)
                    menu.verificar_seleccion(pos_cursor_dominante, estado)
            else:
                # --- ACCIONES DEL LIENZO SI EL MENÚ NO ESTÁ ABIERTO ---
                if pellizco_dominante and pos_cursor_dominante:
                    if estado.modo_actual == AppMode.DRAWING:
                        cv2.circle(frame, pos_cursor_dominante, 7, estado.color_actual, cv2.FILLED)
                        lienzo.color_actual = estado.color_actual
                        lienzo.grosor_pincel = estado.grosor_pincel
                        lienzo.dibujar(pos_cursor_dominante[0], pos_cursor_dominante[1])

                    elif estado.modo_actual == AppMode.ERASING:
                        cv2.circle(frame, pos_cursor_dominante, estado.grosor_borrador // 2, (255, 255, 255), 2)
                        lienzo.grosor_borrador = estado.grosor_borrador
                        lienzo.borrar(pos_cursor_dominante[0], pos_cursor_dominante[1])
                else:
                    lienzo.reset_posicion()

            # Fusionar lienzo con cámara
            frame_salida = lienzo.fusionar(frame)

            # Indicadores de estado en pantalla
            txt_menu = "MENU ABIERTO" if menu_desplegado else "Mano no dom. para menu"
            info_txt = f"Modo: {estado.modo_actual.name} | Color: {estado.color_actual} | {txt_menu}"
            cv2.putText(frame_salida, info_txt, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        cv2.imshow("PaintAir", frame_salida)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            lienzo.limpiar_todo()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()