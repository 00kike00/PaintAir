# PaintAir — Lienzo Interactivo Multimodal en el Aire

Aplicación interactiva en tiempo real para dibujo, edición espacial y reconocimiento de formas geométricas mediante visión por computador, combinando gestos de mano (pellizco, barrido horizontal, pulgar abajo) y navegación multimodal mediante orientación 3D de la cabeza.

---

## 1. Estructura del Proyecto

```text
PaintAir/
├── core/
│   ├── app_state.py          # Máquina de estados, modos activos, paleta BGR y temporizadores
│   ├── calibration.py        # Calibración inicial de lateralidad (diestro/zurdo) y postura neutra
│   ├── canva_manager.py      # Gestión del lienzo con alfa premultiplicado, historial y exportación PNG
│   └── shape_recognizer.py   # Detección y rectificación geométrica (círculo, triángulo, cuadrado, rectángulo)
├── ui/
│   └── menu_manager.py       # Menú multimodal por cuadrantes (navegación por cabeza y submenús por mano)
├── vision/
│   ├── hand_tracker.py       # Tracking de manos (MediaPipe), filtro One-Euro, pellizco 3D, swipe y pulgar abajo
│   └── head_tracker.py       # Estimación de pose 3D de cabeza (solvePnP) y mapeo con zona muerta
├── exportaciones/            # Carpeta generada automáticamente al guardar dibujos en PNG ([S])
├── main.py                   # Bucle principal, captura de cámara en hilo dedicado y renderizado HUD
├── requirements.txt          # Dependencias exactas de Python
├── Dockerfile                # Imagen Docker reproducible (Python 3.10-slim + OpenCV/MediaPipe)
├── docker-compose.yml        # Orquestación para despliegue en Linux con acceso a X11 y /dev/video0
├── .gitignore                # Exclusión de entornos virtuales, caché y exportaciones locales
└── README.md                 # Documentación de instalación, uso y escenario de demostración
```

---

## 2. Requisitos e Instalación

### Opción A: Ejecución local (Windows / Linux / macOS) — Recomendada
Requiere **Python 3.10 o 3.11** (desarrollado y probado en **Python 3.10.11**) y una cámara web integrada o USB.

```bash
# 1. Clonar el repositorio
git clone https://github.com/00kike00/PaintAir
cd PaintAir

# 2. Crear y activar el entorno virtual
python -m venv venv
# En Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# En Linux / macOS:
source venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación
python main.py
```

### Opción B: Ejecución con Docker (Linux con servidor X11 y `/dev/video0`)
```bash
xhost +local:docker
docker build -f dockerfile -t paintair .
docker compose up
```
*(Nota: Si utilizas `docker compose up --build` directamente, asegúrate de que el fichero se llame `Dockerfile` o referencia `dockerfile` en `docker-compose.yml`. En Windows, Docker Desktop sobre WSL2 no expone webcams internas sin pasarela USB, por lo que se recomienda la **Opción A**. Debido a que no uso Linux no he podido probar esta opción por lo que tuve que recurrir a LLMs para esta sección específica).*

---

## 3. Instrucciones de Funcionamiento

### Fase 1: Calibración Inicial y Guía Rápida
1. Al arrancar, sitúate frente a la cámara mirando al centro de la pantalla y mantén levantada **únicamente tu mano dominante** con la palma visible hasta que se complete la barra verde (`100 %`).
2. El sistema detecta automáticamente si eres **diestro o zurdo** y fija tu postura neutra de cabeza como origen de coordenadas.
3. Tras calibrar, se muestra durante **varios
4.  segundos** una tarjeta semitransparente con el resumen personalizado de gestos para tu mano dominante.

### Fase 2: Gestos y Modos de Interacción
* **Previsualización del pincel/borrador:** Al mover tu mano dominante en modo dibujo o borrado, una esfera semitransparente muestra en tiempo real la posición exacta y el diámetro del grosor activo antes de tocar el lienzo.
* **Dibujar (`DRAWING`):** Junta los dedos índice y pulgar (**pellizco**) con tu mano dominante y mantén la postura durante `0.5 s` (indicador circular amarillo) para iniciar el trazo.
* **Reconocimiento automático de formas:** Al dibujar una figura cerrada a mano alzada (**círculo, triángulo, cuadrado o rectángulo**) y soltar el pellizco, el sistema la ajusta automáticamente a una primitiva limpia. Si deseas volver al trazo original a mano alzada, basta con ejecutar *Deshacer*.
* **Borrar (`ERASING`):** Haz pellizco con tu mano dominante para borrar trazos con el grosor activo.
* **Seleccionar, mover y eliminar área (`ESCOGER AREA`):**
  * *Encuadrar:* Haz un **primer pellizco** con tu mano dominante para fijar la primera esquina, desplaza la mano (guía naranja) y haz un **segundo pellizco** para cerrar el rectángulo.
  * *Mover:* Mantén el **pellizco dentro** del área seleccionada para arrastrar su contenido a otra posición.
  * *Eliminar:* Con un área seleccionada, haz el gesto de **pulgar hacia abajo** con tu mano dominante hasta completar el indicador rojo (o pulsa `X`).
* **Deshacer (`Undo`):** Con la mano dominante abierta, realiza un **barrido horizontal rápido** hacia el lado contrario (hacia la izquierda si eres diestro; hacia la derecha si eres zurdo).

### Fase 3: Menú Multimodal (Cabeza + Mano)
1. **Abrir menú:** Muestra la **palma abierta de tu mano no dominante** frente a la cámara (el menú permanece abierto hasta `10 s` o hasta confirmar una opción).
2. **Menú principal:** **Gira suavemente la cabeza** para apuntar sobre los cuadrantes (`CAMBIAR COLOR`, `CAMBIAR GROSOR`, `BORRAR`, `ESCOGER AREA`, `DIBUJAR`) y haz **pellizco** con tu mano dominante para confirmar. *(Si se pierde temporalmente la detección del rostro, el sistema activa automáticamente el apuntado con la mano como respaldo).*
3. **Submenús de Color y Grosor:** Al entrar en `COLOR` o `GROSOR`, el puntero pasa directamente a tu **mano dominante**; apunta al recuadro deseado y haz **pellizco** para aplicarlo.

### Atajos de Teclado (siempre visibles en la barra superior)
| Tecla | Acción |
| :---: | :--- |
| **`Z`** | Deshacer la última acción del historial |
| **`S`** | Exportar el dibujo actual como PNG con canal alfa transparente en `exportaciones/` |
| **`X`** | Eliminar el contenido del área seleccionada |
| **`C`** | Limpiar todo el lienzo |
| **`G`** | Recentrar al instante la postura neutra de la cabeza |
| **`+` / `-`** | Aumentar o reducir el grosor del trazo y borrador (`2 px` – `60 px`) |
| **`Q`** | Cerrar la aplicación |

---

## 4. Recomendaciones de Uso y Condiciones Óptimas

Para garantizar la máxima precisión en el seguimiento de manos y orientación facial:
* **Iluminación uniforme:** Utiliza luz frontal o ambiental difusa. Evita situarte de espaldas a una ventana o bajo focos intensos que generen contraluz o reflejos sobre la piel.
* **Distancia y encuadre:** Mantente a una distancia de entre **50 cm y 90 cm** de la webcam, dejando espacio lateral libre para que la mano no salga del encuadre durante los barridos horizontales (*Deshacer*).
* **Fondo despejado:** Evita fondos con colores muy similares al tono de piel o la presencia de otras personas en segundo plano, especialmente durante la calibración inicial.
* **Postura y recalibración:** Mantén una postura natural al calibrar; si cambias de posición en la silla durante la sesión, pulsa **`G`** para recalibrar el centro de la cabeza en un instante.
* **Gestión de errores y privacidad:** Todo el procesamiento de vídeo se realiza **100 % en local y en memoria RAM**, sin grabar vídeo ni enviar datos biométricos a servidores externos. Ante fallos de cámara o acciones fuera de flujo (intentar operar con la mano no dominante, perder la mano a mitad de trazo o desconexión de webcam), la interfaz muestra avisos claros en pantalla y permite salvar el dibujo con **`S`**.

---

## 5. Escenario de Demostración

El escenario de demostración simula una **pizarra digital sin contacto (*touchless*) para presentaciones o docencia**, donde el usuario anota y construye diagramas sobre vídeo en directo:
1. **Calibración personalizada:** Detección automática de lateralidad y postura neutra de cabeza, seguida de la guía rápida de 3 segundos.
2. **Bocetado y rectificación geométrica:** Trazado de líneas libres y figuras cerradas (círculo y rectángulo) que se ajustan automáticamente a primitivas limpias.
3. **Cambio de herramienta sin fatiga:** Apertura del menú mediante palma no dominante, selección de herramienta con movimiento de cabeza y ajuste de color/grosor con la mano dominante.
4. **Edición espacial y corrección:** Encuadre de un bloque mediante dos pellizcos, desplazamiento en el lienzo, borrado mediante pulgar abajo y recuperación con barrido horizontal (*Deshacer*).
5. **Exportación:** Guardado del resultado final en PNG transparente (`S`).

---

## 6. Librerías y Referencias Técnicas

* **MediaPipe (`mediapipe`)** — Google LLC (Apache 2.0): detección de 21 landmarks de mano (`mp.solutions.hands`) y malla facial (`mp.solutions.face_mesh`).
* **OpenCV (`opencv-python`)** — OpenCV Team (Apache 2.0): captura de vídeo en hilo dedicado, estimación de pose 3D (`cv2.solvePnP`), aproximación poligonal (`cv2.approxPolyDP`) y composición HUD.
* **NumPy (`numpy`)** — NumPy Developers (BSD-3-Clause): álgebra vectorial para normales de palma, matrices de rotación y mezcla alfa premultiplicada.
* **Filtro One-Euro (`OneEuroFilter`)** — Implementación propia basada en Casiez et al. (CHI 2012), *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems*.
