from enum import Enum, auto

class AppMode(Enum):
    CALIBRATING = auto()
    DRAWING = auto()
    ERASING = auto()
    SELECTING = auto()
    MENU = auto()

class AppState:
    def __init__(self):
        # Modo de la aplicación y calubración
        self.modo_actual = AppMode.CALIBRATING
        self.mano_dominante = None

        # Paleta de Colores
        # 2. Paleta de colores predefinida (Formato BGR para OpenCV)
        self.COLORES = {
            "AZUL": (255, 0, 0),
            "VERDE": (0, 255, 0),
            "ROJO": (0, 0, 255),
            "AMARILLO": (0, 255, 255),
            "MORADO": (255, 0, 255),
            "CIAN": (255, 255, 0),
            "BLANCO": (255, 255, 255),
            "NEGRO": (1, 1, 1),
        }

        self.color_actual = self.COLORES["NEGRO"]

        # Control de grosores
        self.grosor_pincel = 10
        self.grosor_borrador = 40
        self.grosor_minimo = 2
        self.grosor_maximo = 50

        # Control del modo selección
        # Guardaremos el punto inicial (x1, y1) al iniciar el pellizco y el actual (x2, y2)
        self.punto_inicio_seleccion = None
        self.punto_fin_seleccion = None
        self.area_seleccionada = None

        # Estado de la interfaz y menú
        self.menu_abierto = False

    # --- Métodos para cambiar de modo ---
    def activar_modo_dibujo(self):
        self.modo_actual = AppMode.DRAWING

    def activar_modo_borrado(self):
        self.modo_actual = AppMode.ERASING

    def activar_modo_seleccion(self):
        self.modo_actual = AppMode.SELECTING

    # --- Gestión de la Selección ---
    def limpiar_seleccion(self):
        """Resetea los puntos de control del rectángulo de selección."""
        self.punto_inicio_seleccion = None
        self.punto_fin_seleccion = None
        self.area_seleccionada = None

    # --- Métodos de personalización ---
    def seleccionar_color(self, nombre_color):
        """Cambia el color activo y conmuta automáticamente a modo dibujo."""
        if nombre_color in self.COLORES:
            self.color_actual = self.COLORES[nombre_color]
            self.activar_modo_dibujo()

    def cambiar_grosor_pincel(self, delta):
        """Aumenta o disminuye el grosor del pincel respetando los límites."""
        nuevo_grosor = self.grosor_pincel + delta
        self.grosor_pincel = max(self.grosor_minimo, min(nuevo_grosor, self.grosor_maximo))

    def cambiar_grosor_borrador(self, delta):
        """Aumenta o disminuye el grosor de la goma."""
        nuevo_grosor = self.grosor_borrador + delta
        self.grosor_borrador = max(10, min(nuevo_grosor, 100))