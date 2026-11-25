import time
from enum import Enum, auto

class AppMode(Enum):
    CALIBRATING = auto()
    DRAWING = auto()
    ERASING = auto()
    SELECTING = auto()
    MENU = auto()


class AppState:
    def __init__(self):
        # Modo de la aplicación y calibración
        self.modo_actual = AppMode.CALIBRATING
        self.mano_dominante = None  # 'Right' o 'Left'

        # Paleta de colores (BGR para OpenCV). Negro es (1,1,1) para distinguirse del fondo transparente (0,0,0)
        self.COLORES = {
            "NEGRO": (1, 1, 1),
            "AZUL": (255, 0, 0),
            "VERDE": (0, 255, 0),
            "ROJO": (0, 0, 255),
            "AMARILLO": (0, 255, 255),
            "MORADO": (255, 0, 255),
            "CIAN": (255, 255, 0),
            "BLANCO": (255, 255, 255),
        }
        # Color base: NEGRO
        self.color_actual = self.COLORES["NEGRO"]

        # Grosor unificado para dibujo y borrado
        self.grosor = 12
        self.grosor_minimo = 2
        self.grosor_maximo = 60

        # Control del modo selección
        self.punto_inicio_seleccion = None
        self.punto_fin_seleccion = None
        self.area_seleccionada = None

        # Estado del menú (persistente hasta 10s o selección)
        self.menu_abierto = False
        self.tiempo_apertura_menu = 0.0
        self.duracion_max_menu = 10.0

        # Periodo refractario tras elegir una opción (1.0 segundo)
        self.tiempo_fin_refractario = 0.0

    # Propiedades sincronizadas
    @property
    def grosor_pincel(self):
        return self.grosor

    @grosor_pincel.setter
    def grosor_pincel(self, valor):
        self.establecer_grosor(valor)

    @property
    def grosor_borrador(self):
        return self.grosor

    @grosor_borrador.setter
    def grosor_borrador(self, valor):
        self.establecer_grosor(valor)

    # --- Control del menú y temporizador ---
    def abrir_menu(self):
        self.menu_abierto = True
        self.tiempo_apertura_menu = time.time()

    def reiniciar_timer_menu(self):
        if self.menu_abierto:
            self.tiempo_apertura_menu = time.time()

    def cerrar_menu(self, activar_refractario=True):
        self.menu_abierto = False
        if activar_refractario:
            self.activar_refractario(1.0)

    def tiempo_restante_menu(self):
        if not self.menu_abierto:
            return 0.0
        restante = self.duracion_max_menu - (time.time() - self.tiempo_apertura_menu)
        return max(0.0, restante)

    # --- Periodo refractario ---
    def activar_refractario(self, segundos=1.0):
        self.tiempo_fin_refractario = time.time() + segundos

    def en_periodo_refractario(self):
        return time.time() < self.tiempo_fin_refractario

    # --- Métodos para cambiar de modo ---
    def activar_modo_dibujo(self):
        self.modo_actual = AppMode.DRAWING

    def activar_modo_borrado(self):
        self.modo_actual = AppMode.ERASING

    def activar_modo_seleccion(self):
        self.modo_actual = AppMode.SELECTING

    # --- Gestión de la Selección ---
    def limpiar_seleccion(self):
        self.punto_inicio_seleccion = None
        self.punto_fin_seleccion = None
        self.area_seleccionada = None

    # --- Métodos de personalización ---
    def seleccionar_color(self, nombre_color):
        if nombre_color in self.COLORES:
            self.color_actual = self.COLORES[nombre_color]
            self.activar_modo_dibujo()

    def establecer_grosor(self, nuevo_grosor):
        self.grosor = max(self.grosor_minimo, min(int(nuevo_grosor), self.grosor_maximo))

    def cambiar_grosor(self, delta):
        self.establecer_grosor(self.grosor + delta)