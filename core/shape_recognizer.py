import math
import cv2
import numpy as np


class ShapeRecognizer:
    """
    Analiza la lista de puntos de un trazo cerrado y determina si corresponde
    a un círculo, triángulo, cuadrado o rectángulo.
    """

    @staticmethod
    def _deduplicar_puntos(puntos, dist_min=2.0):
        if not puntos:
            return []
        filtrados = [puntos[0]]
        for pt in puntos[1:]:
            if math.hypot(pt[0] - filtrados[-1][0], pt[1] - filtrados[-1][1]) >= dist_min:
                filtrados.append(pt)
        return filtrados

    @staticmethod
    def _remuestrear_cerrado(pts, n_muestras=64):
        """Remuestrea puntos equidistantes a lo largo del contorno cerrado."""
        cerrado = np.vstack([pts, pts[0]])
        segmentos = np.hypot(np.diff(cerrado[:, 0]), np.diff(cerrado[:, 1]))
        acumulado = np.concatenate([[0.0], np.cumsum(segmentos)])
        total = acumulado[-1]
        if total < 1e-5:
            return pts

        objetivos = np.linspace(0.0, total, n_muestras, endpoint=False)
        xs = np.interp(objetivos, acumulado, cerrado[:, 0])
        ys = np.interp(objetivos, acumulado, cerrado[:, 1])
        return np.column_stack([xs, ys])

    @staticmethod
    def _angulos_interiores(vertices):
        """Calcula los ángulos interiores en grados de un polígono ordenado."""
        n = len(vertices)
        angulos = []
        for i in range(n):
            p_prev = vertices[(i - 1) % n]
            p_curr = vertices[i]
            p_next = vertices[(i + 1) % n]

            v1 = p_prev - p_curr
            v2 = p_next - p_curr
            norma = np.linalg.norm(v1) * np.linalg.norm(v2)
            if norma < 1e-6:
                return []
            cos_ang = np.clip(np.dot(v1, v2) / norma, -1.0, 1.0)
            angulos.append(math.degrees(math.acos(cos_ang)))
        return angulos

    @classmethod
    def reconocer_primitiva(cls, puntos):
        """
        Evalúa `puntos` y devuelve un diccionario con la primitiva detectada
        o None si el trazo debe mantenerse a mano alzada.
        """
        puntos_limpios = cls._deduplicar_puntos(puntos, dist_min=2.0)
        if len(puntos_limpios) < 12:
            return None

        pts = np.array(puntos_limpios, dtype=np.float32)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        diag = math.hypot(float(x_max - x_min), float(y_max - y_min))

        # Ignorar trazos muy pequeños (como letras 'o' o puntos)
        if diag < 45.0:
            return None

        diffs = np.diff(pts, axis=0)
        longitud = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        if longitud < 2.1 * diag:
            return None

        # Comprobar cierre entre inicio y fin (tolerando ligeros solapes o huecos)
        inicio_pts = pts[:min(3, len(pts))]
        fin_pts = pts[-min(3, len(pts)):]
        dist_cierre = min(
            math.hypot(float(pf[0] - pi[0]), float(pf[1] - pi[1]))
            for pi in inicio_pts
            for pf in fin_pts
        )
        if dist_cierre > max(38.0, 0.28 * diag):
            return None

        cnt = pts.astype(np.int32).reshape((-1, 1, 2))
        area = float(cv2.contourArea(cnt))
        perimetro = float(cv2.arcLength(cnt, closed=True))
        if area < 450.0 or perimetro <= 0.0:
            return None

        # Descartar trazos auto-intersecados o muy cóncavos (ej. forma de '8' o estrella)
        hull = cv2.convexHull(cnt)
        area_hull = float(cv2.contourArea(hull))
        if area_hull <= 0.0 or (area / area_hull) < 0.84:
            return None

        # ------------------------------------------------------------------
        # 1. CÍRCULO (Circularidad alta + baja variación radial)
        # ------------------------------------------------------------------
        circularidad = (4.0 * math.pi * area) / (perimetro * perimetro)
        remuestreado = cls._remuestrear_cerrado(pts, n_muestras=64)
        cx, cy = remuestreado.mean(axis=0)
        radios = np.hypot(remuestreado[:, 0] - cx, remuestreado[:, 1] - cy)
        r_medio = float(np.mean(radios))
        cv_radio = float(np.std(radios) / max(r_medio, 1e-5))

        if circularidad >= 0.80 and cv_radio <= 0.135 and r_medio >= 20.0:
            return {
                "tipo": "CIRCULO",
                "centro": (int(round(float(cx))), int(round(float(cy)))),
                "radio": int(round(r_medio)),
            }

        # ------------------------------------------------------------------
        # 2. POLÍGONOS (Triángulo / Cuadrado / Rectángulo)
        # ------------------------------------------------------------------
        for eps_factor in (0.038, 0.048, 0.058, 0.068):
            approx = cv2.approxPolyDP(cnt, eps_factor * perimetro, closed=True)
            n_vertices = len(approx)

            if n_vertices == 3:
                verts_np = approx.reshape(-1, 2).astype(np.float32)
                angulos = cls._angulos_interiores(verts_np)
                if len(angulos) == 3 and all(22.0 <= a <= 130.0 for a in angulos):
                    area_poly = float(cv2.contourArea(approx))
                    if area_poly > 0.0 and 0.82 <= (area / area_poly) <= 1.22:
                        verts = [(int(round(float(p[0]))), int(round(float(p[1])))) for p in verts_np]
                        return {"tipo": "TRIANGULO", "vertices": verts}

            elif n_vertices == 4:
                verts_np = approx.reshape(-1, 2).astype(np.float32)
                angulos = cls._angulos_interiores(verts_np)
                if len(angulos) == 4 and all(66.0 <= a <= 114.0 for a in angulos):
                    area_poly = float(cv2.contourArea(approx))
                    if area_poly > 0.0 and 0.82 <= (area / area_poly) <= 1.22:
                        rect = cv2.minAreaRect(cnt)
                        (rcx, rcy), (rw, rh), _ = rect
                        if rw < 20.0 or rh < 20.0:
                            continue

                        # Medir longitud y ángulo reales directamente desde las aristas de la caja
                        box = cv2.boxPoints(rect)
                        v01 = box[1] - box[0]
                        v12 = box[2] - box[1]
                        len01 = float(np.linalg.norm(v01))
                        len12 = float(np.linalg.norm(v12))

                        ang_deg = math.degrees(math.atan2(float(v01[1]), float(v01[0])))
                        ang_snap_deg = round(ang_deg / 90.0) * 90.0
                        if abs(ang_deg - ang_snap_deg) <= 12.0:
                            ang_deg = ang_snap_deg
                        ang_rad = math.radians(ang_deg)

                        # Igualar lados si la proporción es casi 1:1 (Cuadrado vs Rectángulo)
                        ratio_lados = min(len01, len12) / max(len01, len12)
                        if ratio_lados >= 0.84:
                            lado = 0.5 * (len01 + len12)
                            len01, len12 = lado, lado
                            tipo = "CUADRADO"
                        else:
                            tipo = "RECTANGULO"

                        u = np.array([math.cos(ang_rad), math.sin(ang_rad)], dtype=np.float32) * (0.5 * len01)
                        v = np.array([-math.sin(ang_rad), math.cos(ang_rad)], dtype=np.float32) * (0.5 * len12)
                        centro = np.array([rcx, rcy], dtype=np.float32)
                        esquinas = [
                            centro - u - v,
                            centro + u - v,
                            centro + u + v,
                            centro - u + v,
                        ]
                        verts = [(int(round(float(p[0]))), int(round(float(p[1])))) for p in esquinas]
                        return {"tipo": tipo, "vertices": verts}

        return None

    @staticmethod
    def dibujar_primitiva(matriz_lienzo, primitiva, color, grosor):
        """Renderiza la primitiva reconocida con antialiasing sobre `matriz_lienzo`."""
        if primitiva is None:
            return

        tipo = primitiva["tipo"]
        if tipo == "CIRCULO":
            cv2.circle(
                matriz_lienzo,
                primitiva["centro"],
                primitiva["radio"],
                color,
                grosor,
                lineType=cv2.LINE_AA,
            )
        elif tipo in ("TRIANGULO", "CUADRADO", "RECTANGULO"):
            pts = np.array(primitiva["vertices"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                matriz_lienzo,
                [pts],
                isClosed=True,
                color=color,
                thickness=grosor,
                lineType=cv2.LINE_AA,
            )