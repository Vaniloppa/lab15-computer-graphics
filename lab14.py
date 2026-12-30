import sys
import math
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QLabel, QLineEdit, QGridLayout, QMessageBox, QFileDialog, QCheckBox
)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PyQt6.QtCore import Qt, QPointF


# Вариант 5: алгоритм плавающего горизонта (п. 2), функция 9б на [-pi, pi]
X_MIN, X_MAX = -math.pi, math.pi

COLOR_SURFACE = [0, 0, 0]
COLOR_CURRENT = [0, 150, 0]       # последняя обработанная кривая в пошаговом режиме
COLOR_UPPER = [255, 0, 0]         # верхний горизонт
COLOR_LOWER = [0, 0, 255]         # нижний горизонт
COLOR_GRID = QColor(205, 205, 205)
COLOR_PLANES = QColor(240, 170, 80)
COLOR_AXES = QColor(110, 110, 110)

MAX_CANVAS = 2000


def surface(x, z):
    # y = 5 z^2 cos x - exp(10x - pi/2)
    return 5.0 * z * z * math.cos(x) - math.exp(10.0 * x - math.pi / 2)


def numpy_to_qimage(arr):
    arr = np.ascontiguousarray(arr)
    h, w, _ = arr.shape
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def qimage_to_numpy(img):
    img = img.convertToFormat(QImage.Format.Format_RGB888)
    h, w, bpl = img.height(), img.width(), img.bytesPerLine()
    ptr = img.constBits()
    ptr.setsize(h * bpl)
    data = np.frombuffer(ptr, dtype=np.uint8).reshape(h, bpl)
    return data[:, :3 * w].reshape(h, w, 3).copy()


# ---------------------------------------------------------------- проецирование
class View:
    # Поворот вокруг вертикальной оси y на угол theta, наклон на угол phi,
    # ортографическая проекция на экран. Высота y сжата в pi / ymax раз.
    def __init__(self, width, height, theta, phi, scale, ymax):
        self.w, self.h = width, height
        t, p = math.radians(theta), math.radians(phi)
        self.ct, self.st = math.cos(t), math.sin(t)
        self.cp, self.sp = math.cos(p), math.sin(p)
        self.ymax = ymax
        self.k = scale * min(width, height) / (2 * math.pi * 1.6)

    def point(self, x, y, z):
        xr = x * self.ct + z * self.st
        zr = -x * self.st + z * self.ct          # ось zr направлена к наблюдателю
        yn = y * math.pi / self.ymax
        sx = self.w / 2 + self.k * xr
        sy = self.h / 2 - self.k * (yn * self.cp - zr * self.sp)
        return sx, sy


# ---------------------------------------------------------------- секущие плоскости
def cutting_planes(view, count):
    # Плоскости z = const или x = const (та, что больше обращена к наблюдателю),
    # упорядоченные от ближней к дальней.
    axis = "z" if abs(view.ct) >= abs(view.st) else "x"
    values = [X_MIN + (X_MAX - X_MIN) * i / (count - 1) for i in range(count)]
    if axis == "z":
        values.sort(key=lambda v: v * view.ct, reverse=True)
    else:
        values.sort(key=lambda v: -v * view.st, reverse=True)
    return axis, values


def section_point(axis, value, u):
    # точка поверхности в плоскости axis = value при значении параметра u
    x, z = (u, value) if axis == "z" else (value, u)
    return x, surface(x, z), z


def section_curve(view, axis, value):
    # Для каждого столбца экрана вычисляется ордината кривой. Абсцисса на экране
    # линейно зависит от параметра u, поэтому u находится по номеру столбца точно.
    s0 = view.point(*((X_MIN, 0, value) if axis == "z" else (value, 0, X_MIN)))[0]
    s1 = view.point(*((X_MAX, 0, value) if axis == "z" else (value, 0, X_MAX)))[0]
    left, right = sorted((s0, s1))
    curve = {}
    prev = None                                  # (y, внутри диапазона?)
    for col in range(int(math.ceil(left)), int(math.floor(right)) + 1):
        u = X_MIN + (X_MAX - X_MIN) * (col - s0) / (s1 - s0)
        x, y, z = section_point(axis, value, u)
        inside = abs(y) <= view.ymax
        # часть поверхности вне [-ymax, ymax] не изображается: кривая доводится
        # до границы и обрывается
        if inside or (prev is not None and prev[1]):
            yc = max(-view.ymax, min(view.ymax, y))
            curve[col] = view.point(x, yc, z)[1]
            if inside and prev is not None and not prev[1]:
                edge = max(-view.ymax, min(view.ymax, prev[0]))
                xp, _, zp = section_point(
                    axis, value, u - (X_MAX - X_MIN) / (s1 - s0))
                curve[col - 1] = view.point(xp, edge, zp)[1]
        prev = (y, inside)
    return curve


# ---------------------------------------------------------------- плавающий горизонт
class Horizon:
    def __init__(self, img, hide=True):
        self.img = img
        self.hide = hide
        h, w = img.shape[:2]
        self.h, self.w = h, w
        self.upper = np.full(w, np.inf)     # наименьшая экранная Y (верхний горизонт)
        self.lower = np.full(w, -np.inf)    # наибольшая экранная Y (нижний горизонт)

    def column(self, col, y_from, y_to, color):
        # вертикальный участок кривой в одном столбце: рисуются только пиксели,
        # лежащие не ниже верхнего или не выше нижнего горизонта
        if not 0 <= col < self.w:
            return
        a, b = sorted((int(math.floor(y_from + 0.5)), int(math.floor(y_to + 0.5))))
        top, bottom = self.upper[col], self.lower[col]
        for y in range(max(a, 0), min(b, self.h - 1) + 1):
            if not self.hide or y <= top or y >= bottom:
                self.img[y, col] = color
        self.upper[col] = min(top, a)
        self.lower[col] = max(bottom, b)

    def polyline(self, points, color):
        # points: {столбец: Y}. Соседние столбцы соединяются вертикальными участками
        for col in sorted(points):
            y = points[col]
            prev = points.get(col - 1)
            if prev is None:
                start = y
            elif abs(y - prev) < 1:
                start = y
            else:
                start = prev + (1 if y > prev else -1)
            self.column(col, start, y, color)

    def edge(self, p, q, color):
        # ложное боковое ребро между концами соседних кривых
        (x1, y1), (x2, y2) = sorted((p, q))
        if x2 - x1 < 1:
            self.column(x1, y1, y2, color)
            return
        self.polyline({c: y1 + (y2 - y1) * (c - x1) / (x2 - x1)
                       for c in range(x1, x2 + 1)}, color)


def floating_horizon(img, view, count, steps=None, hide=True, highlight=False):
    # Обрабатывает steps ближайших плоскостей из count, возвращает горизонты
    horizon = Horizon(img, hide)
    axis, values = cutting_planes(view, count)
    if steps is None:
        steps = count
    prev_ends = None
    for i, value in enumerate(values[:steps]):
        curve = section_curve(view, axis, value)
        color = COLOR_CURRENT if highlight and i == steps - 1 else COLOR_SURFACE
        if not curve:
            prev_ends = None
            continue
        # концы кривой, совпадающие с боковыми сторонами области определения
        ends = []
        for u in (X_MIN, X_MAX):
            x, y, z = section_point(axis, value, u)
            if abs(y) <= view.ymax:
                sx, sy = view.point(x, y, z)
                col = min(curve, key=lambda c: abs(c - sx))
                ends.append((col, curve[col]))
            else:
                ends.append(None)
        if prev_ends is not None:
            for p, q in zip(prev_ends, ends):
                if p is not None and q is not None:
                    horizon.edge(p, q, color)
        horizon.polyline(curve, color)
        prev_ends = ends
    return horizon


# ---------------------------------------------------------------- оси, сетка, плоскости
def draw_line3d(painter, view, p, q):
    painter.drawLine(QPointF(*view.point(*p)), QPointF(*view.point(*q)))


def draw_grid(painter, view):
    # масштабная сетка на нижней грани с шагом pi/2
    painter.setPen(QPen(COLOR_GRID, 1))
    for i in range(-2, 3):
        v = i * math.pi / 2
        draw_line3d(painter, view, (v, -view.ymax, X_MIN), (v, -view.ymax, X_MAX))
        draw_line3d(painter, view, (X_MIN, -view.ymax, v), (X_MAX, -view.ymax, v))


def draw_axes(painter, view):
    painter.setPen(QPen(COLOR_AXES, 1))
    painter.setFont(QFont("Arial", 9))
    end = X_MAX * 1.3
    for p, q, name in (((X_MIN, 0, 0), (end, 0, 0), "X"),
                       ((0, -view.ymax, 0), (0, view.ymax * 1.3, 0), "Y"),
                       ((0, 0, X_MIN), (0, 0, end), "Z")):
        draw_line3d(painter, view, p, q)
        sx, sy = view.point(*q)
        painter.drawText(QPointF(sx + 3, sy - 3), name)
    # деления и подписи
    for i, text in ((-2, "-π"), (-1, "-π/2"), (1, "π/2"), (2, "π")):
        v = i * math.pi / 2
        for point in ((v, 0, 0), (0, 0, v)):
            sx, sy = view.point(*point)
            painter.drawLine(QPointF(sx, sy - 3), QPointF(sx, sy + 3))
            painter.drawText(QPointF(sx - 8, sy + 15), text)
    for i in (-2, -1, 1, 2):
        v = view.ymax * i / 2
        sx, sy = view.point(0, v, 0)
        painter.drawLine(QPointF(sx - 3, sy), QPointF(sx + 3, sy))
        painter.drawText(QPointF(sx + 6, sy + 4), f"{v:g}")


def draw_planes(painter, view, count):
    painter.setPen(QPen(COLOR_PLANES, 1))
    axis, values = cutting_planes(view, count)
    for v in values:
        corners = [(u, y, v) if axis == "z" else (v, y, u)
                   for u, y in ((X_MIN, -view.ymax), (X_MAX, -view.ymax),
                                (X_MAX, view.ymax), (X_MIN, view.ymax))]
        for i in range(4):
            draw_line3d(painter, view, corners[i], corners[(i + 1) % 4])


def render(width, height, theta, phi, scale, ymax, count, steps=None,
           axes=True, grid=True, planes=False, hide=True, horizons=False):
    view = View(width, height, theta, phi, scale, ymax)
    base = QImage(width, height, QImage.Format.Format_RGB888)
    base.fill(QColor(255, 255, 255))
    painter = QPainter(base)
    if grid:
        draw_grid(painter, view)
    if planes:
        draw_planes(painter, view, count)
    if axes:
        draw_axes(painter, view)
    painter.end()

    img = qimage_to_numpy(base)
    step_mode = steps is not None and steps < count
    hor = floating_horizon(img, view, count, steps, hide, highlight=step_mode)
    if horizons:
        for values, color in ((hor.upper, COLOR_UPPER), (hor.lower, COLOR_LOWER)):
            for col in range(width):
                if np.isfinite(values[col]):
                    y = int(values[col])
                    img[max(0, y - 1):max(0, min(height, y + 2)), col] = color
    return img


# ---------------------------------------------------------------- сохранение в OBJ
def clip_polygon(points, limit, sign):
    # отсечение многоугольника плоскостью y = sign * limit (алгоритм Сазерленда-Ходжмена)
    result = []
    for p, q in zip(points, points[1:] + points[:1]):
        p_in, q_in = sign * p[1] <= limit, sign * q[1] <= limit
        if p_in:
            result.append(p)
        if p_in != q_in:
            t = (sign * limit - p[1]) / (q[1] - p[1])
            result.append((p[0] + t * (q[0] - p[0]), sign * limit, p[2] + t * (q[2] - p[2])))
    return result


def save_obj(path, view, count, nx=200, nz=100):
    # Сохраняет часть поверхности с |y| <= ymax и кривые в секущих плоскостях
    xs = [X_MIN + (X_MAX - X_MIN) * i / nx for i in range(nx + 1)]
    zs = [X_MIN + (X_MAX - X_MIN) * j / nz for j in range(nz + 1)]
    vertices, numbers = [], {}

    def number(p):
        # совпадающие вершины соседних граней записываются один раз
        key = tuple(round(c, 6) for c in p)
        if key not in numbers:
            vertices.append(key)
            numbers[key] = len(vertices)         # нумерация с 1
        return numbers[key]

    faces = []
    for j in range(nz):
        for i in range(nx):
            cell = [(x, surface(x, z), z) for x, z in
                    ((xs[i], zs[j]), (xs[i], zs[j + 1]), (xs[i + 1], zs[j + 1]), (xs[i + 1], zs[j]))]
            for sign in (1, -1):
                cell = clip_polygon(cell, view.ymax, sign)
            face = list(dict.fromkeys(number(p) for p in cell))
            if len(face) >= 3:
                faces.append(face)
    surface_size = len(vertices)

    lines3d = []
    axis, values = cutting_planes(view, count)
    for value in values:
        line = []
        for i in range(nx + 1):
            p = section_point(axis, value, xs[i])
            if abs(p[1]) <= view.ymax:
                line.append(number(p))
            else:
                if len(line) > 1:
                    lines3d.append(line)
                line = []
        if len(line) > 1:
            lines3d.append(line)

    def vertex(p):
        # высота сжимается так же, как на экране (View.point)
        x, y, z = p
        return f"v {x:.6f} {y * math.pi / view.ymax:.6f} {z:.6f}"

    out = ["# ЛР 14: y = 5 z^2 cos x - exp(10x - pi/2)", "o Surface"]
    out += [vertex(p) for p in vertices[:surface_size]]
    out += ["f " + " ".join(map(str, face)) for face in faces]
    out.append("o Sections")
    out += [vertex(p) for p in vertices[surface_size:]]
    out += ["l " + " ".join(map(str, line)) for line in lines3d]
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(out) + "\n")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Удаление невидимых линий — плавающий горизонт (вариант 5)")
        self.resize(1200, 800)
        self.image = None
        self.steps = None       # число обработанных плоскостей (None - все)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        left = QVBoxLayout()
        params = QGridLayout()

        self.edits = {}
        fields = (("w", "Ширина:", "800"), ("h", "Высота:", "700"),
                  ("n", "Плоскостей N:", "30"), ("theta", "Поворот θ, °:", "30"),
                  ("phi", "Наклон φ, °:", "30"), ("scale", "Масштаб:", "1"),
                  ("ymax", "Предел |y|:", "60"))
        for row, (key, text, value) in enumerate(fields):
            params.addWidget(QLabel(text), row, 0)
            edit = QLineEdit(value)
            edit.setFixedWidth(70)
            params.addWidget(edit, row, 1)
            self.edits[key] = edit
        left.addLayout(params)

        self.checks = {}
        for key, text, state in (("axes", "Координатные оси", True),
                                 ("grid", "Масштабная сетка", True),
                                 ("planes", "Секущие плоскости", False),
                                 ("hide", "Удалять невидимые линии", True),
                                 ("horizons", "Показать горизонты", False)):
            check = QCheckBox(text)
            check.setChecked(state)
            check.clicked.connect(self.redraw)
            left.addWidget(check)
            self.checks[key] = check

        buttons = QGridLayout()
        items = (("Построить", self.on_build), ("Сохранить", self.on_save),
                 ("Поворот ◄", lambda: self.change("theta", -15)),
                 ("Поворот ►", lambda: self.change("theta", 15)),
                 ("Наклон ▲", lambda: self.change("phi", 10)),
                 ("Наклон ▼", lambda: self.change("phi", -10)),
                 ("Масштаб +", lambda: self.zoom(1.25)),
                 ("Масштаб −", lambda: self.zoom(0.8)),
                 ("Шаг назад", lambda: self.step(-1)),
                 ("Шаг вперёд", lambda: self.step(1)))
        for i, (text, slot) in enumerate(items):
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            buttons.addWidget(btn, i // 2, i % 2)
        left.addLayout(buttons)
        btn_obj = QPushButton("Сохранить OBJ")
        btn_obj.clicked.connect(self.on_save_obj)
        left.addWidget(btn_obj)

        self.lbl_info = QLabel("")
        left.addWidget(self.lbl_info)
        left.addStretch(1)
        root.addLayout(left)

        self.canvas = QLabel("Нажмите «Построить»")
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setMinimumSize(600, 500)
        self.canvas.setStyleSheet("QLabel { border: 1px solid #888; }")
        root.addWidget(self.canvas, 1)

    def read_params(self):
        try:
            w, h, n = (int(self.edits[k].text()) for k in ("w", "h", "n"))
            theta, phi, scale, ymax = (
                float(self.edits[k].text().replace(",", "."))
                for k in ("theta", "phi", "scale", "ymax"))
            if not all(map(math.isfinite, (theta, phi, scale, ymax))):
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Ошибка", "Значения должны быть числами "
                                "(ширина, высота и N - целыми)")
            return None
        checks = (
            (100 <= w <= MAX_CANVAS and 100 <= h <= MAX_CANVAS,
             f"Ширина и высота должны быть от 100 до {MAX_CANVAS}"),
            (2 <= n <= 200, "N должно быть от 2 до 200"),
            (-90 < phi < 90, "Наклон φ должен быть больше -90° и меньше 90°"),
            (0.1 <= scale <= 10, "Масштаб должен быть от 0,1 до 10"),
            (1 <= ymax <= 1000, "Предел |y| должен быть от 1 до 1000"))
        for ok, message in checks:
            if not ok:
                QMessageBox.warning(self, "Ошибка", message)
                return None
        return w, h, theta, phi, scale, ymax, n

    def redraw(self):
        params = self.read_params()
        if params is None:
            return
        n = params[-1]
        steps = None if self.steps is None else min(self.steps, n)
        flags = {k: c.isChecked() for k, c in self.checks.items()}
        self.image = render(*params, steps=steps, **flags)
        axis, values = cutting_planes(View(*params[:6]), n)
        done = n if steps is None else steps
        text = f"Секущие плоскости: {axis} = const\nОбработано: {done} из {n}"
        if done:
            text += f"\nПоследняя: {axis} = {values[done - 1]:.3f}"
        self.lbl_info.setText(text)
        self.show_image()

    def show_image(self):
        if self.image is None:
            return
        pix = QPixmap.fromImage(numpy_to_qimage(self.image))
        self.canvas.setPixmap(pix.scaled(self.canvas.size(),
                                         Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))

    def on_build(self):
        self.steps = None
        self.redraw()

    def change(self, key, delta):
        if self.read_params() is None:
            return
        value = float(self.edits[key].text().replace(",", ".")) + delta
        value = max(-80, min(80, value)) if key == "phi" else value % 360
        self.edits[key].setText(f"{value:g}")
        self.redraw()

    def zoom(self, factor):
        if self.read_params() is None:
            return
        value = float(self.edits["scale"].text().replace(",", ".")) * factor
        self.edits["scale"].setText(f"{max(0.1, min(10, value)):.3g}")
        self.redraw()

    def wheelEvent(self, event):
        if event.angleDelta().y():
            self.zoom(1.25 if event.angleDelta().y() > 0 else 0.8)

    def step(self, delta):
        params = self.read_params()
        if params is None:
            return
        n = params[-1]
        if self.steps is None:
            current = 0 if delta > 0 else n
        else:
            current = min(self.steps, n)
        self.steps = max(0, min(n, current + delta))
        self.redraw()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.show_image()

    def on_save_obj(self):
        params = self.read_params()
        if params is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить модель", "surface_horizon.obj", "Wavefront OBJ (*.obj)")
        if not path:
            return
        try:
            save_obj(path, View(*params[:6]), params[-1])
        except OSError as error:
            QMessageBox.warning(self, "Ошибка", f"Не удалось сохранить файл: {error}")

    def on_save(self):
        if self.image is None:
            QMessageBox.warning(self, "Внимание", "Нечего сохранять")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", "result_horizon.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)")
        if path and not numpy_to_qimage(self.image).save(path):
            QMessageBox.warning(self, "Ошибка", "Не удалось сохранить файл")


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
