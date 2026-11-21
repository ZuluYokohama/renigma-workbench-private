"""Qt compatibility layer for PyQt6 / PySide6 with pure-Python headless fallback.

Provides seamless execution in desktop workstation environments with displays,
as well as headless CI/sandbox environments where display servers or native
Qt libraries are absent.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


# Global framework detection
HAS_QT: bool = False
QT_FRAMEWORK: Optional[str] = None
IS_HEADLESS: bool = (
    os.environ.get("HEADLESS", "").lower() in ("1", "true", "yes")
    or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
    or os.environ.get("DISPLAY") is None
)

# Attempt to load PyQt6 or PySide6 unless forced mock
try:
    if os.environ.get("FORCE_MOCK_QT") != "1" and os.environ.get("NETWORK_GUI_FORCE_HEADLESS") != "1":
        from PyQt6 import QtCore, QtGui, QtWidgets
        from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
        from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
        from PyQt6.QtWidgets import (
            QApplication,
            QComboBox,
            QDockWidget,
            QFrame,
            QGridLayout,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QPushButton,
            QScrollArea,
            QSlider,
            QSplitter,
            QStatusBar,
            QVBoxLayout,
            QWidget,
        )
        HAS_QT = True
        QT_FRAMEWORK = "PyQt6"
except ImportError:
    try:
        if os.environ.get("FORCE_MOCK_QT") != "1" and os.environ.get("NETWORK_GUI_FORCE_HEADLESS") != "1":
            from PySide6 import QtCore, QtGui, QtWidgets
            from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal as pyqtSignal
            from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
            from PySide6.QtWidgets import (
                QApplication,
                QComboBox,
                QDockWidget,
                QFrame,
                QGridLayout,
                QHBoxLayout,
                QLabel,
                QMainWindow,
                QPushButton,
                QScrollArea,
                QSlider,
                QSplitter,
                QStatusBar,
                QVBoxLayout,
                QWidget,
            )
            HAS_QT = True
            QT_FRAMEWORK = "PySide6"
    except ImportError:
        pass


if not HAS_QT:
    # Pure-Python Headless / Offscreen Mock Qt Layer
    QT_FRAMEWORK = "HeadlessMock"

    class Qt:
        """Mock Qt namespace constants."""
        class DockWidgetArea:
            LeftDockWidgetArea = 0x1
            RightDockWidgetArea = 0x2
            TopDockWidgetArea = 0x4
            BottomDockWidgetArea = 0x8
            AllDockWidgetAreas = 0xF
            NoDockWidgetArea = 0x0

        LeftDockWidgetArea = DockWidgetArea.LeftDockWidgetArea
        RightDockWidgetArea = DockWidgetArea.RightDockWidgetArea
        TopDockWidgetArea = DockWidgetArea.TopDockWidgetArea
        BottomDockWidgetArea = DockWidgetArea.BottomDockWidgetArea
        AllDockWidgetAreas = DockWidgetArea.AllDockWidgetAreas
        NoDockWidgetArea = DockWidgetArea.NoDockWidgetArea

        class AlignmentFlag:
            AlignLeft = 0x0001
            AlignRight = 0x0002
            AlignHCenter = 0x0004
            AlignJustify = 0x0008
            AlignTop = 0x0020
            AlignBottom = 0x0040
            AlignVCenter = 0x0080
            AlignCenter = AlignVCenter | AlignHCenter

        AlignLeft = AlignmentFlag.AlignLeft
        AlignRight = AlignmentFlag.AlignRight
        AlignHCenter = AlignmentFlag.AlignHCenter
        AlignTop = AlignmentFlag.AlignTop
        AlignBottom = AlignmentFlag.AlignBottom
        AlignVCenter = AlignmentFlag.AlignVCenter
        AlignCenter = AlignmentFlag.AlignCenter

        class Orientation:
            Horizontal = 0x1
            Vertical = 0x2

        Horizontal = Orientation.Horizontal
        Vertical = Orientation.Vertical

    class pyqtSignal:
        """Mock Qt Signal/Slot mechanism."""
        def __init__(self, *types: Any):
            self.types = types
            self._callbacks: List[Callable[..., Any]] = []

        def connect(self, callback: Callable[..., Any]) -> None:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

        def disconnect(self, callback: Optional[Callable[..., Any]] = None) -> None:
            if callback is None:
                self._callbacks.clear()
            elif callback in self._callbacks:
                self._callbacks.remove(callback)

        def emit(self, *args: Any, **kwargs: Any) -> None:
            for cb in list(self._callbacks):
                try:
                    cb(*args, **kwargs)
                except Exception as e:
                    print(f"Error in signal callback {cb}: {e}", file=sys.stderr)

    Signal = pyqtSignal

    class QPointF:
        """Mock 2D float point."""
        def __init__(self, x: float = 0.0, y: float = 0.0):
            self._x = float(x)
            self._y = float(y)

        def x(self) -> float:
            return self._x

        def y(self) -> float:
            return self._y

        def setX(self, x: float) -> None:
            self._x = float(x)

        def setY(self, y: float) -> None:
            self._y = float(y)

    class QRectF:
        """Mock 2D float rectangle."""
        def __init__(self, x: float = 0.0, y: float = 0.0, w: float = 0.0, h: float = 0.0):
            self._x = float(x)
            self._y = float(y)
            self._w = float(w)
            self._h = float(h)

        def x(self) -> float:
            return self._x

        def y(self) -> float:
            return self._y

        def width(self) -> float:
            return self._w

        def height(self) -> float:
            return self._h

    class QColor:
        """Mock QColor."""
        def __init__(self, *args: Any):
            self.args = args

        def name(self) -> str:
            if len(self.args) >= 1 and isinstance(self.args[0], str):
                return self.args[0]
            return "#ffffff"

    class QPen:
        """Mock QPen."""
        def __init__(self, *args: Any):
            self.args = args

        def setColor(self, color: Any) -> None:
            pass

        def setWidth(self, width: int) -> None:
            pass

    class QBrush:
        """Mock QBrush."""
        def __init__(self, *args: Any):
            self.args = args

        def setColor(self, color: Any) -> None:
            pass

    class QFont:
        """Mock QFont."""
        def __init__(self, *args: Any):
            self.args = args

        def setPointSize(self, size: int) -> None:
            pass

        def setBold(self, bold: bool) -> None:
            pass

    class QPainterPath:
        """Mock QPainterPath."""
        def __init__(self):
            self.elements: List[Any] = []

        def moveTo(self, *args: Any) -> None:
            self.elements.append(("moveTo", args))

        def lineTo(self, *args: Any) -> None:
            self.elements.append(("lineTo", args))

        def quadTo(self, *args: Any) -> None:
            self.elements.append(("quadTo", args))

        def cubicTo(self, *args: Any) -> None:
            self.elements.append(("cubicTo", args))

    class QPainter:
        """Mock QPainter."""
        def __init__(self, device: Any = None):
            self.device = device

        def begin(self, device: Any) -> bool:
            return True

        def end(self) -> bool:
            return True

        def setPen(self, pen: Any) -> None:
            pass

        def setBrush(self, brush: Any) -> None:
            pass

        def setFont(self, font: Any) -> None:
            pass

        def drawRect(self, *args: Any) -> None:
            pass

        def drawLine(self, *args: Any) -> None:
            pass

        def drawText(self, *args: Any) -> None:
            pass

        def drawPath(self, *args: Any) -> None:
            pass

        def drawEllipse(self, *args: Any) -> None:
            pass

    class QTimer:
        """Mock QTimer for stepping / live playback."""
        def __init__(self, parent: Any = None):
            self.parent = parent
            self.interval_ms = 1000
            self.is_active = False
            self.timeout = pyqtSignal()

        def setInterval(self, msec: int) -> None:
            self.interval_ms = msec

        def start(self, msec: Optional[int] = None) -> None:
            if msec is not None:
                self.interval_ms = msec
            self.is_active = True

        def stop(self) -> None:
            self.is_active = False

        def isActive(self) -> bool:
            return self.is_active

        def tick(self) -> None:
            """Simulates a timer tick in headless tests."""
            if self.is_active:
                self.timeout.emit()

    class QWidget:
        """Mock base QWidget."""
        def __init__(self, parent: Optional[QWidget] = None):
            self.parent_widget = parent
            self._layout = None
            self.visible = False
            self._enabled = True
            self._object_name = ""
            self._window_title = ""
            self._width = 640
            self._height = 480
            self._min_width = 0
            self._min_height = 0
            self._style_sheet = ""
            self._tool_tip = ""

        def setLayout(self, layout: Any) -> None:
            self._layout = layout

        def layout(self) -> Optional[Any]:
            return self._layout

        def resize(self, w: int, h: int) -> None:
            self._width = max(w, self._min_width)
            self._height = max(h, self._min_height)

        def setMinimumSize(self, w: int, h: int) -> None:
            self._min_width = w
            self._min_height = h
            self.resize(self._width, self._height)

        def setMinimumHeight(self, h: int) -> None:
            self._min_height = h
            self.resize(self._width, self._height)

        def setMinimumWidth(self, w: int) -> None:
            self._min_width = w
            self.resize(self._width, self._height)

        def width(self) -> int:
            return self._width

        def height(self) -> int:
            return self._height

        def show(self) -> None:
            self.visible = True

        def hide(self) -> None:
            self.visible = False

        def isVisible(self) -> bool:
            return self.visible

        def setEnabled(self, enabled: bool) -> None:
            self._enabled = enabled

        def isEnabled(self) -> bool:
            return self._enabled

        def setObjectName(self, name: str) -> None:
            self._object_name = name

        def objectName(self) -> str:
            return self._object_name

        def setWindowTitle(self, title: str) -> None:
            self._window_title = title

        def windowTitle(self) -> str:
            return self._window_title

        def setStyleSheet(self, style: str) -> None:
            self._style_sheet = style

        def styleSheet(self) -> str:
            return self._style_sheet

        def setToolTip(self, text: str) -> None:
            self._tool_tip = text

        def toolTip(self) -> str:
            return self._tool_tip

        def close(self) -> bool:
            self.visible = False
            return True

        def update(self) -> None:
            pass

        def repaint(self) -> None:
            pass

    class QLabel(QWidget):
        def __init__(self, text: str = "", parent: Optional[QWidget] = None):
            super().__init__(parent)
            self._text = str(text)

        def setText(self, text: str) -> None:
            self._text = str(text)

        def text(self) -> str:
            return self._text

        def setAlignment(self, align: Any) -> None:
            pass

    class QPushButton(QWidget):
        def __init__(self, text: str = "", parent: Optional[QWidget] = None):
            super().__init__(parent)
            self._text = text
            self._enabled = True
            self.clicked = pyqtSignal()

        def setText(self, text: str) -> None:
            self._text = text

        def text(self) -> str:
            return self._text

        def setEnabled(self, enabled: bool) -> None:
            self._enabled = enabled

        def isEnabled(self) -> bool:
            return self._enabled

        def click(self) -> None:
            if self._enabled:
                self.clicked.emit()

    class QSlider(QWidget):
        def __init__(self, orientation: Any = Qt.Orientation.Horizontal, parent: Optional[QWidget] = None):
            super().__init__(parent)
            self.orientation = orientation
            self._min = 0
            self._max = 100
            self._value = 0
            self.valueChanged = pyqtSignal(int)

        def setMinimum(self, val: int) -> None:
            self._min = val

        def setMaximum(self, val: int) -> None:
            self._max = val

        def setRange(self, min_val: int, max_val: int) -> None:
            self._min = min_val
            self._max = max_val

        def setValue(self, val: int) -> None:
            clamped = max(self._min, min(self._max, val))
            if clamped != self._value:
                self._value = clamped
                self.valueChanged.emit(self._value)

        def value(self) -> int:
            return self._value

    class QComboBox(QWidget):
        def __init__(self, parent: Optional[QWidget] = None):
            super().__init__(parent)
            self.items: List[str] = []
            self._current_index = -1
            self.currentTextChanged = pyqtSignal(str)

        def addItem(self, text: str) -> None:
            self.items.append(text)
            if self._current_index == -1:
                self._current_index = 0

        def currentText(self) -> str:
            if 0 <= self._current_index < len(self.items):
                return self.items[self._current_index]
            return ""

        def setCurrentText(self, text: str) -> None:
            if text in self.items:
                self._current_index = self.items.index(text)
                self.currentTextChanged.emit(text)

    class QFrame(QWidget):
        Shape = Any
        Shadow = Any
        Box = 1
        StyledPanel = 2
        Plain = 1
        Sunken = 2
        Raised = 3

        def setFrameShape(self, shape: Any) -> None:
            pass

        def setFrameShadow(self, shadow: Any) -> None:
            pass

    class QSplitter(QWidget):
        def __init__(self, orientation: Any = Qt.Orientation.Horizontal, parent: Optional[QWidget] = None):
            super().__init__(parent)
            self.widgets: List[QWidget] = []

        def addWidget(self, widget: QWidget) -> None:
            self.widgets.append(widget)

    class QScrollArea(QWidget):
        def setWidget(self, widget: QWidget) -> None:
            pass

        def setWidgetResizable(self, resizable: bool) -> None:
            pass

    class QLayout:
        def __init__(self, parent: Optional[QWidget] = None):
            self.parent = parent
            self.widgets: List[QWidget] = []
            self._margins = (0, 0, 0, 0)
            self._spacing = 0

        def addWidget(self, widget: QWidget, stretch: int = 0) -> None:
            self.widgets.append(widget)

        def addLayout(self, layout: Any) -> None:
            pass

        def addStretch(self, stretch: int = 0) -> None:
            pass

        def setContentsMargins(self, left: int, top: int, right: int, bottom: int) -> None:
            self._margins = (left, top, right, bottom)

        def setSpacing(self, spacing: int) -> None:
            self._spacing = spacing

    class QVBoxLayout(QLayout):
        pass

    class QHBoxLayout(QLayout):
        pass

    class QGridLayout(QLayout):
        def addWidget(self, widget: QWidget, row: int, col: int, rowspan: int = 1, colspan: int = 1) -> None:
            self.widgets.append(widget)

    class QStatusBar(QWidget):
        def __init__(self, parent: Optional[QWidget] = None):
            super().__init__(parent)
            self._message = ""
            self._permanent_widgets: List[QWidget] = []

        def showMessage(self, message: str, timeout: int = 0) -> None:
            self._message = message

        def currentMessage(self) -> str:
            return self._message

        def clearMessage(self) -> None:
            self._message = ""

        def addPermanentWidget(self, widget: QWidget, stretch: int = 0) -> None:
            self._permanent_widgets.append(widget)

    class QDockWidget(QWidget):
        class DockWidgetFeature:
            DockWidgetClosable = 0x01
            DockWidgetMovable = 0x02
            DockWidgetFloatable = 0x04
            DockWidgetVerticalTitleBar = 0x08
            AllDockWidgetFeatures = 0x07
            NoDockWidgetFeatures = 0x00

        def __init__(self, title: str = "", parent: Optional[QWidget] = None):
            super().__init__(parent)
            self._title = title
            self._inner_widget: Optional[QWidget] = None
            self._features = 0x07
            self._allowed_areas = Qt.AllDockWidgetAreas

        def setWidget(self, widget: QWidget) -> None:
            self._inner_widget = widget

        def widget(self) -> Optional[QWidget]:
            return self._inner_widget

        def setWindowTitle(self, title: str) -> None:
            self._title = title

        def windowTitle(self) -> str:
            return self._title

        def setFeatures(self, features: int) -> None:
            self._features = features

        def setAllowedAreas(self, areas: int) -> None:
            self._allowed_areas = areas

    class QMainWindow(QWidget):
        def __init__(self, parent: Optional[QWidget] = None):
            super().__init__(parent)
            self._title = ""
            self._central_widget: Optional[QWidget] = None
            self._status_bar = QStatusBar(self)
            self._docks: Dict[str, QDockWidget] = {}
            self.resize(1280, 800)

        def setWindowTitle(self, title: str) -> None:
            self._title = title

        def windowTitle(self) -> str:
            return self._title

        def setCentralWidget(self, widget: QWidget) -> None:
            self._central_widget = widget

        def centralWidget(self) -> Optional[QWidget]:
            return self._central_widget

        def statusBar(self) -> QStatusBar:
            return self._status_bar

        def addDockWidget(self, area: int, dock: QDockWidget) -> None:
            title = dock.windowTitle()
            self._docks[title] = dock

        def findChild(self, cls: Any, name: Optional[str] = None) -> Any:
            return None

    class QApplication:
        _instance: Optional[QApplication] = None

        def __init__(self, argv: Optional[List[str]] = None):
            QApplication._instance = self
            self.argv = argv or sys.argv
            self._style_sheet = ""
            self._exit_code = 0

        @classmethod
        def instance(cls) -> Optional[QApplication]:
            return cls._instance

        def setStyleSheet(self, style: str) -> None:
            self._style_sheet = style

        def styleSheet(self) -> str:
            return self._style_sheet

        def exec(self) -> int:
            return self._exit_code

        def exec_(self) -> int:
            return self.exec()

        def quit(self) -> None:
            self._exit_code = 0

        def processEvents(self) -> None:
            pass
