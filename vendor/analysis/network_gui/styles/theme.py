"""Dark theme palette, color tokens, and QSS styling for Network Analysis Engine GUI."""

from __future__ import annotations

import math
from typing import Any, Dict


# Primary GUI Dark Palette (Feature 25 & E2E Contracts)
PALETTE: Dict[str, str] = {
    "bg": "#121212",               # Root dark background
    "surface": "#1e1e1e",          # Pane / Card surface
    "surface_variant": "#2d2d2d",  # Elevated surface / hover
    "surface_elevated": "#252525", # Dock headers & toolbars
    "accent": "#00adb5",           # Primary Cyan/Teal accent
    "accent_hover": "#00c4cc",     # Accent highlight
    "accent_dim": "#007a80",       # Accent muted
    "text": "#ffffff",             # Primary text (high contrast)
    "text_secondary": "#b0bec5",   # Secondary / muted text
    "text_disabled": "#666666",    # Disabled label text
    "border": "#333333",           # Pane border
    "border_active": "#00adb5",    # Focused pane border
    "scrollbar": "#3a3a3a",        # Scrollbar thumb
}

# 5 Physical Subsystem Color Tokens (Technical Guide p. 1 & E2E Tests)
SUBSET_COLORS: Dict[str, str] = {
    "S1_Hoisting": "#3498db",      # Blue
    "S2_Rotary": "#e67e22",        # Orange
    "S3_Hydraulics": "#00adb5",    # Cyan
    "S4_Depth": "#f1c40f",         # Gold
    "S5_Telemetry": "#9b59b6",     # Violet
}

# Subsystem display name aliases
SUBSET_NAME_MAP: Dict[str, str] = {
    "S1": "S1_Hoisting",
    "S2": "S2_Rotary",
    "S3": "S3_Hydraulics",
    "S4": "S4_Depth",
    "S5": "S5_Telemetry",
}

# Structural Condition Alert Color Tokens (Technical Guide p. 3 & E2E Tests)
ALERT_COLORS: Dict[str, str] = {
    "Nominal": "#2ecc71",                  # Green (Equilibrium)
    "Nominal Coupled Equilibrium": "#2ecc71",
    "Hydraulic-Rotary Break": "#e74c3c",   # Red (Coupling break)
    "Break": "#e74c3c",                    # Red alias
    "Pack-Off": "#8e44ad",                 # Purple (Annular loading)
    "Pack-Off Loading": "#8e44ad",
    "Stick-Slip": "#f39c12",               # Amber (Rotational shock)
    "Stick-Slip Shock": "#f39c12",
}

# Rig Activity State Barcode Color Tokens (Technical Guide p. 3 & E2E Tests)
ACTIVITY_COLORS: Dict[str, str] = {
    "Rotary Drilling": "#27ae60",          # Dark Green (49.7%)
    "Circulating": "#2980b9",              # Steel Blue (14.3%)
    "Reaming": "#d35400",                  # Rust Orange (2.7%)
    "Connection": "#7f8c8d",               # Muted Gray (1.0% spike suppression)
    "Connection Make/Break": "#7f8c8d",
    "Tripping": "#8e44ad",                 # Violet Purple (32.3%)
    "Tripping / Standby": "#8e44ad",
}


def _hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    """Converts a hex string (#RRGGBB) to (R, G, B) tuple."""
    hex_code = hex_code.lstrip("#")
    if len(hex_code) == 3:
        hex_code = "".join(c * 2 for c in hex_code)
    return int(hex_code[0:2], 16), int(hex_code[2:4], 16), int(hex_code[4:6], 16)


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    """Calculates relative luminance according to WCAG 2.1 specification."""
    srgb = [c / 255.0 for c in rgb]
    linear = [
        c / 12.92 if c <= 0.04045 else math.pow((c + 0.055) / 1.055, 2.4)
        for c in srgb
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def calculate_contrast_ratio(hex1: str, hex2: str) -> float:
    """Calculates WCAG 2.1 contrast ratio between two hex color codes."""
    l1 = _relative_luminance(_hex_to_rgb(hex1))
    l2 = _relative_luminance(_hex_to_rgb(hex2))
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def get_dark_qss() -> str:
    """Generates complete Qt Style Sheet (QSS) for dark theme."""
    return f"""
    QMainWindow {{
        background-color: {PALETTE['bg']};
        color: {PALETTE['text']};
    }}

    QWidget {{
        background-color: {PALETTE['bg']};
        color: {PALETTE['text']};
        font-family: 'Segoe UI', 'Ubuntu', 'Helvetica Neue', sans-serif;
        font-size: 12px;
    }}

    QDockWidget {{
        background-color: {PALETTE['surface']};
        color: {PALETTE['text']};
        border: 1px solid {PALETTE['border']};
        titlebar-close-icon: none;
        titlebar-normal-icon: none;
    }}

    QDockWidget::title {{
        background-color: {PALETTE['surface_elevated']};
        color: {PALETTE['accent']};
        text-align: left;
        padding: 6px 10px;
        font-weight: bold;
        border-bottom: 1px solid {PALETTE['border']};
    }}

    QStatusBar {{
        background-color: {PALETTE['surface']};
        color: {PALETTE['text_secondary']};
        border-top: 1px solid {PALETTE['border']};
    }}

    QStatusBar::item {{
        border: none;
        padding: 2px 8px;
    }}

    QLabel {{
        color: {PALETTE['text']};
        background: transparent;
    }}

    QPushButton {{
        background-color: {PALETTE['surface_variant']};
        color: {PALETTE['text']};
        border: 1px solid {PALETTE['border']};
        border-radius: 4px;
        padding: 6px 14px;
        font-weight: 500;
    }}

    QPushButton:hover {{
        background-color: {PALETTE['accent']};
        color: #ffffff;
        border: 1px solid {PALETTE['accent_hover']};
    }}

    QPushButton:pressed {{
        background-color: {PALETTE['accent_dim']};
    }}

    QPushButton:disabled {{
        background-color: {PALETTE['surface']};
        color: {PALETTE['text_disabled']};
        border: 1px solid {PALETTE['border']};
    }}

    QSlider::groove:horizontal {{
        height: 6px;
        background: {PALETTE['surface_variant']};
        border-radius: 3px;
    }}

    QSlider::sub-page:horizontal {{
        background: {PALETTE['accent']};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        background: {PALETTE['text']};
        border: 2px solid {PALETTE['accent']};
        width: 14px;
        margin-top: -4px;
        margin-bottom: -4px;
        border-radius: 7px;
    }}

    QToolTip {{
        background-color: {PALETTE['surface_elevated']};
        color: {PALETTE['text']};
        border: 1px solid {PALETTE['accent']};
        padding: 4px 8px;
        border-radius: 4px;
    }}

    QScrollBar:vertical {{
        background: {PALETTE['surface']};
        width: 10px;
        margin: 0px;
    }}

    QScrollBar::handle:vertical {{
        background: {PALETTE['scrollbar']};
        min-height: 20px;
        border-radius: 5px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {PALETTE['accent']};
    }}
    """.strip()


class DarkTheme:
    """Encapsulates the Dark Theme styling and palette helper methods."""

    PALETTE = PALETTE
    SUBSET_COLORS = SUBSET_COLORS
    ALERT_COLORS = ALERT_COLORS
    ACTIVITY_COLORS = ACTIVITY_COLORS

    @classmethod
    def get_stylesheet(cls) -> str:
        return get_dark_qss()

    @classmethod
    def get_subset_color(cls, subset_key: str) -> str:
        mapped = SUBSET_NAME_MAP.get(subset_key, subset_key)
        return cls.SUBSET_COLORS.get(mapped, cls.PALETTE["accent"])

    @classmethod
    def get_alert_color(cls, condition: str) -> str:
        return cls.ALERT_COLORS.get(condition, cls.ALERT_COLORS["Nominal"])

    @classmethod
    def get_activity_color(cls, state: str) -> str:
        return cls.ACTIVITY_COLORS.get(state, cls.PALETTE["surface_variant"])

    @classmethod
    def verify_contrast(cls, fg_key: str = "text", bg_key: str = "bg") -> float:
        fg = cls.PALETTE.get(fg_key, "#ffffff")
        bg = cls.PALETTE.get(bg_key, "#121212")
        return calculate_contrast_ratio(fg, bg)
