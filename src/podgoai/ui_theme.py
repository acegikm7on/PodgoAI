"""Shared Light/Dark palettes for recorder and Monitor GUIs."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

#: Official PGModelCatalog.json category hues (POD Go Edit). Same keys as
#: ``catalog.display_category()``. Saturation/value are remapped for themes.
#: POD Go Edit footswitch / snapshot LED palette (index = FS_COLOR_NAMES).
FS_LED_COLORS: tuple[str, ...] = (
    "#9a9a9a",  # Auto
    "#e8e8e8",  # White
    "#e23b3b",  # Red
    "#c45a12",  # Dark Orange
    "#e0892a",  # Light Orange
    "#d4c01e",  # Yellow
    "#2fbf4a",  # Green
    "#2eb8b0",  # Turquoise
    "#3b7dde",  # Blue
    "#8b5cf6",  # Violet
    "#e056a0",  # Pink
    "#4a4a4a",  # Off
)


def fs_led_color(index: int | None) -> str:
    if index is None or not 0 <= int(index) < len(FS_LED_COLORS):
        return FS_LED_COLORS[0]
    return FS_LED_COLORS[int(index)]


def themed_led_color(index: int | None, theme: dict[str, str]) -> str:
    """Keep LED hue; remap S/V for the recorder theme. Auto/Off stay neutral."""
    if index in (None, 0, 11):
        return theme["muted"]
    color = QColor(fs_led_color(index))
    h, s, v, a = color.getHsvF()
    if h < 0:
        return theme["ink"]
    if theme_is_dark(theme):
        s = min(1.0, s * 0.55 + 0.08)
        v = min(1.0, max(0.42, v * 0.58 + 0.12))
    else:
        s = min(1.0, s * 0.48 + 0.10)
        v = min(1.0, max(0.45, v * 0.55 + 0.22))
    return QColor.fromHsvF(h, s, v, a).name()


def footswitch_accent(
    entry: dict,
    chain: list[dict],
    theme: dict[str, str],
) -> str:
    """Custom LED when set; Auto uses a single assigned category hue if unique."""
    index = entry.get("color", 0)
    if index not in (None, 0):
        return themed_led_color(index, theme)
    slots = set(entry.get("bypass_slots") or [])
    slots.update(
        c["slot"]
        for c in entry.get("controls") or []
        if isinstance(c.get("slot"), int)
    )
    categories = {
        block.get("category")
        for block in chain
        if block.get("slot") in slots
        and not block.get("empty")
        and block.get("category")
    }
    if len(categories) == 1:
        return category_accent(next(iter(categories)), theme)
    return theme["muted"]


CATEGORY_COLORS: dict[str | None, str] = {
    "Amp": "#DD1111",
    "Cab": "#DD1111",
    "Dist": "#f5901e",
    "Dyn": "#DDCC00",
    "EQ": "#DDCC00",
    "Mod": "#0094E9",
    "Delay": "#00CC00",
    "Reverb": "#FF5C00",
    "Pitch": "#AD46E2",
    "Filter": "#AD46E2",
    "Wah": "#A844DB",
    "Vol": "#38A696",
    "Send/Return": "#9C9C9C",
    "Looper": "#9C9C9C",
    "Otros": "#9C9C9C",
    None: "#606060",
}

PALETTES = {
    "light": {
        "ground": "#f3ecdf",
        "ink": "#2a2118",
        "muted": "#8a7560",
        "line": "#e4d5c0",
        "row": "#fbf6ee",
        "selected": "#edd8b8",
        "record": "#c2412d",
        "play": "#1f6b4a",
        "track": "#d9cbb6",
        "editing": "#1f6b4a",
        "editing_bg": "#e4efe8",
        "both": "#c2412d",
        "both_bg": "#f5e4de",
        "bar": "#1f6b4a",
        "ghost": "#c4a574",
        "bar_track": "#e4d5c0",
        "badge_ok": "#1f6b4a",
        "badge_warn": "#c2412d",
    },
    "dark": {
        "ground": "#14110e",
        "ink": "#f6efe6",
        "muted": "#b3a394",
        "line": "#3a322b",
        "row": "#1c1814",
        "selected": "#2e261e",
        "record": "#ff7a59",
        "play": "#7dcea0",
        "track": "#4a3d32",
        "edge": "#827c73",
        "editing": "#7dcea0",
        "editing_bg": "#1e2a22",
        "both": "#ff7a59",
        "both_bg": "#2a1c16",
        "bar": "#7dcea0",
        "ghost": "#8a6e45",
        "bar_track": "#3a322b",
        "badge_ok": "#7dcea0",
        "badge_warn": "#ff7a59",
    },
}


def system_dark() -> bool:
    app = QApplication.instance()
    if app is None:
        return False
    scheme = app.styleHints().colorScheme()
    if scheme == Qt.ColorScheme.Dark:
        return True
    if scheme == Qt.ColorScheme.Light:
        return False
    return app.palette().window().color().lightness() < 128


def resolve_theme(choice: str = "system") -> dict[str, str]:
    """Return a palette copy for ``system`` / ``light`` / ``dark``."""
    if choice == "system":
        dark = system_dark()
    else:
        dark = choice == "dark"
    return dict(PALETTES["dark" if dark else "light"])


def theme_is_dark(theme: dict[str, str]) -> bool:
    return QColor(theme["ground"]).lightness() < 128


def category_hue(category: str | None) -> str:
    """Official hex hue for a display category."""
    return CATEGORY_COLORS.get(category, CATEGORY_COLORS["Otros"])


def category_accent(category: str | None, theme: dict[str, str]) -> str:
    """Keep POD Go Edit hue; retune S/V for the recorder Light/Dark look."""
    c = QColor(category_hue(category))
    h, s, v, a = c.getHsvF()
    if h < 0:
        h = 0.0
    if theme_is_dark(theme):
        # Soften neon on charcoal ground.
        s = min(1.0, s * 0.55 + 0.08)
        v = min(1.0, max(0.42, v * 0.58 + 0.12))
    else:
        # Cream UI: muted chalky accents (≈ suggested Monitor palette).
        s = min(1.0, s * 0.48 + 0.10)
        v = min(1.0, max(0.45, v * 0.55 + 0.22))
    return QColor.fromHsvF(h, s, v, a).name()


def category_tint(theme: dict[str, str], accent: str, *, mix: float = 0.14) -> str:
    """Subtle card fill: theme row mixed toward the category accent."""
    base = QColor(theme.get("row", theme["ground"]))
    c = QColor(accent)
    m = max(0.0, min(1.0, mix))
    return QColor(
        round(base.red() * (1 - m) + c.red() * m),
        round(base.green() * (1 - m) + c.green() * m),
        round(base.blue() * (1 - m) + c.blue() * m),
    ).name()


def category_dimmed(accent: str) -> str:
    """Bypassed block: lower saturation and value, same hue."""
    c = QColor(accent)
    h, s, v, a = c.getHsvF()
    if h < 0:
        h = 0.0
    return QColor.fromHsvF(h, s * 0.35, max(0.25, v * 0.55), a).name()
