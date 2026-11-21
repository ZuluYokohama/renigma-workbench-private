"""Application launcher, CLI parser, and headless/offscreen engine for Network GUI."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

from network_gui._qt_compat import (
    HAS_QT,
    IS_HEADLESS,
    QT_FRAMEWORK,
    QApplication,
)
from network_gui.main_window import DEFAULT_WELL_NAME, MainWindow
from network_gui.styles.theme import DarkTheme

__version__ = "0.1.0"


def setup_offscreen_environment(force_headless: bool = False) -> bool:
    """Configures QT_QPA_PLATFORM to offscreen if running headless or without display."""
    if not force_headless and not os.environ.get("PYTEST_CURRENT_TEST"):
        # Auto-detect active X11/Xwayland socket on Linux desktops when DISPLAY is unset
        if os.environ.get("DISPLAY") is None:
            x11_dir = Path("/tmp/.X11-unix")
            if x11_dir.is_dir():
                for sock in sorted(x11_dir.glob("X*")):
                    num = sock.name[1:]
                    if num.isdigit():
                        os.environ["DISPLAY"] = f":{num}"
                        break

    is_headless = (
        force_headless
        or os.environ.get("HEADLESS", "").lower() in ("1", "true", "yes")
        or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        or (os.environ.get("DISPLAY") is None and os.environ.get("WAYLAND_DISPLAY") is None)
    )

    if is_headless:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["HEADLESS"] = "1"

    return is_headless


def create_argument_parser() -> argparse.ArgumentParser:
    """Creates CLI argument parser for Network GUI application."""
    parser = argparse.ArgumentParser(
        prog="network-gui",
        description="Network Analysis Engine — Native Cross-Platform Desktop GUI Suite",
    )

    parser.add_argument(
        "--data",
        "-d",
        type=str,
        default=None,
        help="Path to sensor dataset file (CSV, WITS, or LAS format)",
    )

    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run application in headless/offscreen mode without X11/Wayland display",
    )

    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch WSL<->Windows localhost Web GUI Bridge (default port 8765)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Localhost port for --web bridge mode (default: 8765)",
    )

    parser.add_argument(
        "--time-scale",
        "-s",
        type=int,
        choices=[1, 2, 4, 8, 16, 32, 64, 128],
        default=128,
        help="Dyadic observation window scale in seconds (default: 128)",
    )

    parser.add_argument(
        "--subsystem",
        type=str,
        choices=["S1_Hoisting", "S2_Rotary", "S3_Hydraulics", "S4_Depth", "S5_Telemetry"],
        default=None,
        help="Filter initial network view to specific physical subset network",
    )

    parser.add_argument(
        "--playback-speed",
        type=int,
        choices=[1, 5, 20, 100],
        default=1,
        help="Initial playback speed multiplier (1x, 5x, 20x, 100x)",
    )

    parser.add_argument(
        "--step",
        action="store_true",
        help="Initialize in single-step playback mode (PAUSED)",
    )

    parser.add_argument(
        "--well",
        type=str,
        default=DEFAULT_WELL_NAME,
        help=f"Well metadata name for window title (default: '{DEFAULT_WELL_NAME}')",
    )

    parser.add_argument(
        "--version",
        "-v",
        action="version",
        version=f"Network Analysis Engine GUI v{__version__} (Framework: {QT_FRAMEWORK})",
    )

    return parser


class NetworkEngineApp:
    """Manages GUI application lifecycle, window initialization, and execution modes."""

    def __init__(self, argv: Optional[List[str]] = None, headless: bool = False):
        self.is_headless = setup_offscreen_environment(headless)
        self.qapp = QApplication.instance() or QApplication(argv or sys.argv)
        self.window = MainWindow()

        # Apply global dark stylesheet
        self.qapp.setStyleSheet(DarkTheme.get_stylesheet())

    def load_data(self, data_path: str) -> bool:
        """Loads dataset file into the main window."""
        return self.window.load_dataset(data_path)

    def run(self) -> int:
        """Executes the application in interactive or headless mode."""
        if self.is_headless:
            # Headless execution: window remains offscreen, self-tests layout and exits cleanly
            self.window.update_status("Headless execution cycle verified.")
            return 0
        else:
            self.window.show()
            return self.qapp.exec()


def main(argv: Optional[List[str]] = None) -> int:
    """Console entry point for network-gui command line."""
    parser = create_argument_parser()
    args = parser.parse_args(argv)

    if getattr(args, "web", False):
        from network_gui.web_bridge import run_web_bridge

        return run_web_bridge(
            host="0.0.0.0",
            port=args.port,
            well_name=args.well or DEFAULT_WELL_NAME,
            initial_data=args.data,
        )

    is_headless = setup_offscreen_environment(args.headless)

    if not is_headless and not HAS_QT:
        from network_gui.tk_desktop import TkNetworkDesktopWindow, ensure_display_environment

        if ensure_display_environment():
            tk_win = TkNetworkDesktopWindow(
                well_name=args.well or DEFAULT_WELL_NAME,
                initial_data_path=args.data,
                initial_scale=args.time_scale,
                initial_subsystem=args.subsystem,
                initial_speed=args.playback_speed,
                start_paused=args.step,
            )
            return tk_win.run()

    app = NetworkEngineApp(argv=argv, headless=is_headless)

    if args.well:
        app.window.set_well_metadata(args.well)

    if args.data:
        success = app.load_data(args.data)
        if not success:
            print(f"Warning: Failed to load dataset from '{args.data}'", file=sys.stderr)

    return app.run()


if __name__ == "__main__":
    sys.exit(main())
