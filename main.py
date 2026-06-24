from __future__ import annotations

import logging
import sys

import customtkinter as ctk

from gui import App

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

ctk.set_appearance_mode("system")
ctk.set_default_color_theme("blue")

if __name__ == "__main__":
    app = App()
    app.mainloop()
