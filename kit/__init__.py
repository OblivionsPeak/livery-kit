"""Livery Kit: build iRacing liveries from a short recipe and a measured car map."""
import sys
from pathlib import Path

__version__ = "0.23.0"


def root():
    """Folder holding cars/ and liveries/: beside the EXE when packaged, else the project folder."""
    if getattr(sys, "frozen", False):
        here = Path(sys.executable).resolve().parent
        if here.name == "LiveryKit-Studio" and (here.parent / "cars").is_dir():
            return here.parent
        return here
    return Path(__file__).resolve().parent.parent

