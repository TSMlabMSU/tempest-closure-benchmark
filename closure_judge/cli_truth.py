"""Thin CLI shim exposing `python -m closure_judge truth` via cli_library."""
from .cli_library import cmd_truth as main, truth_parser as parser

__all__ = ["main", "parser"]
