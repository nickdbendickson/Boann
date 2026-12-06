#!/usr/bin/env python3
"""Boann's command line from a checkout: python3 boann.py run DECK.par|CASE.toml [--solver ...].
Same as `python3 -m boann.hydro.cli` or the installed `boann` command."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boann.hydro import cli  # noqa: E402

if __name__ == "__main__":
    sys.exit(cli.main(["boann"] + sys.argv[1:]))
