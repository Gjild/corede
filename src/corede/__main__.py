"""Module entrypoint for ``python -m corede``."""

from __future__ import annotations

import sys

from corede.cli import main

if __name__ == "__main__":
    sys.exit(main())
