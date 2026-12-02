"""Allow running HybriLite CLI via `python -m hybrilite`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
