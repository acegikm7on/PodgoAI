"""Read-only PodgoAI Monitor GUI (optional ui extra)."""

__all__ = ["main"]


def main() -> int:
    from .app import main as _main

    return _main()
