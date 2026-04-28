import logging


RESET = "\033[0m"
BOLD = "\033[1m"
COLORS = {
    "INFO": "\033[36m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[35m",
    "DEBUG": "\033[90m",
}
BADGE_COLORS = {
    "blue": "\033[34m",
    "cyan": "\033[36m",
    "green": "\033[32m",
    "magenta": "\033[35m",
    "red": "\033[31m",
    "yellow": "\033[33m",
    "gray": "\033[90m",
}


class ColorFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        color = COLORS.get(record.levelname, "")
        return f"{color}{message}{RESET}" if color else message


def badge(label: str, color: str = "cyan") -> str:
    badge_color = BADGE_COLORS.get(color, BADGE_COLORS["cyan"])
    return f"{badge_color}{BOLD}[{label.upper()}]{RESET}"


def kv(label: str, value: object, color: str = "gray") -> str:
    label_color = BADGE_COLORS.get(color, BADGE_COLORS["gray"])
    return f"{label_color}{label}{RESET}={value}"


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(ColorFormatter("[%(levelname)s] %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)

