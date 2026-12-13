"""Reading the settings of one section of the config file."""

from collections.abc import Iterable
from pathlib import Path


class ConfigError(Exception):
    pass


def copy_settings(target: object, section: dict, keys: Iterable[str]) -> None:
    """Copy the given keys from a TOML section, converted to the type of the default."""
    for key in keys:
        if key in section:
            setattr(target, key, type(getattr(target, key))(section[key]))


def secret(section: dict, key: str, base: Path) -> str:
    """Read `key` directly, or from `key_file` (relative paths resolve next to the config)."""
    if section.get(f"{key}_file"):
        secret_path = Path(section[f"{key}_file"])
        if not secret_path.is_absolute():
            secret_path = base / secret_path
        return secret_path.read_text().strip()
    return str(section.get(key, ""))
