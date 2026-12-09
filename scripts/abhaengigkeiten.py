"""Schreibt DEPENDENCIES.md: direkte Abhängigkeiten mit installierter Version und Lizenz.

Die Namen stammen aus [project].dependencies in pyproject.toml, Version und Lizenz
aus den Metadaten der installierten Pakete. Die Tabelle zeigt also die Versionen,
mit denen tatsächlich gerechnet wurde, nicht die Untergrenzen aus pyproject.toml.

Aufruf aus der Projektwurzel:

    uv run python scripts/abhaengigkeiten.py
"""

import re
import tomllib
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

WURZEL = Path(__file__).resolve().parent.parent
ZIEL = WURZEL / "DEPENDENCIES.md"


def paketname(anforderung: str) -> str:
    """Schneidet Versionsangaben, Extras und Marker ab: 'pandas>=3.0' -> 'pandas'."""
    return re.split(r"[<>=~!\[;@ ]", anforderung, maxsplit=1)[0]


def lizenz(name: str) -> str:
    """Kurze Lizenzangabe in derselben Reihenfolge wie pip-licenses (--from=mixed).

    Zuerst die Trove-Klassifikatoren, dann der SPDX-Ausdruck, zuletzt das freie
    Feld License. Viele Pakete legen dort den ganzen Lizenztext ab, daher zählt
    nur dessen erste Zeile.
    """
    meta = distribution(name).metadata
    klassen = [
        k.split(" :: ")[-1]
        for k in meta.get_all("Classifier") or []
        if k.startswith("License ::")
    ]
    if klassen:
        return ", ".join(klassen)
    if ausdruck := meta.get("License-Expression"):
        return ausdruck
    if text := (meta.get("License") or "").strip():
        return text.splitlines()[0].strip()
    return "UNKNOWN"


def main() -> None:
    projekt = tomllib.loads((WURZEL / "pyproject.toml").read_text())["project"]
    zeilen = [
        "# Direkte Abhängigkeiten",
        "",
        "Erzeugt mit `uv run python scripts/abhaengigkeiten.py`.",
        "",
        "| Name | Version | Lizenz |",
        "|------|---------|--------|",
    ]
    for name in sorted(map(paketname, projekt["dependencies"]), key=str.lower):
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            zeilen.append(f"| {name} | nicht installiert | |")
            continue
        zeilen.append(f"| {dist.metadata['Name']} | {dist.version} | {lizenz(name)} |")
    ZIEL.write_text("\n".join(zeilen) + "\n", encoding="utf-8")
    print(f"{ZIEL.name}: {len(zeilen) - 6} Pakete")


if __name__ == "__main__":
    main()
