"""Gemeinsame Vorgaben der Auslegungstests."""

from __future__ import annotations

import pytest

from einheiten import Q_
from messkammer import Kammer, Modus, Port


def _port(name, d_bohrung_mm, bautiefe_mm, versatz_mm=0.0):
    return Port(
        name=name,
        achse=(1.0, 0.0, 0.0),
        bohrung_d=Q_(d_bohrung_mm, "mm"),
        bautiefe=Q_(bautiefe_mm, "mm"),
        t_fenster=Q_(2.0, "mm"),
        versatz=Q_(versatz_mm, "mm"),
    )


@pytest.fixture
def kammer() -> Kammer:
    """Beispielkammer: Quader mit drei Ports.

    PLATZHALTERMASSE. Durch die Masse der vorhandenen Kammer ersetzen,
    sobald sie vorliegen -- dieselbe Kennzeichnung wie bei
    ZUSATZ_SEGMENTE im Wasserstrom-Arbeitsheft.
    """
    return Kammer(
        breite=Q_(30.0, "mm"),
        tiefe=Q_(30.0, "mm"),
        hoehe=Q_(20.0, "mm"),
        ports={
            "A": _port("A Detektor", 8.0, 12.0),
            "B": _port("B weisse LED", 8.0, 12.0),
            "C": _port("C NIR und blau", 6.0, 20.0),
        },
    )


@pytest.fixture
def modi() -> list[Modus]:
    """Die drei Messungen, die sich diese Kammer teilen."""
    return [
        Modus(
            name="Truebung",
            quelle="C",
            lambda_=Q_(860, "nm"),
            soll_winkel=Q_(90, "deg"),
            fenster=(Q_(20, "deg"), Q_(30, "deg")),
            norm_winkel=True,
        ),
        Modus("Fluoreszenz", "C", Q_(450, "nm"), Q_(90, "deg")),
        Modus("Reflexion und Farbe", "B", Q_(550, "nm"), Q_(0, "deg")),
    ]
