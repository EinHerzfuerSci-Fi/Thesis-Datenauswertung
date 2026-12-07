"""Pruefungen, die fuer alle Auslegungsmodule gelten."""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pytest

MODULE = sorted(
    p.stem
    for p in (Path(__file__).parent.parent).glob("*.py")
    if not p.name.startswith("_")
)


def test_module_gefunden():
    assert {"einheiten", "optische_auslegung", "signalbudget", "wendelkanal"} <= set(
        MODULE
    )


@pytest.mark.parametrize("name", MODULE)
def test_modul_uebersetzt_ohne_warnung(name):
    """Faengt Escape-Sequenzen in Docstrings ab.

    ``**Halb**\\ winkel`` ist in einem gewoehnlichen String eine
    ungueltige Escape-Sequenz und wird ab Python 3.12 als
    SyntaxWarning gemeldet, kuenftig als Fehler. Betroffene Docstrings
    gehoeren als ``r\"\"\"`` geschrieben.
    """
    quelle = (Path(__file__).parent.parent / f"{name}.py").read_text()
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(quelle, f"{name}.py", "exec")


@pytest.mark.parametrize("name", MODULE)
def test_alle_exporte_existieren(name):
    """__all__ darf keine Namen nennen, die es nicht gibt."""
    modul = importlib.import_module(name)
    for export in getattr(modul, "__all__", []):
        assert hasattr(modul, export), f"{name}.__all__ nennt {export!r}"


def test_alle_module_teilen_eine_registry():
    """Ohne gemeinsame Registry lassen sich die Rechnungen nicht koppeln."""
    import einheiten
    import optische_auslegung
    import signalbudget
    import wendelkanal

    assert optische_auslegung.ureg is einheiten.ureg
    assert wendelkanal.ureg is einheiten.ureg
    assert signalbudget.ureg is einheiten.ureg

    # Der Fall, der frueher scheiterte: Kammervolumen aus der Optik in
    # die Hydraulik reichen.
    geo = wendelkanal.geometrie_zu_kennwerten(
        r_wendel=wendelkanal.Q_(15, "mm"),
        d_kanal=wendelkanal.Q_(6, "mm"),
        s_wendel=wendelkanal.Q_(13, "mm"),
        n_wendel=2.0,
    )
    v = wendelkanal.zellvolumen(
        optische_auslegung.Q_(12.0, "mL"), geo.a_kanal, geo.l_kanal
    )
    assert v.m_as("mL") > 12.0
