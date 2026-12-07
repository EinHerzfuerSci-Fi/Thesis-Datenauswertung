"""Gemeinsame pint-Registry fuer alle Auslegungsrechnungen.

pint kann Quantities aus zwei verschiedenen Registries nicht miteinander
verrechnen -- der Versuch scheitert mit einem irrefuehrenden
``DimensionalityError`` ("Cannot convert from '3 millimeter' ([length]) to
'a quantity of' ([length])"). Solange jedes Modul seine eigene Registry
anlegte, liessen sich Messkammer und Wendelkanal deshalb nicht koppeln:
ein ``v_kammer`` aus der Optikrechnung kam in
:func:`wendelkanal.zellvolumen` nicht an.

Dieses Modul haelt die eine Registry, die alle anderen importieren. Es hat
bewusst keine weiteren Abhaengigkeiten, damit die Importreihenfolge
beliebig bleibt.

Wer mit pint-pandas rechnet, muss zusaetzlich
``pint.set_application_registry(ureg)`` aufrufen -- pint-pandas greift
sonst auf eine eigene Anwendungsregistry zurueck und jede Rechnung
zwischen DataFrame-Spalten und Modul-Quantities scheitert.
"""

from __future__ import annotations

import pint
from pint import Quantity

__all__ = ["Q_", "Quantity", "als_anwendungsregistry", "ureg"]

ureg = pint.UnitRegistry()
Q_ = ureg.Quantity


def als_anwendungsregistry() -> None:
    """Diese Registry als pint-Anwendungsregistry setzen.

    Noetig, bevor pint-pandas benutzt wird. Als Funktion statt als
    Seiteneffekt beim Import, damit ein blosses ``import einheiten``
    keinen globalen Zustand veraendert.
    """
    pint.set_application_registry(ureg)
