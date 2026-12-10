"""Gemeinsamer Auslegungspunkt der Messkammer.

Die Auslegung steht in drei Arbeitsheften, eines je Lichtquelle:

=======================  ==========================  ==================
Arbeitsheft              Messung                     Quelle
=======================  ==========================  ==================
``Messkammer_NIR.ipynb``   Truebung (ISO 7027-1)       NIR 860 nm, Port C
``Messkammer_Blau.ipynb``  Fluoreszenz                 blau, Port C
``Messkammer_VIS.ipynb``   Reflexion und Farbe         weiss, Port B
=======================  ==========================  ==================

Alle drei rechnen an **einer** Kammer und sehen durch **einen**
Blendenstapel vor dem Detektor. Was sie teilen, steht deshalb hier und
nicht in einem der Hefte -- sonst laufen drei Kopien derselben Zahl
auseinander. Was nur eine Quelle betrifft (Lochblendenstapel der
NIR-LED, Rohr der blauen LED), bleibt in ihrem Heft.

Der geteilte Blendenstapel wird im NIR-Heft **begruendet**, weil nur die
Truebungsmessung eine Winkelvorgabe hat. Die Stellgroessen dazu
(``OMEGA_SOLL``, ``L_SCHLITZ``) stehen trotzdem hier; die anderen beiden
Hefte pruefen denselben Stapel nur noch gegen ihren Modus.

Die Hefte laden dieses Modul mit ``autoreload``. Eine Aenderung hier
wirkt nach dem naechsten Zellenlauf in allen dreien.
"""

from __future__ import annotations

from functools import cache

from einheiten import Q_, Quantity
from messkammer import (
    Blende,
    Detektorpfad,
    Kammer,
    Modus,
    Port,
    detektorpfad,
    schlitz_auslegen,
)
from optische_auslegung import (
    D_PINHOLE_TCS3448,
    N_PMMA,
    NORM_FENSTER_NEPHELOMETRIE,
    Blendenpaar,
    blendenpaar,
    kreis_flaeche_d,
)

__all__ = [
    "ABSTAND_MITTE_SCHEIBE",
    "D_MIN",
    "D_PINHOLE",
    "D_ROHR_NIR",
    "D_STRAHL_BLAU",
    "D_STRAHL_NIR",
    "KAMMER",
    "KIPPEBENE_BLAU",
    "KIPPWINKEL_BLAU",
    "L_SCHLITZ",
    "MODI",
    "MODUS_BLAU",
    "MODUS_NIR",
    "MODUS_VIS",
    "OMEGA_SOLL",
    "RASTER",
    "T_FENSTER",
    "T_ROHRWAND",
    "WEG_WASSER",
    "detektorblenden",
    "detektorschlitz",
    "schlitzpfad",
]

# =====================================================================
# ACHTUNG: teils PLATZHALTERMASSE
# Gemessen sind ABSTAND_MITTE_SCHEIBE und T_FENSTER. Alles darunter haengt
# an diesen Zahlen -- solange sie Platzhalter sind, sind es die
# Ergebnisse auch.
# =====================================================================

# Die im TCS3448 eingebaute Apertur, 0.9 mm (Optical Design Guide
# AN001094 v1-00, Tab. 1). Sie IST die detektorseitige Blende des
# Strahlengangs -- nicht waehlbar, und eine zusaetzliche davor kann nur
# enger wirken. Damit liegt die erreichbare Etendue des Detektionspfades
# fest, unabhaengig von jeder Kammergeometrie.
D_PINHOLE = D_PINHOLE_TCS3448

# Gemessen: von der Kammermitte bis zur LUFTSEITE der PMMA-Scheibe,
# an jedem Port gleich. Daraus folgen die Innenmasse -- nicht umgekehrt.
ABSTAND_MITTE_SCHEIBE = Q_(16.8, "mm")
T_FENSTER = Q_(3.0, "mm")  # PMMA, Toleranz +/- 0.2 mm
WEG_WASSER = ABSTAND_MITTE_SCHEIBE - T_FENSTER

# Kleinster fertigbarer Blendendurchmesser. Gilt nur fuer die
# kammerseitige Blende, das Pinhole ist Bauteileigenschaft.
D_MIN = Q_(1.0, "mm")
RASTER = Q_(0.1, "mm")  # Fertigungsraster der Durchmesser


def _port(
    name: str,
    bohrung_mm: float,
    bautiefe_mm: float,
    versatz_mm: float = 0.0,
    d_pinhole: Quantity | None = None,
) -> Port:
    return Port(
        name=name,
        achse=(1.0, 0.0, 0.0),
        bohrung_d=Q_(bohrung_mm, "mm"),
        bautiefe=Q_(bautiefe_mm, "mm"),
        t_fenster=T_FENSTER,
        versatz=Q_(versatz_mm, "mm"),
        d_pinhole=d_pinhole,
    )


KAMMER = Kammer(
    # Innenmasse folgen aus der Messung: die Mitte ist von jeder Scheibe
    # gleich weit entfernt, also ist das Innenmass zweimal der Wasserweg.
    breite=2 * WEG_WASSER,  # entlang der Detektorachse, Port A nach B
    tiefe=2 * WEG_WASSER,  # entlang der Quellenachse, Port C zur Wand
    hoehe=Q_(15.0, "mm"),
    n_fenster=N_PMMA,  # Acrylglas, nicht Kalk-Natron-Glas
    ports={
        # bautiefe = verfuegbare Luftstrecke zwischen Bauteil und Scheiben-
        # aussenseite. 80 mm sind die praktische Obergrenze; die Auslegung
        # schoepft davon nur aus, was sie braucht.
        "A": _port(
            "A Detektor TCS3448", bohrung_mm=11.0, bautiefe_mm=80.0, d_pinhole=D_PINHOLE
        ),
        "B": _port("B weisse LED", bohrung_mm=11.0, bautiefe_mm=80.0),
        # Die NIR-LED sitzt auf der Achse (sie ist die normrelevante), die
        # blaue gekippt daneben -- siehe KIPPWINKEL_BLAU.
        "C": _port("C NIR 860 nm und blau", bohrung_mm=11.0, bautiefe_mm=80.0),
    },
)

# =====================================================================
# Geteilter Detektorpfad (begruendet in Messkammer_NIR.ipynb)
# =====================================================================

# Oeffnungswinkel als Vollwinkel im Wasser: Mitte des Normfensters von
# 20 bis 30 Grad, also gleich viel Luft nach beiden Seiten.
OMEGA_SOLL = Q_(25.0, "deg")

# Abstand Pinhole -> Schlitz. Das Knie der Abwaegung im NIR-Heft: Boden
# und Decke verschwinden aus dem Sichtfeld, fuer rund 18 % Signal.
L_SCHLITZ = Q_(4.0, "mm")

# =====================================================================
# Quellen
# =====================================================================

# NIR auf der Achse von Port C. 2.5 mm, weil der Lochblendenstapel dafuer
# mit 72 mm noch in die 80 mm Bautiefe passt (Gate 2 im NIR-Heft).
D_STRAHL_NIR = Q_(2.5, "mm")
D_ROHR_NIR = Q_(6.0, "mm")  # Innendurchmesser des Blendenrohrs

# PLATZHALTER: Wandstaerke der Blendenrohre. Bestimmt nur, ab welchem
# Abstand hinter der Scheibe zwei Rohre nebeneinander passen.
T_ROHRWAND = Q_(1.0, "mm")

# Blau gekippt neben der NIR-LED. Der Kippwinkel ist der EINBAUWINKEL der
# blauen LED gegen die Achse von Port C, in Luft gemessen; im Wasser
# bleibt nach der Brechung an der Scheibe rund drei Viertel davon.
#
#   KIPPEBENE_BLAU = "x": gekippt laengs der Detektorachse.
#       positiv -- LED zum Detektor hin versetzt, Streuwinkel > 90 Grad
#       negativ -- LED vom Detektor weg versetzt, Streuwinkel < 90 Grad
#   KIPPEBENE_BLAU = "z": gekippt in der Hoehe, Streuwinkel bleibt 90 Grad.
#
# PLATZHALTER, bis die Einbaulage feststeht. Den zulaessigen Bereich
# zeigt Messkammer_Blau.ipynb.
KIPPWINKEL_BLAU = Q_(15.0, "deg")
KIPPEBENE_BLAU = "x"
D_STRAHL_BLAU = Q_(2.5, "mm")  # PLATZHALTER, wie NIR

# =====================================================================
# Die drei Messmodi
# =====================================================================

MODUS_NIR = Modus(
    name="Truebung",
    quelle="C",
    lambda_=Q_(860, "nm"),
    soll_winkel=Q_(90, "deg"),
    fenster=NORM_FENSTER_NEPHELOMETRIE,  # einzige normgebundene Messung
    norm_winkel=True,  # 90 +/- 2.5 deg wird geprueft
)
MODUS_BLAU = Modus(
    name="Fluoreszenz",
    quelle="C",
    lambda_=Q_(450, "nm"),
    soll_winkel=Q_(90, "deg"),
    kippwinkel=KIPPWINKEL_BLAU,
    kippebene=KIPPEBENE_BLAU,
)
MODUS_VIS = Modus(
    name="Reflexion und Farbe",
    quelle="B",
    lambda_=Q_(550, "nm"),
    soll_winkel=Q_(0, "deg"),
)
MODI = [MODUS_NIR, MODUS_BLAU, MODUS_VIS]


# =====================================================================
# Abgeleitete Groessen des geteilten Detektorpfads
# =====================================================================
#
# Als Funktionen mit Zwischenspeicher statt als Konstanten: die
# Strahlverfolgung kostet Sekunden und soll nicht bei jedem Import laufen.


@cache
def detektorblenden() -> Blendenpaar:
    """Das kreisrunde Blendenpaar am Auslegungspunkt, auf das Raster gerundet."""
    return blendenpaar(
        OMEGA_SOLL,
        D_MIN,
        KAMMER.ports["A"].bautiefe,
        d1_fest=D_PINHOLE,
        d2_max=KAMMER.ports["A"].bohrung_d,
        a_aktiv=kreis_flaeche_d(D_PINHOLE),
        raster=RASTER,
        n_wasser=KAMMER.n_wasser,
    )


@cache
def detektorschlitz() -> Blende:
    """Der gewaehlte Schlitz, ``L_SCHLITZ`` vor dem Pinhole.

    Ausgelegt auf den NIR-Strahl: seine Breite folgt dem Querschnitt des
    Strahls, fuer den die Winkelvorgabe gilt.
    """
    return schlitz_auslegen(KAMMER, OMEGA_SOLL, L_SCHLITZ, D_STRAHL_NIR, D_PINHOLE)


@cache
def schlitzpfad(
    d_strahl: Quantity | None = None,
    strahl_richtung: tuple[float, float, float] | None = None,
) -> Detektorpfad:
    """Detektorpfad durch den gewaehlten Schlitz.

    :param d_strahl: Durchmesser des Anregungsstrahls; ``None`` nimmt den
        NIR-Strahl.
    :param strahl_richtung: Richtung eines gekippten Strahls, siehe
        :func:`messkammer.detektorpfad`.
    """
    return detektorpfad(
        KAMMER,
        detektorschlitz(),
        D_STRAHL_NIR if d_strahl is None else d_strahl,
        D_PINHOLE,
        d_min=D_MIN,
        strahl_richtung=strahl_richtung,
    )
