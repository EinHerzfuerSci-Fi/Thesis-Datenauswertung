"""Optische Auslegungsrechnung fuer die Messkammer (Nephelometrie).

Die Kammer misst Streulicht unter 90 Grad nach ISO 7027-1. Daraus folgen
zwei geometrische Fragen, die dieses Modul beantwortet:

1. **Winkelbegrenzung** -- der im Wasser gemessene Streuwinkel muss im
   Normfenster liegen. Weil die Blenden in Luft sitzen, das Fenster aber
   fuer Wasser gilt, laeuft die Umrechnung ueber das Brechungsgesetz
   (:func:`snells_gesetz`) und den Strahlensatz
   (:func:`blendenabstand`).
2. **Lichtleitwert** -- wieviel Strahlung zwei koaxiale Blenden
   ueberhaupt durchlassen, beschreibt die Etendue. Sie steht hier in
   drei Fassungen: geschlossen (:func:`etendue_koaxial`), als
   Monte-Carlo-Integral ueber die Blendenflaechen (:func:`etendue_qmc`)
   und als Randintegral (:func:`etendue_contour`). Die geschlossene
   Form gilt nur fuer koaxiale, parallele Kreise; die beiden
   numerischen Fassungen auch fuer verkippte Anordnungen und werden am
   koaxialen Fall gegen die geschlossene Form validiert.

Winkel werden konsequent als **Vollwinkel** (ganzer Oeffnungskegel)
gefuehrt und nur dort halbiert, wo zur optischen Achse gerechnet wird
(:func:`halb_winkel`, :func:`voll_winkel`). Die Verwechslung beider
Konventionen ist der haeufigste Fehler in dieser Rechnung.

Alle physikalischen Groessen sind pint-Quantities. Die Registry kommt
aus :mod:`einheiten` und wird von allen Auslegungsmodulen geteilt --
Quantities aus einer zweiten Registry lassen sich nicht mischen. Die
Geometriehelfer (:func:`scheibe`, :func:`kreis`) und die
numerischen Etendue-Fassungen akzeptieren Quantities *oder* nackte
Zahlen, verlangen dann aber eine einheitliche Laengeneinheit.
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import NamedTuple

import numpy as np
from pint import Quantity
from scipy.optimize import brentq
from scipy.stats import qmc

from einheiten import Q_, ureg

__all__ = [
    "D_PINHOLE_TCS3448",
    "EINFALL_UMLENKUNG",
    "FASENWINKEL_SENKER",
    "NORM_ACHSWINKEL_TOLERANZ",
    "NORM_FENSTER_NEPHELOMETRIE",
    "NORM_KONVERGENZ_MAX",
    "NORM_VOLLWINKEL_WASSER",
    "NORM_VOLLWINKEL_WASSER_MAX",
    "NORM_VOLLWINKEL_WASSER_MIN",
    "N_GLAS",
    "N_LUFT",
    "N_PMMA",
    "N_WASSER",
    "Q_",
    "SPIEL_ZWISCHENBLENDE",
    "THETA_HCA",
    "THETA_HCA_DATENBLATT",
    "THETA_HCA_ODG",
    "BlendenFeld",
    "Blendenpaar",
    "GateBlenden",
    "Kollimator",
    "Lochblendenstapel",
    "NormPruefung",
    "Quantity",
    "RohrBlendenzahl",
    "Umlenkspiegel",
    "Winkelantwort",
    "achswinkel_abweichung",
    "blenden_feld",
    "blendenabstand",
    "blendenabstand_fwhm",
    "blendenpaar",
    "blendenzahl_rohr",
    "durchmesser_fuer_fwhm",
    "etendue_contour",
    "etendue_koaxial",
    "etendue_qmc",
    "etendue_referenz",
    "fenster_transmission",
    "fresnel_R",
    "gate_blenden",
    "halb_winkel",
    "k_max",
    "kollimator",
    "kreis",
    "kreis_flaeche_d",
    "lochblendenstapel",
    "norm_pruefung",
    "raumwinkel",
    "scheibe",
    "snells_gesetz",
    "ueberlapp_flaeche",
    "umlenkspiegel",
    "ureg",
    "versatz_halbwert",
    "versatz_zulaessig",
    "voll_winkel",
    "winkel_aequivalent",
    "winkelantwort",
]

# =====================================================================
# Konstanten
# =====================================================================
N_LUFT = 1.0
N_WASSER = 1.333  # 20 C, 589 nm; im NIR (860 nm) rund 1.329
N_GLAS = 1.52  # Kalk-Natron-Glas, VIS/NIR
# PMMA (Acrylglas), Natrium-D-Linie. Die Dispersion ist gering: rund 1.497
# bei 450 nm und 1.484 bei 860 nm, also unter einem Prozent ueber den
# genutzten Bereich -- ein Festwert reicht fuer die Geometrie.
N_PMMA = 1.49

# Auslegungswinkel aus ISO 7027-1: Streulicht unter 90 Grad, gemessen im
# Wasser, mit zulaessiger Aufweitung des Empfangskegels.
NORM_VOLLWINKEL_WASSER_MIN = Q_(20.0, "deg")
NORM_VOLLWINKEL_WASSER_MAX = Q_(30.0, "deg")
NORM_VOLLWINKEL_WASSER = Q_(25.0, "deg")  # Auslegungspunkt, Mitte des Normbereichs

# Halber Kegelwinkel des Sichtfeldes. Zwei Quellen nennen verschiedene
# Werte und berufen sich beide aufs Datenblatt:
THETA_HCA_ODG = Q_(40.0, "deg")  # Optical Design Guide AN001094 v1-00, 1.3.1
THETA_HCA_DATENBLATT = Q_(37.0, "deg")  # DS001121 v2-00, Tab. 7

# Gewaehlt ist der ODG-Wert. Die Wahl wirkt in zwei Richtungen
# gegenlaeufig und gehoert deshalb in den Bericht:
#
#   * `blende_begrenzt` verlangt theta_max <= hca. Ein groesserer Wert ist
#     hier die schwaechere Pruefung -- er laesst weitere Empfangskegel zu
#     und gibt das obere Normfenster frei.
#   * Die Etendue-Decke G0 = A * Omega(hca) waechst mit hca. Ein groesserer
#     Wert macht das Durchsatzverhaeltnis k kleiner und das Signalbudget
#     in `gate_obergrenze` pessimistischer.
#
# Wer die 37 Grad gegenpruefen will, reicht THETA_HCA_DATENBLATT als
# theta_hca durch -- alle Funktionen nehmen den Winkel als Parameter.
THETA_HCA = THETA_HCA_ODG

# Durchmesser der im TCS3448 eingebauten Apertur ("pin hole"), Optical
# Design Guide AN001094 v1-00, Tab. 1 und Abschnitt 1.3.1.
#
# Das ist keine Obergrenze, die man ausreizt, sondern eine feste
# Eigenschaft des Bauteils: die detektorseitige Blende des Strahlengangs
# ist bereits da. Eine zusaetzliche Blende davor kann nur kleiner wirken,
# nie groesser -- Licht, das an ihr vorbei kaeme, haelt das Pinhole
# trotzdem zurueck.
#
# Der ODG selbst ist fuer einen sALS-Stack MIT Lambert-Diffusor
# geschrieben, der Richtungsinformation absichtlich zerstoert. Fuer die
# Nephelometrie ist dieses Rezept unbrauchbar -- uebernommen werden nur
# die beiden Hardwarekonstanten.
D_PINHOLE_TCS3448 = Q_(0.9, "mm")

# Normfenster fuer den Oeffnungswinkel, ISO 7027-1:2016 5.3.1.1 d).
NORM_FENSTER_NEPHELOMETRIE = (NORM_VOLLWINKEL_WASSER_MIN, NORM_VOLLWINKEL_WASSER_MAX)


# =====================================================================
# Hilfsfunktionen
# =====================================================================


def _laengen_einheit(*werte):
    """Gemeinsame Laengeneinheit einer Argumentliste, sonst ``None``.

    Die Geometriehelfer sollen wahlweise mit Quantities oder mit nackten
    Zahlen bedienbar sein. Diese Weiche sucht die erste dimensions-
    behaftete Groesse und gibt deren Einheit zurueck; findet sie keine,
    wird einheitenlos gerechnet.
    """
    for wert in werte:
        if isinstance(wert, Quantity) and not wert.dimensionless:
            return wert.units
    return None


def _zahl(wert, einheit):
    """Magnitude von ``wert`` in ``einheit`` als float-Array.

    Einheitenlose Eingaben werden als bereits in ``einheit`` gegeben
    interpretiert -- so lassen sich Zentrum und Radius gemischt
    angeben, ohne dass die Rechnung stillschweigend um Zehnerpotenzen
    daneben liegt.
    """
    if isinstance(wert, Quantity):
        if wert.dimensionless and einheit is not None:
            return np.asarray(wert.m_as(""), dtype=float)
        if einheit is None:
            return np.asarray(wert.m_as(""), dtype=float)
        return np.asarray(wert.m_as(einheit), dtype=float)
    return np.asarray(wert, dtype=float)


def _basis(normal):
    """Orthonormale Basis der Ebene senkrecht zu ``normal``.

    :param normal: Flaechennormale, Richtung genuegt (wird normiert).
    :return: Tupel ``(normal, e1, e2)`` als Rechtssystem-Bausteine; die
        Achse ``a`` wird so gewaehlt, dass das Kreuzprodukt nicht
        entartet.
    """
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)

    a = (
        np.array([1.0, 0.0, 0.0])
        if np.abs(normal[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    e1 = np.cross(normal, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    return normal, e1, e2


def halb_winkel(voll: Quantity) -> Quantity:
    """Vollwinkel (ganzer Oeffnungskegel) -> Halbwinkel (zur optischen Achse)."""
    return voll / 2.0


def voll_winkel(halb: Quantity) -> Quantity:
    """Halbwinkel (zur optischen Achse) -> Vollwinkel (ganzer Oeffnungskegel)."""
    return halb * 2.0


def kreis_flaeche_d(d):
    """Kreisflaeche aus dem Durchmesser.

    :param d: Durchmesser (Quantity oder Zahl).
    :return: Flaeche ``pi * d**2 / 4`` in der quadrierten Eingangseinheit.
    """
    return np.pi * d**2.0 / 4.0


def scheibe(zentrum, normal, radius, u):
    """Punkte des Einheitsquadrats auf eine beliebig gelegene Kreisscheibe abbilden.

    Grundlage der Monte-Carlo-Etendue: die Abbildung
    ``rho = R*sqrt(u1)``, ``phi = 2*pi*u2`` ist flaechentreu, eine
    gleichverteilte Punktwolke im Quadrat wird also zur gleichverteilten
    Punktwolke auf der Scheibe. Ohne die Wurzel haeufen sich die Punkte
    im Zentrum und die Etendue faellt zu klein aus.

    :param zentrum: Mittelpunkt der Scheibe, Form ``(3,)``.
    :param normal: Flaechennormale, Richtung genuegt.
    :param radius: Scheibenradius.
    :param u: Stichprobe im Einheitsquadrat, Form ``(m, 2)``.
    :return: Punkte auf der Scheibe, Form ``(m, 3)``, in der
        Laengeneinheit von ``zentrum`` bzw. ``radius``. Einheitenlose
        Angaben uebernehmen die Einheit der jeweils anderen Groesse.
    """
    einheit = _laengen_einheit(zentrum, radius)
    zentrum_z = _zahl(zentrum, einheit)
    radius_z = _zahl(radius, einheit)

    _, e1, e2 = _basis(normal)

    u = np.asarray(u, dtype=float)
    rho = radius_z * np.sqrt(u[:, 0])
    phi = 2.0 * np.pi * u[:, 1]

    verschub = rho[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    punkte = zentrum_z + verschub

    return punkte if einheit is None else Q_(punkte, einheit)


def kreis(zentrum, normal, radius, phi):
    """Punkte und Tangenten ``dP/dphi`` auf einem orientierten Kreis.

    Liefert die Randparametrisierung fuer :func:`etendue_contour`. Die
    Tangente ist die echte Ableitung nach ``phi`` (Betrag ``radius``),
    nicht der Einheitsvektor -- das Randintegral braucht das
    Linienelement mit.

    :param zentrum: Mittelpunkt, Form ``(3,)``.
    :param normal: Flaechennormale, Richtung genuegt.
    :param radius: Kreisradius.
    :param phi: Parameterwerte, Form ``(N,)``.
    :return: Tupel ``(P, T)`` mit Punkten und Tangenten, je Form
        ``(N, 3)``, in der Laengeneinheit der Eingabe.
    """
    einheit = _laengen_einheit(zentrum, radius)
    zentrum_z = _zahl(zentrum, einheit)
    radius_z = _zahl(radius, einheit)

    _, e1, e2 = _basis(normal)

    phi = np.asarray(phi, dtype=float)
    P = zentrum_z + radius_z * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    T = radius_z * (-np.sin(phi)[:, None] * e1 + np.cos(phi)[:, None] * e2)

    if einheit is None:
        return P, T
    return Q_(P, einheit), Q_(T, einheit)


# =====================================================================
# Optische Funktionen
# =====================================================================


def snells_gesetz(einfallswinkel: Quantity, n_in: float, n_out: float) -> Quantity:
    """Brechung an einem Mediumsuebergang nach Snellius.

    ``n_in * sin(theta_in) = n_out * sin(theta_out)``, siehe Bartelmann
    u.a. 2018, S. 212. Wird beim Uebergang Wasser -> Fenster -> Luft
    gebraucht: das Normfenster gilt fuer den Winkel *im Wasser*, die
    Blenden stehen aber in Luft.

    :param einfallswinkel: Winkel zum Lot im Medium ``n_in``.
    :param n_in: Brechzahl des Eintrittsmediums.
    :param n_out: Brechzahl des Austrittsmediums.
    :return: Winkel zum Lot im Medium ``n_out`` (als Quantity in rad).
    :raises ValueError: Bei Totalreflexion, wenn also
        ``n_in/n_out * sin(theta) > 1`` ist und kein gebrochener Strahl
        existiert.
    """
    snell = (n_in / n_out) * np.sin(einfallswinkel)
    snell = snell.m_as("") if isinstance(snell, Quantity) else snell
    if np.any(np.abs(snell) > 1.0):
        raise ValueError(
            f"Totalreflexion: (n_in/n_out)*sin(theta) = {np.max(np.abs(snell)):.4f} > 1"
        )
    return Q_(np.arcsin(snell), "rad")


def blendenabstand(
    theta_luft: Quantity, d1: Quantity, d2: Quantity, konvention: str
) -> Quantity:
    r"""Blendenabstand, der einen geforderten Halbwinkel einstellt.

    Zwei Blenden auf einer Achse begrenzen den Strahlengang; aus dem
    Strahlensatz folgt ``L = Oeffnung / (2 * tan(theta))``. Was
    "Oeffnung" heisst, haengt davon ab, welcher Strahl den Winkel
    definieren soll:

    * ``"plateau"`` -- ``|d2 - d1|``: Winkel des Halbschattenkegels,
      also der Bereich, in dem beide Blenden voll ausgeleuchtet sind.
      Bei ``d1 == d2`` entartet dieses Plateau zu einem Zylinder.
    * ``"randstrahl"`` -- ``d1 + d2``: Winkel des aeussersten Strahls,
      der beide Blenden gerade noch passiert (Rand zu gegenueber-
      liegendem Rand). Die konservativere Auslegung.

    :param theta_luft: Geforderter **Halb**\\ winkel zur optischen Achse,
        in Luft (siehe :func:`halb_winkel`, :func:`snells_gesetz`).
    :param d1: Durchmesser der ersten Blende.
    :param d2: Durchmesser der zweiten Blende.
    :param konvention: ``"plateau"`` oder ``"randstrahl"``.
    :return: Achsabstand der beiden Blenden.
    :raises ValueError: Bei unbekannter Konvention, oder bei
        ``"plateau"`` mit ``d1 == d2``.
    """
    if konvention == "plateau":
        oeffnung = np.abs(d2 - d1)
        if np.all(oeffnung == 0.0):
            raise ValueError("Bei d1 = d2 gibt es kein Plateau.")
    elif konvention == "randstrahl":
        oeffnung = d1 + d2
    else:
        raise ValueError(f"Unbekannte Konvention {konvention}")

    return oeffnung / (2.0 * np.tan(theta_luft.m_as("rad")))


def etendue_koaxial(r1: Quantity, r2: Quantity, d: Quantity, n: float = 1.0) -> Quantity:
    """Exakte Etendue zweier koaxialer, paralleler Kreisblenden.

    Geschlossene Form mit ``s = r1^2 + r2^2 + d^2``::

        G = n^2 * pi^2/2 * (s - sqrt(s^2 - 4*r1^2*r2^2))

    Siehe *Optik fuer Ingenieure*, https://link.springer.com/book/10.1007/b139018
    (abgerufen 26. August 2026). Gilt nur fuer die koaxiale, parallele
    Anordnung und dient hier als Referenz fuer die numerischen Fassungen
    :func:`etendue_qmc` und :func:`etendue_contour`.

    :param r1: Radius der ersten Blende.
    :param r2: Radius der zweiten Blende.
    :param d: Achsabstand der Blenden.
    :param n: Brechzahl des Mediums zwischen den Blenden.
    :return: Etendue in Laenge^2 (Flaeche mal Raumwinkel).
    """
    s = r1**2 + r2**2 + d**2
    return n**2 * np.pi**2 / 2 * (s - np.sqrt(s**2 - 4 * r1**2 * r2**2))


def etendue_qmc(c1, n1, r1, c2, n2, r2, n=1.0, m=2**16, seed=0):
    """Etendue zweier Kreisblenden als Quasi-Monte-Carlo-Flaechenintegral.

    Wertet das Doppelintegral ueber beide Blendenflaechen aus::

        G = n^2 * A1 * A2 * < cos(t1) * cos(t2) / r^2 >

    Der Erwartungswert laeuft ueber gleichverteilte Punktpaare (siehe
    :func:`scheibe`), gezogen aus einer 4D-Sobol-Folge. Die niedrige
    Diskrepanz der Sobol-Punkte konvergiert deutlich schneller als
    Pseudozufall; ``m`` sollte darum eine Zweierpotenz bleiben, sonst
    verliert die Folge ihre Balance-Eigenschaft.

    Anders als :func:`etendue_koaxial` gilt die Rechnung auch fuer
    verkippte oder versetzte Blenden. Sie setzt jedoch freie Sicht
    zwischen den Blenden voraus -- Abschattung durch Kammerwaende ist
    nicht enthalten.

    :param c1: Zentrum der ersten Blende, Form ``(3,)``.
    :param n1: Normale der ersten Blende.
    :param r1: Radius der ersten Blende.
    :param c2: Zentrum der zweiten Blende, Form ``(3,)``.
    :param n2: Normale der zweiten Blende.
    :param r2: Radius der zweiten Blende.
    :param n: Brechzahl des Mediums zwischen den Blenden.
    :param m: Stichprobenumfang, moeglichst Zweierpotenz.
    :param seed: Startwert der Sobol-Verwuerfelung (Scrambling); ueber
        mehrere Seeds laeuft die Streuungsabschaetzung.
    :return: Etendue in Laenge^2, Einheit aus den Eingaben.
    """
    einheit = _laengen_einheit(c1, r1, c2, r2)

    u = qmc.Sobol(d=4, scramble=True, seed=seed).random(m)
    P1 = _zahl(scheibe(c1, n1, r1, u[:, :2]), einheit)
    P2 = _zahl(scheibe(c2, n2, r2, u[:, 2:]), einheit)

    v = P2 - P1
    abstand2 = np.einsum("ij,ij->i", v, v)

    e1 = np.asarray(n1, dtype=float)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.asarray(n2, dtype=float)
    e2 = e2 / np.linalg.norm(e2)

    cos1 = np.abs(v @ e1) / np.sqrt(abstand2)
    cos2 = np.abs(v @ e2) / np.sqrt(abstand2)

    a1 = np.pi * _zahl(r1, einheit) ** 2
    a2 = np.pi * _zahl(r2, einheit) ** 2

    g = n**2 * a1 * a2 * np.mean(cos1 * cos2 / abstand2)
    return g if einheit is None else Q_(g, einheit**2)


def etendue_contour(c1, n1, r1, c2, n2, r2, n=1.0, N=64):
    """Etendue zweier Kreisblenden als Randintegral (Herzberger-Form).

    Das vierfache Flaechenintegral laesst sich in ein doppeltes
    Randintegral ueberfuehren::

        G = -n^2/2 * ∮∮ ln|P1 - P2| * (dP1 . dP2)

    Numerisch als Trapezsumme ueber ``N`` gleichverteilte Stuetzstellen
    je Rand; auf geschlossenen, glatten Kurven konvergiert die
    Trapezregel exponentiell: schon ``N = 16`` trifft die geschlossene
    Form :func:`etendue_koaxial` bis auf Maschinengenauigkeit, wofuer
    :func:`etendue_qmc` rund 2^16 Punktpaare braucht. Der Aufwand
    waechst mit ``N^2``, nicht mit ``m``, und der Integrand ist frei von
    Rauschen -- deshalb ist diese Fassung dem QMC-Ansatz vorzuziehen,
    solange die Blenden Kreise sind.

    Die Logarithmus-Singularitaet bei ``P1 = P2`` wird nicht behandelt:
    beruehren oder schneiden sich die Raender, ist das Ergebnis
    unbrauchbar.

    :param c1: Zentrum der ersten Blende, Form ``(3,)``.
    :param n1: Normale der ersten Blende.
    :param r1: Radius der ersten Blende.
    :param c2: Zentrum der zweiten Blende, Form ``(3,)``.
    :param n2: Normale der zweiten Blende.
    :param r2: Radius der zweiten Blende.
    :param n: Brechzahl des Mediums zwischen den Blenden.
    :param N: Stuetzstellen je Rand.
    :return: Etendue in Laenge^2, Einheit aus den Eingaben.
    """
    einheit = _laengen_einheit(c1, r1, c2, r2)

    phi = 2.0 * np.pi * np.arange(N) / N
    P1, T1 = kreis(c1, n1, r1, phi)
    P2, T2 = kreis(c2, n2, r2, phi)
    P1, T1 = _zahl(P1, einheit), _zahl(T1, einheit)
    P2, T2 = _zahl(P2, einheit), _zahl(T2, einheit)

    d = P1[:, None, :] - P2[None, :, :]
    r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))

    h = 2.0 * np.pi / N
    g = -(n**2) / 2.0 * np.sum(np.log(r) * (T1 @ T2.T)) * h * h
    return g if einheit is None else Q_(g, einheit**2)


# =====================================================================
# Winkelantwort
# =====================================================================


class Winkelantwort(NamedTuple):
    r"""Ergebnis von :func:`winkelantwort`.

    ``theta`` und ``tau`` bilden die Kurve, die drei Einzelwinkel sind
    die Kenngroessen daraus. Alle Winkel sind **Halb**\ winkel zur
    optischen Achse und gelten in dem Medium, in dem die Blenden stehen
    -- bei dieser Kammer also in Luft.
    """

    theta: Quantity  # Stuetzstellen der Kurve
    tau: np.ndarray  # Transmissionsgrad, auf tau(0) = 1 normiert
    theta_0: Quantity  # Plateaugrenze: bis hierhin volle Transmission
    theta_fwhm: Quantity  # Halbwertswinkel -- die Auslegungsgroesse
    theta_max: Quantity  # Nullstelle: ab hier faellt kein Licht mehr ein


def ueberlapp_flaeche(r1, r2, s):
    """Flaeche des Schnitts zweier Kreise mit Mittenabstand ``s``.

    Geschlossene Form ueber die beiden Kreissegmente. Grundlage der
    Winkelantwort: faellt Licht unter dem Winkel ``theta`` ein, ist die
    zweite Blende gegenueber der ersten um ``s = L tan(theta)``
    verschoben, und durch beide passt genau diese Flaeche.

    :param r1: Radius der ersten Blende.
    :param r2: Radius der zweiten Blende.
    :param s: Mittenabstand, gleiche Einheit wie die Radien. Skalar oder
        Array.
    :return: Schnittflaeche in der quadrierten Eingangseinheit.
    """
    einheit = _laengen_einheit(r1, r2, s)
    a = float(_zahl(r1, einheit))
    b = float(_zahl(r2, einheit))
    d = np.atleast_1d(_zahl(s, einheit)).astype(float)

    klein = np.pi * min(a, b) ** 2
    flaeche = np.zeros_like(d)

    # Volle Ueberdeckung: der kleinere Kreis liegt ganz im groesseren.
    innen = d <= abs(a - b)
    flaeche[innen] = klein

    # Teilueberdeckung. Die Klammern werden geklemmt, weil d am Rand des
    # Bereichs numerisch knapp aus [-1, 1] bzw. unter null laufen kann.
    teil = (~innen) & (d < a + b)
    dt = d[teil]
    if dt.size:
        c1 = np.clip((dt**2 + a**2 - b**2) / (2.0 * dt * a), -1.0, 1.0)
        c2 = np.clip((dt**2 + b**2 - a**2) / (2.0 * dt * b), -1.0, 1.0)
        wurzel = np.clip(
            (-dt + a + b) * (dt + a - b) * (dt - a + b) * (dt + a + b), 0.0, None
        )
        flaeche[teil] = (
            a**2 * np.arccos(c1) + b**2 * np.arccos(c2) - 0.5 * np.sqrt(wurzel)
        )

    # d >= a + b bleibt null.
    ergebnis = flaeche if np.ndim(s) else float(flaeche[0])
    return ergebnis if einheit is None else Q_(ergebnis, einheit**2)


@lru_cache(maxsize=4096)
def _versatz_halbwert_einheit(verhaeltnis: float) -> float:
    """``s_halb(1, v)`` -- die Formfunktion hinter :func:`versatz_halbwert`.

    Gecacht, weil die Auslegungsschleife dieselben Verhaeltnisse tausende
    Male anfragt: das Feld ruft je Gitterpunkt eine Optimierung ueber
    ein festes Verhaeltnisgitter, und ohne Cache liefe fuer jeden Punkt
    dieselbe Nullstellensuche erneut.
    """
    klein = np.pi * min(1.0, verhaeltnis) ** 2

    def rest(d: float) -> float:
        return ueberlapp_flaeche(1.0, verhaeltnis, d) / klein - 0.5

    return float(brentq(rest, abs(1.0 - verhaeltnis), 1.0 + verhaeltnis, xtol=1e-14))


def versatz_halbwert(r1, r2):
    """Mittenabstand, bei dem die Ueberlappflaeche auf die Haelfte faellt.

    Schluessel der ganzen FWHM-Rechnung: dieser Versatz haengt **nur**
    von den beiden Radien ab, nicht vom Blendenabstand. Weil der Versatz
    unter dem Einfallswinkel ``s = L tan(theta)`` betraegt, folgt daraus

        theta_fwhm = arctan(s_halb / L)   und   L = s_halb / tan(theta_fwhm)

    also eine geschlossene Umrechnung in beide Richtungen, ohne iterativ
    ueber L zu suchen. Zudem ist die Groesse homogen ersten Grades:
    ``s_halb(k*r1, k*r2) = k * s_halb(r1, r2)``.

    :param r1: Radius der ersten Blende.
    :param r2: Radius der zweiten Blende.
    :return: Mittenabstand in der Eingangseinheit.
    """
    einheit = _laengen_einheit(r1, r2)
    a = float(_zahl(r1, einheit))
    b = float(_zahl(r2, einheit))

    # Ueber die Homogenitaet auf die gecachte Formfunktion zurueckfuehren:
    # s_halb(a, b) = a * s_halb(1, b/a). Zwischen voller und keiner
    # Ueberdeckung faellt die Flaeche streng monoton, die Nullstelle ist
    # dort eindeutig.
    wert = a * _versatz_halbwert_einheit(b / a)
    return wert if einheit is None else Q_(wert, einheit)


@ureg.check(None, "[length]", "[length]")
def blendenabstand_fwhm(theta_fwhm: Quantity, d1: Quantity, d2: Quantity) -> Quantity:
    r"""Blendenabstand, der einen geforderten Halbwertswinkel einstellt.

    ``L = s_halb(d1/2, d2/2) / tan(theta_fwhm)``

    Gegenstueck zu :func:`blendenabstand`, aber fuer die Konvention, auf
    die diese Auslegung faehrt: nicht die Plateaugrenze und nicht der
    Randstrahl, sondern der Halbwertswinkel. Anders als die
    Plateau-Konvention ist diese auch fuer ``d1 == d2`` definiert.

    :param theta_fwhm: Geforderter **Halb**\ winkel zur optischen Achse,
        in dem Medium, in dem die Blenden stehen.
    :param d1: Durchmesser der ersten Blende.
    :param d2: Durchmesser der zweiten Blende.
    :return: Achsabstand der Blenden.
    """
    s_halb = versatz_halbwert(d1 / 2.0, d2 / 2.0)
    return s_halb / np.tan(theta_fwhm.m_as("rad"))


@ureg.check(None, "[length]", None)
def durchmesser_fuer_fwhm(
    theta_fwhm: Quantity, L: Quantity, verhaeltnis: float = 1.0
) -> tuple[Quantity, Quantity]:
    r"""Blendendurchmesser zu vorgegebenem Abstand und Halbwertswinkel.

    Umkehrung von :func:`blendenabstand_fwhm`. Weil ``s_halb`` homogen
    ersten Grades ist, gilt ``s_halb(d1/2, v*d1/2) = d1/2 * h(v)`` mit
    ``h(v) = s_halb(1, v)``; daraus folgt ``d1`` geschlossen.

    Diese Richtung ist die brauchbare: der Bauraum gibt ``L`` vor, die
    Norm gibt ``theta_fwhm`` vor, gesucht sind die Durchmesser.

    :param theta_fwhm: Geforderter **Halb**\ winkel zur optischen Achse.
    :param L: Vorgegebener Achsabstand.
    :param verhaeltnis: ``d2 / d1``.
    :return: Tupel ``(d1, d2)``.
    """
    h = versatz_halbwert(1.0, float(verhaeltnis))
    d1 = 2.0 * L * np.tan(theta_fwhm.m_as("rad")) / h
    return d1, verhaeltnis * d1


@ureg.check("[length]", "[length]", "[length]", None)
def winkelantwort(d1: Quantity, d2: Quantity, L: Quantity, n_theta: int = 601):
    """Winkelantwort eines koaxialen Blendenpaars.

    Zwei Blenden lassen unter dem Einfallswinkel ``theta`` die
    Schnittflaeche ihrer gegeneinander verschobenen Oeffnungen durch;
    die Verschiebung ist ``s = L tan(theta)``. Daraus entsteht eine
    trapezaehnliche Kurve: bis ``theta_0`` volle Transmission, danach
    Abfall bis auf null bei ``theta_max``.

    Diese Fassung ersetzt die frueheren zwei geschlossenen Formeln fuer
    ``theta_0`` und ``theta_max``. Der Grund ist der Halbwertswinkel:
    er liegt zwischen beiden, folgt aber keiner der beiden Formeln und
    ist die Groesse, auf die ISO 7027-1 auszulegen ist. Er kommt hier
    aus derselben Kurve wie die anderen beiden, statt aus einer
    zusaetzlichen Naeherung.

    Bei ``d1 == d2`` ist ``theta_0 = 0``: die Antwort hat kein Plateau
    und laeuft von Beginn an ab. Anders als :func:`blendenabstand` mit
    ``"plateau"`` ist dieser Fall hier kein Fehler, sondern eine
    gueltige, nur eben dreieckige Antwort.

    :param d1: Durchmesser der ersten Blende.
    :param d2: Durchmesser der zweiten Blende.
    :param L: Achsabstand der Blenden.
    :param n_theta: Stuetzstellen der zurueckgegebenen Kurve.
    :return: :class:`Winkelantwort`; alle Winkel als Halbwinkel in dem
        Medium, in dem die Blenden stehen.
    """
    r1 = (d1 / 2.0).to(d1.units)
    r2 = (d2 / 2.0).to(d1.units)
    L_ = L.to(d1.units)

    a = float(r1.magnitude)
    b = float(r2.m_as(d1.units))
    laenge = float(L_.magnitude)

    theta_0 = np.arctan(abs(a - b) / laenge)
    theta_max = np.arctan((a + b) / laenge)

    theta = np.linspace(0.0, theta_max, n_theta)
    s = laenge * np.tan(theta)
    tau = _zahl(ueberlapp_flaeche(r1, r2, Q_(s, d1.units)), d1.units**2)
    tau = tau / tau[0]

    theta_fwhm = np.arctan(versatz_halbwert(a, b) / laenge)

    return Winkelantwort(
        theta=Q_(theta, "rad"),
        tau=tau,
        theta_0=Q_(theta_0, "rad"),
        theta_fwhm=Q_(theta_fwhm, "rad"),
        theta_max=Q_(theta_max, "rad"),
    )


# =====================================================================
# Normpruefung
# =====================================================================


class NormPruefung(NamedTuple):
    """Ergebnis von :func:`norm_pruefung`. Alle Winkel im Wasser."""

    omega_theta: Quantity  # Oeffnungswinkel als VOLLwinkel, aus der FWHM
    theta_0: Quantity  # Plateaugrenze, Halbwinkel
    theta_fwhm: Quantity  # Halbwertswinkel, Halbwinkel
    theta_max: Quantity  # Nullstelle, Halbwinkel
    im_fenster: bool  # omega_theta innerhalb der Normvorgabe
    blende_begrenzt: bool  # theta_max <= theta_hca
    gueltig: bool  # beide Pruefungen bestanden
    befund: str  # Klartext fuer Bericht und Auslegungslauf


def norm_pruefung(
    antwort: Winkelantwort,
    n_wasser: float = N_WASSER,
    fenster: tuple[Quantity, Quantity] = NORM_FENSTER_NEPHELOMETRIE,
    theta_hca: Quantity = THETA_HCA,
) -> NormPruefung:
    """Prueft eine Winkelantwort gegen ISO 7027-1:2016, 5.3.1.1.

    Die Norm nennt in 5.3.1.1 d) einen Oeffnungswinkel ``Omega_theta``
    zwischen 20 und 30 Grad **im Wasser**. ``Omega`` ist nach CIE-
    Vokabular der ebene Oeffnungswinkel des Kegels, also ein
    *Vollwinkel*; die Blenden stehen dagegen in Luft. Beide Wechsel --
    halb zu voll und Luft zu Wasser -- passieren hier und sonst
    nirgends.

    Welcher Winkel der trapezaehnlichen Antwort ``Omega_theta`` ist,
    laesst die Norm offen. Diese Auslegung nimmt den **Halbwertswinkel**:
    er ist die optikuebliche Lesart, liegt zwischen Plateaugrenze und
    Nullstelle und reagiert anders als die beiden auf *beide*
    Blendendurchmesser. ``theta_0`` und ``theta_max`` werden mitgefuehrt,
    damit die Wahl im Bericht nachvollziehbar bleibt.

    Zusaetzlich geprueft wird, ob die Blende ueberhaupt begrenzt: liegt
    ``theta_max`` ueber dem halben Kegelwinkel des Sensors, ist nicht das
    Blendenpaar die begrenzende Blende, sondern das Sichtfeld des
    Detektors. Die gerechnete Winkelantwort gilt dann nicht, und der
    Oeffnungswinkel ist gar nicht eingestellt. 5.3.1.1 d) ist zwar nur
    eine Empfehlung ("should"), diese Pruefung dagegen eine Aussage
    ueber die Gueltigkeit der eigenen Rechnung.

    :param antwort: Ergebnis von :func:`winkelantwort`, Winkel in Luft.
    :param n_wasser: Brechzahl der Probe.
    :param fenster: Zulaessiger Bereich des Vollwinkels im Wasser.
    :param theta_hca: Halber Kegelwinkel des Sensorsichtfeldes.
    :return: :class:`NormPruefung`.
    """
    nach_wasser = partial(snells_gesetz, n_in=N_LUFT, n_out=n_wasser)

    th_0 = nach_wasser(antwort.theta_0)
    th_fwhm = nach_wasser(antwort.theta_fwhm)
    th_max = nach_wasser(antwort.theta_max)
    omega = voll_winkel(th_fwhm)

    # Numerische Toleranz, keine fachliche: eine Auslegung genau auf den
    # Fensterrand (Omega = 30.000 deg) faellt sonst durch, weil der Wert
    # aus Snellius und Arkustangens in der letzten Stelle darueber landet.
    # Fertigungstoleranz gehoert nicht hierher, sondern in den Abstand zum
    # Rand, den die Auslegung selbst waehlt.
    unten, oben = fenster
    rand = Q_(1e-9, "deg")
    im_fenster = bool(unten - rand <= omega <= oben + rand)
    begrenzt = bool(antwort.theta_max <= theta_hca)

    if not begrenzt:
        befund = (
            f"Blende begrenzt nicht: theta_max = "
            f"{antwort.theta_max.to('deg').magnitude:.2f} deg in Luft liegt ueber dem "
            f"Sensorkegel von {theta_hca.to('deg').magnitude:.2f} deg. Der Detektor "
            f"ist die begrenzende Blende, der Oeffnungswinkel ist nicht eingestellt."
        )
    elif im_fenster:
        befund = (
            f"Omega_theta = {omega.to('deg').magnitude:.2f} deg im Wasser, "
            f"innerhalb {unten.to('deg').magnitude:.0f} bis "
            f"{oben.to('deg').magnitude:.0f} deg (ISO 7027-1 5.3.1.1 d)."
        )
    else:
        richtung = "unter" if omega < unten else "ueber"
        befund = (
            f"Omega_theta = {omega.to('deg').magnitude:.2f} deg im Wasser liegt "
            f"{richtung} dem Normfenster {unten.to('deg').magnitude:.0f} bis "
            f"{oben.to('deg').magnitude:.0f} deg."
        )

    return NormPruefung(
        omega_theta=omega.to("deg"),
        theta_0=th_0.to("deg"),
        theta_fwhm=th_fwhm.to("deg"),
        theta_max=th_max.to("deg"),
        im_fenster=im_fenster,
        blende_begrenzt=begrenzt,
        gueltig=im_fenster and begrenzt,
        befund=befund,
    )


# =====================================================================
# Raumwinkel und Durchsatz
# =====================================================================


def raumwinkel(theta: Quantity) -> Quantity:
    r"""Raumwinkel eines Kegels mit Halbwinkel ``theta``.

    ``Omega = 2 pi (1 - cos theta)``

    :param theta: **Halb**\ winkel zur optischen Achse.
    :return: Raumwinkel in Steradiant.
    """
    return Q_(2.0 * np.pi * (1.0 - np.cos(theta.m_as("rad"))), "sr")


def etendue_referenz(a_aktiv: Quantity, theta_hca: Quantity = THETA_HCA) -> Quantity:
    """Etendue des unbeschnittenen Sensors.

    ``G0 = A_aktiv * Omega(theta_hca)`` -- der Lichtleitwert, den der
    Detektor ohne jede Blende davor annimmt. Bezugsgroesse fuer das
    Durchsatzverhaeltnis ``k = G / G0``.

    :param a_aktiv: Aktive Photodiodenflaeche, nicht die Blendenoeffnung.
    :param theta_hca: Halber Kegelwinkel des Sichtfeldes.
    :return: Etendue in m^2 sr.
    """
    return (a_aktiv * raumwinkel(theta_hca)).to("m**2 * sr")


def k_max(theta_luft: Quantity, theta_hca: Quantity = THETA_HCA) -> Quantity:
    r"""Obergrenze des Durchsatzverhaeltnisses.

    ``k_max = Omega(theta_L) / Omega(theta_hca)``

    Gilt fuer eine **rechteckige** Winkelantwort: wer den Empfangskegel
    hart bei ``theta_luft`` abschneidet, behaelt hoechstens diesen
    Bruchteil des Sensordurchsatzes, unabhaengig von der Blendengroesse.

    Ein Blendenpaar hat aber keine rechteckige Antwort, sondern eine
    trapezaehnliche: zwischen Halbwertswinkel und ``theta_max`` nimmt es
    noch teilweise an. Sein Durchsatz liegt deshalb **ueber** diesem
    Wert -- beim Auslegungspunkt dieser Kammer etwa bei 0.27 statt 0.21.
    Das ist kein Verstoss gegen die Etendue-Erhaltung, sondern der
    Unterschied der beiden Konventionen. Die harte Schranke ist
    ``Omega(theta_max)/Omega(theta_hca)``, und die haelt das Paar ein,
    solange :func:`norm_pruefung` ``blende_begrenzt`` meldet.

    Als konservative Vorab-Abschaetzung des Signalbudgets bleibt der
    Wert brauchbar; als exakte Obergrenze taugt er nicht.

    :param theta_luft: **Halb**\ winkel des geforderten Empfangskegels
        in Luft.
    :param theta_hca: Halber Kegelwinkel des Sensorsichtfeldes.
    :return: Verhaeltnis, dimensionslos.
    """
    return (raumwinkel(theta_luft) / raumwinkel(theta_hca)).to("dimensionless")


def winkel_aequivalent(g: Quantity, a1: Quantity) -> Quantity:
    """Aequivalenter Top-Hat-Halbwinkel zu einer gegebenen Etendue.

    Beantwortet: welcher rechteckige Empfangskegel ueber der Flaeche
    ``a1`` haette denselben Lichtleitwert? Dient der Plausibilisierung --
    liegt das Ergebnis deutlich unter dem Randstrahlwinkel, arbeitet die
    Blende stark vignettierend.

    Eine ebene Blende kann hoechstens die Halbkugel annehmen, also
    ``Omega <= 2 pi`` und damit ``theta <= 90`` Grad. Ein groesserer Wert
    ist kein Winkel, sondern das Anzeichen, dass ``g`` aus einer
    Naeherung ausserhalb ihres Gueltigkeitsbereichs stammt --
    ``arccos`` wuerde dafuer stillschweigend stumpfe Winkel liefern.

    :param g: Etendue des Blendenpaars.
    :param a1: Bezugsflaeche, ueblicherweise die aktive Detektorflaeche.
    :return: Halbwinkel in rad, zwischen 0 und 90 Grad.
    :raises ValueError: Wenn der zugehoerige Raumwinkel die Halbkugel
        ueberschreitet.
    """
    omega = (g / a1).to("sr").magnitude
    rest = 1.0 - omega / (2.0 * np.pi)
    if rest < 0.0:
        raise ValueError(
            f"Omega = {omega:.3f} sr ueber der Halbkugel (2 pi = 6.283 sr): "
            f"Etendue {g:~P} ist fuer die Flaeche {a1:~P} nicht erreichbar. "
            "Kein aequivalenter Winkel -- vermutlich stammt g aus der "
            "Fernfeldnaeherung A1*A2/L**2 bei L in der Groessenordnung der "
            "Blendendurchmesser."
        )
    return Q_(float(np.arccos(rest)), "rad")


# =====================================================================
# Blendenauslegung
# =====================================================================


class GateBlenden(NamedTuple):
    """Ergebnis von :func:`gate_blenden`."""

    theta_fwhm_luft: Quantity  # geforderter Halbwinkel in Luft
    l_min: Quantity  # kleinster Abstand, bei dem d_min noch reicht
    d_bei_l_max: Quantity  # gleiche Blenden, die l_max gerade ausnutzen
    theta_max_luft: Quantity  # Randstrahlwinkel bei gleichen Blenden
    gleiche_blenden_begrenzen: bool  # theta_max <= theta_hca bei d1 = d2
    machbar: bool  # notwendige Bedingung: L_min <= l_max
    befund: str


def gate_blenden(
    omega_soll: Quantity,
    d_min: Quantity,
    l_max: Quantity,
    n_wasser: float = N_WASSER,
    theta_hca: Quantity = THETA_HCA,
) -> GateBlenden:
    r"""Prueft vorab, ob Mindestdurchmesser und Bauraum zusammenpassen.

    Diese Pruefung gehoert **vor** jede Blendenoptimierung -- reisst sie,
    rettet keine Durchmesserwahl die Geometrie mehr, und die
    Konzeptaenderung verschiebt ohnehin alle Randbedingungen.

    Die Winkelantwort haengt nur von den Verhaeltnissen ``d1/L`` und
    ``d2/L`` ab. Fuer einen geforderten Halbwertswinkel gibt es deshalb
    zu jedem Blendenpaar genau einen Abstand, und der waechst linear mit
    den Durchmessern. Der kleinste zulaessige Abstand gehoert damit zum
    kleinsten zulaessigen Blendenpaar, also ``d1 = d2 = d_min``:

        L_min = s_halb(d_min/2, d_min/2) / tan(theta_fwhm)

    Gleiche Blenden sind hier der guenstigste Fall: bei festem ``L`` und
    festem Halbwertswinkel wird die *kleinere* der beiden Blenden genau
    dann am groessten, wenn beide gleich sind. Was an diesem Punkt
    scheitert, scheitert an jedem anderen erst recht.

    ``machbar`` traegt nur diese eine, wirklich notwendige Bedingung.
    Der ebenfalls berechnete Randstrahlwinkel gilt dagegen nur fuer
    *gleiche* Blenden und ist dort am ungunstigsten: liegt er ueber dem
    Sensorkegel, begrenzen gleiche Blenden nicht mehr, ungleiche aber
    sehr wohl -- deren Antwort faellt steiler ab. Das ist deshalb ein
    Hinweis in ``gleiche_blenden_begrenzen``, kein Ausschluss. Die
    verbindliche Pruefung je Geometrie macht :func:`norm_pruefung`.

    :param omega_soll: Geforderter Oeffnungswinkel als **Voll**\ winkel
        im Wasser (Normvorgabe).
    :param d_min: Kleinster fertigbarer Blendendurchmesser.
    :param l_max: Groesster verfuegbarer Achsabstand (Bauraum).
    :param n_wasser: Brechzahl der Probe.
    :param theta_hca: Halber Kegelwinkel des Sensorsichtfeldes.
    :return: :class:`GateBlenden`.
    """
    theta_fwhm = snells_gesetz(halb_winkel(omega_soll), n_wasser, N_LUFT)

    l_min = blendenabstand_fwhm(theta_fwhm, d_min, d_min)
    d_bei_l_max, _ = durchmesser_fuer_fwhm(theta_fwhm, l_max, 1.0)

    # Bei gleichen Blenden mit Radius r und Abstand L gilt
    #     tan(theta_fwhm) = r * h(1) / L      mit h(1) = s_halb(1, 1)
    #     tan(theta_max)  = (r + r) / L = 2 r / L
    # also tan(theta_max) = 2 / h(1) * tan(theta_fwhm), unabhaengig von der
    # Baugroesse. Das Verhaeltnis ist damit allein durch den geforderten
    # Oeffnungswinkel festgelegt.
    h1 = versatz_halbwert(1.0, 1.0)
    theta_max = Q_(
        float(np.arctan(2.0 * np.tan(theta_fwhm.m_as("rad")) / h1)), "rad"
    )

    passt_bauraum = bool(l_min <= l_max)
    begrenzt = bool(theta_max <= theta_hca)

    if not passt_bauraum:
        befund = (
            f"Bauraum reicht nicht: d_min = {d_min.to('mm').magnitude:.2f} mm "
            f"verlangt L >= {l_min.to('mm').magnitude:.2f} mm, verfuegbar sind "
            f"{l_max.to('mm').magnitude:.2f} mm. Auswege: kleinere Blenden "
            f"fertigen, mehr Bautiefe schaffen, oder einen groesseren "
            f"Oeffnungswinkel waehlen."
        )
    elif not begrenzt:
        befund = (
            f"Machbar, aber nur mit ungleichen Blenden: zu "
            f"Omega = {omega_soll.to('deg').magnitude:.1f} deg gehoert bei gleichen "
            f"Blenden ein Randstrahlwinkel von "
            f"{theta_max.to('deg').magnitude:.1f} deg in Luft, ueber dem Sensorkegel "
            f"von {theta_hca.to('deg').magnitude:.1f} deg. Ungleiche Blenden fallen "
            f"steiler ab und begrenzen wieder -- zum Preis der Etendue."
        )
    else:
        befund = (
            f"Machbar: L zwischen {l_min.to('mm').magnitude:.2f} und "
            f"{l_max.to('mm').magnitude:.2f} mm, gleiche Blenden dabei zwischen "
            f"{d_min.to('mm').magnitude:.2f} und "
            f"{d_bei_l_max.to('mm').magnitude:.2f} mm."
        )

    return GateBlenden(
        theta_fwhm_luft=theta_fwhm.to("deg"),
        l_min=l_min.to(l_max.units),
        d_bei_l_max=d_bei_l_max.to(d_min.units),
        theta_max_luft=theta_max.to("deg"),
        gleiche_blenden_begrenzen=begrenzt,
        machbar=passt_bauraum,
        befund=befund,
    )


class Blendenpaar(NamedTuple):
    """Ergebnis von :func:`blendenpaar`."""

    d1: Quantity  # detektorseitige Blende
    d2: Quantity  # kammerseitige Blende
    L: Quantity  # Achsabstand
    verhaeltnis: float  # d2 / d1
    antwort: Winkelantwort
    norm: NormPruefung
    G: Quantity  # Etendue, exakte koaxiale Form
    k: Quantity  # G / G0, Durchsatz gegen den unbeschnittenen Sensor
    gueltig: bool
    befund: str


def _formfunktion(verhaeltnisse: np.ndarray) -> np.ndarray:
    """``s_halb(1, v)`` fuer ein ganzes Verhaeltnisgitter."""
    return np.array([_versatz_halbwert_einheit(float(v)) for v in verhaeltnisse])


def _kandidaten(
    theta_fwhm_rad, verhaeltnisse, l_max, d_min, d1_max, d2_max, raster, d1_fest
):
    """Zu jedem Verhaeltnis das groesste zulaessige Blendenpaar, vektorisiert.

    Rechnet in nackten Zahlen statt in Quantities: die Suche laeuft ueber
    einige hundert Verhaeltnisse je Gitterpunkt, und pint kostet dabei
    ein Vielfaches der eigentlichen Arithmetik. Einheiten kommen erst am
    Ergebnis wieder dazu.

    Die Etendue waechst quadratisch mit der Baugroesse, die Winkel sind
    davon unabhaengig -- der beste Punkt zu jedem Verhaeltnis nutzt
    deshalb immer den vollen Bauraum aus, sofern kein ``d_max`` vorher
    greift.

    :return: Tupel ``(d1, d2, L, gueltig)`` als Arrays gleicher Laenge.
    """
    tan = np.tan(theta_fwhm_rad)
    h = _formfunktion(verhaeltnisse)

    if d1_fest is not None:
        # Die detektorseitige Blende ist vorgegeben (beim TCS3448 das
        # eingebaute Pinhole). Dann laesst sich das Paar nicht mehr frei
        # skalieren: d1 steht, d2 folgt dem Verhaeltnis, und der Abstand
        # ergibt sich aus der Halbwertsbedingung statt aus dem Bauraum.
        d1 = np.full_like(h, d1_fest)
        d2 = verhaeltnisse * d1
        laenge = d1 / 2.0 * h / tan
    else:
        d1 = 2.0 * l_max * tan / h
        d2 = verhaeltnisse * d1
        laenge = np.full_like(d1, l_max)

    # Beide Blenden haben eigene Obergrenzen: die detektorseitige die
    # aktive Photodiodenflaeche, die kammerseitige den Bohrungsdurchmesser.
    # Herunterskaliert wird das ganze Paar, damit die Winkel erhalten
    # bleiben -- die Etendue faellt dabei quadratisch.
    faktor = np.ones_like(d1)
    # Bei festem d1 darf NICHT skaliert werden -- das Pinhole schrumpft
    # nicht mit. Ein Verhaeltnis, dessen Abstand den Bauraum sprengt, ist
    # schlicht unzulaessig; das faengt die Bauraumpruefung unten ab.
    # (Frueher wurde hier auf l_max heruntergerechnet und lieferte ein d1
    # unter dem Pinhole -- ein stilles falsches Ergebnis.)
    if d1_max is not None and d1_fest is None:
        faktor = np.minimum(faktor, d1_max / d1)
    if d2_max is not None:
        faktor = np.minimum(faktor, d2_max / d2)
    d1, d2, laenge = d1 * faktor, d2 * faktor, laenge * faktor

    if raster is not None:
        d1 = np.round(d1 / raster) * raster
        d2 = np.round(d2 / raster) * raster
        # Nach dem Runden stimmt das Verhaeltnis nicht mehr exakt; der
        # Abstand wird deshalb aus den gerundeten Durchmessern neu
        # bestimmt, damit der Halbwertswinkel trotzdem genau getroffen
        # wird.
        brauchbar = (d1 > 0) & (d2 > 0)
        laenge = np.where(brauchbar, laenge, np.nan)
        v_neu = np.divide(d2, d1, out=np.ones_like(d1), where=brauchbar)
        laenge = np.where(
            brauchbar, d1 / 2.0 * _formfunktion(v_neu) / tan, np.nan
        )

    # Der Mindestdurchmesser gilt fuer die Blenden, die gefertigt werden.
    # Ein vorgegebenes d1 ist eine Bauteileigenschaft und faellt nicht
    # darunter.
    kleinste = d2 if d1_fest is not None else np.minimum(d1, d2)
    gueltig = (
        np.isfinite(laenge)
        & (kleinste >= d_min)
        & (laenge <= l_max * (1.0 + 1e-12))
    )
    if d1_max is not None:
        gueltig &= d1 <= d1_max * (1.0 + 1e-12)
    if d2_max is not None:
        gueltig &= d2 <= d2_max * (1.0 + 1e-12)
    return d1, d2, laenge, gueltig


def blendenpaar(
    omega_soll: Quantity,
    d_min: Quantity,
    l_max: Quantity,
    *,
    a_aktiv: Quantity | None = None,
    d_max: Quantity | None = None,
    d1_max: Quantity | None = None,
    d2_max: Quantity | None = None,
    d1_fest: Quantity | None = None,
    raster: Quantity | None = None,
    verhaeltnis: float | None = None,
    n_wasser: float = N_WASSER,
    theta_hca: Quantity = THETA_HCA,
    n_verhaeltnisse: int = 801,
) -> Blendenpaar:
    r"""Legt ein Blendenpaar auf einen Oeffnungswinkel aus.

    Gesucht ist das Paar mit der groessten Etendue, das den geforderten
    Halbwertswinkel einstellt und dabei Mindestdurchmesser, Bauraum und
    Sensorkegel einhaelt.

    Der Suchraum ist eindimensional, nicht zweidimensional: zu jedem
    Verhaeltnis ``d2/d1`` liegt die beste Baugroesse fest, weil die
    Etendue quadratisch mit ihr waechst und die Winkel unveraendert
    laesst. Gesucht wird deshalb nur ueber das Verhaeltnis, und der
    Abstand ist das Ergebnis, nicht die Vorgabe.

    :param omega_soll: Geforderter Oeffnungswinkel als **Voll**\ winkel
        im Wasser.
    :param d_min: Kleinster fertigbarer Blendendurchmesser. Beide Blenden
        muessen ihn einhalten.
    :param l_max: Groesster verfuegbarer Achsabstand.
    :param a_aktiv: Aktive Photodiodenflaeche fuer den Bezug ``k``.
        Voreinstellung: Flaeche der detektorseitigen Blende.
    :param d_max: Groesster fertigbarer Durchmesser, etwa aus dem
        Bohrungsdurchmesser. ``None`` laesst ihn offen.
    :param d1_fest: Fest vorgegebene detektorseitige Blende. Beim
        TCS3448 ist das das eingebaute Pinhole
        (:data:`D_PINHOLE_TCS3448`): der Strahlengang hat dort bereits
        eine Blende, sie ist nicht waehlbar. Dann bestimmt die
        Halbwertsbedingung den Abstand, nicht der Bauraum, und
        ``d_min`` gilt nur noch fuer die kammerseitige Blende.
    :param raster: Fertigungsraster der Durchmesser, etwa
        ``Q_(0.1, "mm")``. Die Durchmesser werden darauf gerundet und
        der Abstand danach exakt nachgezogen, damit der Winkel trotz
        Rundung stimmt. ``None`` rechnet stufenlos.
    :param verhaeltnis: Festes ``d2/d1`` statt der Optimierung. Fuer
        Vergleichsrechnungen und wenn eine Blende baulich feststeht.
    :param n_wasser: Brechzahl der Probe.
    :param theta_hca: Halber Kegelwinkel des Sensorsichtfeldes.
    :param n_verhaeltnisse: Stuetzstellen der Suche ueber ``d2/d1``,
        geometrisch gestuft zwischen 1/8 und 8.
    :return: :class:`Blendenpaar`. Bei ``gueltig = False`` steht der
        Grund in ``befund``; die Geometriefelder tragen dann den besten
        gefundenen Punkt, nicht eine brauchbare Loesung.
    :raises ValueError: Wenn zu keinem Verhaeltnis ein Paar existiert,
        das Mindestdurchmesser und Bauraum zugleich einhaelt.
    """
    gate = gate_blenden(omega_soll, d_min, l_max, n_wasser, theta_hca)
    theta_fwhm = gate.theta_fwhm_luft

    if verhaeltnis is not None:
        verhaeltnisse = np.array([float(verhaeltnis)])
    else:
        verhaeltnisse = np.geomspace(1.0 / 8.0, 8.0, n_verhaeltnisse)

    # d_max ist die Kurzform fuer "beide gleich begrenzt".
    grenze_1 = d1_max if d1_max is not None else d_max
    grenze_2 = d2_max if d2_max is not None else d_max

    einheit = l_max.units
    d1_z, d2_z, l_z, gueltig = _kandidaten(
        theta_fwhm.m_as("rad"),
        verhaeltnisse,
        l_max.magnitude,
        d_min.m_as(einheit),
        None if grenze_1 is None else grenze_1.m_as(einheit),
        None if grenze_2 is None else grenze_2.m_as(einheit),
        None if raster is None else raster.m_as(einheit),
        None if d1_fest is None else d1_fest.m_as(einheit),
    )

    # Der Randstrahlwinkel haengt nur vom Verhaeltnis ab, nicht von der
    # Baugroesse. Liegt er ueber dem Sensorkegel, gilt die gerechnete
    # Winkelantwort nicht -- solche Punkte sind keine Kandidaten.
    with np.errstate(invalid="ignore"):
        theta_max = np.arctan((d1_z + d2_z) / (2.0 * l_z))
    gueltig &= theta_max <= theta_hca.m_as("rad")

    if not gueltig.any():
        # Haeufigster Fall und eigene Meldung wert: der Mindestdurchmesser
        # liegt ueber einer der beiden Obergrenzen, dann existiert gar kein
        # zulaessiger Durchmesser -- unabhaengig von Winkel und Bauraum.
        for grenze, was in ((grenze_1, "detektorseitig"), (grenze_2, "kammerseitig")):
            if grenze is not None and d_min > grenze:
                raise ValueError(
                    f"d_min = {d_min.to('mm').magnitude:.2f} mm liegt ueber der "
                    f"{was}en Obergrenze von "
                    f"{grenze.to('mm').magnitude:.2f} mm. Kein Durchmesser erfuellt "
                    f"beides -- kleinere Blenden fertigen oder die Grenze anheben."
                )
        raise ValueError(f"Kein Blendenpaar erfuellt die Vorgaben. {gate.befund}")

    # Geschlossene koaxiale Etendue, in nackten Zahlen ueber das ganze Gitter.
    r1, r2 = d1_z / 2.0, d2_z / 2.0
    summe = r1**2 + r2**2 + l_z**2
    with np.errstate(invalid="ignore"):
        g_z = (
            np.pi**2
            / 2.0
            * (summe - np.sqrt(np.maximum(summe**2 - 4 * r1**2 * r2**2, 0.0)))
        )
    beste = int(np.argmax(np.where(gueltig, g_z, -np.inf)))

    d1 = Q_(float(d1_z[beste]), einheit)
    d2 = Q_(float(d2_z[beste]), einheit)
    L = Q_(float(l_z[beste]), einheit)
    v = float((d2 / d1).to("dimensionless").magnitude)
    g = etendue_koaxial(d1 / 2.0, d2 / 2.0, L)
    antwort = winkelantwort(d1, d2, L)
    norm = norm_pruefung(antwort, n_wasser, theta_hca=theta_hca)

    a1 = kreis_flaeche_d(d1) if a_aktiv is None else a_aktiv
    k = (g / etendue_referenz(a1, theta_hca)).to("dimensionless")

    if not gate.machbar:
        befund = gate.befund
    elif not norm.gueltig:
        befund = norm.befund
    else:
        befund = (
            f"d1 = {d1.to('mm').magnitude:.2f} mm, d2 = {d2.to('mm').magnitude:.2f} mm, "
            f"L = {L.to('mm').magnitude:.2f} mm. {norm.befund}"
        )

    return Blendenpaar(
        d1=d1,
        d2=d2,
        L=L,
        verhaeltnis=v,
        antwort=antwort,
        norm=norm,
        G=g.to("mm**2"),
        k=k,
        gueltig=bool(norm.gueltig and gate.machbar),
        befund=befund,
    )


class BlendenFeld(NamedTuple):
    """Ergebnis von :func:`blenden_feld`. Alle Felder haben Gitterform."""

    omega: Quantity  # Oeffnungswinkel, voll, im Wasser
    verhaeltnis: np.ndarray  # d2 / d1
    d1: Quantity
    d2: Quantity
    L: Quantity
    theta_max: Quantity  # Randstrahlwinkel in Luft
    G: Quantity  # Etendue, exakte koaxiale Form
    ok_d_min: np.ndarray  # beide Blenden >= d_min
    ok_begrenzt: np.ndarray  # theta_max <= theta_hca
    gueltig: np.ndarray  # Konjunktion aller Pruefungen


def blenden_feld(
    omega_bereich: Quantity,
    verhaeltnis_bereich: np.ndarray,
    d_min: Quantity,
    l_max: Quantity,
    n_wasser: float = N_WASSER,
    theta_hca: Quantity = THETA_HCA,
    d_max: Quantity | None = None,
    d1_max: Quantity | None = None,
    d2_max: Quantity | None = None,
    d1_fest: Quantity | None = None,
) -> BlendenFeld:
    """Rechnet das Blendenfeld ueber Oeffnungswinkel und Durchmesserverhaeltnis.

    Zeigt den Zielkonflikt, den :func:`blendenpaar` nur als Optimum
    zurueckgibt: nach oben im Normfenster waechst die erreichbare
    Etendue, zugleich waechst der Randstrahlwinkel und laeuft gegen den
    Sensorkegel. Wo diese Grenze bindet, weicht die Auslegung auf
    ungleiche Blenden aus und verliert dabei wieder Etendue.

    Ungueltige Gitterpunkte bleiben in der Gitterform stehen und sind
    ueber ``gueltig`` maskierbar (siehe ``wendelkanal.maskiert``);
    Filtern wuerde die Gitterform zerstoeren.

    :param omega_bereich: 1D-Array der Oeffnungswinkel, voll, im Wasser.
    :param verhaeltnis_bereich: 1D-Array der Verhaeltnisse ``d2/d1``.
    :param d_min: Kleinster fertigbarer Blendendurchmesser.
    :param l_max: Groesster verfuegbarer Achsabstand.
    :param n_wasser: Brechzahl der Probe.
    :param theta_hca: Halber Kegelwinkel des Sensorsichtfeldes.
    :param d_max: Kurzform fuer "beide Blenden gleich begrenzt".
    :param d1_max: Obergrenze der detektorseitigen Blende, ueblicherweise
        die aktive Photodiodenflaeche.
    :param d2_max: Obergrenze der kammerseitigen Blende, ueblicherweise
        der Bohrungsdurchmesser.
    :param d1_fest: Fest vorgegebene detektorseitige Blende, siehe
        :func:`blendenpaar`. Dann folgt der Abstand aus der
        Halbwertsbedingung statt aus dem Bauraum, und ``d_min`` gilt nur
        noch fuer die kammerseitige Blende.
    :return: :class:`BlendenFeld`.
    """
    grenze_1 = d1_max if d1_max is not None else d_max
    grenze_2 = d2_max if d2_max is not None else d_max
    omega_gitter, v_gitter = np.meshgrid(
        omega_bereich.m_as("deg"), np.asarray(verhaeltnis_bereich, dtype=float)
    )
    form = omega_gitter.shape

    d1 = np.zeros(form)
    d2 = np.zeros(form)
    laenge = np.zeros(form)
    g = np.zeros(form)

    einheit = l_max.units
    for index in np.ndindex(form):
        theta = snells_gesetz(
            halb_winkel(Q_(omega_gitter[index], "deg")), n_wasser, N_LUFT
        )
        if d1_fest is not None:
            a = d1_fest
            b = v_gitter[index] * d1_fest
            L = blendenabstand_fwhm(theta, a, b)
        else:
            a, b = durchmesser_fuer_fwhm(theta, l_max, v_gitter[index])
            L = l_max
        faktor = 1.0
        if l_max < L and d1_fest is None:
            faktor = (l_max / L).to("dimensionless").magnitude
        elif l_max < L:
            # festes d1 laesst sich nicht mitskalieren: Punkt ist unzulaessig
            d1[index] = d2[index] = laenge[index] = g[index] = np.nan
            continue
        if grenze_1 is not None and d1_fest is None:
            faktor = min(faktor, (grenze_1 / a).to("dimensionless").magnitude)
        if grenze_2 is not None:
            faktor = min(faktor, (grenze_2 / b).to("dimensionless").magnitude)
        if faktor < 1.0:
            a, b, L = a * faktor, b * faktor, L * faktor
        d1[index] = a.m_as(einheit)
        d2[index] = b.m_as(einheit)
        laenge[index] = L.m_as(einheit)
        g[index] = etendue_koaxial(a / 2.0, b / 2.0, L).m_as("mm**2")

    with np.errstate(invalid="ignore"):
        theta_max = np.arctan((d1 + d2) / (2.0 * laenge))

    # Der Mindestdurchmesser gilt nur fuer gefertigte Blenden; ein
    # vorgegebenes d1 ist Bauteileigenschaft.
    kleinste = d2 if d1_fest is not None else np.minimum(d1, d2)
    with np.errstate(invalid="ignore"):
        ok_d_min = kleinste >= d_min.m_as(einheit)
        ok_begrenzt = theta_max <= theta_hca.m_as("rad")
    ok_bauraum = np.isfinite(laenge)

    return BlendenFeld(
        omega=Q_(omega_gitter, "deg"),
        verhaeltnis=v_gitter,
        d1=Q_(d1, einheit),
        d2=Q_(d2, einheit),
        L=Q_(laenge, einheit),
        theta_max=Q_(theta_max, "rad").to("deg"),
        G=Q_(g, "mm**2"),
        ok_d_min=ok_d_min,
        ok_begrenzt=ok_begrenzt,
        gueltig=ok_d_min & ok_begrenzt & ok_bauraum,
    )


# =====================================================================
# Quellenseite: Kollimation
# =====================================================================

# ISO 7027-1:2016, 5.3.1.1 b): keine Divergenz von der Parallelitaet,
# Konvergenz hoechstens 1.5 Grad. Anders als der Oeffnungswinkel in d)
# ist das ein "shall", also verbindlich.
NORM_KONVERGENZ_MAX = Q_(1.5, "deg")

# ISO 7027-1:2016, 5.3.1.1 c): Messwinkel 90 Grad plus/minus 2.5 Grad.
NORM_ACHSWINKEL_TOLERANZ = Q_(2.5, "deg")


class Kollimator(NamedTuple):
    """Ergebnis von :func:`kollimator`."""

    d_strahl: Quantity  # Durchmesser des austretenden Strahls
    theta_rest: Quantity  # geforderter Halbwinkel IM MEDIUM
    theta_luft: Quantity  # derselbe Winkel in Luft, dort stehen die Blenden
    l_noetig: Quantity  # noetige Laenge des Blendenstapels
    l_max: Quantity | None  # verfuegbarer Bauraum, falls vorgegeben
    G: Quantity  # Etendue des Stapels
    anteil_led: float | None  # Bruchteil der LED-Abstrahlung, der durchkommt
    machbar: bool | None  # l_noetig <= l_max; None ohne Bauraumvorgabe
    befund: str


def kollimator(
    d_strahl: Quantity,
    theta_rest: Quantity = NORM_KONVERGENZ_MAX,
    l_max: Quantity | None = None,
    theta_led: Quantity | None = None,
    n_medium: float = N_WASSER,
) -> Kollimator:
    r"""Blendenstapel, der einen LED-Strahl auf eine Restaufweitung bringt.

    Zwei gleich grosse Blenden im Abstand ``L`` lassen Strahlen bis zum
    Randstrahlwinkel ``arctan(d/L)`` durch. Fuer eine geforderte
    Restaufweitung folgt daraus

        L = d_strahl / tan(theta_rest)

    **Die Norm meint den Strahl in der Probe, die Blenden stehen aber in
    Luft.** Beim Eintritt ins Wasser wird der Kegel eingeengt, in Luft
    darf er also um den Faktor der Brechzahl weiter sein: 1.5 Grad im
    Wasser entsprechen 2.0 Grad in Luft. Das verkuerzt den Stapel um ein
    Viertel und ist geschenkt. ``theta_rest`` wird deshalb als Winkel
    **im Medium** gelesen; ``n_medium = 1.0`` rechnet ohne Fenster.

    Das ist die Auslegung der Quellenseite nach ISO 7027-1 5.3.1.1 b).
    Sie wird schnell teuer: die Laenge waechst linear mit dem
    Strahldurchmesser und mit dem Kehrwert des Restwinkels, und 1.5 Grad
    ist ein sehr kleiner Winkel. Ein 3-mm-Strahl braucht so rund 115 mm
    allein fuer die Quelle.

    Die Alternative ist eine Kollimationslinse. Diese Funktion legt sie
    nicht aus, sondern liefert die Zahl, an der die Entscheidung
    zwischen beiden haengt.

    ``anteil_led`` schaetzt, wieviel der LED-Abstrahlung der Stapel
    durchlaesst: das Verhaeltnis der Raumwinkel, unter der Annahme
    einer punktfoermigen Quelle an der ersten Blende. Von dort erscheint
    die zweite Blende unter dem Halbwinkel ``arctan(d / 2L)`` -- halb so
    gross wie der Randstrahlwinkel ``arctan(d / L)``, der von Rand zu
    Rand laeuft. Eine fruehere Fassung setzte den Randstrahlwinkel an;
    der Raumwinkel war damit viermal zu gross, bei 60 Grad LED-Abstrahlung
    1.2e-3 statt 3.0e-4.

    Die Zahl haengt nur von den beiden Winkeln ab und **nicht** vom
    Strahldurchmesser -- das ist kein Fehler, sondern die Grenze dieser
    Naeherung. Sie ist eine Obergrenze: die reale LED hat eine endliche
    Chipflaeche, und die geht ueber die Etendue zusaetzlich verloren.

    :param d_strahl: Gewuenschter Strahldurchmesser, zugleich der
        Durchmesser beider Blenden.
    :param theta_rest: Zulaessige Restaufweitung als **Halb**\ winkel
        **im Medium**, nicht in Luft. Voreinstellung ist die Normvorgabe
        von 1.5 Grad.
    :param l_max: Verfuegbarer Bauraum fuer den Stapel. ``None`` laesst
        die Machbarkeitspruefung aus.
    :param theta_led: Halber Abstrahlwinkel der LED, fuer ``anteil_led``.
        ``None`` laesst die Schaetzung aus.
    :param n_medium: Brechzahl der Probe hinter dem Fenster. ``1.0``
        rechnet den Stapel ohne Fenster, also streng gegen den Winkel in
        Luft.
    :return: :class:`Kollimator`.
    """
    theta_luft = snells_gesetz(theta_rest, n_medium, N_LUFT)
    l_noetig = d_strahl / np.tan(theta_luft.m_as("rad"))
    g = etendue_koaxial(d_strahl / 2.0, d_strahl / 2.0, l_noetig)

    anteil = None
    if theta_led is not None:
        # Winkel, unter dem die zweite Blende von der Mitte der ersten
        # erscheint: halber Blendendurchmesser ueber den Abstand.
        theta_punkt = Q_(np.arctan(np.tan(theta_luft.m_as("rad")) / 2.0), "rad")
        anteil = float(
            (raumwinkel(theta_punkt) / raumwinkel(theta_led))
            .to("dimensionless")
            .magnitude
        )

    machbar = None if l_max is None else bool(l_noetig <= l_max)

    if machbar is False:
        befund = (
            f"Bauraum reicht nicht: ein {d_strahl.to('mm').magnitude:.1f}-mm-Strahl "
            f"mit {theta_rest.to('deg').magnitude:.1f} deg Restaufweitung braucht "
            f"{l_noetig.to('mm').magnitude:.0f} mm Blendenstrecke, verfuegbar sind "
            f"{l_max.to('mm').magnitude:.0f} mm. Auswege: duennerer Strahl "
            f"(L faellt linear mit d) oder eine Kollimationslinse."
        )
    else:
        befund = (
            f"{d_strahl.to('mm').magnitude:.1f}-mm-Strahl mit "
            f"{theta_rest.to('deg').magnitude:.1f} deg Restaufweitung: "
            f"L = {l_noetig.to('mm').magnitude:.0f} mm Blendenstrecke."
        )
    if anteil is not None:
        befund += f" Durchsatz gegen die LED-Abstrahlung hoechstens {anteil:.2e}."

    return Kollimator(
        d_strahl=d_strahl,
        theta_rest=theta_rest.to("deg"),
        theta_luft=theta_luft.to("deg"),
        l_noetig=l_noetig.to(d_strahl.units),
        l_max=l_max,
        G=g.to("mm**2"),
        anteil_led=anteil,
        machbar=machbar,
        befund=befund,
    )


def achswinkel_abweichung(versatz: Quantity, abstand: Quantity) -> Quantity:
    """Winkelabweichung einer seitlich versetzten Quelle von der Sollachse.

    ``dtheta = arctan(versatz / abstand)``

    Gebraucht, weil auf einem Port zwei LEDs sitzen: mindestens eine
    liegt dann neben der optischen Achse, und ihr Strahl trifft das
    Streuvolumen nicht mehr unter 90 Grad. ISO 7027-1 5.3.1.1 c) laesst
    dafuer nur 2.5 Grad zu ("shall").

    Der zulaessige Versatz ist entsprechend klein: bei 30 mm Abstand
    sind es 1.31 mm. Zwei nebeneinander sitzende LEDs kommen auf ein
    Vielfaches davon. Die normrelevante Quelle -- bei dieser Kammer die
    NIR-LED fuer die Truebungsmessung -- gehoert deshalb auf die Achse;
    fuer die Fluoreszenzanregung gibt die Norm keinen Winkel vor.

    :param versatz: Seitlicher Abstand der Quelle von der Sollachse.
    :param abstand: Abstand der Quellenebene vom Streuvolumen.
    :return: Winkelabweichung.
    """
    return Q_(
        float(np.arctan((versatz / abstand).to("dimensionless").magnitude)), "rad"
    ).to("deg")


def versatz_zulaessig(
    abstand: Quantity, dtheta_max: Quantity = NORM_ACHSWINKEL_TOLERANZ
) -> Quantity:
    """Groesster Quellenversatz, der eine Winkelvorgabe noch einhaelt.

    Umkehrung von :func:`achswinkel_abweichung`.

    :param abstand: Abstand der Quellenebene vom Streuvolumen.
    :param dtheta_max: Zulaessige Winkelabweichung, Voreinstellung die
        2.5 Grad aus ISO 7027-1 5.3.1.1 c).
    :return: Groesster zulaessiger seitlicher Versatz.
    """
    return abstand * np.tan(dtheta_max.m_as("rad"))


# =====================================================================
# Quellenseite: Lochblendenstapel und Umlenkspiegel
# =====================================================================


# Radiales Spiel der Zwischenblenden gegenueber dem Nutzbuendel. Deckt
# Fertigung und Justage ab; bei einem Umlenkspiegel in der Mitte eines
# 72-mm-Stapels erlaubt es rund 0.4 Grad Winkelfehler (umlenkspiegel).
SPIEL_ZWISCHENBLENDE = Q_(0.25, "mm")

# Einfallswinkel eines Umlenkspiegels fuer eine 90-Grad-Umlenkung.
EINFALL_UMLENKUNG = Q_(45.0, "deg")

# Halbwinkel der Fase gegen die Achse, wie ihn ein 90-Grad-Senker erzeugt.
FASENWINKEL_SENKER = Q_(45.0, "deg")


class Lochblendenstapel(NamedTuple):
    """Ergebnis von :func:`lochblendenstapel`.

    Alle Lagen und Durchmesser in derselben Reihenfolge: Index 0 ist die
    Austrittsblende am Fenster, der letzte Index die Eintrittsblende vor
    der LED.
    """

    z: Quantity  # Lage jeder Blende, gemessen von der Austrittsblende
    d: Quantity  # Lochdurchmesser jeder Blende
    d_rohr: Quantity  # Innendurchmesser des Rohrs
    t_steg: Quantity  # Laenge des zylindrischen Lochstegs jeder Blende
    L_wirksam: Quantity  # laenge + t_steg, bestimmt Winkel und Etendue
    theta_luft: Quantity  # Randstrahlwinkel (halb) in Luft
    theta_medium: Quantity  # derselbe Winkel in der Probe
    G: Quantity  # Etendue des bestimmenden Blendenpaars
    reserve: np.ndarray  # je Abschnitt Schattenlaenge / Abschnittslaenge
    n_min: int  # kleinste Blendenzahl, die bei gleicher Teilung dicht ist
    theta_steil: Quantity  # je Blende steilster ankommender Strahl; nan an E
    streifen: Quantity  # je Blende beleuchteter Randstreifen t_steg tan(theta_steil)
    ok_winkel: bool  # theta_medium <= theta_rest
    ok_streulicht: bool  # keine beleuchtete Rohrwand im Blick der Austrittsblende
    ok_fase: bool  # Fase oeffnet steiler als jeder ankommende Strahl
    befund: str


def lochblendenstapel(
    laenge: Quantity,
    n_blenden: int,
    d_strahl: Quantity,
    d_rohr: Quantity,
    spiel: Quantity = SPIEL_ZWISCHENBLENDE,
    theta_rest: Quantity = NORM_KONVERGENZ_MAX,
    n_medium: float = N_WASSER,
    t_steg: Quantity | None = None,
    fasenwinkel: Quantity = FASENWINKEL_SENKER,
) -> Lochblendenstapel:
    r"""Lochblendenstapel im Rohr: Lage der Blenden und Streulichtpruefung.

    Die beiden aeusseren Blenden -- Austrittsblende am Fenster,
    Eintrittsblende vor der LED -- haben den Strahldurchmesser und legen
    den Strahl fest, genau wie in :func:`kollimator`. Die Blenden
    dazwischen sind um ``2 * spiel`` weiter. Sie beschneiden das Nutzbuendel
    nicht: jeder durchgelassene Strahl beginnt und endet innerhalb des
    Strahldurchmessers, also bleibt er auch dazwischen darin. Sie halten
    aber das Licht zurueck, das die LED an die Rohrwand wirft.

    **Warum ueberhaupt Zwischenblenden.** Eine durchgehende enge Bohrung
    reflektiert unter streifendem Einfall stark, auch wenn sie schwarz
    ist; das reflektierte Licht verlaesst den Stapel steiler als der
    Randstrahl. Gefordert ist deshalb: **keine Wandstelle, die die LED
    direkt beleuchtet, darf von der Austrittsblende aus sichtbar sein.**

    Geprueft wird das je Abschnitt zwischen zwei benachbarten Blenden.
    Hinter jeder Blende liegt ein Schatten, von der LED-Seite aus gesehen
    ``Delta_k``, von der Austrittsblende aus gesehen ``Delta'_k``::

        Delta_k  = (R - r_k) (L - z_k) / (a + r_k)
        Delta'_k = (R - r_k) z_k       / (a + r_k)

    mit Rohrradius ``R``, Lochradius ``r_k``, Radius ``a`` der beiden
    aeusseren Blenden und ``z`` gemessen von der Austrittsblende. Der
    Abschnitt ist dicht, wenn beide Schatten ihn zusammen ueberdecken::

        reserve_k = (Delta_k + Delta'_(k-1)) / (z_k - z_(k-1))  >= 1

    Die Blenden werden gleichmaessig ueber ``laenge`` verteilt. Dann hat
    jeder Abschnitt dieselbe Reserve ``q (n - 2)`` mit
    ``q = (R - r) / (a + r)``, und die kleinste dichte Blendenzahl ist
    ``n_min = ceil(2 + 1/q)`` -- siehe :func:`blendenzahl_rohr`.

    Gerechnet wird im Laengsschnitt durch die Achse. Windschiefe Strahlen
    erreichen die Wand nach der Dreiecksungleichung nie frueher, die
    Schattengrenzen gelten also auch raeumlich (herleitung_blendenzahl.md,
    Abschnitt 4.4). Nicht erfasst sind Mehrfachreflexionen.

    **Dicke der Blenden.** Jede Blende hat ihre scharfe Kante zur LED;
    ``z`` bezeichnet diese Kante. Zur Fensterseite schliesst sich ein
    zylindrischer Steg der Laenge ``t_steg`` an, danach oeffnet eine Fase
    mit ``fasenwinkel`` gegen die Achse. Das wirkt an drei Stellen:

    * *Winkel und Etendue.* Begrenzend sind die beiden aeussersten Ebenen,
      die Kante von E bei ``laenge`` und das Stegende von X bei
      ``-t_steg``. Dazwischen haelt jeder Strahl den Radius ``a`` ohnehin
      ein (Konvexitaet), also gilt exakt ``L_wirksam = laenge + t_steg``.
      Der Winkel wird kleiner, der Durchsatz sinkt mit ``1/L_wirksam**2``.
    * *Lochwand.* Der Steg ist selbst ein kurzes Rohr: seine Wand liegt am
      Lochrand, wird streifend beleuchtet und liegt im Blick der
      Austrittsblende -- ein Streulichtpfad, den kein Blendenabstand
      schliesst. Beleuchtet wird ein Randstreifen der Breite
      ``t_steg * tan(theta_steil)``, mit dem steilsten Strahl, der von E
      kommend die Blende erreicht::

          tan(theta_steil_k) = (a + r_k) / (laenge - z_k)

      An der Austrittsblende ist das der Randstrahlwinkel selbst. Die
      Streifenbreite ist eine Gueteangabe, kein Ausschlusskriterium;
      an X wiegt sie am schwersten, weil ihr Streulicht ungefiltert in
      die Kammer geht. An E entfaellt sie: was dort streut, muss noch
      durch alle Blenden und verhaelt sich wie weiteres LED-Licht.
    * *Fase.* Sie bleibt dunkel, solange sie steiler oeffnet als jeder
      Strahl, der die Kante passiert (``ok_fase``). Dann sieht die
      Austrittsblende sie zwar, sie wird aber nicht beleuchtet.

    Die Schattenpruefung ``reserve`` rechnet weiter mit duennen Blenden.
    Das ist konservativ: ein Steg verlaengert beide Schatten, und die
    Plattendicke verkuerzt die Wandabschnitte.

    :param laenge: Abstand zwischen Eintritts- und Austrittsblende, in Luft.
    :param n_blenden: Gesamtzahl der Lochblenden **einschliesslich**
        Eintritts- und Austrittsblende, mindestens 2.
    :param d_strahl: Lochdurchmesser der beiden aeusseren Blenden,
        zugleich der Strahldurchmesser.
    :param d_rohr: Innendurchmesser des Rohrs.
    :param spiel: Radiales Spiel der Zwischenblenden gegenueber dem
        Nutzbuendel. Deckt Fertigungs- und Justagefehler ab, siehe
        :func:`umlenkspiegel`.
    :param theta_rest: Zulaessige Restaufweitung als Halbwinkel **im
        Medium**, Voreinstellung ISO 7027-1 5.3.1.1 b).
    :param n_medium: Brechzahl der Probe hinter dem Fenster.
    :param t_steg: Laenge des zylindrischen Lochstegs, gleich fuer alle
        Blenden. Bei einer glatt gebohrten Platte ohne Fase ist das die
        Plattendicke. ``None`` rechnet unendlich duenne Blenden.
    :param fasenwinkel: Halbwinkel der Fase gegen die Achse; ein
        90-Grad-Senker gibt 45 Grad.
    :return: :class:`Lochblendenstapel`.
    :raises ValueError: Bei weniger als zwei Blenden oder wenn das Rohr
        nicht weiter ist als die Zwischenblenden -- dann gibt es keinen
        Schatten.
    """
    if n_blenden < 2:  # noqa: PLR2004 -- Eintritts- und Austrittsblende
        raise ValueError(f"Mindestens zwei Blenden noetig, nicht {n_blenden}")

    L = laenge.m_as("mm")
    a = d_strahl.m_as("mm") / 2.0
    b = a + spiel.m_as("mm")
    R = d_rohr.m_as("mm") / 2.0
    if b >= R:
        raise ValueError(
            f"Rohr ({2 * R:.2f} mm) muss weiter sein als die Zwischenblenden "
            f"({2 * b:.2f} mm), sonst werfen sie keinen Schatten"
        )

    z = np.linspace(0.0, L, n_blenden)
    r = np.full(n_blenden, b)
    r[[0, -1]] = a

    schatten_led = (R - r) * (L - z) / (a + r)
    schatten_fenster = (R - r) * z / (a + r)
    reserve = (schatten_led[1:] + schatten_fenster[:-1]) / np.diff(z)

    n_min = int(blendenzahl_rohr(d_rohr, d_strahl, spiel).n_min)

    t = 0.0 if t_steg is None else t_steg.m_as("mm")
    L_wirksam = L + t
    theta_luft = Q_(np.arctan(2.0 * a / L_wirksam), "rad").to("deg")
    theta_medium = snells_gesetz(theta_luft, N_LUFT, n_medium).to("deg")
    ok_winkel = bool(theta_medium.m_as("deg") <= theta_rest.m_as("deg") + 1e-9)
    ok_streulicht = bool(np.all(reserve >= 1.0))

    # Steilster Strahl, der von E kommend an jeder Blende ankommt; an E
    # selbst nicht definiert, dort strahlt die LED direkt.
    steil = np.full(n_blenden, np.nan)
    steil[:-1] = np.arctan((a + r[:-1]) / (L - z[:-1]))
    streifen = t * np.tan(steil)
    ok_fase = bool(np.nanmax(steil) < fasenwinkel.m_as("rad"))

    teile = [
        f"{n_blenden} Blenden auf {L:.1f} mm, Rohr {2 * R:.1f} mm: "
        f"Restaufweitung {theta_medium.magnitude:.2f} deg im Medium "
        + ("(ok)." if ok_winkel else f"ueber {theta_rest.m_as('deg'):.2f} deg.")
    ]
    if ok_streulicht:
        teile.append(
            f"Streulicht dicht, kleinste Reserve {reserve.min():.2f}."
        )
    else:
        teile.append(
            f"Austrittsblende sieht direkt beleuchtete Rohrwand "
            f"(Reserve {reserve.min():.2f}); bei gleicher Teilung sind "
            f"mindestens {n_min} Blenden noetig."
        )
    if t > 0.0:
        k = int(np.nanargmax(streifen))
        teile.append(
            f"Lochsteg {t:.2f} mm: wirksame Laenge {L_wirksam:.1f} mm, "
            f"Randstreifen bis {streifen[k]:.3f} mm an der Blende bei "
            f"{z[k]:.1f} mm, an der Austrittsblende {streifen[0]:.3f} mm."
        )
    if not ok_fase:
        teile.append(
            f"Fase ({fasenwinkel.m_as('deg'):.0f} deg) oeffnet flacher als der "
            f"steilste Strahl ({np.degrees(np.nanmax(steil)):.1f} deg) und wird "
            f"beleuchtet."
        )

    return Lochblendenstapel(
        z=Q_(z, "mm"),
        d=Q_(2.0 * r, "mm"),
        d_rohr=d_rohr.to("mm"),
        t_steg=Q_(t, "mm"),
        L_wirksam=Q_(L_wirksam, "mm"),
        theta_luft=theta_luft,
        theta_medium=theta_medium,
        G=etendue_koaxial(Q_(a, "mm"), Q_(a, "mm"), Q_(L_wirksam, "mm")).to(
            "mm**2"
        ),
        reserve=reserve,
        n_min=n_min,
        theta_steil=Q_(steil, "rad").to("deg"),
        streifen=Q_(streifen, "mm"),
        ok_winkel=ok_winkel,
        ok_streulicht=ok_streulicht,
        ok_fase=ok_fase,
        befund=" ".join(teile),
    )


class RohrBlendenzahl(NamedTuple):
    """Ergebnis von :func:`blendenzahl_rohr`, elementweise zu ``d_rohr``."""

    d_rohr: Quantity  # Rohr-Innendurchmesser
    q: np.ndarray  # Schattenmass (R - r) / (a + r); <= 0 heisst kein Schatten
    n_min: np.ndarray  # kleinste dichte Blendenzahl; nan, wo kein Schatten faellt
    reserve: np.ndarray | None  # Reserve q (n - 2) fuer n_blenden, falls gegeben


def blendenzahl_rohr(
    d_rohr: Quantity,
    d_strahl: Quantity,
    spiel: Quantity = SPIEL_ZWISCHENBLENDE,
    n_blenden: int | None = None,
) -> RohrBlendenzahl:
    r"""Kleinste Blendenzahl eines Lochblendenstapels in Abhaengigkeit vom Rohr.

    Der Zusammenhang hinter :func:`lochblendenstapel`, vektorisiert ueber
    den Rohr-Innendurchmesser. Hinter jeder Zwischenblende liegt ein
    Schatten auf der Rohrwand, der mit der Stufe zwischen Lochrand und
    Wand waechst. Bei gleichmaessiger Teilung hat jeder Abschnitt die
    Reserve ``q (n - 2)`` mit dem Schattenmass::

        q = (R - r) / (a + r)

    ``R`` Rohrradius, ``r = a + spiel`` Radius der Zwischenblenden, ``a``
    Radius der beiden aeusseren Blenden. Dicht ist der Stapel ab::

        n_min = ceil(2 + 1/q)

    Blenden, beide aeusseren eingerechnet. **Die Stapellaenge kuerzt sich
    heraus:** Schatten und Abschnitte wachsen beide linear mit ihr. Sie
    bestimmt die Restaufweitung, nicht die Blendenzahl.

    Zwei Grenzfaelle: Ist das Rohr nicht weiter als die Zwischenblenden
    (``q <= 0``), faellt kein Schatten -- das ist die durchgehende
    Bohrung, und keine Blendenzahl hilft; ``n_min`` ist dort ``nan``. Ab
    ``q >= 1`` genuegt eine einzige Zwischenblende, ``n_min = 3``.

    :param d_rohr: Rohr-Innendurchmesser, Skalar oder Array.
    :param d_strahl: Lochdurchmesser der beiden aeusseren Blenden.
    :param spiel: Radiales Spiel der Zwischenblenden.
    :param n_blenden: Wenn gesetzt, wird zusaetzlich die Reserve fuer diese
        Blendenzahl berechnet (``>= 1`` heisst dicht).
    :return: :class:`RohrBlendenzahl`.
    """
    a = d_strahl.m_as("mm") / 2.0
    r = a + spiel.m_as("mm")
    R = np.asarray(d_rohr.m_as("mm"), dtype=float) / 2.0

    q = (R - r) / (a + r)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Die kleine Abzugsgroesse faengt Rundung ab, wenn 1/q ganzzahlig ist.
        n_min = np.where(q > 0.0, np.ceil(2.0 + 1.0 / q - 1e-9), np.nan)
    reserve = None if n_blenden is None else q * (n_blenden - 2)

    return RohrBlendenzahl(
        d_rohr=d_rohr.to("mm"), q=q, n_min=n_min, reserve=reserve
    )


class Umlenkspiegel(NamedTuple):
    """Ergebnis von :func:`umlenkspiegel`."""

    z_spiegel: Quantity  # Lage auf dem abgewickelten Weg, von der Austrittsblende
    kipp_max: Quantity  # zulaessige Winkelabweichung des Spiegels
    kipp_blenden: Quantity  # Grenze aus dem Spiel an den Zwischenblenden
    kipp_norm: Quantity  # Grenze aus dem Achswinkel, ISO 7027-1 5.3.1.1 c)
    strahlkipp_je_kipp: float  # Kippung des Strahls je Winkel Spiegelfehler
    theta_streu_medium: Quantity  # steilster Streulichtwinkel vom Spiegel, im Medium
    rand: Quantity | None  # freier Rand fuer die Auflage, bei gegebener Kante
    ok_groesse: bool | None  # Buendel passt auf den Spiegel; None ohne Kante
    befund: str


def umlenkspiegel(
    stapel: Lochblendenstapel,
    z_spiegel: Quantity,
    kante: Quantity | None = None,
    einfall: Quantity = EINFALL_UMLENKUNG,
    n_medium: float = N_WASSER,
) -> Umlenkspiegel:
    r"""Ebener Umlenkspiegel zwischen den Lochblenden eines Stapels.

    Ein ebener Spiegel zwischen Eintritts- und Austrittsblende aendert die
    Strahlgeometrie nicht, solange er exakt sitzt: ``laenge`` zaehlt dann
    entlang des geknickten Wegs. Hinter die Austrittsblende gehoert er
    nicht -- sein Streulicht ginge dort ungefiltert in die Kammer.

    **Winkeltoleranz.** Kippt der Spiegel um ``delta``, dreht sich der
    abgewickelte LED-seitige Zweig um ``2 delta`` um den Spiegelpunkt.
    Das Nutzbuendel verlaeuft dann schraeg zu den Zwischenblenden und
    versetzt sich an einer Blende bei ``z`` um::

        z < z_s:  2 delta (L - z_s) z       / L
        z > z_s:  2 delta  z_s     (L - z)  / L

    Der Versatz darf das Spiel der Blende nicht ueberschreiten. Der
    austretende Strahl kippt dabei um ``2 delta (L - z_s) / L``; das
    begrenzt ``delta`` zusaetzlich ueber die 2.5 Grad Achswinkeltoleranz.
    Diese Grenze schoepft die Toleranz allein fuer den Spiegel aus --
    Versatz der LED und Einbaulage teilen sie sich in Wirklichkeit.

    **Streulicht vom Spiegel.** Staub und Kratzer streuen in alle
    Richtungen; durch die Austrittsblende kommt davon nur, was die
    Blenden zwischen Spiegel und Fenster passiert. Der steilste solche
    Strahl ist ``theta_streu_medium``. Er liegt ueber der Restaufweitung,
    ist aber nur Streulicht: je naeher der Spiegel an der LED sitzt,
    desto flacher. Naeher am Fenster verkuerzt dafuer den Ueberstand.

    **Groesse.** Unter dem Einfallswinkel belegt ein Buendel vom
    groessten Lochdurchmesser ``d`` auf dem Spiegel eine Ellipse
    ``d / cos(einfall)`` mal ``d``. ``rand`` ist der freie Streifen, der
    bei quadratischem Spiegel fuer die Auflage bleibt.

    :param stapel: Der Lochblendenstapel aus :func:`lochblendenstapel`.
    :param z_spiegel: Lage des Spiegels auf dem abgewickelten Weg,
        gemessen von der Austrittsblende. Muss zwischen zwei Blenden
        liegen.
    :param kante: Kantenlaenge eines quadratischen Spiegels. ``None``
        laesst die Groessenpruefung aus.
    :param einfall: Einfallswinkel auf den Spiegel, 45 Grad fuer eine
        90-Grad-Umlenkung.
    :param n_medium: Brechzahl der Probe hinter dem Fenster.
    :return: :class:`Umlenkspiegel`.
    :raises ValueError: Wenn der Spiegel nicht zwischen den aeusseren
        Blenden oder auf einer Blende liegt.
    """
    z = stapel.z.m_as("mm")
    r = stapel.d.m_as("mm") / 2.0
    L = z[-1]
    a = r[0]
    R = stapel.d_rohr.m_as("mm") / 2.0
    zs = z_spiegel.m_as("mm")

    if not 0.0 < zs < L:
        raise ValueError(
            f"Spiegel bei {zs:.1f} mm liegt nicht zwischen den aeusseren "
            f"Blenden (0 bis {L:.1f} mm)"
        )
    if np.any(np.isclose(z, zs)):
        raise ValueError(f"Spiegel bei {zs:.1f} mm faellt auf eine Blende")

    # Versatz des Nutzbuendels an den Zwischenblenden je Radiant Spiegelkippung.
    zi, ri = z[1:-1], r[1:-1]
    faktor = np.where(zi < zs, 2.0 * (L - zs) * zi / L, 2.0 * zs * (L - zi) / L)
    if zi.size:
        kipp_blenden = Q_(float(np.min((ri - a) / faktor)), "rad").to("deg")
    else:
        kipp_blenden = Q_(np.inf, "deg")

    strahlkipp = 2.0 * (L - zs) / L
    kipp_norm = (NORM_ACHSWINKEL_TOLERANZ / strahlkipp).to("deg")
    kipp_max = min(kipp_blenden, kipp_norm)

    # Steilster Streustrahl vom Spiegel durch alle Blenden bis zum Fenster.
    vorher = z[1:-1] < zs
    steigung = min(
        [(R + a) / zs, *((r[1:-1][vorher] + a) / z[1:-1][vorher])]
    )
    theta_streu = snells_gesetz(
        Q_(np.arctan(steigung), "rad"), N_LUFT, n_medium
    ).to("deg")

    rand = ok_groesse = None
    if kante is not None:
        d_frei = 2.0 * r.max()
        lang = d_frei / np.cos(einfall.m_as("rad"))
        rand = Q_((kante.m_as("mm") - max(lang, d_frei)) / 2.0, "mm")
        ok_groesse = bool(rand.magnitude > 0.0)

    befund = (
        f"Spiegel bei {zs:.1f} mm: Winkelfehler hoechstens "
        f"{kipp_max.magnitude:.2f} deg "
        f"({'Blendenspiel' if kipp_blenden <= kipp_norm else 'Achswinkel'} "
        f"bindet). Streulicht vom Spiegel tritt bis {theta_streu.magnitude:.1f} deg "
        f"im Medium aus."
    )
    if ok_groesse is not None:
        befund += (
            f" {kante.m_as('mm'):.1f}-mm-Spiegel: {rand.magnitude:.2f} mm Rand "
            f"fuer die Auflage."
            if ok_groesse
            else f" {kante.m_as('mm'):.1f}-mm-Spiegel ist zu klein fuer das Buendel."
        )

    return Umlenkspiegel(
        z_spiegel=Q_(zs, "mm"),
        kipp_max=kipp_max,
        kipp_blenden=kipp_blenden,
        kipp_norm=kipp_norm,
        strahlkipp_je_kipp=strahlkipp,
        theta_streu_medium=theta_streu,
        rand=rand,
        ok_groesse=ok_groesse,
        befund=befund,
    )


# =====================================================================
# Grenzflaechen
# =====================================================================


def fresnel_R(n1, n2):
    """Reflexionsgrad bei senkrechtem Einfall.

    ``R = ((n1 - n2) / (n1 + n2))**2``

    Das Quadrat steht ueber dem ganzen Bruch. Eine fruehere Fassung
    quadrierte nur den Nenner und lieferte fuer Luft -> Glas -0.0819,
    also einen negativen Reflexionsgrad -- ein Wert, den die Rechnung
    stillschweigend weitergereicht haette.

    :param n1: Brechzahl des Eintrittsmediums.
    :param n2: Brechzahl des Austrittsmediums.
    :return: Reflexionsgrad, dimensionslos.
    """
    return ((n1 - n2) / (n1 + n2)) ** 2


def fenster_transmission(n_luft=N_LUFT, n_glas=N_GLAS, n_wasser=N_WASSER):
    """Transmissionsgrad eines Fensters Luft -> Glas -> Wasser.

    Produkt der beiden Grenzflaechenverluste bei senkrechtem Einfall.
    Absorption im Glas vernachlaessigt -- im VIS/NIR bei wenigen
    Millimetern Dicke zulaessig, im Bericht aber als Annahme zu
    kennzeichnen.

    :param n_luft: Brechzahl der Luft vor dem Fenster.
    :param n_glas: Brechzahl des Fenstermaterials.
    :param n_wasser: Brechzahl der Probe hinter dem Fenster.
    :return: Transmissionsgrad, dimensionslos.
    """
    return (1 - fresnel_R(n_luft, n_glas)) * (1 - fresnel_R(n_glas, n_wasser))


