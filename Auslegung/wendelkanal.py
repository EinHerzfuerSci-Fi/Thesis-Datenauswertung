"""Auslegungsrechnung fuer den Wendelkanal des Wasserzulaufs.

Das Modell verbindet drei Anforderungen, die ueber dieselbe Geometrie
gekoppelt sind:

1. **Optik** -- der gewendelte Kanal wirkt als Labyrinth und daempft
   Fremdlicht (:func:`geometrie_zu_daempfung`).
2. **Hydraulik** -- derselbe Kanal muss den Volumenstrom durchlassen,
   der die geforderte Austauschzeit haelt (:func:`druck_zu_durchfluss`).
3. **Bauraum** -- Windungszahl und Steigung bestimmen die Bauhoehe.

Laenger gewendelt heisst besser gedaempft und zugleich mehr
Stroemungswiderstand; :func:`auslegungsfeld` rechnet diesen Zielkonflikt
ueber Kanaldurchmesser und Wendelradius auf.

Alle Groessen sind pint-Quantities. Die Registry kommt aus
:mod:`einheiten` und wird von allen Auslegungsmodulen geteilt --
Quantities aus einer zweiten Registry lassen sich nicht mischen. ``ureg``
und ``Q_`` werden von hier weiter reexportiert, bestehende Importe
bleiben also gueltig.

Die Modellgrenzen stehen bei den jeweiligen Funktionen und werden zur
Laufzeit als Masken gefuehrt (``ok_laminar``, ``ok_kruemmung``,
``ok_naeherung``), nicht stillschweigend ueberschritten.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from pint import Quantity
from uncertainties import unumpy

from einheiten import Q_, ureg

__all__ = [
    "Q_",
    "RE_KRIT_GERADE",
    "Auslegungsfeld",
    "Blasenrisiko",
    "Daempfung",
    "Durchfluss",
    "Quantity",
    "WendelKennwerte",
    "auslegungsfeld",
    "blasen_risiko",
    "daempfung_zu_windungszahl",
    "druck_zu_durchfluss",
    "g_erde",
    "geometrie_zu_daempfung",
    "geometrie_zu_kennwerten",
    "kruemmungsfaktor",
    "maskiert",
    "mu_wasser_5c",
    "mu_wasser_20c",
    "niveau_toleranz",
    "punkt_zulaessig",
    "re_krit_wendel",
    "rho_wasser",
    "sigma_wasser",
    "soll_volumenstrom",
    "stroemung_zu_druckdifferenz",
    "stroemungswiderstand",
    "ureg",
    "zellvolumen",
]

# --------------------------------------------------------------------
# Hilfsfunktionen: rechnen wahlweise mit Floats, Arrays oder ufloats
# --------------------------------------------------------------------


def _ist_unsicher(x) -> bool:
    """True, wenn ``x`` Unsicherheiten traegt (ufloat oder Objekt-Array).

    Ersetzt ein frueheres ``try/except`` um ``np.log``: dort griff der
    Fallback nur zufaellig, weil numpy auf Objekt-Arrays elementweise
    ``.log()`` sucht und ufloat diese Methode nicht besitzt. Ein
    AttributeError als Typweiche ist zu fragil, um darauf eine
    Auslegungsrechnung zu stuetzen.
    """
    kern = x.magnitude if hasattr(x, "magnitude") else x
    return getattr(np.asarray(kern), "dtype", None) == np.dtype(object)


def _arctan(x):
    """Arkustangens fuer Floats, numpy-Arrays und ufloat-Groessen."""
    return unumpy.arctan(x) if _ist_unsicher(x) else np.arctan(x)


def _log(x):
    """Natuerlicher Logarithmus fuer Floats, Arrays und ufloat-Groessen."""
    return unumpy.log(x) if _ist_unsicher(x) else np.log(x)


def _sqrt(x):
    """Quadratwurzel fuer Floats, Arrays und ufloat-Groessen."""
    return unumpy.sqrt(x) if _ist_unsicher(x) else np.sqrt(x)


def _nominal(x) -> np.ndarray:
    """Nominalwerte als float-Array, unabhaengig vom Eingangstyp."""
    return np.asarray(unumpy.nominal_values(x), dtype=float)


# --------------------------------------------------------------------
# Stoffwerte und Modellgrenzen
# --------------------------------------------------------------------
# Einzige Quelle im Projekt -- diese Werte nicht erneut als Zahl in
# Aufrufe schreiben, sondern die Namen verwenden.

rho_wasser = Q_(998.2, "kg/m**3")
"""Dichte des Wassers bei 20 Grad Celsius."""

mu_wasser_5c = Q_(1.518, "mPa*s")
"""Dynamische Viskositaet bei 5 Grad Celsius. Ungunstiger Auslegungsfall:
ueber 0 bis 45 Grad Celsius aendert sie sich um mehr als Faktor 3 und
bestimmt den Durchfluss linear."""

mu_wasser_20c = Q_(1.002, "mPa*s")
"""Dynamische Viskositaet bei 20 Grad Celsius. Nennfall."""

sigma_wasser = Q_(72.8, "mN/m")
"""Oberflaechenspannung Wasser gegen Luft bei 20 Grad Celsius. Geht in
den Kapillardruck eingeschlossener Blasen ein, siehe
:func:`blasen_risiko`."""

g_erde = Q_(9.81, "m/s**2")
"""Fallbeschleunigung, fuer die hydrostatische Abschaetzung."""

RE_KRIT_GERADE = 2300.0
"""Trennwert laminar/turbulent im *geraden* Rohr. Fuer den Wendelkanal
ist er zu klein, siehe :func:`re_krit_wendel`."""


def re_krit_wendel(d_kanal: Quantity, r_kruemmung: Quantity) -> float | np.ndarray:
    """Kritische Reynoldszahl im gewendelten Kanal.

    Die Kruemmung stabilisiert die Stroemung: der Dean-Sekundaerwirbel
    daempft Stoerungen, der Umschlag verschiebt sich deutlich ueber die
    2300 des geraden Rohres. Nach Srinivasan u.a.::

        Re_krit = 2100 * (1 + 12 * sqrt(d / D)),    D = 2 * R_kruemmung

    Bei d = 6 mm und R = 15 mm sind das rund 1.3e4 statt 2300. Mit dem
    geraden Wert verwirft die Gueltigkeitsmaske Auslegungspunkte, die
    tatsaechlich laminar bleiben.

    :param d_kanal: Kanaldurchmesser.
    :param r_kruemmung: Kruemmungsradius der Helix (nicht der
        Wendelradius R -- siehe :func:`geometrie_zu_kennwerten`).
    :return: Kritische Reynoldszahl, dimensionslos.
    """
    verhaeltnis = (d_kanal / (2.0 * r_kruemmung)).to("dimensionless").magnitude
    return 2100.0 * (1.0 + 12.0 * _sqrt(verhaeltnis))


# --------------------------------------------------------------------
# Ergebnistypen
# --------------------------------------------------------------------


class WendelKennwerte(NamedTuple):
    """Ergebnis von :func:`geometrie_zu_kennwerten`."""

    l_windung: Quantity  # Kanallaenge pro voller Windung
    l_kanal: Quantity  # Gesamte Kanallaenge
    a_kanal: Quantity  # Stroemungsquerschnitt
    l_reflexion: Quantity  # Mittlerer Abstand erzwungener Wandreflexionen
    h_wendel: Quantity  # Axiale Bauhoehe
    r_kruemmung: Quantity  # Kruemmungsradius der Helix, >= r_wendel
    verhaeltnis_r_d: object  # R/d, dimensionslos
    steigungswinkel: Quantity  # Helixwinkel gegen die Umfangsrichtung
    ok_kruemmung: np.ndarray  # R/d >= r_d_min
    ok_naeherung: np.ndarray  # Gueltigkeitsbereich von l_reflexion
    gueltig: np.ndarray  # Konjunktion beider Pruefungen


class Durchfluss(NamedTuple):
    """Ergebnis von :func:`druck_zu_durchfluss`."""

    v_kanal: Quantity  # Mittlere Stroemungsgeschwindigkeit im Kanal
    v_punkt: Quantity  # Volumenstrom
    reynolds: object  # Reynoldszahl, dimensionslos
    dean: object  # Dean-Zahl, dimensionslos
    k_kruemmung: object  # Tatsaechlich verwendeter Kruemmungszuschlag
    re_krit: object  # Verwendete kritische Reynoldszahl
    tau: Quantity  # Nominelle Spuelzeit V_Zelle / V_punkt
    tau_95: Quantity  # Zeit bis 95 Prozent Austausch bei Rueckvermischung
    ok_laminar: np.ndarray  # Re < re_krit -- ausserhalb ist das Modell ungueltig
    v_zelle: Quantity  # Tatsaechlich verwendetes Spuelvolumen


class Daempfung(NamedTuple):
    """Ergebnis von :func:`geometrie_zu_daempfung`."""

    n_reflexionen: object  # Zahl erzwungener Wandreflexionen
    transmission: object  # Verbleibender Anteil des Fremdlichts


class Blasenrisiko(NamedTuple):
    """Ergebnis von :func:`blasen_risiko`."""

    p_kapillar: Quantity  # Obergrenze des Sperrdrucks einer Blase
    p_hydrostatisch: Quantity  # rho * g * h ueber die Bauhoehe
    reserve: object  # delta_p / p_kapillar, > 1 waere unkritisch
    kritisch: np.ndarray  # True, wenn der Antriebsdruck nicht reicht


class Auslegungsfeld(NamedTuple):
    """Ergebnis von :func:`auslegungsfeld`. Alle Felder haben Gitterform.

    ``reynolds``, ``dean`` und ``k_kruemmung`` gelten im Betriebspunkt an
    der Grenze (``v_grenz``), nicht bei der Referenzanstroemung -- das
    ist der Zustand, ueber den die Auslegung entscheidet.
    """

    d_gitter: Quantity  # Kanaldurchmesser
    r_gitter: Quantity  # Wendelradius
    p_gitter: Quantity  # Steigung, aus R abgeleitet
    n_windungen: np.ndarray  # Benoetigte Windungszahl
    h_wendel: Quantity  # Axiale Bauhoehe
    tau_ref: Quantity  # Austauschzeit bei Referenzanstroemung
    v_grenz: Quantity  # Kleinste Anstroemung, die tau_max noch haelt
    reynolds: object  # Reynoldszahl bei v_grenz
    dean: object  # Dean-Zahl bei v_grenz
    k_kruemmung: object  # Kruemmungszuschlag bei v_grenz
    gueltig: np.ndarray  # Gesamtmaske aller Pruefungen
    v_zelle: Quantity  # Spuelvolumen je Gitterpunkt


# --------------------------------------------------------------------
# Anforderungen
# --------------------------------------------------------------------


def soll_volumenstrom(kammer_volumen: Quantity, austauschzeit: Quantity) -> Quantity:
    """Volumenstrom, der die geforderte Austauschzeit in der Kammer haelt."""
    return kammer_volumen / austauschzeit


# --------------------------------------------------------------------
# Funktion 1: Geometrie
# --------------------------------------------------------------------


def geometrie_zu_kennwerten(
    r_wendel: Quantity,
    d_kanal: Quantity,
    s_wendel,
    n_wendel,
    r_d_min: float = 2.0,
    p_grenze=0.3,
) -> WendelKennwerte:
    """Geometrische Kennwerte des Wendelkanals.

    :param r_wendel: Wendelradius, Abstand der Kanalmittellinie zur
        Achse, um die sich der Kanal windet.
    :param d_kanal: Durchmesser des Stroemungsquerschnittes des Kanals.
    :param s_wendel: Axialer Hoehengewinn des Kanals pro 360-Grad-Windung.
    :param n_wendel: Anzahl der Windungen des Kanals.
    :param r_d_min: Untergrenze fuer R/d. Unterhalb steigt der
        Kruemmungswiderstand deutlich an. Voreinstellung 2.0.
    :param p_grenze: Zulaessiges Verhaeltnis P/(2*pi*R) fuer die
        Gueltigkeit der Naeherung von ``l_reflexion``. Voreinstellung 0.3.
    :return: :class:`WendelKennwerte`.

    .. note::
       Der stroemungs- und optisch wirksame Radius ist nicht der
       Wendelradius R, sondern der Kruemmungsradius der Helix::

           R_k = R * (1 + (P / (2*pi*R))**2)

       Bei der Voreinstellung ``p_faktor = 0.15`` sind das rund
       2 Prozent Unterschied -- genau diesen Fehler haelt die Pruefung
       ``ok_naeherung`` klein. Fuer Dean-Zahl und Reflexionsabstand wird
       trotzdem R_k verwendet, damit die Rechnung auch bei steilen
       Wendeln nicht stillschweigend falsch wird.
    """
    l_windung = ((2.0 * np.pi * r_wendel) ** 2 + s_wendel**2) ** 0.5
    l_kanal = n_wendel * l_windung
    a_kanal = np.pi * d_kanal**2 / 4.0
    h_wendel = n_wendel * s_wendel

    verhaeltnis_r_d = (r_wendel / d_kanal).to("dimensionless").magnitude
    steigung_rel = (s_wendel / (2.0 * np.pi * r_wendel)).to("dimensionless").magnitude
    steigungswinkel = _arctan(steigung_rel) * ureg.rad

    # Kruemmungsradius der Helix. Fuer eine Kreisbahn (P = 0) faellt er
    # auf R zurueck.
    r_kruemmung = r_wendel * (1.0 + steigung_rel**2)

    # Sagitta-Abschaetzung: ein achsparalleler Strahl weicht nach der
    # Laenge L um L**2 / (8 * R_k) von der gekruemmten Achse ab; eine
    # volle Kanalweite d ergibt L_b = sqrt(8 * d * R_k).
    l_reflexion = (8.0 * d_kanal * r_kruemmung) ** 0.5

    ok_kruemmung = _nominal(verhaeltnis_r_d) >= r_d_min
    ok_naeherung = _nominal(steigung_rel) <= p_grenze
    gueltig = ok_kruemmung & ok_naeherung

    return WendelKennwerte(
        l_windung=l_windung,
        l_kanal=l_kanal,
        a_kanal=a_kanal,
        l_reflexion=l_reflexion,
        h_wendel=h_wendel,
        r_kruemmung=r_kruemmung,
        verhaeltnis_r_d=verhaeltnis_r_d,
        steigungswinkel=steigungswinkel,
        ok_kruemmung=ok_kruemmung,
        ok_naeherung=ok_naeherung,
        gueltig=gueltig,
    )


# --------------------------------------------------------------------
# Funktion 2: Treibende Druckdifferenz
# --------------------------------------------------------------------


def stroemung_zu_druckdifferenz(
    v_strom: Quantity,
    c_einlauf: float = 0.7,
    c_auslauf: float = 0.0,
    rho_fluid: Quantity | None = None,
) -> Quantity:
    """Treibende Druckdifferenz aus der Anstroemung.

    ``delta_p = (c_ein - c_aus) * 0.5 * rho * v_inf**2``

    Diese Funktion ist die *einzige* Stelle, an der die Druckdifferenz
    gebildet wird -- sie wird von :func:`auslegungsfeld` aufgerufen und
    darf nicht als Formel kopiert werden.

    :param v_strom: Anstroemgeschwindigkeit am Einsatzort.
    :param c_einlauf: Staudruckbeiwert am Einlauf. Am idealen Staupunkt
        1.0, real durch Schraeganstroemung und Ansaugsieb eher 0.6 bis
        0.9. Voreinstellung 0.7 als Auslegungsannahme.
    :param c_auslauf: Druckbeiwert am Auslauf. Vorzeichenkonvention:
        ein *Sog* ist negativ und vergroessert wegen ``(c_ein - c_aus)``
        die Differenz. Beispiel: ``c_aus = -0.3`` bei ``c_ein = 0.7``
        ergibt den Faktor 1.0, also den vollen Staudruck.
        Voreinstellung 0.0 -- ohne Sog gerechnet, damit der reale Sog
        Reserve statt Voraussetzung ist.
    :param rho_fluid: Dichte. Voreinstellung ``rho_wasser``.
    :return: Druckdifferenz.
    """
    if rho_fluid is None:
        rho_fluid = rho_wasser
    return ((c_einlauf - c_auslauf) * 0.5 * rho_fluid * v_strom**2).to("Pa")


# --------------------------------------------------------------------
# Funktion 3: Durchfluss
# --------------------------------------------------------------------


def kruemmungsfaktor(dean) -> float | np.ndarray:
    """Widerstandszuschlag der Kanalkruemmung nach White.

    Im gekruemmten Kanal erzeugt die Zentrifugalwirkung einen
    Sekundaerwirbel, der den Druckverlust erhoeht. Massgeblich ist
    dafuer *nicht* R/d, sondern die Dean-Zahl::

        De = Re * sqrt(d / D),        D = 2 * R_kruemmung

        f_gekruemmt / f_gerade = 1 / (1 - [1 - (11.6/De)**0.45]**2.22)

    Unterhalb von De = 11.6 ist der Sekundaerwirbel zu schwach, der
    Zuschlag wird zu 1.0 gesetzt.

    .. note::
       Ein Festwert -- frueher 1.8 -- gilt jeweils nur fuer eine
       Dean-Zahl. Am Auslegungspunkt liegt der tatsaechliche Zuschlag
       zwischen etwa 1.1 und 1.5, und genau dieser Faktor entscheidet
       in der Sensitivitaetstabelle ueber ja/nein.

    :param dean: Dean-Zahl, dimensionslos. Skalar oder Array.
    :return: Zuschlagsfaktor >= 1.0, gleiche Form wie ``dean``.
    """
    de = np.asarray(_nominal(dean), dtype=float)
    aktiv = de > 11.6
    # Der Platzhalter 0.5 verhindert nur die Division durch null; die
    # betroffenen Stellen werden von np.where ohnehin verworfen.
    verhaeltnis = np.divide(11.6, de, out=np.full_like(de, 0.5), where=aktiv)
    klammer = 1.0 - (1.0 - verhaeltnis**0.45) ** 2.22
    faktor = np.where(aktiv, 1.0 / np.clip(klammer, 1e-6, None), 1.0)
    return float(faktor) if faktor.ndim == 0 else faktor


def stroemungswiderstand(
    l_segment: Quantity, d_segment: Quantity, mu_fluid: Quantity
) -> Quantity:
    """Hydraulischer Widerstand eines geraden Rohrabschnitts.

    ``R = 128 * mu * L / (pi * d**4)``, sodass ``delta_p = R * V_punkt``.

    In Reihe geschaltete Abschnitte werden addiert. Das ist der Grund,
    warum Sieb, Konen und zweite Wendel nicht als aequivalente
    Zusatzlaenge am Kanaldurchmesser gefuehrt werden: der Widerstand
    geht mit d**-4, und die Zusatzbauteile haben andere Durchmesser als
    der Wendelkanal.
    """
    return (128.0 * mu_fluid * l_segment / (np.pi * d_segment**4)).to("Pa*s/m**3")


def zellvolumen(
    v_kammer: Quantity,
    a_kanal: Quantity,
    l_kanal: Quantity,
    zusatz_segmente: list[tuple[Quantity, Quantity]] | None = None,
    l_zusatz: Quantity | None = None,
) -> Quantity:
    """Gesamtes zu spuelendes Volumen aus seinen Anteilen.

    ``V_Zelle = V_Kammer + A_Kanal * L_Kanal + Summe(pi*d**2/4 * L)``

    Gegenstueck zu :func:`stroemungswiderstand`: dieselben Abschnitte,
    die dort Widerstand beitragen, muessen hier Volumen beitragen. Der
    Kanalanteil waechst linear mit der Windungszahl -- ein fester
    Zahlenwert fuer ``v_zelle`` macht die Spuelzeit ueber n
    systematisch zu optimistisch.

    :param v_kammer: Messvolumen der Messkammer allein. *Ohne* Wendel
        und ohne die Bauteile aus ``zusatz_segmente``, die werden hier
        addiert.
    :param a_kanal: Stroemungsquerschnitt des Wendelkanals, Funktion 1.
    :param l_kanal: Kanallaenge der Wendel, Funktion 1. Enthaelt die
        Windungszahl.
    :param zusatz_segmente: Dieselbe ``(Laenge, Durchmesser)``-Liste wie
        bei :func:`druck_zu_durchfluss`.
    :param l_zusatz: Aequivalente Zusatzlaenge am Kanaldurchmesser.
    :return: Volumen, in Millilitern.

    .. note::
       Das Ansaugsieb wird hier als glattes Rohr seines Nenn-
       durchmessers gezaehlt. Sein Sperrvolumen ist kleiner, sein
       Widerstand groesser als der eines glatten Rohrs -- beide Fehler
       gehen in Richtung optimistisch und verschwinden erst mit den
       CAD-Werten.
    """
    volumen = v_kammer + a_kanal * l_kanal
    if l_zusatz is not None:
        volumen = volumen + a_kanal * l_zusatz
    for l_segment, d_segment in zusatz_segmente or []:
        volumen = volumen + np.pi * d_segment**2 / 4.0 * l_segment
    return volumen.to("mL")


def druck_zu_durchfluss(
    delta_p: Quantity,
    d_kanal: Quantity,
    l_kanal: Quantity,
    a_kanal: Quantity,
    mu_fluid: Quantity,
    rho_fluid: Quantity,
    v_zelle: Quantity | None = None,
    v_kammer: Quantity | None = None,
    r_kruemmung: Quantity | None = None,
    k_kruemmung: float | None = None,
    l_zusatz: Quantity | None = None,
    zusatz_segmente: list[tuple[Quantity, Quantity]] | None = None,
    n_iter: int = 12,
) -> Durchfluss:
    """Berechnet den Durchfluss durch den Wendelkanal.

    Laminare Rohrstroemung nach Hagen-Poiseuille, erweitert um den
    Kruemmungszuschlag der Wendel::

        V_punkt = delta_p / (k * R_wendel + R_zusatz)

    :param delta_p: Treibende Druckdifferenz aus
        :func:`stroemung_zu_druckdifferenz`.
    :param d_kanal: Hydraulischer Durchmesser des Kanals. Bei nicht
        kreisfoermigem Profil *nicht* den Nenndurchmesser einsetzen --
        der hydraulische Durchmesser ist kleiner und geht mit der
        vierten Potenz ein.
    :param l_kanal: Kanallaenge der Wendel aus Funktion 1.
    :param a_kanal: Stroemungsquerschnitt aus Funktion 1.
    :param mu_fluid: Dynamische Viskositaet. Bewusst ohne Vorgabewert:
        ueber 0 bis 45 Grad Celsius aendert sie sich um mehr als Faktor
        3 und bestimmt den Durchfluss linear. Ungunstiger Fall ist
        kaltes Wasser, siehe ``mu_wasser_5c``.
    :param rho_fluid: Dichte, fuer Reynolds- und Dean-Zahl benoetigt.
    :param v_zelle: Zu spuelendes Volumen als fester Zahlenwert. Nur
        sinnvoll, solange die Windungszahl nicht variiert wird -- sonst
        ``v_kammer`` verwenden. Genau eines von beiden angeben.
    :param v_kammer: Messvolumen der Messkammer allein. Ist es gesetzt,
        wird das Spuelvolumen ueber :func:`zellvolumen` aus Kammer,
        Wendelkanal und ``zusatz_segmente`` gebildet und waechst damit
        korrekt mit der Windungszahl mit.
    :param r_kruemmung: Kruemmungsradius der Helix aus Funktion 1.
        Ist er gesetzt, wird der Kruemmungszuschlag aus der Dean-Zahl
        bestimmt (empfohlen). ``None`` und ``k_kruemmung=None``
        zusammen rechnen das gerade Rohr, k = 1.
    :param k_kruemmung: Fester Zuschlag statt der Dean-Rechnung. Nur
        fuer Vergleichs- und Sensitivitaetsrechnungen -- im Normalfall
        ``None`` lassen.
    :param l_zusatz: Aequivalente Zusatzlaenge *am Kanaldurchmesser*.
        Nur zulaessig, solange die Zusatzbauteile denselben Durchmesser
        haben. Sonst ``zusatz_segmente`` verwenden.
    :param zusatz_segmente: Liste von ``(Laenge, Durchmesser)`` fuer
        Ansaugsieb, Uebergangskonen und die zweite Wendel. Die
        Widerstaende werden mit dem jeweils eigenen Durchmesser
        gebildet und addiert.
    :param n_iter: Obergrenze der Fixpunktiterationen fuer k(De).
    :return: :class:`Durchfluss`.

    .. note::
       Das Modell gilt nur laminar. ``ok_laminar`` vergleicht gegen
       :func:`re_krit_wendel` -- die Kruemmung verschiebt den Umschlag
       weit ueber die 2300 des geraden Rohres. Ohne ``r_kruemmung``
       wird konservativ mit ``RE_KRIT_GERADE`` verglichen.

    .. note::
       ``tau = V_Zelle / V_punkt`` ist eine *nominelle Spuelzeit* --
       ein einmal ausgetauschtes Volumen. Bei Rueckvermischung ist der
       Austausch danach erst zu 63 Prozent vollzogen; ``tau_95 = 3*tau``
       gibt die Zeit bis 95 Prozent an. Welche der beiden Groessen
       gegen die Anforderung zu pruefen ist, haengt daran, wie
       ``tau_max`` im Lastenheft definiert wurde.
    """
    if (v_zelle is None) == (v_kammer is None):
        raise ValueError(
            "Genau eines von v_zelle und v_kammer angeben: v_zelle als "
            "fester Wert, v_kammer fuer die Zerlegung ueber zellvolumen()."
        )
    if v_kammer is not None:
        v_zelle = zellvolumen(
            v_kammer, a_kanal, l_kanal, zusatz_segmente=zusatz_segmente, l_zusatz=l_zusatz
        )

    # Widerstand der Wendel bei k = 1, plus die Zusatzbauteile.
    r_wendel_roh = stroemungswiderstand(l_kanal, d_kanal, mu_fluid)
    r_zusatz = 0.0 * r_wendel_roh
    if l_zusatz is not None:
        r_zusatz = r_zusatz + stroemungswiderstand(l_zusatz, d_kanal, mu_fluid)
    for l_segment, d_segment in zusatz_segmente or []:
        r_zusatz = r_zusatz + stroemungswiderstand(l_segment, d_segment, mu_fluid)

    def _kennwerte(k):
        v_punkt = (delta_p / (k * r_wendel_roh + r_zusatz)).to("m**3/s")
        v_kanal = (v_punkt / a_kanal).to("m/s")
        reynolds = (
            (rho_fluid * v_kanal * d_kanal / mu_fluid).to("dimensionless").magnitude
        )
        return v_punkt, v_kanal, reynolds

    # Fixpunktiteration: k haengt ueber De von v ab, v ueber den
    # Widerstand von k. Bei kleinen Dean-Zahlen konvergiert das in
    # wenigen Schritten, weil k dort nahe 1 liegt.
    if k_kruemmung is not None:
        k = k_kruemmung
        v_punkt, v_kanal, reynolds = _kennwerte(k)
    elif r_kruemmung is None:
        k = 1.0
        v_punkt, v_kanal, reynolds = _kennwerte(k)
    else:
        wurzel_dd = _sqrt((d_kanal / (2.0 * r_kruemmung)).to("dimensionless").magnitude)
        k = 1.0
        for _ in range(n_iter):
            v_punkt, v_kanal, reynolds = _kennwerte(k)
            k_neu = kruemmungsfaktor(reynolds * wurzel_dd)
            if np.allclose(
                np.asarray(k_neu, dtype=float), np.asarray(k, dtype=float), rtol=1e-5
            ):
                k = k_neu
                break
            k = k_neu
        v_punkt, v_kanal, reynolds = _kennwerte(k)

    dean = (
        reynolds * _sqrt((d_kanal / (2.0 * r_kruemmung)).to("dimensionless").magnitude)
        if r_kruemmung is not None
        else np.zeros_like(_nominal(reynolds))
    )

    tau = (v_zelle / v_punkt).to("s")
    tau_95 = 3.0 * tau

    re_krit = (
        RE_KRIT_GERADE if r_kruemmung is None else re_krit_wendel(d_kanal, r_kruemmung)
    )
    ok_laminar = _nominal(reynolds) < _nominal(re_krit)

    return Durchfluss(
        v_kanal=v_kanal,
        v_punkt=v_punkt,
        reynolds=reynolds,
        dean=dean,
        k_kruemmung=k,
        re_krit=re_krit,
        tau=tau,
        tau_95=tau_95,
        ok_laminar=ok_laminar,
        v_zelle=v_zelle,
    )


# --------------------------------------------------------------------
# Randbedingungen: Blasen und Hydrostatik
# --------------------------------------------------------------------


def blasen_risiko(
    delta_p: Quantity,
    d_kanal: Quantity,
    h_wendel: Quantity,
    sigma: Quantity | None = None,
    rho_fluid: Quantity | None = None,
) -> Blasenrisiko:
    """Stellt den Antriebsdruck den Stoerdruecken gegenueber.

    ``p_kapillar = 4 * sigma / d`` ist die *Obergrenze* des Sperrdrucks
    einer den Querschnitt ausfuellenden Blase: im ideal zylindrischen
    Kanal heben sich die Menisken auf, real bleibt durch
    Kontaktwinkelhysterese und Querschnittssprunge ein Bruchteil. Die
    Groessenordnung genuegt hier -- solange ``reserve`` weit unter 1
    liegt, ist Blasenfreiheit eine harte Voraussetzung des Aufbaus und
    keine Frage der Auslegungsparameter.

    ``p_hydrostatisch = rho * g * h`` ist nur dann wirksam, wenn Ein-
    und Auslauf auf unterschiedlichem Niveau liegen. Der Wert steht
    hier als Massstab dafuer, wie genau das Niveau gehalten werden muss.

    :param delta_p: Treibende Druckdifferenz.
    :param d_kanal: Kanaldurchmesser.
    :param h_wendel: Axiale Bauhoehe der Wendel.
    :param sigma: Oberflaechenspannung. Voreinstellung ``sigma_wasser``.
    :param rho_fluid: Dichte. Voreinstellung ``rho_wasser``.
    :return: :class:`Blasenrisiko`.
    """
    if sigma is None:
        sigma = sigma_wasser
    if rho_fluid is None:
        rho_fluid = rho_wasser

    p_kapillar = (4.0 * sigma / d_kanal).to("Pa")
    p_hydrostatisch = (rho_fluid * g_erde * h_wendel).to("Pa")
    reserve = (delta_p / p_kapillar).to("dimensionless").magnitude
    kritisch = _nominal(reserve) < 1.0

    return Blasenrisiko(
        p_kapillar=p_kapillar,
        p_hydrostatisch=p_hydrostatisch,
        reserve=reserve,
        kritisch=kritisch,
    )


def niveau_toleranz(
    delta_p: Quantity, anteil: float = 0.1, rho_fluid: Quantity | None = None
) -> Quantity:
    """Zulaessige Niveaudifferenz zwischen Ein- und Auslauf.

    Groesste Hoehendifferenz, deren hydrostatischer Druck noch unter
    ``anteil`` des Antriebsdrucks bleibt. Das ist die Fertigungs- und
    Aufstellungsanforderung, die aus dem kleinen Antriebsdruck folgt.
    """
    if rho_fluid is None:
        rho_fluid = rho_wasser
    return (anteil * delta_p / (rho_fluid * g_erde)).to("mm")


# --------------------------------------------------------------------
# Funktion 4: Optische Daempfung
# --------------------------------------------------------------------


def geometrie_zu_daempfung(
    l_kanal: Quantity,
    l_reflexion: Quantity,
    rho_wand: float = 0.25,
) -> Daempfung:
    """Berechnet die optische Daempfung des Wendelkanals.

    Modell: Ein Photon wird alle ``l_reflexion`` zu einer Wandreflexion
    gezwungen; jede Reflexion behaelt den Anteil ``rho_wand``::

        N = L / L_b        T = rho ** N

    :param l_kanal: Kanallaenge aus Funktion 1. Einheit: Laenge.
    :param l_reflexion: Mittlerer Reflexionsabstand aus Funktion 1.
        Einheit: Laenge.
    :param rho_wand: Effektiver Reflexionsgrad der Kanalwand fuer die
        *ueberlebende* Strahlpopulation. Nicht der Datenblattwert fuer
        senkrechten Einfall: nach Fresnel steigt der Reflexionsgrad bei
        streifendem Einfall stark an, und genau diese Strahlen ueberleben
        das Labyrinth. Konservativ 0.25; mit ultramatter Beschichtung
        eher 0.10 bis 0.15. Voreinstellung 0.25.
    :return: :class:`Daempfung`.

    .. note::
       Das Modell unterschaetzt die Transmission systematisch, weil es
       einen einheitlichen Reflexionsgrad unterstellt. Es ersetzt keine
       Messung, sondern legt den Startpunkt und die Variantenspanne fest.
       Der Fremdlichtversuch mit variierter Windungszahl liefert
       ``rho_wand`` aus der Steigung von log(T) ueber n.
    """
    n_reflexionen = (l_kanal / l_reflexion).to("dimensionless").magnitude
    transmission = rho_wand**n_reflexionen

    return Daempfung(n_reflexionen=n_reflexionen, transmission=transmission)


def daempfung_zu_windungszahl(
    transmission_ziel: float,
    l_windung: Quantity,
    l_reflexion: Quantity,
    rho_wand: float = 0.25,
    aufrunden_auf: float | None = 0.5,
):
    """Umkehrung von :func:`geometrie_zu_daempfung`.

    Liefert die Windungszahl, die noetig ist, um eine Zieltransmission zu
    erreichen::

        n >= log(T_ziel) / log(rho) * L_b / L_Windung

    :param transmission_ziel: Geforderter Restanteil des Fremdlichts,
        z.B. ``1e-4``. Dimensionslos, zwischen 0 und 1.
    :param l_windung: Kanallaenge pro voller Windung aus Funktion 1.
    :param l_reflexion: Mittlerer Reflexionsabstand aus Funktion 1.
    :param rho_wand: Effektiver Wandreflexionsgrad, siehe
        :func:`geometrie_zu_daempfung`.
    :param aufrunden_auf: Raster, auf das aufgerundet wird. ``0.5``
        liefert baubare halbe Windungen; ``None`` gibt den exakten
        Rechenwert zurueck.
    :return: Windungszahl, dimensionslos.

    .. note::
       Durch das Aufrunden wird das Ergebnisfeld ueber d und R stufig.
       Das ist kein Rechenfehler, sondern bildet ab, dass keine 1.7
       Windungen gebaut werden koennen.
    """
    verhaeltnis = (l_reflexion / l_windung).to("dimensionless").magnitude
    n_exakt = _log(transmission_ziel) / _log(rho_wand) * verhaeltnis

    if aufrunden_auf is None:
        return n_exakt
    return np.ceil(_nominal(n_exakt) / aufrunden_auf) * aufrunden_auf


# --------------------------------------------------------------------
# Auslegungsschleife
# --------------------------------------------------------------------


def auslegungsfeld(
    d_bereich: Quantity,
    r_bereich: Quantity,
    mu_fluid: Quantity,
    rho_fluid: Quantity,
    tau_max: Quantity,
    v_zelle: Quantity | None = None,
    v_kammer: Quantity | None = None,
    transmission_ziel: float = 1e-4,
    rho_wand: float = 0.25,
    k_kruemmung: float | None = None,
    c_einlauf: float = 0.7,
    c_auslauf: float = 0.0,
    l_zusatz: Quantity | None = None,
    zusatz_segmente: list[tuple[Quantity, Quantity]] | None = None,
    p_faktor: float = 0.15,
    r_d_min: float = 2.0,
    n_max: float | None = None,
    v_ref: Quantity | None = None,
    austausch_faktor: float = 1.0,
    n_iter_grenz: int = 8,
) -> Auslegungsfeld:
    """Rechnet das Auslegungsfeld ueber d und R.

    :param d_bereich: 1D-Array der Kanaldurchmesser, z.B.
        ``np.arange(4.0, 12.5, 0.5) * ureg.mm``.
    :param r_bereich: 1D-Array der Wendelradien.
    :param mu_fluid: Dynamische Viskositaet. Ungunstiger Auslegungsfall
        ist kaltes Wasser, siehe ``mu_wasser_5c``.
    :param rho_fluid: Dichte des Fluids.
    :param tau_max: Groesste noch zulaessige Austauschzeit. Bestimmt
        zusammen mit der Geometrie die Grenzgeschwindigkeit.
    :param v_zelle: Zu spuelendes Volumen als fester Zahlenwert, ueber
        das ganze Gitter gleich. Genau eines von ``v_zelle`` und
        ``v_kammer`` angeben.
    :param v_kammer: Messvolumen der Messkammer allein. Vorzuziehen:
        das Spuelvolumen wird dann je Gitterpunkt aus Kammer, Wendel-
        kanal und ``zusatz_segmente`` gebildet. Weil n aus der
        Zieldaempfung folgt und mit d und R variiert, ist ein fester
        ``v_zelle`` ueber das Gitter inkonsistent -- er unterschaetzt
        tau dort, wo viele Windungen noetig sind.
    :param transmission_ziel: Geforderter Restanteil des Fremdlichts.
    :param rho_wand: Effektiver Wandreflexionsgrad, siehe Funktion 4.
    :param k_kruemmung: ``None`` (Voreinstellung) rechnet den
        Kruemmungszuschlag aus der Dean-Zahl. Ein Zahlenwert erzwingt
        einen Festwert -- nur fuer Vergleichsrechnungen.
    :param c_einlauf: Staudruckbeiwert am Einlauf, siehe
        :func:`stroemung_zu_druckdifferenz`.
    :param c_auslauf: Druckbeiwert am Auslauf, Sog negativ.
    :param l_zusatz: Aequivalente Zusatzlaenge am Kanaldurchmesser.
    :param zusatz_segmente: ``(Laenge, Durchmesser)`` je Zusatzbauteil.
        Gegenueber ``l_zusatz`` vorzuziehen, weil der Widerstand mit
        d**-4 geht und Sieb und Konen andere Durchmesser haben als der
        Wendelkanal.
    :param p_faktor: Steigung als Vielfaches des Umfangs,
        ``P = p_faktor * 2 * pi * R``. Haelt die Gueltigkeitsbedingung
        der Naeherung fuer l_reflexion ueberall ein und laesst die
        Steigung sinnvoll mit R mitwachsen. Voreinstellung 0.15.
    :param r_d_min: Untergrenze fuer R/d.
    :param n_max: Groesste baubare Windungszahl. Gitterpunkte, die zum
        Erreichen von ``transmission_ziel`` mehr Windungen brauchen,
        werden ueber ``gueltig`` verworfen. Das ist eine reine
        Bau-Randbedingung -- optisch und hydraulisch waeren sie
        rechenbar, nur eben nicht fertigbar bzw. zu hoch. ``None``
        (Voreinstellung) laesst n unbegrenzt und entspricht dem
        bisherigen Verhalten.
    :param v_ref: Referenzanstroemung fuer die Zwischenrechnung.
        Voreinstellung 0.3 m/s. Beeinflusst nur ``tau_ref``; ``v_grenz``
        wird iterativ bestimmt und ist davon unabhaengig.
    :param austausch_faktor: Vielfaches von ``tau``, das gegen
        ``tau_max`` geprueft wird. ``1.0`` prueft die nominelle
        Spuelzeit (ein Volumenwechsel), ``3.0`` die Zeit bis 95 Prozent
        Austausch bei Rueckvermischung. Welcher Wert richtig ist, haengt
        an der Definition von ``tau_max`` im Lastenheft.
    :param n_iter_grenz: Iterationen fuer ``v_grenz``.
    :return: :class:`Auslegungsfeld`.

    .. note::
       Eine einschrittige Umskalierung ``tau ~ 1/v_inf**2`` gilt exakt
       nur bei konstantem Kruemmungszuschlag. Mit dem Dean-abhaengigen
       k haengt der Widerstand selbst schwach von v ab, deshalb wird
       die Skalierung hier als Fixpunktiteration gefahren:

           v_neu = v_alt * sqrt(tau(v_alt) / tau_max)

       Bei kleinen Dean-Zahlen ist k = 1 und die Iteration konvergiert
       im ersten Schritt -- das Ergebnis ist dann identisch zur
       einfachen Formel.
    """
    if v_ref is None:
        v_ref = Q_(0.3, "m/s")

    d_gitter, r_gitter = np.meshgrid(d_bereich, r_bereich)
    p_gitter = p_faktor * 2.0 * np.pi * r_gitter

    # 1. n-unabhaengige Geometrie
    geo_einheit = geometrie_zu_kennwerten(
        r_wendel=r_gitter,
        d_kanal=d_gitter,
        s_wendel=p_gitter,
        n_wendel=1.0,
        r_d_min=r_d_min,
    )

    # 2. Windungszahl aus der Zieldaempfung
    n_windungen = daempfung_zu_windungszahl(
        transmission_ziel=transmission_ziel,
        l_windung=geo_einheit.l_windung,
        l_reflexion=geo_einheit.l_reflexion,
        rho_wand=rho_wand,
        aufrunden_auf=0.5,
    )

    # 3. Geometrie mit der tatsaechlichen Windungszahl
    geo = geometrie_zu_kennwerten(
        r_wendel=r_gitter,
        d_kanal=d_gitter,
        s_wendel=p_gitter,
        n_wendel=n_windungen,
        r_d_min=r_d_min,
    )

    def _durchfluss_bei(v_inf: Quantity) -> Durchfluss:
        """Durchfluss und Austauschzeit bei gegebener Anstroemung."""
        delta_p = stroemung_zu_druckdifferenz(
            v_inf,
            c_einlauf=c_einlauf,
            c_auslauf=c_auslauf,
            rho_fluid=rho_fluid,
        )
        return druck_zu_durchfluss(
            delta_p=delta_p,
            d_kanal=d_gitter,
            l_kanal=geo.l_kanal,
            a_kanal=geo.a_kanal,
            mu_fluid=mu_fluid,
            rho_fluid=rho_fluid,
            v_zelle=v_zelle,
            v_kammer=v_kammer,
            r_kruemmung=geo.r_kruemmung,
            k_kruemmung=k_kruemmung,
            l_zusatz=l_zusatz,
            zusatz_segmente=zusatz_segmente,
        )

    # 4. Referenzpunkt. Nur Startwert der Iteration und Quelle von
    #    tau_ref -- die berichteten Kennzahlen stammen aus dem
    #    Betriebspunkt an der Grenze, siehe Schritt 6.
    dfl_ref = _durchfluss_bei(v_ref)

    # 5. Grenzgeschwindigkeit: iterativ, siehe Hinweis oben.
    v_grenz = (v_ref * (austausch_faktor * dfl_ref.tau / tau_max) ** 0.5).to("m/s")
    for _ in range(n_iter_grenz):
        dfl_grenz = _durchfluss_bei(v_grenz)
        korrektur = (
            ((austausch_faktor * dfl_grenz.tau / tau_max) ** 0.5)
            .to("dimensionless")
            .magnitude
        )
        v_neu = (v_grenz * korrektur).to("m/s")
        if np.allclose(_nominal(v_neu.magnitude), _nominal(v_grenz.magnitude), rtol=1e-5):
            v_grenz = v_neu
            break
        v_grenz = v_neu

    # 6. Kennzahlen im Betriebspunkt an der Grenze. Die Reynoldszahl
    #    bei v_ref waere hier irrefuehrend: v_ref ist ein reiner
    #    Startwert und liegt typisch um Faktor 2 ueber v_grenz.
    dfl_grenz = _durchfluss_bei(v_grenz)

    gueltig = geo.gueltig & dfl_grenz.ok_laminar
    if n_max is not None:
        # Bau-Randbedingung, keine Modellgrenze: die Rechnung waere hier
        # weiter gueltig, die Wendel nur nicht mehr fertigbar.
        gueltig = gueltig & (_nominal(n_windungen) <= n_max)

    return Auslegungsfeld(
        d_gitter=d_gitter,
        r_gitter=r_gitter,
        p_gitter=p_gitter,
        n_windungen=n_windungen,
        h_wendel=geo.h_wendel,
        tau_ref=dfl_ref.tau,
        v_grenz=v_grenz,
        reynolds=dfl_grenz.reynolds,
        dean=dfl_grenz.dean,
        k_kruemmung=dfl_grenz.k_kruemmung,
        gueltig=gueltig,
        # Bei festem v_zelle ist der Wert skalar; auf Gitterform bringen,
        # damit alle Felder gleich indizierbar bleiben.
        v_zelle=dfl_grenz.v_zelle * np.ones(d_gitter.shape),
    )


def maskiert(feld: Quantity | np.ndarray, gueltig: np.ndarray) -> np.ndarray:
    """Ungueltige Gitterpunkte auf nan setzen, Gitterform erhalten.

    Filtern statt maskieren wuerde die Gitterform zerstoeren; matplotlib
    stellt nan-Bereiche automatisch als Luecken dar.
    """
    werte = feld.magnitude if hasattr(feld, "magnitude") else feld
    return np.where(gueltig, np.asarray(werte, dtype=float), np.nan)


def punkt_zulaessig(
    feld: Auslegungsfeld,
    d_soll: Quantity,
    r_soll: Quantity,
    v_anstroem: Quantity,
    max_abstand: Quantity | None = None,
) -> dict:
    """Prueft einen konkreten Auslegungspunkt gegen das Feld.

    Sucht den naechstgelegenen Gitterpunkt. Gedacht fuer die
    Sensitivitaetstabelle: fuer jede Parameterkombination eine Zeile mit
    Ja/Nein statt eines eigenen Konturplots.

    :param max_abstand: Groesster zulaessiger Abstand zwischen Sollpunkt
        und getroffenem Gitterpunkt. Voreinstellung: eine halbe
        Gitterweite. Wird er ueberschritten, liegt der Sollpunkt
        ausserhalb des gerechneten Bereichs -- die Funktion wirft dann,
        statt stillschweigend einen Randpunkt zurueckzugeben.
    """
    d_mm = feld.d_gitter.to("mm").magnitude
    r_mm = feld.r_gitter.to("mm").magnitude
    dd = np.abs(d_mm - d_soll.to("mm").magnitude)
    dr = np.abs(r_mm - r_soll.to("mm").magnitude)
    idx = np.unravel_index(np.argmin(dd + dr), dd.shape)

    if max_abstand is None:
        schritt_d = np.abs(np.diff(d_mm[0])).min() if d_mm.shape[1] > 1 else np.inf
        schritt_r = np.abs(np.diff(r_mm[:, 0])).min() if r_mm.shape[0] > 1 else np.inf
        grenze_mm = 0.5 * max(schritt_d, schritt_r)
    else:
        grenze_mm = max_abstand.to("mm").magnitude

    if dd[idx] > grenze_mm or dr[idx] > grenze_mm:
        raise ValueError(
            f"Auslegungspunkt d = {d_soll:.2f}, R = {r_soll:.2f} liegt "
            f"ausserhalb des Gitters: naechster Punkt ist "
            f"{dd[idx]:.2f} mm / {dr[idx]:.2f} mm entfernt "
            f"(zulaessig {grenze_mm:.2f} mm)."
        )

    v_grenz = feld.v_grenz[idx]
    return {
        "d_mm": d_mm[idx],
        "R_mm": r_mm[idx],
        "n": float(feld.n_windungen[idx]),
        "h_mm": feld.h_wendel[idx].to("mm").magnitude,
        "v_zelle_mL": feld.v_zelle[idx].to("mL").magnitude,
        "k": float(
            np.asarray(feld.k_kruemmung)[idx]
            if np.ndim(feld.k_kruemmung)
            else feld.k_kruemmung
        ),
        "v_grenz_m_s": v_grenz.to("m/s").magnitude,
        "gueltig": bool(feld.gueltig[idx]),
        "zulaessig": bool(feld.gueltig[idx]) and v_grenz <= v_anstroem,
    }
