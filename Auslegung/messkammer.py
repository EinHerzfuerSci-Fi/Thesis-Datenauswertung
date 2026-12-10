r"""Geometriemodell der Messkammer und Auslegungsfeld.

Die Kammer ist ein Quaderblock mit drei optischen Ports. Aus Sicht des
Detektors liegt ein Port gegenueber (0 Grad) und einer quer dazu
(90 Grad)::

                      Port C: NIR 860 nm + blau
                              |
                              v
        Port B          +-----------+
        weisse LED  --> |     x     | --> Port A: TCS3448
        (0 Grad)        +-----------+          (Detektor)
                              |
                       Wand: geschwaerzt

``x`` ist das Streuvolumen, der Schnitt der beiden optischen Achsen.
Die Aussenmasse des Blocks liegen fest; frei sind Bohrungsdurchmesser,
die Lage der Achsen und der Blendenstapel hinter jedem Fenster.

Drei Messungen teilen sich diese eine Kammer:

======================  ==========  =========  =========================
Modus                   Quelle      Winkel     Winkelvorgabe
======================  ==========  =========  =========================
Truebung                NIR, Port C  90 Grad   ISO 7027-1 5.3.1.1 d)
Fluoreszenz             blau, Port C 90 Grad   keine
Reflexion und Farbe     weiss, Port B 0 Grad   keine (5.4 gilt nur
                                               fuer Turbidimetrie)
======================  ==========  =========  =========================

Daraus folgt die zentrale Kopplung: **der Blendenstapel vor dem Detektor
ist geteilt**. Er hat genau eine Winkelantwort, und alle drei Modi
benutzen sie. Die Modi koennen deshalb nicht einzeln optimiert werden --
ihre zulaessigen Bereiche muessen sich schneiden.

Zwei Dinge, die die Geometrie erzwingt und die in der Rechnung als
Masken gefuehrt werden:

1. **Der Empfangskegel darf kein beleuchtetes Ende des Strahls sehen.**
   Das ist die harte Bedingung (:func:`strahlende_sichtbar`). Der
   Anregungsstrahl tritt am Fenster von Port C ein und endet auf der
   Wand gegenueber; beide Stellen sind um Groessenordnungen heller als
   das Streulicht aus dem Messvolumen. Liegt eine davon im Sichtfeld,
   ist die Messung bei kleiner Truebung unmoeglich.

   Dass der Kegel ueberhaupt *Wand* trifft, ist dagegen normal und
   unvermeidbar: ein 8-mm-Blendenpaar mit 25 Grad Oeffnungswinkel
   weitet sich ueber 30 mm Wasser auf rund 38 mm auf. Diese Flaeche
   muss geschwaerzt sein, nicht abwesend. :func:`sichtfeld_abschluss`
   misst, wieviel davon in der gegenueberliegenden Bohrung verschwindet
   -- eine Gueteangabe, kein Ausschlusskriterium.

2. **Strahlabschluss.** Der Strahl aus Port C hat keinen Port
   gegenueber, sondern eine geschwaerzte Wand -- keine Lichtfalle. Er
   endet auf ihr, und der Fleck streut einen Teil seiner Leistung
   diffus in die Kammer zurueck. Der Fleck darf deshalb nicht im
   Sichtfeld liegen (Punkt 1), und der Strahl muss vollstaendig auf der
   Wand enden, ohne Boden oder Decke zu streifen
   (:func:`strahl_abschluss`).

Auf Port C sitzen zwei Quellen, aber nur eine passt auf die Achse. Die
NIR-LED ist normgebunden und bekommt sie; die blaue LED steht daneben
und ist um einen **Kippwinkel** gegen die 90-Grad-Achse geneigt, damit
ihr Strahl trotzdem durch das Streuvolumen laeuft
(:func:`gekippter_strahl`, ``Modus.kippwinkel``).

Die Registry kommt aus :mod:`einheiten`, die Optik aus
:mod:`optische_auslegung`. Pruefungen liegen in tests/test_messkammer.py
und tests/test_kippwinkel.py.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from pint import Quantity

from einheiten import Q_, ureg
from optische_auslegung import (
    N_GLAS,
    N_LUFT,
    N_WASSER,
    NORM_ACHSWINKEL_TOLERANZ,
    NORM_FENSTER_NEPHELOMETRIE,
    NORM_KONVERGENZ_MAX,
    THETA_HCA,
    Blendenpaar,
    achswinkel_abweichung,
    blendenpaar,
    fenster_transmission,
    kreis_flaeche_d,
    norm_pruefung,
    snells_gesetz,
)

__all__ = [
    "Q_",
    "Abschluss",
    "Blende",
    "BodenDecke",
    "Detektorpfad",
    "GekippterStrahl",
    "Kammer",
    "KammerFeld",
    "Modus",
    "Pfad",
    "Port",
    "Quantity",
    "SichtfeldGegenwand",
    "StrahlSicht",
    "Ueberlapp",
    "auslegungsfeld_kammer",
    "boden_decke_sichtbar",
    "detektorpfad",
    "fenster_versatz",
    "gekippter_strahl",
    "kegel_fussabdruck",
    "kippwinkel_fuer_versatz",
    "kreisblende",
    "pfad",
    "schlitz_auslegen",
    "schlitzblende",
    "sichtfeld_abschluss",
    "sichtfeld_gegenwand",
    "strahl_abschluss",
    "strahlende_sichtbar",
    "streuvolumen",
    "ueberlapp_kegel_strahl",
    "ureg",
    "winkelantwort_laengs",
]


# =====================================================================
# Bausteine
# =====================================================================


class Port(NamedTuple):
    """Ein optischer Zugang der Kammer.

    ``achse`` ist ein Einheitsvektor in Richtung Kammerinneres; die
    Ports A und B liegen sich gegenueber, C steht quer dazu.

    :param bohrung_d: Durchmesser der Bohrung durch die Kammerwand.
        Begrenzt Blendendurchmesser und Strahldurchmesser nach oben.
    :param bautiefe: Verfuegbare Laenge **in Luft** zwischen Bauteil und
        der Aussenflaeche des Fensters -- also der Platz fuer den
        Blenden- bzw. Kollimatorstapel. Nicht zu verwechseln mit dem
        Abstand zum Streuvolumen: der laeuft durch Fenster und Wasser
        und steht in ``breite``/``tiefe``.
    :param t_fenster: Dicke des Fensters.
    :param versatz: Seitlicher Abstand der optischen Komponente von der
        Sollachse. Auf einem Port mit zwei Quellen liegt mindestens eine
        daneben; siehe :func:`optische_auslegung.achswinkel_abweichung`.
    :param d_pinhole: Durchmesser der im Sensor eingebauten Apertur, nur
        am Detektorport belegt. Beim TCS3448 sind das 0.9 mm
        (:data:`optische_auslegung.D_PINHOLE_TCS3448`). Sie **ist** die
        detektorseitige Blende des Strahlengangs -- eine zusaetzliche
        davor kann nur enger wirken, nie weiter. ``None`` laesst die
        Bohrung begrenzen; das unterstellt eine frei waehlbare Blende
        und liefert eine um Groessenordnungen zu grosse Etendue.
    """

    name: str
    achse: tuple[float, float, float]
    bohrung_d: Quantity
    bautiefe: Quantity
    t_fenster: Quantity
    versatz: Quantity = Q_(0.0, "mm")
    d_pinhole: Quantity | None = None


class Kammer(NamedTuple):
    """Quaderblock mit drei Ports.

    Die Aussenmasse liegen fest, die Lage der Achsen ist frei. Die
    Achsen schneiden sich im Streuvolumen; dessen Lage wird ueber
    ``x_achse`` und ``y_achse`` als Abstand von der jeweiligen Wand
    angegeben, ``None`` setzt sie mittig.

    :param breite: Innenmass entlang der Detektorachse (Port A nach B).
    :param tiefe: Innenmass entlang der Quellenachse (Port C nach Wand).
    :param hoehe: Innenmass quer zu beiden.
    :param x_achse: Abstand des Streuvolumens von der Wand mit Port A.
    :param y_achse: Abstand des Streuvolumens von der Wand mit Port C.
    """

    breite: Quantity
    tiefe: Quantity
    hoehe: Quantity
    ports: dict[str, Port]
    x_achse: Quantity | None = None
    y_achse: Quantity | None = None
    n_wasser: float = N_WASSER
    n_fenster: float = N_GLAS

    @property
    def lage(self) -> tuple[Quantity, Quantity]:
        """Lage des Streuvolumens als ``(x, y)``, mittig wenn nicht gesetzt."""
        x = self.breite / 2.0 if self.x_achse is None else self.x_achse
        y = self.tiefe / 2.0 if self.y_achse is None else self.y_achse
        return x, y

    def weg(self, port: str) -> Quantity:
        """Weg im Wasser vom Streuvolumen bis zum Fenster des Ports."""
        x, y = self.lage
        return {
            "A": x,
            "B": self.breite - x,
            "C": y,
        }[port]

    @property
    def weg_wand(self) -> Quantity:
        """Weg vom Streuvolumen zur geschwaerzten Wand gegenueber Port C."""
        _, y = self.lage
        return self.tiefe - y

    @property
    def volumen(self) -> Quantity:
        """Innenvolumen des Quaders, Anschluss an ``wendelkanal.zellvolumen``."""
        return (self.breite * self.tiefe * self.hoehe).to("mL")


class Modus(NamedTuple):
    """Eine Messung, die diese Kammer leistet.

    :param quelle: Portname der Lichtquelle.
    :param soll_winkel: Streuwinkel, unter dem gemessen wird.
    :param fenster: Zulaessiger Bereich des Oeffnungswinkels im Wasser,
        oder ``None``, wenn keine Vorgabe besteht. Nur die
        Truebungsmessung ist normgebunden.
    :param norm_winkel: Wenn ``True``, wird der Achswinkel gegen
        ``soll_winkel`` mit der ISO-Toleranz geprueft.
    :param kippwinkel: Neigung der Quellenachse gegen die Achse ihres
        Ports, **in Luft** gemessen -- also der Winkel, unter dem die
        Quelle eingebaut wird. Null heisst: die Quelle sitzt auf der
        Achse. Vorzeichen und Wirkung siehe :func:`gekippter_strahl`.
    :param kippebene: Ebene, in der gekippt wird: ``"x"`` laengs der
        Detektorachse, ``"z"`` in der Hoehe.
    """

    name: str
    quelle: str
    lambda_: Quantity
    soll_winkel: Quantity
    fenster: tuple[Quantity, Quantity] | None = None
    norm_winkel: bool = False
    detektor: str = "A"
    kippwinkel: Quantity = Q_(0.0, "deg")
    kippebene: str = "x"


# =====================================================================
# Geometrie
# =====================================================================


def fenster_versatz(t_fenster: Quantity, n_fenster: float = N_GLAS) -> Quantity:
    r"""Scheinbare Verschiebung eines Objekts hinter einem ebenen Fenster.

    ``dz = t (1 - 1/n)``

    Ein ebenes Fenster verschiebt das Bild des Streuvolumens zur
    Fensterflaeche hin. Der Blendenstapel steht damit effektiv naeher am
    Streuvolumen, als das Bandmass sagt. Bei duennen Fenstern klein,
    aber im Bericht zu nennen -- die Naeherung ist paraxial und wird bei
    20 Grad Halbwinkel merklich.

    :param t_fenster: Dicke des Fensters.
    :param n_fenster: Brechzahl des Fenstermaterials.
    :return: Verschiebung, positiv in Richtung Fenster.
    """
    return t_fenster * (1.0 - 1.0 / n_fenster)


def kegel_fussabdruck(
    d_blende: Quantity, weg: Quantity, theta: Quantity
) -> Quantity:
    """Durchmesser eines Kegels nach einer Wegstrecke.

    ``d(weg) = d_blende + 2 weg tan(theta)``

    Gilt fuer den Empfangskegel des Detektors ebenso wie fuer einen
    aufweitenden Anregungsstrahl. ``theta`` ist der Halbwinkel **in dem
    Medium, das durchlaufen wird** -- im Wasser also der gebrochene
    Winkel, nicht der in Luft ausgelegte.

    :param d_blende: Durchmesser am Ausgangspunkt.
    :param weg: Zurueckgelegte Strecke.
    :param theta: Halbwinkel der Aufweitung.
    :return: Durchmesser nach ``weg``.
    """
    return d_blende + 2.0 * weg * np.tan(theta.m_as("rad"))


def streuvolumen(d_strahl: Quantity, d_kegel: Quantity) -> Quantity:
    """Streuvolumen als Schnitt zweier senkrecht gekreuzter Zylinder.

    Der Anregungsstrahl und der Empfangskegel kreuzen sich unter
    90 Grad. Naehert man beide im Kreuzungsbereich als Zylinder, ist ihr
    Schnitt ein Steinmetz-Koerper mit dem geschlossenen Volumen

        V = 16/3 * r_klein**2 * r_gross    fuer r_klein <= r_gross

    Das ersetzt die bisherige Behelfsannahme ``ell = d_strahl``, die das
    Streuvolumen ueber eine Laenge statt ueber einen Koerper abschaetzte.

    Die Naeherung unterstellt, dass sich der Kegel ueber die Breite des
    Strahls kaum aufweitet. Das ist bei diesen Verhaeltnissen erfuellt,
    solange der Strahl deutlich schmaler ist als der Weg zum Fenster.

    :param d_strahl: Durchmesser des Anregungsstrahls im Streuvolumen.
    :param d_kegel: Durchmesser des Empfangskegels im Streuvolumen.
    :return: Volumen.
    """
    r1 = (d_strahl / 2.0).to(d_strahl.units)
    r2 = (d_kegel / 2.0).to(d_strahl.units)
    klein, gross = (r1, r2) if r1 <= r2 else (r2, r1)
    return (16.0 / 3.0 * klein**2 * gross).to("mm**3")


# =====================================================================
# Abschlusspruefungen
# =====================================================================


class Abschluss(NamedTuple):
    """Ergebnis einer Abschlusspruefung."""

    d_fussabdruck: Quantity  # Durchmesser des Kegels bzw. Strahls am Ziel
    d_ziel: Quantity  # verfuegbare Oeffnung dort
    reserve: float  # d_ziel / d_fussabdruck, > 1 ist gut
    ok: bool
    befund: str


def sichtfeld_abschluss(
    kammer: Kammer, d_blende: Quantity, theta_max_luft: Quantity
) -> Abschluss:
    """Misst, wieviel des Empfangskegels in der Bohrung gegenueber endet.

    **Gueteangabe, kein Ausschlusskriterium.** Der Kegel laeuft vom
    Fenster des Ports A durch die ganze Kammer zur Wand mit Port B und
    weitet sich dabei mit dem Randstrahlwinkel **im Wasser** auf -- der
    in Luft ausgelegte Winkel waere hier die falsche Zahl. Bei
    realistischen Blenden ist der Fussabdruck ein Vielfaches jeder
    Bohrung; ``ok`` wird deshalb selten wahr und bedeutet dann, dass der
    Detektor ueberhaupt keine Wand sieht.

    Der uebliche Fall ist ``reserve < 1``: der Kegel trifft Wand, und
    die muss geschwaerzt sein. Die harte Bedingung prueft dagegen
    :func:`strahlende_sichtbar` -- ob eine *beleuchtete* Stelle im
    Sichtfeld liegt.

    :param kammer: Die Kammer.
    :param d_blende: Durchmesser der kammerseitigen Detektorblende.
    :param theta_max_luft: Randstrahlwinkel des Blendenpaars in Luft.
    :return: :class:`Abschluss`; ``reserve`` ist der Anteil des
        Fussabdurchmessers, der in die Bohrung faellt.
    """
    theta_wasser = snells_gesetz(theta_max_luft, N_LUFT, kammer.n_wasser)
    strecke = kammer.weg("A") + kammer.weg("B")
    d_fuss = kegel_fussabdruck(d_blende, strecke, theta_wasser)
    d_ziel = kammer.ports["B"].bohrung_d

    reserve = float((d_ziel / d_fuss).to("dimensionless").magnitude)
    ok = reserve >= 1.0
    if ok:
        befund = (
            f"Empfangskegel endet in Port B: {d_fuss.to('mm').magnitude:.1f} mm "
            f"Fussabdruck in {d_ziel.to('mm').magnitude:.1f} mm Bohrung "
            f"(Reserve {reserve:.2f})."
        )
    else:
        befund = (
            f"Empfangskegel trifft Wand: {d_fuss.to('mm').magnitude:.1f} mm "
            f"Fussabdruck gegen {d_ziel.to('mm').magnitude:.1f} mm Bohrung in "
            f"Port B. Diese Ringflaeche muss geschwaerzt sein."
        )
    return Abschluss(d_fuss.to("mm"), d_ziel.to("mm"), reserve, ok, befund)


def strahl_abschluss(
    kammer: Kammer, d_strahl: Quantity, theta_rest: Quantity
) -> Abschluss:
    """Prueft, ob der Anregungsstrahl vollstaendig auf der Wand endet.

    Dem Port C liegt kein Port gegenueber, sondern die geschwaerzte
    Kammerwand. Eine Lichtfalle gibt es nicht: der Strahl endet auf der
    Wand, und die schwarze Oberflaeche streut einen Teil seiner Leistung
    diffus in die Kammer zurueck. Eine Oeffnung, in die der Strahl passen
    muss, entfaellt damit; begrenzt wird er nur noch von den Raendern
    der Wand.

    Die engste Grenze sind meist Boden und Decke. Der Strahl laeuft auf
    halber Hoehe und ist an der Wand am breitesten; passt er dort
    zwischen Boden und Decke, streift er sie auf dem ganzen Weg nicht.
    Streift er sie doch, beleuchtet er Flaechen, die der Detektor meist
    direkt sieht (:func:`boden_decke_sichtbar`). In der Breite begrenzen
    die Seitenwaende mit den Ports A und B.

    Ob der Fleck selbst im Sichtfeld liegt, prueft
    :func:`strahlende_sichtbar` mit ``stelle="wand"``. Ohne Lichtfalle
    ist das die wichtigere der beiden Pruefungen: der Fleck ist eine
    diffus abstrahlende Flaeche, keine dunkle Oeffnung. Wie hell er ist,
    haengt am Reflexionsgrad der Beschichtung **bei 860 nm** -- im
    Sichtbaren schwarz heisst im NIR nicht schwarz; organisch gefaerbte
    Kunststoffe und schwarz eloxierte Flaechen koennen dort deutlich
    reflektieren.

    :param kammer: Die Kammer.
    :param d_strahl: Strahldurchmesser am Eintrittsfenster.
    :param theta_rest: Restaufweitung des Strahls als Halbwinkel **im
        Wasser**, gleiche Konvention wie bei
        :func:`optische_auslegung.kollimator`. Der Strahl laeuft hier
        ausschliesslich im Wasser, der Winkel wird also direkt benutzt
        und nicht noch einmal gebrochen.
    :return: :class:`Abschluss`; ``d_ziel`` ist die freie Weite der Wand
        um den Auftreffpunkt -- das kleinere Mass aus Kammerhoehe und
        doppeltem Abstand zur naeheren Seitenwand.
    """
    strecke = kammer.weg("C") + kammer.weg_wand
    d_fuss = kegel_fussabdruck(d_strahl, strecke, theta_rest)

    x, _ = kammer.lage
    d_hoehe = kammer.hoehe
    d_breite = 2.0 * min(x, kammer.breite - x)
    d_ziel = min(d_hoehe, d_breite)

    reserve = float((d_ziel / d_fuss).to("dimensionless").magnitude)
    ok = reserve >= 1.0
    if ok:
        befund = (
            f"Strahl endet vollstaendig auf der schwarzen Wand: "
            f"{d_fuss.to('mm').magnitude:.1f} mm Fleck auf "
            f"{d_ziel.to('mm').magnitude:.1f} mm freier Wand (Reserve {reserve:.2f})."
        )
    else:
        rand = "Boden und Decke" if d_hoehe <= d_breite else "die Seitenwand"
        befund = (
            f"Strahl streift {rand}: {d_fuss.to('mm').magnitude:.1f} mm Fleck "
            f"gegen {d_ziel.to('mm').magnitude:.1f} mm freie Wand. Strahl duenner "
            f"machen oder besser kollimieren."
        )
    return Abschluss(d_fuss.to("mm"), d_ziel.to("mm"), reserve, ok, befund)


class BodenDecke(NamedTuple):
    """Ergebnis von :func:`boden_decke_sichtbar`."""

    z_wand: Quantity  # halbe Hoehe des Sichtfelds an der Gegenwand
    h_halb: Quantity  # halbe Kammerhoehe
    reserve: float  # h_halb / z_wand, > 1 heisst frei
    sichtbar: bool
    befund: str


def boden_decke_sichtbar(
    kammer: Kammer,
    z_blende: Quantity,
    theta_luft: Quantity,
    detektor: str = "A",
) -> BodenDecke:
    r"""Prueft, ob das Sichtfeld Boden oder Decke der Kammer erreicht.

    Das Sichtfeld weitet sich quer zur Detektorachse auf -- auch in der
    Hoehe. Ist die Kammer flacher als das Sichtfeld an der Gegenwand,
    sieht der Detektor Boden und Decke direkt neben dem Strahl. Diese
    Flaechen werden vom Streulicht beleuchtet und sind, wenn aus PMMA,
    unter blauer Anregung selbst fluoreszent.

    Gueteangabe wie :func:`sichtfeld_abschluss`, kein Ausschluss: Boden
    und Decke werden nicht direkt vom Strahl getroffen, nur vom
    Streulicht. Der Untergrund, den sie liefern, laesst sich aber nicht
    wegmitteln und driftet mit Belag -- deshalb gehoert die Zahl in die
    Blendenwahl.

    Gerechnet wird der aeusserste Strahl in der Hoehe: er verlaesst die
    Blende an ihrem Rand und laeuft mit dem Randwinkel ``theta_luft``
    durch Scheibe und Wasser bis zur Gegenwand::

        z_wand = z_blende + t tan(theta_Scheibe) + breite tan(theta_Wasser)

    Die exakte Etendue-Bilanz, wieviel des Sichtfelds auf Boden und
    Decke faellt, liefert :func:`detektorpfad`.

    :param kammer: Die Kammer; der Strahl liegt auf halber Hoehe.
    :param z_blende: Halbe Ausdehnung der kammerseitigen Blende in der
        Hoehe -- Radius bei einer Kreisblende, halbe Breite bei einem
        Schlitz.
    :param theta_luft: Randwinkel in der Hoehenrichtung, in Luft.
    :param detektor: Portname des Detektors.
    :return: :class:`BodenDecke`.
    """
    port = kammer.ports[detektor]
    theta_p = snells_gesetz(theta_luft, N_LUFT, kammer.n_fenster)
    theta_w = snells_gesetz(theta_luft, N_LUFT, kammer.n_wasser)
    z_wand = (
        z_blende
        + port.t_fenster * np.tan(theta_p.m_as("rad"))
        + kammer.breite * np.tan(theta_w.m_as("rad"))
    ).to("mm")
    h_halb = (kammer.hoehe / 2.0).to("mm")
    reserve = float((h_halb / z_wand).to("dimensionless").magnitude)
    sichtbar = reserve < 1.0
    if sichtbar:
        befund = (
            f"Sichtfeld erreicht Boden und Decke: {z_wand.magnitude:.1f} mm halbe "
            f"Hoehe an der Gegenwand gegen {h_halb.magnitude:.1f} mm Kammer. "
            f"Schlitzblende quer zum Strahl oder flachere Akzeptanz in der Hoehe."
        )
    else:
        befund = (
            f"Boden und Decke ausserhalb des Sichtfelds: {z_wand.magnitude:.1f} mm "
            f"gegen {h_halb.magnitude:.1f} mm (Reserve {reserve:.2f})."
        )
    return BodenDecke(z_wand, h_halb, reserve, sichtbar, befund)


# =====================================================================
# Pfad eines Modus durch die Kammer
# =====================================================================


class Pfad(NamedTuple):
    """Ergebnis von :func:`pfad`: ein Modus durch eine konkrete Kammer."""

    modus: Modus
    blenden: Blendenpaar
    d_kegel_streuvolumen: Quantity  # Empfangskegel am Streuvolumen
    v_streu: Quantity  # Streuvolumen
    weg_quelle: Quantity  # Fenster der Quelle bis Streuvolumen
    weg_detektor: Quantity  # Streuvolumen bis Fenster des Detektors
    dtheta_achse: Quantity  # Abweichung des Streuwinkels vom Sollwert
    sicht: Abschluss  # Gueteangabe: Anteil des Kegels in der Bohrung
    strahl_eintritt: StrahlSicht  # Fenster Port C im Sichtfeld?
    strahl_wand: StrahlSicht  # Strahlfleck auf der Wand im Sichtfeld?
    boden_decke: BodenDecke  # Gueteangabe: Boden/Decke im Sichtfeld?
    t_fenster: float  # Transmissionsgrad eines Fensters

    ok_winkel: bool  # Achswinkel innerhalb der Toleranz
    ok_fenster: bool  # Oeffnungswinkel im vorgegebenen Fenster
    ok_begrenzt: bool  # Blende begrenzt, nicht der Sensorkegel
    ok_strahlenden: bool  # kein beleuchtetes Strahlende im Sichtfeld
    ok_bautiefe: bool  # Blendenstapel passt hinter das Fenster
    gueltig: bool
    befund: str
    kipp: GekippterStrahl | None = None  # nur bei gekippter Quelle belegt


def pfad(
    kammer: Kammer,
    modus: Modus,
    omega_soll: Quantity,
    d_min: Quantity,
    d_strahl: Quantity,
    theta_hca: Quantity = THETA_HCA,
) -> Pfad:
    """Rechnet einen Messmodus durch eine gegebene Kammer.

    Legt den Blendenstapel des Detektors auf ``omega_soll`` aus und
    prueft ihn dann gegen alles, was die Kammergeometrie vorgibt:
    Bautiefe, Bohrungsdurchmesser, Sichtfeldabschluss und -- wo eine
    Norm greift -- den Achswinkel.

    Der Blendenstapel ist zwischen allen Modi **geteilt**: er wird hier
    je Modus gerechnet, damit sichtbar wird, welcher Modus welche
    Bedingung reisst, aber gebaut wird nur einer. Ein
    ``omega_soll``, das nicht fuer alle Modi gueltig ist, ist kein
    zulaessiger Auslegungspunkt.

    :param kammer: Die Kammer.
    :param modus: Der zu rechnende Messmodus.
    :param omega_soll: Oeffnungswinkel als Vollwinkel im Wasser, auf den
        der geteilte Blendenstapel ausgelegt wird.
    :param d_min: Kleinster fertigbarer Blendendurchmesser.
    :param d_strahl: Durchmesser des Anregungsstrahls im Streuvolumen.
    :param theta_hca: Halber Kegelwinkel des Sensorsichtfeldes.
    :return: :class:`Pfad`.
    """
    port_d = kammer.ports[modus.detektor]
    port_q = kammer.ports[modus.quelle]

    # Beide Blenden stehen in Luft, das Fenster liegt dahinter. Der
    # Blendenabstand ist damit eine reine Luftstrecke und durch den
    # vorhandenen Platz begrenzt -- nicht mehr und nicht weniger.
    #
    # Frueher stand hier `bautiefe + fenster_versatz(...)`. Das war falsch:
    # die scheinbare Verschiebung des Streuvolumens durch das Fenster
    # aendert nichts daran, wieviel Platz physisch zur Verfuegung steht.
    # Sie gehoert zur Objektweite (und damit zur Linsenrechnung), nicht
    # zum Bauraum. Auf das Ergebnis wirkt sich das hier nicht aus, weil
    # der Stapel den Bauraum ohnehin nicht ausschoepft.
    l_max = port_d.bautiefe
    # Die detektorseitige Blende ist beim TCS3448 nicht waehlbar: das
    # eingebaute Pinhole sitzt bereits im Strahlengang. Gesucht sind dann
    # nur noch die kammerseitige Blende und der Abstand. Ohne d_pinhole
    # begrenzt nur die Bohrung, und die Etendue faellt um
    # Groessenordnungen zu gross aus.
    blenden = blendenpaar(
        omega_soll,
        d_min,
        l_max,
        d1_fest=port_d.d_pinhole,
        d1_max=None if port_d.d_pinhole is not None else port_d.bohrung_d,
        d2_max=port_d.bohrung_d,
        a_aktiv=(
            None if port_d.d_pinhole is None else kreis_flaeche_d(port_d.d_pinhole)
        ),
        n_wasser=kammer.n_wasser,
        theta_hca=theta_hca,
    )

    # Empfangskegel am Streuvolumen: vom Fenster aus mit dem gebrochenen
    # Randstrahlwinkel aufgeweitet.
    theta_wasser = snells_gesetz(
        blenden.antwort.theta_max, N_LUFT, kammer.n_wasser
    )
    weg_det = kammer.weg(modus.detektor)
    d_kegel = kegel_fussabdruck(blenden.d2, weg_det, theta_wasser)

    v_streu = streuvolumen(d_strahl, d_kegel)

    # Achswinkel: eine seitlich versetzte Quelle trifft das Streuvolumen
    # nicht mehr unter dem Sollwinkel.
    weg_q = kammer.weg(modus.quelle)
    dtheta = achswinkel_abweichung(port_q.versatz, weg_q)

    sicht = sichtfeld_abschluss(kammer, blenden.d2, blenden.antwort.theta_max)
    boden = boden_decke_sichtbar(
        kammer, blenden.d2 / 2.0, blenden.antwort.theta_max, modus.detektor
    )

    # Harte Bedingung: keines der beiden beleuchteten Strahlenden darf im
    # Sichtfeld liegen. Der Strahl weitet sich bis dahin auf; naeherungs-
    # weise wird sein Eintrittsdurchmesser angesetzt, was den Fleck eher
    # zu klein macht -- die Pruefung ist damit nicht konservativ und der
    # Strahldurchmesser am Ende gehoert aus der Kollimatorrechnung.
    eintritt = strahlende_sichtbar(
        kammer, blenden.d2, blenden.antwort.theta_max, d_strahl, "eintritt"
    )
    wand = strahlende_sichtbar(
        kammer, blenden.d2, blenden.antwort.theta_max, d_strahl, "wand"
    )

    # Gekippte Quelle: die Strahlenden liegen nicht mehr auf Hoehe des
    # Streuvolumens, und der Streuwinkel weicht vom Sollwert ab. Beides
    # kommt dann aus der Rechnung des gekippten Strahls.
    kipp = None
    if modus.kippwinkel.m_as("deg") != 0.0:
        kipp = gekippter_strahl(
            kammer,
            modus.kippwinkel,
            d_strahl,
            blenden.d2,
            blenden.antwort.theta_max,
            ebene=modus.kippebene,
            quelle=modus.quelle,
            detektor=modus.detektor,
        )
        eintritt, wand = kipp.eintritt, kipp.wand
        dtheta = dtheta + abs(kipp.streuwinkel - Q_(90.0, "deg"))

    norm = norm_pruefung(
        blenden.antwort,
        kammer.n_wasser,
        fenster=modus.fenster or NORM_FENSTER_NEPHELOMETRIE,
        theta_hca=theta_hca,
    )

    ok_winkel = (not modus.norm_winkel) or bool(dtheta <= NORM_ACHSWINKEL_TOLERANZ)
    # Beim 0-Grad-Pfad liegt die Quelle auf der Detektorachse; die Enden
    # des Querstrahls sind dann unbeleuchtet und die Pruefung entfaellt.
    quer = modus.quelle != modus.detektor and modus.soll_winkel.m_as("deg") != 0.0
    ok_strahlenden = (not quer) or not (eintritt.sichtbar or wand.sichtbar)
    ok_fenster = True if modus.fenster is None else bool(norm.im_fenster)
    ok_bautiefe = bool(l_max >= blenden.L)

    gruende = []
    if not ok_winkel:
        gruende.append(
            f"Achswinkel {dtheta.magnitude:.2f} deg ueber der Toleranz von "
            f"{NORM_ACHSWINKEL_TOLERANZ.magnitude:.1f} deg (ISO 7027-1 5.3.1.1 c)"
        )
    if not ok_fenster:
        gruende.append(norm.befund)
    if not norm.blende_begrenzt:
        gruende.append("Blende begrenzt nicht, der Sensorkegel ist die Blende")
    if not ok_strahlenden:
        gruende.extend(
            s.befund for s in (eintritt, wand) if s.sichtbar
        )
    if kipp is not None and not (kipp.ok_bohrung and kipp.ok_kammer):
        gruende.append(kipp.befund)
    if not ok_bautiefe:
        gruende.append(
            f"Blendenstapel {blenden.L.to('mm').magnitude:.1f} mm passt nicht in "
            f"{l_max.to('mm').magnitude:.1f} mm Bautiefe"
        )

    gueltig = not gruende
    befund = (
        f"{modus.name}: zulaessig. {norm.befund}"
        if gueltig
        else f"{modus.name}: " + "; ".join(gruende)
    )

    return Pfad(
        modus=modus,
        blenden=blenden,
        d_kegel_streuvolumen=d_kegel.to("mm"),
        v_streu=v_streu,
        weg_quelle=weg_q.to("mm"),
        weg_detektor=weg_det.to("mm"),
        dtheta_achse=dtheta,
        sicht=sicht,
        strahl_eintritt=eintritt,
        strahl_wand=wand,
        boden_decke=boden,
        t_fenster=fenster_transmission(N_LUFT, kammer.n_fenster, kammer.n_wasser),
        ok_winkel=ok_winkel,
        ok_fenster=ok_fenster,
        ok_begrenzt=bool(norm.blende_begrenzt),
        ok_strahlenden=ok_strahlenden,
        ok_bautiefe=ok_bautiefe,
        gueltig=gueltig,
        befund=befund,
        kipp=kipp,
    )


class StrahlSicht(NamedTuple):
    """Ergebnis von :func:`strahlende_sichtbar`."""

    abstand_achse: Quantity  # Abstand des Strahlendes von der Detektorachse
    kegel_radius: Quantity  # Radius des Empfangskegels an dieser Stelle
    reserve: float  # abstand / radius, > 1 heisst ausserhalb
    sichtbar: bool
    befund: str


def strahlende_sichtbar(
    kammer: Kammer,
    d_blende: Quantity,
    theta_max_luft: Quantity,
    d_strahl_ende: Quantity,
    stelle: str,
    versatz_x: Quantity | None = None,
) -> StrahlSicht:
    """Prueft, ob ein beleuchtetes Strahlende im Empfangskegel liegt.

    Die harte nephelometrische Bedingung. Der Anregungsstrahl aus Port C
    laeuft quer zur Detektorachse; seine beiden Enden -- das Fenster von
    Port C und der Fleck auf der geschwaerzten Wand gegenueber -- tragen
    die volle Strahlleistung, waehrend das Nutzsignal aus dem Streuvolumen bei
    1 NTU um mehrere Dekaden darunter liegt. Liegt eines dieser Enden im
    Sichtfeld, ist die Messung dort nicht moeglich, egal wie gut das
    Rauschbudget ist.

    Gerechnet wird der ungunstigste Punkt des beleuchteten Flecks: der
    Rand, der am weitesten in Richtung des sich oeffnenden Kegels liegt.
    Der Kegel waechst von der Blende am Fenster von Port A mit dem
    Randstrahlwinkel im Wasser; sein Radius an der Stelle des Flecks
    wird gegen dessen senkrechten Abstand von der Detektorachse
    gehalten::

        sichtbar  <=>  abstand <= d_blende/2 + (x_fleck + r_fleck) tan(theta_w)

    :param kammer: Die Kammer.
    :param d_blende: Durchmesser der kammerseitigen Detektorblende.
    :param theta_max_luft: Randstrahlwinkel des Blendenpaars in Luft.
    :param d_strahl_ende: Durchmesser des Strahls an dieser Stelle.
    :param stelle: ``"eintritt"`` fuer das Fenster von Port C,
        ``"wand"`` fuer den Strahlfleck auf der Wand gegenueber.
    :param versatz_x: Verschiebung des Flecks laengs der Detektorachse,
        positiv vom Detektor weg. Null beim Strahl auf der Achse; ein
        gekippter Strahl (:func:`gekippter_strahl`) trifft Fenster und
        Wand neben der Hoehe des Streuvolumens. ``d_strahl_ende`` ist
        dann die Ausdehnung des Flecks laengs x.
    :return: :class:`StrahlSicht`.
    """
    theta_wasser = snells_gesetz(theta_max_luft, N_LUFT, kammer.n_wasser)
    r_fleck = d_strahl_ende / 2.0
    dx_fleck = Q_(0.0, "mm") if versatz_x is None else versatz_x

    if stelle == "eintritt":
        abstand = kammer.weg("C")
    elif stelle == "wand":
        abstand = kammer.weg_wand
    else:
        raise ValueError(f"Unbekannte Stelle {stelle!r}")

    # Der Fleck liegt in x auf Hoehe des Streuvolumens; sein aeusserster
    # Rand liegt r_fleck weiter, wo der Kegel schon breiter ist.
    # Naeher als das Fenster von Port A kann er nicht liegen; dort hat der
    # Kegel noch den Radius der Blende.
    x_fleck = max(kammer.weg("A") + dx_fleck + r_fleck, Q_(0.0, "mm"))
    kegel_r = d_blende / 2.0 + x_fleck * np.tan(theta_wasser.m_as("rad"))

    reserve = float((abstand / kegel_r).to("dimensionless").magnitude)
    sichtbar = reserve <= 1.0

    name = (
        "Eintrittsfenster Port C" if stelle == "eintritt" else "Strahlfleck auf der Wand"
    )
    if sichtbar:
        befund = (
            f"{name} liegt im Sichtfeld: {abstand.to('mm').magnitude:.1f} mm "
            f"Achsabstand gegen {kegel_r.to('mm').magnitude:.1f} mm Kegelradius. "
            f"Achse weiter von der Wand ruecken oder Empfangskegel verengen."
        )
    else:
        befund = (
            f"{name} ausserhalb des Sichtfelds: "
            f"{abstand.to('mm').magnitude:.1f} mm Achsabstand gegen "
            f"{kegel_r.to('mm').magnitude:.1f} mm Kegelradius "
            f"(Reserve {reserve:.2f})."
        )
    return StrahlSicht(
        abstand.to("mm"), kegel_r.to("mm"), reserve, sichtbar, befund
    )


# =====================================================================
# Gekippte Quelle: zweite LED neben der Achse von Port C
# =====================================================================


class GekippterStrahl(NamedTuple):
    """Ergebnis von :func:`gekippter_strahl`.

    Alle Versaetze sind Abstaende der Strahlachse von der Achse des
    Ports, gemessen in der Kippebene und parallel zur Scheibe.
    """

    kippwinkel_luft: Quantity  # Einbauwinkel, mit Vorzeichen
    kippwinkel_wasser: Quantity  # nach der Brechung, mit Vorzeichen
    ebene: str  # "x" oder "z"
    streuwinkel: Quantity  # tatsaechlicher Streuwinkel zum Detektor
    richtung: tuple[float, float, float]  # Strahlrichtung im Wasser (x, y, z)
    weg_wasser: Quantity  # Fenster -> Streuvolumen entlang des Strahls
    versatz_fenster_innen: Quantity  # an der Wasserseite der Scheibe
    versatz_fenster_aussen: Quantity  # an der Luftseite der Scheibe
    versatz_quelle: Quantity | None  # in der Quellenebene
    versatz_wand: Quantity  # Strahlfleck auf der Wand, zur Gegenseite
    d_fleck_wand: Quantity  # Fleck auf der Wand, laengs der Kippebene
    eintritt: StrahlSicht  # Eintrittsfleck im Sichtfeld?
    wand: StrahlSicht  # Strahlfleck auf der Wand im Sichtfeld?
    reserve_bohrung: float  # Bohrungsradius / aeusserster Strahlrand
    reserve_kammer: float  # freie Wand / aeusserster Rand, kleinster Wert
    abstand_frei: Quantity | None  # ab hier passen zwei Rohre nebeneinander
    laenge_frei: Quantity | None  # freie Rohrlaenge bis zur Quellenebene
    reserve_einbau: float | None  # Abstand der Quellenebene / abstand_frei

    ok_bohrung: bool  # Strahl passt durch die Bohrung des Ports
    ok_kammer: bool  # Strahl endet auf der Wand, streift nichts
    ok_strahlenden: bool  # kein beleuchtetes Ende im Sichtfeld
    ok_einbau: bool  # Rohre kommen vor der Quellenebene frei
    gueltig: bool
    befund: str


def gekippter_strahl(
    kammer: Kammer,
    kippwinkel: Quantity,
    d_strahl: Quantity,
    d_blende: Quantity,
    theta_max_luft: Quantity,
    ebene: str = "x",
    theta_rest: Quantity | None = None,
    abstand_quelle: Quantity | None = None,
    d_rohr_achse: Quantity | None = None,
    d_rohr_kipp: Quantity | None = None,
    quelle: str = "C",
    detektor: str = "A",
) -> GekippterStrahl:
    r"""Rechnet einen Strahl, der gegen die 90-Grad-Achse gekippt ist.

    Auf Port C sitzen zwei LEDs, auf die Achse passt nur eine. Die
    zweite steht daneben und zielt schraeg durch die Scheibe auf das
    Streuvolumen. ``kippwinkel`` ist der Winkel, unter dem sie
    **eingebaut** wird -- gegen die Achse des Ports, in Luft. Die ebene
    Scheibe bricht den Strahl zum Lot hin; im Wasser bleibt davon

        alpha_w = arcsin(sin(alpha) / n_Wasser)

    Die Scheibe selbst aendert den Winkel im Wasser nicht, sie versetzt
    den Strahl nur seitlich. Rueckwaerts vom Streuvolumen gerechnet
    liegt die Strahlachse deshalb neben der Achse des Ports::

        Wasserseite der Scheibe:  e_i = w tan(alpha_w)
        Luftseite der Scheibe:    e_a = e_i + t tan(alpha_Scheibe)
        Quellenebene:             e_q = e_a + l tan(alpha)

    mit dem Wasserweg ``w``, der Scheibendicke ``t`` und dem Abstand
    ``l`` der Quellenebene von der Scheibe. Auf der Wand gegenueber
    landet der Fleck um ``w_Wand tan(alpha_w)`` zur anderen Seite.

    **Kippebene und Vorzeichen.** Koordinaten wie in
    :func:`detektorpfad`: x laengs der Detektorachse vom Fenster des
    Detektors weg, y laengs der Achse von Port C zur Wand, z in der
    Hoehe.

    * ``ebene="x"``: gekippt wird in der Ebene der beiden optischen
      Achsen. Positiv heisst, die Quelle sitzt **zum Detektor hin**
      versetzt; der Strahl laeuft dann vom Detektor weg, und der
      Streuwinkel wird ``90 Grad + alpha_w`` (Rueckwaertsseite). Negativ
      gibt ``90 Grad - alpha_w`` (Vorwaertsseite).
    * ``ebene="z"``: gekippt wird in der Hoehe. Der Strahl bleibt
      senkrecht zur Detektorachse, der Streuwinkel **bleibt 90 Grad**.
      Dafuer laeuft der Strahl auf Boden oder Decke zu, und die Kammer
      ist flach.

    Geprueft wird, was die Geometrie hergeben muss:

    1. **Bohrung.** Der Strahl muss an der Luftseite der Scheibe noch
       ganz in der Bohrung des Ports liegen. Schraeg geschnitten ist er
       dort ``d / cos(alpha)`` breit.
    2. **Kammer.** Eintritts- und Wandfleck muessen ganz auf Scheibe
       bzw. Wand liegen, ohne Seitenwand, Boden oder Decke zu streifen
       -- die Entsprechung zu :func:`strahl_abschluss`.
    3. **Strahlenden.** Keiner der beiden Flecken darf im Empfangskegel
       liegen (:func:`strahlende_sichtbar`). Durch die Kippung in x
       rueckt ein Fleck zum Detektor hin, wo der Kegel schmal ist, der
       andere von ihm weg, wo er breit ist. Eine Kippung in z laesst
       beide auf Hoehe des Streuvolumens; ihr Versatz in der Hoehe wird
       nicht angerechnet, das ist konservativ.
    4. **Einbau.** Nahe der Scheibe liegen die beiden Strahlen so dicht
       beieinander, dass zwei getrennte Rohre nicht nebeneinander
       passen. Sie laufen mit ``tan(alpha)`` auseinander; ab

           z_frei = (D_Achse/2 + D_Kipp / (2 cos alpha) - e_a) / tan(alpha)

       hinter der Scheibe sind beide Rohre frei. Davor brauchen sie
       einen gemeinsamen Block mit zwei Bohrungen. ``ok_einbau``
       verlangt, dass ``z_frei`` vor der Quellenebene liegt.

    Nicht enthalten: der Fresnel-Reflex an der schraeg getroffenen
    Scheibe und der Spiegelreflex des schraegen Strahls an der Wand.

    :param kammer: Die Kammer.
    :param kippwinkel: Einbauwinkel der Quelle gegen die Achse des
        Ports, in Luft. Vorzeichen siehe oben.
    :param d_strahl: Strahldurchmesser senkrecht zur Strahlachse, am
        Eintritt in die Kammer.
    :param d_blende: Durchmesser der kammerseitigen Detektorblende.
    :param theta_max_luft: Randstrahlwinkel des Detektorpfads in Luft.
    :param ebene: ``"x"`` oder ``"z"``.
    :param theta_rest: Restaufweitung des Strahls als Halbwinkel im
        Wasser; ``None`` rechnet einen parallelen Strahl.
    :param abstand_quelle: Abstand der Quellenebene von der Luftseite
        der Scheibe, laengs der Portachse. Ohne Angabe entfallen
        ``versatz_quelle`` und die Einbaupruefung.
    :param d_rohr_achse: Aussendurchmesser des Rohrs auf der Achse.
    :param d_rohr_kipp: Aussendurchmesser des gekippten Rohrs.
    :param quelle: Portname der Quelle. Gerechnet wird nur Port C.
    :param detektor: Portname des Detektors.
    :return: :class:`GekippterStrahl`.
    :raises ValueError: Bei unbekannter Ebene oder einem anderen Port.
    """
    if ebene not in ("x", "z"):
        raise ValueError(f"Unbekannte Kippebene {ebene!r}, erlaubt sind 'x' und 'z'")
    if quelle != "C":
        raise ValueError(
            f"Der gekippte Strahl ist nur fuer Port C gerechnet, nicht fuer {quelle!r}"
        )

    port = kammer.ports[quelle]
    alpha = kippwinkel.to("deg")
    betrag = abs(alpha)
    seite = 1.0 if alpha.magnitude >= 0.0 else -1.0
    alpha_w = snells_gesetz(betrag, N_LUFT, kammer.n_wasser)
    alpha_f = snells_gesetz(betrag, N_LUFT, kammer.n_fenster)
    tan_l = np.tan(betrag.m_as("rad"))
    tan_w = np.tan(alpha_w.m_as("rad"))
    tan_f = np.tan(alpha_f.m_as("rad"))
    cos_l = np.cos(betrag.m_as("rad"))
    cos_w = np.cos(alpha_w.m_as("rad"))

    w_ein = kammer.weg(quelle)
    w_wand = kammer.weg_wand

    e_innen = (w_ein * tan_w).to("mm")
    e_aussen = (e_innen + port.t_fenster * tan_f).to("mm")
    e_wand = (w_wand * tan_w).to("mm")
    e_quelle = (
        None if abstand_quelle is None else (e_aussen + abstand_quelle * tan_l).to("mm")
    )

    # Strahldurchmesser entlang des Wegs; die Flecken auf Scheibe und
    # Wand sind schraeg geschnitten und in der Kippebene laenger.
    rest = Q_(0.0, "deg") if theta_rest is None else theta_rest
    d_wand = kegel_fussabdruck(d_strahl, (w_ein + w_wand) / cos_w, rest)
    a_ein = (d_strahl / 2.0 / cos_w).to("mm")
    a_wand = (d_wand / 2.0 / cos_w).to("mm")

    if ebene == "x":
        streuwinkel = Q_(90.0, "deg") + seite * alpha_w
        richtung = (seite * float(np.sin(alpha_w.m_as("rad"))), float(cos_w), 0.0)
        # Der Eintrittsfleck rueckt zur Seite der Quelle, der Wandfleck
        # zur Gegenseite.
        dx_ein, dx_wand = -seite * e_innen, seite * e_wand
        sicht_ein, sicht_wand = 2.0 * a_ein, 2.0 * a_wand
        frei_ein = kammer.weg("A") if seite > 0 else kammer.weg("B")
        frei_wand = kammer.weg("B") if seite > 0 else kammer.weg("A")
        quer = min(
            (kammer.hoehe / 2.0) / (d_strahl / 2.0),
            (kammer.hoehe / 2.0) / (d_wand / 2.0),
        )
    else:
        streuwinkel = Q_(90.0, "deg")
        richtung = (0.0, float(cos_w), -seite * float(np.sin(alpha_w.m_as("rad"))))
        dx_ein = dx_wand = Q_(0.0, "mm")
        sicht_ein, sicht_wand = d_strahl, d_wand
        frei_ein = frei_wand = kammer.hoehe / 2.0
        seitlich = min(kammer.weg("A"), kammer.weg("B"))
        quer = min(seitlich / (d_strahl / 2.0), seitlich / (d_wand / 2.0))

    eintritt = strahlende_sichtbar(
        kammer, d_blende, theta_max_luft, sicht_ein, "eintritt", versatz_x=dx_ein
    )
    wand = strahlende_sichtbar(
        kammer, d_blende, theta_max_luft, sicht_wand, "wand", versatz_x=dx_wand
    )

    reserve_bohrung = float(
        ((port.bohrung_d / 2.0) / (e_aussen + d_strahl / 2.0 / cos_l))
        .to("dimensionless")
        .magnitude
    )
    reserve_kammer = float(
        min(
            (frei_ein / (e_innen + a_ein)).to("dimensionless").magnitude,
            (frei_wand / (e_wand + a_wand)).to("dimensionless").magnitude,
            quer.to("dimensionless").magnitude,
        )
    )

    abstand_frei = None
    laenge_frei = None
    reserve_einbau = None
    if d_rohr_achse is not None and d_rohr_kipp is not None:
        if betrag.magnitude == 0.0:
            abstand_frei = Q_(np.inf, "mm")
        else:
            luecke = d_rohr_achse / 2.0 + d_rohr_kipp / 2.0 / cos_l - e_aussen
            abstand_frei = Q_(max(float((luecke / tan_l).m_as("mm")), 0.0), "mm")
        if abstand_quelle is not None:
            laenge_frei = (abstand_quelle - abstand_frei).to("mm")
            # Frei schon an der Scheibe: beliebig viel Reserve.
            reserve_einbau = (
                float("inf")
                if abstand_frei.magnitude == 0.0
                else float(abstand_quelle.m_as("mm") / abstand_frei.magnitude)
            )

    ok_bohrung = reserve_bohrung >= 1.0
    ok_kammer = reserve_kammer >= 1.0
    ok_strahlenden = not (eintritt.sichtbar or wand.sichtbar)
    ok_einbau = reserve_einbau is None or reserve_einbau > 1.0
    gueltig = ok_bohrung and ok_kammer and ok_strahlenden and ok_einbau

    gruende = []
    if not ok_bohrung:
        gruende.append(
            f"Strahl passt nicht durch die Bohrung von Port {quelle}: Achse "
            f"{e_aussen.magnitude:.2f} mm neben der Mitte, Bohrung "
            f"{port.bohrung_d.to('mm').magnitude:.1f} mm (Reserve {reserve_bohrung:.2f})"
        )
    if not ok_kammer:
        gruende.append(
            f"Strahl streift die Kammer (Reserve {reserve_kammer:.2f}): "
            f"Wandfleck {e_wand.magnitude:.2f} mm neben der Achse"
        )
    if not ok_strahlenden:
        gruende.extend(s.befund for s in (eintritt, wand) if s.sichtbar)
    if not ok_einbau:
        gruende.append(
            f"Rohre kommen erst {abstand_frei.magnitude:.1f} mm hinter der Scheibe "
            f"frei, die Quellenebene liegt bei "
            f"{abstand_quelle.to('mm').magnitude:.1f} mm"
        )

    kopf = (
        f"Kippung {alpha.magnitude:+.1f} deg in {ebene} "
        f"({alpha_w.m_as('deg'):.1f} deg im Wasser), Streuwinkel "
        f"{streuwinkel.to('deg').magnitude:.1f} deg"
    )
    if gueltig:
        befund = (
            f"{kopf}: zulaessig. Strahlachse {e_aussen.magnitude:.2f} mm neben der "
            f"Portmitte, Reserve Bohrung {reserve_bohrung:.2f}, Strahlenden "
            f"{min(eintritt.reserve, wand.reserve):.2f}."
        )
    else:
        befund = f"{kopf}: " + "; ".join(gruende) + "."

    return GekippterStrahl(
        kippwinkel_luft=alpha,
        kippwinkel_wasser=(seite * alpha_w).to("deg"),
        ebene=ebene,
        streuwinkel=streuwinkel.to("deg"),
        richtung=richtung,
        weg_wasser=(w_ein / cos_w).to("mm"),
        versatz_fenster_innen=e_innen,
        versatz_fenster_aussen=e_aussen,
        versatz_quelle=e_quelle,
        versatz_wand=e_wand,
        d_fleck_wand=(2.0 * a_wand).to("mm"),
        eintritt=eintritt,
        wand=wand,
        reserve_bohrung=reserve_bohrung,
        reserve_kammer=reserve_kammer,
        abstand_frei=abstand_frei,
        laenge_frei=laenge_frei,
        reserve_einbau=reserve_einbau,
        ok_bohrung=ok_bohrung,
        ok_kammer=ok_kammer,
        ok_strahlenden=ok_strahlenden,
        ok_einbau=ok_einbau,
        gueltig=gueltig,
        befund=befund,
    )


def kippwinkel_fuer_versatz(
    kammer: Kammer,
    versatz: Quantity,
    abstand_quelle: Quantity,
    quelle: str = "C",
) -> Quantity:
    r"""Einbauwinkel, bei dem die Quelle um ``versatz`` neben der Portachse sitzt.

    Die Umkehrung von :func:`gekippter_strahl`: dort folgt die Lage der
    Quelle aus dem Winkel, hier der Winkel aus der Lage. Gebraucht, wenn
    die Mechanik den Platz der zweiten LED vorgibt -- etwa eine
    Blendenplatte mit zwei Oeffnungen -- und der Strahl trotzdem durch
    das Streuvolumen laufen soll. Geloest wird

        w tan(alpha_w) + t tan(alpha_Scheibe) + l tan(alpha) = versatz

    nach dem Einbauwinkel ``alpha`` in Luft. Die linke Seite waechst
    monoton mit ``alpha``, die Loesung ist also eindeutig.

    :param kammer: Die Kammer.
    :param versatz: Seitlicher Abstand der Quelle von der Achse des
        Ports. Das Vorzeichen geht auf den Winkel ueber.
    :param abstand_quelle: Abstand der Quellenebene von der Luftseite
        der Scheibe. Null heisst: die Quelle sitzt direkt an der Scheibe.
    :param quelle: Portname der Quelle.
    :return: Kippwinkel in Luft, mit dem Vorzeichen von ``versatz``.
    :raises ValueError: Wenn kein Winkel unter 89 Grad den Versatz
        erreicht.
    """
    from scipy.optimize import brentq

    port = kammer.ports[quelle]
    e = abs(versatz.m_as("mm"))
    if e == 0.0:
        return Q_(0.0, "deg")
    w = kammer.weg(quelle).m_as("mm")
    t = port.t_fenster.m_as("mm")
    l_q = abstand_quelle.m_as("mm")

    def _rest(alpha: float) -> float:
        sin_a = np.sin(alpha)
        return (
            w * np.tan(np.arcsin(sin_a / kammer.n_wasser))
            + t * np.tan(np.arcsin(sin_a / kammer.n_fenster))
            + l_q * np.tan(alpha)
            - e
        )

    grenze = np.radians(89.0)
    if _rest(grenze) < 0.0:
        raise ValueError(
            f"Versatz {e:.1f} mm ist bei {l_q:.1f} mm Abstand mit keinem "
            f"Kippwinkel erreichbar"
        )
    alpha = brentq(_rest, 0.0, grenze, xtol=1e-12)
    vorzeichen = 1.0 if versatz.magnitude > 0.0 else -1.0
    return Q_(vorzeichen * float(np.degrees(alpha)), "deg")


# =====================================================================
# Auslegungsfeld
# =====================================================================


class KammerFeld(NamedTuple):
    """Ergebnis von :func:`auslegungsfeld_kammer`. Alle Felder in Gitterform.

    Ungueltige Gitterpunkte bleiben stehen und werden ueber ``gueltig``
    maskiert (``wendelkanal.maskiert``); Filtern zerstoerte die
    Gitterform, und matplotlib stellt nan-Bereiche ohnehin als Luecken
    dar.
    """

    d_bohrung: Quantity  # Bohrungsdurchmesser Port A (Detektor)
    d_strahl: Quantity  # Durchmesser des Anregungsstrahls
    d1: Quantity  # detektorseitige Blende
    d2: Quantity  # kammerseitige Blende
    L: Quantity  # Blendenabstand
    G: Quantity  # Etendue des geteilten Stapels
    v_streu: Quantity  # Streuvolumen
    reserve_strahlende: np.ndarray  # kleinste Reserve der beiden Enden
    reserve_wand: np.ndarray  # Reserve des Strahlflecks auf der Wand

    ok_blenden: np.ndarray  # ein zulaessiges Blendenpaar existiert
    ok_modi: np.ndarray  # alle Modi zulaessig
    ok_strahlenden: np.ndarray  # kein beleuchtetes Strahlende im Sichtfeld
    ok_wand: np.ndarray  # Strahl endet vollstaendig auf der Wand
    gueltig: np.ndarray  # Konjunktion aller Pruefungen


def auslegungsfeld_kammer(
    kammer: Kammer,
    modi: list[Modus],
    omega_soll: Quantity,
    d_min: Quantity,
    d_bohrung_bereich: Quantity,
    d_strahl_bereich: Quantity,
    theta_rest: Quantity = NORM_KONVERGENZ_MAX,
    theta_hca: Quantity = THETA_HCA,
) -> KammerFeld:
    """Rechnet das Auslegungsfeld ueber Bohrung und Strahldurchmesser.

    Die Aussenmasse der Kammer liegen fest; frei sind die Bohrung vor
    dem Detektor und der Durchmesser des Anregungsstrahls. Beide
    vergroessern das Signal und verschlechtern zugleich das Stoerlicht:

    * eine weitere Bohrung laesst groessere Blenden zu und damit mehr
      Etendue, weitet aber den Empfangskegel, bis er ein beleuchtetes
      Strahlende erfasst;
    * ein dickerer Strahl vergroessert das Streuvolumen, streift aber
      irgendwann Boden und Decke, statt nur die schwarze Wand zu treffen.

    Das Feld zeigt, wo sich beide Anforderungen noch schneiden. Alle
    drei Modi laufen durch denselben Blendenstapel; ``ok_modi`` ist die
    Konjunktion ihrer Einzelurteile.

    :param kammer: Die Kammer; ihre Bohrung an Port A wird je
        Gitterpunkt ersetzt.
    :param modi: Die Messmodi, die sich die Kammer teilen.
    :param omega_soll: Oeffnungswinkel als Vollwinkel im Wasser.
    :param d_min: Kleinster fertigbarer Blendendurchmesser.
    :param d_bohrung_bereich: 1D-Array der Bohrungsdurchmesser.
    :param d_strahl_bereich: 1D-Array der Strahldurchmesser.
    :param theta_rest: Restaufweitung des Strahls, Halbwinkel im Wasser.
    :param theta_hca: Halber Kegelwinkel des Sensorsichtfeldes.
    :return: :class:`KammerFeld`.
    """
    einheit = d_bohrung_bereich.units
    bohrung, strahl = np.meshgrid(
        d_bohrung_bereich.magnitude, d_strahl_bereich.m_as(einheit)
    )
    form = bohrung.shape

    leer = np.full(form, np.nan)
    d1, d2, laenge, g, v = (leer.copy() for _ in range(5))
    res_ende, res_wand = leer.copy(), leer.copy()
    ok_blenden = np.zeros(form, dtype=bool)
    ok_modi = np.zeros(form, dtype=bool)
    ok_ende = np.zeros(form, dtype=bool)
    ok_wand = np.zeros(form, dtype=bool)

    for index in np.ndindex(form):
        punkt = kammer._replace(
            ports=dict(
                kammer.ports,
                A=kammer.ports["A"]._replace(bohrung_d=Q_(bohrung[index], einheit)),
            )
        )
        d_s = Q_(strahl[index], einheit)

        try:
            pfade = [
                pfad(punkt, m, omega_soll, d_min, d_s, theta_hca) for m in modi
            ]
        except ValueError:
            # Kein Blendenpaar haelt Mindestdurchmesser und Bauraum zugleich.
            continue

        ok_blenden[index] = True
        erster = pfade[0]
        d1[index] = erster.blenden.d1.m_as(einheit)
        d2[index] = erster.blenden.d2.m_as(einheit)
        laenge[index] = erster.blenden.L.m_as(einheit)
        g[index] = erster.blenden.G.m_as("mm**2")
        v[index] = erster.v_streu.m_as("mm**3")

        ok_modi[index] = all(p.gueltig for p in pfade)
        res_ende[index] = min(
            erster.strahl_eintritt.reserve, erster.strahl_wand.reserve
        )
        ok_ende[index] = all(p.ok_strahlenden for p in pfade)

        wand = strahl_abschluss(punkt, d_s, theta_rest)
        res_wand[index] = wand.reserve
        ok_wand[index] = wand.ok

    return KammerFeld(
        d_bohrung=Q_(bohrung, einheit),
        d_strahl=Q_(strahl, einheit),
        d1=Q_(d1, einheit),
        d2=Q_(d2, einheit),
        L=Q_(laenge, einheit),
        G=Q_(g, "mm**2"),
        v_streu=Q_(v, "mm**3"),
        reserve_strahlende=res_ende,
        reserve_wand=res_wand,
        ok_blenden=ok_blenden,
        ok_modi=ok_modi,
        ok_strahlenden=ok_ende,
        ok_wand=ok_wand,
        gueltig=ok_blenden & ok_modi & ok_ende & ok_wand,
    )


# =====================================================================
# Radiometrische Kopplung: wieviel des Sichtfelds fuellt der Strahl?
# =====================================================================


class Ueberlapp(NamedTuple):
    """Ergebnis von :func:`ueberlapp_kegel_strahl`."""

    g: Quantity  # Etendue des Blendenpaars (Kontrollwert, Strahlverfolgung)
    g_ell_eff: Quantity  # effektives G * ell, geht in streuleistung()
    ell_eff: Quantity  # = g_ell_eff / g, die "wirksame" Ueberlapplaenge
    fuellgrad: float  # ell_eff / d_strahl; 1 = Strahl fuellt das Sichtfeld


def ueberlapp_kegel_strahl(
    kammer: Kammer,
    blenden: Blendenpaar,
    d_strahl: Quantity,
    detektor: str = "A",
    m: int = 2**19,
    seed: int = 0,
) -> Ueberlapp:
    r"""Wirksame Ueberlapplaenge zwischen Empfangskegel und Anregungsstrahl.

    Das Signalbudget rechnet ``Phi = E * beta * G * ell`` mit
    ``ell = d_strahl``. Diese Form setzt voraus, dass der Strahl das
    Sichtfeld des Detektors **ausfuellt** -- dann sieht jeder
    Detektorstrahl den Strahl ueber seine ganze Dicke. In dieser Kammer
    ist es umgekehrt: das Sichtfeld ist am Streuvolumen rund 14 mm weit,
    der Strahl 2 bis 3 mm. Die meisten Detektorstrahlen verfehlen ihn,
    und die Formel ueberschaetzt um ein Mehrfaches. Das richtige
    Produkt fuer ``streuleistung()`` ist::

        Phi = E * beta * g_ell_eff        statt        E * beta * G * d_strahl

    Kurzform von :func:`detektorpfad` fuer das kreisrunde Blendenpaar aus
    :func:`optische_auslegung.blendenpaar`; die Strahlverfolgung selbst
    steht nur dort.

    :param kammer: Die Kammer.
    :param blenden: Das ausgelegte Blendenpaar am Detektorport.
    :param d_strahl: Durchmesser des Anregungsstrahls im Wasser.
    :param detektor: Portname des Detektors.
    :param m: Stichprobenumfang.
    :param seed: Startwert der Sobol-Verwuerfelung.
    :return: :class:`Ueberlapp`.
    """
    d = detektorpfad(
        kammer,
        kreisblende(blenden.d2, blenden.L),
        d_strahl,
        d_pinhole=blenden.d1,
        detektor=detektor,
        m=m,
        seed=seed,
    )
    return Ueberlapp(g=d.g, g_ell_eff=d.g_ell_eff, ell_eff=d.ell_eff, fuellgrad=d.fuellgrad)


# =====================================================================
# Kammerseitige Blende: Kreis oder Schlitz
# =====================================================================


class Blende(NamedTuple):
    """Kammerseitige Blende des Detektorpfads.

    Sitzt an der Luftseite der Scheibe, im Abstand ``L`` vor dem Pinhole.
    ``halb_y`` liegt **laengs des Anregungsstrahls** (Richtung Port C ->
    Wand), ``halb_z`` quer dazu in der Hoehe. Bei einer Kreisblende
    ist ``halb_y`` der Radius und ``halb_z`` ``None``.
    """

    form: str  # "kreis" oder "schlitz"
    halb_y: Quantity
    halb_z: Quantity | None
    L: Quantity

    @property
    def beschreibung(self) -> str:
        if self.form == "kreis":
            return f"Kreis d = {2 * self.halb_y.m_as('mm'):.2f} mm"
        return (
            f"Schlitz {2 * self.halb_y.m_as('mm'):.2f} x "
            f"{2 * self.halb_z.m_as('mm'):.2f} mm (lang x breit)"
        )

    @property
    def z_halb(self) -> Quantity:
        """Halbe Ausdehnung in der Hoehe -- fuer beide Formen."""
        return self.halb_y if self.halb_z is None else self.halb_z


def kreisblende(d: Quantity, L: Quantity) -> Blende:
    """Kreisrunde kammerseitige Blende, Durchmesser ``d``, Abstand ``L``."""
    return Blende("kreis", (d / 2.0).to("mm"), None, L.to("mm"))


def schlitzblende(laenge: Quantity, breite: Quantity, L: Quantity) -> Blende:
    """Rechteckiger Schlitz; ``laenge`` laengs des Strahls, ``breite`` quer."""
    return Blende(
        "schlitz", (laenge / 2.0).to("mm"), (breite / 2.0).to("mm"), L.to("mm")
    )


def winkelantwort_laengs(
    blende: Blende, d_pinhole: Quantity, n: int = 4001
) -> tuple[Quantity, Quantity]:
    r"""Halbwerts- und Randwinkel der Antwort **laengs des Strahls**.

    Nur die Neigung in Strahlrichtung aendert den Streuwinkel -- ein
    Detektorstrahl, der quer dazu geneigt ist, sieht den Anregungsstrahl
    weiterhin exakt unter 90 Grad (die Richtungskomponente laengs des
    Strahls bleibt null). Der Oeffnungswinkel im Sinne von ISO 7027-1
    ist deshalb allein die Antwort auf eine Neigung in y.

    Fuer die Neigung ``theta`` verschiebt sich das Bild des Pinholes in
    der Blendenebene um ``s = L tan(theta)``; durch kommt der Teil der
    Pinholeflaeche, dessen verschobenes Bild in der Blende liegt. Die
    Flaeche wird als eindimensionales Integral ueber Sehnen gerechnet --
    das deckt Kreis und Schlitz mit derselben Formel ab.

    :param blende: Kammerseitige Blende.
    :param d_pinhole: Durchmesser des Pinholes.
    :param n: Stuetzstellen des Integrals.
    :return: ``(theta_fwhm, theta_max)`` in Luft.
    """
    from scipy.optimize import brentq

    r1 = d_pinhole.m_as("mm") / 2.0
    a = blende.halb_y.m_as("mm")
    L = blende.L.m_as("mm")
    y = np.linspace(-r1, r1, n)
    halbsehne = np.sqrt(np.maximum(r1**2 - y**2, 0.0))

    def flaeche(s: float) -> float:
        ys = y + s
        if blende.form == "kreis":
            grenze = np.sqrt(np.maximum(a**2 - ys**2, 0.0))
        else:
            b = blende.halb_z.m_as("mm")
            grenze = np.where(np.abs(ys) <= a, b, 0.0)
        return float(np.trapezoid(2.0 * np.minimum(halbsehne, grenze), y))

    f0 = flaeche(0.0)
    th_max = float(np.arctan((a + r1) / L))
    th_fwhm = brentq(
        lambda t: flaeche(L * np.tan(t)) / f0 - 0.5, 0.0, th_max, xtol=1e-12
    )
    return Q_(th_fwhm, "rad").to("deg"), Q_(th_max, "rad").to("deg")


def schlitz_auslegen(
    kammer: Kammer,
    omega_soll: Quantity,
    L: Quantity,
    d_strahl: Quantity,
    d_pinhole: Quantity,
    detektor: str = "A",
) -> Blende:
    r"""Legt einen Schlitz aus, der Omega_theta haelt und dem Strahl folgt.

    **Laenge** (laengs des Strahls): die Halbwertsbedingung. Die
    Durchlassflaeche ist genau halb, wenn das Pinholebild mittig auf der
    Schlitzkante liegt, also bei ``s = a``. Damit gilt exakt::

        a = L tan(theta_fwhm)

    **Breite** (quer, in der Hoehe): so schmal, dass jeder Strahl vom
    Querschnitt des Anregungsstrahls zum Pinhole gerade noch durchpasst.
    Mit dem luftaequivalenten Abstand ``D`` von der Blende zur
    Strahlachse ist das das gewichtete Mittel aus Pinhole- und
    Strahlradius::

        b = (r_Pinhole * D + r_Strahl * L) / (L + D)

    Schmaler kostet Signal, breiter bringt nur dunkles Wasser ins Bild.

    Je groesser ``L``, desto enger folgt das Sichtfeld in der Hoehe dem
    Strahl -- aber das Signal faellt mit dem Abstand Pinhole-Strahl, also
    grob mit ``1 / (L + D)``. :func:`detektorpfad` rechnet beides aus.

    :param kammer: Die Kammer.
    :param omega_soll: Oeffnungswinkel als Vollwinkel im Wasser.
    :param L: Abstand Pinhole -> Schlitz (Luft).
    :param d_strahl: Durchmesser des Anregungsstrahls.
    :param d_pinhole: Durchmesser des Pinholes.
    :param detektor: Portname des Detektors.
    :return: :class:`Blende` mit ``form = "schlitz"``.
    """
    theta_fwhm = snells_gesetz(omega_soll / 2.0, kammer.n_wasser, N_LUFT)
    port = kammer.ports[detektor]
    D = port.t_fenster / kammer.n_fenster + kammer.weg(detektor) / kammer.n_wasser
    r1 = d_pinhole / 2.0
    rb = d_strahl / 2.0
    a = L * np.tan(theta_fwhm.m_as("rad"))
    b = (r1 * D + rb * L) / (L + D)
    return Blende("schlitz", a.to("mm"), b.to("mm"), L.to("mm"))


class Detektorpfad(NamedTuple):
    """Ergebnis von :func:`detektorpfad`."""

    blende: Blende
    g: Quantity  # Etendue des Detektorpfads
    g_ell_eff: Quantity  # G * wirksame Ueberlapplaenge, geht in streuleistung()
    ell_eff: Quantity
    fuellgrad: float  # ell_eff / d_strahl
    theta_fwhm: Quantity  # laengs des Strahls, in Luft
    theta_max: Quantity  # laengs des Strahls, in Luft
    omega_theta: Quantity  # Vollwinkel im Wasser, aus theta_fwhm
    y_sichtfeld: Quantity  # halbe Laenge des Sichtfelds am Strahl
    z_sichtfeld: Quantity  # halbe Hoehe des Sichtfelds am Strahl
    z_wand: Quantity  # halbe Hoehe an der Gegenwand
    anteil_boden_decke: float  # Etendue-Anteil, der Boden/Decke trifft
    reserve_strahlende: float  # Abstand Strahlende / y_sichtfeld
    ok_bohrung: bool  # Blende passt in die Bohrung
    ok_d_min: bool  # schmalste Seite >= d_min
    ok_sensorkegel: bool  # theta_max <= theta_hca


def detektorpfad(
    kammer: Kammer,
    blende: Blende,
    d_strahl: Quantity,
    d_pinhole: Quantity,
    d_min: Quantity | None = None,
    detektor: str = "A",
    theta_hca: Quantity = THETA_HCA,
    m: int = 2**19,
    seed: int = 0,
    strahl_richtung: tuple[float, float, float] | None = None,
) -> Detektorpfad:
    r"""Verfolgt den Detektorpfad durch Blende, Scheibe und Wasser.

    Strahlen starten gleichverteilt auf dem Pinhole und im Raumwinkel bis
    zum Sensorkegel, mit ``cos``-Gewicht; wer die kammerseitige Blende
    passiert, wird an Luft/Scheibe und Scheibe/Wasser gebrochen und bis
    zur Gegenwand weiterverfolgt. Daraus fallen gleichzeitig:

    * die Etendue ``G`` und das Produkt ``G * ell_eff`` fuers
      Signalbudget -- ``ell_eff`` ist die mittlere Sehne durch den
      Anregungsstrahl (siehe :func:`ueberlapp_kegel_strahl`);
    * die Ausdehnung des Sichtfelds am Strahl und an der Gegenwand;
    * der Anteil der Etendue, der vorher Boden oder Decke trifft;
    * die Reserve gegen die beiden Strahlenden laengs y.

    Der Oeffnungswinkel kommt aus :func:`winkelantwort_laengs`, nicht aus
    der Stichprobe -- er ist dort exakt.

    Sobol-Punkte wie in :func:`optische_auslegung.etendue_qmc`; ``m``
    moeglichst Zweierpotenz. Wandreflexe und Mehrfachstreuung sind nicht
    enthalten.

    :param kammer: Die Kammer; der Strahl liegt auf halber Hoehe.
    :param blende: Kammerseitige Blende, siehe :func:`kreisblende`,
        :func:`schlitzblende`, :func:`schlitz_auslegen`.
    :param d_strahl: Durchmesser des Anregungsstrahls.
    :param d_pinhole: Durchmesser des Pinholes.
    :param d_min: Kleinster fertigbarer Durchmesser bzw. Schlitzbreite.
    :param detektor: Portname des Detektors.
    :param theta_hca: Halber Kegelwinkel des Sensors.
    :param m: Stichprobenumfang.
    :param seed: Startwert der Sobol-Verwuerfelung.
    :param strahl_richtung: Richtung des Anregungsstrahls im Wasser als
        ``(x, y, z)``; ``None`` ist der Strahl auf der Achse von Port C,
        also ``(0, 1, 0)``. Ein gekippter Strahl liefert sie als
        ``GekippterStrahl.richtung``. Der Strahl laeuft in jedem Fall
        durch das Streuvolumen; ``y_sichtfeld``, ``z_sichtfeld`` und
        ``reserve_strahlende`` beziehen sich weiter auf die Ebene des
        ungekippten Strahls.
    :return: :class:`Detektorpfad`.
    """
    from scipy.stats import qmc

    port = kammer.ports[detektor]
    r1 = d_pinhole.m_as("mm") / 2.0
    L = blende.L.m_as("mm")
    a = blende.halb_y.m_as("mm")
    b = None if blende.halb_z is None else blende.halb_z.m_as("mm")
    t = port.t_fenster.m_as("mm")
    n_f, n_w = kammer.n_fenster, kammer.n_wasser
    w = kammer.weg(detektor).m_as("mm")
    x_wand = kammer.breite.m_as("mm")
    h_halb = kammer.hoehe.m_as("mm") / 2.0
    rb = d_strahl.m_as("mm") / 2.0
    hca = theta_hca.m_as("rad")

    u = qmc.Sobol(d=4, scramble=True, seed=seed).random(m)
    rho = r1 * np.sqrt(u[:, 0])
    ph = 2.0 * np.pi * u[:, 1]
    py, pz = rho * np.cos(ph), rho * np.sin(ph)
    cth = np.cos(hca) + (1.0 - np.cos(hca)) * u[:, 2]
    sth = np.sqrt(1.0 - cth**2)
    az = 2.0 * np.pi * u[:, 3]
    sy = py + sth * np.cos(az) / cth * L
    sz = pz + sth * np.sin(az) / cth * L
    if blende.form == "kreis":
        durch = sy**2 + sz**2 <= a**2
    else:
        durch = (np.abs(sy) <= a) & (np.abs(sz) <= b)

    dG = np.pi * r1**2 * 2.0 * np.pi * (1.0 - np.cos(hca)) * cth / m
    g = float(np.sum(dG * durch))

    s_a = sth[durch]
    c, s = np.cos(az[durch]), np.sin(az[durch])
    sin_p = s_a / n_f
    tan_p = sin_p / np.sqrt(1.0 - sin_p**2)
    sin_w = s_a / n_w
    cos_w = np.sqrt(1.0 - sin_w**2)
    y0 = sy[durch] + t * tan_p * c
    z0 = sz[durch] + t * tan_p * s
    dx, dy, dz = cos_w, sin_w * c, sin_w * s

    if strahl_richtung is None:
        # Sehne durch den Strahlzylinder (x - w)^2 + z^2 <= rb^2 (laengs y)
        A = dx**2 + dz**2
        B = 2.0 * (-w * dx + z0 * dz)
        C = w**2 + z0**2 - rb**2
    else:
        # Zylinder um eine beliebige Achse durch das Streuvolumen (w, 0, 0):
        # gezaehlt wird nur der Anteil senkrecht zur Strahlrichtung.
        ax_x, ax_y, ax_z = np.asarray(strahl_richtung, dtype=float) / np.linalg.norm(
            strahl_richtung
        )
        laengs_d = dx * ax_x + dy * ax_y + dz * ax_z
        laengs_m = -w * ax_x + y0 * ax_y + z0 * ax_z
        A = 1.0 - laengs_d**2
        B = 2.0 * ((-w * dx + y0 * dy + z0 * dz) - laengs_m * laengs_d)
        C = w**2 + y0**2 + z0**2 - laengs_m**2 - rb**2
    disc = B**2 - 4.0 * A * C
    sehne = np.where(disc > 0.0, np.sqrt(np.maximum(disc, 0.0)) / A, 0.0)
    gew = dG[durch]
    g_ell = float(np.sum(gew * sehne))

    y_sv = y0 + dy * w / dx
    z_sv = z0 + dz * w / dx
    z_wd = z0 + dz * x_wand / dx
    anteil_bd = float(np.sum(gew * (np.abs(z_wd) > h_halb)) / np.sum(gew))

    th_fwhm, th_max = winkelantwort_laengs(blende, d_pinhole)
    omega = 2.0 * snells_gesetz(th_fwhm, N_LUFT, n_w)
    y_halb = float(np.max(np.abs(y_sv)))
    ende = min(kammer.weg("C").m_as("mm"), kammer.weg_wand.m_as("mm"))

    ausdehnung = np.hypot(a, 0.0 if b is None else b)
    schmal = 2.0 * (a if b is None else min(a, b))

    return Detektorpfad(
        blende=blende,
        g=Q_(g, "mm**2"),
        g_ell_eff=Q_(g_ell, "mm**3"),
        ell_eff=Q_(g_ell / g, "mm"),
        fuellgrad=g_ell / g / (2.0 * rb),
        theta_fwhm=th_fwhm,
        theta_max=th_max,
        omega_theta=omega.to("deg"),
        y_sichtfeld=Q_(y_halb, "mm"),
        z_sichtfeld=Q_(float(np.max(np.abs(z_sv))), "mm"),
        z_wand=Q_(float(np.max(np.abs(z_wd))), "mm"),
        anteil_boden_decke=anteil_bd,
        reserve_strahlende=ende / y_halb,
        ok_bohrung=bool(ausdehnung <= port.bohrung_d.m_as("mm") / 2.0),
        ok_d_min=True if d_min is None else bool(schmal >= d_min.m_as("mm")),
        ok_sensorkegel=bool(th_max <= theta_hca),
    )


# =====================================================================
# 0-Grad-Pfad: was der Detektor von der Wand gegenueber sieht
# =====================================================================


class SichtfeldGegenwand(NamedTuple):
    """Ergebnis von :func:`sichtfeld_gegenwand`."""

    y_halb: Quantity  # halbe Ausdehnung laengs der Achse von Port C
    z_halb: Quantity  # halbe Ausdehnung in der Hoehe
    d_bohrung: Quantity  # Bohrung des Ports gegenueber
    anteil_sichtfeld: float  # Anteil des Sichtfelds, den die Bohrung fuellt
    anteil_bohrung: float  # Anteil der Bohrung, der im Sichtfeld liegt
    bohrung_ganz_sichtbar: bool
    befund: str


def sichtfeld_gegenwand(
    kammer: Kammer,
    blende: Blende,
    d_pinhole: Quantity,
    detektor: str = "A",
    gegenueber: str = "B",
    n: int = 2001,
) -> SichtfeldGegenwand:
    r"""Sichtfeld des Detektors auf der Wand gegenueber und die Bohrung darin.

    Beim 0-Grad-Pfad sitzt die Quelle dem Detektor gegenueber: er sieht
    nicht quer auf einen Strahl, sondern direkt in die Bohrung von
    Port B. Massgeblich ist dann, wie sich das Sichtfeld und diese
    Bohrung ueberdecken.

    Den Rand des Sichtfelds legt in jeder Richtung der aeusserste Strahl
    fest: vom einen Rand des Pinholes ueber den gegenueberliegenden Rand
    der Blende, durch Scheibe und Wasser bis zur Wand::

        tan(theta) = (a + r_Pinhole) / L
        halb = a + t tan(theta_Scheibe) + breite tan(theta_Wasser)

    mit der halben Blendenausdehnung ``a`` in dieser Richtung. Das ist
    dieselbe Rechnung wie in :func:`boden_decke_sichtbar`, hier fuer
    beide Richtungen. Bei der Kreisblende ist das Sichtfeld ein Kreis,
    beim Schlitz naeherungsweise ein Rechteck.

    Zwei Anteile fallen daraus:

    * ``anteil_sichtfeld`` -- wieviel des Sichtfelds die Bohrung fuellt.
      Der Rest ist Wand um die Bohrung; sie muss dunkel sein, wird aber
      vom Streulicht der anderen Modi beleuchtet.
    * ``anteil_bohrung`` -- wieviel der Bohrung der Detektor ueberhaupt
      sieht. Was ausserhalb liegt, traegt zum direkten Signal nichts bei.

    Beide gelten fuer die Flaeche, nicht fuer die Etendue: das Sichtfeld
    ist zum Rand hin schwaecher gewichtet. Als Groessenordnung reicht
    das; die Radiometrie des 0-Grad-Pfads ist nicht ausgelegt.

    :param kammer: Die Kammer.
    :param blende: Kammerseitige Blende des Detektors.
    :param d_pinhole: Durchmesser des Pinholes.
    :param detektor: Portname des Detektors.
    :param gegenueber: Portname der Quelle gegenueber.
    :param n: Stuetzstellen des Flaechenintegrals beim Schlitz.
    :return: :class:`SichtfeldGegenwand`.
    """
    port = kammer.ports[detektor]
    r1 = d_pinhole / 2.0

    def _halb(a: Quantity) -> Quantity:
        theta = Q_(
            float(np.arctan(((a + r1) / blende.L).to("dimensionless").magnitude)), "rad"
        )
        theta_f = snells_gesetz(theta, N_LUFT, kammer.n_fenster)
        theta_w = snells_gesetz(theta, N_LUFT, kammer.n_wasser)
        return (
            a
            + port.t_fenster * np.tan(theta_f.m_as("rad"))
            + kammer.breite * np.tan(theta_w.m_as("rad"))
        ).to("mm")

    y_halb = _halb(blende.halb_y)
    z_halb = _halb(blende.z_halb)
    d_bohrung = kammer.ports[gegenueber].bohrung_d.to("mm")
    r_b = d_bohrung.magnitude / 2.0
    y, z = y_halb.magnitude, z_halb.magnitude

    if blende.form == "kreis":
        a_sicht = np.pi * y**2
        a_schnitt = np.pi * min(r_b, y) ** 2
    else:
        # Kreis geschnitten mit dem Rechteck 2y x 2z, streifenweise laengs y.
        grenze = min(r_b, y)
        ys = np.linspace(-grenze, grenze, n)
        halbsehne = np.sqrt(np.maximum(r_b**2 - ys**2, 0.0))
        a_sicht = 4.0 * y * z
        a_schnitt = float(np.trapezoid(2.0 * np.minimum(halbsehne, z), ys))

    anteil_sichtfeld = float(a_schnitt / a_sicht)
    anteil_bohrung = float(a_schnitt / (np.pi * r_b**2))
    ganz = bool(np.isclose(anteil_bohrung, 1.0, atol=1e-4))

    if ganz:
        befund = (
            f"Bohrung von Port {gegenueber} liegt ganz im Sichtfeld und fuellt "
            f"{100 * anteil_sichtfeld:.0f} % davon; der Rest ist Wand."
        )
    else:
        befund = (
            f"Sichtfeld schneidet die Bohrung von Port {gegenueber}: der Detektor "
            f"sieht {100 * anteil_bohrung:.0f} % ihrer Flaeche, sie fuellt "
            f"{100 * anteil_sichtfeld:.0f} % des Sichtfelds."
        )
    return SichtfeldGegenwand(
        y_halb=y_halb,
        z_halb=z_halb,
        d_bohrung=d_bohrung,
        anteil_sichtfeld=anteil_sichtfeld,
        anteil_bohrung=anteil_bohrung,
        bohrung_ganz_sichtbar=ganz,
        befund=befund,
    )
