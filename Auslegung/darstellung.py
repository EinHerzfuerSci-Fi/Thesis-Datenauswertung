r"""Darstellung der Auslegungsergebnisse: LaTeX-Tabellen und Feldplots.

Diese Helfer standen bisher als Zellen im Wasserstrom-Arbeitsheft. Weil
die Messkammer dieselben braucht -- und ein Arbeitsheft nicht aus einem
anderen importieren kann -- liegen sie jetzt hier.

Die Feldplots arbeiten gegen ein schmales Protokoll statt gegen einen
bestimmten Ergebnistyp: zwei Gitterachsen, ein Farbfeld, eine
Gueltigkeitsmaske. Damit zeichnet dieselbe Funktion das Auslegungsfeld
des Wendelkanals und das der Messkammer.

Die Registry kommt aus :mod:`einheiten`. Wer pint-pandas benutzt, muss
vorher ``einheiten.als_anwendungsregistry()`` aufrufen.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from pint import Quantity

from einheiten import ureg

__all__ = [
    "LATEX_TEXTBREITE_PT",
    "SYMBOLE",
    "figur_groesse",
    "maskiert",
    "nach_latex",
    "nette_stufen",
    "plot_feld",
    "spaltenkopf",
    "stil_anwenden",
]


# =====================================================================
# Stil und Abbildungsgroesse
# =====================================================================

# \the\textwidth aus dem Dokument.
LATEX_TEXTBREITE_PT = 345.0


def stil_anwenden() -> bool:
    """Den gemeinsamen Plotstil anwenden, falls ``thesisplot`` erreichbar ist.

    ``thesisplot`` ist ein Workspace-Mitglied mit Projektwurzel ``src``;
    das Paket selbst liegt in ``src/thesisplot``. Ist es nicht
    installiert, wird ohne Stil weitergezeichnet statt den ganzen Lauf
    scheitern zu lassen -- die Rechnung haengt nicht daran.

    Der Stil setzt ``text.usetex``, das Zeichnen ruft also LaTeX auf.

    :return: ``True``, wenn der Stil gesetzt wurde.
    """
    try:
        import thesisplot
    except ModuleNotFoundError:
        return False
    thesisplot.apply_style()
    return True


def figur_groesse(
    breite_pt: float = LATEX_TEXTBREITE_PT,
    anteil: float = 1.0,
    teilbilder: tuple[int, int] = (1, 1),
) -> tuple[float, float]:
    """Abbildungsgroesse in Zoll aus der LaTeX-Textbreite.

    Hier noch einmal statt aus ``thesisplot`` importiert, damit die
    Darstellung ohne dieses Paket auskommt. Hoehe ueber den goldenen
    Schnitt.

    :param breite_pt: Textbreite des Dokuments in Punkt.
    :param anteil: Bruchteil der Textbreite.
    :param teilbilder: ``(Zeilen, Spalten)`` bei mehreren Teilbildern.
    :return: ``(Breite, Hoehe)`` in Zoll.
    """
    zoll_je_pt = 1.0 / 72.27
    breite_zoll = breite_pt * anteil * zoll_je_pt
    goldener_schnitt = (5.0**0.5 - 1.0) / 2.0
    return breite_zoll, breite_zoll * goldener_schnitt * (
        teilbilder[0] / teilbilder[1]
    )


# =====================================================================
# Formelzeichen
# =====================================================================

# Variablennamen gehoeren in den Code, Formelzeichen in die Arbeit.
SYMBOLE: dict[str, str] = {
    # Wendelkanal
    "n": r"$n$",
    "d_kanal": r"$d$",
    "r_wendel": r"$R$",
    "r_d": r"$R/d$",
    "l_kanal": r"$L_\mathrm{Kanal}$",
    "l_reflexion": r"$L_b$",
    "h_wendel": r"$h$",
    "v_zelle": r"$V_\mathrm{Zelle}$",
    "v_punkt": r"$\dot V$",
    "tau": r"$\tau$",
    "tau_fix": r"$\tau_\mathrm{fix}$",
    "transmission": r"$T$",
    # Messkammer und Optik
    "omega": r"$\Omega_\theta$",
    "omega_soll": r"$\Omega_\theta$",
    "d1": r"$d_1$",
    "d2": r"$d_2$",
    "verhaeltnis": r"$d_2/d_1$",
    "L": r"$L$",
    "d_min": r"$d_\mathrm{min}$",
    "d_bohrung": r"$d_\mathrm{Bohrung}$",
    "d_strahl": r"$d_\mathrm{Strahl}$",
    "theta_0": r"$\theta_0$",
    "theta_fwhm": r"$\theta_\mathrm{FWHM}$",
    "theta_max": r"$\theta_\mathrm{max}$",
    "G": r"$G$",
    "k": r"$k$",
    "v_streu": r"$V_\mathrm{Streu}$",
    "v_kammer": r"$V_\mathrm{Kammer}$",
    "reserve_strahlende": r"$R_\mathrm{Ende}$",
    "reserve_wand": r"$R_\mathrm{Wand}$",
}


def spaltenkopf(spalte: str, einheit: str | None) -> str:
    """Kopfzelle aus Formelzeichen und siunitx-Einheit.

    pint kann die Einheit direkt als siunitx-Makro ausgeben (``"Lx"``),
    haengt aber eine leere Optionsklammer an -- die faellt hier weg.
    Dimensionslose Spalten bekommen gar keine Einheit; ``"No Unit"``
    setzt ``dequantify()`` fuer Spalten ohne pint-dtype.
    """
    zeichen = SYMBOLE.get(spalte, spalte)
    if einheit in (None, "dimensionless", "No Unit"):
        return zeichen
    makro = format(ureg.Unit(einheit), "~Lx").replace("[]", "")
    return rf"{zeichen} in {makro}"


def nach_latex(
    rahmen: pd.DataFrame,
    datei: str | Path,
    caption: str,
    label: str,
    index_einheit: str | None = None,
    sci_spalten: tuple[str, ...] = ("transmission",),
) -> str:
    r"""Schreibt einen pint-typisierten Rahmen als LaTeX-Tabelle.

    ``dequantify()`` holt die Einheit aus dem dtype in eine zweite
    Kopfzeile -- damit ist sie eine gewoehnliche Spaltenebene und laesst
    sich beschriften, statt nur im dtype zu stecken.

    :param rahmen: DataFrame mit pint-dtypes; der Index wird zur ersten
        Spalte und ueber :data:`SYMBOLE` beschriftet.
    :param datei: Zieldatei. Ein blosser Dateiname landet im
        Verzeichnis ``tabellen`` neben dem Arbeitsheft.
    :param caption: Tabellenunterschrift.
    :param label: LaTeX-Label, ueblicherweise ``tab:...``.
    :param index_einheit: Einheit der Indexspalte. Der Index traegt
        keinen pint-dtype, seine Einheit steht also nirgends im Rahmen
        und muss hier genannt werden -- sonst stuende in der Arbeit
        eine Spalte ``d`` ohne Angabe, ob Millimeter oder Meter.
    :param sci_spalten: Spalten, die als ``\num{}`` in Exponential-
        schreibweise gesetzt werden statt mit ``%.4g``.
    :return: Der erzeugte LaTeX-Quelltext.
    """
    flach = rahmen.pint.dequantify()
    tabelle = flach.copy()
    tabelle.columns = [spaltenkopf(s, e) for s, e in flach.columns]

    # Index in eine Spalte: sonst erzeugt der Indexname eine zweite,
    # ansonsten leere Kopfzeile. Gleich als Text, damit float_format
    # nicht "1.000000" daraus macht -- das greift nur auf Datenspalten.
    name = rahmen.index.name
    tabelle = tabelle.reset_index()
    tabelle[name] = [f"{v:g}" for v in tabelle[name]]
    tabelle = tabelle.rename(columns={name: spaltenkopf(name, index_einheit)})

    # Spaltentyp bewusst "r" und nicht siunitx' "S": S-Spalten wollen
    # jede Kopfzelle in geschweiften Klammern sehen und wuerden die
    # Mathematik oben als Zahl zu parsen versuchen.
    tex = tabelle.to_latex(
        index=False,
        float_format="%.4g",
        formatters={
            SYMBOLE.get(s, s): lambda v: rf"\num{{{v:.3e}}}"
            for s in sci_spalten
            if SYMBOLE.get(s, s) in tabelle.columns
        },
        escape=False,  # Kopfzeile enthaelt absichtlich LaTeX
        column_format="l" + "r" * (len(tabelle.columns) - 1),
        caption=caption,
        label=label,
        position="htbp",
    )

    ziel = Path(datei)
    if not ziel.is_absolute() and ziel.parent == Path():
        ziel = Path.cwd() / "tabellen" / ziel
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(tex, encoding="utf-8")
    return tex


# =====================================================================
# Feldplots
# =====================================================================

# Renard-aehnliche Mantissen: erzeugen ueber Dekaden hinweg lesbare Stufen.
_MANTISSEN = (1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.3, 8.0)


def nette_stufen(lo: float, hi: float) -> np.ndarray:
    """Lesbare, geometrisch gestufte Farbgrenzen im Bereich ``[lo, hi]``.

    ``geomspace`` liefert Werte wie 0.0873 oder 0.1967 -- rechnerisch
    korrekt, aber als Farbskala unlesbar. Diese Funktion rastert
    stattdessen auf eine Renard-aehnliche Reihe, sodass die Beschriftung
    aus runden Zahlen besteht und ueber Dekaden hinweg gleichmaessig
    bleibt.

    :param lo: Untere Bereichsgrenze, > 0.
    :param hi: Obere Bereichsgrenze.
    :return: Aufsteigende Stufenwerte, die ``[lo, hi]`` ueberdecken.
    """
    if lo <= 0.0 or hi <= lo:
        raise ValueError("nette_stufen erwartet 0 < lo < hi.")
    exp_lo = int(np.floor(np.log10(lo)))
    exp_hi = int(np.ceil(np.log10(hi)))
    kandidaten = np.array(
        [m * 10.0**e for e in range(exp_lo, exp_hi + 1) for m in _MANTISSEN]
    )
    innen = kandidaten[(kandidaten >= lo) & (kandidaten <= hi)]
    unten = kandidaten[kandidaten <= lo]
    oben = kandidaten[kandidaten >= hi]
    teile = [innen]
    if unten.size:
        teile.append([unten.max()])
    if oben.size:
        teile.append([oben.min()])
    return np.unique(np.concatenate(teile))


def maskiert(feld: Quantity | np.ndarray, gueltig: np.ndarray) -> np.ndarray:
    """Ungueltige Gitterpunkte auf nan setzen, Gitterform erhalten.

    Filtern statt maskieren wuerde die Gitterform zerstoeren; matplotlib
    stellt nan-Bereiche automatisch als Luecken dar. Gleichbedeutend mit
    ``wendelkanal.maskiert``, hier noch einmal, damit die Darstellung
    nicht vom Hydraulikmodul abhaengt.
    """
    werte = feld.magnitude if hasattr(feld, "magnitude") else feld
    return np.where(gueltig, np.asarray(werte, dtype=float), np.nan)


def plot_feld(
    x: Quantity | np.ndarray,
    y: Quantity | np.ndarray,
    z: Quantity | np.ndarray,
    gueltig: np.ndarray,
    *,
    x_label: str,
    y_label: str,
    z_label: str,
    titel: str = "",
    punkt: tuple[Quantity, Quantity] | None = None,
    isolinien: tuple[float, ...] | None = None,
    stufen: np.ndarray | None = None,
    cmap: str = "viridis",
    ax: Axes | None = None,
) -> Axes:
    """Zeichnet ein Auslegungsfeld gegen ein schmales Protokoll.

    Erwartet zwei Gitterachsen, ein Farbfeld und eine
    Gueltigkeitsmaske -- damit ist die Funktion unabhaengig davon, ob
    das Feld aus :func:`messkammer.auslegungsfeld_kammer` oder aus
    ``wendelkanal.auslegungsfeld`` stammt.

    Ungueltige Punkte werden nicht weggelassen, sondern als Luecke
    gezeichnet: der Rand des zulaessigen Bereichs ist die eigentliche
    Aussage des Bildes, und ein beschnittenes Feld verbirgt ihn.

    :param x: Gitterwerte der waagerechten Achse.
    :param y: Gitterwerte der senkrechten Achse.
    :param z: Farbfeld, gleiche Form wie ``x`` und ``y``.
    :param gueltig: Boolesche Maske gleicher Form.
    :param punkt: Auslegungspunkt als ``(x, y)``, wird markiert.
    :param isolinien: Werte, bei denen zusaetzlich Linien gezogen werden.
    :param stufen: Farbgrenzen; ``None`` waehlt lesbare Stufen ueber den
        tatsaechlichen Wertebereich (siehe :func:`nette_stufen`).
    :return: Die benutzte Achse.
    """
    if ax is None:
        _, ax = plt.subplots()

    xm = x.magnitude if hasattr(x, "magnitude") else np.asarray(x)
    ym = y.magnitude if hasattr(y, "magnitude") else np.asarray(y)
    zm = maskiert(z, gueltig)

    endlich = zm[np.isfinite(zm)]
    if endlich.size == 0:
        ax.text(0.5, 0.5, "kein zulaessiger Punkt", ha="center", transform=ax.transAxes)
        ax.set(xlabel=x_label, ylabel=y_label, title=titel)
        return ax

    if stufen is None:
        lo, hi = float(endlich.min()), float(endlich.max())
        if np.isclose(lo, hi):
            # Konstantes Feld: kein Verlauf zu zeigen. Statt zu scheitern
            # ein schmales Band um den Wert legen und ihn beschriften --
            # dass die Groesse ueber das Gitter nicht variiert, ist selbst
            # eine Aussage.
            mitte = lo if lo != 0.0 else 1.0
            stufen = np.linspace(mitte * 0.99, mitte * 1.01, 3)
            titel = f"{titel} (konstant {lo:.4g})" if titel else f"konstant {lo:.4g}"
        elif lo > 0:
            stufen = nette_stufen(lo, hi)
        else:
            stufen = np.linspace(lo, hi, 10)

    bild = ax.contourf(xm, ym, zm, levels=stufen, cmap=cmap, extend="both")
    leiste = ax.figure.colorbar(bild, ax=ax)
    leiste.set_label(z_label)

    if isolinien:
        linien = ax.contour(xm, ym, zm, levels=list(isolinien), colors="white",
                            linewidths=0.8)
        ax.clabel(linien, inline=True, fontsize="x-small", fmt="%g")

    # Rand des zulaessigen Bereichs als eigene Linie, damit er auch dort
    # sichtbar ist, wo die Farbskala flach verlaeuft.
    ax.contour(xm, ym, gueltig.astype(float), levels=[0.5], colors="crimson",
               linewidths=1.2, linestyles="--")

    if punkt is not None:
        px, py = punkt
        ax.plot(
            px.magnitude if hasattr(px, "magnitude") else px,
            py.magnitude if hasattr(py, "magnitude") else py,
            marker="o", markersize=7, markerfacecolor="none",
            markeredgecolor="crimson", markeredgewidth=1.6, linestyle="none",
        )

    ax.set(xlabel=x_label, ylabel=y_label, title=titel)
    return ax
