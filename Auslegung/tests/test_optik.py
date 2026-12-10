"""Pruefungen der optischen Primitive.

Die Referenzwerte sind unabhaengig mit reinem numpy nachgerechnet, nicht
aus dem Modul uebernommen -- sonst pruefte der Test nur, dass sich das
Modul nicht aendert, statt dass es richtig rechnet.
"""

from __future__ import annotations

import numpy as np
import pytest

from optische_auslegung import (
    N_GLAS,
    N_LUFT,
    N_WASSER,
    NORM_VOLLWINKEL_WASSER,
    Q_,
    THETA_HCA,
    THETA_HCA_DATENBLATT,
    THETA_HCA_ODG,
    blendenabstand,
    etendue_contour,
    etendue_koaxial,
    etendue_qmc,
    etendue_referenz,
    fenster_transmission,
    fresnel_R,
    halb_winkel,
    k_max,
    kreis_flaeche_d,
    raumwinkel,
    snells_gesetz,
    voll_winkel,
    winkel_aequivalent,
)

ACHSE = [0.0, 0.0, 1.0]


# ---------------------------------------------------------------------
# Winkelkonvention
# ---------------------------------------------------------------------


def test_halb_und_voll_winkel_sind_invers():
    for grad in (12.5, 25.0, 31.7):
        voll = Q_(grad, "deg")
        assert voll_winkel(halb_winkel(voll)).m_as("deg") == pytest.approx(grad)


def test_norm_vollwinkel_halbiert_auf_12_5_grad():
    assert halb_winkel(NORM_VOLLWINKEL_WASSER).m_as("deg") == pytest.approx(12.5)


# ---------------------------------------------------------------------
# Brechung
# ---------------------------------------------------------------------


def test_snellius_weitet_den_kegel_beim_austritt_auf():
    """12.5 Grad im Wasser werden in Luft zu 16.769 Grad."""
    th_w = Q_(12.5, "deg")
    th_a = snells_gesetz(th_w, N_WASSER, N_LUFT)
    assert th_a.m_as("deg") == pytest.approx(16.769, abs=1e-3)
    # von Hand: arcsin(1.333 * sin(12.5 deg))
    erwartet = np.degrees(np.arcsin(1.333 * np.sin(np.radians(12.5))))
    assert th_a.m_as("deg") == pytest.approx(erwartet)


def test_snellius_rueckrichtung_reproduziert_den_normwinkel():
    th_w = Q_(12.5, "deg")
    th_a = snells_gesetz(th_w, N_WASSER, N_LUFT)
    zurueck = snells_gesetz(th_a, N_LUFT, N_WASSER)
    assert zurueck.m_as("deg") == pytest.approx(12.5, abs=1e-9)


def test_snellius_meldet_totalreflexion():
    with pytest.raises(ValueError, match="Totalreflexion"):
        snells_gesetz(Q_(60.0, "deg"), N_WASSER, N_LUFT)


# ---------------------------------------------------------------------
# Blendenabstand
# ---------------------------------------------------------------------


def test_blendenabstand_beide_konventionen():
    th_a = snells_gesetz(Q_(12.5, "deg"), N_WASSER, N_LUFT)
    d1, d2 = Q_(2.0, "mm"), Q_(4.0, "mm")

    plateau = blendenabstand(th_a, d1, d2, "plateau")
    randstrahl = blendenabstand(th_a, d1, d2, "randstrahl")

    # |d2-d1| / (2 tan(16.769 deg))  bzw.  (d1+d2) / (2 tan(...))
    assert plateau.m_as("mm") == pytest.approx(3.3186, abs=1e-3)
    assert randstrahl.m_as("mm") == pytest.approx(9.9559, abs=1e-3)
    assert randstrahl > plateau


def test_plateau_scheitert_bei_gleichen_blenden():
    """Gleiche Blenden haben kein Plateau -- das muss sauber scheitern."""
    th_a = snells_gesetz(Q_(12.5, "deg"), N_WASSER, N_LUFT)
    d = Q_(2.0, "mm")
    with pytest.raises(ValueError, match="kein Plateau"):
        blendenabstand(th_a, d, d, "plateau")


def test_unbekannte_konvention_scheitert():
    th_a = snells_gesetz(Q_(12.5, "deg"), N_WASSER, N_LUFT)
    with pytest.raises(ValueError, match="Unbekannte Konvention"):
        blendenabstand(th_a, Q_(2.0, "mm"), Q_(4.0, "mm"), "irgendwas")


# ---------------------------------------------------------------------
# Etendue: die drei Fassungen muessen dasselbe liefern
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("r1_mm", "r2_mm", "d_mm"),
    [(2.5, 3.0, 10.0), (1.0, 1.0, 6.64), (0.5, 4.0, 20.0), (3.0, 3.0, 3.0)],
)
def test_etendue_fassungen_stimmen_ueberein(r1_mm, r2_mm, d_mm):
    """Kontur- und QMC-Integral gegen die geschlossene koaxiale Form.

    Die geschlossene Form gilt nur koaxial und parallel; genau dort sind
    die numerischen Fassungen validierbar. Stimmen sie hier, darf man
    ihnen auch im verkippten Fall trauen, wo keine Referenz existiert.
    """
    r1, r2 = Q_(r1_mm, "mm"), Q_(r2_mm, "mm")
    c1 = Q_(np.array([0.0, 0.0, 0.0]), "mm")
    c2 = Q_(np.array([0.0, 0.0, d_mm]), "mm")

    exakt = etendue_koaxial(r1, r2, Q_(d_mm, "mm")).m_as("mm**2")
    kontur = etendue_contour(c1, ACHSE, r1, c2, ACHSE, r2).m_as("mm**2")
    qmc = etendue_qmc(c1, ACHSE, r1, c2, ACHSE, r2).m_as("mm**2")

    assert kontur == pytest.approx(exakt, rel=1e-9)
    assert qmc == pytest.approx(exakt, rel=1e-3)


def test_fernfeldnaeherung_bricht_bei_kurzem_abstand_zusammen():
    """A1*A2/L**2 gilt nur fuer L >> d -- der Beleg fuer den Modellfehler.

    Bei L = 6.64 mm gegenueber 2 mm Blenden liegt die Naeherung noch
    knapp daneben, bei L = 1.66 mm gegenueber 5 und 6 mm Blenden um
    Faktor 5. Genau dieser Bereich wurde in der alten Auslegungsschleife
    durchfahren.
    """

    def naeherung(d1, d2, L):
        return (kreis_flaeche_d(d1) * kreis_flaeche_d(d2) / L**2).m_as("mm**2")

    weit = naeherung(Q_(2.0, "mm"), Q_(2.0, "mm"), Q_(6.6373, "mm"))
    weit_exakt = etendue_koaxial(Q_(1.0, "mm"), Q_(1.0, "mm"), Q_(6.6373, "mm"))
    assert weit / weit_exakt.m_as("mm**2") == pytest.approx(1.045, abs=0.01)

    eng = naeherung(Q_(5.0, "mm"), Q_(6.0, "mm"), Q_(1.66, "mm"))
    eng_exakt = etendue_koaxial(Q_(2.5, "mm"), Q_(3.0, "mm"), Q_(1.66, "mm"))
    assert eng / eng_exakt.m_as("mm**2") > 5.0


# ---------------------------------------------------------------------
# Raumwinkel und Durchsatz
# ---------------------------------------------------------------------


def test_raumwinkel_halbkugel():
    assert raumwinkel(Q_(90.0, "deg")).m_as("sr") == pytest.approx(2 * np.pi)


def test_k_max_referenzwert():
    """Omega(16.769 deg) / Omega(hca), unabhaengig nachgerechnet.

    Der Wert haengt am gewaehlten Kegelwinkel: 0.2112 bei 37 Grad,
    0.1818 bei den gewaehlten 40 Grad.
    """
    th_a = snells_gesetz(Q_(12.5, "deg"), N_WASSER, N_LUFT)
    erwartet = (1 - np.cos(th_a.m_as("rad"))) / (
        1 - np.cos(THETA_HCA.m_as("rad"))
    )
    assert k_max(th_a).magnitude == pytest.approx(erwartet)
    assert k_max(th_a, THETA_HCA_DATENBLATT).magnitude == pytest.approx(
        0.2112, abs=1e-4
    )
    assert k_max(th_a, THETA_HCA_ODG).magnitude == pytest.approx(0.1818, abs=1e-4)


def test_k_max_ist_eins_wenn_kegel_dem_sensor_entspricht():
    assert k_max(THETA_HCA).magnitude == pytest.approx(1.0)


def test_etendue_referenz():
    """G0 = A * 2 pi (1 - cos hca), gegen den gewaehlten Kegelwinkel."""
    a1 = kreis_flaeche_d(Q_(2.0, "mm"))
    hca = THETA_HCA.m_as("deg")
    erwartet = a1.m_as("m**2") * 2 * np.pi * (1 - np.cos(np.radians(hca)))
    assert etendue_referenz(a1).m_as("m**2*sr") == pytest.approx(erwartet)


def test_beide_quellen_fuer_den_kegelwinkel_sind_dokumentiert():
    """Datenblatt und ODG widersprechen sich; gewaehlt ist der ODG-Wert."""
    assert THETA_HCA_ODG.m_as("deg") == 40.0
    assert THETA_HCA_DATENBLATT.m_as("deg") == 37.0
    assert THETA_HCA == THETA_HCA_ODG


def test_winkel_aequivalent_ist_umkehrung_des_raumwinkels():
    a1 = kreis_flaeche_d(Q_(2.0, "mm"))
    g = a1 * raumwinkel(Q_(20.0, "deg"))
    assert winkel_aequivalent(g, a1).m_as("deg") == pytest.approx(20.0)


def test_winkel_aequivalent_meldet_unphysikalische_etendue():
    """Der Schutz gegen den alten 129-Grad-Fehler.

    Eine Etendue oberhalb der Halbkugel ueber der Bezugsflaeche hat
    keinen aequivalenten Winkel. Frueher lieferte die Rechnung dafuer
    stillschweigend Werte wie 129 Grad.
    """
    a1 = kreis_flaeche_d(Q_(2.0, "mm"))
    zu_gross = a1 * Q_(4.0 * np.pi, "sr")
    with pytest.raises(ValueError, match="Halbkugel"):
        winkel_aequivalent(zu_gross, a1)


# ---------------------------------------------------------------------
# Grenzflaechen
# ---------------------------------------------------------------------


def test_fresnel_senkrechter_einfall():
    assert fresnel_R(N_LUFT, N_GLAS) == pytest.approx(0.042580, abs=1e-6)
    assert fresnel_R(N_GLAS, N_WASSER) == pytest.approx(0.004296, abs=1e-6)


def test_fresnel_ist_nie_negativ_und_richtungsunabhaengig():
    """Die alte Fassung quadrierte nur den Nenner und lieferte -0.0819."""
    for n1, n2 in ((1.0, 1.52), (1.52, 1.0), (1.333, 1.52), (1.0, 1.333)):
        r = fresnel_R(n1, n2)
        assert 0.0 <= r < 1.0
        assert r == pytest.approx(fresnel_R(n2, n1))


def test_fenster_transmission_ist_produkt_beider_grenzflaechen():
    erwartet = (1 - fresnel_R(N_LUFT, N_GLAS)) * (1 - fresnel_R(N_GLAS, N_WASSER))
    assert fenster_transmission() == pytest.approx(erwartet)
    assert 0.9 < fenster_transmission() < 1.0


def test_alter_auslegungslauf_wird_jetzt_als_fehler_erkannt():
    """Regressionsschutz fuer den Befund aus Messkammer_NIR.ipynb, Abschnitt Blendenauslegung.

    Die alte Schleife meldete fuer d1 = 5 mm, d2 = 6 mm, L = 1.66 mm ein
    Durchsatzverhaeltnis k = 8.1 und einen Aequivalenzwinkel von 129 Grad.
    Zwei verschiedene Fehler, die sauber zu trennen sind:

    * 129 Grad ist **unmoeglich** -- ueber einer ebenen Flaeche gibt es
      keinen Winkel jenseits der Halbkugel. Das ist der Naeherungsfehler.
    * k > 1 ist dagegen **moeglich und aussagekraeftig**: es heisst, dass
      die Blenden gar nicht begrenzen. Bei theta_max = 73 Grad gegenueber
      einem Sensorkegel von 40 Grad ist der Sensor die begrenzende
      Blende, die Winkelauswahl findet also gar nicht statt. Eine
      Auslegung muss diesen Fall verwerfen, nicht wegrechnen.
    """
    d1, d2, L = Q_(5.0, "mm"), Q_(6.0, "mm"), Q_(1.66, "mm")
    a1 = kreis_flaeche_d(d1)

    g_naeherung = kreis_flaeche_d(d1) * kreis_flaeche_d(d2) / L**2 * Q_(1.0, "sr")
    assert g_naeherung.m_as("m**2*sr") == pytest.approx(2.016e-4, rel=1e-3)
    with pytest.raises(ValueError, match="Halbkugel"):
        winkel_aequivalent(g_naeherung, a1)

    # Die exakte Form liefert wieder einen gueltigen Winkel ...
    g_exakt = etendue_koaxial(d1 / 2, d2 / 2, L)
    assert winkel_aequivalent(g_exakt, a1).m_as("deg") == pytest.approx(47.3, abs=0.1)

    # ... und einen um Faktor 5 kleineren Lichtleitwert.
    assert g_naeherung / g_exakt > 5.0

    # k > 1 bleibt und ist das eigentliche Urteil: die Blende begrenzt nicht.
    k = (g_exakt / etendue_referenz(a1)).to("dimensionless").magnitude
    assert k > 1.0, "Blende begrenzt nicht -- der Sensorkegel ist die Blende"
