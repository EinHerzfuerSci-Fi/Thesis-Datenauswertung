"""Pruefungen der Blendenauslegung (Ziel: Blenden zu gegebener Geometrie).

Eingabe sind Oeffnungswinkel, Mindestdurchmesser und Bauraum; Ergebnis
sind zwei Durchmesser und ein Abstand. Geprueft wird, dass der geforderte
Winkel exakt getroffen wird, dass alle Nebenbedingungen eingehalten sind
und dass das Gate unmoegliche Vorgaben vorab erkennt.
"""

from __future__ import annotations

import numpy as np
import pytest

from optische_auslegung import (
    N_LUFT,
    N_WASSER,
    Q_,
    THETA_HCA,
    THETA_HCA_DATENBLATT,
    THETA_HCA_ODG,
    blendenabstand_fwhm,
    blendenpaar,
    durchmesser_fuer_fwhm,
    etendue_koaxial,
    etendue_referenz,
    gate_blenden,
    halb_winkel,
    snells_gesetz,
    versatz_halbwert,
    winkelantwort,
)

OMEGA = Q_(25.0, "deg")  # Auslegungspunkt, Mitte des Normfensters


# ---------------------------------------------------------------------
# Halbwert-Versatz
# ---------------------------------------------------------------------


def test_versatz_halbwert_liegt_zwischen_den_raendern():
    a, b = 2.0, 3.0
    assert abs(a - b) < versatz_halbwert(a, b) < a + b


def test_versatz_halbwert_ist_homogen_ersten_grades():
    """s_halb(k*r1, k*r2) = k * s_halb(r1, r2) -- Grundlage der Umkehrung."""
    assert versatz_halbwert(3.0, 7.0) == pytest.approx(
        10.0 * versatz_halbwert(0.3, 0.7)
    )


def test_versatz_halbwert_gleiche_kreise():
    """Bei gleichen Radien ist s_halb / r eine reine Zahl."""
    u = versatz_halbwert(1.0, 1.0)
    assert u == pytest.approx(0.807946, abs=1e-6)
    assert versatz_halbwert(5.0, 5.0) == pytest.approx(5.0 * u)


def test_versatz_halbwert_ist_symmetrisch():
    assert versatz_halbwert(2.0, 5.0) == pytest.approx(versatz_halbwert(5.0, 2.0))


# ---------------------------------------------------------------------
# Umrechnung Abstand <-> Durchmesser
# ---------------------------------------------------------------------


@pytest.mark.parametrize("verhaeltnis", [0.25, 0.5, 1.0, 2.0, 4.0])
def test_abstand_und_durchmesser_sind_zueinander_invers(verhaeltnis):
    theta = Q_(16.77, "deg")
    L = Q_(12.0, "mm")
    d1, d2 = durchmesser_fuer_fwhm(theta, L, verhaeltnis)
    assert blendenabstand_fwhm(theta, d1, d2).m_as("mm") == pytest.approx(12.0)


@pytest.mark.parametrize("verhaeltnis", [0.3, 1.0, 3.0])
def test_durchmesser_treffen_den_geforderten_halbwertswinkel(verhaeltnis):
    theta = Q_(16.77, "deg")
    L = Q_(12.0, "mm")
    d1, d2 = durchmesser_fuer_fwhm(theta, L, verhaeltnis)
    a = winkelantwort(d1, d2, L)
    assert a.theta_fwhm.m_as("deg") == pytest.approx(16.77, abs=1e-6)
    assert (d2 / d1).to("dimensionless").magnitude == pytest.approx(verhaeltnis)


def test_blendenabstand_fwhm_gilt_auch_fuer_gleiche_blenden():
    """Anders als blendenabstand(..., 'plateau'), das hier scheitert."""
    d = Q_(3.0, "mm")
    L = blendenabstand_fwhm(Q_(13.63, "deg"), d, d)
    assert L.m_as("mm") == pytest.approx(4.998, abs=1e-3)


# ---------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------


def test_gate_l_min_waechst_linear_mit_d_min():
    g1 = gate_blenden(OMEGA, Q_(1.0, "mm"), Q_(50.0, "mm"))
    g2 = gate_blenden(OMEGA, Q_(2.0, "mm"), Q_(50.0, "mm"))
    assert g2.l_min.m_as("mm") == pytest.approx(2.0 * g1.l_min.m_as("mm"))


def test_gate_verwirft_zu_kleinen_bauraum():
    g = gate_blenden(OMEGA, Q_(3.0, "mm"), Q_(2.0, "mm"))
    assert not g.machbar
    assert "Bauraum reicht nicht" in g.befund


def test_gate_nimmt_ausreichenden_bauraum_an():
    g = gate_blenden(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"))
    assert g.machbar
    assert g.l_min < Q_(12.0, "mm")
    assert g.d_bei_l_max > Q_(2.0, "mm")


def test_gate_l_min_stimmt_mit_der_winkelantwort_ueberein():
    """Am Gate-Rand muss der geforderte Winkel exakt herauskommen."""
    d_min = Q_(2.0, "mm")
    g = gate_blenden(OMEGA, d_min, Q_(50.0, "mm"))
    a = winkelantwort(d_min, d_min, g.l_min)
    assert a.theta_fwhm.m_as("deg") == pytest.approx(g.theta_fwhm_luft.magnitude)


def test_gate_theta_max_stimmt_mit_der_winkelantwort_ueberein():
    """Die geschlossene Gate-Formel gegen die tatsaechliche Antwort."""
    for omega in (20.0, 25.0, 30.0):
        g = gate_blenden(Q_(omega, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"))
        d1, d2 = durchmesser_fuer_fwhm(g.theta_fwhm_luft, Q_(12.0, "mm"), 1.0)
        a = winkelantwort(d1, d2, Q_(12.0, "mm"))
        assert a.theta_max.m_as("deg") == pytest.approx(
            g.theta_max_luft.magnitude, abs=1e-6
        )


def test_gate_meldet_dass_gleiche_blenden_oben_nicht_mehr_begrenzen():
    """Ueber Omega = 25.2 deg uebersteigt theta_max den Sensorkegel.

    Das ist ein Hinweis, kein Ausschluss: ungleiche Blenden fallen
    steiler ab und begrenzen wieder.
    """
    assert gate_blenden(Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm")).machbar
    unten = gate_blenden(Q_(20.0, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"))
    oben = gate_blenden(Q_(30.0, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"))
    assert unten.gleiche_blenden_begrenzen
    assert not oben.gleiche_blenden_begrenzen
    assert oben.machbar  # Bauraum reicht, nur nicht mit gleichen Blenden
    assert "ungleichen Blenden" in oben.befund


# ---------------------------------------------------------------------
# Auslegung
# ---------------------------------------------------------------------


@pytest.mark.parametrize("omega", [20.0, 22.0, 25.0, 26.0, 28.0, 30.0])
def test_auslegung_trifft_das_normfenster_ueberall(omega):
    """Das gesamte ISO-Fenster muss erreichbar sein."""
    b = blendenpaar(Q_(omega, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"))
    assert b.gueltig
    assert b.norm.omega_theta.m_as("deg") == pytest.approx(omega, abs=1e-6)


@pytest.mark.parametrize("d_min_mm", [0.5, 1.0, 2.0, 3.0])
def test_auslegung_haelt_den_mindestdurchmesser(d_min_mm):
    d_min = Q_(d_min_mm, "mm")
    b = blendenpaar(OMEGA, d_min, Q_(12.0, "mm"))
    assert b.d1 >= d_min
    assert b.d2 >= d_min


def test_auslegung_haelt_den_bauraum():
    b = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"))
    assert Q_(12.0, "mm") >= b.L


def test_auslegung_nutzt_den_bauraum_aus():
    """Die Etendue waechst quadratisch mit der Baugroesse -- das Optimum
    liegt deshalb immer am Bauraumrand, solange kein d_max greift."""
    b = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"))
    assert b.L.m_as("mm") == pytest.approx(12.0)


def test_auslegung_haelt_den_sensorkegel():
    for omega in (20.0, 25.0, 28.0, 30.0):
        b = blendenpaar(Q_(omega, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"))
        assert b.antwort.theta_max <= THETA_HCA
        assert b.norm.blende_begrenzt


def test_gleiche_blenden_sind_unten_im_fenster_optimal():
    """Bis der Sensorkegel bindet, ist d1 = d2 die beste Wahl.

    Bemerkenswert, weil die frueher benutzte Plateau-Konvention genau
    diesen Fall als Fehler zurueckwies.
    """
    b = blendenpaar(Q_(22.0, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"))
    assert b.verhaeltnis == pytest.approx(1.0, abs=0.02)
    assert b.d1.m_as("mm") == pytest.approx(b.d2.m_as("mm"), rel=0.02)


def test_der_sensorkegel_entscheidet_ueber_das_obere_normfenster():
    """Bei welchem Kegelwinkel die Auslegung auf ungleiche Blenden ausweicht.

    Mit den 37 Grad aus dem Datenblatt bindet der Sensorkegel schon bei
    Omega = 30 Grad, und das Optimum wandert weg von gleichen Blenden.
    Mit den gewaehlten 40 Grad aus dem ODG bindet er dort noch nicht --
    deshalb ist die Wahl des Kegelwinkels eine Auslegungsentscheidung
    und keine Formalie.
    """
    eng = blendenpaar(
        Q_(30.0, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"),
        theta_hca=THETA_HCA_DATENBLATT,
    )
    assert eng.gueltig
    assert eng.verhaeltnis < 0.95
    assert eng.antwort.theta_max <= THETA_HCA_DATENBLATT

    weit = blendenpaar(
        Q_(30.0, "deg"), Q_(2.0, "mm"), Q_(12.0, "mm"), theta_hca=THETA_HCA_ODG
    )
    assert weit.gueltig
    assert weit.verhaeltnis == pytest.approx(1.09, abs=0.05)
    assert weit.G > eng.G


def test_etendue_skaliert_quadratisch_mit_dem_bauraum():
    """Doppelter Bauraum bei gleichem Winkel: vierfache Etendue."""
    klein = blendenpaar(Q_(22.0, "deg"), Q_(1.0, "mm"), Q_(6.0, "mm"))
    gross = blendenpaar(Q_(22.0, "deg"), Q_(1.0, "mm"), Q_(12.0, "mm"))
    assert pytest.approx(4.0, rel=1e-3) == gross.G / klein.G
    assert gross.verhaeltnis == pytest.approx(klein.verhaeltnis, rel=1e-3)


def test_festes_verhaeltnis_wird_eingehalten():
    b = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"), verhaeltnis=0.5)
    assert (b.d2 / b.d1).to("dimensionless").magnitude == pytest.approx(0.5)
    assert b.norm.omega_theta.m_as("deg") == pytest.approx(25.0, abs=1e-6)


def test_d_max_begrenzt_und_skaliert_den_abstand_mit():
    ohne = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"))
    mit = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"), d_max=Q_(5.0, "mm"))
    assert ohne.d1 > Q_(5.0, "mm")
    assert mit.d1 <= Q_(5.0, "mm")
    assert Q_(12.0, "mm") > mit.L  # mitskaliert, damit der Winkel stimmt
    assert mit.norm.omega_theta.m_as("deg") == pytest.approx(25.0, abs=1e-6)
    assert mit.G < ohne.G


def test_raster_rundet_die_durchmesser_und_zieht_den_abstand_nach():
    b = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"), raster=Q_(0.1, "mm"))
    for d in (b.d1, b.d2):
        assert d.m_as("mm") * 10 == pytest.approx(round(d.m_as("mm") * 10))
    # Trotz gerundeter Durchmesser muss der Winkel exakt stimmen.
    assert b.norm.omega_theta.m_as("deg") == pytest.approx(25.0, abs=1e-6)
    assert Q_(12.0, "mm") >= b.L


def test_unmoegliche_vorgabe_scheitert_mit_begruendung():
    with pytest.raises(ValueError, match="Bauraum reicht nicht"):
        blendenpaar(OMEGA, Q_(10.0, "mm"), Q_(2.0, "mm"))


def test_etendue_entspricht_der_exakten_koaxialen_form():
    b = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"))
    erwartet = etendue_koaxial(b.d1 / 2, b.d2 / 2, b.L)
    assert b.G.m_as("mm**2") == pytest.approx(erwartet.m_as("mm**2"))


def test_auslegungswinkel_stimmt_mit_snellius_ueberein():
    """Ringschluss Norm -> Luft -> Geometrie -> Wasser -> Norm."""
    b = blendenpaar(OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"))
    theta_luft = snells_gesetz(halb_winkel(OMEGA), N_WASSER, N_LUFT)
    assert b.antwort.theta_fwhm.m_as("deg") == pytest.approx(
        theta_luft.m_as("deg"), abs=1e-6
    )


def test_brechzahl_wirkt_auf_die_geometrie():
    """Ohne Brechung waeren die Blenden enger -- der Kegel wird beim
    Austritt aus dem Wasser aufgeweitet."""
    mit = blendenpaar(OMEGA, Q_(1.0, "mm"), Q_(12.0, "mm"))
    ohne = blendenpaar(OMEGA, Q_(1.0, "mm"), Q_(12.0, "mm"), n_wasser=1.0)
    assert mit.d1 > ohne.d1
    assert np.isclose(
        mit.antwort.theta_fwhm.m_as("deg") / ohne.antwort.theta_fwhm.m_as("deg"),
        snells_gesetz(halb_winkel(OMEGA), N_WASSER, N_LUFT).m_as("deg")
        / halb_winkel(OMEGA).m_as("deg"),
        rtol=1e-6,
    )


# ---------------------------------------------------------------------
# Getrennte Grenzen fuer beide Blenden
# ---------------------------------------------------------------------


def test_d1_und_d2_werden_getrennt_begrenzt():
    """Der Chip begrenzt detektorseitig, die Bohrung kammerseitig."""
    b = blendenpaar(
        OMEGA, Q_(1.0, "mm"), Q_(12.0, "mm"),
        d1_max=Q_(2.0, "mm"), d2_max=Q_(8.0, "mm"),
    )
    assert b.d1 <= Q_(2.0, "mm")
    assert b.d2 <= Q_(8.0, "mm")
    assert b.norm.omega_theta.m_as("deg") == pytest.approx(25.0, abs=1e-6)


def test_d_max_bleibt_die_kurzform_fuer_beide():
    beides = blendenpaar(OMEGA, Q_(1.0, "mm"), Q_(12.0, "mm"), d_max=Q_(3.0, "mm"))
    getrennt = blendenpaar(
        OMEGA, Q_(1.0, "mm"), Q_(12.0, "mm"),
        d1_max=Q_(3.0, "mm"), d2_max=Q_(3.0, "mm"),
    )
    assert beides.d1.m_as("mm") == pytest.approx(getrennt.d1.m_as("mm"))
    assert beides.G.m_as("mm**2") == pytest.approx(getrennt.G.m_as("mm**2"))


def test_die_kleinere_grenze_bestimmt_die_baugroesse():
    """Eine weite Bohrung bringt nichts, wenn der Chip klein ist.

    Das Optimum sind gleiche Blenden; ist die detektorseitige auf die
    Chipgroesse gedeckelt, waechst die Etendue mit einer weiteren
    Bohrung nicht mehr mit.
    """
    ergebnisse = [
        blendenpaar(
            OMEGA, Q_(1.0, "mm"), Q_(12.0, "mm"),
            d1_max=Q_(2.0, "mm"), d2_max=Q_(bohrung, "mm"),
        ).G.m_as("mm**2")
        for bohrung in (3.0, 6.0, 12.0)
    ]
    assert ergebnisse[0] == pytest.approx(ergebnisse[1])
    assert ergebnisse[1] == pytest.approx(ergebnisse[2])


def test_etendue_faellt_quadratisch_mit_der_chipgroesse():
    gross = blendenpaar(
        OMEGA, Q_(0.5, "mm"), Q_(12.0, "mm"),
        d1_max=Q_(2.0, "mm"), d2_max=Q_(8.0, "mm"),
    )
    klein = blendenpaar(
        OMEGA, Q_(0.5, "mm"), Q_(12.0, "mm"),
        d1_max=Q_(1.0, "mm"), d2_max=Q_(8.0, "mm"),
    )
    assert (gross.G / klein.G).magnitude == pytest.approx(4.0, rel=1e-3)


def test_durchsatz_k_ist_unabhaengig_von_der_baugroesse():
    """k misst die Winkelauswahl, nicht die Groesse -- bei gleichem
    Oeffnungswinkel und gleichem a_aktiv-Bezug bleibt es konstant."""
    werte = [
        blendenpaar(
            OMEGA, Q_(0.5, "mm"), Q_(12.0, "mm"),
            d1_max=Q_(d, "mm"), d2_max=Q_(8.0, "mm"),
        ).k.magnitude
        for d in (1.0, 2.0, 3.0)
    ]
    assert werte[0] == pytest.approx(werte[1])
    assert werte[1] == pytest.approx(werte[2])


def test_mindestdurchmesser_ueber_der_grenze_scheitert_mit_klartext():
    with pytest.raises(ValueError, match="detektorseitigen Obergrenze"):
        blendenpaar(
            OMEGA, Q_(2.0, "mm"), Q_(12.0, "mm"),
            d1_max=Q_(1.5, "mm"), d2_max=Q_(8.0, "mm"),
        )


def test_a_aktiv_bezieht_k_auf_die_wirkliche_chipflaeche():
    """Ohne a_aktiv bezieht sich k auf die Blende selbst und verschleiert,
    dass der Sensor begrenzt."""
    from optische_auslegung import kreis_flaeche_d

    b = blendenpaar(OMEGA, Q_(1.0, "mm"), Q_(12.0, "mm"), d_max=Q_(8.0, "mm"))
    k_gegen_chip = (
        b.G / etendue_referenz(kreis_flaeche_d(Q_(2.0, "mm")))
    ).to("dimensionless").magnitude
    assert b.k.magnitude < 1.0          # bezogen auf die 8-mm-Blende
    assert k_gegen_chip > 3.5           # bezogen auf den echten Chip


# ---------------------------------------------------------------------
# Festes d1 darf nie skaliert werden (Befund aus der Ueberpruefung)
# ---------------------------------------------------------------------


def test_festes_d1_wird_nie_herunterskaliert():
    """Bei zu knappem Bauraum muss die Auslegung scheitern, nicht das
    Pinhole schrumpfen. Frueher kam hier stillschweigend d1 = 0.746 mm."""
    with pytest.raises(ValueError):
        blendenpaar(
            OMEGA, Q_(0.5, "mm"), Q_(1.0, "mm"),
            d1_fest=Q_(0.9, "mm"), d2_max=Q_(8.0, "mm"),
        )
    b = blendenpaar(
        OMEGA, Q_(0.5, "mm"), Q_(1.3, "mm"),
        d1_fest=Q_(0.9, "mm"), d2_max=Q_(8.0, "mm"),
    )
    assert b.d1.m_as("mm") == pytest.approx(0.9)
    assert Q_(1.3, "mm") >= b.L


def test_blenden_feld_verwirft_statt_zu_skalieren_bei_festem_d1():
    from optische_auslegung import blenden_feld

    f = blenden_feld(
        Q_(np.array([25.0]), "deg"), np.array([1.0, 3.0]),
        Q_(0.5, "mm"), Q_(1.3, "mm"), d1_fest=Q_(0.9, "mm"),
    )
    assert f.gueltig[0, 0]
    assert f.d1.magnitude[0, 0] == pytest.approx(0.9)
    assert not f.gueltig[1, 0]
    assert np.isnan(f.L.magnitude[1, 0])
