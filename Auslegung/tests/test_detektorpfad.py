"""Pruefungen des Detektorpfads: Kreis- und Schlitzblende, Boden und Decke.

Kammer wie im Arbeitsheft: 16.8 mm Mitte -> Luftseite, 3 mm PMMA,
15 mm Hoehe, Pinhole 0.9 mm, Strahl 2.5 mm.
"""

from __future__ import annotations

import numpy as np
import pytest

from einheiten import Q_
from messkammer import (
    Kammer,
    Modus,
    Port,
    boden_decke_sichtbar,
    detektorpfad,
    kreisblende,
    pfad,
    schlitz_auslegen,
    schlitzblende,
    sichtfeld_gegenwand,
    winkelantwort_laengs,
)
from optische_auslegung import (
    D_PINHOLE_TCS3448,
    N_PMMA,
    NORM_FENSTER_NEPHELOMETRIE,
    winkelantwort,
)

OMEGA = Q_(25.0, "deg")
D_STRAHL = Q_(2.5, "mm")


def _port(name, d, dp=None):
    return Port(name, (1.0, 0.0, 0.0), Q_(d, "mm"), Q_(80.0, "mm"),
                Q_(3.0, "mm"), Q_(0.0, "mm"), dp)


@pytest.fixture
def kammer():
    return Kammer(
        breite=Q_(27.6, "mm"), tiefe=Q_(27.6, "mm"), hoehe=Q_(15.0, "mm"),
        ports={"A": _port("A", 8.0, D_PINHOLE_TCS3448), "B": _port("B", 8.0),
               "C": _port("C", 6.0)},
        n_fenster=N_PMMA,
    )


@pytest.fixture
def heute():
    return kreisblende(Q_(1.0, "mm"), Q_(1.41, "mm"))


# ---------------------------------------------------------------------
# Winkelantwort laengs des Strahls
# ---------------------------------------------------------------------


def test_laengsantwort_der_kreisblende_stimmt_mit_winkelantwort(heute):
    """Das Sehnenintegral muss die geschlossene Kreis-Kreis-Rechnung treffen."""
    fwhm, tmax = winkelantwort_laengs(heute, D_PINHOLE_TCS3448)
    ref = winkelantwort(D_PINHOLE_TCS3448, Q_(1.0, "mm"), Q_(1.41, "mm"))
    assert fwhm.m_as("deg") == pytest.approx(ref.theta_fwhm.m_as("deg"), abs=0.01)
    assert tmax.m_as("deg") == pytest.approx(ref.theta_max.m_as("deg"), abs=1e-6)


@pytest.mark.parametrize("L", [2.0, 4.0, 8.0, 12.0])
def test_schlitz_haelt_den_oeffnungswinkel(kammer, L):
    """a = L tan(theta_fwhm) ist exakt: Pinholebild mittig auf der Kante."""
    s = schlitz_auslegen(kammer, OMEGA, Q_(L, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    d = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448)
    assert d.omega_theta.m_as("deg") == pytest.approx(25.0, abs=0.02)


def test_schlitzbreite_beruehrt_den_oeffnungswinkel_nicht(kammer):
    """Nur die Neigung laengs des Strahls aendert den Streuwinkel."""
    L = Q_(4.0, "mm")
    schmal = schlitzblende(Q_(2.41, "mm"), Q_(1.0, "mm"), L)
    breit = schlitzblende(Q_(2.41, "mm"), Q_(3.0, "mm"), L)
    f1, _ = winkelantwort_laengs(schmal, D_PINHOLE_TCS3448)
    f2, _ = winkelantwort_laengs(breit, D_PINHOLE_TCS3448)
    assert f1.m_as("deg") == pytest.approx(f2.m_as("deg"), abs=0.01)


def test_verdrehter_schlitz_verfehlt_den_oeffnungswinkel(kammer):
    """Um 90 Grad verdreht schneidet der Schlitz genau die falsche Richtung."""
    s = schlitz_auslegen(kammer, OMEGA, Q_(4.0, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    verdreht = schlitzblende(2 * s.halb_z, 2 * s.halb_y, s.L)
    d = detektorpfad(kammer, verdreht, D_STRAHL, D_PINHOLE_TCS3448)
    assert d.omega_theta.m_as("deg") < 22.0


# ---------------------------------------------------------------------
# Strahlverfolgung
# ---------------------------------------------------------------------


def test_kreisblende_reproduziert_die_etendue(kammer, heute):
    from optische_auslegung import etendue_koaxial

    d = detektorpfad(kammer, heute, D_STRAHL, D_PINHOLE_TCS3448)
    g = etendue_koaxial(Q_(0.45, "mm"), Q_(0.5, "mm"), Q_(1.41, "mm"))
    assert d.g.m_as("mm**2") == pytest.approx(g.m_as("mm**2"), rel=3e-3)


def test_heutige_blende_sieht_boden_und_decke(kammer, heute):
    d = detektorpfad(kammer, heute, D_STRAHL, D_PINHOLE_TCS3448)
    assert 0.10 < d.anteil_boden_decke < 0.20
    assert d.z_wand > kammer.hoehe / 2


@pytest.mark.parametrize("L", [4.0, 8.0, 12.0])
def test_schlitz_haelt_boden_und_decke_frei(kammer, L):
    s = schlitz_auslegen(kammer, OMEGA, Q_(L, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    d = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448)
    assert d.anteil_boden_decke == 0.0
    assert d.z_wand < kammer.hoehe / 2


def test_schlitz_fuellt_das_sichtfeld_besser(kammer, heute):
    a = detektorpfad(kammer, heute, D_STRAHL, D_PINHOLE_TCS3448)
    s = schlitz_auslegen(kammer, OMEGA, Q_(8.0, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    b = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448)
    assert b.fuellgrad > 1.5 * a.fuellgrad
    assert b.g < a.g


def test_signal_faellt_etwa_mit_dem_abstand(kammer, heute):
    """Signal ~ 1/(L + D): das Pinhole weiter weg sieht den Strahl kleiner."""
    D = 3.0 / N_PMMA + 13.8 / 1.333
    ref = detektorpfad(kammer, heute, D_STRAHL, D_PINHOLE_TCS3448).g_ell_eff
    for L in (4.0, 8.0, 12.0):
        s = schlitz_auslegen(kammer, OMEGA, Q_(L, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
        sig = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448).g_ell_eff
        erwartet = (1.41 + D) / (L + D)
        assert (sig / ref).magnitude == pytest.approx(erwartet, rel=0.05)


def test_schmalerer_schlitz_als_noetig_kostet_signal(kammer):
    s = schlitz_auslegen(kammer, OMEGA, Q_(8.0, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    zu_schmal = s._replace(halb_z=s.halb_z * 0.5)
    voll = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448).g_ell_eff
    knapp = detektorpfad(kammer, zu_schmal, D_STRAHL, D_PINHOLE_TCS3448).g_ell_eff
    assert knapp < 0.95 * voll


def test_breiterer_schlitz_bringt_kein_signal(kammer):
    """Breiter als ausgelegt sieht nur zusaetzliches dunkles Wasser."""
    s = schlitz_auslegen(kammer, OMEGA, Q_(8.0, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    breit = s._replace(halb_z=s.halb_z * 1.5)
    a = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448)
    b = detektorpfad(kammer, breit, D_STRAHL, D_PINHOLE_TCS3448)
    assert (b.g_ell_eff / a.g_ell_eff).magnitude == pytest.approx(1.0, abs=0.02)
    assert b.fuellgrad < a.fuellgrad


def test_fertigungspruefungen(kammer):
    s = schlitz_auslegen(kammer, OMEGA, Q_(20.0, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    d = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448, d_min=Q_(1.0, "mm"))
    assert not d.ok_bohrung            # 12 mm lang passt nicht in 8 mm Bohrung
    assert d.ok_d_min
    eng = detektorpfad(kammer, s, D_STRAHL, D_PINHOLE_TCS3448, d_min=Q_(5.0, "mm"))
    assert not eng.ok_d_min


# ---------------------------------------------------------------------
# Analytische Pruefung in pfad()
# ---------------------------------------------------------------------


def test_analytischer_rand_stimmt_mit_der_strahlverfolgung(kammer, heute):
    from optische_auslegung import Q_ as Q

    d = detektorpfad(kammer, heute, D_STRAHL, D_PINHOLE_TCS3448)
    bd = boden_decke_sichtbar(kammer, Q(0.5, "mm"), d.theta_max)
    assert bd.z_wand.m_as("mm") == pytest.approx(d.z_wand.m_as("mm"), rel=0.02)
    assert bd.sichtbar


def test_pfad_meldet_boden_und_decke_als_gueteangabe(kammer):
    m = Modus("Truebung", "C", Q_(860, "nm"), Q_(90, "deg"),
              fenster=NORM_FENSTER_NEPHELOMETRIE, norm_winkel=True)
    p = pfad(kammer, m, OMEGA, Q_(1.0, "mm"), D_STRAHL)
    assert p.boden_decke.sichtbar
    assert p.gueltig  # Gueteangabe, kein Ausschluss
    assert "Boden und Decke" in p.boden_decke.befund


def test_hoehere_kammer_haelt_boden_und_decke_frei(kammer):
    hoch = kammer._replace(hoehe=Q_(40.0, "mm"))
    bd = boden_decke_sichtbar(hoch, Q_(0.5, "mm"), Q_(33.9, "deg"))
    assert not bd.sichtbar
    assert bd.reserve > 1.0
    assert np.isfinite(bd.reserve)


# ---------------------------------------------------------------------
# 0-Grad-Pfad: Sichtfeld auf der Wand gegenueber
# ---------------------------------------------------------------------


def test_sichtfeld_an_der_gegenwand_stimmt_mit_boden_und_decke(kammer, heute):
    """Dieselbe Randstrahlrechnung, einmal je Richtung."""
    s = sichtfeld_gegenwand(kammer, heute, D_PINHOLE_TCS3448)
    _, th_max = winkelantwort_laengs(heute, D_PINHOLE_TCS3448)
    bd = boden_decke_sichtbar(kammer, heute.halb_y, th_max)
    assert s.z_halb.m_as("mm") == pytest.approx(bd.z_wand.m_as("mm"))
    assert s.y_halb.m_as("mm") == pytest.approx(s.z_halb.m_as("mm"))


def test_kreisblende_sieht_die_bohrung_ganz_und_viel_wand(kammer, heute):
    s = sichtfeld_gegenwand(kammer, heute, D_PINHOLE_TCS3448)
    assert s.bohrung_ganz_sichtbar
    assert s.anteil_bohrung == pytest.approx(1.0)
    r_b = s.d_bohrung.m_as("mm") / 2.0
    assert s.anteil_sichtfeld == pytest.approx((r_b / s.y_halb.m_as("mm")) ** 2)
    assert s.anteil_sichtfeld < 0.2


def test_schlitz_verengt_das_sichtfeld_in_der_hoehe(kammer, heute):
    schlitz = schlitz_auslegen(kammer, OMEGA, Q_(4.0, "mm"), D_STRAHL, D_PINHOLE_TCS3448)
    kreis = sichtfeld_gegenwand(kammer, heute, D_PINHOLE_TCS3448)
    s = sichtfeld_gegenwand(kammer, schlitz, D_PINHOLE_TCS3448)
    assert s.z_halb < kreis.z_halb
    assert s.z_halb < s.y_halb
    # Die Bohrung fuellt das schmalere Sichtfeld besser, wird dafuer aber
    # nicht mehr ganz gesehen.
    assert s.anteil_sichtfeld > kreis.anteil_sichtfeld
    assert 0.0 < s.anteil_bohrung <= 1.0


def test_weite_bohrung_fuellt_das_sichtfeld(kammer, heute):
    weit = kammer._replace(
        ports=dict(kammer.ports, B=kammer.ports["B"]._replace(bohrung_d=Q_(60.0, "mm")))
    )
    for blende in (
        heute,
        schlitz_auslegen(weit, OMEGA, Q_(4.0, "mm"), D_STRAHL, D_PINHOLE_TCS3448),
    ):
        s = sichtfeld_gegenwand(weit, blende, D_PINHOLE_TCS3448)
        assert s.anteil_sichtfeld == pytest.approx(1.0, abs=1e-3)
        assert not s.bohrung_ganz_sichtbar
