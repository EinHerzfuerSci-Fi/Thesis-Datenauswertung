"""Pruefungen der Winkelantwort und der Normpruefung.

Die Winkelantwort ist die Groesse, auf die ausgelegt wird; ihre beiden
Raender muessen die geschlossenen Formeln reproduzieren, die frueher
einzeln gerechnet wurden, und der Halbwertswinkel dazwischen liegen.
"""

from __future__ import annotations

import numpy as np
import pytest

from optische_auslegung import (
    N_LUFT,
    N_WASSER,
    Q_,
    THETA_HCA,
    blendenabstand,
    norm_pruefung,
    snells_gesetz,
    ueberlapp_flaeche,
    winkelantwort,
)

# ---------------------------------------------------------------------
# Ueberlappflaeche
# ---------------------------------------------------------------------


def test_ueberlapp_volle_ueberdeckung():
    """Liegt der kleinere Kreis ganz im groesseren, zaehlt seine Flaeche."""
    assert ueberlapp_flaeche(2.0, 3.0, 0.0) == pytest.approx(np.pi * 4.0)
    assert ueberlapp_flaeche(2.0, 3.0, 1.0) == pytest.approx(np.pi * 4.0)


def test_ueberlapp_keine_ueberdeckung():
    assert ueberlapp_flaeche(2.0, 3.0, 5.0) == pytest.approx(0.0)
    assert ueberlapp_flaeche(2.0, 3.0, 7.0) == pytest.approx(0.0)


def test_ueberlapp_gleiche_kreise_halber_abstand():
    """Zwei gleiche Kreise mit Mittenabstand r: Referenz aus der Linsenformel."""
    r = 1.0
    erwartet = 2 * r**2 * np.arccos(0.5) - 0.5 * np.sqrt(3.0) * r**2
    assert ueberlapp_flaeche(r, r, r) == pytest.approx(erwartet)


def test_ueberlapp_faellt_monoton():
    s = np.linspace(0.0, 5.0, 200)
    a = ueberlapp_flaeche(2.0, 3.0, s)
    assert np.all(np.diff(a) <= 1e-12)


def test_ueberlapp_mit_einheiten():
    a = ueberlapp_flaeche(Q_(2.0, "mm"), Q_(3.0, "mm"), Q_(0.0, "mm"))
    assert a.m_as("mm**2") == pytest.approx(np.pi * 4.0)


# ---------------------------------------------------------------------
# Winkelantwort
# ---------------------------------------------------------------------


def test_raender_reproduzieren_die_geschlossenen_formeln():
    d1, d2, L = Q_(2.0, "mm"), Q_(4.0, "mm"), Q_(9.9559, "mm")
    a = winkelantwort(d1, d2, L)

    th0 = np.degrees(np.arctan(abs(2.0 - 4.0) / (2 * 9.9559)))
    thmax = np.degrees(np.arctan((2.0 + 4.0) / (2 * 9.9559)))
    assert a.theta_0.m_as("deg") == pytest.approx(th0)
    assert a.theta_max.m_as("deg") == pytest.approx(thmax)


def test_randstrahlwinkel_entspricht_der_randstrahl_konvention():
    """theta_max muss den Winkel reproduzieren, auf den ausgelegt wurde."""
    th_a = snells_gesetz(Q_(12.5, "deg"), N_WASSER, N_LUFT)
    d1, d2 = Q_(2.0, "mm"), Q_(4.0, "mm")
    L = blendenabstand(th_a, d1, d2, "randstrahl")
    assert winkelantwort(d1, d2, L).theta_max.m_as("deg") == pytest.approx(
        th_a.m_as("deg")
    )


def test_plateaugrenze_entspricht_der_plateau_konvention():
    th_a = snells_gesetz(Q_(12.5, "deg"), N_WASSER, N_LUFT)
    d1, d2 = Q_(2.0, "mm"), Q_(4.0, "mm")
    L = blendenabstand(th_a, d1, d2, "plateau")
    assert winkelantwort(d1, d2, L).theta_0.m_as("deg") == pytest.approx(
        th_a.m_as("deg")
    )


def test_halbwertswinkel_liegt_zwischen_den_raendern():
    a = winkelantwort(Q_(2.0, "mm"), Q_(4.0, "mm"), Q_(9.9559, "mm"))
    assert a.theta_0 < a.theta_fwhm < a.theta_max


def test_halbwertswinkel_ist_nicht_das_mittel_der_raender():
    """Die Flanke ist keine Gerade -- deshalb wird sie numerisch gesucht.

    Eine lineare Interpolation zwischen theta_0 und theta_max laege bei
    11.25 Grad, der tatsaechliche Halbwertswinkel bei 10.88 Grad.
    """
    a = winkelantwort(Q_(2.0, "mm"), Q_(4.0, "mm"), Q_(9.9559, "mm"))
    mittel = (a.theta_0 + a.theta_max).m_as("deg") / 2
    assert a.theta_fwhm.m_as("deg") == pytest.approx(10.883, abs=1e-3)
    assert abs(a.theta_fwhm.m_as("deg") - mittel) > 0.3


def test_tau_ist_normiert_und_faellt_auf_null():
    a = winkelantwort(Q_(2.0, "mm"), Q_(4.0, "mm"), Q_(9.9559, "mm"))
    assert a.tau[0] == pytest.approx(1.0)
    assert a.tau[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(a.tau) <= 1e-12)


def test_tau_haelt_das_plateau():
    a = winkelantwort(Q_(2.0, "mm"), Q_(4.0, "mm"), Q_(9.9559, "mm"))
    im_plateau = a.theta <= a.theta_0
    assert np.all(a.tau[im_plateau] == pytest.approx(1.0))


def test_gleiche_blenden_haben_kein_plateau_aber_eine_gueltige_antwort():
    """Wo blendenabstand("plateau") scheitert, rechnet winkelantwort weiter."""
    d = Q_(3.0, "mm")
    a = winkelantwort(d, d, Q_(5.0, "mm"))
    assert a.theta_0.m_as("deg") == pytest.approx(0.0)
    assert a.theta_fwhm > a.theta_0
    assert a.theta_max.m_as("deg") == pytest.approx(
        np.degrees(np.arctan(3.0 / 5.0))
    )


def test_antwort_ist_symmetrisch_in_den_blenden():
    """Welche Blende vorn sitzt, aendert die Winkelantwort nicht."""
    a = winkelantwort(Q_(2.0, "mm"), Q_(4.0, "mm"), Q_(8.0, "mm"))
    b = winkelantwort(Q_(4.0, "mm"), Q_(2.0, "mm"), Q_(8.0, "mm"))
    assert a.theta_fwhm.m_as("deg") == pytest.approx(b.theta_fwhm.m_as("deg"))
    assert a.theta_max.m_as("deg") == pytest.approx(b.theta_max.m_as("deg"))


# ---------------------------------------------------------------------
# Normpruefung
# ---------------------------------------------------------------------


def test_normpruefung_nimmt_gleiche_blenden_an():
    """d1 = d2 = 3 mm bei L = 5 mm liegt im Normfenster.

    Bemerkenswert, weil blendenabstand(..., "plateau") genau diesen Fall
    als Fehler zurueckweist -- die Plateau-Konvention kann ihn nicht
    beschreiben, die Winkelantwort schon.
    """
    n = norm_pruefung(winkelantwort(Q_(3.0, "mm"), Q_(3.0, "mm"), Q_(5.0, "mm")))
    assert n.omega_theta.m_as("deg") == pytest.approx(20.36, abs=0.01)
    assert n.im_fenster
    assert n.blende_begrenzt
    assert n.gueltig


def test_normpruefung_verwirft_zu_engen_kegel():
    """Die alte Randstrahl-Auslegung liegt mit 16.3 Grad unter dem Fenster."""
    th_a = snells_gesetz(Q_(12.5, "deg"), N_WASSER, N_LUFT)
    d1, d2 = Q_(2.0, "mm"), Q_(4.0, "mm")
    L = blendenabstand(th_a, d1, d2, "randstrahl")
    n = norm_pruefung(winkelantwort(d1, d2, L))
    assert n.omega_theta.m_as("deg") == pytest.approx(16.29, abs=0.01)
    assert not n.im_fenster
    assert n.blende_begrenzt  # begrenzen tut sie, nur zu eng
    assert not n.gueltig
    assert "unter dem Normfenster" in n.befund


def test_normpruefung_erkennt_wenn_die_blende_nicht_begrenzt():
    """Der Fall aus der alten Auslegungsschleife."""
    n = norm_pruefung(winkelantwort(Q_(5.0, "mm"), Q_(6.0, "mm"), Q_(1.66, "mm")))
    assert not n.blende_begrenzt
    assert not n.gueltig
    assert "begrenzt nicht" in n.befund


def test_normpruefung_rechnet_konsequent_ins_wasser():
    """Die Winkel im Wasser muessen kleiner sein als in Luft."""
    a = winkelantwort(Q_(3.0, "mm"), Q_(3.0, "mm"), Q_(5.0, "mm"))
    n = norm_pruefung(a)
    assert n.theta_fwhm < a.theta_fwhm
    assert n.theta_max < a.theta_max
    # Vollwinkel im Wasser = 2 * Halbwinkel im Wasser
    assert n.omega_theta.m_as("deg") == pytest.approx(2 * n.theta_fwhm.m_as("deg"))


def test_normpruefung_fenster_ist_einstellbar():
    """Fuer den 0-Grad-Pfad gilt ein anderes Fenster (ISO 7027-1 5.4.1.1 c)."""
    a = winkelantwort(Q_(2.0, "mm"), Q_(4.0, "mm"), Q_(9.9559, "mm"))
    eng = norm_pruefung(a, fenster=(Q_(10.0, "deg"), Q_(20.0, "deg")))
    assert eng.im_fenster  # 16.29 deg liegt in 10..20
    weit = norm_pruefung(a)
    assert not weit.im_fenster  # dasselbe Blendenpaar faellt in 20..30 durch


def test_sensorkegel_ist_einstellbar():
    a = winkelantwort(Q_(5.0, "mm"), Q_(6.0, "mm"), Q_(1.66, "mm"))
    assert not norm_pruefung(a, theta_hca=THETA_HCA).blende_begrenzt
    assert norm_pruefung(a, theta_hca=Q_(80.0, "deg")).blende_begrenzt
