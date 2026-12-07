"""Pruefungen des Kammermodells."""

from __future__ import annotations

import numpy as np
import pytest

from einheiten import Q_
from messkammer import (
    Kammer,
    fenster_versatz,
    kegel_fussabdruck,
    pfad,
    sichtfeld_abschluss,
    strahl_abschluss,
    strahlende_sichtbar,
    streuvolumen,
)
from optische_auslegung import N_GLAS, NORM_ACHSWINKEL_TOLERANZ

# ---------------------------------------------------------------------
# Geometrie
# ---------------------------------------------------------------------


def test_streuvolumen_liegt_mittig_wenn_nicht_gesetzt(kammer):
    x, y = kammer.lage
    assert x.m_as("mm") == pytest.approx(15.0)
    assert y.m_as("mm") == pytest.approx(15.0)


def test_wege_ergaenzen_sich_zu_den_innenmassen(kammer):
    assert (kammer.weg("A") + kammer.weg("B")).m_as("mm") == pytest.approx(30.0)
    assert (kammer.weg("C") + kammer.weg_wand).m_as("mm") == pytest.approx(30.0)


def test_aussermittige_achse_verschiebt_die_wege():
    k = Kammer(
        breite=Q_(30.0, "mm"),
        tiefe=Q_(30.0, "mm"),
        hoehe=Q_(20.0, "mm"),
        ports={},
        x_achse=Q_(10.0, "mm"),
    )
    assert k.weg("A").m_as("mm") == pytest.approx(10.0)
    assert k.weg("B").m_as("mm") == pytest.approx(20.0)


def test_volumen_geht_an_die_hydraulik(kammer):
    """v_kammer ersetzt den rueckwaerts kalibrierten Platzhalter."""
    from wendelkanal import geometrie_zu_kennwerten, zellvolumen

    assert kammer.volumen.m_as("mL") == pytest.approx(18.0)
    geo = geometrie_zu_kennwerten(
        r_wendel=Q_(15, "mm"), d_kanal=Q_(6, "mm"), s_wendel=Q_(13, "mm"), n_wendel=2.0
    )
    assert zellvolumen(kammer.volumen, geo.a_kanal, geo.l_kanal) > kammer.volumen


def test_fenster_versatz():
    """t (1 - 1/n): 2 mm Glas rueckt das Bild um 0.684 mm."""
    assert fenster_versatz(Q_(2.0, "mm"), N_GLAS).m_as("mm") == pytest.approx(
        2.0 * (1 - 1 / 1.52), abs=1e-9
    )


def test_fenster_versatz_verschwindet_ohne_brechung():
    assert fenster_versatz(Q_(2.0, "mm"), 1.0).m_as("mm") == pytest.approx(0.0)


def test_kegel_fussabdruck():
    d = kegel_fussabdruck(Q_(8.0, "mm"), Q_(30.0, "mm"), Q_(20.0, "deg"))
    assert d.m_as("mm") == pytest.approx(8.0 + 60.0 * np.tan(np.radians(20.0)))


def test_kegel_ohne_aufweitung_bleibt_gleich():
    d = kegel_fussabdruck(Q_(8.0, "mm"), Q_(30.0, "mm"), Q_(0.0, "deg"))
    assert d.m_as("mm") == pytest.approx(8.0)


def test_streuvolumen_ist_der_steinmetz_koerper():
    """16/3 r_klein^2 r_gross, symmetrisch in beiden Zylindern."""
    v = streuvolumen(Q_(3.0, "mm"), Q_(5.0, "mm"))
    assert v.m_as("mm**3") == pytest.approx(16.0 / 3.0 * 1.5**2 * 2.5)
    assert v == streuvolumen(Q_(5.0, "mm"), Q_(3.0, "mm"))


def test_streuvolumen_waechst_mit_dem_strahl():
    klein = streuvolumen(Q_(2.0, "mm"), Q_(10.0, "mm"))
    gross = streuvolumen(Q_(4.0, "mm"), Q_(10.0, "mm"))
    assert gross > klein


# ---------------------------------------------------------------------
# Abschluss
# ---------------------------------------------------------------------


def test_sichtfeld_abschluss_ist_ein_guetemass(kammer):
    """Bei realistischen Blenden trifft der Kegel Wand -- das ist normal."""
    a = sichtfeld_abschluss(kammer, Q_(8.0, "mm"), Q_(36.7, "deg"))
    assert a.d_fussabdruck > a.d_ziel
    assert not a.ok
    assert "geschwaerzt" in a.befund


def test_sichtfeld_abschluss_wird_ok_bei_engem_kegel(kammer):
    a = sichtfeld_abschluss(kammer, Q_(2.0, "mm"), Q_(1.0, "deg"))
    assert a.ok
    assert a.reserve > 1.0


def test_strahlabschluss(kammer):
    """Auch ein normkonform kollimierter Strahl weitet sich messbar auf.

    ``theta_rest`` gilt hier wie bei ``kollimator()`` **im Wasser**: der
    Strahl laeuft zwischen Fenster und Wand ausschliesslich dort, es
    wird also nicht noch einmal gebrochen. 3 mm bei 1.5 Grad werden ueber
    30 mm zu 4.57 mm.
    """
    a = strahl_abschluss(kammer, Q_(3.0, "mm"), Q_(1.5, "deg"))
    assert a.ok
    assert a.d_fussabdruck.m_as("mm") == pytest.approx(
        3.0 + 2 * 30.0 * np.tan(np.radians(1.5)), abs=0.01
    )
    assert a.d_fussabdruck.m_as("mm") == pytest.approx(4.57, abs=0.01)
    assert "schwarzen Wand" in a.befund


def test_strahlabschluss_ohne_aufweitung_braucht_nur_den_strahldurchmesser(kammer):
    a = strahl_abschluss(kammer, Q_(3.0, "mm"), Q_(0.0, "deg"))
    assert a.d_fussabdruck.m_as("mm") == pytest.approx(3.0)
    assert a.ok


def test_schwarze_wand_begrenzt_nur_ueber_die_kammerhoehe(kammer):
    """Ohne Lichtfalle gibt es keine Oeffnung; frei ist die ganze Wand.

    In der Beispielkammer (20 mm hoch, Achse 15 mm vor jeder Seitenwand)
    bindet die Hoehe.
    """
    a = strahl_abschluss(kammer, Q_(3.0, "mm"), Q_(1.5, "deg"))
    assert a.d_ziel.m_as("mm") == pytest.approx(20.0)
    assert a.reserve == pytest.approx(20.0 / 4.57, rel=1e-3)


def test_flache_kammer_laesst_den_strahl_boden_und_decke_streifen(kammer):
    flach = kammer._replace(hoehe=Q_(4.0, "mm"))
    a = strahl_abschluss(flach, Q_(3.0, "mm"), Q_(1.5, "deg"))
    assert not a.ok
    assert "Boden und Decke" in a.befund


def test_wandnahe_achse_laesst_den_strahl_die_seitenwand_streifen(kammer):
    nah = kammer._replace(x_achse=Q_(2.0, "mm"))
    a = strahl_abschluss(nah, Q_(3.0, "mm"), Q_(1.5, "deg"))
    assert a.d_ziel.m_as("mm") == pytest.approx(4.0)
    assert not a.ok
    assert "Seitenwand" in a.befund


# ---------------------------------------------------------------------
# Strahlenden im Sichtfeld -- die harte Bedingung
# ---------------------------------------------------------------------


def test_strahlenden_liegen_ausserhalb_des_sichtfelds(kammer):
    for stelle in ("eintritt", "wand"):
        s = strahlende_sichtbar(
            kammer, Q_(8.0, "mm"), Q_(36.7, "deg"), Q_(3.0, "mm"), stelle
        )
        assert not s.sichtbar
        assert s.reserve > 1.0


def test_weiter_kegel_holt_das_strahlende_ins_sichtfeld(kammer):
    s = strahlende_sichtbar(
        kammer, Q_(8.0, "mm"), Q_(60.0, "deg"), Q_(3.0, "mm"), "wand"
    )
    assert s.sichtbar
    assert "im Sichtfeld" in s.befund


def test_flache_kammer_holt_das_strahlende_ins_sichtfeld(kammer):
    """Je naeher die Achse an der Wand, desto eher sieht der Detektor sie."""
    flach = kammer._replace(tiefe=Q_(14.0, "mm"))
    s = strahlende_sichtbar(
        flach, Q_(8.0, "mm"), Q_(36.7, "deg"), Q_(3.0, "mm"), "wand"
    )
    assert s.sichtbar


def test_unbekannte_stelle_scheitert(kammer):
    with pytest.raises(ValueError, match="Unbekannte Stelle"):
        strahlende_sichtbar(
            kammer, Q_(8.0, "mm"), Q_(36.7, "deg"), Q_(3.0, "mm"), "irgendwo"
        )


# ---------------------------------------------------------------------
# Pfad
# ---------------------------------------------------------------------


@pytest.mark.parametrize("omega", [22.0, 25.0])
def test_alle_drei_modi_sind_zulaessig(kammer, modi, omega):
    for m in modi:
        p = pfad(kammer, m, Q_(omega, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
        assert p.gueltig, p.befund


def test_geteilter_blendenstapel_ist_fuer_alle_modi_derselbe(kammer, modi):
    """Die zentrale Kopplung: eine Winkelantwort fuer drei Messungen."""
    pfade = [
        pfad(kammer, m, Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm")) for m in modi
    ]
    for p in pfade[1:]:
        assert p.blenden.d1 == pfade[0].blenden.d1
        assert p.blenden.d2 == pfade[0].blenden.d2
        assert p.blenden.L == pfade[0].blenden.L


def test_bohrung_begrenzt_die_blende(kammer, modi):
    eng = kammer._replace(
        ports=dict(kammer.ports, A=kammer.ports["A"]._replace(bohrung_d=Q_(4.0, "mm")))
    )
    p = pfad(eng, modi[0], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
    assert p.blenden.d1 <= Q_(4.0, "mm")
    assert p.blenden.d2 <= Q_(4.0, "mm")


def test_versetzte_quelle_reisst_den_achswinkel(kammer, modi):
    """Zwei LEDs auf einem Port: die versetzte haelt 90 +/- 2.5 deg nicht."""
    versetzt = kammer._replace(
        ports=dict(kammer.ports, C=kammer.ports["C"]._replace(versatz=Q_(5.0, "mm")))
    )
    truebung = pfad(versetzt, modi[0], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
    assert truebung.dtheta_achse > NORM_ACHSWINKEL_TOLERANZ
    assert not truebung.ok_winkel
    assert not truebung.gueltig

    # Fluoreszenz kennt keine Winkelvorgabe -- derselbe Versatz ist dort
    # zulaessig. Das entscheidet, welche LED auf die Achse gehoert.
    fluoreszenz = pfad(versetzt, modi[1], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
    assert fluoreszenz.dtheta_achse > NORM_ACHSWINKEL_TOLERANZ
    assert fluoreszenz.ok_winkel
    assert fluoreszenz.gueltig


def test_zu_geringe_bautiefe_verkleinert_die_blenden(kammer, modi):
    flach = kammer._replace(
        ports=dict(kammer.ports, A=kammer.ports["A"]._replace(bautiefe=Q_(4.0, "mm")))
    )
    p = pfad(flach, modi[0], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
    assert p.ok_bautiefe
    assert Q_(4.0, "mm") + Q_(0.7, "mm") >= p.blenden.L  # plus Fensterversatz


def test_null_grad_pfad_prueft_die_strahlenden_nicht(kammer, modi):
    """Beim 0-Grad-Pfad liegt die Quelle auf der Achse; ein Querstrahl,
    dessen Enden stoeren koennten, existiert dort nicht."""
    reflexion = modi[2]
    weit = kammer._replace(tiefe=Q_(12.0, "mm"))
    p = pfad(weit, reflexion, Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
    assert p.ok_strahlenden
    # Derselbe enge Fall reisst beim 90-Grad-Pfad.
    q = pfad(weit, modi[0], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
    assert not q.ok_strahlenden


def test_fenstertransmission_ist_im_pfad_enthalten(kammer, modi):
    p = pfad(kammer, modi[0], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(3.0, "mm"))
    assert 0.9 < p.t_fenster < 1.0


# ---------------------------------------------------------------------
# Auslegungsfeld
# ---------------------------------------------------------------------


@pytest.fixture
def feld(kammer, modi):
    from messkammer import auslegungsfeld_kammer

    return auslegungsfeld_kammer(
        kammer,
        modi,
        omega_soll=Q_(25.0, "deg"),
        d_min=Q_(2.0, "mm"),
        d_bohrung_bereich=Q_(np.arange(3.0, 13.0, 1.0), "mm"),
        d_strahl_bereich=Q_(np.arange(1.0, 6.0, 1.0), "mm"),
    )


def test_feld_hat_gitterform(feld):
    assert feld.G.shape == (5, 10)
    for maske in (feld.ok_blenden, feld.ok_modi, feld.ok_strahlenden, feld.gueltig):
        assert maske.shape == feld.G.shape
        assert maske.dtype == bool


def test_feld_findet_zulaessige_punkte(feld):
    assert feld.gueltig.any()


def test_etendue_waechst_mit_der_bohrung_bis_die_bautiefe_bindet(feld):
    """Ab einer gewissen Bohrung begrenzt nicht mehr sie, sondern der
    Bauraum hinter dem Fenster -- die Etendue laeuft in ein Plateau."""
    zeile = feld.G.magnitude[0]
    assert np.all(np.diff(zeile) >= -1e-9)  # monoton steigend
    assert zeile[-1] == pytest.approx(zeile[-2])  # Plateau am oberen Rand
    assert zeile[-1] > 2 * zeile[0]


def test_schwarze_wand_begrenzt_den_strahl_im_feld_nicht(feld):
    """Ohne Lichtfalle faellt die Oeffnung als Grenze weg.

    In der 20 mm hohen Beispielkammer endet auch der dickste Strahl
    vollstaendig auf der Wand; die Reserve sinkt nur mit dem Durchmesser.
    """
    assert feld.ok_wand.all()
    assert feld.gueltig.all()
    spalte = feld.reserve_wand[:, 0]
    assert np.all(np.diff(spalte) < 0)


def test_flache_kammer_verwirft_dicke_strahlen(kammer, modi):
    """Ohne Falle bindet erst die Kammerhoehe: in 5 mm streift ein
    4-mm-Strahl nach 30 mm Wasser Boden und Decke (5.57 mm Fleck)."""
    from messkammer import auslegungsfeld_kammer

    flach = auslegungsfeld_kammer(
        kammer._replace(hoehe=Q_(5.0, "mm")),
        modi,
        omega_soll=Q_(25.0, "deg"),
        d_min=Q_(2.0, "mm"),
        d_bohrung_bereich=Q_(np.arange(4.0, 10.0, 1.0), "mm"),
        d_strahl_bereich=Q_(np.arange(1.0, 6.0, 1.0), "mm"),
    )
    assert flach.ok_wand[:3].all()
    assert not flach.ok_wand[3:].any()
    assert (~flach.gueltig).sum() == (~flach.ok_wand).sum()


def test_feld_verwirft_punkte_ohne_zulaessiges_blendenpaar(kammer, modi):
    """Bei grossem d_min und enger Bohrung existiert kein Paar."""
    from messkammer import auslegungsfeld_kammer

    f = auslegungsfeld_kammer(
        kammer,
        modi,
        omega_soll=Q_(25.0, "deg"),
        d_min=Q_(6.0, "mm"),
        d_bohrung_bereich=Q_(np.array([3.0, 4.0, 10.0]), "mm"),
        d_strahl_bereich=Q_(np.array([2.0]), "mm"),
    )
    assert not f.ok_blenden[0, 0]
    assert np.isnan(f.G.magnitude[0, 0])
    assert f.ok_blenden[0, 2]


def test_port_pinhole_begrenzt_die_detektorblende(kammer, modi):
    """Ohne d_aktiv faellt die Etendue um Groessenordnungen zu gross aus."""
    from optische_auslegung import D_PINHOLE_TCS3448

    ohne = pfad(kammer, modi[0], Q_(25.0, "deg"), Q_(1.0, "mm"), Q_(3.0, "mm"))
    mit_chip = kammer._replace(
        ports=dict(
            kammer.ports,
            A=kammer.ports["A"]._replace(d_pinhole=D_PINHOLE_TCS3448),
        )
    )
    mit = pfad(mit_chip, modi[0], Q_(25.0, "deg"), Q_(1.0, "mm"), Q_(3.0, "mm"))

    assert ohne.blenden.d1.m_as("mm") == pytest.approx(8.0)   # Bohrung
    assert mit.blenden.d1.m_as("mm") == pytest.approx(0.9)
    assert (ohne.blenden.G / mit.blenden.G).magnitude > 10
    assert mit.gueltig


def test_bohrung_bringt_nichts_ueber_das_pinhole_hinaus(kammer, modi):
    from optische_auslegung import D_PINHOLE_TCS3448

    werte = []
    for bohrung in (3.0, 8.0, 12.0):
        k = kammer._replace(
            ports=dict(
                kammer.ports,
                A=kammer.ports["A"]._replace(
                    bohrung_d=Q_(bohrung, "mm"), d_pinhole=D_PINHOLE_TCS3448
                ),
            )
        )
        werte.append(
            pfad(k, modi[0], Q_(25.0, "deg"), Q_(1.0, "mm"), Q_(3.0, "mm"))
            .blenden.G.m_as("mm**2")
        )
    assert werte[0] == pytest.approx(werte[1])
    assert werte[1] == pytest.approx(werte[2])


# ---------------------------------------------------------------------
# Radiometrische Kopplung: fuellt der Strahl das Sichtfeld?
# ---------------------------------------------------------------------


@pytest.fixture
def pfad_truebung(kammer, modi):
    from optische_auslegung import D_PINHOLE_TCS3448

    k = kammer._replace(
        ports=dict(kammer.ports, A=kammer.ports["A"]._replace(d_pinhole=D_PINHOLE_TCS3448))
    )
    return k, pfad(k, modi[0], Q_(25.0, "deg"), Q_(1.0, "mm"), Q_(2.5, "mm"))


def test_ueberlapp_reproduziert_die_etendue(pfad_truebung):
    from messkammer import ueberlapp_kegel_strahl

    k, p = pfad_truebung
    u = ueberlapp_kegel_strahl(k, p.blenden, Q_(2.5, "mm"))
    assert u.g.m_as("mm**2") == pytest.approx(p.blenden.G.m_as("mm**2"), rel=2e-3)


def test_schmaler_strahl_fuellt_das_sichtfeld_nicht(pfad_truebung):
    """Die Signalbudget-Form E*beta*G*d ueberschaetzt hier um rund Faktor 4."""
    from messkammer import ueberlapp_kegel_strahl

    k, p = pfad_truebung
    u = ueberlapp_kegel_strahl(k, p.blenden, Q_(2.5, "mm"))
    assert 0.2 < u.fuellgrad < 0.35
    assert u.ell_eff < Q_(2.5, "mm")


def test_breiter_strahl_fuellt_das_sichtfeld(pfad_truebung):
    from messkammer import ueberlapp_kegel_strahl

    k, p = pfad_truebung
    u = ueberlapp_kegel_strahl(k, p.blenden, Q_(30.0, "mm"))
    assert u.fuellgrad == pytest.approx(1.0, abs=0.03)


def test_fuellgrad_waechst_monoton_mit_dem_strahl(pfad_truebung):
    from messkammer import ueberlapp_kegel_strahl

    k, p = pfad_truebung
    werte = [
        ueberlapp_kegel_strahl(k, p.blenden, Q_(d, "mm")).fuellgrad
        for d in (1.0, 2.5, 5.0, 10.0)
    ]
    assert np.all(np.diff(werte) > 0)
