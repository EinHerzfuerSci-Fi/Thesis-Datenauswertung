"""Pruefungen des gekippten Strahls: zweite LED neben der Achse von Port C."""

from __future__ import annotations

import numpy as np
import pytest

from einheiten import Q_
from messkammer import (
    Modus,
    detektorpfad,
    gekippter_strahl,
    kippwinkel_fuer_versatz,
    kreisblende,
    pfad,
    strahl_abschluss,
    strahlende_sichtbar,
)
from optische_auslegung import D_PINHOLE_TCS3448, N_LUFT, snells_gesetz

D_STRAHL = Q_(2.0, "mm")
D_BLENDE = Q_(2.0, "mm")
THETA_MAX = Q_(25.0, "deg")


def _kipp(kammer, grad, ebene="x", **kw):
    return gekippter_strahl(
        kammer, Q_(grad, "deg"), D_STRAHL, D_BLENDE, THETA_MAX, ebene=ebene, **kw
    )


# ---------------------------------------------------------------------
# Grenzfall: ohne Kippung der Strahl auf der Achse
# ---------------------------------------------------------------------


@pytest.mark.parametrize("ebene", ["x", "z"])
def test_ohne_kippung_ist_es_der_strahl_auf_der_achse(kammer, ebene):
    k = _kipp(kammer, 0.0, ebene)
    assert k.streuwinkel.m_as("deg") == pytest.approx(90.0)
    assert k.richtung == pytest.approx((0.0, 1.0, 0.0))
    assert k.versatz_fenster_aussen.m_as("mm") == pytest.approx(0.0)
    assert k.versatz_wand.m_as("mm") == pytest.approx(0.0)
    assert k.weg_wasser.m_as("mm") == pytest.approx(kammer.weg("C").m_as("mm"))

    for stelle, sicht in (("eintritt", k.eintritt), ("wand", k.wand)):
        gerade = strahlende_sichtbar(kammer, D_BLENDE, THETA_MAX, D_STRAHL, stelle)
        assert sicht.reserve == pytest.approx(gerade.reserve)


def test_ohne_kippung_stimmt_die_kammerreserve_mit_dem_strahlabschluss(kammer):
    rest = Q_(1.5, "deg")
    k = _kipp(kammer, 0.0, theta_rest=rest)
    assert k.reserve_kammer == pytest.approx(
        strahl_abschluss(kammer, D_STRAHL, rest).reserve
    )


# ---------------------------------------------------------------------
# Brechung und Versatz
# ---------------------------------------------------------------------


def test_scheibe_bricht_den_einbauwinkel_zum_lot(kammer):
    k = _kipp(kammer, 15.0)
    erwartet = snells_gesetz(Q_(15.0, "deg"), N_LUFT, kammer.n_wasser)
    assert k.kippwinkel_luft.m_as("deg") == pytest.approx(15.0)
    assert k.kippwinkel_wasser.m_as("deg") == pytest.approx(erwartet.m_as("deg"))
    assert k.kippwinkel_wasser < k.kippwinkel_luft


def test_versatz_folgt_dem_strahlensatz_durch_wasser_scheibe_und_luft(kammer):
    l_quelle = Q_(40.0, "mm")
    k = _kipp(kammer, 15.0, abstand_quelle=l_quelle)
    a_w = snells_gesetz(Q_(15.0, "deg"), N_LUFT, kammer.n_wasser).m_as("rad")
    a_f = snells_gesetz(Q_(15.0, "deg"), N_LUFT, kammer.n_fenster).m_as("rad")
    t = kammer.ports["C"].t_fenster.m_as("mm")

    innen = kammer.weg("C").m_as("mm") * np.tan(a_w)
    aussen = innen + t * np.tan(a_f)
    quelle = aussen + l_quelle.m_as("mm") * np.tan(np.radians(15.0))
    assert k.versatz_fenster_innen.m_as("mm") == pytest.approx(innen)
    assert k.versatz_fenster_aussen.m_as("mm") == pytest.approx(aussen)
    assert k.versatz_quelle.m_as("mm") == pytest.approx(quelle)
    assert k.versatz_wand.m_as("mm") == pytest.approx(
        kammer.weg_wand.m_as("mm") * np.tan(a_w)
    )
    assert k.weg_wasser.m_as("mm") == pytest.approx(
        kammer.weg("C").m_as("mm") / np.cos(a_w)
    )


def test_ohne_quellenebene_entfaellt_ihr_versatz(kammer):
    k = _kipp(kammer, 10.0)
    assert k.versatz_quelle is None
    assert k.abstand_frei is None
    assert k.ok_einbau


# ---------------------------------------------------------------------
# Kippebene und Vorzeichen
# ---------------------------------------------------------------------


def test_kippung_in_x_verschiebt_den_streuwinkel(kammer):
    hin = _kipp(kammer, 12.0)
    weg = _kipp(kammer, -12.0)
    a_w = hin.kippwinkel_wasser.m_as("deg")
    # Quelle zum Detektor hin versetzt: Strahl laeuft vom Detektor weg,
    # gestreut wird nach hinten.
    assert hin.streuwinkel.m_as("deg") == pytest.approx(90.0 + a_w)
    assert weg.streuwinkel.m_as("deg") == pytest.approx(90.0 - a_w)
    assert hin.richtung[0] > 0.0 > weg.richtung[0]
    assert hin.richtung[2] == weg.richtung[2] == 0.0


def test_kippung_in_z_haelt_den_streuwinkel(kammer):
    """Senkrecht zur Detektorachse bleibt senkrecht -- 90 Grad, exakt."""
    for grad in (-12.0, 12.0):
        k = _kipp(kammer, grad, "z")
        assert k.streuwinkel.m_as("deg") == pytest.approx(90.0)
        assert k.richtung[0] == 0.0
        assert np.hypot(k.richtung[1], k.richtung[2]) == pytest.approx(1.0)


def test_richtung_ist_ein_einheitsvektor(kammer):
    for ebene in ("x", "z"):
        assert np.linalg.norm(_kipp(kammer, 17.0, ebene).richtung) == pytest.approx(1.0)


def test_unbekannte_ebene_und_anderer_port_scheitern(kammer):
    with pytest.raises(ValueError, match="Kippebene"):
        _kipp(kammer, 10.0, "y")
    with pytest.raises(ValueError, match="nur fuer Port C"):
        _kipp(kammer, 10.0, quelle="B")


# ---------------------------------------------------------------------
# Strahlenden im Sichtfeld
# ---------------------------------------------------------------------


def test_kippung_zum_detektor_entlastet_den_eintritt_und_belastet_die_wand(kammer):
    """Der Kegel ist am Detektor schmal und weitet sich von ihm weg."""
    gerade = _kipp(kammer, 0.0)
    hin = _kipp(kammer, 12.0)
    assert hin.eintritt.reserve > gerade.eintritt.reserve
    assert hin.wand.reserve < gerade.wand.reserve


def test_mittige_kammer_spiegelt_die_reserven(kammer):
    """Achse mittig: das Vorzeichen vertauscht nur Eintritt und Wand."""
    hin = _kipp(kammer, 12.0)
    weg = _kipp(kammer, -12.0)
    assert hin.eintritt.reserve == pytest.approx(weg.wand.reserve)
    assert hin.wand.reserve == pytest.approx(weg.eintritt.reserve)


def test_kippung_in_z_laesst_die_strahlenden_auf_ihrer_hoehe(kammer):
    gerade = _kipp(kammer, 0.0, "z")
    gekippt = _kipp(kammer, 12.0, "z")
    assert gekippt.eintritt.reserve == pytest.approx(gerade.eintritt.reserve)
    assert gekippt.wand.reserve == pytest.approx(gerade.wand.reserve)


def test_versatz_x_rueckt_den_fleck_in_den_breiteren_kegel(kammer):
    nah = strahlende_sichtbar(
        kammer, D_BLENDE, THETA_MAX, D_STRAHL, "wand", versatz_x=Q_(-5.0, "mm")
    )
    mitte = strahlende_sichtbar(kammer, D_BLENDE, THETA_MAX, D_STRAHL, "wand")
    fern = strahlende_sichtbar(
        kammer, D_BLENDE, THETA_MAX, D_STRAHL, "wand", versatz_x=Q_(5.0, "mm")
    )
    assert nah.kegel_radius < mitte.kegel_radius < fern.kegel_radius
    assert nah.reserve > mitte.reserve > fern.reserve


def test_fleck_vor_dem_detektorfenster_sieht_nur_die_blende(kammer):
    """Naeher als das Fenster geht nicht; dort ist der Kegel so weit wie die Blende."""
    s = strahlende_sichtbar(
        kammer, D_BLENDE, THETA_MAX, D_STRAHL, "wand", versatz_x=Q_(-40.0, "mm")
    )
    assert s.kegel_radius.m_as("mm") == pytest.approx(D_BLENDE.m_as("mm") / 2.0)


# ---------------------------------------------------------------------
# Bohrung, Kammer, Einbau
# ---------------------------------------------------------------------


def test_bohrung_begrenzt_den_kippwinkel(kammer):
    """Port C ist 6 mm weit, der Strahl 2 mm: viel Kippung passt nicht durch."""
    klein = _kipp(kammer, 5.0)
    gross = _kipp(kammer, 20.0)
    assert klein.ok_bohrung
    assert klein.reserve_bohrung > gross.reserve_bohrung
    assert not gross.ok_bohrung
    assert not gross.gueltig
    assert "Bohrung" in gross.befund


def test_bohrungsreserve_ohne_kippung_ist_bohrung_durch_strahl(kammer):
    k = _kipp(kammer, 0.0)
    assert k.reserve_bohrung == pytest.approx(6.0 / 2.0)


def test_flache_kammer_begrenzt_die_kippung_in_z(kammer):
    weit = kammer._replace(
        ports=dict(kammer.ports, C=kammer.ports["C"]._replace(bohrung_d=Q_(40.0, "mm")))
    )
    flach = weit._replace(hoehe=Q_(6.0, "mm"))
    assert _kipp(weit, 15.0, "z").ok_kammer
    k = _kipp(flach, 15.0, "z")
    assert not k.ok_kammer
    assert "streift" in k.befund
    # In x stoert die Hoehe denselben Strahl nicht.
    assert _kipp(flach, 15.0, "x").ok_kammer


def test_rohre_kommen_mit_mehr_kippung_frueher_frei(kammer):
    rohre = {"d_rohr_achse": Q_(8.0, "mm"), "d_rohr_kipp": Q_(8.0, "mm")}
    flach = _kipp(kammer, 5.0, **rohre)
    steil = _kipp(kammer, 15.0, **rohre)
    assert steil.abstand_frei < flach.abstand_frei
    assert np.isinf(_kipp(kammer, 0.0, **rohre).abstand_frei.m_as("mm"))

    # Probe: bei z_frei beruehren sich die Rohre gerade.
    alpha = np.radians(15.0)
    e_bei_frei = steil.versatz_fenster_aussen.m_as("mm") + steil.abstand_frei.m_as(
        "mm"
    ) * np.tan(alpha)
    assert e_bei_frei == pytest.approx(4.0 + 4.0 / np.cos(alpha))


def test_quellenebene_vor_dem_freigang_ist_nicht_einbaubar(kammer):
    rohre = {"d_rohr_achse": Q_(8.0, "mm"), "d_rohr_kipp": Q_(8.0, "mm")}
    k = _kipp(kammer, 5.0, abstand_quelle=Q_(30.0, "mm"), **rohre)
    assert k.laenge_frei.m_as("mm") < 0.0
    assert k.reserve_einbau < 1.0
    assert not k.ok_einbau
    assert not k.gueltig

    lang = _kipp(kammer, 5.0, abstand_quelle=Q_(200.0, "mm"), **rohre)
    assert lang.reserve_einbau > 1.0
    assert lang.ok_einbau


def test_duenne_rohre_sind_schon_an_der_scheibe_frei(kammer):
    k = _kipp(
        kammer,
        15.0,
        abstand_quelle=Q_(30.0, "mm"),
        d_rohr_achse=Q_(1.0, "mm"),
        d_rohr_kipp=Q_(1.0, "mm"),
    )
    assert k.abstand_frei.m_as("mm") == 0.0
    assert np.isinf(k.reserve_einbau)
    assert k.ok_einbau


def test_ohne_kippung_kommen_die_rohre_nie_frei(kammer):
    k = _kipp(
        kammer,
        0.0,
        abstand_quelle=Q_(30.0, "mm"),
        d_rohr_achse=Q_(8.0, "mm"),
        d_rohr_kipp=Q_(8.0, "mm"),
    )
    assert k.reserve_einbau == 0.0
    assert not k.ok_einbau


# ---------------------------------------------------------------------
# Umkehrung: Winkel aus der Lage der Quelle
# ---------------------------------------------------------------------


@pytest.mark.parametrize("grad", [-18.0, -4.0, 7.5, 15.0, 30.0])
@pytest.mark.parametrize("abstand", [0.0, 12.0, 40.0])
def test_winkel_aus_versatz_kehrt_den_gekippten_strahl_um(kammer, grad, abstand):
    l_quelle = Q_(abstand, "mm")
    k = _kipp(kammer, grad, abstand_quelle=l_quelle)
    seite = 1.0 if grad > 0 else -1.0
    alpha = kippwinkel_fuer_versatz(kammer, seite * k.versatz_quelle, l_quelle)
    assert alpha.m_as("deg") == pytest.approx(grad)


def test_ohne_versatz_keine_kippung(kammer):
    assert kippwinkel_fuer_versatz(kammer, Q_(0.0, "mm"), Q_(20.0, "mm")).m_as(
        "deg"
    ) == pytest.approx(0.0)


def test_weiter_entfernte_quelle_braucht_weniger_kippung(kammer):
    nah = kippwinkel_fuer_versatz(kammer, Q_(5.0, "mm"), Q_(5.0, "mm"))
    fern = kippwinkel_fuer_versatz(kammer, Q_(5.0, "mm"), Q_(40.0, "mm"))
    assert fern < nah


def test_unerreichbarer_versatz_scheitert(kammer):
    """Direkt an der Scheibe begrenzt die Brechung den Versatz."""
    with pytest.raises(ValueError, match="mit keinem Kippwinkel erreichbar"):
        kippwinkel_fuer_versatz(kammer, Q_(60.0, "mm"), Q_(0.0, "mm"))


# ---------------------------------------------------------------------
# Modus und Pfad
# ---------------------------------------------------------------------


def test_modus_ohne_angabe_ist_ungekippt(kammer, modi):
    assert modi[1].kippwinkel.m_as("deg") == 0.0
    p = pfad(kammer, modi[1], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(2.0, "mm"))
    assert p.kipp is None


def test_pfad_rechnet_den_gekippten_modus(kammer, modi):
    gerade = pfad(kammer, modi[1], Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(2.0, "mm"))
    blau = modi[1]._replace(kippwinkel=Q_(8.0, "deg"))
    p = pfad(kammer, blau, Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(2.0, "mm"))

    assert p.kipp is not None
    assert p.gueltig, p.befund
    # Fluoreszenz kennt keine Winkelvorgabe; die Abweichung wird gefuehrt,
    # aber nicht geprueft.
    assert p.dtheta_achse.m_as("deg") == pytest.approx(
        p.kipp.kippwinkel_wasser.m_as("deg")
    )
    assert p.ok_winkel
    assert p.strahl_eintritt.reserve > gerade.strahl_eintritt.reserve
    assert p.strahl_wand.reserve < gerade.strahl_wand.reserve
    # Der Blendenstapel bleibt geteilt: die Kippung aendert ihn nicht.
    assert p.blenden.d2 == gerade.blenden.d2


def test_normgebundener_modus_vertraegt_keine_kippung(kammer, modi):
    """Die Truebung gehoert auf die Achse: 90 +/- 2.5 Grad sind schnell gerissen."""
    nir = modi[0]._replace(kippwinkel=Q_(8.0, "deg"))
    p = pfad(kammer, nir, Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(2.0, "mm"))
    assert not p.ok_winkel
    assert not p.gueltig


def test_pfad_meldet_einen_strahl_der_nicht_durch_die_bohrung_passt(kammer, modi):
    blau = modi[1]._replace(kippwinkel=Q_(25.0, "deg"))
    p = pfad(kammer, blau, Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(2.0, "mm"))
    assert not p.gueltig
    assert "Bohrung" in p.befund


def test_modus_kippebene_z_haelt_den_streuwinkel_im_pfad(kammer, modi):
    weit = kammer._replace(
        ports=dict(kammer.ports, C=kammer.ports["C"]._replace(bohrung_d=Q_(12.0, "mm")))
    )
    blau = Modus(
        "Fluoreszenz",
        "C",
        Q_(450, "nm"),
        Q_(90, "deg"),
        kippwinkel=Q_(10.0, "deg"),
        kippebene="z",
    )
    p = pfad(weit, blau, Q_(25.0, "deg"), Q_(2.0, "mm"), Q_(2.0, "mm"))
    assert p.dtheta_achse.m_as("deg") == pytest.approx(0.0)
    assert p.gueltig, p.befund


# ---------------------------------------------------------------------
# Ueberlapp mit dem Sichtfeld
# ---------------------------------------------------------------------


@pytest.fixture
def blende():
    return kreisblende(Q_(1.0, "mm"), Q_(1.41, "mm"))


def _ueberlapp(kammer, blende, richtung=None):
    return detektorpfad(
        kammer, blende, D_STRAHL, D_PINHOLE_TCS3448, m=2**15, strahl_richtung=richtung
    )


def test_strahlrichtung_auf_der_achse_aendert_nichts(kammer, blende):
    ohne = _ueberlapp(kammer, blende)
    mit = _ueberlapp(kammer, blende, (0.0, 1.0, 0.0))
    assert mit.g_ell_eff.m_as("mm**3") == pytest.approx(ohne.g_ell_eff.m_as("mm**3"))
    assert mit.g.m_as("mm**2") == pytest.approx(ohne.g.m_as("mm**2"))


def test_laenge_der_strahlrichtung_spielt_keine_rolle(kammer, blende):
    eins = _ueberlapp(kammer, blende, (0.2, 0.9, 0.0))
    zwei = _ueberlapp(kammer, blende, (0.4, 1.8, 0.0))
    assert zwei.g_ell_eff.m_as("mm**3") == pytest.approx(eins.g_ell_eff.m_as("mm**3"))


def test_schraeg_durchquerter_strahl_ist_laenger(kammer, blende):
    """Laengs x geneigt wird die Sehne durch den Strahl um 1/cos laenger."""
    k = _kipp(kammer, 20.0)
    gerade = _ueberlapp(kammer, blende)
    schraeg = _ueberlapp(kammer, blende, k.richtung)
    faktor = (schraeg.g_ell_eff / gerade.g_ell_eff).to("dimensionless").magnitude
    assert faktor == pytest.approx(
        1.0 / np.cos(k.kippwinkel_wasser.m_as("rad")), rel=0.02
    )
