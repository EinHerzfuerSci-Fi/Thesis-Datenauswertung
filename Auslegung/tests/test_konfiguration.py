"""Pruefungen des gemeinsamen Auslegungspunkts der drei Arbeitshefte."""

from __future__ import annotations

import pytest

import kammer_konfiguration as konfig
from messkammer import pfad
from optische_auslegung import NORM_FENSTER_NEPHELOMETRIE


def test_drei_modi_eine_quelle_je_heft():
    assert [m.name for m in konfig.MODI] == [
        "Truebung",
        "Fluoreszenz",
        "Reflexion und Farbe",
    ]
    assert konfig.MODUS_NIR.quelle == konfig.MODUS_BLAU.quelle == "C"
    assert konfig.MODUS_VIS.quelle == "B"


def test_nur_die_blaue_led_ist_gekippt():
    """NIR ist normgebunden und sitzt auf der Achse, Blau daneben."""
    assert konfig.MODUS_NIR.kippwinkel.m_as("deg") == 0.0
    assert konfig.MODUS_VIS.kippwinkel.m_as("deg") == 0.0
    assert konfig.MODUS_BLAU.kippwinkel == konfig.KIPPWINKEL_BLAU
    assert konfig.MODUS_BLAU.kippebene == konfig.KIPPEBENE_BLAU
    assert konfig.KIPPWINKEL_BLAU.m_as("deg") != 0.0


def test_innenmasse_folgen_aus_der_messung():
    weg = (konfig.ABSTAND_MITTE_SCHEIBE - konfig.T_FENSTER).m_as("mm")
    assert konfig.KAMMER.breite.m_as("mm") == pytest.approx(2 * weg)
    assert konfig.KAMMER.weg("C").m_as("mm") == pytest.approx(weg)


def test_geteilter_blendenstapel_liegt_im_normfenster():
    blenden = konfig.detektorblenden()
    unten, oben = NORM_FENSTER_NEPHELOMETRIE
    assert blenden.gueltig
    assert blenden.d1 == konfig.D_PINHOLE
    assert unten <= blenden.norm.omega_theta <= oben
    assert blenden.norm.omega_theta.m_as("deg") == pytest.approx(
        konfig.OMEGA_SOLL.m_as("deg"), abs=0.5
    )


def test_schlitz_haelt_den_oeffnungswinkel():
    schlitz = konfig.detektorschlitz()
    assert schlitz.form == "schlitz"
    assert schlitz.L == konfig.L_SCHLITZ
    assert konfig.schlitzpfad().omega_theta.m_as("deg") == pytest.approx(
        konfig.OMEGA_SOLL.m_as("deg"), abs=0.01
    )


@pytest.mark.parametrize("modus", konfig.MODI, ids=lambda m: m.name)
def test_jeder_modus_ist_am_auslegungspunkt_zulaessig(modus):
    d_strahl = konfig.D_STRAHL_BLAU if modus is konfig.MODUS_BLAU else konfig.D_STRAHL_NIR
    p = pfad(konfig.KAMMER, modus, konfig.OMEGA_SOLL, konfig.D_MIN, d_strahl)
    assert p.gueltig, p.befund


def test_blauer_pfad_fuehrt_die_kippung():
    p = pfad(
        konfig.KAMMER,
        konfig.MODUS_BLAU,
        konfig.OMEGA_SOLL,
        konfig.D_MIN,
        konfig.D_STRAHL_BLAU,
    )
    assert p.kipp is not None
    assert p.kipp.kippwinkel_luft == konfig.KIPPWINKEL_BLAU
    assert p.kipp.ok_bohrung
    assert p.kipp.ok_kammer
