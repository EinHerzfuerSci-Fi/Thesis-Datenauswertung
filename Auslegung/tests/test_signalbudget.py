"""Pruefungen der radiometrischen Kette.

Uebernommen aus dem frueheren ``_selbsttest()`` in signalbudget.py und um
die Faelle ergaenzt, die dort nur als Kommentar standen.

Das Modul liefert eine Groessenordnungsabschaetzung, keine Vorhersage --
``k_b`` und ``p_tilde_90`` sind Platzhalter. Geprueft wird deshalb die
*Mechanik* der Kette (Skalierung, Klemmung, Einheiten), nicht die
Absolutwerte.
"""

from __future__ import annotations

import numpy as np
import pytest

from einheiten import Q_
from optische_auslegung import (
    N_GLAS,
    N_LUFT,
    N_WASSER,
    fresnel_R,
    kreis_flaeche_d,
)
from signalbudget import (
    adc_vollausschlag,
    rauschen_counts,
    responsivitaet,
    signalbudget,
    stoerlicht_fresnel,
    stoerlicht_wand,
    streuleistung,
    volumenstreufunktion,
)

# Gemeinsame Argumente der Kette; G entspricht d1 = d2 = 2 mm bei
# Omega_theta = 25 deg, gerechnet mit etendue_koaxial.
BASIS = {
    "d_strahl": Q_(3, "mm"),
    "G": Q_(2.1441e-7, "m**2*sr"),
    "A_detektor": kreis_flaeche_d(Q_(2, "mm")),
    "k_b": Q_(0.25, "1/m"),
    "p_tilde_90": Q_(2e-3, "1/sr"),
    "weg_ein": Q_(9, "mm"),
    "weg_aus": Q_(9, "mm"),
}


# ---------------------------------------------------------------------
# ADC
# ---------------------------------------------------------------------


def test_adc_vollausschlag_aus_integrationszeit():
    """(ATIME+1)(ASTEP+1) = t_int / 2.78 us."""
    assert adc_vollausschlag(Q_(100, "ms")) == pytest.approx(35971.2, abs=1.0)


def test_adc_vollausschlag_klemmt_bei_65535():
    assert adc_vollausschlag(Q_(10, "s")) == 65535


def test_rauschgrenze():
    assert rauschen_counts(Q_(100, "ms")) == pytest.approx(22.99, abs=0.1)


def test_responsivitaet_skaliert_linear_mit_der_integrationszeit():
    kurz = responsivitaet("NIR", "2048x", Q_(50, "ms"))
    lang = responsivitaet("NIR", "2048x", Q_(100, "ms"))
    assert (lang / kurz).to("dimensionless").magnitude == pytest.approx(2.0)


def test_responsivitaet_referenzwert():
    r = responsivitaet("NIR", "2048x", Q_(100, "ms"))
    assert r.m_as("count/(W/m**2)") == pytest.approx(359926, abs=100)


# ---------------------------------------------------------------------
# Kette
# ---------------------------------------------------------------------


def test_bestrahlungsstaerke_aus_leistung_und_strahlflaeche():
    e = Q_(1, "mW") / kreis_flaeche_d(Q_(3, "mm"))
    assert e.m_as("W/m**2") == pytest.approx(141.47, abs=0.01)


def test_streuleistung_referenzkette():
    e = Q_(1, "mW") / kreis_flaeche_d(Q_(3, "mm"))
    beta = volumenstreufunktion(Q_(0.25, "1/m"), Q_(2e-3, "1/sr"))
    phi = streuleistung(e, beta, Q_(2.240e-7, "m**2*sr"), Q_(3, "mm"))
    assert phi.m_as("pW") == pytest.approx(47.53, abs=0.05)


def test_adc_klemmung():
    """Oberhalb des Vollausschlags darf kein Signal gemeldet werden."""
    klein = signalbudget(
        phi_led=Q_(1, "mW"), truebung=Q_(100, "dimensionless"), **BASIS
    )
    assert not klein["gesaettigt"]
    assert klein["counts"] == klein["counts_linear"]

    gross = signalbudget(phi_led=Q_(1, "W"), truebung=Q_(100, "dimensionless"), **BASIS)
    assert gross["gesaettigt"]
    assert gross["counts"] == gross["vollausschlag"]
    assert gross["counts_linear"] > gross["vollausschlag"]


def test_linearitaet_in_der_led_leistung_solange_der_adc_nicht_klemmt():
    klein = signalbudget(
        phi_led=Q_(1, "mW"), truebung=Q_(100, "dimensionless"), **BASIS
    )
    gross = signalbudget(phi_led=Q_(1, "W"), truebung=Q_(100, "dimensionless"), **BASIS)
    assert klein["counts_linear"] / gross["counts_linear"] == pytest.approx(1e-3)


def test_linearitaet_in_der_truebung():
    eins = signalbudget(phi_led=Q_(1, "mW"), truebung=Q_(1, "dimensionless"), **BASIS)
    zehn = signalbudget(phi_led=Q_(1, "mW"), truebung=Q_(10, "dimensionless"), **BASIS)
    # Nicht exakt Faktor 10: die Daempfung exp(-c*weg) waechst mit der Truebung mit.
    verhaeltnis = zehn["counts_linear"] / eins["counts_linear"]
    assert 9.0 < verhaeltnis < 10.0


# ---------------------------------------------------------------------
# Stoerlicht
# ---------------------------------------------------------------------


def test_rueckreflex_uebersteigt_das_nutzsignal_um_groessenordnungen():
    """Der Befund, der Verkippung und geschwaerzte Flaechen zwingend macht."""
    reflex = stoerlicht_fresnel(Q_(1, "mW"))
    nutz = signalbudget(phi_led=Q_(1, "mW"), truebung=Q_(1, "dimensionless"), **BASIS)
    assert (reflex / nutz["phi_det"]).to("dimensionless").magnitude > 1e5


def test_unterdrueckung_senkt_den_reflex_proportional():
    ohne = stoerlicht_fresnel(Q_(1, "mW"))
    mit = stoerlicht_fresnel(Q_(1, "mW"), unterdrueckung=1e-3)
    assert (ohne / mit).to("dimensionless").magnitude == pytest.approx(1e3)


def test_stoerlicht_wand_referenzwert():
    """E_2 = R phi / (pi a^2), L_2 = R E_2 / pi, Phi = L_2 G."""
    st = stoerlicht_wand(Q_(1, "mW"), BASIS["G"], Q_(30, "mm"), 0.05)
    erwartet = 0.05**2 * 1e-3 / (np.pi**2 * 0.03**2) * 2.1441e-7
    assert st.m_as("W") == pytest.approx(erwartet, rel=1e-9)


def test_stoerlicht_wand_waechst_quadratisch_mit_dem_reflexionsgrad():
    """Bei gleicher Beschichtung gehen beide Reflexe ein."""
    klein = stoerlicht_wand(Q_(1, "mW"), BASIS["G"], Q_(30, "mm"), 0.05)
    gross = stoerlicht_wand(Q_(1, "mW"), BASIS["G"], Q_(30, "mm"), 0.10)
    assert (gross / klein).to("dimensionless").magnitude == pytest.approx(4.0)


def test_stoerlicht_wand_faellt_mit_dem_abstandsquadrat():
    nah = stoerlicht_wand(Q_(1, "mW"), BASIS["G"], Q_(15, "mm"), 0.05)
    fern = stoerlicht_wand(Q_(1, "mW"), BASIS["G"], Q_(30, "mm"), 0.05)
    assert (nah / fern).to("dimensionless").magnitude == pytest.approx(4.0)


def test_stoerlicht_wand_trennt_fleck_und_sichtfeld():
    """Ein dunklerer Fleck hilft genauso viel wie dunklere Waende im Sichtfeld."""
    a = stoerlicht_wand(Q_(1, "mW"), BASIS["G"], Q_(30, "mm"), 0.02, r_sicht=0.10)
    b = stoerlicht_wand(Q_(1, "mW"), BASIS["G"], Q_(30, "mm"), 0.10, r_sicht=0.02)
    assert a.m_as("W") == pytest.approx(b.m_as("W"))


def test_schwarze_wand_ist_bei_kleiner_truebung_nicht_vernachlaessigbar():
    """Ohne Lichtfalle: schon 5 % Reflexion liefern einen Offset in der
    Groessenordnung des Nutzsignals bei 1 NTU."""
    nutz = signalbudget(phi_led=Q_(1, "mW"), truebung=Q_(1, "dimensionless"), **BASIS)
    st = stoerlicht_wand(
        Q_(1, "mW") * nutz["T_fenster"], BASIS["G"], Q_(27.6, "mm"), 0.05
    )
    assert (st / nutz["phi_det"]).to("dimensionless").magnitude > 0.1


# ---------------------------------------------------------------------
# Einheiten
# ---------------------------------------------------------------------


def test_registry_kopplung():
    """Quantities aus allen Auslegungsmodulen muessen sich verrechnen lassen."""
    assert (Q_(1, "mm") + Q_(1, "mm")).m_as("mm") == 2.0
    assert kreis_flaeche_d(Q_(2, "mm")).m_as("mm**2") > 0


def test_fresnel_konstanten_stimmen_mit_der_optik_ueberein():
    assert fresnel_R(N_LUFT, N_GLAS) == pytest.approx(0.04257, abs=1e-5)
    assert fresnel_R(N_GLAS, N_WASSER) == pytest.approx(0.004296, abs=1e-6)
