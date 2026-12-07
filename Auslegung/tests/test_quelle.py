"""Pruefungen der Quellenseite: Kollimation und Achswinkel.

Beides sind "shall"-Anforderungen aus ISO 7027-1:2016 5.3.1.1 und damit
verbindlicher als der Oeffnungswinkel in d), der nur eine Empfehlung ist.
"""

from __future__ import annotations

import numpy as np
import pytest

from optische_auslegung import (
    N_LUFT,
    N_WASSER,
    NORM_ACHSWINKEL_TOLERANZ,
    NORM_KONVERGENZ_MAX,
    Q_,
    achswinkel_abweichung,
    blendenzahl_rohr,
    etendue_koaxial,
    kollimator,
    lochblendenstapel,
    snells_gesetz,
    umlenkspiegel,
    versatz_zulaessig,
    winkelantwort,
)

# ---------------------------------------------------------------------
# Kollimation, ISO 5.3.1.1 b)
# ---------------------------------------------------------------------


def test_normkonvergenz_ist_die_voreinstellung():
    assert NORM_KONVERGENZ_MAX.m_as("deg") == 1.5
    assert kollimator(Q_(3.0, "mm")).theta_rest.m_as("deg") == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("d_mm", "l_mm"), [(1.0, 38.2), (2.0, 76.4), (3.0, 114.6), (5.0, 190.9)]
)
def test_noetige_stapellaenge_ohne_fenster(d_mm, l_mm):
    """d / tan(1.5 deg), wenn der Winkel in Luft gefordert wird."""
    k = kollimator(Q_(d_mm, "mm"), n_medium=1.0)
    assert k.l_noetig.m_as("mm") == pytest.approx(l_mm, abs=0.1)


def test_brechung_am_fenster_verkuerzt_den_stapel_um_ein_viertel():
    """Die Norm meint den Strahl im Wasser, die Blenden stehen in Luft.

    Der Kegel wird beim Eintritt eingeengt, in Luft darf er also weiter
    sein: 1.5 Grad im Wasser entsprechen 2.0 Grad in Luft.
    """
    im_wasser = kollimator(Q_(3.0, "mm"))
    in_luft = kollimator(Q_(3.0, "mm"), n_medium=1.0)

    assert im_wasser.theta_luft.m_as("deg") == pytest.approx(2.0, abs=1e-3)
    assert in_luft.theta_luft.m_as("deg") == pytest.approx(1.5)
    assert im_wasser.l_noetig.m_as("mm") == pytest.approx(85.9, abs=0.1)
    assert im_wasser.l_noetig / in_luft.l_noetig == pytest.approx(0.75, abs=0.01)


def test_randstrahl_im_wasser_trifft_die_normvorgabe():
    """Ringschluss durch das Fenster hindurch."""
    k = kollimator(Q_(3.0, "mm"))
    a = winkelantwort(k.d_strahl, k.d_strahl, k.l_noetig)
    im_wasser = snells_gesetz(a.theta_max, N_LUFT, N_WASSER)
    assert im_wasser.m_as("deg") == pytest.approx(1.5, abs=1e-6)


def test_stapellaenge_waechst_linear_mit_dem_strahldurchmesser():
    einfach = kollimator(Q_(2.0, "mm")).l_noetig
    doppelt = kollimator(Q_(4.0, "mm")).l_noetig
    assert (doppelt / einfach).to("dimensionless").magnitude == pytest.approx(2.0)


def test_groesserer_restwinkel_verkuerzt_den_stapel():
    eng = kollimator(Q_(3.0, "mm"), theta_rest=Q_(1.5, "deg"), n_medium=1.0)
    weit = kollimator(Q_(3.0, "mm"), theta_rest=Q_(3.0, "deg"), n_medium=1.0)
    assert weit.l_noetig < eng.l_noetig
    assert weit.l_noetig.m_as("mm") == pytest.approx(
        eng.l_noetig.m_as("mm") * np.tan(np.radians(1.5)) / np.tan(np.radians(3.0))
    )


def test_randstrahlwinkel_des_stapels_trifft_die_vorgabe():
    """Ringschluss: die ausgelegte Geometrie muss den Restwinkel liefern."""
    k = kollimator(Q_(3.0, "mm"), n_medium=1.0)
    a = winkelantwort(k.d_strahl, k.d_strahl, k.l_noetig)
    assert a.theta_max.m_as("deg") == pytest.approx(1.5, abs=1e-9)


def test_etendue_des_stapels_ist_die_exakte_form():
    k = kollimator(Q_(3.0, "mm"), n_medium=1.0)
    erwartet = etendue_koaxial(k.d_strahl / 2, k.d_strahl / 2, k.l_noetig)
    assert k.G.m_as("mm**2") == pytest.approx(erwartet.m_as("mm**2"))


def test_bauraumpruefung():
    eng = kollimator(Q_(3.0, "mm"), l_max=Q_(40.0, "mm"))
    assert eng.machbar is False
    assert "Bauraum reicht nicht" in eng.befund

    weit = kollimator(Q_(3.0, "mm"), l_max=Q_(150.0, "mm"))
    assert weit.machbar is True


def test_ohne_bauraumvorgabe_bleibt_die_pruefung_offen():
    assert kollimator(Q_(3.0, "mm")).machbar is None
    assert kollimator(Q_(3.0, "mm")).anteil_led is None


def test_led_anteil_haengt_nur_von_den_winkeln_ab():
    """Punktquellennaeherung: der Strahldurchmesser geht nicht ein."""
    duenn = kollimator(Q_(1.0, "mm"), theta_led=Q_(60.0, "deg"))
    dick = kollimator(Q_(5.0, "mm"), theta_led=Q_(60.0, "deg"))
    assert duenn.anteil_led == pytest.approx(dick.anteil_led)
    assert duenn.anteil_led < 5e-4  # die Kollimation kostet dreieinhalb Dekaden


def test_led_anteil_nutzt_den_winkel_von_der_blendenmitte():
    """Von einem Punkt in der ersten Blende erscheint die zweite unter
    arctan(d / 2L), nicht unter dem Randstrahlwinkel arctan(d / L).

    Bei 1.5 Grad im Wasser (2.0 Grad in Luft) sind das rund 1.0 Grad; der
    Raumwinkel ist damit ein Viertel dessen mit 2.0 Grad.
    """
    k = kollimator(Q_(2.5, "mm"), theta_led=Q_(60.0, "deg"))
    theta_punkt = np.arctan(k.d_strahl.m_as("mm") / (2.0 * k.l_noetig.m_as("mm")))
    erwartet = (1.0 - np.cos(theta_punkt)) / (1.0 - np.cos(np.radians(60.0)))
    assert k.anteil_led == pytest.approx(erwartet, rel=1e-9)
    assert k.anteil_led == pytest.approx(3.05e-4, rel=0.01)

    mit_randstrahl = (1.0 - np.cos(k.theta_luft.m_as("rad"))) / 0.5
    assert mit_randstrahl / k.anteil_led == pytest.approx(4.0, rel=0.01)


# ---------------------------------------------------------------------
# Achswinkel, ISO 5.3.1.1 c)
# ---------------------------------------------------------------------


def test_achswinkel_und_versatz_sind_zueinander_invers():
    abstand = Q_(30.0, "mm")
    versatz = versatz_zulaessig(abstand)
    assert achswinkel_abweichung(versatz, abstand).m_as("deg") == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("abstand_mm", "versatz_mm"), [(15.0, 0.655), (30.0, 1.310), (40.0, 1.747)]
)
def test_zulaessiger_versatz(abstand_mm, versatz_mm):
    v = versatz_zulaessig(Q_(abstand_mm, "mm"))
    assert v.m_as("mm") == pytest.approx(versatz_mm, abs=1e-3)


def test_zwei_diskrete_leds_reissen_die_winkelvorgabe():
    """Der Befund, der die LED-Zuordnung auf dem 90-Grad-Port entscheidet.

    Zwei nebeneinander sitzende LEDs kommen auf mehrere Millimeter
    Versatz; zulaessig waeren bei realistischen Abstaenden gut ein
    Millimeter. Die normrelevante Quelle gehoert deshalb auf die Achse.
    """
    for abstand_mm in (15.0, 20.0, 30.0, 40.0):
        dtheta = achswinkel_abweichung(Q_(5.0, "mm"), Q_(abstand_mm, "mm"))
        assert dtheta > NORM_ACHSWINKEL_TOLERANZ


def test_zentrierte_quelle_haelt_die_vorgabe():
    assert achswinkel_abweichung(Q_(0.0, "mm"), Q_(30.0, "mm")).m_as("deg") == 0.0


# ---------------------------------------------------------------------
# Lochblendenstapel im Rohr
# ---------------------------------------------------------------------

# Referenz: 2.5-mm-Strahl mit Normkonvergenz im 6-mm-Rohr, Zwischenblenden
# 3.0 mm. q = (3.0 - 1.5) / (1.25 + 1.5) = 0.545, n_min = ceil(2 + 1/q) = 4.
L_REF = Q_(71.6, "mm")
D_STRAHL_REF = Q_(2.5, "mm")
D_ROHR_REF = Q_(6.0, "mm")


def _stapel(n, **kw):
    return lochblendenstapel(L_REF, n, D_STRAHL_REF, D_ROHR_REF, **kw)


def _wandkonflikte(s, t=0.0, n_wand=600, n_ap=41):
    """Unabhaengige 2D-Strahlpruefung im Laengsschnitt.

    Eine Wandstelle ist ein Problem, wenn sie von einem Punkt der
    Eintrittsblende aus durch alle Loecher dazwischen erreichbar ist UND
    von einem Punkt der Austrittsblende aus ebenso.

    ``t`` gibt jeder Blende eine durchgehend zylindrische Bohrung: Kante
    bei ``z``, Steg bis ``z - t``, die Platte belegt die Wand dazwischen.
    Licht startet auch am Stegende von E -- so weit nach vorn kann Streulicht
    von der Lochwand der Eintrittsblende kommen.
    """
    z = s.z.m_as("mm")
    r = s.d.m_as("mm") / 2.0
    R = s.d_rohr.m_as("mm") / 2.0
    L, a = z[-1], r[0]
    ebenen = [(zk - dz, rk) for zk, rk in zip(z, r, strict=True) for dz in (0.0, t)]
    platten = [(zk - t, zk) for zk in z[1:-1]]

    def frei(y1, z1, y2, z2):
        for zb, rb in ebenen:
            zwischen = min(z1, z2) < zb < max(z1, z2)
            if zwischen and abs(y1 + (y2 - y1) * (zb - z1) / (z2 - z1)) > rb:
                return False
        return True

    ys = np.linspace(-a, a, n_ap)
    konflikte = 0
    for zw in np.linspace(0.01, L - t - 0.01, n_wand):
        if any(lo - 1e-6 <= zw <= hi + 1e-6 for lo, hi in platten):
            continue
        hell = any(frei(y, zs, R, zw) for y in ys for zs in (L, L - t))
        sichtbar = any(frei(y, -t, R, zw) for y in ys)
        konflikte += hell and sichtbar
    return konflikte


def test_blenden_liegen_gleichmaessig_von_fenster_bis_led():
    s = _stapel(5)
    assert s.z.m_as("mm") == pytest.approx([0.0, 17.9, 35.8, 53.7, 71.6])
    assert s.d.m_as("mm") == pytest.approx([2.5, 3.0, 3.0, 3.0, 2.5])


def test_spiel_setzt_nur_die_zwischenblenden():
    s = _stapel(4, spiel=Q_(0.1, "mm"))
    assert s.d.m_as("mm") == pytest.approx([2.5, 2.7, 2.7, 2.5])


def test_laenge_aus_kollimator_trifft_die_normkonvergenz():
    k = kollimator(D_STRAHL_REF)
    s = lochblendenstapel(k.l_noetig, 5, D_STRAHL_REF, D_ROHR_REF)
    assert s.theta_luft.m_as("deg") == pytest.approx(k.theta_luft.m_as("deg"))
    assert s.theta_medium.m_as("deg") == pytest.approx(1.5, abs=1e-6)
    assert s.ok_winkel


def test_zu_kurzer_stapel_reisst_die_konvergenz():
    s = lochblendenstapel(Q_(50.0, "mm"), 5, D_STRAHL_REF, D_ROHR_REF)
    assert not s.ok_winkel
    assert s.theta_medium > NORM_KONVERGENZ_MAX


def test_ohne_zwischenblenden_sieht_die_austrittsblende_die_wand():
    s = _stapel(2)
    assert s.reserve == pytest.approx([0.0])
    assert not s.ok_streulicht
    assert "mindestens 4 Blenden" in s.befund


@pytest.mark.parametrize("n", [3, 4, 5, 8])
def test_reserve_bei_gleicher_teilung_ist_q_mal_n_minus_2(n):
    q = (3.0 - 1.5) / (1.25 + 1.5)
    s = _stapel(n)
    assert s.reserve == pytest.approx(np.full(n - 1, q * (n - 2)))


def test_kleinste_dichte_blendenzahl():
    assert _stapel(5).n_min == 4
    assert not _stapel(3).ok_streulicht
    assert _stapel(4).ok_streulicht


def test_weiteres_rohr_braucht_weniger_blenden():
    """Mehr Abstand zwischen Loch und Wand verlaengert den Schatten."""
    eng = lochblendenstapel(L_REF, 5, D_STRAHL_REF, Q_(4.0, "mm"))
    weit = lochblendenstapel(L_REF, 5, D_STRAHL_REF, Q_(10.0, "mm"))
    assert weit.n_min < eng.n_min
    assert weit.reserve.min() > eng.reserve.min()


@pytest.mark.parametrize(("n", "dicht"), [(3, False), (5, True)])
def test_streulichtpruefung_stimmt_mit_der_strahlverfolgung_ueberein(n, dicht):
    """Gegenprobe der Schattenformel durch direktes Abtasten der Wand."""
    s = _stapel(n)
    assert s.ok_streulicht is dicht
    assert (_wandkonflikte(s) == 0) is dicht


def test_rohr_nicht_weiter_als_die_zwischenblenden_scheitert():
    with pytest.raises(ValueError, match="keinen Schatten"):
        lochblendenstapel(L_REF, 5, D_STRAHL_REF, Q_(3.0, "mm"))


def test_weniger_als_zwei_blenden_scheitert():
    with pytest.raises(ValueError, match="Mindestens zwei"):
        _stapel(1)


# ---------------------------------------------------------------------
# Umlenkspiegel
# ---------------------------------------------------------------------


def test_spiegel_in_der_mitte_symmetrischer_zwischenblenden():
    """n = 4: Blenden bei L/3 und 2L/3, Spiegel bei L/2.

    Beide Blenden versetzen um 2 delta (L/2)(L/3)/L = delta L/3; bei
    0.25 mm Spiel sind das 0.25 / 23.87 rad = 0.60 Grad.
    """
    s = _stapel(4)
    m = umlenkspiegel(s, L_REF / 2)
    erwartet = np.degrees(0.25 / (71.6 / 3.0))
    assert m.kipp_blenden.m_as("deg") == pytest.approx(erwartet)
    assert m.kipp_max == m.kipp_blenden
    assert m.strahlkipp_je_kipp == pytest.approx(1.0)


def test_kippgrenze_folgt_aus_dem_versatz_der_engsten_blende():
    """Nachrechnen ohne die Formel: Buendelmitte gegen Blendenmitte."""
    s = _stapel(5)
    zs = 30.0
    m = umlenkspiegel(s, Q_(zs, "mm"))
    delta = m.kipp_blenden.m_as("rad")
    L = 71.6
    # Abgewickelt: der LED-Zweig dreht um 2 delta um den Spiegelpunkt.
    e_strich = 2.0 * delta * (L - zs)
    versatz = []
    for zb in s.z.m_as("mm")[1:-1]:
        mitte_buendel = e_strich * zb / L
        mitte_blende = 0.0 if zb < zs else 2.0 * delta * (zb - zs)
        versatz.append(abs(mitte_buendel - mitte_blende))
    assert max(versatz) == pytest.approx(0.25)


def test_normgrenze_bindet_bei_viel_spiel():
    s = lochblendenstapel(L_REF, 5, D_STRAHL_REF, Q_(12.0, "mm"), spiel=Q_(2.0, "mm"))
    m = umlenkspiegel(s, Q_(30.0, "mm"))
    assert m.kipp_max == m.kipp_norm
    assert (m.kipp_norm * m.strahlkipp_je_kipp).m_as("deg") == pytest.approx(
        NORM_ACHSWINKEL_TOLERANZ.m_as("deg")
    )


def test_spiegel_naeher_am_fenster_streut_steiler():
    s = _stapel(5)
    nah = umlenkspiegel(s, Q_(10.0, "mm"))
    mitte = umlenkspiegel(s, Q_(30.0, "mm"))
    fern = umlenkspiegel(s, Q_(60.0, "mm"))
    assert nah.theta_streu_medium > mitte.theta_streu_medium > fern.theta_streu_medium


def _im_wasser(tan_luft):
    return np.degrees(np.arcsin(np.sin(np.arctan(tan_luft)) / N_WASSER))


def test_streuwinkel_wird_von_der_letzten_blende_vor_dem_spiegel_begrenzt():
    """Spiegel bei 50 mm hinter der Blende bei 35.8 mm: der Strahl vom
    unteren Rand der Austrittsblende ueber den oberen Rand dieser Blende
    ist der steilste, tan = (1.5 + 1.25) / 35.8."""
    m = umlenkspiegel(_stapel(5), Q_(50.0, "mm"))
    assert m.theta_streu_medium.m_as("deg") == pytest.approx(_im_wasser(2.75 / 35.8))


def test_streuwinkel_wird_vom_rohrrand_am_spiegel_begrenzt():
    """Spiegel bei 30 mm: der Strahl vom Rohrrand auf dem Spiegel zum
    unteren Rand der Austrittsblende passiert die Blende bei 17.9 mm noch
    (1.29 mm gegen 1.5 mm), tan = (3.0 + 1.25) / 30."""
    m = umlenkspiegel(_stapel(5), Q_(30.0, "mm"))
    assert m.theta_streu_medium.m_as("deg") == pytest.approx(_im_wasser(4.25 / 30.0))


def test_zehn_millimeter_spiegel_reicht_unter_45_grad():
    m = umlenkspiegel(_stapel(5), Q_(30.0, "mm"), kante=Q_(10.0, "mm"))
    assert m.ok_groesse
    assert m.rand.m_as("mm") == pytest.approx((10.0 - 3.0 / np.cos(np.pi / 4)) / 2)

    klein = umlenkspiegel(_stapel(5), Q_(30.0, "mm"), kante=Q_(4.0, "mm"))
    assert not klein.ok_groesse
    assert "zu klein" in klein.befund


def test_ohne_kante_bleibt_die_groessenpruefung_offen():
    m = umlenkspiegel(_stapel(5), Q_(30.0, "mm"))
    assert m.rand is None
    assert m.ok_groesse is None


@pytest.mark.parametrize("z_mm", [0.0, -5.0, 71.6, 80.0, 17.9])
def test_spiegel_ausserhalb_oder_auf_einer_blende_scheitert(z_mm):
    with pytest.raises(ValueError, match="Spiegel"):
        umlenkspiegel(_stapel(5), Q_(z_mm, "mm"))


# ---------------------------------------------------------------------
# Blendenzahl gegen Rohrdurchmesser
# ---------------------------------------------------------------------


@pytest.mark.parametrize("d_mm", [3.5, 4.0, 5.0, 6.0, 8.0, 10.0])
def test_blendenzahl_rohr_stimmt_mit_dem_stapel_ueberein(d_mm):
    k = blendenzahl_rohr(Q_(d_mm, "mm"), D_STRAHL_REF, n_blenden=5)
    s = lochblendenstapel(L_REF, 5, D_STRAHL_REF, Q_(d_mm, "mm"))
    assert int(k.n_min) == s.n_min
    assert float(k.reserve) == pytest.approx(s.reserve.min())


def test_blendenzahl_haengt_nicht_von_der_laenge_ab():
    """Schatten und Abschnitte wachsen beide linear mit der Laenge."""
    kurz = lochblendenstapel(Q_(30.0, "mm"), 5, D_STRAHL_REF, D_ROHR_REF)
    lang = lochblendenstapel(Q_(150.0, "mm"), 5, D_STRAHL_REF, D_ROHR_REF)
    assert kurz.n_min == lang.n_min
    assert kurz.reserve == pytest.approx(lang.reserve)


def test_blendenzahl_referenzwerte():
    """Tabelle fuer 2.5-mm-Strahl und 0.25 mm Spiel."""
    d = Q_(np.array([3.2, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0]), "mm")
    k = blendenzahl_rohr(d, D_STRAHL_REF)
    assert k.n_min.tolist() == [30, 13, 8, 5, 4, 4, 3]


def test_weiteres_rohr_braucht_nie_mehr_blenden():
    d = Q_(np.linspace(3.05, 15.0, 400), "mm")
    n = blendenzahl_rohr(d, D_STRAHL_REF).n_min
    assert np.all(np.diff(n) <= 0)


def test_ab_q_gleich_eins_genuegt_eine_zwischenblende():
    """q = 1 bei R = a + 2r, hier 1.25 + 3.0 = 4.25 mm, also 8.5 mm Rohr."""
    k = blendenzahl_rohr(Q_(np.array([8.5, 12.0, 50.0]), "mm"), D_STRAHL_REF)
    assert k.q[0] == pytest.approx(1.0)
    assert k.n_min.tolist() == [3, 3, 3]


def test_ohne_stufe_zwischen_loch_und_rohr_hilft_keine_blendenzahl():
    k = blendenzahl_rohr(Q_(np.array([2.8, 3.0, 3.01]), "mm"), D_STRAHL_REF)
    assert np.isnan(k.n_min[0])
    assert np.isnan(k.n_min[1])
    assert k.n_min[2] > 100


def test_mehr_spiel_verlangt_mehr_blenden():
    """Weitere Zwischenblenden verkleinern die Stufe zur Rohrwand."""
    eng = blendenzahl_rohr(Q_(5.0, "mm"), D_STRAHL_REF, spiel=Q_(0.1, "mm"))
    weit = blendenzahl_rohr(Q_(5.0, "mm"), D_STRAHL_REF, spiel=Q_(0.5, "mm"))
    assert weit.n_min > eng.n_min


# ---------------------------------------------------------------------
# Dicke der Blenden: Lochsteg und Fase
# ---------------------------------------------------------------------


def test_ohne_steg_rechnet_der_stapel_duenn():
    duenn = _stapel(5)
    null = _stapel(5, t_steg=Q_(0.0, "mm"))
    assert duenn.L_wirksam.m_as("mm") == pytest.approx(71.6)
    assert null.theta_luft.m_as("deg") == pytest.approx(duenn.theta_luft.m_as("deg"))
    assert np.nansum(duenn.streifen.m_as("mm")) == 0.0
    assert "Lochsteg" not in duenn.befund


def test_steg_verlaengert_die_wirksame_laenge():
    """Begrenzend sind die Kante von E und das Stegende von X."""
    s = _stapel(5, t_steg=Q_(1.0, "mm"))
    assert s.L_wirksam.m_as("mm") == pytest.approx(72.6)
    assert s.theta_luft.m_as("deg") == pytest.approx(np.degrees(np.arctan(2.5 / 72.6)))
    erwartet = etendue_koaxial(Q_(1.25, "mm"), Q_(1.25, "mm"), Q_(72.6, "mm"))
    assert s.G.m_as("mm**2") == pytest.approx(erwartet.m_as("mm**2"))


def test_steg_verkleinert_winkel_und_durchsatz():
    duenn = _stapel(5)
    dick = _stapel(5, t_steg=Q_(2.0, "mm"))
    assert dick.theta_medium < duenn.theta_medium
    verhaeltnis = (dick.G / duenn.G).to("dimensionless").magnitude
    assert verhaeltnis == pytest.approx((71.6 / 73.6) ** 2, rel=1e-3)


def test_steilster_strahl_je_blende():
    """tan = (a + r_k) / (L - z_k); an X der Randstrahl, an E nicht definiert."""
    steil = _stapel(5).theta_steil.m_as("deg")
    assert steil[0] == pytest.approx(np.degrees(np.arctan(2.5 / 71.6)))
    assert steil[3] == pytest.approx(np.degrees(np.arctan(2.75 / 17.9)))
    assert np.isnan(steil[-1])
    assert np.all(np.diff(steil[:-1]) > 0)  # zur LED hin steiler


def test_randstreifen_ist_steg_mal_tangens():
    s = _stapel(5, t_steg=Q_(1.0, "mm"))
    erwartet = 1.0 * np.tan(s.theta_steil.m_as("rad"))
    assert s.streifen.m_as("mm") == pytest.approx(erwartet, nan_ok=True)
    assert s.streifen.m_as("mm")[3] == pytest.approx(0.154, abs=1e-3)
    assert s.streifen.m_as("mm")[0] == pytest.approx(0.035, abs=1e-3)
    assert "Lochsteg 1.00 mm" in s.befund


def test_senker_reicht_fuer_den_normalen_stapel():
    assert _stapel(5).ok_fase


def test_kurzer_dichter_stapel_braucht_eine_steilere_fase():
    """Letzte Zwischenblende 3.3 mm vor E: der Strahl kommt mit 39.5 Grad an."""
    s = lochblendenstapel(
        Q_(30.0, "mm"), 10, D_STRAHL_REF, D_ROHR_REF, fasenwinkel=Q_(30.0, "deg")
    )
    assert np.nanmax(s.theta_steil.m_as("deg")) == pytest.approx(39.5, abs=0.1)
    assert not s.ok_fase
    assert "Fase (30 deg)" in s.befund
    assert lochblendenstapel(Q_(30.0, "mm"), 10, D_STRAHL_REF, D_ROHR_REF).ok_fase


def test_schattenpruefung_bleibt_mit_steg_konservativ():
    """Die Reserve rechnet duenn; mit Steg gibt es erst recht keinen Konflikt."""
    s = _stapel(4, t_steg=Q_(1.0, "mm"))
    assert s.ok_streulicht
    assert s.reserve == pytest.approx(_stapel(4).reserve)
    assert _wandkonflikte(s, t=1.0) == 0
