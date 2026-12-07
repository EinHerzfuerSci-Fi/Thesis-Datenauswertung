"""
Radiometrisches Signalbudget fuer den 90-Grad-Pfad (Schritt 4 der Auslegung).

Kette:  LED -> Eintrittsfenster -> Bestrahlungsstaerke -> Streuvolumen
        -> Etendue -> Austrittsfenster -> Detektorapertur -> ADC-Counts -> SNR

Alle Groessen als pint-Quantities. Baut auf optische_auslegung.py auf;
die Registry kommt aus einheiten.py.

Formelbezug: Formelsammlung Messkammer, Rev. 2, Abschnitte 2.1, 4.1, 5.1 bis 5.3.
Hardwaredaten: ams-OSRAM TCS3448 Datasheet DS001121 v2-00, Tab. 6 und 7.
Pruefungen: tests/test_signalbudget.py.

=============================================================================
WARNUNG ZUR GENAUIGKEIT

Dieses Modul liefert eine GROESSENORDNUNGSABSCHAETZUNG, keine Vorhersage.
Die drei groessten Unsicherheitsquellen:

1. p_tilde(90 deg) -- Platzhalterwert. Geht linear ein. Aus Petzold (1972)
   bzw. Mobley (1994) Kap. 3 belegen.
2. k_b (Streukoeffizient pro NTU) -- Platzhalterwert. Geht linear ein.
   Aus eigener Formazin-Verduennungsreihe bestimmen.
3. Responsivitaet -- Datenblatt-Streuung allein +/-25 % (NIR: 5486..9142).
   Zusaetzlich ist sie unter DIFFUSEM Licht gemessen; ein enger Strahl
   innerhalb des 37-Grad-Akzeptanzkegels liefert mehr Counts pro
   Bestrahlungsstaerke. Die Rechnung ist insofern konservativ, aber der
   Faktor ist unbekannt und muss kalibriert werden.

Nutze das Ergebnis fuer die Frage "Faktor 10 daneben oder nicht?", nicht
fuer die Frage "wie viele Counts genau?".
=============================================================================
"""

import numpy as np

from einheiten import Q_, ureg  # noqa: F401  -- ureg fuer Notebook-Importe
from optische_auslegung import (
    N_GLAS,
    N_LUFT,
    N_WASSER,
    etendue_koaxial,
    etendue_referenz,
    fenster_transmission,
    fresnel_R,
    halb_winkel,
    k_max,
    kreis_flaeche_d,
    snells_gesetz,
)

# ---------------------------------------------------------------------------
# Hardwaredaten TCS3448 (Datenblatt DS001121 v2-00)
# ---------------------------------------------------------------------------

# Tab. 6: Bestrahlungsstaerke-Responsivitaet, AGAIN 1024x, t_int 27.8 ms,
# gemessen bei Ee = 155 mW/m^2. Typ-Werte in counts.
RESP_REF_COUNTS = {
    "F1": 8930, "F2": 2522, "FZ": 2832, "F3": 947, "F4": 3766,
    "FY": 3644, "F5": 1595, "FXL": 4715, "F6": 3311, "F7": 5092,
    "F8": 930, "NIR": 7314, "FD": 4064, "VIS": 1205,
}
RESP_REF_EE = Q_(155, "mW/m**2")
RESP_REF_GAIN = "1024x"
RESP_REF_TINT = Q_(27.8, "ms")

# Tab. 7: optische Verstaerkungsverhaeltnisse, relativ zu 128x.
# Die Werte 0.5x..16x sind im Datenblatt mit 1000 multipliziert angegeben
# ("for easier readability") und hier zurueckskaliert.
GAIN_RATIO = {
    "0.5x": 2.9e-3, "1x": 7.05e-3, "2x": 15.3e-3, "4x": 31.4e-3,
    "8x": 61.05e-3, "16x": 123.02e-3, "32x": 1 / 4.04, "64x": 1 / 2.0,
    "128x": 1.0, "256x": 2.05, "512x": 4.3, "1024x": 8.3, "2048x": 17.6,
}

ADC_SCHRITT = Q_(2.78, "us")      # t_int = (ATIME+1)(ASTEP+1) * 2.78 us
T_INT_STANDARD = Q_(100, "ms")   # Voreinstellung der Integrationszeit
ADC_MAX_COUNTS = 65535
ADC_RAUSCHEN_REL = 5e-4           # 0.05 % vom Vollausschlag
DUNKEL_COUNTS = 5                 # Max bei 512x / 98 ms

# ---------------------------------------------------------------------------
# ADC-Kenngroessen (Abschnitt 5.3)
# ---------------------------------------------------------------------------

def adc_vollausschlag(t_int):
    """Vollausschlag in counts, begrenzt auf 65535.

        ADC_fullscale = (ATIME+1) * (ASTEP+1) = t_int / 2.78 us
    """
    fs = (t_int / ADC_SCHRITT).to("dimensionless").magnitude
    return min(ADC_MAX_COUNTS, fs)


def rauschen_counts(t_int, dunkel=DUNKEL_COUNTS):
    """Rauschgrenze in counts: ADC-Rauschen + Dunkelwert.

    Konservativ als Summe angesetzt statt quadratisch addiert -- die beiden
    Beitraege sind nicht sauber als unabhaengig belegt. Schrotrauschen ist
    hier NICHT enthalten; bei sehr kleinen Signalen dominiert ohnehin das
    ADC-Rauschen.
    """
    return ADC_RAUSCHEN_REL * adc_vollausschlag(t_int) + dunkel


def responsivitaet(kanal="NIR", gain="2048x", t_int=T_INT_STANDARD):
    """Responsivitaet in counts pro Bestrahlungsstaerke, auf Betriebspunkt skaliert.

    Skalierung: linear in der Integrationszeit, ueber GAIN_RATIO in der
    Verstaerkung. Beides relativ zum Datenblatt-Messpunkt.
    """
    r_ref = RESP_REF_COUNTS[kanal] / RESP_REF_EE
    f_gain = GAIN_RATIO[gain] / GAIN_RATIO[RESP_REF_GAIN]
    f_zeit = (t_int / RESP_REF_TINT).to("dimensionless").magnitude
    return (r_ref * f_gain * f_zeit).to("count / (W/m**2)")


# ---------------------------------------------------------------------------
# Streuung (Abschnitt 2.1, 2.2)
# ---------------------------------------------------------------------------

def streukoeffizient(truebung, k_b):
    """b aus Truebung.

    truebung : Q_(x, 'dimensionless'), interpretiert als NTU
    k_b      : Q_(x, '1/m'), Streukoeffizient pro NTU

    PLATZHALTER-BEZIEHUNG. k_b ist geometrie- und wellenlaengenabhaengig
    und muss aus einer eigenen Formazin-Verduennungsreihe bestimmt werden.
    """
    return (truebung * k_b).to("1/m")


def volumenstreufunktion(b, p_tilde_90):
    """beta(90 deg) = b * p_tilde(90 deg).

    p_tilde_90 : Q_(x, '1/sr'). Isotrop waere 1/(4 pi) = 0.0796 /sr.
                 Natuerliche Gewaesser und Formazin liegen um Groessen-
                 ordnungen darunter. Aus Petzold (1972) belegen.
    """
    return (b * p_tilde_90).to("1/(m*sr)")


def streuleistung(E, beta_90, G, ell):
    """Detektierte Streuleistung.

        Phi_det = E * beta(90) * G * ell

    Diese Form vermeidet die getrennte Abschaetzung von Streuvolumen und
    Raumwinkel, die sich gegenseitig bedingen und leicht doppelt gezaehlt
    werden.

    ACHTUNG, Gueltigkeitsbereich: ``ell = d_strahl`` setzt voraus, dass der
    Anregungsstrahl das Sichtfeld des Detektors AUSFUELLT. Ist das Sichtfeld
    breiter als der Strahl -- in der Messkammer 14 mm gegen 2.5 mm --, sieht
    nur ein Teil der Detektorstrahlen den Strahl, und die Formel
    ueberschaetzt um ein Mehrfaches. Dann ``ell`` durch
    ``messkammer.ueberlapp_kegel_strahl(...).ell_eff`` ersetzen, das die
    Detektorstrahlen tatsaechlich durch die Geometrie verfolgt.
    """
    return (E * beta_90 * G * ell).to("W")


def daempfung(c, weg):
    """Strahlschwaechung ueber eine Wegstrecke: exp(-c * weg)."""
    return float(np.exp(-(c * weg).to("dimensionless").magnitude))


# ---------------------------------------------------------------------------
# Gesamtbudget
# ---------------------------------------------------------------------------

def signalbudget(
    phi_led,            # optische LED-Leistung in die Kammer
    d_strahl,           # Durchmesser des Anregungsstrahls
    G,                  # Etendue des Detektionspfads (aus etendue.py)
    A_detektor,         # AKTIVE Photodiodenflaeche, nicht die Blende
    truebung,           # Truebung in NTU (dimensionslos uebergeben)
    k_b,                # Streukoeffizient pro NTU  [PLATZHALTER]
    p_tilde_90,         # normierte Phasenfunktion bei 90 deg [PLATZHALTER]
    weg_ein,            # Weg Eintrittsfenster -> Streuvolumen
    weg_aus,            # Weg Streuvolumen -> Austrittsfenster
    kanal="NIR",
    gain="2048x",
    t_int=T_INT_STANDARD,
    c_gesamt=None,      # Strahlschwaechungskoeffizient; default = b
):
    """Vollstaendige radiometrische Kette bis SNR.

    A_detektor ist die AKTIVE Photodiodenflaeche (Optical Design Guide),
    nicht die Blendenoeffnung. Die Responsivitaet aus Tab. 6 ist auf die
    Bestrahlungsstaerke am Sensor bezogen; Phi_det verteilt sich auf die
    aktive Flaeche, nicht auf die davor sitzende Blende. Beide gleich-
    zusetzen verfaelscht das Ergebnis um A_Blende/A_aktiv -- die Etendue G
    hat die Blendenwirkung bereits vollstaendig erfasst, ein zweites Mal
    darf sie nicht eingehen.

    Rueckgabe: dict mit allen Zwischengroessen, damit im Bericht
    nachvollziehbar ist, wo das Signal verloren geht. Der Schluessel
    'gesaettigt' ist zu pruefen, bevor counts oder SNR verwendet werden.
    """
    T_fenster = fenster_transmission()

    # 1) Anregungsseite
    A_strahl = kreis_flaeche_d(d_strahl)
    phi_in = phi_led * T_fenster
    E_roh = (phi_in / A_strahl).to("W/m**2")

    # 2) Streuung
    b = streukoeffizient(truebung, k_b)
    beta_90 = volumenstreufunktion(b, p_tilde_90)
    c = b if c_gesamt is None else c_gesamt

    E = E_roh * daempfung(c, weg_ein)

    # 3) Detektionsseite
    ell = d_strahl
    phi_det = streuleistung(E, beta_90, G, ell)
    phi_det = phi_det * daempfung(c, weg_aus) * T_fenster

    # 4) Umsetzung in Counts
    E_det = (phi_det / A_detektor).to("W/m**2")
    R = responsivitaet(kanal, gain, t_int)
    counts_linear = (E_det * R).to("count").magnitude

    # Der ADC ist bei (ATIME+1)(ASTEP+1) am Anschlag, spaetestens bei 65535.
    # Ohne diese Klemmung meldet das Modell Counts weit oberhalb des
    # Vollausschlags und daraus ein SNR, das der Sensor nie liefern kann.
    vollausschlag = adc_vollausschlag(t_int)
    gesaettigt = counts_linear > vollausschlag
    counts = min(counts_linear, vollausschlag)

    # 5) Rauschen
    sigma = rauschen_counts(t_int)
    snr = counts / sigma

    return {
        "T_fenster": T_fenster,
        "E_roh": E_roh,
        "b": b,
        "beta_90": beta_90,
        "E_streuvolumen": E,
        "phi_det": phi_det,
        "E_det": E_det,
        "responsivitaet": R,
        "counts": counts,
        "counts_linear": counts_linear,
        "gesaettigt": gesaettigt,
        "vollausschlag": vollausschlag,
        "rauschen": sigma,
        "SNR": snr,
    }


def stoerlicht_fresnel(phi_led, unterdrueckung=1.0):
    """Grobabschaetzung des Rueckreflexes von der Fensteraussenflaeche.

    unterdrueckung : Restanteil, der nach Verkippung des Fensters und
                     Auftreffen auf geschwaerzten Flaechen noch den
                     Detektor erreicht. 1.0 = keine Massnahme,
                     1e-3 = gut unterdrueckt.

    Eine Lichtfalle gibt es in der Kammer nicht. Jede schwarze Flaeche
    wirft selbst noch einige Prozent diffus zurueck; 1e-3 ist mit einer
    einzigen Auftreffstelle ueber deren Reflexionsgrad allein nicht zu
    erreichen, sondern braucht zusaetzlich Geometrie (Abstand, Winkel)
    oder eine zweite Auftreffstelle.

    Vergleiche das Ergebnis mit phi_det aus signalbudget(): liegt es in
    derselben Groessenordnung, ist die Messung bei kleiner Truebung
    nicht moeglich, egal wie das Rauschbudget aussieht.
    """
    return (phi_led * fresnel_R(N_LUFT, N_GLAS) * unterdrueckung).to("W")


def stoerlicht_wand(phi_strahl, G, abstand, r_wand, r_sicht=None):
    """Grobabschaetzung des Stoerlichts vom Strahlfleck auf der schwarzen Wand.

    Gegenueber Port C sitzt keine Lichtfalle, sondern eine geschwaerzte
    Wand. Der Strahl endet auf ihr, und der Fleck wirft den Anteil
    ``r_wand`` seiner Leistung diffus (lambertsch) in die Kammer zurueck.

    Direkt sehen darf der Detektor den Fleck nicht; das prueft
    ``messkammer.strahlende_sichtbar`` geometrisch. Seine Strahldichte
    liegt um den Faktor ``r_wand / (pi * beta_90 * ell)`` ueber der des
    Streulichts -- mit den Platzhalterwerten bei 1 NTU und 5 % Reflexion
    rund vier Dekaden.

    Uebrig bleibt der Weg ueber eine zweite Flaeche: der Fleck beleuchtet
    die geschwaerzten Waende, die der Detektor sieht, und die werfen
    ihrerseits den Anteil ``r_sicht`` zurueck::

        E_2    = r_wand * phi_strahl / (pi * abstand**2)
        L_2    = r_sicht * E_2 / pi
        Phi_st = L_2 * G

    Angenommen ist, dass das ganze Sichtfeld auf solcher Wand endet.
    ``G`` ist dieselbe Etendue wie in :func:`streuleistung`; das
    Verhaeltnis zu ``phi_det`` haengt damit nicht davon ab, wie G
    definiert ist.

    Der Beitrag ist ein Offset proportional zur LED-Leistung, keine
    Funktion der Truebung. Er laesst sich als Nullwert abziehen, driftet
    aber mit Belag auf den Waenden. Er waechst mit dem Produkt der beiden
    Reflexionsgrade -- bei gleicher Beschichtung quadratisch --, und die
    gelten **bei 860 nm**: im Sichtbaren schwarz heisst im NIR nicht
    schwarz.

    phi_strahl : Strahlleistung an der Wand, naeherungsweise phi_led * T_fenster.
    G          : Etendue des Detektionspfads, wie in signalbudget().
    abstand    : EFFEKTIVER Abstand Fleck -> Waende im Sichtfeld, die
                 Kosinusfaktoren eingerechnet: a / sqrt(cos_Fleck * cos_Wand).
                 In der Messkammer liegt die Sichtfeldmitte auf der Wand
                 mit Port B rund 19.5 mm vom Fleck, beide Kosinus 0.71 --
                 effektiv 27.6 mm, eine Kammerbreite.
    r_wand     : diffuser Reflexionsgrad der Wand am Strahlfleck.
    r_sicht    : Reflexionsgrad der Waende im Sichtfeld; None = r_wand.

    Vergleiche das Ergebnis wie bei stoerlicht_fresnel() mit phi_det.
    """
    r_sicht = r_wand if r_sicht is None else r_sicht
    E_2 = r_wand * phi_strahl / (np.pi * abstand**2)
    L_2 = r_sicht * E_2 / Q_(np.pi, "sr")
    return (L_2 * G).to("W")


def bericht(ergebnis):
    """Formatierte Ausgabe der Kette."""
    e = ergebnis
    print(f"  Fenstertransmission     {e['T_fenster']:.4f}")
    print(f"  E vor Kammer            {e['E_roh'].to('W/m**2').magnitude:12.3f} W/m^2")
    print(f"  b                       {e['b'].to('1/m').magnitude:12.4f} 1/m")
    print(f"  beta(90 deg)            {e['beta_90'].to('1/(m*sr)').magnitude:12.3e} 1/(m sr)")
    print(f"  E im Streuvolumen       {e['E_streuvolumen'].to('W/m**2').magnitude:12.3f} W/m^2")
    print(f"  Phi_det                 {e['phi_det'].to('pW').magnitude:12.3f} pW")
    print(f"  E an der Apertur        {e['E_det'].to('W/m**2').magnitude:12.3e} W/m^2")
    print(f"  Counts (Signal)         {e['counts']:12.2f}")
    print(f"  Vollausschlag           {e['vollausschlag']:12.0f}")
    print(f"  Rauschgrenze            {e['rauschen']:12.2f} counts")
    print(f"  SNR                     {e['SNR']:12.2f}")
    if e["gesaettigt"]:
        print(f"  ADC GESAETTIGT          {e['counts_linear']:12.0f} counts linear "
              f"({e['counts_linear'] / e['vollausschlag']:.1f}x Vollausschlag)")
        urteil = "UNGUELTIG -- ADC im Anschlag, t_int oder Verstaerkung senken"
    elif e["SNR"] >= 3:
        urteil = "ausreichend"
    else:
        urteil = "NICHT ausreichend (Ziel SNR >= 3)"
    print(f"  Urteil                  {urteil}")


# ---------------------------------------------------------------------------
# Gate: Obergrenzenpruefung (Schritt 2 der Auslegung)
# ---------------------------------------------------------------------------

def gate_obergrenze(
    theta_wasser_norm,      # Normwinkel IM MEDIUM, halb
    A_aktiv,                # aktive Photodiodenflaeche (Optical Design Guide)
    truebung_min,           # kleinste geforderte Truebung in NTU
    phi_led_max,            # thermisch vertretbare LED-Leistung in die Kammer
    d_strahl,
    k_b,                    # [PLATZHALTER bis eigene Messreihe vorliegt]
    p_tilde_90,             # [PLATZHALTER bis aus Petzold belegt]
    weg_ein,
    weg_aus,
    kanal="NIR",
    gain="2048x",
    t_int=T_INT_STANDARD,
    n_mittelung=1,
    snr_ziel=3.0,
    ausgabe=True,
):
    """Prueft, ob das Konzept mit einem reinen Blendenpaar ueberhaupt tragen kann.

    Rechnet das Signalbudget mit der PHYSIKALISCHEN OBERGRENZE der Etendue,

        G_max = A_aktiv * Omega(theta_Luft) = G0 * k_max

    also mit dem Wert, den keine Blendengeometrie ueberschreiten kann
    (Etendue-Erhaltung, Formelsammlung Abschnitt 3.6). Alle Betriebsparameter
    sind auf ihren guenstigsten zumutbaren Wert zu setzen -- das Ergebnis ist
    das absolute Optimum dieser Sensor- und Normkombination.

    Diese Pruefung gehoert VOR die Blendenwahl. Reisst sie, ist jede
    Blendenoptimierung verlorene Zeit, weil die Konzeptaenderung ohnehin
    alle Randbedingungen verschiebt.

    Rueckgabe: dict mit 'bestanden' (bool), 'urteil' (str) und allen
    Zwischengroessen fuer die Dokumentation.
    """
    th_a = snells_gesetz(theta_wasser_norm, N_WASSER, N_LUFT)
    k = k_max(th_a)
    G0 = etendue_referenz(A_aktiv)
    G_max = (G0 * k).to("m**2 * sr")

    erg = signalbudget(
        phi_led=phi_led_max,
        d_strahl=d_strahl,
        G=G_max,
        A_detektor=A_aktiv,
        truebung=truebung_min,
        k_b=k_b,
        p_tilde_90=p_tilde_90,
        weg_ein=weg_ein,
        weg_aus=weg_aus,
        kanal=kanal,
        gain=gain,
        t_int=t_int,
    )

    # Mittelung ueber n Einzelmessungen: wirkt nur gegen unkorreliertes
    # Rauschen, NICHT gegen Drift.
    snr = erg["SNR"] * np.sqrt(n_mittelung)
    reserve = snr / snr_ziel

    if erg["gesaettigt"]:
        urteil = ("UNGUELTIG -- ADC bereits an der Obergrenze gesaettigt. "
                  "t_int oder Verstaerkung senken und erneut pruefen.")
        bestanden = False
    elif snr >= 10 * snr_ziel / 3:
        urteil = "BESTANDEN mit Reserve -- Blendenwahl ist freie Optimierung"
        bestanden = True
    elif snr >= snr_ziel:
        urteil = ("BESTANDEN, aber knapp -- d2/d1 muss ausgereizt werden, "
                  "keine Toleranz fuer Verluste")
        bestanden = True
    else:
        urteil = ("GERISSEN -- keine Blendengeometrie rettet das. "
                  "Auswege: (1) untere Messbereichsgrenze anheben, "
                  "(2) A_aktiv per SMUX vergroessern, "
                  "(3) Sammeloptik (Gewinn bis Faktor 1/k_max), "
                  "(4) anderer Sensor")
        bestanden = False

    ergebnis = {
        "theta_wasser": theta_wasser_norm,
        "theta_luft": th_a,
        "k_max": k,
        "G0": G0,
        "G_max": G_max,
        "A_aktiv": A_aktiv,
        "counts": erg["counts"],
        "gesaettigt": erg["gesaettigt"],
        "rauschen": erg["rauschen"],
        "SNR_einzeln": erg["SNR"],
        "SNR": snr,
        "reserve": reserve,
        "bestanden": bestanden,
        "urteil": urteil,
        "budget": erg,
    }

    if ausgabe:
        print("=== Gate: Obergrenze der Etendue ===")
        print(f"  theta_Wasser (Norm)     {theta_wasser_norm.to('deg').magnitude:10.2f} deg")
        print(f"  theta_Luft              {th_a.to('deg').magnitude:10.2f} deg")
        print(f"  k_max                   {k.magnitude:10.4f}")
        print(f"  G0                      {G0.to('m**2*sr').magnitude:10.3e} m^2 sr")
        print(f"  G_max                   {G_max.to('m**2*sr').magnitude:10.3e} m^2 sr")
        print(f"  Counts bei {truebung_min.magnitude:g} NTU     {erg['counts']:10.2f}")
        print(f"  Rauschgrenze            {erg['rauschen']:10.2f} counts")
        print(f"  SNR (Einzelmessung)     {erg['SNR']:10.2f}")
        print(f"  SNR (n={n_mittelung})            {snr:10.2f}")
        print(f"  Reserve zum Ziel        {reserve:10.2f}x")
        print(f"  {ergebnis['urteil']}")

    return ergebnis


if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Beispiellauf -- ALLE Streuparameter sind Platzhalter
    # -----------------------------------------------------------------------
    # Beispielgeometrie: d1 = d2 = 2 mm bei Omega_theta = 25 deg (voll, im
    # Wasser). Die Etendue kommt aus der geschlossenen koaxialen Form, nicht
    # aus der Fernfeldnaeherung A1*A2/L**2 -- die liegt hier zwar nur 4.5 %
    # daneben, weil L = 6.6 mm gegenueber 2 mm Blenden gross ist, bricht aber
    # zusammen, sobald L in die Groessenordnung der Blenden kommt.
    theta_a = snells_gesetz(halb_winkel(Q_(25.0, "deg")), N_WASSER, N_LUFT)
    d_blende = Q_(2.0, "mm")
    L_blende = (2 * d_blende) / (2 * np.tan(theta_a.m_as("rad")))
    G_2mm = etendue_koaxial(d_blende / 2, d_blende / 2, L_blende).to("m**2 * sr")
    print(f"Beispielgeometrie: d1 = d2 = {d_blende:~P}, L = {L_blende.to('mm'):.2f~P}, "
          f"G = {G_2mm.magnitude:.3e} m^2 sr")

    budgets = {}
    for ntu in (1, 10, 100):
        print(f"\n=== Truebung {ntu} NTU, LED 1 mW, 2048x, 100 ms ===")
        erg = signalbudget(
            phi_led=Q_(1, "mW"),
            d_strahl=Q_(3, "mm"),
            G=G_2mm,
            A_detektor=kreis_flaeche_d(Q_(2, "mm")),   # PLATZHALTER: aus Optical Design Guide
            truebung=Q_(ntu, "dimensionless"),
            k_b=Q_(0.25, "1/m"),          # PLATZHALTER
            p_tilde_90=Q_(2e-3, "1/sr"),  # PLATZHALTER
            weg_ein=Q_(9, "mm"),
            weg_aus=Q_(9, "mm"),
        )
        budgets[ntu] = erg
        bericht(erg)

    print()
    gate_obergrenze(
        theta_wasser_norm=Q_(12.5, "deg"),   # PLATZHALTER: aus ISO 7027-1
        A_aktiv=kreis_flaeche_d(Q_(2, "mm")),        # PLATZHALTER: aus Optical Design Guide
        truebung_min=Q_(1, "dimensionless"),
        phi_led_max=Q_(5, "mW"),
        d_strahl=Q_(3, "mm"),
        k_b=Q_(0.25, "1/m"),                 # PLATZHALTER
        p_tilde_90=Q_(2e-3, "1/sr"),         # PLATZHALTER
        weg_ein=Q_(9, "mm"),
        weg_aus=Q_(9, "mm"),
        t_int=Q_(180, "ms"),
        n_mittelung=16,
    )

    print(f"\nRueckreflex ohne Massnahme: "
          f"{stoerlicht_fresnel(Q_(1, 'mW')).to('uW').magnitude:.1f} uW")
    print("Zum Vergleich Phi_det bei 1 NTU: rund 0.05 nW.")
    print("-> Der Reflex ist um Groessenordnungen groesser als das Nutzsignal.")
    print("   Verkippung und geschwaerzte Flaechen sind nicht optional.")

    # Keine Lichtfalle gegenueber Port C, sondern eine schwarze Wand. Ihr
    # Reflexionsgrad bei 860 nm ist unbekannt -- daher zwei Werte.
    phi_det_1ntu = budgets[1]["phi_det"]
    print("\nStrahlfleck auf der schwarzen Wand, ueber eine zweite Wand zum Detektor:")
    for r in (0.05, 0.20):  # PLATZHALTER: Reflexionsgrad der Beschichtung bei 860 nm
        st = stoerlicht_wand(
            phi_strahl=Q_(1, "mW") * fenster_transmission(),
            G=G_2mm,
            abstand=Q_(27.6, "mm"),  # effektiv eine Kammerbreite
            r_wand=r,
        )
        verhaeltnis = (st / phi_det_1ntu).to("dimensionless").magnitude
        print(f"  R = {r:4.0%}: {st.to('nW').magnitude:8.3f} nW "
              f"= {verhaeltnis:6.1f}x Phi_det bei 1 NTU")
    print("-> Schon bei 5 % so gross wie das Nutzsignal bei 1 NTU, bei 20 % mehr")
    print("   als eine Dekade darueber. Als Nullwert abziehbar, aber er driftet mit")
    print("   Belag und waechst quadratisch mit R. ell = d_strahl ueberschaetzt das")
    print("   Nutzsignal zudem (siehe streuleistung); das Verhaeltnis ist eher groesser.")
