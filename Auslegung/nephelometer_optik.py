"""Auslegung des Nephelometer-Strahlengangs nach ISO 7027-1:2016, 5.3.1.1.

Emitter: OSRAM SFH 4551 (860 nm, Halbwinkel ±10°, Chip 0,3 mm, Dom R ≈ 2 mm)
Kollimator: Plankonvexlinse f = 30 mm, Ø 6 mm
Faltspiegel 45°, Blende Ø 5 mm vor dem Spiegel, Blendenplatte in 10-mm-Öffnung

Alle Längen in mm, Winkel in Grad, Leistungen in mW.
Unsicherheiten über `uncertainties.ufloat`; fehlt das Paket, läuft
alles mit nackten Floats (dann ohne Fehlerfortpflanzung).

Einheiten bewusst ohne pint, damit ufloat/umath sauber durchlaufen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

try:
    from uncertainties import ufloat
    from uncertainties import umath as um
except ImportError:  # Fallback ohne Fehlerfortpflanzung
    def ufloat(nominal, std_dev=0.0):  # noqa: D103
        return float(nominal)

    um = math


def deg(x):
    return um.degrees(x)


def rad(x):
    return um.radians(x)


# --------------------------------------------------------------------------
# Eingangsgrößen (Nennwert, Unsicherheit)
# --------------------------------------------------------------------------

@dataclass
class Led:
    chip: float = 0.3               # Kantenlänge aktiver Chip
    dome_r: float = ufloat(2.0, 0.05)
    chip_depth: float = ufloat(2.6, 0.2)   # Chip hinter Domspitze (2,4–2,8)
    n_epoxy: float = ufloat(1.53, 0.02)
    half_angle: float = 10.0        # Halbwinkel Abstrahlung (Rechteckprofil)
    I_e: float = ufloat(270, 30)    # mW/sr bei 100 mA (Gruppe ±11 %)


@dataclass
class Lens:
    f: float = ufloat(30.0, 0.5)
    d: float = 6.0
    t_center: float = ufloat(1.5, 0.3)
    n: float = 1.517                # N-BK7 @ 860 nm
    r_fresnel: float = 0.04         # je Fläche, unbeschichtet


@dataclass
class Layout:
    a_offset: float = ufloat(2.0, 0.5)   # Quelle sitzt a = f + a_offset (konvergent)
    d_blende: float = 5.0                # Blende vor dem Spiegel
    d_durchlass: float = 5.8             # IR-Durchlass in der Blendenplatte
    decenter: float = ufloat(0.0, 0.5)   # Toleranzstapel LED/Linse/Spiegel
    mirror_side: float = 10.0
    mirror_refl: float = ufloat(0.90, 0.03)
    L_blende_to_plate: float = 20.0      # Weg Blende -> Blendenplatte
    bore: float = 10.0                   # Öffnung zur Kammer
    web: float = 1.0                     # Steg zwischen den Öffnungen
    d_led2: float = 2.8                  # Öffnung zweite LED


@dataclass
class Detector:
    L_water: float = ufloat(15.0, 0.3)   # Messvolumen -> Fensterinnenseite
    t_window: float = ufloat(2.0, 0.1)   # PMMA
    L_air: float = ufloat(3.0, 0.3)      # Fensteraußenseite -> Aperturblende
    n_water: float = 1.33
    n_pmma: float = 1.48
    omega_target: float = 25.0           # Ziel-Aperturwinkel in Wasser (20–30°)


led, lens, lay, det = Led(), Lens(), Layout(), Detector()


# --------------------------------------------------------------------------
# 1. Scheinbare Quelle der LED (Abbildung an der Domfläche)
# --------------------------------------------------------------------------
# n1/s_o + n2/s_i = (n2 - n1)/R ; Kugelmittelpunkt auf der Epoxidseite -> R < 0
n1, n2 = led.n_epoxy, 1.0
s_o = led.chip_depth
inv_si = (n2 - n1) / (-led.dome_r) - n1 / s_o
s_i = 1 / inv_si                       # negativ = virtuelles Bild hinter dem Dom
src_behind_tip = -s_i
mag = -(n1 * s_i) / (n2 * s_o)
src_size = led.chip * mag

# --------------------------------------------------------------------------
# 2. Linse: BFL, Positionierung, Konvergenz, Restdivergenz
# --------------------------------------------------------------------------
bfl = lens.f - lens.t_center / lens.n            # Planfläche zur LED
a = lens.f + lay.a_offset                        # Quellabstand (Hauptebene)
b = 1 / (1 / lens.f - 1 / a)                     # Bildweite -> Fokus hinter der Linse
conv_half = deg(um.atan((lens.d / 2) / b))       # Konvergenz-Halbwinkel
div_src = deg(um.atan(src_size / (2 * lens.f))) # Unschärfe aus Quellgröße
ray_max = conv_half + div_src                    # größter Strahlwinkel zur Achse
tip_to_plane = bfl + lay.a_offset - src_behind_tip

# --------------------------------------------------------------------------
# 3. Leistungsbudget
# --------------------------------------------------------------------------
cap_half = deg(um.atan((lens.d / 2) / a))        # von der Linse erfasster Halbwinkel
frac_lens = (cap_half / led.half_angle) ** 2     # Rechteckprofil, Kleinwinkel
omega_lens = math.pi * (lens.d / 2) ** 2 / a**2  # sr
P_lens_in = led.I_e * omega_lens
P_lens_out = P_lens_in * (1 - lens.r_fresnel) ** 2
frac_blende = (lay.d_blende / lens.d) ** 2
P_blende = P_lens_out * frac_blende
P_mirror = P_blende * lay.mirror_refl

# Strahl an der Blendenplatte
beam_at_plate = lay.d_blende * (1 - lay.L_blende_to_plate / b) \
    + 2 * lay.L_blende_to_plate * um.tan(rad(div_src))
margin_plate = (lay.d_durchlass - beam_at_plate) / 2 - abs(lay.decenter)

# --------------------------------------------------------------------------
# 4. Spiegel 45°: Fußabdruck
# --------------------------------------------------------------------------
foot_long = lay.d_blende / math.cos(math.radians(45))
foot_short = lay.d_blende
margin_mirror_straight = (lay.mirror_side - foot_long) / 2
margin_mirror_diag = (lay.mirror_side * math.sqrt(2) / 2
                      - math.hypot(foot_long / 2, foot_short / 2))

# --------------------------------------------------------------------------
# 5. Blendenplatte in der 10-mm-Öffnung
# --------------------------------------------------------------------------
plate_sum = lay.d_durchlass + lay.web + lay.d_led2
plate_rest = lay.bore - plate_sum
ir_axis_offset = -lay.bore / 2 + plate_rest / 2 + lay.d_durchlass / 2
led2_axis_offset = lay.bore / 2 - plate_rest / 2 - lay.d_led2 / 2

# --------------------------------------------------------------------------
# 6. Detektorapertur Ωθ (Vollwinkel in Wasser) -> Blendendurchmesser in Luft
# --------------------------------------------------------------------------
th_w = rad(det.omega_target / 2)
sin_w = um.sin(th_w)
th_p = um.asin(det.n_water * sin_w / det.n_pmma)
th_a = um.asin(det.n_water * sin_w)              # Luft
r_ap = (det.L_water * um.tan(th_w)
        + det.t_window * um.tan(th_p)
        + det.L_air * um.tan(th_a))
d_ap = 2 * r_ap
# Rückrechnung: welcher Ωθ ergibt sich bei ±1,9 mm Abstandsänderung?


def omega_for(L_water):
    # Fixpunkt-Iteration: gegebener Blendenradius, gesuchter Wasserwinkel
    th = th_w
    for _ in range(20):
        sw = um.sin(th)
        tp = um.asin(det.n_water * sw / det.n_pmma)
        ta = um.asin(det.n_water * sw)
        r = L_water * um.tan(th) + det.t_window * um.tan(tp) + det.L_air * um.tan(ta)
        th = um.atan(um.tan(th) * r_ap / r)
    return 2 * deg(th)


omega_near = omega_for(det.L_water - 1.9)
omega_far = omega_for(det.L_water + 1.9)

# --------------------------------------------------------------------------
# Ausgabe
# --------------------------------------------------------------------------

def p(label, val, unit=""):
    print(f"{label:<46} {val!s:>18} {unit}")


print("\n=== LED: scheinbare Quelle ===")
p("Quelle hinter Domspitze", src_behind_tip, "mm")
p("Vergrößerung Dom", mag)
p("scheinbare Quellgröße", src_size, "mm")

print("\n=== Linse: Position und Winkel ===")
p("BFL (ab Planfläche)", bfl, "mm")
p("Quellabstand a", a, "mm")
p("Fokus hinter Linse b", b, "mm")
p("Konvergenz-Halbwinkel", conv_half, "°")
p("Unschärfe aus Quellgröße (±)", div_src, "°")
p("max. Strahlwinkel (Norm: ≤ 1,5°)", ray_max, "°")
p("Domspitze -> Planfläche", tip_to_plane, "mm")

print("\n=== Leistung ===")
p("von Linse erfasster Halbwinkel", cap_half, "°")
p("Anteil des LED-Kegels", frac_lens)
p("Leistung hinter Linse", P_lens_out, "mW")
p("hinter Blende Ø5", P_blende, "mW")
p("hinter Spiegel (in die Kammer)", P_mirror, "mW")

print("\n=== Strahl an Blendenplatte ===")
p("Strahl-Ø an Blendenplatte", beam_at_plate, "mm")
p("Reserve zum Durchlass (nach Dezentrierung)", margin_plate, "mm")

print("\n=== Spiegel 10 x 10 ===")
p("Fußabdruck lang x kurz", f"{foot_long:.1f} x {foot_short:.1f}", "mm")
p("Reserve gerade", margin_mirror_straight, "mm")
p("Reserve diagonal", margin_mirror_diag, "mm")

print("\n=== Blendenplatte 10 mm ===")
p("Summe Öffnungen + Steg", plate_sum, "mm")
p("Rest (je Seite halbe)", plate_rest, "mm")
p("IR-Achse zur Bohrungsmitte", ir_axis_offset, "mm")
p("LED2-Achse zur Bohrungsmitte", led2_axis_offset, "mm")

print("\n=== Detektorapertur ===")
p("Halbwinkel in Wasser / PMMA / Luft",
  f"{deg(th_w):.1f} / {deg(th_p):.1f} / {deg(th_a):.1f}", "°")
p("Blenden-Ø in Luft für Ωθ-Ziel", d_ap, "mm")
p("Ωθ bei L_water - 1,9 mm", omega_near, "°")
p("Ωθ bei L_water + 1,9 mm", omega_far, "°")
