"""
Small library to apply consistant styles to my plots for my Bachelor Thesis.
"""

import matplotlib.pyplot as plt
from pathlib import Path

_STYLE = Path(__file__).parent / "style.mplstyle"

# LaTeX-Textwidth in pt (\the\textwidth in the document)
LATEX_TEXTWIDTH_PT = 345


def apply_style():
    plt.style.use("seaborn-v0_8-paper")
    plt.style.use(str(_STYLE))  # überschreibt/ergänzt seaborn-Basis


def set_size(width_pt=LATEX_TEXTWIDTH_PT, fraction=1, subplots=(1, 1)):
    """Calculating Figsize in Inches from LaTeX-Width (pt)."""
    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27
    golden_ratio = (5 ** 0.5 - 1) / 2

    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])

    return (fig_width_in, fig_height_in)
