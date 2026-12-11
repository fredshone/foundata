"""Köppen-Geiger climate classes, a source for the world grid (``grid``).

**Data.** The 1991-2020 map at 30 arc seconds (about 1 km), 30 classes
(0: sea), from figshare (doi:10.6084/m9.figshare.21789074, CC BY 4.0).
Cite Beck, H. E. et al. (2023), Scientific Data 10, 724.

The grid stores the class with most population in each 2.5' cell; its
columns merge rare subclasses (``merged``): 12 classes, Af, Am, Aw, BW,
BS, Cs, Cw, Cf, Ds, Dw, Df and E, and the main group A-E.
"""

SUBDIR = "koppen"
URL = "https://ndownloader.figshare.com/files/61012822"
MEMBER = "1991_2020/koppen_geiger_0p00833333.tif"
CODES = [
    "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk",
    "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc", "Cfa", "Cfb", "Cfc",
    "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd",
    "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF",
]  # fmt: skip
N = len(CODES)
MAIN = ["A", "B", "C", "D", "E"]


def merged(code: str) -> str:
    """The class with rare subclasses merged: E for polar, else the first
    two letters."""
    return "E" if code.startswith("E") else code[:2]


CLASSES = list(dict.fromkeys(merged(c) for c in CODES))
