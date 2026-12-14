"""Zufallsquelle phy_rng: Referenzfolge, Vorlagentreue, Verhalten von below/shuffle, plattformstabile Normalzahlen."""

import hashlib
import math
from pathlib import Path

import phy_rng as R

# SHA-256 der ersten 83 Zeilen von phy_rng.py (= die Vorlage tools/templates/rng_splitmix64_exact.py der Website, byte-gleich; Zeilenenden normalisiert).
VORLAGE_ZEILEN = 83
VORLAGE_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def test_vorlage_ist_unveraendert():
    text = Path(R.__file__).read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    kopf = b"\n".join(text[:VORLAGE_ZEILEN]) + b"\n"
    assert hashlib.sha256(kopf).hexdigest() == VORLAGE_SHA256


def test_referenzfolge_seed_0():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_below_liegt_im_bereich_und_trifft_alle_werte():
    r = R.SplitMix64(1)
    werte = [r.below(7) for _ in range(2000)]
    assert min(werte) == 0 and max(werte) == 6 and set(werte) == set(range(7))
    assert all(R.SplitMix64(s).below(1) == 0 for s in range(5))


def test_shuffle_ist_eine_anordnung_und_stabil():
    a = list(range(10))
    R.SplitMix64(3).shuffle(a)
    b = list(range(10))
    R.SplitMix64(3).shuffle(b)
    assert a == b and sorted(a) == list(range(10)) and a != list(range(10))


def test_normalzahlen_haben_mittel_null_und_varianz_eins_im_rahmen():
    r = R.SplitMix64(11)
    z = [r.normal() for _ in range(20000)]
    mittel = sum(z) / len(z)
    var = sum((x - mittel) ** 2 for x in z) / (len(z) - 1)
    assert abs(mittel) < 5 / math.sqrt(len(z)) and abs(var - 1) < 5 * math.sqrt(2 / len(z))


def test_expovariate_hat_das_verlangte_mittel():
    r = R.SplitMix64(12)
    x = [r.expovariate(2.5) for _ in range(20000)]                    # Argument = Mittel
    assert abs(sum(x) / len(x) - 2.5) < 5 * 2.5 / math.sqrt(len(x))


def test_gleicher_seed_gleiche_folge_anderer_seed_andere_folge():
    a = [R.SplitMix64(5).normal() for _ in range(1)]
    b = [R.SplitMix64(5).normal() for _ in range(1)]
    c = [R.SplitMix64(6).normal() for _ in range(1)]
    assert a == b and a != c
