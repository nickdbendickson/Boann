#!/usr/bin/env python3
"""The tables of mf_shim.h's quick pow(x, 4.0f / 3.0f) (the MF_POW43 block, Boann 17.1.6).

    python tools/gen_pow43_tables.py            prints the block between the two marker lines
    python tools/gen_pow43_tables.py --check    compares it with the block in boann/hydro/mf_shim.h

The exponent is the float the kernels pass, Y = (float)(4/3) = 11184811 / 8388608, a little more
than 4/3. A float x = m * 2^e with 1 <= m < 2, and the 128 equal pieces of [1, 2) have the middles
c_i = 1 + (2 i + 1) / 256, so

    x^Y = 2^(e Y) * c_i^Y * (1 + r)^Y        with r = (m - c_i) / c_i, |r| < 2^-8

MF_P43_E holds 2^(e Y) for e = -64 .. 63, MF_P43_C holds 2^-23 / c_i (times the whole number
2^23 (m - c_i) it gives r) and c_i^Y, and MF_P43_1 .. MF_P43_5 are the first terms of the binomial
series of (1 + r)^Y. Every number is worked out here to 60 digits and rounded once to a double;
tests/test_boann_cpu_pow43.py reads the doubles back from a built library, bit for bit."""
import os
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 60
Y = Fraction(11184811, 8388608)
E0, NE, NC = -64, 128, 128
BEGIN = "// MF_POW43 tables: written by tools/gen_pow43_tables.py, do not edit"
END = "// MF_POW43 tables end"


def _dec(fr):
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def _pow_y(base):
    """base ** Y to 60 digits (base a Fraction > 0), as a Decimal."""
    return (_dec(Y) * _dec(base).ln()).exp()


def _lit(v):
    """The C++ literal of the double nearest to v (17 significant digits name a double exactly)."""
    f = float(v)                       # Decimal and Fraction both round correctly to a double
    s = "%.17g" % f
    assert float(s) == f
    return s if ("." in s or "e" in s or "n" in s) else s + ".0"


def values():
    """(coefficients 1..5, the 128 powers of two, the 128 (2^-23 / c, c^Y) pairs), as doubles."""
    coef, c = [], Fraction(1)
    for k in range(1, 6):
        c = c * (Y - (k - 1)) / k
        coef.append(float(c))
    two_ln = Decimal(2).ln()
    es = [float((_dec(Y * e) * two_ln).exp()) for e in range(E0, E0 + NE)]
    cs = []
    for i in range(NC):
        ci = Fraction(2 * NC + 2 * i + 1, 2 * NC)
        cs.append((float(1 / (ci * 2 ** 23)), float(_pow_y(ci))))
    return coef, es, cs


def block():
    coef, es, cs = values()
    out = [BEGIN]
    for k, c in enumerate(coef, 1):
        out.append("static const double MF_P43_%d = %s;" % (k, _lit(c)))
    out.append("static const double MF_P43_E[%d] = {" % NE)
    for k in range(0, NE, 4):
        out.append("    " + " ".join(_lit(v) + "," for v in es[k:k + 4]))
    out.append("};")
    out.append("static const double MF_P43_C[%d][2] = {" % NC)
    for k in range(0, NC, 2):
        out.append("    " + " ".join("{%s, %s}," % (_lit(a), _lit(b)) for a, b in cs[k:k + 2]))
    out.append("};")
    out.append(END)
    return "\n".join(out) + "\n"


def in_shim(path=None):
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "boann", "hydro", "mf_shim.h")
    with open(path, encoding="utf-8") as f:
        s = f.read().replace("\r\n", "\n")
    a, b = s.index(BEGIN), s.index(END) + len(END) + 1
    return s[a:b]


if __name__ == "__main__":
    if "--check" in sys.argv[1:]:
        same = in_shim() == block()
        print("mf_shim.h's tables are the generator's" if same else "mf_shim.h's tables DIFFER")
        sys.exit(0 if same else 1)
    sys.stdout.write(block())
