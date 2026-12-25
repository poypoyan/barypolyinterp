# Barycentric Lagrange (Polynomial) Interpolation
# Annotation comments based on paper by Berrut & Trefethen.
# Link: https://people.maths.ox.ac.uk/trefethen/barycentric.pdf
#
# Distributed under the MIT software license. See the accompanying
# file LICENSE or https://opensource.org/license/mit/.

from collections.abc import Callable
import math


def _weight_product(j: int, xj: float, xcoords: list[float]) -> float:
    product = 1
    for k, xk in enumerate(xcoords):
        if j != k:
            product *= xj - xk
    return product


def _weights_new(xcoords: list[float]) -> list[float]:   # (3.2)
    weights = [1] * len(xcoords)
    for j, xj in enumerate(xcoords):
        weights[j] = 1 / _weight_product(j, xj, xcoords)
    return weights


def _weights_update(weights: list[float], xcoords: list[float]) -> None:
    new_idx = len(weights)
    # "Divide each w_j , j = 0, ..., n, by x_j - x_{n+1}..."
    for j in range(new_idx):
        weights[j] /= xcoords[j] - xcoords[new_idx]
    # "Compute w_{n+1} with formula (3.2)..."
    weights.append(1)
    weights[new_idx] = 1 / _weight_product(new_idx, xcoords[new_idx], xcoords)


def _barycentric_fxn(xcoords: list[float], ycoords: list[float], weights: list[float]) -> Callable:   # (4.2)
    def p(x: float) -> float:
        num = 0
        den = 0
        for j, wj in enumerate(weights):
            xj = xcoords[j]
            fj = ycoords[j]
            if x == xj:
                return fj
            den_addend = wj / (x - xj)
            num += den_addend * fj
            den += den_addend
        return num / den
    return p


def barycentric(xcoords: list[float], ycoords: list[float]) -> tuple:
    # checks
    x_set = set()
    for x in xcoords:
        if x in x_set:
            raise ValueError("duplicate x-coordinate found.")
        x_set.add(x)
    if len(xcoords) != len(ycoords):
        raise IndexError("lengths of x and y-coordinates do not match.")

    weights = _weights_new(xcoords)
    return _barycentric_fxn(xcoords, ycoords, weights), weights


def barycentric_update(xcoords: list[float], ycoords: list[float],
        weights: list[float], new_x: float, new_y: float) -> Callable:
    if new_x in xcoords:
        raise ValueError("new point's x-coordinate is duplicate.")
    xcoords.append(new_x)
    ycoords.append(new_y)
    _weights_update(weights, xcoords)
    return _barycentric_fxn(xcoords, ycoords, weights)


def _chebyshev(a: float, b: float, n: int) -> tuple:
    # Chebyshev points of the second kind
    xcoords = []
    weights = []

    for j in range(n):
        ch_point = math.cos(j * math.pi / (n - 1))
        xcoords.append(a + (a - b) * (ch_point - 1) / 2)   # linear transform from [-1, 1] to [a, b]
        delta = 0.5 if j == 0 or j == n - 1 else 1
        weights.append((-1.) ** j * delta)   # (5.4)
    return xcoords, weights


def barycentric_sample(sample_fxn: Callable, a: float, b: float, n: int) -> tuple:
    xcoords, weights = _chebyshev(a, b, n)
    ycoords = []
    for i in xcoords:
        ycoords.append(sample_fxn(i))

    # weights are not returned because we used the weights of Chebyshev points from
    # [-1, 1], instead of [a, b]. actual weights tend to be extreme values, hence not
    # numerically appropriate for barycentric_update().
    #
    # as to why weights from [-1, 1] are still good to use, we quote:
    # "For all of these sets of Chebyshev points, if the interval [-1, 1] is linearly
    # transformed to [a, b], the weights as defined by (3.2) all get multiplied by
    # 2 ^ n * (b - a) ^ {-n} (my note: for this code, n should be replaced with n - 1).
    # However, as this factor cancels out in the barycentric formula, there is again
    # no need to include it (and it is safer not to...)"
    return _barycentric_fxn(xcoords, ycoords, weights), xcoords, ycoords
