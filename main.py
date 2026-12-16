# Divisor Sum Sprint: Fastest Python.
# Input (stdin, or grader files /input/<id>.in): N (1..128), then N
# integers X, 2 <= X <= 2^62-1. Output: one line per X with sigma(X),
# the sum of all positive divisors of X.
#
# sigma is multiplicative, so the work is factoring: strip small factors
# with one gcd against a primorial (C-speed), deterministic Miller-Rabin
# for < 2^64 (the known 7-base set), Pollard's rho with Brent cycle
# detection + batched gcd for the rest. Primes short-circuit to X + 1.
# Results are cached, so repeated X values are factored once.
#
# I/O: /input/<id>.in -> <MAKEFUN_OUTPUT_DIR or /output>/<id>.out when
# input files exist; otherwise stdin -> stdout.
import os
import sys
from math import gcd

# Product of the primes up to 47; one gcd tells us if any small factor
# is present, far cheaper than trial-dividing by each prime.
_SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
_PRIMORIAL = 1
for _p in _SMALL:
    _PRIMORIAL *= _p

# Deterministic Miller-Rabin bases for n < 2^64.
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in _SMALL:
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n, c=1):
    # Brent's variant of Pollard rho with gcd batching (m products per
    # gcd); a degenerate polynomial retries as _rho(n, c + 1).
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    y = 2
    m = 128
    g = 1
    r = 1
    q = 1
    while g == 1:
        x = y
        for _ in range(r):
            y = (y * y + c) % n
        k = 0
        while k < r and g == 1:
            ys = y
            for _ in range(min(m, r - k)):
                y = (y * y + c) % n
                q = q * (x - y) % n
            g = gcd(q, n)
            k += m
        r <<= 1
        if r > 1 << 22:  # pathological polynomial: restart with next c
            c += 1
            y = 2
            r = 1
            q = 1
            g = 1
    if g == n:
        # Batch overshot: replay the last block one step at a time.
        g = 1
        while g == 1:
            ys = (ys * ys + c) % n
            g = gcd(x - ys, n)
        if g == n:  # still degenerate: new polynomial, fresh start
            return _rho(n, c + 1)
    return g


def _factor_into(n, out):
    if n == 1:
        return
    if is_prime(n):
        out.append(n)
        return
    d = _rho(n)
    _factor_into(d, out)
    _factor_into(n // d, out)


_cache = {}


def sigma(x):
    hit = _cache.get(x)
    if hit is not None:
        return hit
    n = x
    factors = []
    if gcd(n, _PRIMORIAL) > 1:
        for p in _SMALL:
            while n % p == 0:
                factors.append(p)
                n //= p
            if n == 1:
                break
    # Revision: a prime with no small factors (the common hard case)
    # short-circuits to sigma = X + 1 without building a factor list.
    if n == x and n > 1 and is_prime(n):
        _cache[x] = x + 1
        return x + 1
    if n > 1:
        _factor_into(n, factors)
    factors.sort()
    # sigma(p^e) = (p^(e+1) - 1) / (p - 1), multiplied over primes.
    result = 1
    i = 0
    while i < len(factors):
        p = factors[i]
        term = 1
        power = 1
        while i < len(factors) and factors[i] == p:
            power *= p
            term += power
            i += 1
        result *= term
    _cache[x] = result
    return result


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    n = nums[0]
    xs = nums[1:1 + n]
    return "\n".join(str(sigma(x)) for x in xs) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        files = []
    if files:
        os.makedirs(out_dir, exist_ok=True)
        for f in files:
            with open(os.path.join(in_dir, f), "rb") as fh:
                result = solve(fh.read())
            with open(os.path.join(out_dir, f[:-3] + ".out"), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
