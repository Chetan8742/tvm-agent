"""
tvm_tools.py — Pure Python FM math library
============================================
No LLM, no MCP. All tools return {"result": ...} | {"error": str}.
Shared by fm_subagent.py and foundations_practical.py.

Tools:
  solve_pv, solve_fv, solve_pmt, solve_n
  convert_interest_rate
  amortization_schedule, outstanding_balance, interest_paid_between
"""

import math
from typing import Optional


# ── Shared helpers ────────────────────────────────────────────────────────────

def _annuity_factor(i: float, n: int) -> float:
    """a(n,i): PV annuity-immediate. i=0 → limit n."""
    if i == 0:
        return float(n)
    return (1 - (1 + i) ** -n) / i


def _guard(i: float, pv: float = None, n: int = None) -> Optional[dict]:
    """Return an error dict if inputs are invalid, else None."""
    if i > 1:
        return {"error": f"i={i} looks like a percentage. Pass as decimal (e.g. 0.08 for 8%)."}
    if i < 0:
        return {"error": f"i={i} invalid: must be >= 0."}
    if pv is not None and pv <= 0:
        return {"error": f"pv={pv} invalid: must be positive."}
    if n is not None and n <= 0:
        return {"error": f"n={n} invalid: must be a positive integer."}
    return None


# ── TVM solvers ───────────────────────────────────────────────────────────────

def solve_pv(fv: float, i: float, n: int) -> dict:
    """
    Present value of a single future cash flow.
    SOA FM: PV = FV * v^n, where v = 1/(1+i).

    fv: future amount. i: effective rate per period, decimal.
    n: number of periods.
    Returns {"result": {"pv": float}}.
    """
    err = _guard(i)
    if err: return err
    if n <= 0: return {"error": f"n={n} invalid."}
    pv = fv * (1 + i) ** -n
    return {"result": {"pv": round(pv, 2)}}


def solve_fv(pv: float, i: float, n: int) -> dict:
    """
    Future value of a single present cash flow.
    SOA FM: FV = PV * (1+i)^n.

    pv: present amount. i: effective rate per period, decimal.
    n: number of periods.
    Returns {"result": {"fv": float}}.
    """
    err = _guard(i, pv=pv, n=n)
    if err: return err
    fv = pv * (1 + i) ** n
    return {"result": {"fv": round(fv, 2)}}


def solve_pmt(pv: float, i: float, n: int) -> dict:
    """
    Level payment for a loan or annuity-immediate.
    SOA FM: PMT = PV / a(n,i).

    pv: loan amount or annuity PV. i: effective rate per period, decimal.
    n: number of payment periods.
    Returns {"result": {"pmt": float, "total_paid": float, "total_interest": float}}.
    """
    err = _guard(i, pv=pv, n=n)
    if err: return err
    pmt = pv / _annuity_factor(i, n)
    return {"result": {
        "pmt": round(pmt, 2),
        "total_paid": round(pmt * n, 2),
        "total_interest": round(pmt * n - pv, 2),
    }}


def solve_n(pv: float, fv: float, i: float) -> dict:
    """
    Number of periods for PV to grow to FV at rate i.
    SOA FM: n = ln(FV/PV) / ln(1+i).

    pv: present value. fv: target future value.
    i: effective rate per period, decimal (must be > 0).
    Returns {"result": {"n": float}} (may be non-integer).
    """
    if i <= 0: return {"error": "i must be > 0 to solve for n."}
    if pv <= 0 or fv <= 0: return {"error": "pv and fv must be positive."}
    if fv <= pv: return {"error": "fv must exceed pv for positive growth."}
    n = math.log(fv / pv) / math.log(1 + i)
    return {"result": {"n": round(n, 4)}}


# ── Interest rate conversion ──────────────────────────────────────────────────

_VALID_TYPES = {"i", "d", "delta", "i^m", "d^m"}

def convert_interest_rate(rate: float, from_type: str, to_type: str,
                           frequency: int = 1) -> dict:
    """
    Convert between interest rate forms. All conversions route through
    effective annual rate i.

    SOA FM rate types:
      i      — effective annual rate
      d      — annual discount rate
      delta  — force of interest (continuous)
      i^m    — nominal rate convertible m-thly (frequency required)
      d^m    — nominal discount rate convertible m-thly (frequency required)

    rate: the rate value as a decimal (e.g. 0.08 for 8%).
    from_type: one of i, d, delta, i^m, d^m.
    to_type: one of i, d, delta, i^m, d^m.
    frequency: m for i^m or d^m conversions (default 1).

    Returns {"result": {"rate": float, "from": str, "to": str}}.
    """
    if from_type not in _VALID_TYPES:
        return {"error": f"Unknown from_type '{from_type}'. Use: {_VALID_TYPES}"}
    if to_type not in _VALID_TYPES:
        return {"error": f"Unknown to_type '{to_type}'. Use: {_VALID_TYPES}"}
    if rate < 0:
        return {"error": f"rate={rate} invalid: must be >= 0."}

    # Step 1: to effective annual i
    m = frequency
    if from_type == "i":
        i = rate
    elif from_type == "d":
        if rate >= 1: return {"error": "Discount rate d must be < 1."}
        i = rate / (1 - rate)
    elif from_type == "delta":
        i = math.exp(rate) - 1
    elif from_type == "i^m":
        i = (1 + rate / m) ** m - 1
    elif from_type == "d^m":
        i = (1 - rate / m) ** -m - 1

    # Step 2: from effective annual i to target
    if to_type == "i":
        result = i
    elif to_type == "d":
        result = i / (1 + i)
    elif to_type == "delta":
        result = math.log(1 + i)
    elif to_type == "i^m":
        result = m * ((1 + i) ** (1 / m) - 1)
    elif to_type == "d^m":
        result = m * (1 - (1 + i) ** (-1 / m))

    return {"result": {"rate": round(result, 8), "from": from_type, "to": to_type,
                       "effective_annual_i": round(i, 8)}}


# ── Loan tools (Day 4) ────────────────────────────────────────────────────────

def amortization_schedule(pv: float, i: float, n: int,
                           pmt: Optional[float] = None) -> dict:
    """
    Full period-by-period amortisation schedule.
    SOA FM: interest_k = B_{k-1}*i; principal_k = PMT - interest_k.
    Returns {"result": {"pmt","total_interest","total_paid","schedule":[...]}}.
    """
    err = _guard(i, pv=pv, n=n)
    if err: return err
    if pmt is None:
        pmt = pv / _annuity_factor(i, n)
    balance, schedule, total_interest = pv, [], 0.0
    for k in range(1, n + 1):
        interest  = balance * i
        principal = pmt - interest
        balance   = balance - principal
        if k == n: balance = 0.0
        schedule.append({"period": k, "payment": round(pmt, 2),
                         "interest": round(interest, 2),
                         "principal": round(principal, 2),
                         "balance": round(balance, 2)})
        total_interest += interest
    return {"result": {"pmt": round(pmt, 2),
                       "total_interest": round(total_interest, 2),
                       "total_paid": round(pmt * n, 2),
                       "schedule": schedule}}


def outstanding_balance(pv: float, i: float, n: int, k: int,
                         pmt: Optional[float] = None) -> dict:
    """
    Outstanding balance after k-th payment: B_k = PMT * a(n-k, i).
    Returns {"result": {"balance","remaining_periods","pmt"}}.
    """
    err = _guard(i, pv=pv, n=n)
    if err: return err
    if k < 0 or k > n:
        return {"error": f"k={k} invalid: 0 <= k <= n={n}."}
    if pmt is None:
        pmt = pv / _annuity_factor(i, n)
    balance = pmt * _annuity_factor(i, n - k)
    return {"result": {"balance": round(balance, 2),
                       "remaining_periods": n - k,
                       "pmt": round(pmt, 2)}}


def interest_paid_between(pv: float, i: float, n: int, k1: int, k2: int,
                           pmt: Optional[float] = None) -> dict:
    """
    Interest paid between payments k1+1 and k2 inclusive.
    SOA FM: interest = PMT*(k2-k1) - (B_k1 - B_k2).
    Returns {"result": {"interest_paid","principal_paid","balance_at_k1","balance_at_k2"}}.
    """
    err = _guard(i, pv=pv, n=n)
    if err: return err
    if not (0 <= k1 < k2 <= n):
        return {"error": f"Require 0 <= k1 < k2 <= n. Got k1={k1}, k2={k2}, n={n}."}
    if pmt is None:
        pmt = pv / _annuity_factor(i, n)
    b1 = pmt * _annuity_factor(i, n - k1)
    b2 = pmt * _annuity_factor(i, n - k2)
    principal_paid = b1 - b2
    interest_paid  = pmt * (k2 - k1) - principal_paid
    return {"result": {"interest_paid":  round(interest_paid,  2),
                       "principal_paid": round(principal_paid, 2),
                       "balance_at_k1":  round(b1, 2),
                       "balance_at_k2":  round(b2, 2)}}
