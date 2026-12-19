"""PKR unit economics. Missing inputs propagate independently to each metric."""
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP

from .models import Brief


def money(value):
    """Round a decimal amount to two places while preserving an unknown value."""
    if value is None:
        return None
    return float(value.quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def calculate(brief: Brief) -> dict:
    """Calculate monthly finances, volume scenarios and a score from the submitted brief."""
    def decimal(value):
        """Convert through text to avoid carrying binary rounding errors into the calculation."""
        return Decimal(str(value)) if value is not None else None

    price = decimal(brief.price)
    fixed = decimal(brief.fixed)
    variable = decimal(brief.variable)
    investment = decimal(brief.investment)
    customers = brief.accounts
    # Contribution is what one paying account leaves to cover fixed costs each month.
    contribution = price - variable if price is not None and variable is not None else None
    breakeven = None
    if contribution is not None and contribution > 0 and fixed is not None:
        # Round up because the business can only sell to a whole number of customers.
        breakeven = int((fixed / contribution).to_integral_value(rounding=ROUND_CEILING))

    def scenario(name, factor):
        """Change only the customer count and recompute revenue, expenses and profit."""
        # Unknown inputs leave only the affected figures blank.
        count = None
        revenue = None
        annual_revenue = None
        expense = None
        profit = None

        if customers is not None:
            volume = customers * Decimal(factor)
            count = int(volume.to_integral_value(rounding=ROUND_HALF_UP))
            if price is not None:
                revenue = price * count
                annual_revenue = revenue * 12
            if fixed is not None and variable is not None:
                expense = fixed + variable * count
            if revenue is not None and expense is not None:
                profit = revenue - expense

        return {
            "scenario": name,
            "customers": count,
            "revenue": money(revenue),
            "expenses": money(expense),
            "profit": money(profit),
            "annual_revenue": money(annual_revenue),
        }

    scenarios = [
        scenario("Downside (75%)", ".75"),
        scenario("Base (100%)", "1"),
        scenario("Upside (125%)", "1.25"),
    ]
    base = scenarios[1]
    score = None
    if None not in (contribution, base["profit"], base["revenue"]):
        # Each True counts as 1 in Python. Every satisfied condition earns 25 points.
        tests = [
            contribution > 0,
            base["revenue"] > 0,
            base["profit"] > 0,
            scenarios[0]["profit"] > 0,  # Is the business still profitable at 75% volume?
        ]
        score = sum(tests) * 25
    # Losses consume starting capital. Positive profit can instead repay the investment.
    runway = None
    if investment is not None and base["profit"] is not None and base["profit"] < 0:
        runway = money(investment / -decimal(base["profit"]))
    payback = None
    if investment is not None and base["profit"] is not None and base["profit"] > 0:
        payback = money(investment / decimal(base["profit"]))
    provisional = None
    if variable is None and None not in (price, customers, fixed):
        # A labelled sensitivity only. Never put assumed values in the base case or score.
        estimate = calculate(brief.model_copy(update={"variable": 0.0}))
        provisional = {**estimate["base"], "break_even_customers": estimate["break_even_customers"],
                       "payback_months": estimate["payback_months"]}

    missing = []
    for field in ("price", "accounts", "fixed", "variable", "investment"):
        if getattr(brief, field) is None:
            missing.append(field)

    return {
        "payback_months": payback,
        "zero_variable_cost_sensitivity": provisional,
        "volume_stress": [scenario("50% volume", ".50"), scenario("150% volume", "1.50")],
        "base": base,
        "scenarios": scenarios,
        "contribution": money(contribution),
        "break_even_customers": breakeven,
        "runway_months": runway,
        "financial_score": score,
        "missing": missing,
    }


def scorecard(market, differentiation, financial):
    """Apply the three weights only when all scores are available, then classify the idea."""
    components = {"Market feasibility": market, "Differentiation": differentiation, "Financial feasibility": financial}
    total = None
    label = "Insufficient evidence"
    if all(value is not None for value in components.values()):
        weighted = market * 35 + differentiation * 25 + financial * 40
        total = weighted / 100
        if total >= 70:
            label = "Feasible"
        elif total >= 50:
            label = "Conditionally feasible"
        else:
            label = "Not feasible"
    return {"dimensions": components, "overall": total, "classification": label}
