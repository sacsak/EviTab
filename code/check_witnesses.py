"""Construct and verify paired completions under the recorded local constraints."""

import ast
import csv
import hashlib
import json
import re
from decimal import ROUND_HALF_UP
from decimal import Decimal as D

# Domain of each formula is a row of the archived grid with the masked cells
# restored. Cell names r_c are zero-based, including headers. Operations use
# displayed units, with percentages represented as percentage points.
spec = """
5 sum 1_2 2_2 3_2 | No statewide total or site-size constraint.
7 diff 1_1 1_2 | Both asset amounts round to the displayed leverage multiple.
11 mean 1_1 1_2 1_3 | Both sales amounts give 43% growth to whole percent.
25 percent 1_2 1_1 | Liabilities are a different measure. No vehicle-level equality is stated.
32 diff 4_1 4_2 | A backlog is not the sales, profit or margin row.
36 diff 2_6 2_1 | Other index paths do not fix the final S&P value.
37 ratio 3_2 3_1 | The displayed facility count does not fix total call-center size. Compute from displayed values.
39 percent 4_1 1_1 | Neither the quarterly tax expense nor the share counts for converting EPS are given.
41 diff 2_2 2_3 | Both denominators reproduce the displayed rounded return.
43 ratio 1_1 2_1 | No aggregate of vehicle classes is displayed.
47 product 5_1 5_2 | The component prices are rounded. Varying latent prices by less than half a cent gives both displayed closing prices.
49 diff 4_1 4_2 | Both risk-weighted asset denominators give the two displayed rounded capital ratios.
59 diff 1_1 3_1 | No trading assets total. The derivative row is excluded.
71 diff 1_1 2_1 | Net sales minus operating profit. Both sales values reproduce the reported margin.
74 sum 1_1 1_2 | Treat 2011 as the first listed year. The six period amounts have no grand total.
78 diff 1_5 3_5 | With equal 100 baselines, subtracting terminal levels gives the return gap in points.
83 sum 1_1 1_2 1_3 1_4 | The annual sales total and operating cost are both absent.
85 diff 3_1 3_2 | Both equity values reproduce the two displayed rounded ratios.
89 diff 2_1 2_2 | Both denominators reproduce the rounded return.
90 diff 1_6 1_1 | Other index paths do not fix the Vornado endpoint.
92 diff 1_2 3_2 | No trading assets total. The derivative row is excluded.
104 list 2_2 2_3 | Neither the risk-free rate nor stock price specifies volatility.
111 mean 2_1 3_1 4_1 5_1 6_1 | A zero payout with missing factors does not determine base salary.
115 diff 3_1 3_3 | Net revenues underlying the 2018 percentage are absent.
124 growth 4_2 4_4 | Both accumulated obligations remain below the corresponding projected obligation.
126 sum 2_3 3_3 4_3 5_3 6_3 | Change both hidden annual salaries for Clark to preserve the unchanged-salary relation.
130 diff 3_2 3_1 | Both earnings numerators reproduce the rounded basic and diluted EPS for 2018.
135 diff 3_1 3_3 | Net revenues underlying the 2018 percentage are absent.
136 growth 6_1 3_1 | The fourth-quarter high exceeds its low in both cases. The first quarter is the base.
138 diff 4_1 4_2 | No pre-tax loss denominator is printed. Use percentage point change.
144 diff 2_2 2_3 | The cost of revenue required to invert gross margin is absent.
149 mean 3_3 3_2 | Both expense values give the same rounded growth rate. Total revenues are absent.
153 growth 4_1 4_2 | Move both hidden 2018 profits together under a zero impairment reversal. Use signed base.
157 diff 2_1 2_2 | No complete balance sheet is available.
158 diff 4_2 4_3 | With zero dilution move both hidden share counts together. Both EPS displays are unchanged.
161 list 3_1 3_2 | Change preserves the cost growth and both rounded revenue shares.
162 diff 3_2 1_2 | Carrying values add in dollars, not in average lifetime years.
167 growth 6_1 6_2 | Other assumptions do not specify life expectancy.
171 diff 4_1 4_2 | Neither operating expenses nor an operating margin is printed.
176 growth 4_1 4_2 | Granted shares and settlement payments do not determine the fair value vested.
177 diff 5_4 5_5 | Neither operating expenses nor an operating margin is printed.
183 list 3_5 3_4 3_3 3_2 3_1 | Revenue per user is not bookings per period-end customer.
188 mean 2_1 2_2 | Rates and expected life do not specify volatility.
189 growth 3_1 2_1 | The exchange rates are not provided and need not agree between years.
195 mean 3_1 3_2 | Both employee expenditures give the reported rounded growth.
200 growth 2_1 2_2 | The operating cash flow and credit facility do not determine cash holdings.
201 diff 2_1 2_2 | Change both hidden 2018 capital and contributed equity while keeping the contract at zero.
206 diff 4_2 4_1 | Cost of sales is absent. Use 2018 minus 2019.
207 growth 6_1 6_2 | No sum of non-cash activities is provided.
214 mean 3_1 3_2 3_3 | Active users are not a count of devices sold that year.
216 percent 10_1 12_1 | The excluded count is outside the basic-to-diluted reconciliation.
219 diff 3_2 3_1 | The table gives no income total. Use 2018 minus 2019.
221 diff 5_2 10_2 | Change both hidden Level 2 and total OFA. Other 2018 levels stay at zero.
225 growth 4_1 4_2 | Funded status is absent, so obligations do not fix plan assets.
229 mean 3_1 3_2 | Both expenses give the reported rounded change and total revenue is absent.
230 diff 4_1 4_2 | Neither cost of revenue nor the intervening operating expenses are listed.
231 mean 6_1 6_2 | Move basic and diluted counts together for 2019. Both EPS displays are unchanged.
232 growth 3_1 3_3 | Both proposed highs exceed the corresponding low.
244 mean 3_1 3_2 | Both expenses give the reported rounded change and total revenue is absent.
254 mean 4_1 4_3 | Net revenues are absent, so operating income does not fix the margin.
255 mean 4_1 4_3 | Net revenues are absent, so the net income does not fix the percentage.
256 list 1_1 2_1 | Incentive weights do not specify the dollar target.
259 list 2_1 2_2 2_3 | No award total is displayed.
267 mean 3_1 3_3 | Net revenues are absent, so the margin does not determine the dollar amount.
269 diff 4_1 4_2 | Changes in spending do not fix revenue shares without annual revenues.
271 list 4_5 4_4 4_3 4_2 4_1 | Bookings are not revenue and period-end customers are not average users.
272 sum 2_1 3_1 4_1 5_1 6_1 | A zero payout with missing factors does not determine base salary.
274 mean 3_3 3_2 | Revenue per user is not bookings per period-end customer.
275 diff 2_1 3_1 | The prior-year amounts do not fix either 2019 revenue amount.
281 list 5_1 5_2 | Both profits fit the rounded growth and both rounded revenue shares.
282 mean 2_3 3_3 4_3 5_3 6_3 | Move both hidden Clark salaries together to preserve no annual change.
291 diff 3_2 3_1 | No cost of sales to invert gross profit. Use 2018 minus 2019.
"""

hold = {
    35: "No row label establishes that the displayed amounts refer to receivables.",
    68: "The gold appears to divide terminal levels. The wording asks about a return difference.",
    79: "The cash-flow convention and specific row identification are not given.",
    102: "Rounded transaction prices and the residual program budget impose joint constraints.",
    128: "Reported loss and EPS suggest a unit conflict. Do not assume an unstated multiplier.",
    181: "The displayed total share count differs from the sum of the components by two.",
    211: "The archived grid shows 2014 in the discontinued charges row, inconsistent with its totals.",
    223: "The 2018 revenues and customer percentages imply incompatible total revenues.",
    266: "The normalized growth definition is unspecified.",
}

linked = {126: "2_1", 153: "2_2", 158: "8_2", 201: "4_2", 221: "10_4", 231: "8_1", 282: "2_1"}
rules = {}
for line in spec.strip().splitlines():
    formula, reason = line.split(" | ")
    i, op, *cells = formula.split()
    rules[int(i)] = (op, cells, reason)


def num(v):
    s = str(v).strip().replace("$", "").replace(",", "").replace("%", "")
    if s in ("—", "–", "-"):
        return D(0)
    if s.startswith("(") and s.endswith(")"):
        return -D(s[1:-1].strip())
    return D(s.split("(")[0].strip())


def rounded(a, n):
    return a.quantize(D(1).scaleb(-n), rounding=ROUND_HALF_UP)


def answer(op, vals):
    a, b = vals[:2]
    if op == "sum":
        return sum(vals)
    if op == "mean":
        return sum(vals) / D(len(vals))
    if op == "diff":
        return a - b
    if op == "ratio":
        return a / b
    if op == "percent":
        return 100 * a / b
    if op == "growth":
        return 100 * (a - b) / b
    if op == "product":
        return a * b
    if op == "list":
        return vals
    raise ValueError(op)


def check(i, x):
    # These tests constrain the changing quantities only.
    if i in (7, 85):
        assert rounded(x("1_1") / x("3_1"), 1) == D("11.6")
        assert rounded(x("2_1") / x("3_1"), 1) == D("2.1")
    if i in (11, 149, 161, 195, 229, 244, 281):
        a, b, c, p = {
            11: ("1_1", "1_2", "1_4", 0),
            149: ("3_2", "3_3", "3_5", 1),
            161: ("3_1", "3_2", "3_3", 0),
            195: ("3_1", "3_2", "3_3", 0),
            229: ("3_1", "3_2", "3_4", 1),
            244: ("3_1", "3_2", "3_4", 1),
            281: ("5_1", "5_2", "5_3", 0),
        }[i]
        assert rounded(100 * (x(a) - x(b)) / x(b), p) == x(c)
    if i in (41, 89):
        col = "2" if i == 41 else "1"
        assert rounded(100 * x("1_" + col) / x("2_" + col), 1) == x("3_" + col)
    if i == 47:
        delta = D(0) if x("5_2") == D("50.33") else D(".004")
        num_total = sum(
            x(str(j) + "_1") * (x(str(j) + "_2") + (delta if j <= 2 else -delta))
            for j in range(1, 5)
        )
        assert rounded(num_total / x("5_1"), 2) == x("5_2")
    if i == 49:
        assert rounded(100 * x("1_1") / x("4_1"), 1) == x("5_1")
        assert rounded(100 * x("3_1") / x("4_1"), 1) == x("6_1")
    if i == 71:
        assert rounded(100 * x("2_1") / x("1_1"), 1) == x("3_1")
    if i == 124:
        assert x("4_4") <= x("3_4")
    if i == 130:
        assert rounded(x("3_1") / x("4_1"), 2) == x("7_1")
        assert rounded(x("3_1") / x("6_1"), 2) == x("8_1")
    if i == 136:
        assert x("6_1") > x("6_2")
    if i == 158:
        assert rounded(x("2_2") / x("4_2"), 2) == x("9_2") == x("10_2")
    if i in (161, 281):
        combined = x("3_1") + x("5_1")
        assert rounded(100 * x("3_1") / combined, 0) == x("4_1")
        assert rounded(100 * x("5_1") / combined, 0) == x("6_1")
    if i == 231:
        assert rounded(x("4_1") / x("6_1"), 2) == x("10_1") == x("11_1")
    if i == 232:
        assert x("3_3") > x("3_4")


def check_target(i, ans, target):
    if isinstance(ans, list):
        assert ans == [num(v) for v in ast.literal_eval(target)], (i, ans, target)
        return
    # FinQA has percentage displays with fractional Switch references.
    t = num(target)
    if i in (25, 39) and "%" not in target:
        t *= 100
    assert (
        abs(ans - t) <= D("1e-15") or rounded(ans, min(10, max(0, -t.as_tuple().exponent))) == t
    ), (i, ans, t)


def ledger(data):
    reference = [
        json.loads(s)
        for s in (data / "reference296.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    # The registered witness rules address the archived 296 groups by index.
    # Target units also carry the three sign corrections used in these checks.
    with (data / "units.csv").open(encoding="utf-8", newline="") as f:
        units = list(csv.DictReader(f))
    assert len(set(rules) | set(hold)) == 81 and not set(rules) & set(hold)
    for i in sorted(set(rules) | set(hold)):
        unit = units[i]
        assert unit["anchor_id"] == reference[i]["anchor_id"] and int(unit["index0"]) == i
        g = dict(
            reference[i],
            original_answer=unit["original_target"],
            switch_answer=unit["switch_target"],
        )
        stop = g["views"]["stop"]
        assert hashlib.sha256((data / stop["path"]).read_bytes()).hexdigest() == stop["sha256"]
        row = dict(
            index0=i,
            anchor_id=g["anchor_id"],
            stop_sha256=stop["sha256"],
            status="hold",
            operation="",
            operands="",
            completion_A="",
            completion_B="",
            answer_A="",
            answer_B="",
            reason=hold.get(i, ""),
        )
        if i in hold:
            yield row
            continue
        op, cells, reason = rules[i]
        values = {f"{r}_{c}": v for r, line in enumerate(g["grid"]) for c, v in enumerate(line)}
        key = lambda v: "_".join(re.findall(r"\d+", v))
        mask = [key(v) for v in g["mask_cells"]]
        changed = key(g["switch_edit"]["cell_id"])
        assert changed in mask and changed in cells
        a = {k: values[k] for k in mask}
        b = dict(a)
        b[changed] = g["switch_edit"]["new_text"]
        if i in linked:
            partner = linked[i]
            assert partner in mask and num(a[changed]) == num(a[partner])
            b[partner] = b[changed]
        assert set(a) == set(b) == set(mask) and a != b

        def evaluate(v):
            x = lambda k: num(v[k] if k in v else values[k])
            check(i, x)
            if i in linked:
                assert x(changed) == x(linked[i])
            return answer(op, [x(k) for k in cells])

        y1, y2 = evaluate(a), evaluate(b)
        assert y1 != y2
        check_target(i, y1, g["original_answer"])
        check_target(i, y2, g["switch_answer"])
        fmt = lambda y: json.dumps([str(v) for v in y]) if isinstance(y, list) else str(y)
        row.update(
            status="linked" if i in linked else "single",
            operation=op,
            operands=" ".join(cells),
            completion_A=json.dumps(a, ensure_ascii=False),
            completion_B=json.dumps(b, ensure_ascii=False),
            answer_A=fmt(y1),
            answer_B=fmt(y2),
            reason=reason,
        )
        yield row
