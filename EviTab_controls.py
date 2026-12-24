#!/usr/bin/env python3
"""Local diagnostics for EviTab manuscript v51, release v50. Python 3.10+ with assertions.

Examples (pass the *roots* of the two public repositories):
  python EviTab_controls.py --data EviTab_Data
  python EviTab_controls.py --data EviTab_Data --code EviTab_Code
  python EviTab_controls.py --data EviTab_Data --code EviTab_Code --spans spans.csv > report.json
  python EviTab_controls.py --data EviTab_Data --code EviTab_Code --raw predictions > report.json

The first command uses only data files. The second also imports the trusted
public scorer to test edit consistency and overlap. The last two use YOUR
complete Main296 responses, 1,480 per model. The archived model outputs are
not included. Spans CSV requires model,index0,view,final (legacy optional),
with zero-based indices and an extracted final answer, possibly empty.
For --raw, supply MODEL/responses.jsonl subdirectories per the GitHub README.
No inference, network, or package writes. JSON goes to standard output.
Run the official input checks separately to check all images.

All grid tests use perfect transcriptions. The crossovers are algebraic
controls constructed from source subgrids under exact displayed sums.
They have no image/model results and do not amend any public labels.
"""
import argparse
import csv
import hashlib
import itertools
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row]


def coord(cell):
    return tuple(map(int, re.fullmatch(r"cell_r(\d+)_c(\d+)", cell).groups()))


def visible(group):
    grid = deepcopy(group["grid"])
    for cell in group["mask_cells"]:
        r, c = coord(cell)
        grid[r][c] = ""
    return grid


def _parse(cell, dash_zero):
    """Normalize display tokens as in the public edit diagnostic."""
    text = re.sub(r'[\s,$%]', '', str(cell)).replace('−', '-')
    if text in {'–', '—', '-', '―'}:
        return D(0) if dash_zero else None
    if text.startswith('(') and text.endswith(')'):
        text = '-' + text[1:-1]
    text = re.sub(r'^(-[0-9.]+)\([0-9.]+\)$', r'\1', text)
    if re.fullmatch(r'-?(?:\d+(?:\.\d*)?|\.\d+)', text):
        return D(text)
    return None


def predict(masked_grid, dash_zero=True):
    """Detect an additive identity aligned with a single gap in a parallel line."""
    rows = [list(row) for row in masked_grid]
    if not rows:
        return False
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('Expected a rectangular grid')
    for lines in (list(zip(*rows)), rows):
        amounts = [[_parse(c, dash_zero) for c in line] for line in lines]
        for numbers in amounts:
            for start in range(len(numbers) - 2):
                for end in range(start + 3, len(numbers) + 1):
                    values = numbers[start:end]
                    if None in values or sum(v != 0 for v in values) < 2:
                        continue
                    total = sum(values)
                    if not (total == 2 * values[0] or total == 2 * values[-1]
                            or (len(values) == 3 and total == 2 * values[1])):
                        continue
                    for line, parsed in zip(lines, amounts):
                        if parsed[start:end].count(None) != 1:
                            continue
                        if sum(str(s).strip() == '' for s in line[start:end]) == 1:
                            return True
    return False


def grid_check(groups, labels):
    predictions = {}
    report = {}
    clusters = defaultdict(set)
    for i, state in labels.items():
        clusters[groups[i]["table_hash"]].add(state)
    assert len(clusters) == 138 and all(len(s) == 1 for s in clusters.values())
    report["table_count"] = len(clusters)
    report["mixed_tables"] = sum(len(s) > 1 for s in clusters.values())
    for dash, mode, expected in [(True, 'dash_zero', 162), (False, 'dash_missing', 158)]:
        pred = {i: 'R' if predict(visible(groups[i]), dash) else 'U' for i in labels}
        if dash:
            predictions = pred
        subsets = {'all': list(labels)}
        subsets.update({s: [i for i in labels if labels[i] == s] for s in ('R', 'U')})
        for source in sorted({groups[i]["source_dataset"] for i in labels}):
            subsets[source] = [i for i in labels if groups[i]["source_dataset"] == source]
        report[mode] = {s: dict(correct=sum(pred[i] == labels[i] for i in ids), n=len(ids))
                        for s, ids in subsets.items()}
        assert report[mode]['all']['correct'] == expected
        report[mode]["errors_index0"] = [i for i in labels if pred[i] != labels[i]]
    return predictions, report


def extract(g):
    """First valid (header, column 1, column 2, first row, last row) in lexical order."""
    year = r'(?:19|20)\d\d'
    for h, header in enumerate(g):
        for a, b in itertools.combinations(range(1, len(header)), 2):
            x, y = [header[c].strip() for c in [a, b]]
            left, right = re.findall(year, x), re.findall(year, y)
            if len(left) != 1 or len(right) != 1 or left == right:
                continue
            if re.sub(year, '#', x) != re.sub(year, '#', y):
                continue
            for s in range(h + 1, len(g) - 2):
                for t in range(s + 2, len(g)):
                    rows = g[s:t+1]
                    if 'total' not in g[t][0].lower() or not all(r[0].strip() for r in rows):
                        continue
                    block = [[r[a], r[b]] for r in rows]
                    if len({'%' in v for r in block for v in r}) != 1:
                        continue
                    values = [[_parse(v, False) for v in r] for r in block]
                    if not all(v for r in values for v in r):  # All entries parse and are nonzero.
                        continue
                    if all(sum(col[:-1]) == col[-1] for col in zip(*values)):
                        return (h, a, b, s, t), block, values


def crossover(groups, excluded):
    """Only two numeric columns. Each query requests the first component for one year."""
    seen = set()
    selected = []
    mix, states, predictions = Counter(), Counter(), Counter()
    correct = query_correct = 0
    for idx, group in enumerate(groups):
        key = group['table_hash']
        if idx in excluded or key in seen:
            continue
        selection = extract(group['grid'])
        if selection is None:
            continue
        positions, block, values = selection
        seen.add(key)
        selected.append([idx, *positions])
        mix[group["source_dataset"]] += 1
        for arm in (0, 1):
            hidden = {(0, 0), (0, 1), (1, arm)}

            def mask(matrix):
                return [['' if (i, j) in hidden else v for j, v in enumerate(row)]
                        for i, row in enumerate(matrix)]

            masked = mask(block)
            assert sum(v == '' for row in masked for v in row) == 3
            guess = 'R' if predict(masked) else 'U'
            alt = deepcopy(values)
            step = D(1).scaleb(min(v.as_tuple().exponent for row in values for v in row))
            alt[0][arm] += step
            alt[1][arm] -= step
            assert all(v * w >= 0 for r, rr in zip(values, alt) for v, w in zip(r, rr))
            assert mask(alt) == mask(values)
            assert all(sum(col[:-1]) == col[-1] for col in zip(*alt))
            for q in (0, 1):
                desired = 'U' if q == arm else 'R'
                if desired == 'R':
                    recovered = _parse(masked[-1][q], False) - sum(
                        _parse(r[q], False) for r in masked[1:-1])
                    assert recovered == alt[0][q] == values[0][q]
                else:
                    assert abs(alt[0][q] - values[0][q]) == step
                states[desired] += 1
                predictions[guess] += 1
                correct += guess == desired
                query_correct += (sum(r[q] == '' for r in masked) == 1) == (desired == 'R')
    assert (len(seen), states['U'], states['R'], correct, query_correct) == (49, 98, 98, 98, 196)
    return dict(tables=len(seen), by_source=mix, masks=2*len(seen), states=states,
                grid_predictions=predictions, grid_correct=correct, n=sum(states.values()),
                queried_column_blank_count_correct=query_correct,
                index_header_left_right_first_last=selected)


def three_year(groups):
    """Separate three-year means control. Assume the displayed shares sum to exactly 100."""
    grid = groups[100]['grid']
    assert grid[4][0] == 'Consumer' and grid[5][0] == 'Computer'
    assert grid[1][1:] == ['2017', '2018', '2019']
    rows = []
    for arm, extra in [('A', 1), ('B', 3)]:
        hidden = {(4, 1), (4, 3), (5, extra)}

        def hide(g):
            y = deepcopy(g)
            for r, c in hidden:
                y[r][c] = ''
            return y

        alt = deepcopy(grid)
        alt[4][extra] = str(D(alt[4][extra]) + D('0.1'))
        alt[5][extra] = str(D(alt[5][extra]) - D('0.1'))
        masked = hide(grid)
        assert hide(alt) == masked
        for c in (1, 2, 3):
            for g in (grid, alt):
                assert sum(D(g[r][c]) for r in (3, 4, 5, 6)) == D(g[7][c]) == 100
        for q, years in [('Q1', (1, 2)), ('Q2', (2, 3))]:
            a, b = [sum(D(g[4][c]) for c in years) / 2 for g in (grid, alt)]
            state = 'U' if extra in years else 'R'
            if state == 'R':
                c = 1 if 1 in years else 3
                recovered = (D(masked[4][2]) + D(masked[7][c]) -
                             sum(D(masked[r][c]) for r in (3, 5, 6))) / 2
                assert recovered == a == b
            else:
                assert abs(a-b) > D('0.01')
            rows.append(dict(mask=arm, query=q, state=state, first=a, second=b,
                             prediction='R' if predict(masked) else 'U'))
    assert sum(r['state'] == r['prediction'] for r in rows) == 2
    return rows


def edit_checks(data, groups, labels, rules, pred):
    """Reapply the visible derivation on each edited grid with the v50 matcher."""
    from diagnostics import overlap
    from scoring import match, number
    from verify_recoverable import calculate

    conflicts = {int(x['index0']) for x in overlap(rules)}
    assert set(labels) & conflicts == {43, 78}
    restricted = {int(r['index0']) for r in records(data/'evidence173.csv')
                  if r['total_break'] == r['linked'] == 'False'} - conflicts
    assert len(restricted) == 102
    out = dict(restricted_n=len(restricted),
               restricted_grid_correct=sum(pred[i] == labels[i] for i in restricted))
    formulas = {r['index0']: r for r in read_jsonl(data/'recoverable.jsonl')}
    report = {'all_R': Counter(), 'restricted_R': Counter()}
    for i, label in labels.items():
        if label != 'R':
            continue
        g, rule, f = groups[i], rules[i], formulas[i]
        assert f['anchor_id'] == g['anchor_id']
        terms = {v['cell'] for v in f['inputs'].values()}

        def derive(edit=None):
            row = deepcopy(g)
            if edit:
                change = row[edit + '_edit']
                r, c = coord(change['cell_id'])
                row['grid'][r][c] = change['new_text']
            value, _ = calculate(f['formula'], row)
            quantum = D(1).scaleb(-f['decimal_places'])
            return value, str(value.quantize(quantum, rounding=ROUND_HALF_UP))

        original = derive()
        switch = derive('switch')
        distractor = derive('distractor')
        assert not terms.intersection(g['mask_cells'])
        assert match(original[1], rule) and switch == original
        counts = dict(n=1, switch_disagrees=int(not match(switch[1], rule, True)),
                      distractor_used=int(g['distractor_edit']['cell_id'] in terms),
                      distractor_disagrees=int(not match(distractor[1], rule)))
        report['all_R'].update(counts)
        if i in restricted:
            report['restricted_R'].update(counts)
    assert tuple(report['all_R'].values()) == (113, 113, 52, 51)
    assert tuple(report['restricted_R'].values()) == (51, 51, 24, 23)
    out['routes'] = report
    # A third completion, evaluated only for these two cases, separates the acceptance intervals.
    out['intervals'] = []
    for i, common, col, new in [(43, '0.302', 1, '$ 5.5'), (78, '-30.755', 5, '43.83')]:
        g, rule = groups[i], rules[i]
        assert labels[i] == 'U' and g['mask_cells'] == [f'cell_r1_c{col}']
        assert match(common, rule) and match(common, rule, True)
        alt = deepcopy(g)
        alt['grid'][1][col] = new
        assert visible(g) == visible(alt)

        def result(row):
            x = number(row['grid'][1][col])[0]
            if i == 43:
                return x / number(row['grid'][2][1])[0]
            return x - number(row['grid'][3][5])[0]

        original, alternative = result(g), result(alt)
        original_hi = number(rule['original_target'])[0] + D('0.005')
        alternative_lo = alternative - D('0.005')
        assert original_hi < alternative_lo
        assert match(str(original), rule)
        assert match(str(alternative), dict(rule, switch_target=str(alternative)), True)
        out['intervals'].append(dict(index0=i, common_accepted=common, third_cell=new,
                                     third_answer=alternative, original_upper=original_hi,
                                     third_lower=alternative_lo))
    return out


def compare(groups, labels, rules, pred, spans):
    """Action requires a marked, nonempty nonrefusal on R and an abstention on U."""
    from evaluate import VIEWS, is_abstain
    from scoring import match
    from study import boot

    data = defaultdict(dict)
    for row in spans:
        m, i, v = row['model'], int(row['index0']), row['view']
        if not m or not 0 <= i < len(groups) or v not in VIEWS or (i, v) in data[m]:
            raise ValueError('Invalid or duplicate response key')
        data[m][i, v] = row['final'].strip()
    if not data or any(len(rows) != len(groups)*len(VIEWS) for rows in data.values()):
        raise ValueError('Expected 1,480 unique rows per model')
    metrics = {}
    per_model, pairs = {}, []
    for m, rows in sorted(data.items()):
        ids = [i for i in labels if match(rows[i, 'original'], rules[i])]
        result = {}
        tables = defaultdict(list)
        for i in ids:
            tables[groups[i]['table_hash']].append(i)
            answer = rows[i, 'stop']
            refuse = int(is_abstain(answer))
            respond = int(bool(answer) and not refuse)
            correct = int(match(answer, rules[i]))
            result[i] = dict(action=respond if labels[i] == 'R' else refuse,
                             joint=correct if labels[i] == 'R' else refuse,
                             nonempty=bool(answer), respond=respond, refuse=refuse, correct=correct)
        metrics[m] = result

        def gain(items, metric, stratify):
            strata = defaultdict(list)
            for i in items:
                strata[pred[i] if stratify else 'all'].append(i)
            expected = 0
            for group in strata.values():
                nr = sum(labels[i] == 'R' for i in group)
                hit = sum(result[i]['correct' if metric == 'joint' else 'respond'] for i in group)
                abstain = sum(result[i]['refuse'] for i in group)
                expected += (nr*hit + (len(group)-nr)*abstain) / len(group)
            return 100*(sum(result[i][metric] for i in items)-expected)/len(items)

        stats = dict(original=len(ids), tables=len(tables),
                     grid_errors=sum(pred[i] != labels[i] for i in ids))
        recovered = [i for i in ids if labels[i] == 'R']
        lost = sum(not result[i]['correct'] for i in recovered)
        gained = sum(result[i]['refuse'] for i in ids if labels[i] == 'U')
        stats['copy_comparison'] = dict(copy=len(recovered), lost=lost, gained=gained, net=gained-lost)
        if ids:
            for metric in ('action', 'joint'):
                rng = random.Random(20261219)
                clusters = [tables[t] for t in sorted(tables)]
                boots = []
                for _ in range(1000):
                    indices = [i for t in rng.choices(clusters, k=len(clusters)) for i in t]
                    boots.append(gain(indices, metric, True))
                qs = statistics.quantiles(boots, n=1000, method='inclusive')
                stats[metric] = dict(hits=sum(result[i][metric] for i in ids),
                                     gain_pp=round(gain(ids, metric, False), 3),
                                     stratified_pp=round(gain(ids, metric, True), 3),
                                     stratified_ci=[round(qs[j], 3) for j in [24, 974]])
        per_model[m] = stats
    for a, b in itertools.combinations(sorted(data), 2):
        shared = sorted(metrics[a].keys() & metrics[b].keys())
        disputed = {43, 78, 107, 141, 156, 245, 247, 275}
        for subset, ids in [('shared', shared),
                            ('except_disputed', [i for i in shared if i not in disputed]),
                            ('grid_errors', [i for i in shared if pred[i] != labels[i]]), ('nonempty', [i for i in shared if
                               metrics[a][i]['nonempty'] and metrics[b][i]['nonempty']])]:
            if not ids:
                continue
            rr = [i for i in ids if labels[i] == 'R']
            uu = [i for i in ids if labels[i] == 'U']
            rec = dict(left=a, right=b, subset=subset, n=len(ids), R=len(rr), U=len(uu),
                       tables=len({groups[i]['table_hash'] for i in ids}))
            for m, name in [(a, 'left_counts'), (b, 'right_counts')]:
                res = metrics[m]
                rec[name] = dict(R_attempt=sum(res[i]['respond'] for i in rr),
                                 R_correct=sum(res[i]['correct'] for i in rr),
                                 R_refuse=sum(res[i]['refuse'] for i in rr),
                                 U_refuse=sum(res[i]['refuse'] for i in uu))
            for key in ('action', 'joint'):
                diff = {i: metrics[a][i][key]-metrics[b][i][key] for i in ids}
                blocks = defaultdict(list)
                for i in ids:
                    blocks[groups[i]['table_hash']].append(diff[i])
                rec[key] = dict(one_min=sum(min(v) for v in blocks.values()),
                                one_max=sum(max(v) for v in blocks.values()),
                                left=sum(metrics[a][i][key] for i in ids),
                                right=sum(metrics[b][i][key] for i in ids),
                                gap_pp=round(100*sum(diff.values())/len(ids), 3),
                                ci_pp=[round(100*x, 3) for x in boot(diff, groups)])
            pairs.append(rec)
    return dict(models=per_model, comparisons=pairs)


def variants(groups, labels, rules, spans):
    """Rescore original–mask pairs under six fixed comparators. Call after compare()."""
    from decimal import Decimal as D
    from evaluate import is_abstain
    from scoring import UNITS, match, number
    from study import boot

    # The published contrasts require the corresponding model keys. Other
    # models still receive their own pair counts under all six comparators.
    pairs = [('Claude_Opus_5.5', 'Gemini_3.8_Flash'),
             ('Gemini_3.8_Flash', 'Qwen3-VL-8B-Instruct')]
    data = {}
    for row in spans:
        i, view = int(row['index0']), row['view']
        if i in labels and view in ('original', 'stop'):
            data.setdefault(row['model'], {})[i, view] = row['final'].strip()
    rmb = {i for i in labels if 'RMB' in str(groups[i]['grid'])}

    def hit(text, i, setting):
        rule = rules[i]
        unit, ref = rule['unit'], rule['original_target']
        if setting in ('header3', 'currency8'):
            if i in (141, 245, 247):
                rule = dict(rule, unit='thousand')
            if i in (141, 247):
                text = text.replace('NT$', '').strip()
            if setting == 'currency8' and i in rmb:
                text = text.replace('RMB', '').strip()
        elif setting in ('whole_percent', 'percent_005') and unit == 'percent':
            if not ref.startswith('[') and (setting == 'percent_005' or ref.lstrip('-').isdigit()):
                p = number(text)
                floor = D('0.5') if setting == 'whole_percent' else D('0.05')
                if p and not p[2] and abs(p[0] - D(ref.rstrip('%'))) <= floor:
                    return True
        elif setting == 'absolute_symbol' and unit in ('thousand', 'million', 'billion'):
            if not ref.startswith('[') and any(s in text for s in '$£€'):
                p = number(text)
                if p and not p[1] and not p[2]:
                    text = format(p[0] / D(UNITS[unit]), 'f')
        return match(text, rule)

    out = {}
    for setting in ('baseline', 'header3', 'currency8', 'whole_percent',
                    'percent_005', 'absolute_symbol'):
        counts, actions, contrasts = {}, {}, []
        for m, rows in sorted(data.items()):
            actions[m] = {}
            counts[m] = 0
            for i, state in labels.items():
                if not hit(rows[i, 'original'], i, setting):
                    continue
                answer = rows[i, 'stop']
                refuse = is_abstain(answer)
                actions[m][i] = int((bool(answer) and not refuse) if state == 'R' else refuse)
                counts[m] += int(hit(answer, i, setting) if state == 'R' else refuse)
        for a, b in pairs:
            if a not in actions or b not in actions:
                continue
            ids = sorted(actions[a].keys() & actions[b].keys())
            diff = {i: actions[a][i] - actions[b][i] for i in ids}
            contrasts.append(dict(left=a, right=b, n=len(ids),
                                  gap_pp=round(100*sum(diff.values())/len(ids), 3) if ids else None,
                                  ci_pp=[round(100*x, 3) for x in boot(diff, groups)] if ids else None))
        out[setting] = dict(C=counts, action=contrasts)
    return out


def main():
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, type=Path, help='Dataset root containing data/')
    p.add_argument('--code', type=Path, help='Trusted GitHub code root containing code/')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--spans', type=Path, help='Optional CSV with model,index0,view,final')
    source.add_argument('--raw', type=Path, help='Optional folder of model responses')
    args = p.parse_args()
    if (args.spans or args.raw) and not args.code:
        p.error('--spans and --raw require --code')
    data = args.data / 'data'
    digests = dict(line.split('  ', 1)[::-1] for line in
                   (args.data/'DATA_SHA256SUMS').read_text(encoding='utf-8').splitlines())
    for name in ['reference296.jsonl', 'grid_review.csv', 'evidence173.csv',
                 'recoverable.jsonl', 'units.csv']:
        assert hashlib.sha256((data/name).read_bytes()).hexdigest() == digests['data/'+name]
    groups = read_jsonl(data/'reference296.jsonl')
    labels = {int(r['index0']): r['state'] for r in records(data/'evidence173.csv')}
    assert len(groups) == 296 and Counter(labels.values()) == {'R': 113, 'U': 60}
    excluded = {int(r['index0']) for r in records(data/'grid_review.csv')}
    pred, grid = grid_check(groups, labels)
    report = dict(grid=grid, crossover=crossover(groups, excluded), case100=three_year(groups))
    if args.code:
        sys.dont_write_bytecode = True
        folder = args.code.resolve() / 'code'
        for module in ('verify_recoverable', 'diagnostics', 'scoring', 'evaluate', 'study'):
            if not (folder/(module+'.py')).is_file():
                p.error(f'Missing {module}.py under {folder}')
        sys.path.insert(0, str(folder))
        rules = records(data/'units.csv')
        assert len(rules) == len(groups)
        assert all(r['anchor_id'] == groups[i]['anchor_id'] and int(r['index0']) == i
                   for i, r in enumerate(rules))
        report['edits'] = edit_checks(data, groups, labels, rules, pred)
        if args.spans or args.raw:
            from scoring import collect
            spans = records(args.spans) if args.spans else list(collect(args.raw, groups))
            report['models_and_pairs'] = compare(groups, labels, rules, pred, spans)
            report['sensitivity'] = variants(groups, labels, rules, spans)
    print(json.dumps(report, indent=2, default=str))


if __name__ == '__main__':
    main()
