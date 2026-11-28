#!/usr/bin/env python3
"""Build four reproducible paper tables from committed MIL experiment CSVs.
Run at repository root. Never modifies inputs or overwrites existing outputs.
"""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / 'paper_tables'
ARCH = ('CLAM', 'DSMIL', 'ABMIL')
METHODS = ('Standalone', 'Baseline', 'Stability-aware')
SEEDS = (1, 2, 3)

def read(path):
    p = ROOT / path
    if not p.is_file():
        raise FileNotFoundError(p)
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def close(a, b, label):
    if not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f'{label}: {a} != {b}')

def grouped(rows, keyfields, valuefield):
    result = defaultdict(dict)
    for r in rows:
        key = tuple(r[k].upper() if k == 'architecture' else r[k] for k in keyfields)
        seed = int(r['seed'])
        if seed not in SEEDS or seed in result[key]:
            raise ValueError(f'Duplicate/invalid seed {seed} for {key}')
        value = float(r[valuefield])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Invalid AUC {value} for {key}/{seed}')
        result[key][seed] = value
    return dict(result)

def stats(d):
    if set(d) != set(SEEDS):
        raise ValueError(f'Expected seeds 1,2,3, received {sorted(d)}')
    vals = [d[s] for s in SEEDS]
    return {
        'seed_1_auc': vals[0], 'seed_2_auc': vals[1], 'seed_3_auc': vals[2],
        'mean_auc': statistics.mean(vals),
        'sample_sd': statistics.stdev(vals),
    }

def write(name, rows):
    if not rows:
        raise ValueError(f'Empty table {name}')
    path = OUT / name
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite {path}')
    with path.open('x', newline='', encoding='utf-8') as f:
        fields = list(rows[0])
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'SAVED {path}  ({len(rows)} rows)')

# ---- Table 1: All held-out (27 individual AUCs) ----
standalone = read('heldout_evaluation/standalone_auc_results.csv')
fused = read('heldout_evaluation/test_auc_results.csv')
abmil = read('heldout_evaluation/abmil_test_auc_results.csv')
rows1 = []
for r in standalone:
    rows1.append({'architecture': r['architecture'].upper(), 'seed': r['seed'],
                  'method': 'Standalone', 'test_auc': r['test_auc']})
    assert int(r['test_samples']) == 128
for r in fused:
    arch = r['architecture'].upper()
    lam = float(r['lambda'])
    method = 'Baseline' if lam == 0 else 'Stability-aware'
    if method == 'Stability-aware' and lam != {'CLAM': .5, 'DSMIL': 5.0}.get(arch):
        raise ValueError(f'Unexpected lambda {arch}: {lam}')
    rows1.append({'architecture': arch, 'seed': r['seed'], 'method': method,
                  'test_auc': r['test_auc']})
    assert int(r['test_samples']) == 128
for r in abmil:
    assert int(r['test_samples']) == 128
    assert int(r['positive_slides']) == 46 and int(r['negative_slides']) == 82
    rows1.append({'architecture': 'ABMIL', 'seed': r['seed'], 'method': r['method'],
                  'test_auc': r['test_auc']})
if len(rows1) != 27:
    raise ValueError('Expected 27 held-out records')
held = grouped(rows1, ('architecture', 'method'), 'test_auc')
if set(held) != {(a, m) for a in ARCH for m in METHODS}:
    raise ValueError('Missing held-out architecture/method')
reported1 = read('final_results/three_way_summary.csv') + read('final_results/abmil_three_way_summary.csv')
for r in reported1:
    k = (r['architecture'].upper(), r['method'])
    derived = stats(held[k])
    close(derived['mean_auc'], r['test_mean'], f'{k} test mean')
    close(derived['sample_sd'], r['test_sample_sd'], f'{k} test SD')
    close(min(held[k].values()), r['test_minimum'], f'{k} test min')
if len(reported1) != 9:
    raise ValueError('Expected nine published held-out summaries')
t1=[]
for arch in ARCH:
    base = statistics.mean(held[(arch, 'Baseline')].values())
    for m in METHODS:
        item = {'architecture': arch, 'method': m, 'evaluation': 'held-out test',
                'n_test_slides': 128, 'n_seeds': 3}
        item.update(stats(held[(arch,m)]))
        item['mean_delta_vs_baseline'] = item['mean_auc'] - base
        item['protocol'] = ('separate ABMIL continuation protocol' if arch == 'ABMIL'
                            else 'matched CLAM/DSMIL protocol')
        t1.append(item)

# ---- Table 2: Equal-weight and two weighted fusion methods ----
wcomp = read('final_results/weighted_fusion_vs_baseline_validation.csv')
wraw = grouped(read('final_results/weighted_fusion_validation_results.csv'),
               ('architecture','method'), 'best_validation_auc')
if len(wcomp) != 18:
    raise ValueError('Expected 18 matched weighted comparisons')
base = defaultdict(dict)
for r in wcomp:
    arch, seed, method = r['architecture'].upper(), int(r['seed']), r['method']
    if arch not in ARCH or method not in ('auc_weighted','stability_weighted'):
        raise ValueError(f'Unexpected weighted row: {r}')
    b = float(r['equal_weight_validation_auc'])
    if seed in base[arch]:
        close(base[arch][seed], b, f'{arch}/{seed} equal-weight duplicate')
    else:
        base[arch][seed] = b
    weighted = wraw[(arch,method)][seed]
    close(weighted, r['weighted_validation_auc'], f'{arch}/{method}/{seed} weighted')
    close(weighted-b, r['delta_vs_equal_weight'], f'{arch}/{method}/{seed} delta')
reported2 = read('final_results/weighted_fusion_validation_summary.csv')
if len(reported2) != 6:
    raise ValueError('Expected six published weighted summaries')
for r in reported2:
    key=(r['architecture'].upper(),r['method'])
    d=stats(wraw[key])
    close(d['mean_auc'],r['validation_mean'], f'{key} weighted mean')
    close(d['sample_sd'],r['validation_sample_sd'], f'{key} weighted SD')
t2=[]
for arch in ARCH:
    baseline_mean=statistics.mean(base[arch].values())
    for m, label in [('equal_weight','Equal-weight TIES baseline'),
                     ('auc_weighted','AUC-weighted TIES'),
                     ('stability_weighted','Stability-weighted TIES')]:
        d = base[arch] if m == 'equal_weight' else wraw[(arch,m)]
        item={'architecture':arch, 'method':label,'evaluation':'validation only',
              'n_validation_slides':54,'n_seeds':3}
        item.update(stats(d))
        item['mean_delta_vs_equal_weight']=item['mean_auc']-baseline_mean
        t2.append(item)

# ---- Table 3: Cross-architecture ensembles (18 AUCs) ----
a_raw=read('experiment_a_outputs/validation_auc_results.csv')
if len(a_raw)!=18:
    raise ValueError('Expected 18 ensemble measurements')
for r in a_raw:
    if (int(r['n_slides']),int(r['n_positive']),int(r['n_negative'])) != (54,22,32):
        raise ValueError('Unexpected Experiment A validation split')
a=grouped(a_raw,('family','method'),'validation_auc')
combos=('CLAM','CLAM+ABMIL','CLAM+ABMIL+DSMIL')
if set(a)!={(fam,method) for fam in ('standalone','baseline') for method in combos}:
    raise ValueError('Unexpected Experiment A families/methods')
reported3=read('experiment_a_outputs/validation_summary.csv')
if len(reported3)!=6:
    raise ValueError('Expected six Experiment A summaries')
for r in reported3:
    k=(r['family'],r['method'])
    d=stats(a[k])
    close(d['mean_auc'],r['mean_validation_auc'],f'{k} ensemble mean')
    close(d['sample_sd'],r['sample_sd_validation_auc'],f'{k} ensemble SD')
t3=[]
for family in ('standalone','baseline'):
    clam_mean=statistics.mean(a[(family,'CLAM')].values())
    for method in combos:
        item={'checkpoint_family':family,'ensemble':method,
              'evaluation':'validation only','n_validation_slides':54,'n_seeds':3}
        item.update(stats(a[(family,method)]))
        item['mean_delta_vs_clam']=item['mean_auc']-clam_mean
        t3.append(item)

# ---- Table 4: Greedy soup compared with best candidate ----
b_rows=read('final_results/experiment_b_summary.csv')
if len(b_rows)!=9:
    raise ValueError('Expected nine Experiment B seed results')
seen=set(); groups=defaultdict(list)
for r in b_rows:
    arch,seed=r['architecture'].upper(),int(r['seed'])
    if arch not in ARCH or seed not in SEEDS or (arch,seed) in seen:
        raise ValueError(f'Unexpected/duplicate soup seed: {arch}/{seed}')
    seen.add((arch,seed));groups[arch].append(r)
    close(float(r['greedy_validation_auc'])-float(r['best_single_validation_auc']),
          r['improvement'],f'{arch}/{seed} soup delta')
if seen!={(arch,seed) for arch in ARCH for seed in SEEDS}:
    raise ValueError('Incomplete soup seed coverage')
t4=[]
for arch in ARCH:
    source={int(r['seed']):r for r in groups[arch]}
    selections='; '.join(f"seed {s}: {source[s]['selected_candidates']}" for s in SEEDS)
    selected_counts='; '.join(f"seed {s}: {source[s]['number_selected']}" for s in SEEDS)
    for method,col in [('Best single candidate','best_single_validation_auc'),
                       ('Greedy model soup','greedy_validation_auc')]:
        d={s:float(source[s][col]) for s in SEEDS}
        item={'architecture':arch,'method':method,'evaluation':'validation only',
              'n_validation_slides':54,'n_seeds':3}
        item.update(stats(d))
        item['mean_delta_vs_best_single']=(statistics.mean(d.values())-
            statistics.mean(float(source[s]['best_single_validation_auc']) for s in SEEDS))
        item['soup_selected_indices_by_seed']=selections if method=='Greedy model soup' else ''
        item['soup_number_selected_by_seed']=selected_counts if method=='Greedy model soup' else ''
        t4.append(item)

# Preflight: no partial writes if any output file already exists
outputs=[('table_01_heldout_performance.csv',t1),
         ('table_02_weighted_fusions_validation.csv',t2),
         ('table_03_cross_architecture_ensembles_validation.csv',t3),
         ('table_04_greedy_model_soups_validation.csv',t4)]
for filename,_ in outputs:
    if (OUT/filename).exists():
        raise FileExistsError(f'Refusing to overwrite existing file: {OUT/filename}')
OUT.mkdir(parents=True, exist_ok=True)
for filename, rows in outputs:
    write(filename, rows)
print('PASS: 4 tables created; all published means and SDs cross-checked.')
print('NOTE: Table 1 is held-out; Tables 2-4 are validation only.')
