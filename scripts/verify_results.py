"""Historical result validation, NOT GPU benchmark reproduction.

Checks consistency of reviewed projections and recorded identities. It cannot
re-attest private raw execution, physical cache state, or original GPU timing.
"""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_csv(name):
    with (ROOT/'results'/name).open() as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9), (a,b)


def reduction(base, candidate):
    return 100*(float(base)-float(candidate))/float(base)


def score(row):
    value=row['score']
    return json.loads(value) if isinstance(value,str) else value


def tokens(value):
    number=float(value)
    assert math.isfinite(number) and number>=0 and number.is_integer(),value
    return int(number)


def verify():
    table = read_csv('system/nine_arms.csv')
    rounds = read_csv('system/rounds.csv')
    arms = {r['arm']:r for r in table}
    assert set(arms)=={'b0','ordered','folded','never','fixed16','fixed64','metric','state','economic'}
    assert len(table)==9 and len(rounds)==18
    for arm,row in arms.items():
        pair = sorted((r for r in rounds if r['arm']==arm),key=lambda r:int(r['round']))
        assert [int(r['round']) for r in pair]==[1,2]
        assert all(int(r['requests'])==213 for r in pair)
        for field,pooled in [('fact','FACT'),('format','FORMAT')]:
            counts = [int(r[field]) for r in pair]
            assert json.loads(row[pooled+'_per_round'])==counts
            assert row[pooled]==str(sum(counts))+'/426'
            assert all(0<=n<=213 for n in counts)
        assert json.loads(row['Rebases_per_round'])==[int(r['rebase_count']) for r in pair]
        close(row['complete_Time_s'],mean(float(r['complete_time_s']) for r in pair))
        close(row['mean_TTFT_ms'],mean(float(r['mean_ttft_ms']) for r in pair))
        close(row['Remaining_Prefill_tokens_per_run'],mean(int(r['remaining']) for r in pair))
        for r in pair:
            assert 0<float(r['p50_ttft_ms'])<=float(r['p95_ttft_ms'])
            assert float(r['first_after_update_mean_ttft_ms'])>0
    assert arms['economic']['FACT']=='426/426'
    assert json.loads(arms['economic']['Rebases_per_round'])==[2,2]
    assert json.loads(arms['fixed64']['Rebases_per_round'])==[2,2]
    assert float(arms['fixed64']['complete_Time_s'])<float(arms['fixed16']['complete_Time_s'])
    assert float(arms['state']['complete_Time_s'])<float(arms['economic']['complete_Time_s'])

    cache = read_csv('system/cache_configuration.csv')
    assert len(cache)==18
    assert {(r['round'],r['arm']) for r in cache}=={(r['round'],r['arm']) for r in rounds}
    for record in cache:
        assert int(record['actual_APC_tokens'])==32784
        assert int(record['actual_L1_bytes_including_staging'])==8*1024**3
        assert int(record['actual_L2_backend_bytes'])==32*1024**3

    requests = read_csv('selector/requests.csv')
    indexed = {(str(r['repeat']),r['arm'],r['event_id']):r for r in requests}
    assert len(indexed)==len(requests)==224
    runs = read_csv('selector/runs.csv')
    summary = {r['arm']:r for r in read_csv('selector/summary.csv')}
    assert len(runs)==8 and set(summary)=={'full','ordered','folded','selector'}
    for arm,row in summary.items():
        group = sorted((r for r in runs if r['arm']==arm),key=lambda r:int(r['repeat']))
        assert [int(r['repeat']) for r in group]==[1,2]
        assert int(row['rounds'])==2 and int(row['requests_per_round'])==28
        quality = Counter()
        for r in group:
            subset = [q for q in requests if str(q['repeat'])==r['repeat'] and q['arm']==arm]
            assert len(subset)==int(r['observations'])==28
            counted = Counter(score(q)['category'] for q in subset)
            assert dict(counted)==json.loads(r['quality'])
            quality.update(counted)
            assert int(r['remaining'])==sum(int(q['remaining']) for q in subset)
            close(r['ttft_mean_ms'],mean(float(q['ttft_ms']) for q in subset))
            assert int(r['rebases'])==0
            assert all(tokens(q['apc'])+tokens(q['external'])+tokens(q['remaining'])==tokens(q['prompt_tokens']) for q in subset)
        for category,column in [('CORRECT','correct'),('PARTIAL','partial'),('INCORRECT','incorrect')]:
            assert int(row[column])==quality[category]
        close(row['mean_TTFT_ms'],mean(float(r['ttft_mean_ms']) for r in group))
        close(row['complete_Time_s'],mean(float(r['complete_s']) for r in group))
        close(row['remaining_prefill_per_run'],mean(int(r['remaining']) for r in group))
    pairs = read_csv('selector/paired_quality.csv')
    assert len(pairs)==168
    seen = set(); full_pairs = 0
    for pair in pairs:
        key = (pair['repeat'],pair['reference'],pair['event_id'])
        assert key not in seen;seen.add(key)
        reference = indexed[key]
        selected = indexed[(pair['repeat'],'selector',pair['event_id'])]
        assert pair['base_answer']==reference['answer'] and pair['chosen_answer']==selected['answer']
        assert json.loads(pair['base_score'])['category']==score(reference)['category']
        assert json.loads(pair['chosen_score'])['category']==score(selected)['category']
        assert (pair['source_equal']=='True')==(reference['source']==selected['source'])
        assert (pair['prompt_equal']=='True')==(reference['prompt_sha256']==selected['prompt_sha256'])
        assert pair['actual_cache_equal'] in {'True','False'}
        if pair['reference']=='full':
            full_pairs+=1
            assert score(reference)['category']==score(selected)['category']
    assert full_pairs==56

    timing = json.loads((ROOT/'results/selector/timing.json').read_text())
    close(summary['selector']['internal_decision_mean_ms'],timing['logic_mean_ms'])
    close(summary['selector']['nested_geometry_mean_us'],timing['core_mean_us'])
    assert timing['core_mean_us']/1000<timing['logic_mean_ms']<timing['selector_mean_native_preinfer_ms']

    # Verify the frozen input files independently of any display or JavaScript.
    dataset_manifest = json.loads((ROOT/'datasets/manifest.json').read_text())
    for name,digest in dataset_manifest['sha256'].items():
        assert hashlib.sha256((ROOT/'datasets'/name).read_bytes()).hexdigest()==digest,name
    from benchmarks.workload import load, materialize, validate
    workload = load('system')
    counts = validate(workload, materialize(workload))
    assert counts==dict(UPDATE=203,QUERY=213,MAINTENANCE_CANDIDATE=2)
    from benchmarks.analyze import analyze
    quality = analyze()
    assert quality['historical_requests']==3834 and quality['selector_categories_rechecked']==224
    system_requests = read_csv('system/requests.csv')
    for record in cache:
        subset = [r for r in system_requests if (r['round'],r['arm'])==(record['round'],record['arm'])]
        assert len(subset)==213
        for cache_field,request_field in [('APC_tokens','apc'),('L1_accepted_tokens','l1'),
                                          ('L2_accepted_tokens','l2'),('remaining','remaining')]:
            close(record[cache_field],sum(float(r[request_field]) for r in subset))

    readme = (ROOT/'README.md').read_text()
    improvements = {label:reduction(arms['b0'][field],arms['economic'][field]) for label,field in
        [('ttft','mean_TTFT_ms'),('time','complete_Time_s'),('prefill','Remaining_Prefill_tokens_per_run')]}
    for value in improvements.values():assert f'**{value:.2f}%**' in readme
    for base in ['never','fixed64']:
        for field in ['complete_Time_s','mean_TTFT_ms']:
            assert f"{reduction(arms[base][field],arms['economic'][field]):.2f}%" in readme
    for arm in ['b0','economic']:assert arms[arm]['FORMAT'] in readme
    for field in ['mean_TTFT_ms','complete_Time_s']:
        assert f'**{reduction(summary["full"][field],summary["selector"][field]):.2f}%**' in readme
    assert f"**{timing['logic_mean_ms']:.2f} ms**" in readme
    assert 'State Only' in readme and f"{float(arms['state']['complete_Time_s']):.3f}" in readme
    for arm in ['b0','fixed64','economic']:
        label = {'b0':'Ordinary RocksDB + Full','fixed64':'Selector + Best Tested Fixed (k=64)',
                 'economic':'Selector + Adaptive'}[arm]
        line = next(x for x in readme.splitlines() if x.startswith('| '+label+' |'))
        cells = [x.strip() for x in line.strip('|').split('|')]
        close(cells[1],f"{float(arms[arm]['mean_TTFT_ms']):.3f}")
        close(cells[2],f"{float(arms[arm]['complete_Time_s']):.3f}")
        assert cells[3]==arms[arm]['FACT']
        close(cells[4].replace(',',''),arms[arm]['Remaining_Prefill_tokens_per_run'])
        assert [int(cells[5])]*2==json.loads(arms[arm]['Rebases_per_round'])
    manifest = json.loads((ROOT/'results/manifest.json').read_text())
    for name,digest in manifest['sha256'].items():
        assert hashlib.sha256((ROOT/'results'/name).read_bytes()).hexdigest()==digest,name
    report = dict(status='PASS',validation='HISTORICAL_RESULT_VALIDATION_NOT_GPU_REPRODUCTION',
        system_arms=9,system_runs=18,selector_runs=8,selector_requests=224,quality_pairs=168,
        full_vs_selector_categories_preserved=full_pairs,system_requests_rescored=3834,
        frozen_system_versions=203,dataset_manifest_verified=True,
        reductions_pct=improvements,new_GPU_requests=0,
        physical_runtime_re_attestation=False)
    print(json.dumps(report))
    return report


if __name__=='__main__':verify()
