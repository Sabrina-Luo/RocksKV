"""Recheck historical request scores and TTFT; no inference is performed."""
import csv
import json
from statistics import mean
from benchmarks.workload import ROOT, load
from benchmarks.scoring import score_system, score_selector


def percentile(values, percent):
    """Original experiment's linear order-statistic interpolation."""
    values = sorted(values)
    position = (len(values)-1)*percent/100
    index = int(position)
    return values[index]+(values[min(index+1,len(values)-1)]-values[index])*(position-index)


def check_events(rows, workload):
    events = {e['event_id']:e for e in workload['events'] if e['kind']=='QUERY'}
    seen = set()
    for row in rows:
        key = (row.get('round',row.get('repeat')),row['arm'],row['event_id'])
        if key in seen:
            raise AssertionError('duplicate historical request')
        seen.add(key)
        event = events[row['event_id']]
        if (row['document'],int(row['depth']),row['question_id']) != (event['document'],event['depth'],event['question_id']):
            raise AssertionError('request differs from frozen event')


def analyze():
    workload = load('system')
    docs = workload['documents']
    questions = {d: {q['question_id']:q for q in s['questions']} for d,s in docs.items()}
    with (ROOT/'results/system/requests.csv').open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 9*2*213:
        raise AssertionError('missing historical requests')
    check_events(rows, workload)
    for row in rows:
        score = score_system(row['answer'], docs[row['document']],
                             questions[row['document']][row['question_id']], int(row['depth']))
        if str(score['fact_exact_pass']) != row['fact'] or str(score['format_compliance_pass']) != row['format']:
            raise AssertionError(('frozen score differs', row['arm'], row['event_id']))
    with (ROOT/'results/system/rounds.csv').open() as f:
        rounds = list(csv.DictReader(f))
    for run in rounds:
        subset = [r for r in rows if r['arm']==run['arm'] and r['round']==run['round']]
        assert [r['event_id'] for r in subset]==[e['event_id'] for e in workload['events'] if e['kind']=='QUERY']
        if len(subset) != 213 or abs(mean(float(r['ttft_ms']) for r in subset)-float(run['mean_ttft_ms'])) > 1e-9:
            raise AssertionError('historical TTFT aggregation differs')
        ttfts = [float(r['ttft_ms']) for r in subset]
        for percent,column in [(50,'p50_ttft_ms'),(95,'p95_ttft_ms')]:
            if abs(percentile(ttfts,percent)-float(run[column])) > 1e-9:
                raise AssertionError('historical TTFT percentile differs')
        first = [float(r['ttft_ms']) for r in subset if r['first_after_update']=='True']
        if abs(mean(first)-float(run['first_after_update_mean_ttft_ms'])) > 1e-9:
            raise AssertionError('first-after-update TTFT differs')
        if sum(int(r['remaining']) for r in subset) != int(run['remaining']):
            raise AssertionError('historical prefill aggregation differs')
    selector_workload = load('selector')
    public = selector_workload['documents']
    questions = {d: {q['question_id']:q for q in s['questions']} for d,s in public.items()}
    with (ROOT/'results/selector/requests.csv').open() as f:
        recorded = list(csv.DictReader(f))
    if len(recorded) != 224:
        raise AssertionError('missing Selector requests')
    check_events(recorded, selector_workload)
    for row in recorded:
        source = json.loads(row['source'])
        if source['sha256'] != public[row['document']]['versions'][int(row['depth'])]['sha256']:
            raise AssertionError('Selector source differs from frozen dataset')
        score = score_selector(row['answer'], questions[row['document']][row['question_id']])
        original = json.loads(row['score']) if isinstance(row['score'],str) else row['score']
        if score['category'] != original['category']:
            raise AssertionError(('frozen Selector category differs', row['event_id']))
    return dict(historical_requests=len(rows), fact_and_format_rechecked=True,
                selector_categories_rechecked=len(recorded), gpu_requests=0)


if __name__ == '__main__':
    print(json.dumps(analyze()))
