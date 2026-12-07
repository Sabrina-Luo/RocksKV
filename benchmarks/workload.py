"""Validate the original frozen workloads without executing model inference."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(family):
    if family not in {'system', 'selector'}:
        raise ValueError('unknown workload')
    return json.loads((ROOT/'datasets'/family/'workload.json').read_text())


def checked(data, version):
    if len(data) != version['bytes'] or digest(data) != version['sha256']:
        raise ValueError('frozen document identity mismatch')
    data.decode('utf-8', errors='strict')
    return data


def replacements(transition, current=None):
    """Decode original edits, or recover their exact payloads from a pinned version."""
    edits, offset = [], 0
    for e in transition['edits']:
        if 'replacement_hex' in e:
            value = bytes.fromhex(e['replacement_hex'])
        else:
            if current is None:
                raise ValueError('downloaded current version required')
            start = e['start_byte'] + offset
            value = current[start:start+e['replacement_bytes']]
            if digest(value) != e['replacement_sha256']:
                raise ValueError('frozen replacement identity mismatch')
        edits.append((e, value))
        offset += len(value) - (e['end_byte'] - e['start_byte'])
    return edits


def apply(old, transition, current=None):
    if digest(old) != transition['old_sha256']:
        raise ValueError('source document identity mismatch')
    parts, cursor = [], 0
    for e, value in replacements(transition, current):
        a, b = e['start_byte'], e['end_byte']
        if not cursor <= a <= b <= len(old) or digest(old[a:b]) != e['old_sha256']:
            raise ValueError('invalid source-snapshot edit')
        parts.extend((old[cursor:a], value))
        cursor = b
    result = b''.join([*parts, old[cursor:]])
    if digest(result) != transition['new_sha256']:
        raise ValueError('result identity mismatch')
    return result


def materialize(workload, cache=None):
    output = {}
    for doc, spec in workload['documents'].items():
        versions = []
        for depth, v in enumerate(spec['versions']):
            if workload['family'] == 'selector':
                if cache is None:
                    raise ValueError('Selector requires --cache populated by --download')
                data = checked((cache/(v['sha256']+'.md')).read_bytes(), v)
                if depth and apply(versions[-1], spec['transitions'][depth-1], data) != data:
                    raise ValueError('downloaded transition differs')
            elif depth == 0:
                data = (ROOT/'datasets'/spec['base_file']).read_bytes()
            else:
                data = apply(versions[-1], spec['transitions'][depth-1])
            versions.append(checked(data, v))
        output[doc] = versions
    return output


def validate(workload, versions):
    questions = {doc: {q['question_id']:q for q in spec['questions']}
                 for doc, spec in workload['documents'].items()}
    counts, depths = {}, {}
    event_ids = set()
    for event in workload['events']:
        if event['event_id'] in event_ids:
            raise ValueError('duplicate event')
        event_ids.add(event['event_id'])
        kind, doc, depth = event['kind'], event['document'], event['depth']
        if kind == 'UPDATE':
            if depth != depths.get(doc, -1)+1:
                raise ValueError('nonsequential update')
            depths[doc] = depth
        elif depths.get(doc) != depth:
            raise ValueError('event does not observe committed version')
        if kind == 'QUERY':
            q = questions[doc][event['question_id']]['versions'][str(depth)]
            text = versions[doc][depth]
            a,b = q['evidence_start_byte'],q['evidence_end_byte']
            if not 0 <= a < b <= len(text) or digest(text[a:b]) != q['evidence_sha256']:
                raise ValueError('Gold evidence span differs from frozen document')
        if kind not in {'UPDATE','QUERY','MAINTENANCE_CANDIDATE'}:
            raise ValueError('unknown event kind')
        counts[kind] = counts.get(kind, 0)+1
    expected = {'UPDATE':203, 'QUERY':213, 'MAINTENANCE_CANDIDATE':2} if workload['family']=='system' else {'UPDATE':26,'QUERY':28}
    if counts != expected:
        raise ValueError(('unexpected workload counts', counts))
    return counts


def download(workload, cache):
    if workload['family'] != 'selector':
        raise ValueError('system data is already bundled')
    cache.mkdir(parents=True, exist_ok=True)
    for spec in workload['documents'].values():
        for v in spec['versions']:
            target = cache/(v['sha256']+'.md')
            if target.exists():
                checked(target.read_bytes(), v)
                continue
            u = urlsplit(v['source_url'])
            fields = u.path.strip('/').split('/')
            if u.scheme != 'https' or u.netloc != 'github.com' or fields[:3] != ['Kajaluxan-Mathitharan','version-RAG','blob'] or u.query or u.fragment:
                raise ValueError('unexpected source URL')
            url = 'https://raw.githubusercontent.com/'+ '/'.join(fields[:2]+fields[3:])
            with urlopen(url, timeout=60) as response:
                data = response.read()
            target.write_bytes(checked(data, v))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=['system','selector'], required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--download', action='store_true')
    args = p.parse_args()
    workload = load(args.family)
    if args.download:
        if args.cache is None:
            p.error('--download requires --cache')
        download(workload, args.cache)
    versions = materialize(workload, args.cache)
    print(json.dumps(dict(versions=sum(map(len, versions.values())), events=validate(workload, versions), gpu_requests=0)))


if __name__ == '__main__':
    main()
