import json, re
rows = [json.loads(l) for l in open('data/hard_test.jsonl')]
for mode in ('base', 'tuned'):
    ok = 0
    for r, o in zip(rows, json.load(open(f'output/{mode}_hard_replies.json'))):
        try:
            p = json.loads(o.strip())
            i = str(p.get('order_id', '')).upper()
            p['order_id'] = i if re.fullmatch(r'OD\d{5}', i) else ''
            ok += p == r['label']
        except (ValueError, AttributeError):
            pass
    res = {'mode': mode, 'exact_match_with_validator': ok / len(rows)}
    json.dump(res, open(f'output/{mode}_hard_validated.json', 'w'))
    print(res)
