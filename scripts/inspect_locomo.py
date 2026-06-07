#!/usr/bin/env python3
import json, pathlib
p=pathlib.Path('locomo/data/locomo10.json')
data=json.loads(p.read_text(encoding='utf-8'))
print('samples:', len(data))
first=data[0]
print('first sample keys:', list(first.keys())[:60])
# show keys starting with D
d_keys=[k for k in first.keys() if k.startswith('D')]
print('D keys count:', len(d_keys))
print(d_keys[:30])
# show a D entry
if d_keys:
    k=d_keys[0]
    print('\nExample key:', k)
    v=first[k]
    print('type:', type(v))
    # print small portion
    s=str(v)
    print('repr len', len(s))
    print('\nTruncated content:\n', s[:1000])
else:
    print('No D keys found')
