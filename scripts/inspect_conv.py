import json, pathlib
p=pathlib.Path('locomo/data/locomo10.json')
data=json.loads(p.read_text(encoding='utf-8'))
first=data[0]
conv=first.get('conversation')
print('type conv:', type(conv))
if conv is None:
    print('conv is None')
elif isinstance(conv, list):
    print('len conv', len(conv))
    if len(conv)>0:
        import pprint
        pprint.pprint(conv[0])
else:
    print('conv repr (truncated):', str(conv)[:500])
