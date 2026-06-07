import json, pathlib
p=pathlib.Path('locomo/data/locomo10.json')
data=json.loads(p.read_text(encoding='utf-8'))
first=data[0]
with open('scripts/first_sample_keys.txt','w',encoding='utf-8') as f:
    f.write('\n'.join(list(first.keys())))
print('Wrote keys to scripts/first_sample_keys.txt')
