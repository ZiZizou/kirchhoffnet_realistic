import ast, json
p='kaggle/hrknet_f2_mismatch/hrknet_f2_mismatch.ipynb'
d=json.load(open(p))
for i,c in enumerate(d['cells']):
    if c['cell_type']=='code': ast.parse(''.join(c['source']), filename=f'{p}:cell{i}')
json.load(open('kaggle/hrknet_f2_mismatch/kernel-metadata.json'))
print('notebook JSON, metadata JSON, and code cells valid')
