

"""从 用户行为分析1.ipynb 抽取 Cell[1]（完整端到端XGBoost脚本）并生成可运行py
   - 移除 xgboost 3.2.0 已废弃的 use_label_encoder 参数
   - 其余代码与 notebook 逐字一致
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, '用户行为分析1.ipynb')
OUT = os.path.join(HERE, '用户行为分析_XGBoost.py')

nb = json.load(open(NB, encoding='utf-8'))
src = ''.join(nb['cells'][1]['source'])


lines = src.splitlines()
out = []
for ln in lines:
    if 'use_label_encoder' in ln:
        continue
    out.append(ln)
cleaned = '\n'.join(out)

with open(OUT, 'w', encoding='utf-8') as f:
    f.write(cleaned + '\n')

print('已生成:', OUT)
print('原始行数:', len(lines), '-> 输出行数:', len(out))
print('残留 use_label_encoder 次数:', cleaned.count('use_label_encoder'))