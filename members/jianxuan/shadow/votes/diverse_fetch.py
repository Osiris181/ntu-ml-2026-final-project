"""diverse_vote: FinMind 12/04 prices (scoring only) and 12/03 short-sale balances.

Rescued verbatim from /tmp/diverse_fetch.py (run on 2026-12-05) on 2026-12-05; only this header was added.
Run from the repository root: .venv/bin/python -m members.jianxuan.shadow.votes.diverse_fetch
Date-specific research record: the dates and input paths are the ones used for the archived results in
results/jianxuan_shadow/diverse_vote/. Writes only under results/ (gitignored).
"""
import json,time
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
d=Path('results/jianxuan_shadow/diverse_vote/raw')
u=json.load(open('data/info.json'))
for typ,ds,day,ids in [('price','TaiwanStockPrice','2026-12-04',u['Top50@Y']),('sbl','TaiwanDailyShortSaleBalances','2026-12-03',u['Top100@Y'])]:
 for sid in ids:
  p=d/f'{typ}_{sid}.json'
  if p.exists():continue
  url='https://api.finmindtrade.com/api/v4/data?'+urlencode(dict(dataset=ds,data_id=sid,start_date=day,end_date=day))
  for i in range(3):
   try:
    obj=json.load(urlopen(url,timeout=15));r,=obj['data'];assert obj['status']==200 and r['date']==day and r['stock_id']==sid
    p.write_text(json.dumps(r));break
   except Exception:
    if i==2:raise
    time.sleep(1)
 print(typ,'complete',flush=True)
