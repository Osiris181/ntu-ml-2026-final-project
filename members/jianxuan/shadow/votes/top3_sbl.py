"""top3_vote: FinMind short-sale balance rows for 12/01–12/02 (input to top3_recent).

Rescued verbatim from /tmp/top3_sbl.py (run on 2026-12-03) on 2026-12-05; only this header was added.
Run from the repository root: .venv/bin/python -m members.jianxuan.shadow.votes.top3_sbl
Date-specific research record: the dates and input paths are the ones used for the archived results in
results/jianxuan_shadow/top3_vote/. Writes only under results/ (gitignored).
"""
import json,time
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
dest=Path('results/jianxuan_shadow/top3_vote/recent/inputs/raw')
for sid in json.load(open('data/info.json'))['Top100@Y']:
 p=dest/f'{sid}.json'
 if p.exists():continue
 url='https://api.finmindtrade.com/api/v4/data?'+urlencode(dict(dataset='TaiwanDailyShortSaleBalances',data_id=sid,start_date='2026-12-01',end_date='2026-12-02'))
 for i in range(3):
  try:
   body=json.load(urlopen(url,timeout=20))
   assert body['status']==200 and {r['date'] for r in body['data']}=={'2026-12-01','2026-12-02'}
   p.write_text(json.dumps(body['data']));break
  except Exception:
   if i==2:raise
   time.sleep(1)
