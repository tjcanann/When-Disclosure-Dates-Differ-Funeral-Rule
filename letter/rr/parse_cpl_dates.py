#!/usr/bin/env python3
"""Read the Casket Price List (CPL) effective date that FCACTX printed next to each
establishment's GPL date in the 2013-2020 surveys (2013-16: "GPL / CPL" or "GPL / same";
2017-20: "GPL mm-dd-yy / CPL mm-dd-yy" or "all 3 lists"/"both lists" mm-dd-yy).
Anchors on the panel's audited GPL date and the establishment's phone number.
Writes rr_output/cpl_dates.csv with a parse status for every 2013-2020 record."""
import re, subprocess, sys
from pathlib import Path
import pandas as pd
REP = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
PDF = REP / 'raw_fcactx_surveys'
FILES = {2013: '2013.pdf', 2014: '2014.pdf', 2015: '2015.pdf', 2016: '2016_FCACTX_FH_Price_Survey.pdf',
         2017: '2017_FCACTX_FH_Price_Survey.pdf', 2018: '2018.pdf', 2019: '2019.pdf', 2020: '2020.pdf'}
d = pd.read_csv(REP / 'analytic_panel.csv')
DATE = re.compile(r'([0-9OIl]{1,2})\s?[-–.]\s?([0-9OIl]{1,2})\s?[-–.]\s?([0-9OIl]{2,4})')
def norm(tok):
    return tok.replace('O', '0').replace('I', '1').replace('l', '1')
def todate(m):
    a, b, c = (int(norm(x)) for x in m.groups())
    c = c + 2000 if c < 100 else c
    try: return pd.Timestamp(year=c, month=a, day=b)
    except Exception: return None
rows = []
for yr, fn in FILES.items():
    txt = subprocess.run(['pdftotext', '-layout', str(PDF / fn), '-'], capture_output=True, text=True).stdout
    L = txt.splitlines()
    def phone_lines(p7):
        s = f"{str(p7)[:3]}-{str(p7)[3:]}"
        return [i for i, l in enumerate(L) if s in l.replace(' ', '').replace('–', '-') or s.replace('-', '') in re.sub(r'\D', '', l)]
    for r in d[d.survey_year.eq(yr)].itertuples():
        g = pd.to_datetime(r.gpl_effective_date, errors='coerce')
        out = dict(survey_year=yr, phone7=r.phone7, gpl_date=g, cpl_date=pd.NaT, cpl_status='no_gpl_date' if pd.isna(g) else 'not_found')
        if pd.notna(g):
            for i in phone_lines(r.phone7):
                win = L[max(0, i - 4): i + 5]
                toks = []
                for k, l in enumerate(win):
                    for m in DATE.finditer(l):
                        dt = todate(m)
                        if dt is not None: toks.append((k, m.start(), dt, l))
                    for kw, lab in [(r'\bsame\b', 'same'), (r'all\s*3\s*lists|both\s*lists|all\s*lists', 'all')]:
                        for m in re.finditer(kw, l, re.I): toks.append((k, m.start(), lab, l))
                    for m in re.finditer(r'CPL\s*(N\s*/?\s*A|NIA|N1A)', l): toks.append((k, m.start(), 'cpl_na', l))
                toks.sort(key=lambda t: (t[0], t[1]))
                hit = [j for j, t in enumerate(toks) if isinstance(t[2], pd.Timestamp) and t[2] == g]
                if not hit: continue
                j = hit[0]
                line_g = toks[j][3]
                k0, c0 = toks[j][0], toks[j][1]
                near = lambda t, lo, hi, w: lo <= t[0] - k0 <= hi and abs(t[1] - c0) <= w
                if yr >= 2017:
                    gpl_prefixed = bool(re.search(r'GPL\s*$', line_g[max(0, c0 - 8):c0]))
                    allk = [t for t in toks if t[2] == 'all' and near(t, -3, 0, 16)]
                    cpl = [t for t in toks if near(t, 1, 3, 14) and (t[2] == 'cpl_na' or (isinstance(t[2], pd.Timestamp)
                           and re.search(r'CPL\s*$', t[3][max(0, t[1] - 8):t[1]])))]
                    if not gpl_prefixed and allk: out.update(cpl_date=g, cpl_status='same_as_gpl')
                    elif cpl:
                        c = cpl[0][2]
                        out.update(cpl_date=pd.NaT if c == 'cpl_na' else c, cpl_status='cpl_na' if c == 'cpl_na' else 'parsed')
                    else: out['cpl_status'] = 'gpl_found_cpl_unread'
                else:
                    nxt = [t for t in toks[j + 1:] if near(t, 0, 3, 14)][:1]
                    slash = '/' in line_g[c0:c0 + 14]
                    if nxt and nxt[0][2] == 'same' and slash: out.update(cpl_date=g, cpl_status='same_as_gpl')
                    elif nxt and isinstance(nxt[0][2], pd.Timestamp) and slash: out.update(cpl_date=nxt[0][2], cpl_status='parsed')
                    elif not slash: out['cpl_status'] = 'no_slash_single_date'
                    else: out['cpl_status'] = 'gpl_found_cpl_unread'
                break
        rows.append(out)
c = pd.DataFrame(rows)
c.to_csv(OUT / 'cpl_dates.csv', index=False)
print(pd.crosstab(c.survey_year, c.cpl_status))
