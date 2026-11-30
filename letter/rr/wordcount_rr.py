#!/usr/bin/env python3
"""Word count of the revised manuscript PDF by component (run from letter/; argument: PDF path).
AEL: at most 2,000 words including references and table captions; abstract of up to 200 words."""
import json, re, subprocess, sys
pdf = sys.argv[1] if len(sys.argv) > 1 else 'manuscript/manuscript.pdf'
txt = subprocess.run(['pdftotext', '-layout', pdf, '-'], capture_output=True, text=True).stdout
lines = [l for l in txt.replace('\x0c', '\n').splitlines() if not re.fullmatch(r'\s*\d+\s*', l)]
b = '\n'.join(lines)
def wc(s): return len(re.findall(r"[A-Za-z0-9$][\w$.,%/'’()\-–]*", s))
i_abs = b.index('Abstract'); i_key = b.index('Keywords:'); i_int = b.index('Introduction')
m = re.search(r'(?m)^\s*(Acknowledgments|Data availability statement|Disclosure statement)\s*$', b); i_end = m.start()
i_ref = [x.start() for x in re.finditer(r'(?m)^\s*References\s*$', b)][-1]
i_tab = b.index('Table 1:')
parts = {'abstract': wc(b[i_abs + 8:i_key]), 'keywords_jel': wc(b[i_key:i_int]),
         'main_text': wc(b[i_int - 3:i_end]), 'statements': wc(b[i_end:i_ref]),
         'references': wc(b[i_ref:i_tab]), 'tables_captions_cells_notes': wc(b[i_tab:])}
caps = sum(wc(x) for x in re.findall(r'Table \d:.*', b[i_tab:]))
notes = sum(wc(x) for x in re.findall(r'(?s)Notes:.*?(?=Table \d:|\Z)', b[i_tab:]))
parts['table_captions_and_notes_only'] = caps + notes
res = dict(components=parts,
           AEL_text_refs_captions_notes=parts['main_text'] + parts['references'] + caps + notes,
           text_refs_full_tables=parts['main_text'] + parts['references'] + parts['tables_captions_cells_notes'],
           everything=sum(v for k, v in parts.items() if k != 'table_captions_and_notes_only'))
print(json.dumps(res, indent=2))
json.dump(res, open('rr_output/wordcount_rr.json', 'w'), indent=2)

from pathlib import Path
Path('manuscript/wordcount_line.tex').write_text(
    f"{res['AEL_text_refs_captions_notes']:,} words including references and table captions and notes "
    f"({res['text_refs_full_tables']:,} counting every table cell); abstract {parts['abstract']} words.\n")
