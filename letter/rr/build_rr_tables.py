#!/usr/bin/env python3
"""Tables for the revised version, built from rr_output/rr_results*.json (run from letter/).
Writes manuscript/tables/table1_measures.tex and table2_ownership.tex."""
import json
from pathlib import Path
r = json.load(open('rr_output/rr_results.json')); r2 = json.load(open('rr_output/rr_results2.json'))
TAB = Path('manuscript/tables')
f3 = lambda x: f"{x:.3f}"
pc = lambda x: f"{100*x:.1f}"
rows = []
for lab, key in [('Any of the three (main sample)', 'Any of three (main sample)'), ('Direct cremation', 'Direct cremation'),
                 ('Burial incl.\\ casket', 'Burial incl. casket'), ('Basic-services fee', 'Basic-services fee')]:
    x = next(t for t in r['T1_by_measure'] if t['label'] == key)
    rows.append(f"{lab} & {x['n']} & {x['new_chg']}/{x['new_n']} ({pc(x['rate_new'])}) & {x['same_chg']}/{x['same_n']} ({pc(x['rate_same'])}) & "
                f"{f3(x['sens'])} & {f3(x['spec'])} & {f3(x['J'])} [{x['J_ci'][0]:.2f}, {x['J_ci'][1]:.2f}] \\\\")
(TAB / 'table1_measures.tex').write_text(r"""\begin{table}[H]\centering\small
\caption{Effective-date changes and repricing by price, Greater Austin, annual intervals.}\label{tab:measures}
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}\toprule
 & & \multicolumn{2}{c}{Repriced/intervals (\%)} & & & \\\cmidrule(lr){3-4}
Price & $N$ & New date & Same date & Sens. & Spec. & $J$ \\\midrule
""" + '\n'.join(rows) + r"""
\bottomrule\end{tabular*}
\begin{minipage}{\textwidth}\vspace{4pt}\footnotesize Notes: Single-price rows use every interval with that price at both ends. Repricing: a change of more than \$5. Sens.\ (Spec.): share of intervals with (without) repricing that have a new (unchanged) date; $J=$ Sens.\ + Spec.\ $-1$, with 95\% establishment-bootstrap intervals.\end{minipage}
\end{table}
""")
o = r2['ownership']; ind, mul = o['metrics_independent'], o['metrics_multi-location']
dec = o['multi_decomposition']
def cell(k):
    x = o[k]; return f"{x['coef']:.3f} ({x['se']:.3f}) [{x['wild_p']:.3f}]"
miss = lambda x: x['same_chg'] / (x['same_chg'] + x['new_chg'])
fa = lambda x: (x['new_n'] - x['new_chg']) / (x['n'] - x['same_chg'] - x['new_chg'])
(TAB / 'table2_ownership.tex').write_text(r"""\begin{table}[H]\centering\small
\caption{Ownership and the two measures of repricing, Greater Austin.}\label{tab:ownership}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcc@{}}\toprule
 & Independent & Multi-location \\\midrule
Establishments (intervals) & """ + f"{ind['establishments']} ({ind['n']}) & {mul['establishments']} ({mul['n']})" + r""" \\
New date (\%) & """ + f"{pc(ind['freq_D'])} & {pc(mul['freq_D'])}" + r""" \\
Price change (\%) & """ + f"{pc(ind['freq_R'])} & {pc(mul['freq_R'])}" + r""" \\
Price changes with unchanged date (\%) & """ + f"{pc(miss(ind))} & {pc(miss(mul))}" + r""" \\
Stable intervals with new date (\%) & """ + f"{pc(fa(ind))} & {pc(fa(mul))}" + r""" \\\midrule
 & Date change & Price change \\\midrule
Multi-location owner & """ + f"{cell('D on multi')} & {cell('R on multi')}" + r""" \\
\bottomrule\end{tabular*}
\begin{minipage}{\textwidth}\vspace{4pt}\footnotesize Notes: Main sample of 348 intervals. Multi-location: the owner holds two or more surveyed homes, including the seven homes of one national chain. Bottom row: linear probability models with year effects; clustered standard errors in parentheses; wild-cluster bootstrap $p$-values in brackets. If the date's errors did not depend on ownership, the date coefficient would be $J$ times the price coefficient, """ + f"{dec['J_times_gamma_R']:.3f}" + r"""; the 95\% bootstrap interval for the difference is """ + f"{dec['ci_gamma_D_minus_J_gamma_R'][0]:.3f}--{dec['ci_gamma_D_minus_J_gamma_R'][1]:.3f}" + r""".\end{minipage}
\end{table}
""")
print('tables written')
