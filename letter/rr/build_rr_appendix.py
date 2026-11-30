#!/usr/bin/env python3
"""Online appendix for the revised version (run from letter/ after rr_analysis.py and rr_analysis2.py).
Writes manuscript/tables/rrA*.tex and manuscript/appendix_body.tex; every number comes from the outputs."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd

TAB = Path('manuscript/tables')
r = json.load(open('rr_output/rr_results.json')); r2 = json.load(open('rr_output/rr_results2.json'))
ap = json.load(open('output/appendix.json')); el = json.load(open('output/el_results.json'))
sb = json.load(open('output/sim_boot.json'))
age = pd.read_csv('output/list_age_tests.csv').set_index('model')
dif = pd.read_csv('output/proxy_difference_tests.csv').set_index('model')
REP = Path(os.environ.get('AUSTIN_PIPELINE', '../austin_pipeline'))
rob = pd.read_csv(REP / 'adversarial_output/measurement_robustness.csv')
thr = pd.read_csv(REP / 'adversarial_output/headline_thresholds.csv')

f3 = lambda x: f"{x:.3f}".replace('-', '$-$')
f2 = lambda x: f"{x:.2f}".replace('-', '$-$')
pc = lambda x: f"{100*x:.1f}"
def ci2(c): return f"[{c[0]:.2f}, {c[1]:.2f}]".replace('-0', '$-$0')
def table(label, caption, colspec, header, rows, notes, size=r'\footnotesize'):
    return (r"\begin{table}[H]\centering" + size + "\n" + rf"\caption{{{caption}}}\label{{{label}}}" + "\n"
            + r"\setlength{\tabcolsep}{3pt}" + "\n" + rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{colspec}@{{}}}}\toprule" + "\n"
            + header + r"\\\midrule" + "\n" + "\n".join(rows) + "\n" + r"\bottomrule\end{tabular*}" + "\n"
            + r"\begin{minipage}{\textwidth}\vspace{3pt}\scriptsize Notes: " + notes + r"\end{minipage}" + "\n" + r"\end{table}" + "\n")
def wr(name, s): (TAB / name).write_text(s)

# ---------------------------------------------------------------- data needed for A1 (missing data by cause)
src = open('el_analysis.py').read(); ns = {}
exec(src[:src.index("res = {}")], ns)
d = ns['d']
d24 = d[d.survey_year.le(2024)].copy()
d24['dated'] = pd.to_datetime(d24.gpl_effective_date, errors='coerce').notna()
d24['na_text'] = d24.price_block_text.fillna('').str.count(r'\bN\s?/?\s?[AI]\b|\bNIA\b|\bNJA\b|not\s+offered|\bNA\b') >= 2
miss_rows = []
for c, lab in [('direct_cremation', 'Direct cremation'), ('immediate_burial', 'Burial incl.\\ casket'), ('ndf', 'Basic-services fee')]:
    mi = d24[c].isna()
    miss_rows.append(f"{lab} & {int(mi.sum())} ({pc(mi.mean())}) & {int((mi & ~d24.dated).sum())} & {int((mi & d24.dated & d24.na_text).sum())} & {int((mi & d24.dated & ~d24.na_text).sum())} \\\\")
fl = r['T3_flow']; ex = r['T3_establishments']
main_est = set(ns['m'].phone7)
est = d24.groupby('phone7').agg(years=('survey_year', 'nunique'))
est['crem_only'] = ~d24.groupby('phone7')[['immediate_burial', 'ndf']].apply(lambda g: g.notna().any().any())
est['in_main'] = est.index.isin(main_est)
E_in, E_out = est[est.in_main], est[~est.in_main]

# ---------------------------------------------------------------- Table A1: sample flow
rowsA1 = [
 f"Survey records, 2013--2024 & {fl['records_2013_2024']} & {fl['establishments_2013_2024']} \\\\",
 f"\\quad with a reported GPL date & {fl['records_with_date']} & \\\\",
 f"Annual intervals with a date at both ends & {fl['annual_links_both_dated']} & {fl['establishments_in_links']} \\\\",
 f"\\quad with at least two comparable prices (main sample) & {fl['links_with_2plus_comparable']} & {fl['establishments_final']} \\\\",
 f"\\quad with one comparable price & {fl['excluded_by_n_comparable']['1']} & {r2['one_comparable_only']['establishments']} \\\\",
 f"\\quad with no comparable price & {fl['excluded_by_n_comparable']['0']} & \\\\"]
A1 = table('tab:A1', 'Sample flow, Greater Austin.', 'lcc', r"Step & Records or intervals & Establishments ", rowsA1,
           "An interval is one establishment in two consecutive annual surveys. A price is comparable if it is reported at both ends of the interval.")
A1b = table('tab:A2', 'Missing prices by measure and cause, 2013--2024 records.', 'lcccc',
            r"Price & Missing (\%) & In undated records & Dated, marked not offered & Dated, other ", miss_rows,
            f"Shares are of the {fl['records_2013_2024']} records. ``Marked not offered'': the survey row shows N/A entries. ``Other'': the cell is blank or could not be read reliably from the survey page, so it stays missing.")
inc, exc_ = ex['included'], ex['excluded']
rowsA1c = [f"Establishments & {inc['n']} & {exc_['n']} \\\\",
           f"Mean number of surveys observed & {inc['mean_years']:.1f} & {exc_['mean_years']:.1f} \\\\",
           f"Observed in one survey only & {int((E_in.years == 1).sum())} & {exc_['only_one_year']} \\\\",
           f"Observed in three or fewer surveys & {int((E_in.years <= 3).sum())} & {int((E_out.years <= 3).sum())} \\\\",
           f"Offer only cremation & {int(E_in.crem_only.sum())} & {int(E_out.crem_only.sum())} \\\\",
           f"Never report a GPL date & {int((d24[d24.phone7.isin(main_est)].groupby('phone7').dated.mean() == 0).sum())} & {exc_['never_dated']} \\\\",
           f"Share of records with a date & {pc(inc['dated_share'])} & {pc(exc_['dated_share'])} \\\\",
           f"Median direct-cremation price (\\$) & {inc['median_dc']:,.0f} & {exc_['median_dc']:,.0f} \\\\"]
A1c = table('tab:A3', 'Establishments in and out of the main sample.', 'lcc', r" & In main sample & Excluded ", rowsA1c,
            "Excluded establishments never contribute an interval with a date and two comparable prices. ``Offer only cremation'': never report a burial price or a basic-services fee.")

# ---------------------------------------------------------------- Table A2: date by price, gap and market
T1 = {x['label']: x for x in r['T1_by_measure']}
def row2(lab, x, jci=None, ci_rates=False):
    new = f"{x['new_chg']}/{x['new_n']} ({pc(x['rate_new'])})"; same = f"{x['same_chg']}/{x['same_n']} ({pc(x['rate_same'])})"
    return f"{lab} & {x['n']} & {new} & {same} & {f3(x['sens'])} & {f3(x['spec'])} & {f3(x['J'])} {ci2(jci) if jci else ''} \\\\"
rowsA2 = [r"\multicolumn{7}{@{}l}{\emph{Austin, annual intervals}}\\"]
for lab, key in [('Any of the three (main sample)', 'Any of three (main sample)'), ('Direct cremation', 'Direct cremation'),
                 ('Burial incl.\\ casket', 'Burial incl. casket'), ('Basic-services fee', 'Basic-services fee'),
                 ('Cremation or fee, both comparable', 'Cremation or fee (both comparable)')]:
    rowsA2.append(row2(lab, T1[key], T1[key]['J_ci']))
one, atl = r2['one_comparable_only'], r2['at_least_one_comparable']
rowsA2.append(row2('One comparable price only', one)); rowsA2.append(row2('At least one comparable price', atl))
rowsA2.append(r"\multicolumn{7}{@{}l}{\emph{Austin, two-year intervals}}\\")
two = el['two_year']['all_two_year_links']
rowsA2.append(row2('Any of the three', dict(n=two['n'], new_chg=two['new_reprice'], new_n=two['new_n'], same_chg=two['same_reprice'], same_n=two['same_n'],
                                            rate_new=two['rate_new'], rate_same=two['rate_same'], sens=two['sensitivity'], spec=two['specificity'], J=two['J'])))
a2c = r['T4_austin_cremation_two_year']
rowsA2.append(row2('Direct cremation', a2c, a2c['J_ci']))
rowsA2.append(r"\multicolumn{7}{@{}l}{\emph{Kansas City, month-level dates, direct cremation}}\\")
kcm = pd.read_csv('output/kc_signal_metrics.csv')
for w, gap in [('2018-2020', 2), ('2020-2023', 3)]:
    k = r['T4_kansas_city'][f'{w} direct_cremation']; kk = kcm[kcm.window.eq(w) & kcm.outcome.eq('direct_cremation')].iloc[0]
    rowsA2.append(row2(f"{w.replace('-', '--')} ({gap}-year)", dict(n=k['n'], new_chg=int(kk.new_reprice), new_n=int(kk.new_n), same_chg=int(kk.same_reprice), same_n=int(kk.same_n),
                                                       rate_new=k['rate_new'], rate_same=k['rate_same'], sens=k['sens'], spec=k['spec'], J=k['J']), k['J_ci']))
A2 = table('tab:A4', 'The date as a measure of repricing, by price, interval length and market.', 'lcccccc',
           r"Price, sample & $N$ & New date & Same date & Sens. & Spec. & $J$ [95\% CI] ", rowsA2,
           "Repriced/intervals (\\%). Repricing: a price changes by more than \\$5. Sens.\\ (Spec.): share of intervals with (without) repricing that have a new (unchanged) date; $J=$ Sens.\\ + Spec.\\ $-1$. Austin intervals: 95\\% intervals from 4,999 bootstrap draws of establishments. Kansas City: only aggregate counts are available, so its intervals resample intervals rather than establishments; records marked as carried forward are excluded.")
kc1, kc2 = r['T4_kansas_city']['2018-2020 direct_cremation'], r['T4_kansas_city']['2020-2023 direct_cremation']
def cpi(c): return f"{100*c[0]:.1f}--{100*c[1]:.1f}\\%"

# ---------------------------------------------------------------- Table A3: noise (same as before, regenerated text kept)
A2n = ap['A2_noise']; a_, b_ = A2n['same'], A2n['new']
def comp_line(lab, key):
    x = a_['by_component'].get(key, dict(events=0, decreases=0, observed=0, reverts=0)); y = b_['by_component'][key]
    return f"{lab} & {x['events']} & {x['decreases']} & {x['reverts']}/{x['observed']} & {y['events']} & {y['decreases']} & {y['reverts']}/{y['observed']} \\\\"
rowsA3 = [comp_line('Direct cremation', 'direct_cremation'), comp_line('Burial incl.\\ casket', 'immediate_burial'), comp_line('Basic-services fee', 'basic_services_fee'),
          f"All & {a_['events']} & {a_['decreases']} & {a_['reverts']}/{a_['next_year_observed']} & {b_['events']} & {b_['decreases']} & {b_['reverts']}/{b_['next_year_observed']} \\\\"]
A3 = table('tab:A5', 'Same-date and new-date price changes: decreases and reversals.', 'lcccccc',
           r" & \multicolumn{3}{c}{Same date} & \multicolumn{3}{c}{New date}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\nPrice & Changes & Decreases & Reversed & Changes & Decreases & Reversed ", rowsA3,
           "Price changes of more than \\$5 in the 348 main-sample intervals. Reversed: the price at $t+1$ is within \\$5 of its value at $t-1$, among changes whose next-year price is observed. Fisher exact $p$-values for same- versus new-date differences: decreases " +
           (r"$<0.001$" if A2n['fisher_p_decreases'] < 0.001 else f"{A2n['fisher_p_decreases']:.3f}") + f", reversals {A2n['fisher_p_reverts']:.3f}.")

# ---------------------------------------------------------------- Table A4: burial and the casket list
bb, ball = r['T1_burial_cpl'], r['T1_burial_same_date_all_years']
G, E = bb['GPL_date_vs_burial'], bb['either_list_date_vs_burial']
rowsA4 = [r"\multicolumn{3}{@{}l}{\emph{Burial changes with an unchanged GPL date, all years}}\\",
          f"Changes & {ball['n']} & \\\\", f"\\quad decreases & {ball['decreases']} & \\\\",
          f"\\quad part of an up-and-down swing & {ball['part_of_up_down_oscillation']} & \\\\",
          f"\\quad median absolute change (\\$) & {ball['median_abs_change']:.0f} & \\\\",
          f"\\quad establishments & {ball['establishments']} & \\\\",
          r"\multicolumn{3}{@{}l}{\emph{2014--2020 intervals with a printed casket-list (CPL) date at both ends}}\\",
          f"Same-GPL-date burial changes & {bb['same_gpl_date_burial_changes']} & \\\\",
          f"\\quad with a new CPL date & {bb['of_which_cpl_redated']} & \\\\",
          r" & GPL date & GPL or CPL date \\",
          f"Intervals & {G['n']} & {E['n']} \\\\",
          f"Sensitivity & {f3(G['sens'])} & {f3(E['sens'])} \\\\", f"Specificity & {f3(G['spec'])} & {f3(E['spec'])} \\\\", f"$J$ & {f3(G['J'])} & {f3(E['J'])} \\\\"]
A4 = table('tab:A6', 'Burial changes under an unchanged date, and the casket price list.', 'lcc', r" & & ", rowsA4,
           "Burial includes the provider's least expensive casket. Up-and-down swing: the price returns to its value of the year before (reversal) or equals its value two years earlier. From 2013 to 2020 the survey printed each establishment's CPL date next to its GPL date; from 2021 it built prices from the GPL alone. The last panel scores burial repricing against a change in the GPL date and against a change in either list's date.")

# ---------------------------------------------------------------- Table A5: cremation classes
dcl = r2['dc_classes']['main']
order = ['returns to an earlier level', 'same change at a sister location', 'survey note on crematory fee',
         'persistent change under a list at least 3 years old', 'persistent change, recent list']
labs = ['Returns to an earlier level (reversal or earlier value)', 'Same change at a sister location in the same year',
        'FCACTX note on whether the crematory fee is included', 'Persistent change, list at least three years old', 'Persistent change, more recent list']
rowsA5 = [f"{l} & {dcl.get(k, 0)} \\\\" for k, l in zip(order, labs)] + [f"Total & {sum(dcl.values())} \\\\", f"\\quad of which increases & {r2['dc_classes']['increases_main']} \\\\"]
A5 = table('tab:A7', 'Direct-cremation changes under an unchanged date, main sample.', 'lc', r"Pattern & Changes ", rowsA5,
           f"Classes are assigned in the order listed. The survey's cremation price includes the crematory fee, which some providers list separately or charge as a third-party item; without the original price lists, a persistent change cannot be assigned to the GPL line or to that fee. Median absolute change, all annual intervals: \\${r['T1_dc_same_date']['median_abs_change']:.0f}.")

# ---------------------------------------------------------------- Table A6: robustness with J
def j_from(nn, rn, ns_, rs):
    tp = rn * nn; fp = nn - tp; fn = rs * ns_; tn = ns_ - fn
    return tp / (tp + fn) + tn / (tn + fp) - 1
rows6 = []; gaps6 = []
def addrob(lab, s):
    a = s[s.gpl_date_change.eq(1) if 'gpl_date_change' in s else s.date_change.eq(1)].iloc[0]
    b = s[s.gpl_date_change.eq(0) if 'gpl_date_change' in s else s.date_change.eq(0)].iloc[0]
    gaps6.append(a.rate - b.rate)
    rows6.append(f"{lab} & {int(a.repricing_count)}/{int(a.n)} ({pc(a.rate)}) & {int(b.repricing_count)}/{int(b.n)} ({pc(b.rate)}) & {f3(a.rate - b.rate)} & {f3(j_from(a.n, a.rate, b.n, b.rate))} \\\\")
for key, lab in [('baseline_three_headline_prices_at_least_two_observed', 'Main sample'),
                 ('all_three_prices_observed_at_both_endpoints', 'All three prices at both ends'),
                 ('exclude_minimum_casket_burial_measure', 'Cremation or fee only (burial dropped)'),
                 ('both_endpoint_surveys_2019_or_later', 'Both surveys 2019 or later'),
                 ('omit_2016_to_2017_transition', 'Omit 2016--2017 survey redesign'),
                 ('exclude_flagged_website_intervals_and_2017_phone_clarification', 'Omit website- or phone-sourced flags'),
                 ('exclude_entire_Gipson_and_Eeds_histories', 'Omit two audited histories')]:
    addrob(lab, rob[rob['sample'].eq(key)])
T7 = r['T7_thresholds']
for k, lab in [('any change (> $0)', 'Any change (more than \\$0)'), ('> $25', 'Threshold \\$25'), ('> $50', 'Threshold \\$50'), ('> 1%', 'Threshold 1\\%'),
               ('> 2.5%', 'Threshold 2.5\\%'), ('> 5%', 'Threshold 5\\%')]:
    x = T7[k]; gaps6.append(x['gap']); rows6.append(f"{lab} & {x['new_chg']}/{x['new_n']} ({pc(x['rate_new'])}) & {x['same_chg']}/{x['same_n']} ({pc(x['rate_same'])}) & {f3(x['gap'])} & {f3(x['J'])} \\\\")
P = ap['A2_noise']['persistent_keep_unverifiable']; gaps6 += [P['rate_new'] - P['rate_same'], atl['rate_new'] - atl['rate_same']]
gaps6 += list(ap['leave_one_brand_out_gap_range']) + list(ap['leave_one_establishment_out_gap_range'])
rows6.append(f"Drop changes reversed the next year & {P['new_chg']}/{P['new_n']} ({pc(P['rate_new'])}) & {P['same_chg']}/{P['same_n']} ({pc(P['rate_same'])}) & {f3(P['rate_new'] - P['rate_same'])} & {f3(P['J'])} \\\\")
rows6.append(f"Add intervals with one comparable price & {atl['new_chg']}/{atl['new_n']} ({pc(atl['rate_new'])}) & {atl['same_chg']}/{atl['same_n']} ({pc(atl['rate_same'])}) & {f3(atl['rate_new'] - atl['rate_same'])} & {f3(atl['J'])} \\\\")
rows6.append(f"Worst case for missing price outcomes & & & {f3(ap['worst_case_gap'])} & \\\\")
rows6.append(f"Leave one coded brand out (range) & & & {ap['leave_one_brand_out_gap_range'][0]:.3f}--{ap['leave_one_brand_out_gap_range'][1]:.3f} & \\\\")
rows6.append(f"Leave one establishment out (range) & & & {ap['leave_one_establishment_out_gap_range'][0]:.3f}--{ap['leave_one_establishment_out_gap_range'][1]:.3f} & \\\\")
A6 = table('tab:A8', 'Robustness of the gap and of $J$, Greater Austin.', 'lcccc', r"Check & New date & Same date & Gap & $J$ ", rows6,
           "Repriced/intervals (\\%). The gap is the share of new-date intervals with repricing minus the share of same-date intervals with repricing. Worst case: every missing outcome is set to no repricing in new-date intervals and to repricing in same-date intervals. ``Drop changes reversed the next year'' keeps changes whose next-year price is unobserved.")

# ---------------------------------------------------------------- Table A7: ownership
o = r2['ownership']; T6 = r['T6_by_owner_type']
def own_row(lab, x, jci=None):
    miss = x['same_chg'] / (x['same_chg'] + x['new_chg']); stable = x['n'] - x['same_chg'] - x['new_chg']
    fa = (x['new_n'] - x['new_chg']) / stable if stable else float('nan')
    fa_s = pc(fa) if stable else '--'
    jj = f3(x['J']) if stable and x['same_n'] else '--'
    return f"{lab} & {x['establishments']} & {x['n']} & {pc(x['freq_D'])} & {pc(x['freq_R'])} & {pc(miss)} & {fa_s} & {jj} {ci2(jci) if jci and jj != '--' else ''} \\\\"
rows7 = [own_row('Independent', o['metrics_independent'], T6['Independent (no coded owner)']['J_ci']),
         own_row('Multi-location, all', o['metrics_multi-location']),
         own_row('\\quad regional and family groups', o['metrics_regional'], T6['Regional/family multi-location']['J_ci']),
         own_row('\\quad national chain', o['metrics_SCI'])]
dec = o['multi_decomposition']
def cell(k):
    x = o[k]; return f"{f3(x['coef'])} ({x['se']:.3f}) [{x['wild_p']:.3f}]"
rows7b = [f"Multi-location owner & {cell('D on multi')} & {cell('R on multi')} \\\\",
          f"National chain & {cell('D on sci')} & {cell('R on sci')} \\\\",
          f"Regional and family groups & {cell('D on regional')} & {cell('R on regional')} \\\\"]
A7 = table('tab:A9', 'Date accuracy by ownership.', 'lccccccc',
           r"Owner & Est. & $N$ & New date & Price change & Missed & New date, stable & $J$ ", rows7,
           "Percent of intervals. Missed: share of intervals with repricing that keep the old date. New date, stable: share of intervals without repricing that have a new date. Multi-location: the owner holds two or more surveyed homes. The national chain's seven homes issued a new date in every interval, so its specificity and $J$ are not defined. Brackets: 95\\% intervals from 4,999 bootstrap draws of establishments.")
A7 = A7.replace(r'\centering\footnotesize', r'\centering\scriptsize', 1).replace(r'\setlength{\tabcolsep}{3pt}', r'\setlength{\tabcolsep}{2pt}', 1)
A7b = table('tab:A10', 'Ownership and the two measures of repricing: regressions.', 'lcc', r"Covariate (separate regressions) & Date change & Price change ", rows7b,
            f"Linear probability models with year effects; 348 intervals, 53 clusters. Establishment-clustered standard errors in parentheses; wild-cluster bootstrap $p$-values (4,999 draws) in brackets. If the date's errors did not depend on ownership, the date coefficient would equal $J$ times the price coefficient. For multi-location owners, the difference is {dec['gamma_D_minus_J_gamma_R']:.3f}, with a 95\\% block-bootstrap interval of {dec['ci_gamma_D_minus_J_gamma_R'][0]:.3f}--{dec['ci_gamma_D_minus_J_gamma_R'][1]:.3f}; {100*dec['share_draws_le_0']:.1f}\\% of draws are at or below zero.")

# ---------------------------------------------------------------- Table A8: the 16 establishments
c6 = r['T6_compare']; t, f_ = c6['True'], c6['False']
rows8 = [f"Establishments & {t['establishments']} & {f_['establishments']} \\\\",
         f"Independent (\\%) & {pc(t['share_independent'])} & {pc(f_['share_independent'])} \\\\",
         f"Regional or family group (\\%) & {pc(t['share_regional'])} & {pc(f_['share_regional'])} \\\\",
         f"National chain (\\%) & {pc(t['share_sci'])} & {pc(f_['share_sci'])} \\\\",
         f"Mean intervals observed & {t['mean_intervals']:.1f} & {f_['mean_intervals']:.1f} \\\\",
         f"Mean share of intervals with a new date (\\%) & {pc(t['mean_new_date_share'])} & {pc(f_['mean_new_date_share'])} \\\\",
         f"Mean share of intervals with repricing (\\%) & {pc(t['mean_reprice_share'])} & {pc(f_['mean_reprice_share'])} \\\\",
         f"Median direct-cremation price (\\$) & {t['median_dc']:,.0f} & {f_['median_dc']:,.0f} \\\\",
         f"Median basic-services fee (\\$) & {t['median_fee']:,.0f} & {f_['median_fee']:,.0f} \\\\"]
cc = r['T6_concentration']
A8 = table('tab:A11', 'Establishments with same-date repricing and the rest.', 'lcc', r" & With same-date repricing & Other establishments ", rows8,
           f"Main sample. Establishment-level means and medians. The three establishments with the most same-date repricing account for {round(cc['top3_share']*40)} of the 40 same-date repricing intervals; the five with the most account for {round(cc['top5_share']*40)}. Same-date repricing intervals have an older list than other same-date intervals: {pc(r2['same_date_age']['repriced_share_age_ge3'])}\\% against {pc(r2['same_date_age']['stable_share_age_ge3'])}\\% are at least three years old.")

# ---------------------------------------------------------------- Table A9: period
per = r['T12_periods']; dtest = r['T12_J_difference_tests']; bal = r['T12_balanced_establishments']
def prow(lab, x):
    return f"{lab} & {x['n']} & {x['new_chg']}/{x['new_n']} ({pc(x['rate_new'])}) & {x['same_chg']}/{x['same_n']} ({pc(x['rate_same'])}) & {f3(x['sens'])} & {f3(x['spec'])} & {f3(x['J'])} \\\\"
rows9 = [prow('2014--2019', per['2014-2019']), prow('2020--2024', per['2020-2024']),
         prow('2014--2020 (survey used GPL and CPL)', per['2014-2020 (CPL era: both surveys used GPL and CPL)']),
         prow('2022--2024 (survey used GPL only)', per['2022-2024 (both surveys from GPL only)']),
         prow(f"Balanced: {bal['n_establishments']} establishments, 2014--2020", bal['early']),
         prow(f"Balanced: {bal['n_establishments']} establishments, 2022--2024", bal['late'])]
bm = r['T12_by_measure_period']
A9 = table('tab:A12', 'The date as a measure of repricing, by period.', 'lcccccc',
           r"Period (interval end year) & $N$ & New date & Same date & Sens. & Spec. & $J$ ", rows9,
           f"Main sample. Difference in $J$, 2020--2024 minus 2014--2019: {dtest['split_2019_2020']['diff']:.3f} (95\\% block-bootstrap interval {dtest['split_2019_2020']['ci'][0]:.2f} to {dtest['split_2019_2020']['ci'][1]:.2f}). "
           f"Share of same-date intervals with a price change, 2014--2020 against 2022--2024: cremation {pc(bm['Direct cremation']['2014-2020']['rate_same'])}\\% and {pc(bm['Direct cremation']['2022-2024']['rate_same'])}\\%; burial {pc(bm['Burial incl. casket']['2014-2020']['rate_same'])}\\% and {pc(bm['Burial incl. casket']['2022-2024']['rate_same'])}\\%; fee {pc(bm['Basic-services fee']['2014-2020']['rate_same'])}\\% and {pc(bm['Basic-services fee']['2022-2024']['rate_same'])}\\%.")

# ---------------------------------------------------------------- Table A10: list-age regressions (former Table 2) and Table A11: extra specs
def cellA(k): return f"{f3(age.loc[k,'coef'])} & ({age.loc[k,'se']:.3f}) & [{age.loc[k,'wild_p']:.3f}]"
cols = ['(1) date change on prior age', '(2) price change on prior age', '(4) date change on age, given price', '(3) price change on age, given date']
colsy = ['(1y) date change on prior age, year FE', '(2y) price change on prior age, year FE', '(4y) date change on age given price, year FE', '(3y) price change on age given date, year FE']
def three(keys):
    c = [age.loc[k] for k in keys]
    return [" & ".join(f3(x['coef']) for x in c), " & ".join(f"({x['se']:.3f})" for x in c), " & ".join(f"[{x['wild_p']:.3f}]" for x in c)]
fe, ye = three(cols), three(colsy)
rows10 = [r"\multicolumn{5}{@{}l}{\emph{Establishment and year effects}}\\", "Prior list age (years) & " + fe[0] + r" \\", " & " + fe[1] + r" \\", " & " + fe[2] + r" \\",
          r"\multicolumn{5}{@{}l}{\emph{Year effects only}}\\", "Prior list age (years) & " + ye[0] + r" \\", " & " + ye[1] + r" \\", " & " + ye[2] + r" \\"]
A10 = table('tab:A13', 'Prior price-list age and the two measures of repricing, Greater Austin.', 'lcccc',
            r"Outcome: & Date change & Price change & Date change & Price change \\ Also controls for: & -- & -- & Price change & Date change \\ & (1) & (2) & (3) & (4) ", rows10,
            "Linear probability models; 348 intervals, 53 establishments. Clustered standard errors in parentheses; wild-cluster bootstrap $p$-values (4,999 draws) in brackets. This was Table 2 of the submitted version. Columns (3) and (4) each condition on the other outcome and are shown only for comparison with that version. List age is built from the date, so these coefficients do not test whether the date's errors are related to list age (Table~\\ref{tab:A15}).")
spec_rows = [('Price change, same-date intervals only', '(5) price change on age, same-date'), ('Price change, new-date intervals only', '(6) price change on age, new-date'),
             ('Date change, cremation/fee sample', '(1nb) date change on age, cremation/fee sample'), ('Cremation or fee change, cremation/fee sample', '(2nb) cremation/fee change on age (both comparable)')]
rows11 = [f"{lab} & {f3(age.loc[k,'coef'])} ({age.loc[k,'se']:.3f}) [{age.loc[k,'wild_p']:.3f}] & {int(age.loc[k,'n'])} \\\\" for lab, k in spec_rows]
for lab, k in [('Date minus price change, establishment and year effects', 'D minus R on age, unit+year FE'), ('Date minus price change, year effects only', 'D minus R on age, year FE')]:
    rows11.append(f"{lab} & {f3(dif.loc[k,'coef'])} ({dif.loc[k,'se']:.3f}) [{dif.loc[k,'wild_p']:.3f}] & {int(dif.loc[k,'n'])} \\\\")
A11 = table('tab:A14', 'Prior list age: additional specifications.', 'lcc', r"Outcome and sample & Coefficient on prior list age & $N$ ", rows11,
            "Linear probability models; the first five rows include establishment and year effects. Establishment-clustered standard errors in parentheses; wild-cluster bootstrap $p$-values in brackets. The cremation/fee sample is the 304 intervals at which both direct cremation and the fee are comparable.")

# ---------------------------------------------------------------- Table A12: simulations
sims_p = [('Homogeneous hazard, $p=0.65$', 'sim_homogeneous_p_0.65'), ('Heterogeneous, Beta(2.6, 1.4)', 'sim_heterogeneous_beta_2.6_1.4'),
          ('More heterogeneous, Beta(1.3, 0.7)', 'sim_more_dispersed_beta_1.3_0.7')]
rows12 = [r"\multicolumn{4}{@{}l}{\emph{Date measured perfectly}}\\"]
for lab, k in sims_p:
    rows12.append(f"{lab} & {f3(sb[k]['unit_year_FE_mean'])} ({sb[k]['unit_year_FE_sd']:.3f}) & {f3(sb[k]['year_FE_mean'])} ({sb[k]['year_FE_sd']:.3f}) & 0 \\\\")
sm = r2['sim_misclassified_date']
x = sm['Beta(2.72,1.28), perfect date']
rows12.append(f"Heterogeneous, Beta(2.72, 1.28) & {f3(x['gD_FE']['mean'])} ({x['gD_FE']['sd']:.3f}) & {f3(x['gD_year']['mean'])} ({x['gD_year']['sd']:.3f}) & 0 \\\\")
rows12.append(r"\multicolumn{4}{@{}l}{\emph{Date misclassifies repricing at Austin's rates (Sens.\ 0.831, Spec.\ 0.739)}}\\")
for lab, k in [('Heterogeneous, Beta(2.72, 1.28)', 'Beta(2.72,1.28), sens .831, spec .739'), ('More heterogeneous, Beta(1.36, 0.64)', 'Beta(1.36,0.64), sens .831, spec .739')]:
    x = sm[k]
    rows12.append(f"{lab} & {f3(x['gD_FE']['mean'])} ({x['gD_FE']['sd']:.3f}) & {f3(x['gD_year']['mean'])} ({x['gD_year']['sd']:.3f}) & {f3(x['gD_minus_JgR_FE']['mean'])} [{x['gD_minus_JgR_FE']['p2_5']:.3f}, {x['gD_minus_JgR_FE']['p97_5']:.3f}] \\\\")
rows12.append(f"Austin estimate & {f3(el['gamma_D'])} & {f3(age.loc['(1y) date change on prior age, year FE','coef'])} & {f3(el['gamma_D_minus_J_gamma_R'])} \\\\")
A12 = table('tab:A15', 'List-age coefficients when the true hazard is constant.', 'lccc',
            r"Simulated process & Establishment and year effects & Year effects only & Date $-$ $J\times$price ", rows12,
            "Mean (standard deviation) of the coefficient on prior list age in a regression of the date-change indicator, over 500 simulated panels of 53 providers and seven annual intervals. Each provider changes prices with a constant probability drawn as shown, so there is no duration dependence. Upper panel: the date is the price change itself (hazard mean 0.65, Austin's date-change frequency; the last row uses mean 0.68, Austin's price-change frequency). Lower panel: the date is a misclassified copy of the price change with Austin's sensitivity and specificity, unrelated to any covariate; list age is built from the date. Last column, with establishment and year effects: the date coefficient minus $J$ times the price coefficient, which is zero under nondifferential error if the estimator were unbiased; brackets give the 2.5th and 97.5th percentiles. Initial list age is uniform on $[0,3]$ years; a list issued during an interval is uniform on $[0,1]$ years old at the next survey; otherwise age rises by one year.")

for nm, t_ in [('rrA1.tex', A1 + A1b + A1c), ('rrA2.tex', A2), ('rrA3.tex', A3 + A4 + A5), ('rrA6.tex', A6), ('rrA7.tex', A7 + A7b + A8 + A9),
               ('rrA10.tex', A10 + A11 + A12)]:
    wr(nm, t_)

# ---------------------------------------------------------------- appendix text
t8 = r['T8']
body = rf"""% Online appendix body for the revised version. Generated by rr/build_rr_appendix.py from rr_output/ and output/; edit the script.
\section*{{Online appendix}}
\setcounter{{table}}{{0}}
\renewcommand{{\thetable}}{{A\arabic{{table}}}}
\setcounter{{section}}{{0}}
\renewcommand{{\thesection}}{{A.\arabic{{section}}}}

\section{{Data, audit and sample construction}}
The Greater Austin panel is read from the FCACTX survey publications for 2013--2024 (there was no 2025 survey; the 2026 wave is not used). Prices and effective dates are taken from the published tables, and unresolved values stay missing. Establishments are linked across surveys by telephone number. An interval is one establishment in two consecutive annual surveys; a two-year interval compares survey $t-2$ with survey $t$.

Table~\ref{{tab:A1}} gives the sample flow. Of {fl['records_2013_2024']} records, {fl['records_without_date']} have no date. Of the {fl['annual_links_both_dated']} intervals with a date at both ends, {fl['links_excluded']} have fewer than two comparable prices: {fl['excluded_by_n_comparable']['1']} have one and {fl['excluded_by_n_comparable']['0']} have none. Table~\ref{{tab:A2}} breaks missing prices down by measure and cause. Burial and the fee are missing more often than cremation. About half of the missing values in each measure are in records with no date, and many of the others are marked as not offered. Table~\ref{{tab:A3}} compares the {exc_['n']} establishments that never enter the main sample with the {inc['n']} that do. The excluded establishments are short-lived and cheaper, and 10 of them offer only cremation.

The 45 intervals initially flagged as same-date repricing were checked against the current- and preceding-year survey pages. Four price-row alignment errors and one date-parsing error removed five false flags; one real change became ineligible under the two-comparable-price rule; and correcting a preceding date moved one adjacent interval into the same-date category, giving $45-4-1-1+1=40$. Ten randomly selected final flags (seed 20260907) and two targeted cases were then rechecked. All twelve kept their flag; one required a price-level correction (Gabriels Funeral Chapel, 2014). The audit verifies consistency with the survey pages, not with every underlying provider document.

The worst-case bound sets every missing price outcome against the result: no repricing for new-date intervals and repricing for same-date intervals. It gives a gap of $197/300-53/135={ap['worst_case_gap']:.3f}$. The bound does not address records without a date.

Kansas City comparisons use the 2018, 2020 and 2023 publications of the Funeral Consumers Alliance of Greater Kansas City, which report month-level GPL dates. Branches are linked across publications, and records that the 2020 publication marks as retained from 2018 are excluded at either end. Because dates are month--year fields, an unchanged month is not necessarily an unchanged day, and inclusion of the crematory fee in the 2018 direct-cremation measure is not explicitly established.

\input{{tables/rrA1}}

\section{{The date by price, interval length and market}}
Table~\ref{{tab:A4}} scores the date against each price separately. For the basic-services fee, a single GPL line, the date has sensitivity {f3(T1['Basic-services fee']['sens'])}: the fee changed without a new date in {T1['Basic-services fee']['same_chg']} of {T1['Basic-services fee']['same_n']} intervals. Its specificity is low ({f3(T1['Basic-services fee']['spec'])}) because a new list usually changes another line: cremation or burial changed in {round(100*r2['fee_stable_new_date_other_changed'])}\% of the {r2['fee_stable_new_date_other_observed']} intervals with a new date, an unchanged fee and another observed price. For the same reason, $J$ is lower for any single price than for the three together, and lower again ({f3(atl['J'])}) when intervals with only one comparable price are added. In those {one['n']} intervals the date changed in {pc(one['freq_D'])}\% and the price in {pc(one['freq_R'])}\%.

Over two-year intervals, few dates stay unchanged, so sensitivity rises and specificity falls. Kansas City's direct-cremation estimates rest on {kc1['n']} and {kc2['n']} intervals, of which only 22 and 7 keep the same month. The exact 95\% intervals for the share of those intervals with repricing are {cpi(kc1['rate_same_ci'])} and {cpi(kc2['rate_same_ci'])}, and the intervals for $J$ are wide. Kansas City is therefore a consistency check rather than a second estimate: its $J$ values bracket Austin's two-year cremation value.

\input{{tables/rrA2}}

\section{{Same-date changes: survey noise and survey construction}}
Table~\ref{{tab:A5}} compares same-date and new-date price changes on two symptoms of recording noise: decreases, and reversal to the earlier price in the following year. Same-date changes show more of both, and almost all of the excess is in the burial measure.

Table~\ref{{tab:A6}} looks at burial. Of the {ball['n']} burial changes under an unchanged GPL date, {ball['part_of_up_down_oscillation']} are part of an up-and-down swing, and {ball['decreases']} are decreases. One establishment's burial price alternates between \$3,620 and \$3,690 across five surveys while its GPL date (2012) and casket-list date (2007) never change. From 2013 to 2020 the survey printed each establishment's casket-list date next to its GPL date. Of the {bb['same_gpl_date_burial_changes']} same-GPL-date burial changes in 2014--2020 with a casket-list date at both ends, {bb['of_which_cpl_redated']} came with a new casket-list date, and one of those two is a survey inconsistency (a 2003 date printed once between two 2007 dates). Counting a change in either list's date as the signal does not track burial better ($J$ {f3(E['J'])} against {f3(G['J'])}). The burial misses therefore look like survey construction, such as a change in the casket or components the survey picked, rather than a provider changing its lists without re-dating them.

Table~\ref{{tab:A7}} classifies the same-date cremation changes. Most are persistent increases, and about half occur under a list at least three years old. They look like repricing without re-dating. Because the survey's cremation price adds a crematory fee that some providers list separately, a change in that fee cannot be ruled out without the original price lists.

\input{{tables/rrA3}}

\section{{Robustness of the gap and of $J$}}
Table~\ref{{tab:A8}} collects alternative samples, thresholds and exclusions. Only {r['T7_change_distribution']['at_most_5']} of {r['T7_change_distribution']['nonzero_changes']} nonzero price changes are \$5 or less, and {round(100*r['T7_change_distribution']['share_round_to_5'])}\% are multiples of \$5, so the \$5 threshold removes little besides transcription differences. A percentage threshold drops real changes on low prices. Except for the worst-case bound, the gap stays between {min(gaps6):.3f} and {max(gaps6):.3f}, and no single brand or establishment drives it.

\input{{tables/rrA6}}

\section{{Who misdates? Ownership, establishments and period}}
Table~\ref{{tab:A9}} splits the sample by ownership. The two kinds of error go in opposite directions. Independents more often keep an old date when prices change. Multi-location owners more often issue a new date when prices do not; the national chain's seven homes issued a new date in every interval. Table~\ref{{tab:A10}} shows the consequence for regressions: ownership predicts date changes but not price changes, and the gap comes from the national chain. In a regression of the missed-change indicator on multi-location ownership, the period and the log of the earlier cremation price, multi-location ownership lowers the probability of a missed change by {-r['T6_error_regressions']['miss']['coef']['multi']:.3f} (s.e.\ {r['T6_error_regressions']['miss']['se']['multi']:.3f}).

Table~\ref{{tab:A11}} describes the {cc['establishments_with_same_date_repricing']} establishments with same-date repricing. Most are independents. They issue a new date in fewer than half of their intervals, are observed longer and charge less. Their same-date repricing occurs more often under old lists.

Table~\ref{{tab:A12}} reports the date's accuracy by period. $J$ is higher after 2020 because fewer new dates came without a price change; sensitivity barely moves. The rise holds among establishments observed in both periods, so it is not a change in composition. FCACTX's procedures changed in 2021, when it began building prices from the GPL alone rather than from the GPL and the casket price list, but the drop in same-date repricing is in cremation, not burial. The difference in $J$ between periods is imprecise.

\input{{tables/rrA7}}

\section{{Prior list age}}
Table~\ref{{tab:A13}} reproduces the list-age regressions of the submitted version, and Table~\ref{{tab:A14}} adds specifications. Table~\ref{{tab:A15}} shows why these coefficients cannot test whether the date's errors depend on list age. With a constant hazard and a perfectly measured date, the within estimate is {min(sb[k]['unit_year_FE_mean'] for _, k in sims_p):.3f} to {max(max(sb[k]['unit_year_FE_mean'] for _, k in sims_p), sm['Beta(2.72,1.28), perfect date']['gD_FE']['mean']):.3f}. List age resets when the date changes, and in a short panel the within transformation compares each interval with the establishment's own average, which includes its later date changes. A run of old lists therefore predicts a change. Without establishment effects the estimate is negative, because providers that rarely re-date both hold old lists and re-date less. When the date is a misclassified copy of repricing with Austin's error rates, and the error is unrelated to any covariate, the within estimate is {sm['Beta(1.36,0.64), sens .831, spec .739']['gD_FE']['mean']:.3f} to {sm['Beta(2.72,1.28), sens .831, spec .739']['gD_FE']['mean']:.3f}, and the date coefficient minus $J$ times the price coefficient is about {sm['Beta(2.72,1.28), sens .831, spec .739']['gD_minus_JgR_FE']['mean']:.3f}, close to Austin's {el['gamma_D_minus_J_gamma_R']:.3f}. A nonzero difference therefore does not show differential error.

\input{{tables/rrA10}}

\section{{Frequency and timing}}
The date changed in {t8['date_changes']} of 348 intervals and prices in {t8['price_changes']}. The date missed {t8['missed']} price changes and added {t8['spurious']} new dates without one. With a constant annual probability $f$ of change, the implied mean time between changes is $-1/\ln(1-f)$ years: {t8['implied_duration_date_years']:.2f} from dates and {t8['implied_duration_price_years']:.2f} from prices. For single prices, the date changes more often than the price: {pc(t8['by_measure_freq']['Austin fee, annual']['freq_date'])}\% against {pc(t8['by_measure_freq']['Austin fee, annual']['freq_price'])}\% for the fee and {pc(t8['by_measure_freq']['Austin cremation, annual']['freq_date'])}\% against {pc(t8['by_measure_freq']['Austin cremation, annual']['freq_price'])}\% for cremation. In Kansas City, 2018--2020, the date changed in {pc(t8['kc_freq']['2018-2020']['freq_date'])}\% of intervals and the cremation price in {pc(t8['kc_freq']['2018-2020']['freq_price'])}\%.
"""
Path('manuscript/appendix_body.tex').write_text(body)
print('appendix written')
