#!/usr/bin/env python3
"""Check every number in the published article against the analysis outputs (run from letter/).

Each entry lists the values that one passage of the article prints, computed here from the outputs,
and compares them with the values the article prints (rr/published_numbers.csv). Some entries also
check a statement the article makes in words (for example, that a share is above one half).
Writes rr_output/key_numbers.csv. With --freeze, writes rr/published_numbers.csv instead."""

import csv, json, sys
import pandas as pd
r = json.load(open('rr_output/rr_results.json')); r2 = json.load(open('rr_output/rr_results2.json'))
el = json.load(open('output/el_results.json')); ap = json.load(open('output/appendix.json'))
rob = pd.read_csv('../austin_pipeline/adversarial_output/measurement_robustness.csv')
mag = pd.read_csv('../austin_pipeline/phase3d_output/phase3d_magnitude_summary.csv').set_index('metric')
T1 = {x['label']: x for x in r['T1_by_measure']}
main, dc, bu, fee = T1['Any of three (main sample)'], T1['Direct cremation'], T1['Burial incl. casket'], T1['Basic-services fee']
own = r2['ownership']; thr = r['T7_thresholds']; t8 = r['T8']; flow = r['T3_flow']; miss = r['T3_missing']
p0 = lambda x: f"{100*x:.0f}%"; p1 = lambda x: f"{100*x:.1f}%"
sb = json.load(open('output/sim_boot.json'))
kcm = pd.read_csv('output/kc_signal_metrics.csv')
lat = pd.read_csv('output/list_age_tests.csv').set_index('model')
perf = [sb[k]['unit_year_FE_mean'] for k in ['sim_homogeneous_p_0.65', 'sim_heterogeneous_beta_2.6_1.4', 'sim_more_dispersed_beta_1.3_0.7']] + [r2['sim_misclassified_date']['Beta(2.72,1.28), perfect date']['gD_FE']['mean']]
sb_min, sb_max = min(perf), max(perf)

# (check, values printed in the article, conditions stated in words)
checks = [
 ('abstract n', [f"{main['n']}"], []),
 ('rate new %', [f"{p0(main['rate_new'])}"], []),
 ('rate same %', [f"{p0(main['rate_same'])}"], []),
 ('fee 98 of 100', [f"{fee['new_chg'] + fee['same_chg']}", f"{fee['new_chg']}"], []),
 ('miss range', [f"{round(100 * bu['miss_rate'])}", f"{round(100 * dc['miss_rate'])}"], []),
 ('J pct abstract', [f"{round(100 * main['J'])}"], []),
 ('own 16 points', [f"{round(100 * own['D on multi']['coef'])}"], []),
 ('records', [f"{flow['records_2013_2024']}", f"{flow['establishments_2013_2024']}"], []),
 ('threshold 3 of 455', [f"{r['T7_change_distribution']['at_most_5']}", f"{r['T7_change_distribution']['nonzero_changes']}"], []),
 ('5% example', ['5', '100', '2,500'], [100 / 2500 < 0.05]),
 ('main sample', [f"{main['n']}", f"{main['establishments']}"], []),
 ('no date', [f"{flow['records_without_date']}"], []),
 ('missing burial/fee', [f"{round(100 * miss['Burial incl. casket']['record_missing_share'])}", f"{round(100 * miss['Basic-services fee']['record_missing_share'])}", f"{round(100 * miss['Direct cremation']['record_missing_share'])}"], []),
 ('excluded est', [f"{r['T3_establishments']['excluded']['n']}"], []),
 ('crem only', [f"{r['T3_establishments']['excluded']['never_burial_or_fee']}"], []),
 ('median 150', [f"{mag.loc['median_abs_dollar_change_same_date_component', 'estimate']:.0f}"], []),
 ('KC carried (FCA-GKC 2020 publication; not recomputed)', ['25', '113', '2018'], []),
 ('rates main', [f"{main['new_chg']}", f"{main['new_n']}", f"{p1(main['rate_new'])}", f"{main['same_chg']}", f"{main['same_n']}", f"{p1(main['rate_same'])}"], []),
 ('sens', [f"{main['sens']:.3f}"], []),
 ('spec', [f"{main['spec']:.3f}"], []),
 ('J', [f"{main['J']:.3f}"], []),
 ('miss counts', [f"{fee['same_chg']}", f"{fee['same_chg'] + fee['new_chg']}", f"{bu['same_chg']}", f"{bu['same_chg'] + bu['new_chg']}", f"{dc['same_chg']}", f"{dc['same_chg'] + dc['new_chg']}"], []),
 ('swings', [f"{r['T1_burial_same_date_all_years']['n']}"], [r['T1_burial_same_date_all_years']['part_of_up_down_oscillation'] == 13]),
 ('cpl', [f"{r['T1_burial_cpl']['same_gpl_date_burial_changes']}", f"{r['T1_burial_cpl']['of_which_cpl_redated']}"], []),
 ('dc increases', [f"{r['T1_dc_same_date']['main_sample']['n']}"], [r2['dc_classes']['increases_main'] == 20]),
 ('all three', [f"""{p1(rob.query('sample=="all_three_prices_observed_at_both_endpoints" and gpl_date_change==1').rate.iloc[0])}""", f"""{p1(rob.query('sample=="all_three_prices_observed_at_both_endpoints" and gpl_date_change==0').rate.iloc[0])}"""], []),
 ('reversals', [f"{p1(ap['A2_noise']['persistent_keep_unverifiable']['rate_new'])}", f"{p1(ap['A2_noise']['persistent_keep_unverifiable']['rate_same'])}"], []),
 ('thresholds J', [f"{min((thr[k]['J'] for k in ['> $25', '> 2.5%', '> 5%'])):.2f}", f"{max((thr[k]['J'] for k in ['> $25', '> 2.5%', '> 5%'])):.2f}"], []),
 ('worst case', [f"{round(100 * ap['worst_case_gap'])}"], []),
 ('one price', [f"{r2['one_comparable_only']['n']}", f"{r2['at_least_one_comparable']['J']:.2f}"], []),
 ('periods', [f"{r['T12_periods']['2020-2024']['J']:.2f}", f"{r['T12_periods']['2014-2019']['J']:.2f}"], []),
 ('J pct', [f"{round(100 * main['J'])}", f"{round(100 * main['J_ci'][0])}", f"{round(100 * main['J_ci'][1])}"], []),
 ('regressor', [f"{t8['attenuation_as_regressor']:.3f}"], []),
 ('own coefs', [f"{round(100 * own['D on multi']['coef'])}", f"{100 * own['R on multi']['coef']:.1f}"], []),
 ('sci seven', [], [own['metrics_SCI']['establishments'] == 7 and own['metrics_SCI']['freq_D'] == 1]),
 ('16 est', [f"{r['T6_concentration']['establishments_with_same_date_repricing']}"], [r['T6_compare']['True']['share_independent'] > 0.5 and r['T6_compare']['True']['mean_new_date_share'] < r['T6_compare']['False']['mean_new_date_share']]),
 ('fee spec', [f"{fee['spec']:.3f}"], []),
 ('fee other 75', [f"{round(100 * r2['fee_stable_new_date_other_changed'])}"], []),
 ('timing 69', [f"{t8['intervals_timed_wrong']}", f"{main['n']}"], []),
 ('kc same n', [f"{int(kcm.loc[kcm.window.eq('2018-2020') & kcm.outcome.eq('direct_cremation'), 'same_n'].iloc[0])}", f"{int(kcm.loc[kcm.window.eq('2020-2023') & kcm.outcome.eq('direct_cremation'), 'same_n'].iloc[0])}"], []),
 ('lpm year', [f"{lat.loc['headline: year FE', 'coef']:.2f}"], []),
 ('perfect sim', ['0.06', '0.09', '0.08', '0.09'], [0.06 <= sb_min < 0.07 and 0.09 <= sb_max < 0.095]),
 ('seven intervals', [], [6.5 <= json.load(open('output/panel_T.json'))['intervals_per_unit_mean'] < 7.5]),
 ('sim', ['0.08', '0.09'], [all((0.08 <= v['gD_FE']['mean'] < 0.095 for k, v in r2['sim_misclassified_date'].items() if 'perfect' not in k))]),
 ('austin age', [f"{el['gamma_D']:.3f}"], []),
 ('freq', [f"{t8['missed']}", f"{t8['spurious']}"], []),
 ('freq2', [f"{t8['date_changes']}", f"{t8['price_changes']}"], []),
 ('durations', [f"{t8['implied_duration_date_years']:.2f}", f"{t8['implied_duration_price_years']:.2f}"], []),
 ('fee freq', [f"{round(100 * t8['by_measure_freq']['Austin fee, annual']['freq_price'])}", f"{round(100 * t8['by_measure_freq']['Austin fee, annual']['freq_date'])}"], []),
 ('kc', [f"{r['T4_kansas_city']['2018-2020 direct_cremation']['J']:.2f}", f"{r['T4_kansas_city']['2020-2023 direct_cremation']['J']:.2f}"], []),
 ('austin 2yr', [f"{r['T4_austin_cremation_two_year']['J']:.2f}"], []),
 ('J disc', [f"{main['J']:.2f}"], []),
]

NOTE = {'KC carried (FCA-GKC 2020 publication; not recomputed)': 'taken from the FCA-GKC 2020 survey, not computed here'}
rows = [{'check': n, 'values': '; '.join(v), 'conditions_hold': all(c)} for n, v, c in checks]
if '--freeze' in sys.argv:
    with open('rr/published_numbers.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['check', 'published'])
        for r_ in rows: w.writerow([r_['check'], r_['values']])
    sys.exit(f"froze {len(rows)} entries")
pub = {x['check']: x['published'] for x in csv.DictReader(open('rr/published_numbers.csv'))}
fails = 0
with open('rr_output/key_numbers.csv', 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); w.writerow(['check', 'computed', 'published', 'match', 'note'])
    for r_ in rows:
        ok = r_['conditions_hold'] and pub.get(r_['check']) == r_['values']
        fails += not ok
        w.writerow([r_['check'], r_['values'], pub.get(r_['check'], ''), ok, NOTE.get(r_['check'], '')])
        print(('ok  ' if ok else 'FAIL'), r_['check'], '|', r_['values'], '' if ok else f"| published: {pub.get(r_['check'])}")
print(f"{len(rows) - fails}/{len(rows)} checks pass")
sys.exit(1 if fails else 0)
