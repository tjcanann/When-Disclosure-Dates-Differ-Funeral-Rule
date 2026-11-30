#!/usr/bin/env python3
"""Check every number in the revised manuscript text against the analysis outputs (run from letter/).
Each check: a phrase that must appear in the PDF text, built from the computed value."""
import json, re, subprocess, sys
import pandas as pd
pdf = sys.argv[1] if len(sys.argv) > 1 else 'manuscript/manuscript.pdf'
t = subprocess.run(['pdftotext', pdf, '-'], capture_output=True, text=True).stdout
t = '\n'.join(l for l in t.replace('\x0c', '\n').splitlines() if not re.fullmatch(r'\s*\d+\s*', l))
t = re.sub(r'\s+', ' ', t.replace('\x0c', ' ')).replace('−', '-').replace('–', '-').replace('’', "'")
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
checks = [
 ('abstract n', f"giving {main['n']} intervals"),
 ('rate new %', f"{p0(main['rate_new'])} of intervals with a new date"),
 ('rate same %', f"in {p0(main['rate_same'])} of intervals with an unchanged date"),
 ('fee 98 of 100', f"Of {fee['new_chg']+fee['same_chg']} changes in the basic-services fee, {fee['new_chg']} came with a new date"),
 ('miss range', f"misses {round(100*bu['miss_rate'])}-{round(100*dc['miss_rate'])}% of changes"),
 ('J pct abstract', f"to {round(100*main['J'])}% of their true size"),
 ('own 16 points', f"repricing {round(100*own['D on multi']['coef'])} points more often"),
 ('records', f"{flow['records_2013_2024']} records for {flow['establishments_2013_2024']} establishments"),
 ('threshold 3 of 455', f"only {r['T7_change_distribution']['at_most_5']} of {r['T7_change_distribution']['nonzero_changes']} nonzero changes"),
 ('5% example', "a 5% threshold would ignore a $100 increase on a $2,500 price" if 100/2500 < 0.05 else 'FAIL'),
 ('main sample', f"{main['n']} intervals from {main['establishments']} establishments"),
 ('no date', f"{flow['records_without_date']} have no date"),
 ('missing burial/fee', f"({round(100*miss['Burial incl. casket']['record_missing_share'])}% and {round(100*miss['Basic-services fee']['record_missing_share'])}% of records) than cremation ({round(100*miss['Direct cremation']['record_missing_share'])}%)"),
 ('excluded est', f"The {r['T3_establishments']['excluded']['n']} excluded establishments"),
 ('crem only', f"and {r['T3_establishments']['excluded']['never_burial_or_fee']} offer only cremation"),
 ('median 150', f"with a median of ${mag.loc['median_abs_dollar_change_same_date_component', 'estimate']:.0f}"),
 ('KC carried (FCA-GKC 2020 publication; not recomputed)', "carried forward 25 of 113 entries from 2018"),
 ('rates main', f"{main['new_chg']} of {main['new_n']} intervals with a new date ({p1(main['rate_new'])}) and in {main['same_chg']} of {main['same_n']} with an unchanged date ({p1(main['rate_same'])}"),
 ('sens', f"is {main['sens']:.3f}"), ('spec', f"is {main['spec']:.3f}"), ('J', f"J = {main['J']:.3f}"),
 ('miss counts', f"Only {fee['same_chg']} of {fee['same_chg']+fee['new_chg']} fee changes came with an unchanged date, against {bu['same_chg']} of {bu['same_chg']+bu['new_chg']} burial changes and {dc['same_chg']} of {dc['same_chg']+dc['new_chg']} cremation changes"),
 ('swings', f"Thirteen of the {r['T1_burial_same_date_all_years']['n']}" if r['T1_burial_same_date_all_years']['part_of_up_down_oscillation'] == 13 else 'FAIL'),
 ('cpl', f"Of the {r['T1_burial_cpl']['same_gpl_date_burial_changes']} in 2014-2020 with a printed casket-list date at both ends, only {r['T1_burial_cpl']['of_which_cpl_redated']} came"),
 ('dc increases', ("Twenty of the " if r2['dc_classes']['increases_main'] == 20 else 'FAIL') + f"{r['T1_dc_same_date']['main_sample']['n']} in the main sample are increases"),
 ('all three', f"leaves {p1(rob.query('sample==\"all_three_prices_observed_at_both_endpoints\" and gpl_date_change==1').rate.iloc[0])} against {p1(rob.query('sample==\"all_three_prices_observed_at_both_endpoints\" and gpl_date_change==0').rate.iloc[0])}"),
 ('reversals', f"leaves {p1(ap['A2_noise']['persistent_keep_unverifiable']['rate_new'])} against {p1(ap['A2_noise']['persistent_keep_unverifiable']['rate_same'])}"),
 ('thresholds J', f"J between {min(thr[k]['J'] for k in ['> $25','> 2.5%','> 5%']):.2f} and {max(thr[k]['J'] for k in ['> $25','> 2.5%','> 5%']):.2f}"),
 ('worst case', f"gap of {round(100*ap['worst_case_gap'])} points"),
 ('one price', f"Adding the {r2['one_comparable_only']['n']} dated intervals with only one price lowers J to {r2['at_least_one_comparable']['J']:.2f}"),
 ('periods', f"in 2020-2024 ({r['T12_periods']['2020-2024']['J']:.2f}) than in 2014-2019 ({r['T12_periods']['2014-2019']['J']:.2f})"),
 ('J pct', f"recovers {round(100*main['J'])}% of a true effect (95% interval {round(100*main['J_ci'][0])}-{round(100*main['J_ci'][1])}%)"),
 ('regressor', f"= {t8['attenuation_as_regressor']:.3f}"),
 ('own coefs', f"reprice {round(100*own['D on multi']['coef'])} points more often than independents; prices show a difference of {100*own['R on multi']['coef']:.1f} points"),
 ('sci seven', 'seven homes issued a new date in every interval' if own['metrics_SCI']['establishments'] == 7 and own['metrics_SCI']['freq_D'] == 1 else 'FAIL'),
 ('16 est', f"The {r['T6_concentration']['establishments_with_same_date_repricing']} establishments with same-date repricing are mostly independents that rarely re-date" if r['T6_compare']['True']['share_independent'] > 0.5 and r['T6_compare']['True']['mean_new_date_share'] < r['T6_compare']['False']['mean_new_date_share'] else 'FAIL'),
 ('fee spec', f"The fee's specificity is low ({fee['spec']:.3f})"),
 ('fee other 75', f"Cremation or burial changed in {round(100*r2['fee_stable_new_date_other_changed'])}% of the intervals with a new date and an unchanged fee"),
 ('timing 69', f"its timing is wrong in {t8['intervals_timed_wrong']} of {main['n']} intervals"),
 ('kc same n', f"only {int(kcm.loc[kcm.window.eq('2018-2020') & kcm.outcome.eq('direct_cremation'), 'same_n'].iloc[0])} and {int(kcm.loc[kcm.window.eq('2020-2023') & kcm.outcome.eq('direct_cremation'), 'same_n'].iloc[0])} intervals with an unchanged month"),
 ('lpm year', f"({lat.loc['headline: year FE', 'coef']:.2f} with year effects"),
 ('perfect sim', 'is 0.06 to 0.09 when the date is measured perfectly and 0.08 to 0.09 when it misclassifies' if (0.06 <= sb_min < 0.07 and 0.09 <= sb_max < 0.095) else 'FAIL'),
 ('seven intervals', 'a panel of about seven intervals' if 6.5 <= json.load(open('output/panel_T.json'))['intervals_per_unit_mean'] < 7.5 else 'FAIL'),
 ('sim', '0.08 to 0.09 when it misclassifies repricing' if all(0.08 <= v['gD_FE']['mean'] < 0.095 for k, v in r2['sim_misclassified_date'].items() if 'perfect' not in k) else 'FAIL'),
 ('austin age', f"Austin's is {el['gamma_D']:.3f}"),
 ('freq', f"missed {t8['missed']} price changes and added {t8['spurious']} new dates without one"),
 ('freq2', f"the date changed in {t8['date_changes']} intervals against {t8['price_changes']} for prices"),
 ('durations', f"{t8['implied_duration_date_years']:.2f} years from dates and {t8['implied_duration_price_years']:.2f} from prices"),
 ('fee freq', f"The fee changed in {round(100*t8['by_measure_freq']['Austin fee, annual']['freq_price'])}% of intervals, but the date changed in {round(100*t8['by_measure_freq']['Austin fee, annual']['freq_date'])}%"),
 ('kc', f"J for direct cremation is {r['T4_kansas_city']['2018-2020 direct_cremation']['J']:.2f} and {r['T4_kansas_city']['2020-2023 direct_cremation']['J']:.2f}"),
 ('austin 2yr', f"two-year value of {r['T4_austin_cremation_two_year']['J']:.2f}"),
 ('J disc', f"The factor J = {main['J']:.2f}"),
]
fails = 0
for name, phrase in checks:
    ok = phrase != 'FAIL' and phrase.replace('−', '-') in t
    fails += not ok
    print(('ok  ' if ok else 'FAIL'), name, '|', phrase)
print(f"{len(checks) - fails}/{len(checks)} checks pass")
sys.exit(1 if fails else 0)
