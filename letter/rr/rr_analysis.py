#!/usr/bin/env python3
"""Revised version (November 2026): analyses added in the revision.
Run from letter/ after run_all.sh:  python rr/rr_analysis.py
Inputs: analytic_panel.csv (via el_analysis.py), rr_output/cpl_dates.csv (parse_cpl_dates.py),
        kansas_city/kc_market_specific_associations.csv.
Writes rr_output/rr_results.json and CSV tables. Seed 20260928; 4,999 block-bootstrap draws."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import beta as Beta

OUT = Path('rr_output'); OUT.mkdir(exist_ok=True)
src = open('el_analysis.py').read(); ns = {}
exec(src[:src.index("res = {}")], ns)
z1, m, d, build = ns['z1'], ns['m'], ns['d'], ns['build']
HEAD = ['direct_cremation', 'immediate_burial', 'ndf']
LAB = {'direct_cremation': 'Direct cremation', 'immediate_burial': 'Burial incl. casket', 'ndf': 'Basic-services fee'}
B = 4999; SEED = 20260928
res = {}

def cells(D, R):
    D = np.asarray(D, float); R = np.asarray(R, float)
    return (int(((D == 1) & (R == 1)).sum()), int(((D == 0) & (R == 1)).sum()),
            int(((D == 1) & (R == 0)).sum()), int(((D == 0) & (R == 0)).sum()))

def metrics(D, R):
    tp, fn, fp, tn = cells(D, R)
    se = tp / (tp + fn) if tp + fn else np.nan; sp = tn / (tn + fp) if tn + fp else np.nan
    return dict(n=tp + fn + fp + tn, new_n=tp + fp, new_chg=tp, same_n=fn + tn, same_chg=fn,
                rate_new=tp / (tp + fp) if tp + fp else np.nan, rate_same=fn / (fn + tn) if fn + tn else np.nan,
                gap=(tp / (tp + fp) - fn / (fn + tn)) if (tp + fp) and (fn + tn) else np.nan,
                sens=se, spec=sp, J=se + sp - 1, miss_rate=fn / (tp + fn) if tp + fn else np.nan,
                freq_D=(tp + fp) / (tp + fn + fp + tn), freq_R=(tp + fn) / (tp + fn + fp + tn))

def block_boot(df, stat, groups='phone7', B=B, seed=SEED):
    """Resample establishments with replacement; stat(df) -> dict of floats."""
    rng = np.random.default_rng(seed)
    idx = {u: g.index.values for u, g in df.groupby(groups)}
    ids = list(idx); draws = []
    for _ in range(B):
        pick = rng.choice(len(ids), len(ids))
        s = df.loc[np.concatenate([idx[ids[k]] for k in pick])]
        draws.append(stat(s))
    return pd.DataFrame(draws)

def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

# ======================================================================================
# T1. The date by price measure (each measure on its own sample of annual links)
# ======================================================================================
samples = {'Any of three (main sample)': (m, 'R')}
for c in HEAD:
    s = z1[z1.D.notna() & z1['chg_' + c].notna()].copy(); s['Rc'] = s['chg_' + c]
    samples[LAB[c]] = (s, 'Rc')
s = z1[z1.D.notna() & z1.chg_direct_cremation.notna() & z1.chg_ndf.notna()].copy(); s['Rc'] = s.R_noburial
samples['Cremation or fee (both comparable)'] = (s, 'Rc')
T1 = []
for lab, (s, r) in samples.items():
    met = metrics(s.D, s[r])
    bb = block_boot(s.reset_index(drop=True), lambda q: metrics(q.D, q[r]))
    met.update(label=lab, establishments=int(s.phone7.nunique()),
               J_ci=ci(bb.J), sens_ci=ci(bb.sens), spec_ci=ci(bb.spec), rate_same_ci=ci(bb.rate_same),
               rate_new_ci=ci(bb.rate_new), miss_rate_ci=ci(bb.miss_rate), gap_ci=ci(bb.gap))
    T1.append(met)
res['T1_by_measure'] = T1
pd.DataFrame(T1).to_csv(OUT / 'T1_by_measure.csv', index=False)

# T1b. Casket Price List dates (2013-2020 surveys print a GPL and a CPL date).
cpl = pd.read_csv(OUT / 'cpl_dates.csv', parse_dates=['gpl_date', 'cpl_date'])
res['T1_cpl_parse_status'] = {str(k): v for k, v in cpl.cpl_status.value_counts().to_dict().items()}
cc = cpl.set_index(['phone7', 'survey_year'])
def cpl_at(p, y):
    return cc.loc[(p, y), 'cpl_date'] if (p, y) in cc.index else pd.NaT
bur = z1[z1.D.notna() & z1.chg_immediate_burial.notna() & z1.survey_year.between(2014, 2020)].copy()
bur['cpl_t'] = [cpl_at(p, y) for p, y in zip(bur.phone7, bur.survey_year)]
bur['cpl_l'] = [cpl_at(p, y - 1) for p, y in zip(bur.phone7, bur.survey_year)]
bur = bur[bur.cpl_t.notna() & bur.cpl_l.notna()].copy()
bur['Dcpl'] = (bur.cpl_t != bur.cpl_l).astype(float)
bur['Dany'] = ((bur.D == 1) | (bur.Dcpl == 1)).astype(float)
nx = d.set_index(['phone7', 'survey_year'])
def nextval(p, y, c):
    k = (p, y + 1)
    return nx.loc[k, c] if k in nx.index else np.nan
bur['next_burial'] = [nextval(p, y, 'immediate_burial') for p, y in zip(bur.phone7, bur.survey_year)]
bur['dB'] = bur.immediate_burial - bur.L_immediate_burial
bur['reverses'] = np.where(bur.next_burial.notna(), (bur.next_burial - bur.L_immediate_burial).abs().le(5), np.nan)
sdb = bur[(bur.D == 0) & (bur.chg_immediate_burial == 1)]
res['T1_burial_cpl'] = dict(
    links_2014_2020_with_both_cpl_dates=len(bur),
    GPL_date_vs_burial=metrics(bur.D, bur.chg_immediate_burial),
    either_list_date_vs_burial=metrics(bur.Dany, bur.chg_immediate_burial),
    same_gpl_date_burial_changes=len(sdb),
    of_which_cpl_redated=int(sdb.Dcpl.sum()),
    of_which_neither_list_redated=int((sdb.Dcpl == 0).sum()),
    of_which_reverse_next_year=int(np.nansum(sdb.reverses)), next_year_observed=int(sdb.reverses.notna().sum()),
    median_abs_change=float(sdb.dB.abs().median()),
    cpl_redated_given_gpl_same_and_burial_unchanged=float(bur[(bur.D == 0) & (bur.chg_immediate_burial == 0)].Dcpl.mean()),
    cpl_redated_given_gpl_same_and_burial_changed=float(sdb.Dcpl.mean()) if len(sdb) else np.nan)
sdb[['phone7', 'survey_year', 'canonical_name', 'gpl_date', 'L_gpl_date', 'cpl_l', 'cpl_t', 'L_immediate_burial',
     'immediate_burial', 'next_burial', 'Dcpl', 'reverses']].to_csv(OUT / 'T1_burial_same_date_cpl.csv', index=False)
# all same-GPL-date burial changes (all years) and their reversal pattern
allb = z1[z1.D.eq(0) & z1.chg_immediate_burial.eq(1)].copy()
allb['next_burial'] = [nextval(p, y, 'immediate_burial') for p, y in zip(allb.phone7, allb.survey_year)]
allb['reverses'] = np.where(allb.next_burial.notna(), (allb.next_burial - allb.L_immediate_burial).abs().le(5), np.nan)
allb['prev2'] = [nx.loc[(p, y - 2), 'immediate_burial'] if (p, y - 2) in nx.index else np.nan for p, y in zip(allb.phone7, allb.survey_year)]
allb['returns_to_t2'] = np.where(allb.prev2.notna(), (allb.immediate_burial - allb.prev2).abs().le(5), np.nan)
allb['oscillation'] = (allb.reverses == 1) | (allb.returns_to_t2 == 1)
res['T1_burial_same_date_all_years'] = dict(n=len(allb), decreases=int((allb.immediate_burial < allb.L_immediate_burial).sum()),
    reverse_next_year=int(np.nansum(allb.reverses)), next_observed=int(allb.reverses.notna().sum()),
    returns_to_two_years_earlier=int(np.nansum(allb.returns_to_t2)), part_of_up_down_oscillation=int(allb.oscillation.sum()),
    establishments=int(allb.phone7.nunique()),
    median_abs_change=float((allb.immediate_burial - allb.L_immediate_burial).abs().median()))
allb[['phone7', 'survey_year', 'canonical_name', 'gpl_date', 'prev2', 'L_immediate_burial', 'immediate_burial',
      'next_burial', 'reverses', 'returns_to_t2']].to_csv(OUT / 'T1_burial_same_date_all.csv', index=False)

# T1c. Same-date direct-cremation changes: pattern classification
dc = z1[z1.D.eq(0) & z1.chg_direct_cremation.eq(1)].copy()
dc['dDC'] = dc.direct_cremation - dc.L_direct_cremation
dc['next_dc'] = [nextval(p, y, 'direct_cremation') for p, y in zip(dc.phone7, dc.survey_year)]
dc['reverses'] = np.where(dc.next_dc.notna(), (dc.next_dc - dc.L_direct_cremation).abs().le(5), np.nan)
dc['prev2'] = [nx.loc[(p, y - 2), 'direct_cremation'] if (p, y - 2) in nx.index else np.nan for p, y in zip(dc.phone7, dc.survey_year)]
dc['returns_to_t2'] = np.where(dc.prev2.notna(), (dc.direct_cremation - dc.prev2).abs().le(5), np.nan)
own = d.set_index(['phone7', 'survey_year']).ultimate_owner
dc['owner'] = [own.get((p, y)) for p, y in zip(dc.phone7, dc.survey_year)]
# same dollar change at a co-owned or same-brand establishment in the same year (common component)
brand = d.dropna(subset=['brand_group']).groupby('phone7').brand_group.first()
dc['brand'] = dc.phone7.map(brand)
grp = dc.assign(key=dc.brand.fillna(dc.owner)).dropna(subset=['key'])
twin = set()
for (k, y), g in grp.groupby(['key', 'survey_year']):
    for v, h in g.groupby('dDC'):
        if len(h) >= 2: twin |= set(h.index)
dc['twin_same_change'] = dc.index.isin(twin)
dc['in_main'] = dc.index.isin(m.index)
NOTE = {(3982343, 2017): 'FCACTX note: GPL excludes crematory fee; director said by phone it is included',
        (3656000, 2016): 'FCACTX note: staff could not provide the crematory fee'}
dc['survey_note'] = [NOTE.get((p, y), '') for p, y in zip(dc.phone7, dc.survey_year)]
def dclass(r):
    if r.reverses == 1 or r.returns_to_t2 == 1: return 'reverses (up-down)'
    if r.survey_note: return 'survey note on crematory fee'
    if r.twin_same_change: return 'same change at sister location'
    return 'persistent, unexplained'
dc['pattern'] = dc.apply(dclass, axis=1)
dc.to_csv(OUT / 'T1_dc_same_date_events.csv', index=False,
          columns=['phone7', 'survey_year', 'canonical_name', 'owner', 'brand', 'gpl_date', 'prev2', 'L_direct_cremation',
                   'direct_cremation', 'next_dc', 'dDC', 'reverses', 'returns_to_t2', 'twin_same_change', 'survey_note', 'pattern', 'in_main'])
res['T1_dc_same_date'] = dict(all_links=dict(n=len(dc), increases=int((dc.dDC > 0).sum()), patterns=dc.pattern.value_counts().to_dict()),
                              main_sample=dict(n=int(dc.in_main.sum()), patterns=dc[dc.in_main].pattern.value_counts().to_dict()),
                              median_abs_change=float(dc.dDC.abs().median()))

# T1d. Line-level miss rates: share of a line's changes that come with an unchanged date
res['T1_miss_rates'] = {r['label']: dict(missed=r['same_chg'], changes=r['same_chg'] + r['new_chg'], miss_rate=r['miss_rate'],
                                         ci=r['miss_rate_ci']) for r in T1}

# ======================================================================================
# T12. Why J rose after 2020: survey construction by period
# ======================================================================================
per = {}
for lab, q in [('2014-2019', m.survey_year.le(2019)), ('2020-2024', m.survey_year.ge(2020)),
               ('2014-2020 (CPL era: both surveys used GPL and CPL)', m.survey_year.le(2020)),
               ('2021 (CPL then GPL only)', m.survey_year.eq(2021)),
               ('2022-2024 (both surveys from GPL only)', m.survey_year.ge(2022))]:
    per[lab] = metrics(m[q].D, m[q].R)
res['T12_periods'] = per
for c in HEAD:
    s = z1[z1.D.notna() & z1['chg_' + c].notna()]
    res.setdefault('T12_by_measure_period', {})[LAB[c]] = {
        lab: metrics(s[q].D, s[q]['chg_' + c]) for lab, q in [('2014-2020', s.survey_year.le(2020)), ('2022-2024', s.survey_year.ge(2022))]}
def jdiff(q):
    a = metrics(q[q.survey_year.le(2019)].D, q[q.survey_year.le(2019)].R)['J']
    b = metrics(q[q.survey_year.ge(2020)].D, q[q.survey_year.ge(2020)].R)['J']
    c_ = metrics(q[q.survey_year.le(2020)].D, q[q.survey_year.le(2020)].R)['J']
    e = metrics(q[q.survey_year.ge(2022)].D, q[q.survey_year.ge(2022)].R)['J']
    return dict(d1920=b - a, d2022=e - c_)
bb = block_boot(m.reset_index(drop=True), jdiff)
res['T12_J_difference_tests'] = dict(
    split_2019_2020=dict(diff=per['2020-2024']['J'] - per['2014-2019']['J'], ci=ci(bb.d1920), p_two_sided=float(2 * min((bb.d1920 <= 0).mean(), (bb.d1920 >= 0).mean()))),
    cpl_era_vs_gpl_only=dict(diff=per['2022-2024 (both surveys from GPL only)']['J'] - per['2014-2020 (CPL era: both surveys used GPL and CPL)']['J'],
                             ci=ci(bb.d2022), p_two_sided=float(2 * min((bb.d2022 <= 0).mean(), (bb.d2022 >= 0).mean()))))
# Composition: same establishments in both eras
both = set(m[m.survey_year.le(2020)].phone7) & set(m[m.survey_year.ge(2022)].phone7)
mb = m[m.phone7.isin(both)]
res['T12_balanced_establishments'] = dict(n_establishments=len(both),
    early=metrics(mb[mb.survey_year.le(2020)].D, mb[mb.survey_year.le(2020)].R),
    late=metrics(mb[mb.survey_year.ge(2022)].D, mb[mb.survey_year.ge(2022)].R))
# survey wording on which lists were used (read from the survey PDFs' procedure paragraphs)
res['T12_survey_lists_used'] = {'2013-2016': 'date column "GPL / CPL" (two dates)', '2017': 'GPL, CPL and OBC price lists; three dates',
                                '2018-2020': 'GPL and CPL; two dates', '2021-2024': '"calculated by reviewing a General Price List (GPL)"; GPL date only'}

# ======================================================================================
# T6. Who misdates? Establishments with same-date repricing vs the rest
# ======================================================================================
def owner_type(o):
    if pd.isna(o): return 'Independent (no coded owner)'
    if o == 'SCI': return 'SCI (national chain)'
    return 'Regional/family multi-location'
mm = m.copy()
mm['owner'] = [own.get((p, y)) for p, y in zip(mm.phone7, mm.survey_year)]
mm['otype'] = mm.owner.map(owner_type)
mm['brand'] = mm.phone7.map(brand)
ub = mm.groupby('phone7').agg(intervals=('D', 'size'), same_date=('D', lambda s: int((s == 0).sum())),
                              sdr=('R', lambda s: 0), otype=('otype', lambda s: s.mode().iloc[0]),
                              first=('survey_year', 'min'), last=('survey_year', 'max'),
                              dc_level=('direct_cremation', 'median'), fee_level=('ndf', 'median'),
                              new_date_share=('D', 'mean'), reprice_share=('R', 'mean'))
ub['sdr'] = mm[(mm.D == 0) & (mm.R == 1)].groupby('phone7').size().reindex(ub.index).fillna(0).astype(int)
ub['misdater'] = ub.sdr > 0
nyr = d[d.survey_year.le(2024)].groupby('phone7').survey_year.nunique()
ub['years_in_survey'] = nyr.reindex(ub.index)
cmp = ub.groupby('misdater').agg(establishments=('intervals', 'size'), mean_intervals=('intervals', 'mean'),
                                 mean_same_date_intervals=('same_date', 'mean'), share_sci=('otype', lambda s: (s == 'SCI (national chain)').mean()),
                                 share_regional=('otype', lambda s: (s == 'Regional/family multi-location').mean()),
                                 share_independent=('otype', lambda s: (s == 'Independent (no coded owner)').mean()),
                                 median_dc=('dc_level', 'median'), median_fee=('fee_level', 'median'),
                                 mean_new_date_share=('new_date_share', 'mean'), mean_reprice_share=('reprice_share', 'mean'),
                                 mean_years_in_survey=('years_in_survey', 'mean'))
cmp.to_csv(OUT / 'T6_misdaters_vs_rest.csv')
ub.to_csv(OUT / 'T6_establishment_profile.csv')
res['T6_compare'] = json.loads(cmp.to_json(orient='index'))
res['T6_concentration'] = dict(establishments_with_same_date_repricing=int(ub.misdater.sum()),
                               top3_share=float(ub.sdr.sort_values(ascending=False).head(3).sum() / ub.sdr.sum()),
                               top5_share=float(ub.sdr.sort_values(ascending=False).head(5).sum() / ub.sdr.sum()),
                               max_one=int(ub.sdr.max()), with_same_date_intervals=int((ub.same_date > 0).sum()))
# Sens/spec/J by owner type, with bootstrap tests vs independents
grp_res = {}
for g, q in mm.groupby('otype'):
    grp_res[g] = metrics(q.D, q.R); grp_res[g]['establishments'] = int(q.phone7.nunique())
def ownstat(q):
    out = {}
    for g in ['Independent (no coded owner)', 'Regional/family multi-location', 'SCI (national chain)']:
        h = q[q.otype == g]
        out[g] = metrics(h.D, h.R)['J'] if len(h) else np.nan
    out['multi_minus_ind'] = metrics(q[q.otype != 'Independent (no coded owner)'].D, q[q.otype != 'Independent (no coded owner)'].R)['J'] - out['Independent (no coded owner)']
    return out
bb = block_boot(mm.reset_index(drop=True), ownstat)
for g in grp_res: grp_res[g]['J_ci'] = ci(bb[g])
grp_res['multi_location_minus_independent'] = dict(diff=float(metrics(mm[mm.otype != 'Independent (no coded owner)'].D, mm[mm.otype != 'Independent (no coded owner)'].R)['J'] -
                                                             grp_res['Independent (no coded owner)']['J']), ci=ci(bb.multi_minus_ind),
                                                   p_two_sided=float(2 * min((bb.multi_minus_ind <= 0).mean(), (bb.multi_minus_ind >= 0).mean())))
grp_res['all_multi_location'] = metrics(mm[mm.otype != 'Independent (no coded owner)'].D, mm[mm.otype != 'Independent (no coded owner)'].R)
res['T6_by_owner_type'] = grp_res
# Error as a function of covariates: regress the error indicators on owner type, period, price level
mm['miss'] = np.where(mm.R == 1, (mm.D == 0).astype(float), np.nan)     # missed change
mm['false'] = np.where(mm.R == 0, (mm.D == 1).astype(float), np.nan)    # date change with no price change
mm['late'] = (mm.survey_year >= 2020).astype(float)
mm['multi'] = (mm.otype != 'Independent (no coded owner)').astype(float)
mm['log_dc'] = np.log(mm.L_direct_cremation)
reg = {}
for y in ['miss', 'false']:
    q = mm[mm[y].notna() & mm.log_dc.notna()]
    f = smf.ols(f'{y} ~ multi + late + log_dc', q).fit(cov_type='cluster', cov_kwds={'groups': q.phone7})
    reg[y] = dict(n=int(f.nobs), clusters=int(q.phone7.nunique()),
                  coef={k: float(v) for k, v in f.params.items()}, se={k: float(v) for k, v in f.bse.items()},
                  p={k: float(v) for k, v in f.pvalues.items()})
res['T6_error_regressions'] = reg

# ======================================================================================
# T3. Sample flow, missingness, retained vs excluded
# ======================================================================================
d24 = d[d.survey_year.le(2024)].copy()
d24['dated'] = pd.to_datetime(d24.gpl_effective_date, errors='coerce').notna()
links = z1[z1.survey_year.le(2024) & z1.D.notna()]
flow = dict(records_all=len(d), records_2013_2024=len(d24), establishments_2013_2024=int(d24.phone7.nunique()),
            records_with_date=int(d24.dated.sum()), records_without_date=int((~d24.dated).sum()),
            annual_links_both_dated=len(links), establishments_in_links=int(links.phone7.nunique()),
            links_with_2plus_comparable=len(m), establishments_final=int(m.phone7.nunique()),
            links_excluded=len(links) - len(m),
            excluded_by_n_comparable=links[~links.index.isin(m.index)].n_common.value_counts().sort_index().to_dict())
# consecutive records (gap 1) regardless of date
zz = z1[z1.survey_year.le(2024)]
flow['annual_links_any'] = int(zz.L_gpl_date.notna().sum() + zz[zz.L_gpl_date.isna()].merge(
    d24[['phone7', 'survey_year']].assign(survey_year=lambda x: x.survey_year + 1), on=['phone7', 'survey_year']).shape[0])
res['T3_flow'] = flow
miss = {}
for c in HEAD:
    miss[LAB[c]] = dict(record_missing_share=float(d24[c].isna().mean()),
                        record_missing_dated=float(d24[d24.dated][c].isna().mean()),
                        by_year={int(y): float(g[c].isna().mean()) for y, g in d24.groupby('survey_year')})
miss['date'] = dict(record_missing_share=float((~d24.dated).mean()),
                    by_year={int(y): float((~g.dated).mean()) for y, g in d24.groupby('survey_year')})
d24['n_head'] = d24[HEAD].notna().sum(axis=1)
d24['owner_t'] = d24.ultimate_owner.map(owner_type)
miss['dated_by_owner_type'] = d24.groupby('owner_t').dated.mean().to_dict()
miss['n_head_prices_by_dated'] = d24.groupby('dated').n_head.mean().to_dict()
# cremation-only providers: burial and fee missing by construction (survey reports N/A)
crem_only = d24[d24.direct_cremation.notna() & d24.immediate_burial.isna() & d24.ndf.isna()]
miss['cremation_only_records'] = dict(n=len(crem_only), establishments=int(crem_only.phone7.nunique()))
res['T3_missing'] = miss
exc = links[~links.index.isin(m.index)].copy()
exc['otype'] = [owner_type(own.get((p, y))) for p, y in zip(exc.phone7, exc.survey_year)]
inc = mm
res['T3_retained_vs_excluded'] = {
    'retained': dict(n=len(inc), new_date_share=float(inc.D.mean()), mean_year=float(inc.survey_year.mean()),
                     share_independent=float((inc.otype == 'Independent (no coded owner)').mean()),
                     median_dc=float(inc.direct_cremation.median())),
    'excluded': dict(n=len(exc), new_date_share=float(exc.D.mean()), mean_year=float(exc.survey_year.mean()),
                     share_independent=float((exc.otype == 'Independent (no coded owner)').mean()),
                     median_dc=float(exc.direct_cremation.median()),
                     single_price_available={c: int(exc['chg_' + c].notna().sum()) for c in HEAD},
                     dc_only_links=metrics(exc[exc.chg_direct_cremation.notna()].D, exc[exc.chg_direct_cremation.notna()].chg_direct_cremation))}
est_in = set(m.phone7); est_all = set(d24.phone7)
eo = d24.groupby('phone7').agg(years=('survey_year', 'nunique'), dated_share=('dated', 'mean'),
                               n_head=('n_head', 'mean'), otype=('owner_t', lambda s: s.mode().iloc[0]),
                               dc=('direct_cremation', 'median'), last=('survey_year', 'max'), first=('survey_year', 'min'))
eo['in_sample'] = eo.index.isin(est_in)
ex_est = eo[~eo.in_sample]
res['T3_establishments'] = dict(
    included=dict(n=int(eo.in_sample.sum()), mean_years=float(eo[eo.in_sample].years.mean()), dated_share=float(eo[eo.in_sample].dated_share.mean()),
                  mean_head_prices=float(eo[eo.in_sample].n_head.mean()), median_dc=float(eo[eo.in_sample].dc.median()),
                  otype=eo[eo.in_sample].otype.value_counts().to_dict()),
    excluded=dict(n=int((~eo.in_sample).sum()), mean_years=float(ex_est.years.mean()), dated_share=float(ex_est.dated_share.mean()),
                  mean_head_prices=float(ex_est.n_head.mean()), median_dc=float(ex_est.dc.median()),
                  otype=ex_est.otype.value_counts().to_dict(),
                  only_one_year=int((ex_est.years == 1).sum()), never_dated=int((ex_est.dated_share == 0).sum()),
                  cremation_only=int(sum(1 for p in ex_est.index if p in set(crem_only.phone7))),
                  never_burial_or_fee=int((~d24[d24.phone7.isin(ex_est.index)].groupby('phone7')[['immediate_burial', 'ndf']].apply(lambda g: g.notna().any().any())).sum()),
                  in_three_or_fewer_surveys=int((ex_est.years <= 3).sum())))
ex_est.to_csv(OUT / 'T3_excluded_establishments.csv')

# ======================================================================================
# T4. Kansas City: exact CIs for the rates; bootstrap CI for J (intervals i.i.d.; aggregates only)
# ======================================================================================
def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else Beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else Beta.ppf(1 - a / 2, k + 1, n - k)
    return [float(lo), float(hi)]
kc = pd.read_csv(Path(os.environ.get('KC_DIR', '../kansas_city')) / 'kc_market_specific_associations.csv')
kc = kc[kc.scenario.eq('strict_no_known_carry') & kc.threshold.eq('gt5')]
rng = np.random.default_rng(SEED); KC = {}
for r in kc.itertuples():
    tp, fp = r.changed_month_reprices, r.changed_month_n - r.changed_month_reprices
    fn, tn = r.unchanged_month_reprices, r.unchanged_month_n - r.unchanged_month_reprices
    n = tp + fp + fn + tn; p = np.array([tp, fn, fp, tn]) / n
    dr = rng.multinomial(n, p, size=B)
    with np.errstate(divide='ignore', invalid='ignore'):
        Jb = dr[:, 0] / (dr[:, 0] + dr[:, 1]) + dr[:, 3] / (dr[:, 3] + dr[:, 2]) - 1
    KC[f'{r.window} {r.outcome}'] = dict(n=int(n), rate_new=float(tp / (tp + fp)), rate_new_ci=cp(tp, tp + fp),
                                         rate_same=float(fn / (fn + tn)), rate_same_ci=cp(fn, fn + tn),
                                         sens=float(tp / (tp + fn)), sens_ci=cp(tp, tp + fn), spec=float(tn / (tn + fp)), spec_ci=cp(tn, tn + fp),
                                         J=float(tp / (tp + fn) + tn / (tn + fp) - 1), J_ci=ci(Jb))
res['T4_kansas_city'] = KC
# Austin cremation two-year links, same block bootstrap
z2 = build(d, 2)
s2 = z2[z2.D.notna() & z2.chg_direct_cremation.notna()].reset_index(drop=True)
bb = block_boot(s2, lambda q: metrics(q.D, q.chg_direct_cremation))
res['T4_austin_cremation_two_year'] = dict(**metrics(s2.D, s2.chg_direct_cremation), J_ci=ci(bb.J), rate_same_ci=ci(bb.rate_same))

# ======================================================================================
# T8. LPM coefficient vs J; the date as a regressor; frequency and duration
# ======================================================================================
met = metrics(m.D, m.R)
lpm_raw = met['rate_new'] - met['rate_same']           # slope of R on D = P(R|D=1) - P(R|D=0)
phi = np.corrcoef(m.D, m.R)[0, 1]
fD, fR = met['freq_D'], met['freq_R']
res['T8'] = dict(J=met['J'], lpm_R_on_D_raw=lpm_raw, product=met['J'] * lpm_raw, phi_squared=float(phi ** 2),
                 note_regressor=('If the date replaces true repricing as a regressor (Y depends on R; D affects Y only through R), '
                                 'the OLS slope on D is beta x [P(R=1|D=1) - P(R=1|D=0)] = beta x lpm_R_on_D_raw.'),
                 attenuation_as_regressor=lpm_raw,
                 freq_date=fD, freq_price=fR, date_changes=met['new_n'], price_changes=met['new_chg'] + met['same_chg'],
                 missed=met['same_chg'], spurious=met['new_n'] - met['new_chg'],
                 implied_duration_date_years=float(-1 / np.log(1 - fD)), implied_duration_price_years=float(-1 / np.log(1 - fR)),
                 mean_spell_simple_date=float(1 / fD), mean_spell_simple_price=float(1 / fR),
                 intervals_timed_wrong=int(met['same_chg'] + met['new_n'] - met['new_chg']),
                 share_timed_wrong=float((met['same_chg'] + met['new_n'] - met['new_chg']) / met['n']))
two = z2[z2.D.notna() & z2.R.notna() & z2.n_common.ge(2)]
mt = metrics(two.D, two.R)
res['T8']['two_year_links'] = dict(freq_date=mt['freq_D'], freq_price=mt['freq_R'])
for k, r in KC.items():
    pass
res['T8']['kc_freq'] = {f'{r.window}': dict(freq_date=float(r.changed_month_n / r.n),
                                             freq_price=float((r.changed_month_reprices + r.unchanged_month_reprices) / r.n))
                        for r in kc[kc.outcome.eq('direct_cremation')].itertuples()}
for lab, s in [('Austin cremation, annual', samples['Direct cremation']), ('Austin fee, annual', samples['Basic-services fee'])]:
    q, r = s; mt = metrics(q.D, q[r]); res['T8'].setdefault('by_measure_freq', {})[lab] = dict(freq_date=mt['freq_D'], freq_price=mt['freq_R'])

# ======================================================================================
# T7. Threshold: distribution of absolute changes and robustness
# ======================================================================================
chg = []
for c in HEAD:
    s = z1[z1.D.notna() & z1[c].notna() & z1['L_' + c].notna() & z1.index.isin(m.index)]
    dlt = (s[c] - s['L_' + c]).abs()
    chg.append(pd.DataFrame(dict(c=c, abs=dlt, pct=dlt / s['L_' + c], D=s.D)))
chg = pd.concat(chg)
nz = chg[chg['abs'] > 0]
res['T7_change_distribution'] = dict(nonzero_changes=len(nz), at_most_5=int((nz['abs'] <= 5).sum()), between_5_and_25=int(((nz['abs'] > 5) & (nz['abs'] <= 25)).sum()),
                                     at_most_5_values=sorted(nz[nz['abs'] <= 5]['abs'].round(2).tolist()),
                                     share_round_to_5=float((nz['abs'] % 5 == 0).mean()), median_abs=float(nz['abs'].median()),
                                     median_pct=float(nz.pct.median()))
def R_at(z, kind, t):
    flags = []
    for c in HEAD:
        ok = z[c].notna() & z['L_' + c].notna()
        dlt = (z[c] - z['L_' + c]).abs()
        f = (dlt > t) if kind == 'abs' else (dlt / z['L_' + c] > t)
        flags.append(f.astype(float).where(ok))
    F = pd.concat(flags, axis=1)
    return F.max(axis=1).where(F.notna().sum(axis=1).ge(2))
thr = {}
for lab, kind, t in [('any change (> $0)', 'abs', 0), ('> $5 (main)', 'abs', 5), ('> $25', 'abs', 25), ('> $50', 'abs', 50),
                     ('> 1%', 'pct', 0.01), ('> 2.5%', 'pct', 0.025), ('> 5%', 'pct', 0.05)]:
    Rt = R_at(m, kind, t); thr[lab] = metrics(m.D, Rt)
res['T7_thresholds'] = thr
pd.DataFrame(thr).T.to_csv(OUT / 'T7_thresholds.csv')

json.dump(res, open(OUT / 'rr_results.json', 'w'), indent=1, default=lambda x: None if (isinstance(x, float) and np.isnan(x)) else (str(x) if not isinstance(x, (int, float)) else float(x)))
print('wrote', OUT / 'rr_results.json')
