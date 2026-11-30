#!/usr/bin/env python3
"""Revised version (part 2): ownership as a differential-error covariate; what the
'spurious' new dates contain; J with one comparable price; refined classification of
same-date cremation changes; list-age simulation with a misclassified date.
Run from letter/ after rr_analysis.py. Writes rr_output/rr_results2.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

OUT = Path('rr_output')
src = open('el_analysis.py').read(); ns = {}
exec(src[:src.index("res = {}")], ns)
z1, m, d, wild_p = ns['z1'], ns['m'], ns['d'], None
src_fit = src[src.index('def fit('):src.index("FE = ' + C(phone7)")]
exec(src_fit, ns); fit, wild_p = ns['fit'], ns['wild_p']
HEAD = ['direct_cremation', 'immediate_burial', 'ndf']
B, SEED = 4999, 20260928
res = {}

def metrics(D, R):
    D = np.asarray(D, float); R = np.asarray(R, float)
    tp = ((D == 1) & (R == 1)).sum(); fn = ((D == 0) & (R == 1)).sum(); fp = ((D == 1) & (R == 0)).sum(); tn = ((D == 0) & (R == 0)).sum()
    se = tp / (tp + fn) if tp + fn else np.nan; sp = tn / (tn + fp) if tn + fp else np.nan
    return dict(n=int(tp + fn + fp + tn), sens=se, spec=sp, J=se + sp - 1, freq_D=(tp + fp) / (tp + fn + fp + tn), freq_R=(tp + fn) / (tp + fn + fp + tn),
                rate_new=tp / (tp + fp) if tp + fp else np.nan, rate_same=fn / (fn + tn) if fn + tn else np.nan, same_n=int(fn + tn), same_chg=int(fn),
                new_n=int(tp + fp), new_chg=int(tp))
def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

own = d.set_index(['phone7', 'survey_year']).ultimate_owner
mm = m.copy()
mm['owner'] = [own.get((p, y)) for p, y in zip(mm.phone7, mm.survey_year)]
mm['multi'] = mm.owner.notna().astype(float)
mm['sci'] = mm.owner.eq('SCI').astype(float)
mm['regional'] = (mm.owner.notna() & mm.owner.ne('SCI')).astype(float)

# ---------------------------------------------------------------- ownership as covariate
YR = ' + C(survey_year)'
own_res = {}
for x in ['multi', 'sci', 'regional']:
    for y in ['D', 'R']:
        f = fit(f'{y} ~ {x}' + YR, mm, x)
        f['wild_p'] = wild_p(f'{y} ~ 1' + YR, f'{y} ~ {x}' + YR, mm.copy(), x, B=B)
        own_res[f'{y} on {x}'] = f
J = metrics(mm.D, mm.R)['J']
# block bootstrap for gamma_D - J*gamma_R (multi), year effects
def coef(y, x, q):
    X = np.column_stack([q[x].values, pd.get_dummies(q.survey_year).values.astype(float)])
    return np.linalg.lstsq(X, q[y].values, rcond=None)[0][0]
rng = np.random.default_rng(SEED)
groups = {u: g.index.values for u, g in mm.reset_index(drop=True).groupby('phone7')}
M0 = mm.reset_index(drop=True); ids = list(groups); draws = []
for _ in range(B):
    pick = rng.choice(len(ids), len(ids)); q = M0.loc[np.concatenate([groups[ids[k]] for k in pick])]
    mt = metrics(q.D, q.R)
    gD, gR = coef('D', 'multi', q), coef('R', 'multi', q)
    draws.append((gD, gR, gD - mt['J'] * gR, mt['J']))
dr = np.array(draws)
gD, gR = own_res['D on multi']['coef'], own_res['R on multi']['coef']
own_res['multi_decomposition'] = dict(gamma_D=gD, gamma_R=gR, J=J, J_times_gamma_R=J * gR, gamma_D_minus_J_gamma_R=gD - J * gR,
                                      ci_gamma_D_minus_J_gamma_R=ci(dr[:, 2]), share_draws_le_0=float((dr[:, 2] <= 0).mean()),
                                      ci_gamma_D=ci(dr[:, 0]), ci_gamma_R=ci(dr[:, 1]))
for g, lab in [(0, 'independent'), (1, 'multi-location')]:
    q = mm[mm.multi == g]; own_res[f'metrics_{lab}'] = metrics(q.D, q.R) | dict(establishments=int(q.phone7.nunique()))
q = mm[mm.sci == 1]; own_res['metrics_SCI'] = metrics(q.D, q.R) | dict(establishments=int(q.phone7.nunique()))
q = mm[mm.regional == 1]; own_res['metrics_regional'] = metrics(q.D, q.R) | dict(establishments=int(q.phone7.nunique()))
# with establishment fixed effects ownership is (nearly) time-invariant, so only year effects are informative
res['ownership'] = own_res

# ---------------------------------------------------------------- what do 'spurious' new dates contain?
sp = mm[(mm.D == 1) & (mm.R == 0)].copy()
nx = d.set_index(['phone7', 'survey_year'])
def lag(p, y, c):
    k = (p, y - 1); return nx.loc[k, c] if k in nx.index else np.nan
other = {}
for c in ['embalming', 'funeral_no_casket']:
    sp['L_' + c] = [lag(p, y, c) for p, y in zip(sp.phone7, sp.survey_year)]
    ok = sp[c].notna() & sp['L_' + c].notna()
    other[c] = dict(comparable=int(ok.sum()), changed=int(((sp[c] - sp['L_' + c]).abs() > 5)[ok].sum()))
sp['any_other'] = False
for c in ['embalming', 'funeral_no_casket']:
    sp['any_other'] |= ((sp[c] - sp['L_' + c]).abs() > 5).fillna(False)
sp['owner'] = sp.owner.fillna('independent')
res['spurious_new_dates'] = dict(n=len(sp), other_lines=other, any_other_changed=int(sp.any_other.sum()),
                                 by_owner=sp.owner.value_counts().to_dict(),
                                 note='embalming and the service composite are unaudited; descriptive only')
# compare: same-date, no-headline-change intervals
st = mm[(mm.D == 0) & (mm.R == 0)].copy()
oth = {}
for c in ['embalming', 'funeral_no_casket']:
    st['L_' + c] = [lag(p, y, c) for p, y in zip(st.phone7, st.survey_year)]
    ok = st[c].notna() & st['L_' + c].notna()
    oth[c] = dict(comparable=int(ok.sum()), changed=int(((st[c] - st['L_' + c]).abs() > 5)[ok].sum()))
res['stable_same_date_other_lines'] = oth

# ---------------------------------------------------------------- J with at least one comparable price
s1 = z1[z1.D.notna() & z1.n_common.ge(1)].copy()
F = pd.concat([s1['chg_' + c] for c in HEAD], axis=1)
s1['R1'] = F.max(axis=1)
res['at_least_one_comparable'] = metrics(s1.D, s1.R1) | dict(establishments=int(s1.phone7.nunique()))
s1['cremation_only'] = s1.chg_direct_cremation.notna() & s1.chg_immediate_burial.isna() & s1.chg_ndf.isna()
q = s1[s1.n_common.eq(1)]
res['one_comparable_only'] = metrics(q.D, q.R1) | dict(establishments=int(q.phone7.nunique()), cremation_only=int(q.cremation_only.sum()))

# ---------------------------------------------------------------- refined classification, same-date cremation changes
ev = pd.read_csv(OUT / 'T1_dc_same_date_events.csv')
hist = d.sort_values('survey_year').groupby('phone7')
def earlier_level(p, y, v):
    h = d[(d.phone7 == p) & (d.survey_year <= y - 2)].direct_cremation.dropna()
    return bool(((h - v).abs() <= 5).any())
ev['returns_to_earlier_level'] = [earlier_level(r.phone7, r.survey_year, r.direct_cremation) for r in ev.itertuples()]
ev['list_age_years'] = [(pd.Timestamp(f'{y}-02-01') - pd.Timestamp(g)).days / 365.25 for y, g in zip(ev.survey_year, ev.gpl_date)]
def cls(r):
    if r.reverses == 1 or r.returns_to_earlier_level: return 'returns to an earlier level'
    if isinstance(r.survey_note, str) and r.survey_note: return 'survey note on crematory fee'
    if r.twin_same_change: return 'same change at a sister location'
    if r.list_age_years >= 3: return 'persistent change under a list at least 3 years old'
    return 'persistent change, recent list'
ev['class2'] = ev.apply(cls, axis=1)
ev.to_csv(OUT / 'T1_dc_same_date_events_classified.csv', index=False)
res['dc_classes'] = dict(all=ev.class2.value_counts().to_dict(), main=ev[ev.in_main].class2.value_counts().to_dict(),
                         increases_main=int((ev[ev.in_main].dDC > 0).sum()),
                         median_list_age=float(ev.list_age_years.median()))
# list age of same-date intervals with vs without repricing (descriptive)
mm['age_end'] = [(pd.Timestamp(f'{y}-02-01') - pd.Timestamp(g)).days / 365.25 for y, g in zip(mm.survey_year, mm.gpl_date)]
sd = mm[mm.D == 0]
res['same_date_age'] = dict(repriced_median_age=float(sd[sd.R == 1].age_end.median()), stable_median_age=float(sd[sd.R == 0].age_end.median()),
                            repriced_share_age_ge3=float((sd[sd.R == 1].age_end >= 3).mean()), stable_share_age_ge3=float((sd[sd.R == 0].age_end >= 3).mean()))

# ---------------------------------------------------------------- list-age simulation with a misclassified date
def ols_coef(y, A, unit, yr, fe=True):
    cols = [A]
    if fe: cols.append(pd.get_dummies(unit).values.astype(float)); cols.append(pd.get_dummies(yr).values.astype(float)[:, 1:])
    else: cols.append(pd.get_dummies(yr).values.astype(float))
    X = np.column_stack(cols); return np.linalg.lstsq(X, y, rcond=None)[0][0]
def simulate(a, b, sens, spec, reps=500, N=53, T=7, seed=2):
    """True repricing R: constant per-provider hazard p_i ~ Beta(a,b) (no duration dependence).
    Date D: misclassified copy of R with fixed sens/spec (nondifferential). List age built from D."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(reps):
        U, Tt, Dv, Rv, Av = [], [], [], [], []
        for i in range(N):
            p = rng.beta(a, b); age = rng.uniform(0, 3)
            for t in range(1, T + 1):
                R = float(rng.random() < p)
                D = float(rng.random() < (sens if R else 1 - spec))
                U.append(i); Tt.append(t); Dv.append(D); Rv.append(R); Av.append(age)
                age = rng.uniform(0, 1) if D == 1 else age + 1
        U, Tt, Dv, Rv, Av = map(np.array, (U, Tt, Dv, Rv, Av))
        Js = metrics(Dv, Rv)['J']
        gD, gR = ols_coef(Dv, Av, U, Tt), ols_coef(Rv, Av, U, Tt)
        gDy, gRy = ols_coef(Dv, Av, U, Tt, fe=False), ols_coef(Rv, Av, U, Tt, fe=False)
        out.append((gD, gR, gD - Js * gR, gDy, gRy, gDy - Js * gRy))
    o = np.array(out)
    keys = ['gD_FE', 'gR_FE', 'gD_minus_JgR_FE', 'gD_year', 'gR_year', 'gD_minus_JgR_year']
    return {k: dict(mean=float(o[:, j].mean()), sd=float(o[:, j].std()), p2_5=float(np.percentile(o[:, j], 2.5)), p97_5=float(np.percentile(o[:, j], 97.5)))
            for j, k in enumerate(keys)}
# hazard mean chosen so that P(R)=0.68 as in Austin; Austin sens/spec 0.831/0.739
res['sim_misclassified_date'] = {
    'Beta(2.72,1.28), sens .831, spec .739': simulate(2.72, 1.28, 0.831, 0.739),
    'Beta(1.36,0.64), sens .831, spec .739': simulate(1.36, 0.64, 0.831, 0.739),
    'Beta(2.72,1.28), perfect date': simulate(2.72, 1.28, 1.0, 1.0)}
res['austin_list_age'] = dict(gD_FE=0.08826, gR_FE=0.04460, gD_minus_JgR_FE=0.06284, gD_year=-0.076, gR_year=-0.008)

# fee unchanged but new date: did another headline price change?
q = z1[z1.D.eq(1) & z1.chg_ndf.eq(0)]
oth = pd.concat([q.chg_direct_cremation, q.chg_immediate_burial], axis=1)
obs = oth.notna().any(axis=1)
res['fee_stable_new_date_other_changed'] = float(oth.max(axis=1)[obs].mean())
res['fee_stable_new_date_n'] = int(len(q)); res['fee_stable_new_date_other_observed'] = int(obs.sum())
json.dump(res, open(OUT / 'rr_results2.json', 'w'), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
print(json.dumps({k: res[k] for k in ['ownership', 'spurious_new_dates', 'stable_same_date_other_lines', 'at_least_one_comparable', 'one_comparable_only', 'dc_classes', 'same_date_age']}, indent=1, default=float)[:6000])
print(json.dumps(res['sim_misclassified_date'], indent=1)[:3000])
