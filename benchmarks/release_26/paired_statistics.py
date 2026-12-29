"""Frozen statistics for disjoint confirmation and exploratory pairs."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from kane3d.discovery.hunter.prediction import prediction_metrics
from kane3d.discovery.paired import G_FLOOR

# The primary is listed first. No pooled endpoint is used to rescue a failed group.
GROUPS=(("PbSe",20),("PbSe",10),("PbS",20),("PbS",10))
N=32
DRAWS=10000
SEED=2026122602
FACTORS=(0.,.1,1.,10.)
SIDES=("even","odd")
TOLERANCE=.001
# An additional magnitude criterion. The directional test has no such cutoff.
MAX_FACTOR_SENSITIVITY=.10


def group_name(material,lz):
    return f"{material}_L{lz}"


def plan():
    return dict(primary=group_name(*GROUPS[0]),secondary=[group_name(*g) for g in GROUPS[1:]],
                bootstrap=dict(draws=DRAWS,generator="PCG64",base_seed=SEED,
                               group_rule="base_seed plus zero-based group index",
                               interval="linear percentile 2.5,97.5",unit="whole pair of columns"),
                n_pairs_per_group=N,threshold_G0=G_FLOOR,factors=list(FACTORS),
                primary_measure="median log regularized odd over even suppression",
                transfer="PbS at each length",protocol="no missing member, no replacement, no selective rerun",
                other_measures=["raw Q and C","secant and signed current","screening grid","optical ratio"],
                magnitude_max_relative_change=MAX_FACTOR_SENSITIVITY,
                magnitude_requires_above_floor="all quantum values in both parities",
                direction_requires="complete, zero excluded with matching sign for every floor and control checks",
                predictive_primary="archived law on 128 individual odd columns",
                predictive_secondary="four geometric group means, per group, even controls and screen",
                prediction_test=dict(min_log_r2=.5,max_median_relative_error=.5,
                                     undefined_r2="null, fail",reference="training geometric mean by parity"))


def get_prediction(row):
    """Independent algebra of the archived, dimensionless A2 expression."""
    d=row["stiff_pi"]["Pi_dis"]
    parity=row["config"]["biplane_step_parity"]
    y=4./3.*(2.*parity/d+d+row["scattering"]["l_phi_over_lz"])
    if not np.isclose(y,row["prediction_archived"],rtol=1e-12,atol=1.e-14):
        raise ArithmeticError("Archived formula and expression evaluator disagree")
    return y


def geometric(x):
    values=np.asarray(x,dtype=float)
    if not np.isfinite(values).all() or np.min(values)<=0:
        raise ValueError("Need a finite positive population")
    return float(np.exp(np.mean(np.log(values))))


def stats(x):
    x=np.asarray(x,dtype=float)
    values=np.quantile(x,[0.,.25,.5,.75,1.])
    return {k:float(v) for k,v in zip(("min","q1","median","q3","max"),values)}


def interval(x, indices):
    x=np.asarray(x,dtype=float)
    if len(x)!=indices.shape[1] or not np.isfinite(x).all():
        raise ValueError("Invalid bootstrap")
    center=float(np.median(x))
    resamples=np.median(x[indices],axis=1)
    low,high=np.quantile(resamples,[.025,.975],method="linear")
    return dict(median=center,low=float(low),high=float(high))


def estimate(values, indices):
    """Endpoint is a median of logs. Exponentiation follows estimation."""
    med=interval(values,indices)
    return dict(log=med,ratio={k:float(np.exp(v)) for k,v in med.items()})


def pack_pair(even,odd):
    """Values used in summary tables, preserving full precision."""
    keep=("G_Q_G0","G_C_G0","screen_G_Q_G0","secant_G0","current_A","absorption_Q","absorption_C",
          "suppression","max_final_relative_grid_drift","thermal_fraction_above_screen_window",
          "direct_G0_at_frozen_probe_couplings","thermal_peak_eV","signed_J_Q_A_cm2","J_C_magnitude_A_cm2")
    data=dict(seed=even["config"]["seed"],disorder_sha256=even["disorder_vector_sha256"],
              matched_inputs_sha256=even["matched_inputs_sha256"])
    for side,r in zip(SIDES,(even,odd)):
        data[side]={k:r[k] for k in keep}
        s=data[side]
        s.update(prediction=get_prediction(r),n_thermal_nodes=r["mesh_records"][-1]["nodes"],
                 max_residual=max(r["residuals"].values()),cross_solver_error=r["cross_solver"]["max_abs_error"],
                 screen_s=(s["G_C_G0"]+G_FLOOR)/(s["screen_G_Q_G0"]+G_FLOOR))
    return data


def group(rows, index):
    """Summarize complete paired data. The caller verifies every member first."""
    if not rows or len(set(r["disorder_sha256"] for r in rows))!=len(rows):
        raise ValueError("Need distinct paired vectors")
    seed=SEED+index
    rng=np.random.Generator(np.random.PCG64(seed))
    indices=rng.integers(0,len(rows),size=(DRAWS,len(rows)))
    def column(k):
        return np.array([[r[side][k] for r in rows] for side in SIDES],dtype=float)
    q,c,screen=map(column,("G_Q_G0","G_C_G0","screen_G_Q_G0"))
    if not np.isfinite([q,c,screen]).all() or np.min([q,c,screen])<0:
        raise ValueError("Invalid conductances")
    contrast={}
    for factor in FACTORS:
        f=factor*G_FLOOR
        if np.min(q+f)<=0 or np.min(c+f)<=0:
            contrast[str(factor)]=None
            continue
        log_s=np.log(c+f)-np.log(q+f)
        contrast[str(factor)]=estimate(log_s[1]-log_s[0],indices)
    lower=bool(all(item and item["log"]["low"]>0 for item in contrast.values()))
    higher=bool(all(item and item["log"]["high"]<0 for item in contrast.values()))
    midpoint=contrast["1.0"]["ratio"]["median"]
    sensitivity=(max(abs(d["ratio"]["median"]/midpoint-1) for d in contrast.values())
                 if all(contrast.values()) else None)
    flag=bool(np.all(q>G_FLOOR) and sensitivity is not None and sensitivity<=MAX_FACTOR_SENSITIVITY)
    values={}
    for i,side in enumerate(SIDES):
        keys=("G_Q_G0","G_C_G0","secant_G0","current_A","suppression","screen_G_Q_G0",
              "absorption_Q","absorption_C","max_final_relative_grid_drift","max_residual",
              "cross_solver_error","thermal_fraction_above_screen_window","n_thermal_nodes")
        fields={k:stats(column(k)[i]) for k in keys}
        if np.all(q[i]>0.):
            fields["screen_rel_error"]=stats(abs(screen[i]/q[i]-1.))
            fields["direct_fraction"]=stats(column("direct_G0_at_frozen_probe_couplings")[i]/q[i])
        if np.all(screen[i]>0.):
            fields["refinement_factor"]=stats(q[i]/screen[i])
        fields["n_at_or_below"]={str(f):int(np.sum(q[i]<=G_FLOOR*f)) for f in FACTORS}
        values[side]=fields
    checks={}
    for key in ("G_Q_G0","G_C_G0","secant_G0","absorption_Q","absorption_C","current_A","screen_s"):
        x=np.abs(column(key))
        checks[key]=(estimate(np.log(x[1])-np.log(x[0]),indices) if np.all(x>0.) else None)
    nonties=int(np.sum(q[1]!=q[0]))
    wins=int(np.sum(q[1]<q[0]))
    return dict(n=len(rows),seed=seed,columns=values,by_floor=contrast,
                median_ratio_max_fractional_change=sensitivity,
                direction_after_floor_test="lower" if lower else ("higher" if higher else "inconclusive"),
                magnitude_floor_test=flag,odd_over_even=checks,
                odd_quantum_lower=wins,equal_quantum=len(rows)-nonties,
                two_sided_sign_p=float(binomtest(wins,nonties).pvalue) if nonties else None,
                max_abs_classical_difference_G0=float(np.max(abs(c[1]-c[0]))))


def training(rows):
    return {side:{key:geometric([r[side][key] for r in rows]) for key in ("suppression","screen_s")}
            for side in SIDES}


def evaluate(groups,reference):
    """Test every column and the four equal-weight geometric means separately."""
    def compare(y,yhat,base):
        return dict(archived=prediction_metrics(y,yhat),
                    constant=prediction_metrics(y,np.full(len(y),base)))
    result={}
    for side in SIDES:
        result[side]={}
        for metric in ("suppression","screen_s"):
            ref=reference[side][metric]
            raw={k:[np.array([r[side][field] for r in rows]) for field in (metric,"prediction")]
                 for k,rows in groups.items()}
            pooled=[np.concatenate([values[j] for values in raw.values()]) for j in (0,1)]
            ensemble=[[geometric(values[j]) for values in raw.values()] for j in (0,1)]
            result[side][metric]=dict(training_constant=ref,individual=compare(*pooled,ref),
                         by_group={k:compare(*values,ref) for k,values in raw.items()},
                         ensemble=compare(*ensemble,ref),
                         ensemble_inputs={key:dict(observed=ensemble[0][idx],predicted=ensemble[1][idx])
                                          for idx,key in enumerate(groups)})
    return result
