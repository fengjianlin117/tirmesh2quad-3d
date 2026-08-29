"""Strict observations contract and deterministic claim evaluator."""
from __future__ import annotations
import math,random,re,statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from ..core.io import ContractError,read_json,sha256_file
OBSERVATIONS_SCHEMA="trimesh2quad.claim_observations.v1"; SUMMARY_SCHEMA="trimesh2quad.claim_summary.v1"
DEVELOPMENT_MESH_IDS=("model4_tri.obj","model_tri2_test.obj")
TEST_MESH_IDS=("model2_tri.obj","model3_tri.obj","model5_tri.obj","model_tri.obj","model_tri3_test.obj","model_tri_test.obj")

SEEDS=(3627473,98765,12345); BOOTSTRAP_SEED=20260826; BOOTSTRAP_ITERATIONS=10000; ALPHA=.05
CPS={"Baseline":("step1500","terminal"),"GeoInit":("step1500","terminal"),"GeometryOnly":("step1500",),"Complete-AllHard":("step1500",),"Complete-Selected":("step1500",),"Full":("step1500","terminal")}
TOP={"schema_version","frozen_config_sha256","dataset","seeds","observations"}; DATA={"development_meshes","test_meshes"}
OBS={"mesh","split","seed","arm","checkpoint","training","gate","structure"}; TRAIN={"step","elapsed_seconds","probe_loss","time_to_common_loss"}
COMMON={"target_probe_loss","reached","elapsed_seconds"}; GATE={"gate1_passed","gate2_passed","gate3_passed","all_gates_passed"}
STRUCT={f"{q}_{s}_{x}" for q in ("field","total") for s in ("candidate","retained","realized") for x in ("arc_count","length")}
TUNING={"tuning","hyperparameters","parameter_search","selected_parameters","candidate_parameters","geometry_preset","connection_weight","geometry_prefit_lr","geometry_prefit_max_steps","near_zero_threshold","surface_threshold","surface_p95_threshold","surface_max_threshold"}

def _obj(x,keys,label):
 if not isinstance(x,Mapping): raise ContractError(f"{label} must be an object")
 missing,extra=sorted(keys-set(x)),sorted(set(x)-keys)
 if missing or extra: raise ContractError(f"{label} invalid fields; missing={missing}, extra={extra}")
 return x
def _int(x,label,minimum=0):
 if type(x) is not int or x<minimum: raise ContractError(f"{label} must be integer >= {minimum}")
 return x
def _num(x,label,positive=False):
 if type(x) not in (int,float): raise ContractError(f"{label} must be a number")
 y=float(x)
 if not math.isfinite(y) or (y<=0 if positive else y<0): raise ContractError(f"{label} must be finite and {'positive' if positive else 'non-negative'}")
 return y
def _scan(x,label):
 if isinstance(x,Mapping):
  for k,v in x.items():
   n=str(k).lower().replace("-","_")
   if n in TUNING or "tuning" in n or "hyperparam" in n or n.endswith("_sweep"): raise ContractError(f"{label} forbidden test-set tuning field {k!r}")
   _scan(v,f"{label}.{k}")
 elif isinstance(x,list):
  for i,v in enumerate(x): _scan(v,f"{label}[{i}]")
def _meshes(x,label,expected):
 if type(x) is not list or tuple(x)!=expected: raise ContractError(f"{label} must equal the frozen ordered IDs {list(expected)}")
 return tuple(x)
def _training(x,label,cp,arm):
 x=_obj(x,TRAIN,label); step=_int(x["step"],label+".step",1)
 if (cp=="step1500" and step!=1500) or (cp=="terminal" and step<1500): raise ContractError(f"{label} invalid step")
 elapsed=_num(x["elapsed_seconds"],label+".elapsed_seconds",True); loss=_num(x["probe_loss"],label+".probe_loss")
 needs=cp=="terminal" and arm in ("Baseline","GeoInit"); raw=x["time_to_common_loss"]
 if not needs:
  if raw is not None: raise ContractError(f"{label}.time_to_common_loss must be null")
  common=None
 else:
  c=_obj(raw,COMMON,label+".time_to_common_loss"); target=_num(c["target_probe_loss"],label+".target",True); reached=c["reached"]
  if type(reached) is not bool: raise ContractError(f"{label}.reached must be boolean")
  if reached:
   crossing=_num(c["elapsed_seconds"],label+".crossing",True)
   if crossing>elapsed+1e-12: raise ContractError(f"{label} crossing exceeds terminal time")
  else:
   if c["elapsed_seconds"] is not None: raise ContractError(f"{label} unreached crossing must be null")
   crossing=None
  common={"target_probe_loss":target,"reached":reached,"elapsed_seconds":crossing}
 return {"step":step,"elapsed_seconds":elapsed,"probe_loss":loss,"time_to_common_loss":common}
def _gate(x,label):
 x=_obj(x,GATE,label); a,b,c,d=(x[k] for k in ("gate1_passed","gate2_passed","gate3_passed","all_gates_passed"))
 if type(a) is not bool or type(d) is not bool or any(v is not None and type(v) is not bool for v in (b,c)): raise ContractError(f"{label} non-boolean Gate state")
 if (not a and (b is not None or c is not None)) or (a and b is None) or (b is False and c is not None) or (b is True and type(c) is not bool): raise ContractError(f"{label} staged Gate ordering")
 if d!=(a is True and b is True and c is True): raise ContractError(f"{label} inconsistent aggregate")
 return dict(x)
def _leq(a,b): return a<=b+1e-12*max(1.,abs(b))
def _structure(x,label,arm):
 x=_obj(x,STRUCT,label); o={k:(_int(x[k],label+"."+k) if k.endswith("_count") else _num(x[k],label+"."+k)) for k in STRUCT}
 for q in ("field","total"):
  cs=[o[f"{q}_{s}_arc_count"] for s in ("candidate","retained","realized")]; ls=[o[f"{q}_{s}_length"] for s in ("candidate","retained","realized")]
  if cs[1]>cs[0] or cs[2]>cs[1] or not _leq(ls[1],ls[0]) or not _leq(ls[2],ls[1]): raise ContractError(f"{label} non-monotone {q}")
  if any((a==0)!=(b==0.) for a,b in zip(cs,ls)): raise ContractError(f"{label} count/length zero mismatch")
 for s in ("candidate","retained","realized"):
  if o[f"field_{s}_arc_count"]>o[f"total_{s}_arc_count"] or not _leq(o[f"field_{s}_length"],o[f"total_{s}_length"]): raise ContractError(f"{label} field exceeds total")
 if arm in ("Baseline","GeoInit") and any(o.values()): raise ContractError(f"{label} must be zero for {arm}")
 if arm=="GeometryOnly" and any(o[k] for k in STRUCT if k.startswith("field_")): raise ContractError(f"{label} GeometryOnly has field arcs")
 if arm=="Complete-AllHard":
  for q in ("field","total"):
   for z in ("arc_count","length"):
    if o[f"{q}_retained_{z}"]!=o[f"{q}_candidate_{z}"]: raise ContractError(f"{label} AllHard did not retain all")
 return o
def _validate(doc):
 r=_obj(doc,TOP,"root")
 if r["schema_version"]!=OBSERVATIONS_SCHEMA: raise ContractError("unsupported observations schema")
 sha=r["frozen_config_sha256"]
 if type(sha) is not str or re.fullmatch(r"[0-9a-f]{64}",sha) is None: raise ContractError("invalid frozen_config_sha256")
 d=_obj(r["dataset"],DATA,"dataset"); dev=_meshes(d["development_meshes"],"development_meshes",DEVELOPMENT_MESH_IDS); test=_meshes(d["test_meshes"],"test_meshes",TEST_MESH_IDS)
 if set(dev)&set(test): raise ContractError("development/test overlap")
 if type(r["seeds"]) is not list or tuple(r["seeds"])!=SEEDS: raise ContractError(f"seeds must equal {list(SEEDS)}")
 if type(r["observations"]) is not list: raise ContractError("observations must be array")
 split={m:"development" for m in dev}|{m:"test" for m in test}; idx={}
 for i,raw in enumerate(r["observations"]):
  label=f"observations[{i}]"
  if isinstance(raw,Mapping) and raw.get("split")=="test": _scan(raw,label)
  x=_obj(raw,OBS,label); m,sp,seed,arm,cp=(x[k] for k in ("mesh","split","seed","arm","checkpoint"))
  if type(m) is not str or m not in split or sp!=split[m]: raise ContractError(f"{label} invalid mesh/split")
  if type(seed) is not int or seed not in SEEDS: raise ContractError(f"{label} unfrozen seed")
  if arm not in CPS or cp not in CPS[arm]: raise ContractError(f"{label} undeclared arm/checkpoint")
  key=m,seed,arm,cp
  if key in idx: raise ContractError(f"duplicate observation {key}")
  idx[key]={"training":_training(x["training"],label+".training",cp,arm),"gate":_gate(x["gate"],label+".gate"),"structure":_structure(x["structure"],label+".structure",arm)}
 expected={(m,s,a,c) for m in (*dev,*test) for s in SEEDS for a,cps in CPS.items() for c in cps}
 if set(idx)!=expected: raise ContractError(f"incomplete matrix; missing={sorted(expected-set(idx))[:10]}, extra={sorted(set(idx)-expected)[:10]}")
 for m in (*dev,*test):
  for seed in SEEDS:
   b=idx[m,seed,"Baseline","terminal"]["training"]["time_to_common_loss"]; g=idx[m,seed,"GeoInit","terminal"]["training"]["time_to_common_loss"]
   if not math.isclose(b["target_probe_loss"],g["target_probe_loss"],rel_tol=1e-12,abs_tol=1e-15): raise ContractError(f"common-loss target mismatch {m}/{seed}")
   a=idx[m,seed,"Complete-AllHard","step1500"]["structure"]; s=idx[m,seed,"Complete-Selected","step1500"]["structure"]
   for n in ("field_candidate_arc_count","field_candidate_length","total_candidate_arc_count","total_candidate_length"):
    same=a[n]==s[n] if n.endswith("_count") else math.isclose(a[n],s[n],rel_tol=1e-9,abs_tol=1e-12)
    if not same: raise ContractError(f"AllHard/Selected candidate mismatch {m}/{seed}/{n}")
 return idx,dev,test,sha
def _pct(b,t): return None if b<=0 else 100*(b-t)/b
def _quant(v,p):
 z=p*(len(v)-1); a,b=math.floor(z),math.ceil(z)
 return v[a] if a==b else v[a]*(b-z)+v[b]*(z-a)
def _bootstrap(by):
 strata={m:tuple(v) for m,v in by.items() if v}
 if not strata:return {"mean_percent":None,"ci95_percent":None,"ci_excludes_zero":False,"mesh_strata":0,"paired_observations":0}
 mean=statistics.fmean(statistics.fmean(v) for v in strata.values()); rng=random.Random(BOOTSTRAP_SEED); samples=[]
 for _ in range(BOOTSTRAP_ITERATIONS): samples.append(statistics.fmean(statistics.fmean(v[rng.randrange(len(v))] for _ in v) for _,v in sorted(strata.items())))
 samples.sort(); lo,hi=_quant(samples,ALPHA/2),_quant(samples,1-ALPHA/2)
 return {"mean_percent":mean,"ci95_percent":[lo,hi],"ci_excludes_zero":lo>0 or hi<0,"mesh_strata":len(strata),"paired_observations":sum(map(len,strata.values()))}
def _gates(idx,meshes,ba,ta):
 bs=ts=w=l=t=0
 for m in meshes:
  for s in SEEDS:
   b=idx[m,s,ba,"step1500"]["gate"]["all_gates_passed"]; a=idx[m,s,ta,"step1500"]["gate"]["all_gates_passed"]
   bs+=b;ts+=a;w+=a and not b;l+=b and not a;t+=a==b
 n=len(meshes)*3
 return {"paired_observations":n,"baseline_arm":ba,"treatment_arm":ta,"baseline_successes":bs,"treatment_successes":ts,"baseline_rate":bs/n,"treatment_rate":ts/n,"rate_difference":(ts-bs)/n,"paired_wins":w,"paired_losses":l,"paired_ties":t}
def _claim1(idx,meshes):
 loss={m:[] for m in meshes}; timing={m:[] for m in meshes}; excluded=[]; per=[]
 for m in meshes:
  for s in SEEDS:
   b=idx[m,s,"Baseline","step1500"]["training"]["probe_loss"];g=idx[m,s,"GeoInit","step1500"]["training"]["probe_loss"];e=_pct(b,g)
   if e is None:excluded.append(f"zero baseline loss {m}/{s}")
   else:loss[m].append(e)
   b=idx[m,s,"Baseline","terminal"]["training"]["time_to_common_loss"];g=idx[m,s,"GeoInit","terminal"]["training"]["time_to_common_loss"]
   if b["reached"] and g["reached"]:timing[m].append(_pct(b["elapsed_seconds"],g["elapsed_seconds"]))
   else:excluded.append(f"common loss unreached {m}/{s}")
  lm=statistics.fmean(loss[m]) if len(loss[m])==3 else None;tm=statistics.fmean(timing[m]) if len(timing[m])==3 else None;lo=lm is not None and lm+1e-12>=5;to=tm is not None and tm+1e-12>=10
  per.append({"mesh":m,"mean_step1500_loss_improvement_percent":lm,"mean_time_to_common_loss_improvement_percent":tm,"meets_loss_threshold":lo,"meets_time_threshold":to,"qualifies":lo or to})
 count=sum(x["qualifies"] for x in per);lf,tf=_bootstrap(loss),_bootstrap(timing);ci=any(x["ci95_percent"] and x["ci95_percent"][0]>0 for x in (lf,tf));g=_gates(idx,meshes,"Baseline","GeoInit")
 criteria={"at_least_4_of_6_models_meet_effect_threshold":count>=4,"stratified_bootstrap_ci_excludes_zero_in_improvement_direction":ci,"gate_validity_rate_not_lower":g["rate_difference"]>=0}
 status="SUPPORTED" if all(criteria.values()) else ("NOT_SUPPORTED" if g["rate_difference"]<0 or (count==0 and (lf["mean_percent"] or 0)<=0 and (tf["mean_percent"] or 0)<=0) else "PARTIALLY_SUPPORTED")
 if count<4:excluded.append(f"only {count}/6 meshes meet effect threshold")
 if not ci:excluded.append("no improvement CI excludes zero")
 if g["rate_difference"]<0:excluded.append("GeoInit Gate rate declined")
 return {"status":status,"decision_rule":{"required_meshes":4,"time_improvement_threshold_percent":10,"step1500_loss_improvement_threshold_percent":5,"gate_rate_must_not_decline":True},"criteria":criteria,"counts":{"qualifying_test_meshes":count,"test_meshes":6},"per_mesh":per,"effect_sizes":{"step1500_loss_improvement":lf,"time_to_common_loss_improvement":tf,"gate_validity":g},"exclusion_reasons":excluded}
def _claim2(idx,meshes):
 ratios=[];per=[];excluded=[]
 for m in meshes:
  rows=[]
  for seed in SEEDS:
   s=idx[m,seed,"Complete-Selected","step1500"]["structure"];ratio=s["field_realized_length"]/s["field_retained_length"] if s["field_retained_length"] else 0;ok=s["field_retained_arc_count"]>0 and s["field_realized_arc_count"]>0 and s["field_retained_length"]>0 and s["field_realized_length"]>0
   ratios.append(ratio);rows.append({"seed":seed,"has_retained_and_realized_field_arcs":ok,"field_length_implementation_ratio":ratio})
  n=sum(x["has_retained_and_realized_field_arcs"] for x in rows);per.append({"mesh":m,"qualifying_seeds":n,"qualifies":n>=2,"seeds":rows})
 count=sum(x["qualifies"] for x in per);med=float(statistics.median(ratios));g=_gates(idx,meshes,"GeometryOnly","Complete-Selected");criteria={"at_least_4_of_6_models_have_arcs_in_at_least_2_of_3_seeds":count>=4,"median_field_length_implementation_ratio_at_least_50_percent":med+1e-12>=.5,"gate_validity_rate_not_lower_than_geometry_only":g["rate_difference"]>=0}
 status="SUPPORTED" if all(criteria.values()) else ("NOT_SUPPORTED" if g["rate_difference"]<0 or (count==0 and med==0) else "PARTIALLY_SUPPORTED")
 if count<4:excluded.append(f"only {count}/6 meshes meet 2-of-3 seed rule")
 if med<.5:excluded.append("median field implementation below 50%")
 if g["rate_difference"]<0:excluded.append("Gate rate below GeometryOnly")
 return {"status":status,"decision_rule":{"required_meshes":4,"required_seeds_per_mesh":2,"median_field_length_implementation_ratio":.5,"gate_rate_must_not_decline":True},"criteria":criteria,"counts":{"qualifying_test_meshes":count,"test_meshes":6},"per_mesh":per,"effect_sizes":{"median_field_length_implementation_ratio":med,"gate_validity":g},"exclusion_reasons":excluded}
def _p(w,l):
 n=w+l
 return 1 if not n or w<=l else sum(math.comb(n,k) for k in range(w,n+1))/2**n
def _claim3(idx,meshes):
 g=_gates(idx,meshes,"Complete-AllHard","Complete-Selected");fail=g["paired_observations"]-g["baseline_successes"];p=_p(g["paired_wins"],g["paired_losses"]);sig=g["paired_wins"]>g["paired_losses"] and p<ALPHA;c=r=i=0.;rr=[];ir=[]
 for m in meshes:
  for seed in SEEDS:
   s=idx[m,seed,"Complete-Selected","step1500"]["structure"];a,b,d=s["total_candidate_length"],s["total_retained_length"],s["total_realized_length"];c+=a;r+=b;i+=d;rr.append(b/a if a else 0);ir.append(d/b if b else 0)
 retention=r/c if c else None;implementation=i/r if r else None;criteria={"allhard_has_at_least_one_gate_failure":fail>0,"selected_gate_success_count_significantly_higher":sig,"aggregate_candidate_length_retention_at_least_70_percent":retention is not None and retention+1e-12>=.7,"aggregate_retained_length_implementation_at_least_50_percent":implementation is not None and implementation+1e-12>=.5};excluded=[]
 if fail==0:status="INSUFFICIENT_EVIDENCE";excluded.append("Complete-AllHard never failed")
 elif all(criteria.values()):status="SUPPORTED"
 elif g["treatment_successes"]<=g["baseline_successes"] or not c:status="NOT_SUPPORTED"
 else:status="PARTIALLY_SUPPORTED"
 if fail and not sig:excluded.append(f"paired exact Gate test not significant (p={p:.6g})")
 if retention is None or retention<.7:excluded.append("candidate retention below 70%")
 if implementation is None or implementation<.5:excluded.append("implementation below 50%")
 return {"status":status,"decision_rule":{"significance_test":"one-sided exact McNemar/binomial test on paired Gate outcomes","alpha":ALPHA,"aggregate_candidate_length_retention":.7,"aggregate_retained_length_implementation":.5},"criteria":criteria,"counts":{"allhard_gate_failures":fail,"paired_observations":g["paired_observations"]},"effect_sizes":{"gate_validity":g,"gate_exact_test_p_value":p,"aggregate_candidate_length":c,"aggregate_retained_length":r,"aggregate_realized_length":i,"aggregate_candidate_length_retention_ratio":retention,"aggregate_retained_length_implementation_ratio":implementation,"median_per_observation_retention_ratio":float(statistics.median(rr)),"median_per_observation_implementation_ratio":float(statistics.median(ir))},"exclusion_reasons":excluded}
def summarize_observations(document:Any,*,source_sha256:str|None=None)->dict[str,Any]:
 idx,dev,test,sha=_validate(document)
 return {"schema_version":SUMMARY_SCHEMA,"source":{"observations_sha256":source_sha256,"frozen_config_sha256":sha},"contract":{"observation_schema_version":OBSERVATIONS_SCHEMA,"observation_count":len(idx),"development_mesh_count":len(dev),"test_mesh_count":len(test),"experiment_seeds":list(SEEDS)},"bootstrap":{"method":"paired seed resampling within each mesh stratum; equal mesh weight","seed":BOOTSTRAP_SEED,"iterations":BOOTSTRAP_ITERATIONS,"confidence_level":1-ALPHA},"claims":{"claim1":_claim1(idx,test),"claim2":_claim2(idx,test),"claim3":_claim3(idx,test)}}
def summarize_observation_file(path:str|Path)->dict[str,Any]:
 source=Path(path).expanduser().resolve(strict=True);return summarize_observations(read_json(source),source_sha256=sha256_file(source))
