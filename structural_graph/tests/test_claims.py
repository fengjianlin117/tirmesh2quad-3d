from __future__ import annotations
import copy,json
from pathlib import Path
import pytest
from structural_pipeline.core.io import ContractError
from structural_pipeline.experiments.claims import DEVELOPMENT_MESH_IDS,OBSERVATIONS_SCHEMA,SEEDS,TEST_MESH_IDS,summarize_observations

DEV=list(DEVELOPMENT_MESH_IDS); TEST=list(TEST_MESH_IDS)
CPS={"Baseline":("step1500","terminal"),"GeoInit":("step1500","terminal"),"GeometryOnly":("step1500",),"Complete-AllHard":("step1500",),"Complete-Selected":("step1500",),"Full":("step1500","terminal")}

def _gate(ok=True):
 return {"gate1_passed":True if ok else False,"gate2_passed":True if ok else None,"gate3_passed":True if ok else None,"all_gates_passed":ok}
def _zero():
 return {f"{q}_{s}_{z}":0 for q in ("field","total") for s in ("candidate","retained","realized") for z in ("arc_count","length")}
def _structure(arm):
 x=_zero()
 if arm=="GeometryOnly":
  for s in ("candidate","retained","realized"):x[f"total_{s}_arc_count"]=2;x[f"total_{s}_length"]=2.
 elif arm in ("Complete-AllHard","Complete-Selected","Full"):
  x.update(field_candidate_arc_count=10,field_candidate_length=10.,total_candidate_arc_count=12,total_candidate_length=12.)
  if arm=="Complete-AllHard":x.update(field_retained_arc_count=10,field_retained_length=10.,total_retained_arc_count=12,total_retained_length=12.)
  else:x.update(field_retained_arc_count=8,field_retained_length=8.,total_retained_arc_count=10,total_retained_length=10.)
  x.update(field_realized_arc_count=5,field_realized_length=5.,total_realized_arc_count=6,total_realized_length=6.)
 return x
def _document(*,loss_ratio=.9,time_ratio=.85,allhard_failures=6):
 rows=[];failed=0
 for mesh in DEV+TEST:
  split="development" if mesh in DEV else "test"
  for seed in SEEDS:
   for arm,cps in CPS.items():
    for cp in cps:
     common=None
     if cp=="terminal" and arm in ("Baseline","GeoInit"):
      common={"target_probe_loss":.05,"reached":True,"elapsed_seconds":100.*(time_ratio if arm=="GeoInit" else 1.)}
     loss=.1*(loss_ratio if arm=="GeoInit" else 1.)
     gate=_gate()
     if split=="test" and arm=="Complete-AllHard" and cp=="step1500" and failed<allhard_failures:
      gate=_gate(False);failed+=1
     rows.append({"mesh":mesh,"split":split,"seed":seed,"arm":arm,"checkpoint":cp,
      "training":{"step":1500 if cp=="step1500" else 2000,"elapsed_seconds":120.,"probe_loss":loss,"time_to_common_loss":common},
      "gate":gate,"structure":_structure(arm)})
 return {"schema_version":OBSERVATIONS_SCHEMA,"frozen_config_sha256":"a"*64,
  "dataset":{"development_meshes":list(DEV),"test_meshes":list(TEST)},"seeds":list(SEEDS),"observations":rows}
def _row(doc,mesh,seed,arm,cp):
 return next(x for x in doc["observations"] if (x["mesh"],x["seed"],x["arm"],x["checkpoint"])==(mesh,seed,arm,cp))

def test_all_claims_supported_and_deterministic():
 doc=_document();a=summarize_observations(doc);b=summarize_observations(doc)
 assert a==b
 assert [a["claims"][f"claim{i}"]["status"] for i in range(1,4)]==["SUPPORTED"]*3
 assert a["contract"]["observation_count"]==216
 assert a["bootstrap"]["seed"]==20260826 and a["bootstrap"]["iterations"]==10000
 assert a["claims"]["claim3"]["effect_sizes"]["gate_exact_test_p_value"]==pytest.approx(.015625)

def test_claim1_exact_thresholds_are_inclusive():
 out=summarize_observations(_document(loss_ratio=.95,time_ratio=.9))
 c=out["claims"]["claim1"]
 assert c["status"]=="SUPPORTED" and c["counts"]["qualifying_test_meshes"]==6

def test_claim1_partial_and_not_supported():
 partial=summarize_observations(_document(loss_ratio=.97,time_ratio=.98))
 assert partial["claims"]["claim1"]["status"]=="PARTIALLY_SUPPORTED"
 bad=summarize_observations(_document(loss_ratio=1.1,time_ratio=1.1))
 assert bad["claims"]["claim1"]["status"]=="NOT_SUPPORTED"

def test_claim2_partial_and_gate_regression():
 doc=_document()
 for mesh in TEST[3:]:
  for seed in SEEDS:
   s=_row(doc,mesh,seed,"Complete-Selected","step1500")["structure"]
   for stage in ("retained","realized"):
    s[f"field_{stage}_arc_count"]=0;s[f"field_{stage}_length"]=0.
 assert summarize_observations(doc)["claims"]["claim2"]["status"]=="PARTIALLY_SUPPORTED"
 doc=_document()
 for mesh in TEST:
  for seed in SEEDS:_row(doc,mesh,seed,"Complete-Selected","step1500")["gate"]=_gate(False)
 assert summarize_observations(doc)["claims"]["claim2"]["status"]=="NOT_SUPPORTED"

def test_claim3_insufficient_partial_and_retention_threshold():
 assert summarize_observations(_document(allhard_failures=0))["claims"]["claim3"]["status"]=="INSUFFICIENT_EVIDENCE"
 assert summarize_observations(_document(allhard_failures=4))["claims"]["claim3"]["status"]=="PARTIALLY_SUPPORTED"
 doc=_document()
 for mesh in TEST:
  for seed in SEEDS:
   allhard=_row(doc,mesh,seed,"Complete-AllHard","step1500")
   if not allhard["gate"]["all_gates_passed"]:
    _row(doc,mesh,seed,"Complete-Selected","step1500")["gate"]=_gate(False)
 assert summarize_observations(doc)["claims"]["claim3"]["status"]=="NOT_SUPPORTED"
 doc=_document()
 for mesh in TEST:
  for seed in SEEDS:
   s=_row(doc,mesh,seed,"Complete-Selected","step1500")["structure"]
   s["field_retained_arc_count"]=7;s["field_retained_length"]=7.
   s["total_retained_arc_count"]=9;s["total_retained_length"]=8.4
   s["field_realized_arc_count"]=4;s["field_realized_length"]=4.2
   s["total_realized_arc_count"]=5;s["total_realized_length"]=4.2
 out=summarize_observations(doc)["claims"]["claim3"]
 assert out["status"]=="SUPPORTED"
 assert out["effect_sizes"]["aggregate_candidate_length_retention_ratio"]==pytest.approx(.7)
 assert out["effect_sizes"]["aggregate_retained_length_implementation_ratio"]==pytest.approx(.5)

def test_dataset_mesh_ids_are_exactly_frozen():
 doc=_document();doc["dataset"]["test_meshes"][-1]="replacement.obj"
 with pytest.raises(ContractError,match="frozen ordered IDs"):summarize_observations(doc)


def test_claim2_exact_implementation_threshold_is_inclusive():
 doc=_document()
 for mesh in TEST:
  for seed in SEEDS:
   s=_row(doc,mesh,seed,"Complete-Selected","step1500")["structure"]
   s["field_realized_arc_count"]=4;s["field_realized_length"]=4.
 assert summarize_observations(doc)["claims"]["claim2"]["status"]=="SUPPORTED"


@pytest.mark.parametrize("mutation,match",[
 (lambda d:d["observations"].append(copy.deepcopy(d["observations"][0])),"duplicate"),
 (lambda d:d["observations"].pop(),"incomplete"),
 (lambda d:_row(d,TEST[0],SEEDS[0],"Baseline","step1500")["training"].__setitem__("probe_loss",float("nan")),"finite"),
 (lambda d:_row(d,TEST[0],SEEDS[0],"Baseline","step1500").__setitem__("geometry_preset","balanced"),"tuning"),
 (lambda d:_row(d,TEST[0],SEEDS[0],"Complete-Selected","step1500")["structure"].__setitem__("total_candidate_length",13.),"candidate mismatch"),
])
def test_invalid_contract_rejected(mutation,match):
 doc=_document();mutation(doc)
 with pytest.raises(ContractError,match=match):summarize_observations(doc)

def test_common_target_mismatch_rejected():
 doc=_document();_row(doc,TEST[0],SEEDS[0],"GeoInit","terminal")["training"]["time_to_common_loss"]["target_probe_loss"]=.04
 with pytest.raises(ContractError,match="target mismatch"):summarize_observations(doc)

def test_summarize_cli_atomic_output(tmp_path:Path):
 from structural_pipeline.cli import main
 source=tmp_path/"observations.json";source.write_text(json.dumps(_document()),encoding="utf-8")
 output=tmp_path/"summary";main(["summarize","--observations",str(source),"--output",str(output)])
 payload=json.loads((output/"claim_summary.json").read_text(encoding="utf-8"))
 assert payload["schema_version"]=="trimesh2quad.claim_summary.v1"
 assert payload["source"]["observations_sha256"]
 with pytest.raises(FileExistsError):main(["summarize","--observations",str(source),"--output",str(output)])
