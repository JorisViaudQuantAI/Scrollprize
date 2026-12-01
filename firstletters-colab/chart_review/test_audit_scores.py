import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest
import audit_scores as a

H = "a"*64


def fixture():
    charts, folds, scores, labels = [], [], [], []
    papyri = ["P_A","P_B","P_C"]
    for p in papyri:
        folds.append({"fold_id":"F_"+p,"held_out_papyrus":p,
            "training_papyri":[v for v in papyri if v != p],
            "selected_pipeline_sha256":H,"selection_receipt_sha256":H,
            "selected_without_heldout_labels":True,"detector_training_relation":"unknown"})
        for j in range(10):
            identifier = p+"_"+str(j)
            charts.append({"chart_id":identifier,"papyrus_id":p,
                           "source_support_group":p+"_group_"+str(j//2)})
            scores.append({"chart_id":identifier,"fold_id":"F_"+p,
                           "score":10-j,"baseline_score":j,"selected_pipeline_sha256":H})
            labels.append({"chart_id":identifier,"class":"known_text" if j==0 else
                           ("unlabelled" if j==1 else "confirmed_blank"),
                           "reference_kind":"synthetic","reference_sha256":H,"reference_forms":3})
    label_obj = {"schema":"scrollprize.chart-labels.v1","synthetic":True,"rows":labels}
    plan = {"schema":"scrollprize.chart-plan.v1","synthetic":True,
            "protocol_sha256":H,"recipe_sha256":H,"labels_sha256":a.digest_value(label_obj),
            "input_support_receipt_sha256":H,"input_support_groups_status":"declared_audited",
            "review_fraction":.1,"cohort_kind":"synthetic","charts":charts,"folds":folds}
    return plan,{"schema":"scrollprize.chart-scores.v1","synthetic":True,
                 "plan_canonical_sha256":a.digest_value(plan),"rows":scores},label_obj


class AuditTests(unittest.TestCase):
    def test_complete_grouped_ranking(self):
        p,s,l = fixture()
        result = a.evaluate(p,s,l)
        self.assertEqual(result["chart_count"],30)
        self.assertEqual(result["macro_recall_gain_bounds"],[1.,1.])
        self.assertEqual(result["folds"][0]["source_support_groups"],5)

    def test_ties_against_exhaustive_selections(self):
        # Entire boundary group tied; enumerate every allowed selection.
        p,s,l = fixture()
        rows = s["rows"][:10]
        refs = {r["chart_id"]:r for r in l["rows"][:10]}
        for j,row in enumerate(rows):
            row["score"] = 10 if j==0 else (5 if j<6 else 1)
        for k in range(2,6):
            result = a.budget_bounds(rows,refs,"score",k/10)
            for kind in ("known_text","confirmed_blank","unlabelled"):
                observed = []
                for tied in itertools.combinations(rows[1:6],k-1):
                    chosen = [rows[0],*tied]
                    observed.append(sum(refs[r["chart_id"]]["class"]==kind for r in chosen))
                self.assertEqual(result["counts"][kind]["selected_min"],min(observed))
                self.assertEqual(result["counts"][kind]["selected_max"],max(observed))

    def test_unlabelled_spends_budget(self):
        p,s,l = fixture()
        s["rows"][1]["score"] = 99
        report = a.evaluate(p,s,l)["folds"][0]["method"]
        self.assertEqual(report["known_text_recall_bounds"],[0.,0.])
        self.assertEqual(report["counts"]["unlabelled"]["selected_min"],1)

    def test_no_positive_does_not_disappear_from_macro(self):
        p,s,l = fixture()
        l["rows"][0]["class"] = "unlabelled"
        report = a.evaluate(p,s,l)
        self.assertIsNone(report["macro_recall_gain_bounds"])
        self.assertFalse(report["all_folds_have_reference_positive"])

    def test_heldout_and_source_overlap_rejected(self):
        for mutation in ("train","group","score_fold"):
            p,s,l = fixture()
            if mutation=="train": p["folds"][0]["training_papyri"].append("P_A")
            elif mutation=="group": p["charts"][10]["source_support_group"]=p["charts"][0]["source_support_group"]
            else: s["rows"][0]["fold_id"]="F_P_B"
            with self.assertRaises(a.AuditError):
                a.evaluate(p,s,l)

    def test_missing_duplicate_and_nonfinite_rejected(self):
        for mutation in ("missing","duplicate","nan","boolean"):
            p,s,l = fixture()
            if mutation=="missing": s["rows"].pop()
            elif mutation=="duplicate": s["rows"].append(copy.deepcopy(s["rows"][0]))
            else: s["rows"][0]["score"]=float("nan") if mutation=="nan" else True
            with self.assertRaises(a.AuditError):
                a.evaluate(p,s,l)

    def test_real_labels_require_evidence(self):
        p,s,l = fixture()
        p["synthetic"]=s["synthetic"]=l["synthetic"]=False
        p["cohort_kind"]="natural"
        s["plan_canonical_sha256"]=a.digest_value(p)
        with self.assertRaises(a.AuditError):
            a.evaluate(p,s,l)

    def test_receipt_binds_plan_and_code(self):
        p,_,_ = fixture()
        receipt=a.make_freeze(p,H,H)
        for plan_sha,tool_sha in (("b"*64,H),(H,"b"*64)):
            with self.assertRaises(a.AuditError):
                a.check_freeze(receipt,plan_sha,tool_sha)

    def test_cli_roundtrip_and_score_tampering(self):
        p,s,l = fixture()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def write(name,value):
                path=root/name
                path.write_text(json.dumps(value,sort_keys=True,separators=(",",":"))+"\n")
                return str(path)
            label=write("labels.json",l)
            p["labels_sha256"]=a.sha256(Path(label).read_bytes())
            s["plan_canonical_sha256"]=a.digest_value(p)
            plan=write("plan.json",p)
            scores=write("scores.json",s)
            freeze=str(root/"freeze.json")
            lock=str(root/"lock.json")
            report=str(root/"report.json")
            self.assertEqual(a.main(["freeze",plan,"--output",freeze]),0)
            self.assertEqual(a.main(["lock-scores",plan,freeze,scores,"--output",lock]),0)
            args=["evaluate",plan,freeze,scores,lock,label,"--output",report]
            self.assertEqual(a.main(args),0)
            self.assertEqual(json.loads(Path(report).read_text())["macro_recall_gain_bounds"],[1.,1.])
            # Existing outputs and altered scores both fail.
            self.assertEqual(a.main(args),2)
            s["rows"][0]["score"]=11
            write("scores.json",s)
            args[-1]=str(root/"new.json")
            self.assertEqual(a.main(args),2)
            self.assertFalse((root/"new.json").exists())

    def test_decimal_budget(self):
        rows=[{"chart_id":str(i),"score":i} for i in range(100)]
        labels={str(i):{"class":"known_text"} for i in range(100)}
        self.assertEqual(a.budget_bounds(rows,labels,"score",.07)["review_capacity"],7)

    def test_score_plan_and_pipeline_binding(self):
        p,s,l = fixture()
        p["folds"][0]["selected_pipeline_sha256"]="b"*64
        with self.assertRaises(a.AuditError):
            a.validate_scores(p,s)
        s["plan_canonical_sha256"]=a.digest_value(p)
        with self.assertRaises(a.AuditError):
            a.validate_scores(p,s)

    def test_malformed_freeze_rejected(self):
        for value in (None,[],1):
            with self.assertRaises(a.AuditError):
                a.check_freeze(value,H,H)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"bad.json"
            path.write_text('{"a":1,"a":2}')
            with self.assertRaises(a.AuditError):
                a.load(path)


if __name__ == "__main__":
    unittest.main()

