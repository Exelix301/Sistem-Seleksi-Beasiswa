import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rules as R  # noqa: E402


def base_row(**kw):
    row = dict(ip_kumulatif=3.0, ip_semester=3.0, prestasi_akademik=0, prestasi_non_akademik=0,
               aktif_organisasi=0, status_cuti=0, penghasilan_ayah_kode=5, penghasilan_ibu_kode=5,
               pendidikan_ayah_kode=3, pendidikan_ibu_kode=3, ayah_meninggal=0, ibu_meninggal=0,
               orang_tua_menikah=1, anak_ke=2, jumlah_saudara=2)
    row.update(kw)
    return row


def codes(res):
    return {f.code for f in res.fired}


# ---- kombinasi CF ----
def test_combine_positive():
    assert R.combine_cf(0.6, 0.5) == pytest.approx(0.8)          # 0.6 + 0.5*0.4


def test_combine_negative():
    assert R.combine_cf(-0.6, -0.5) == pytest.approx(-0.8)       # -0.6 + -0.5*0.4


def test_combine_mixed():
    assert R.combine_cf(0.8, -0.4) == pytest.approx(0.4 / 0.6)   # (0.8-0.4)/(1-0.4)


def test_combine_neutral_and_bounds():
    assert R.combine_cf(0.7, 0.0) == pytest.approx(0.7)
    assert R.combine_cf(0.99, -0.99) == pytest.approx(0.0)
    for a, b in itertools.product([-0.99, -0.5, 0, 0.5, 0.99], repeat=2):
        assert -1 <= R.combine_cf(a, b) <= 1


def test_combine_order_independent():
    vals = [0.72, -0.8, 0.4, 0.3, -0.5]
    ref = R.combine_all(vals)
    for perm in itertools.permutations(vals):
        assert R.combine_all(list(perm)) == pytest.approx(ref)


def test_cf_from_probability():
    assert R.cf_from_probability(0.5) == 0
    assert R.cf_from_probability(0.9) == pytest.approx(0.8)
    assert R.cf_from_probability(1.0) == R.CF_CAP


# ---- aturan ----
def test_at_least_eight_rules_with_required_fields():
    assert len(R.RULES) >= 8
    for r in R.RULES:
        assert r.code and r.antecedent and r.consequent and r.cf != 0


def test_chaining_derived_fact_then_rule():
    res = R.infer(base_row(ip_kumulatif=3.6, penghasilan_ayah_kode=1, penghasilan_ibu_kode=0), p_model=0.5)
    assert {"D1", "R1"} <= codes(res)
    it = {f.code: f.iteration for f in res.fired}
    assert it["R1"] > it["D1"]                                     # R1 memakai fakta turunan dari D1
    r1 = next(f for f in res.fired if f.code == "R1")
    assert r1.cf_antecedent == pytest.approx(0.9)
    assert r1.cf_contribution == pytest.approx(0.8 * 0.9)


def test_cuti_lowers_final_cf():
    a = R.infer(base_row(ip_kumulatif=3.6, prestasi_akademik=2), p_model=0.7)
    b = R.infer(base_row(ip_kumulatif=3.6, prestasi_akademik=2, status_cuti=1), p_model=0.7)
    assert "R8" in codes(b) and "R8" not in codes(a)
    assert b.cf_final < a.cf_final


def test_low_semester_ip_and_low_ipk_rules():
    res = R.infer(base_row(ip_kumulatif=2.6, ip_semester=2.4), p_model=0.5)
    assert {"R9", "R10"} <= codes(res)
    assert res.cf_rules < 0


def test_parent_deceased_low_income_priority():
    res = R.infer(base_row(ip_kumulatif=3.3, ayah_meninggal=1, orang_tua_menikah=0,
                           penghasilan_ayah_kode=0, penghasilan_ibu_kode=1), p_model=0.5)
    assert {"D1", "R4"} <= codes(res)
    assert "D2" not in codes(res)                                  # ada yang meninggal -> bukan "bercerai"


def test_divorced_low_income_and_many_siblings():
    res = R.infer(base_row(ip_kumulatif=3.3, orang_tua_menikah=0, penghasilan_ayah_kode=1,
                           penghasilan_ibu_kode=2, jumlah_saudara=5), p_model=0.5)
    assert {"D1", "D2", "R5", "R7"} <= codes(res)


def test_non_academic_and_org_rules():
    res = R.infer(base_row(ip_kumulatif=3.3, prestasi_non_akademik=1, aktif_organisasi=1), p_model=0.5)
    assert {"R3", "R6"} <= codes(res)


def test_no_rule_fires_on_neutral_case():
    res = R.infer(base_row(ip_kumulatif=3.3), p_model=0.5)
    assert res.fired == [] and res.cf_rules == 0 and res.decision == R.LABEL_PERLU


# ---- integrasi & keputusan ----
def test_decision_thresholds():
    assert R.decide(0.30) == R.LABEL_LAYAK
    assert R.decide(0.29) == R.LABEL_PERLU
    assert R.decide(-0.29) == R.LABEL_PERLU
    assert R.decide(-0.30) == R.LABEL_BELUM


def test_integration_uses_model_and_rules():
    row = base_row(ip_kumulatif=3.6, prestasi_akademik=2)
    hi = R.infer(row, p_model=0.9)
    lo = R.infer(row, p_model=0.1)
    assert hi.cf_final > lo.cf_final                               # model berpengaruh
    assert R.infer(row, p_model=0.5).cf_final == pytest.approx(R.infer(row, p_model=0.5).cf_rules)
    assert R.infer(row, p_model=0.5, use_rules=False).cf_final == 0   # aturan berpengaruh
    assert hi.cf_final == pytest.approx(R.combine_cf(hi.cf_model, hi.cf_rules))
