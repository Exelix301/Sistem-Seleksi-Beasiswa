"""rules.py - Mesin inferensi forward chaining + Certainty Factor (CF).

Komponen AI klasik pada Sistem Pendukung Keputusan Beasiswa UHO.

Alur singkat
------------
1. ``extract_facts``  : data mahasiswa -> fakta dasar (diskretisasi dengan ambang di ``THRESHOLDS``).
2. ``forward_chain``  : aturan IF-THEN diaktifkan berulang sampai tidak ada aturan baru yang aktif.
                        Aturan turunan (kode D*) menghasilkan fakta antara yang dipakai aturan lain,
                        sehingga penalarannya bertingkat.
3. ``combine_cf``     : CF semua bukti untuk hipotesis ``layak`` digabung dengan rumus MYCIN.
4. ``infer``          : probabilitas model diubah menjadi CF (CF_model = 2p - 1), digabung dengan CF
                        aturan, lalu dipetakan ke tiga label keputusan.

Semua nilai CF dan ambang di berkas ini adalah USULAN penulis (pakar-sintetik), belum divalidasi
terhadap kriteria resmi beasiswa UHO. Ubah di sini bila ada kriteria resmi.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce
from typing import Mapping

# --------------------------------------------------------------------------------------
# Konstanta yang dapat disesuaikan
# --------------------------------------------------------------------------------------
THRESHOLDS = {
    "ipk_tinggi": 3.50,            # IPK kumulatif >= nilai ini dianggap tinggi
    "ipk_memadai": 3.25,           # IPK kumulatif >= nilai ini dianggap memadai (batas bawah penerima pada data)
    "ip_semester_rendah": 2.75,    # IP semester < nilai ini dianggap rendah
    "penghasilan_rendah_maks": 2,  # kode penghasilan <= nilai ini dianggap rendah (ASUMSI: kode naik = penghasilan naik)
    "saudara_banyak_min": 5,       # jumlah saudara >= nilai ini dianggap banyak
}

HYPOTHESIS = "layak"      # hipotesis yang didukung/dilemahkan oleh aturan
CF_CAP = 0.99             # CF dibatasi agar rumus kombinasi tidak membagi nol
DECISION_LAYAK = 0.30     # CF akhir >= 0,30  -> Layak dipertimbangkan
DECISION_BELUM = -0.30    # CF akhir <= -0,30 -> Belum layak (di antaranya: Perlu pertimbangan tambahan)

LABEL_LAYAK = "Layak dipertimbangkan"
LABEL_PERLU = "Perlu pertimbangan tambahan"
LABEL_BELUM = "Belum layak"


# --------------------------------------------------------------------------------------
# Representasi aturan
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    code: str
    antecedent: tuple[str, ...]   # semua fakta harus ada (AND); awalan "~" berarti fakta harus TIDAK ada
    consequent: str
    cf: float                     # CF aturan, -1..1 (negatif = melemahkan hipotesis)
    description: str
    kind: str                     # "turunan" | "dukung" | "lemahkan"

    def antecedent_text(self) -> str:
        return " AND ".join(("NOT " + a[1:]) if a.startswith("~") else a for a in self.antecedent)


RULES: tuple[Rule, ...] = (
    # --- Aturan turunan: menghasilkan fakta antara (forward chaining bertingkat) ---
    Rule("D1", ("penghasilan_ayah_rendah", "penghasilan_ibu_rendah"), "ekonomi_rendah", 0.90,
         "Penghasilan ayah dan ibu keduanya rendah -> ekonomi keluarga rendah", "turunan"),
    Rule("D2", ("ortu_tidak_menikah", "~ortu_meninggal"), "ortu_bercerai", 0.70,
         "Orang tua tidak menikah/tidak bersama dan tidak ada yang meninggal -> dianggap bercerai "
         "(CF < 1 karena data tidak membedakan cerai dan alasan lain)", "turunan"),
    # --- Aturan pendukung kelayakan ---
    Rule("R1", ("ipk_tinggi", "ekonomi_rendah"), HYPOTHESIS, 0.80,
         "IPK tinggi dan penghasilan orang tua rendah meningkatkan kelayakan", "dukung"),
    Rule("R2", ("ipk_tinggi", "prestasi_akademik_ada"), HYPOTHESIS, 0.70,
         "IPK tinggi disertai prestasi akademik meningkatkan kelayakan", "dukung"),
    Rule("R3", ("organisasi_aktif", "ipk_memadai"), HYPOTHESIS, 0.40,
         "Aktif organisasi dan IPK memadai meningkatkan kelayakan", "dukung"),
    Rule("R4", ("ortu_meninggal", "ekonomi_rendah", "ipk_memadai"), HYPOTHESIS, 0.60,
         "Orang tua meninggal disertai penghasilan rendah (dan IPK memadai) meningkatkan prioritas", "dukung"),
    Rule("R5", ("saudara_banyak", "ekonomi_rendah", "ipk_memadai"), HYPOTHESIS, 0.40,
         "Saudara banyak dan penghasilan rendah (dan IPK memadai) meningkatkan prioritas", "dukung"),
    Rule("R6", ("prestasi_nonakademik_ada",), HYPOTHESIS, 0.30,
         "Prestasi non-akademik menambah skor kelayakan", "dukung"),
    Rule("R7", ("ortu_bercerai", "ekonomi_rendah", "ipk_memadai"), HYPOTHESIS, 0.30,
         "Orang tua bercerai disertai penghasilan rendah (dan IPK memadai) menambah pertimbangan", "dukung"),
    # --- Aturan pelemah kelayakan (CF negatif) ---
    Rule("R8", ("status_cuti",), HYPOTHESIS, -0.80,
         "Status cuti menurunkan kelayakan", "lemahkan"),
    Rule("R9", ("ip_semester_rendah",), HYPOTHESIS, -0.50,
         "IP semester rendah menurunkan kelayakan", "lemahkan"),
    Rule("R10", ("ipk_rendah",), HYPOTHESIS, -0.60,
         "IPK kumulatif di bawah batas memadai menurunkan kelayakan (aturan tambahan di luar tema awal)",
         "lemahkan"),
)


def _validate_rules(rules: tuple[Rule, ...]) -> None:
    codes = [r.code for r in rules]
    assert len(codes) == len(set(codes)), "Kode aturan harus unik"
    for r in rules:
        assert -1.0 <= r.cf <= 1.0 and r.cf != 0, f"CF aturan {r.code} di luar rentang"
    # Setiap fakta turunan hanya boleh punya satu aturan, agar hasil tidak bergantung urutan aktivasi.
    derived = [r.consequent for r in rules if r.consequent != HYPOTHESIS]
    assert len(derived) == len(set(derived)), "Fakta turunan hanya boleh dihasilkan satu aturan"


_validate_rules(RULES)


# --------------------------------------------------------------------------------------
# Certainty Factor
# --------------------------------------------------------------------------------------
def clamp_cf(cf: float, cap: float = CF_CAP) -> float:
    return max(-cap, min(cap, float(cf)))


def combine_cf(cf1: float, cf2: float) -> float:
    """Gabungkan dua CF untuk hipotesis yang sama (rumus MYCIN).

    * keduanya >= 0 : CF1 + CF2 * (1 - CF1)
    * keduanya <= 0 : CF1 + CF2 * (1 + CF1)
    * berbeda tanda : (CF1 + CF2) / (1 - min(|CF1|, |CF2|))

    Rumus bersifat komutatif dan asosiatif, sehingga urutan aturan tidak memengaruhi hasil.
    Hasil selalu berada di rentang [-1, 1].
    """
    if cf1 >= 0 and cf2 >= 0:
        return cf1 + cf2 * (1 - cf1)
    if cf1 <= 0 and cf2 <= 0:
        return cf1 + cf2 * (1 + cf1)
    denom = 1 - min(abs(cf1), abs(cf2))
    return 0.0 if denom < 1e-12 else (cf1 + cf2) / denom


def combine_all(cfs: list[float]) -> float:
    """Gabungkan banyak CF; tanpa bukti = 0 (netral)."""
    return reduce(combine_cf, cfs, 0.0)


def cf_from_probability(p: float) -> float:
    """Probabilitas model -> CF bukti model: CF = 2p - 1 (p = 0,5 netral)."""
    return clamp_cf(2.0 * float(p) - 1.0)


def decide(cf_final: float) -> str:
    if cf_final >= DECISION_LAYAK:
        return LABEL_LAYAK
    if cf_final <= DECISION_BELUM:
        return LABEL_BELUM
    return LABEL_PERLU


# --------------------------------------------------------------------------------------
# Fakta dan forward chaining
# --------------------------------------------------------------------------------------
def extract_facts(row: Mapping[str, float]) -> dict[str, float]:
    """Ubah satu baris data menjadi fakta dasar (CF = 1,0). Hanya fakta yang bernilai benar disimpan."""
    t = THRESHOLDS
    checks = {
        "ipk_tinggi": row["ip_kumulatif"] >= t["ipk_tinggi"],
        "ipk_memadai": row["ip_kumulatif"] >= t["ipk_memadai"],
        "ipk_rendah": row["ip_kumulatif"] < t["ipk_memadai"],
        "ip_semester_rendah": row["ip_semester"] < t["ip_semester_rendah"],
        "prestasi_akademik_ada": row["prestasi_akademik"] >= 1,
        "prestasi_nonakademik_ada": row["prestasi_non_akademik"] >= 1,
        "organisasi_aktif": row["aktif_organisasi"] == 1,
        "status_cuti": row["status_cuti"] == 1,
        "penghasilan_ayah_rendah": row["penghasilan_ayah_kode"] <= t["penghasilan_rendah_maks"],
        "penghasilan_ibu_rendah": row["penghasilan_ibu_kode"] <= t["penghasilan_rendah_maks"],
        "ortu_meninggal": row["ayah_meninggal"] == 1 or row["ibu_meninggal"] == 1,
        "ortu_tidak_menikah": row["orang_tua_menikah"] == 0,
        "saudara_banyak": row["jumlah_saudara"] >= t["saudara_banyak_min"],
    }
    return {name: 1.0 for name, ok in checks.items() if bool(ok)}


@dataclass
class FiredRule:
    iteration: int            # putaran forward chaining saat aturan aktif
    code: str
    antecedent: str
    consequent: str
    cf_rule: float            # CF aturan
    cf_antecedent: float      # min CF fakta anteseden
    cf_contribution: float    # cf_rule * cf_antecedent
    description: str


@dataclass
class InferenceResult:
    facts_initial: dict[str, float]
    facts_final: dict[str, float]
    fired: list[FiredRule] = field(default_factory=list)
    p_model: float | None = None
    cf_model: float = 0.0
    cf_rules: float = 0.0
    cf_final: float = 0.0
    decision: str = LABEL_PERLU


def _antecedent_cf(rule: Rule, wm: Mapping[str, float]) -> float | None:
    """CF anteseden = min CF fakta (operator AND). None bila anteseden tidak terpenuhi."""
    cfs = []
    for a in rule.antecedent:
        if a.startswith("~"):
            if a[1:] in wm:
                return None
            cfs.append(1.0)
        else:
            if a not in wm:
                return None
            cfs.append(wm[a])
    return min(cfs)


def forward_chain(facts: Mapping[str, float], rules: tuple[Rule, ...] = RULES) -> InferenceResult:
    """Telusuri fakta dan aktifkan aturan sampai tidak ada aturan baru yang dapat aktif."""
    wm = dict(facts)
    result = InferenceResult(facts_initial=dict(facts), facts_final=wm)
    fired_codes: set[str] = set()
    iteration, changed = 0, True
    while changed:
        changed = False
        iteration += 1
        newly_fired = []
        for rule in rules:
            if rule.code in fired_codes:
                continue
            cf_ante = _antecedent_cf(rule, wm)
            if cf_ante is None:
                continue
            newly_fired.append((rule, cf_ante))
        # fakta baru ditambahkan setelah satu putaran penuh, agar urutan aturan tidak berpengaruh
        for rule, cf_ante in newly_fired:
            fired_codes.add(rule.code)
            contribution = rule.cf * cf_ante
            result.fired.append(FiredRule(iteration, rule.code, rule.antecedent_text(), rule.consequent,
                                          rule.cf, cf_ante, contribution, rule.description))
            if rule.consequent != HYPOTHESIS:
                wm[rule.consequent] = contribution
            changed = True
    return result


def infer(row: Mapping[str, float], p_model: float | None = None, use_rules: bool = True,
          use_model: bool = True) -> InferenceResult:
    """Integrasi model + aturan.

    CF_model  = 2p - 1                         (bukti dari model; netral bila p = 0,5)
    CF_aturan = combine_all(CF kontribusi aturan yang menyangkut hipotesis `layak`)
    CF_akhir  = combine_cf(CF_model, CF_aturan)  (rumus MYCIN yang sama)
    Keputusan : CF_akhir >= 0,30 -> Layak dipertimbangkan; <= -0,30 -> Belum layak; selain itu
                Perlu pertimbangan tambahan.

    `use_rules` / `use_model` dipakai untuk uji ablasi (hanya model, hanya aturan).
    """
    result = forward_chain(extract_facts(row))
    contribs = [clamp_cf(f.cf_contribution) for f in result.fired if f.consequent == HYPOTHESIS]
    result.cf_rules = combine_all(contribs) if use_rules else 0.0
    result.p_model = p_model
    result.cf_model = cf_from_probability(p_model) if (use_model and p_model is not None) else 0.0
    result.cf_final = combine_cf(result.cf_model, result.cf_rules)
    result.decision = decide(result.cf_final)
    return result


def rules_table() -> list[dict]:
    """Daftar aturan sebagai list dict (untuk tabel README/paper)."""
    return [{"Kode": r.code, "IF": r.antecedent_text(), "THEN": r.consequent, "CF": r.cf,
             "Jenis": r.kind, "Keterangan": r.description} for r in RULES]
