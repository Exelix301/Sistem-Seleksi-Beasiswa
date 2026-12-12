"""model.py - Pemeriksaan data, praproses, pelatihan Logistic Regression & AdaBoost, evaluasi, penyimpanan.

Jalankan:  python model.py
Semua angka yang dilaporkan (metrik, CV, audit) ditulis ke folder outputs/ oleh skrip ini.
Berkas ini juga berisi fungsi bantu yang diimpor oleh app.py (muat model, penjelasan prediksi).
"""
from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             make_scorer, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,  # noqa: E402
                                     train_test_split)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

import rules as R  # noqa: E402

# --------------------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset_beasiswa_model.csv"
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
SEED = 42
TEST_SIZE = 0.30      # 70:30 agar data uji memuat cukup penerima (kelas minoritas)
N_FOLDS = 5

ID_COL = "id_mahasiswa"
TARGET = "label_mendapat_beasiswa"
FEATURES = [
    "ip_kumulatif", "ip_semester", "prestasi_akademik", "prestasi_non_akademik",
    "aktif_organisasi", "status_cuti", "penghasilan_ayah_kode", "penghasilan_ibu_kode",
    "pendidikan_ayah_kode", "pendidikan_ibu_kode", "ayah_meninggal", "ibu_meninggal",
    "orang_tua_menikah", "anak_ke", "jumlah_saudara",
]
AUDIT_COLS = ["audit_jenis_kelamin", "audit_agama", "audit_kabupaten_asal"]
INSPECT_ONLY_COLS = ["angkatan", "usia", "jumlah_sks_diambil"]   # hanya diperiksa, bukan fitur
AUDIT_ONLY_ALIASES = ["kabupaten_asal"]                          # hanya untuk audit bias, bukan fitur

BINARY = ["aktif_organisasi", "status_cuti", "ayah_meninggal", "ibu_meninggal", "orang_tua_menikah"]
VALID_RANGES = {
    "ip_kumulatif": (0, 4), "ip_semester": (0, 4),
    "prestasi_akademik": (0, np.inf), "prestasi_non_akademik": (0, np.inf),
    "penghasilan_ayah_kode": (0, 7), "penghasilan_ibu_kode": (0, 7),
    "pendidikan_ayah_kode": (0, 6), "pendidikan_ibu_kode": (0, 6),
    "anak_ke": (1, np.inf), "jumlah_saudara": (0, np.inf),
}

# Kebocoran/proksi: tidak boleh pernah masuk fitur
assert not set(FEATURES) & ({ID_COL, TARGET} | set(AUDIT_COLS) | set(INSPECT_ONLY_COLS) | set(AUDIT_ONLY_ALIASES)), \
    "Fitur memuat kolom terlarang"


# --------------------------------------------------------------------------------------
# 1. Pemuatan dan validasi data
# --------------------------------------------------------------------------------------
def load_and_validate(path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Muat CSV, periksa kualitas data, dan laporkan semua baris yang dikeluarkan.

    Kebijakan: nilai kosong pada fitur TIDAK menghapus baris (diimputasi median di dalam pipeline,
    hanya dari data latih). Baris dikeluarkan hanya bila (a) id duplikat (salinan kedua dst.),
    (b) target kosong/bukan 0-1, atau (c) nilai fitur di luar rentang yang sah. Semuanya dicatat.
    """
    df = pd.read_csv(path)
    report: dict = {"berkas": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)}
    needed = [ID_COL, TARGET, *FEATURES, *AUDIT_COLS]
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_cols}")

    report["jumlah_baris_awal"] = int(len(df))
    report["jumlah_kolom"] = int(df.shape[1])
    report["tipe_data"] = {c: str(t) for c, t in df.dtypes.items()}
    report["kolom_tambahan_hanya_pemeriksaan"] = [c for c in INSPECT_ONLY_COLS if c in df.columns]
    report["kolom_tambahan_hanya_audit"] = [c for c in AUDIT_ONLY_ALIASES if c in df.columns]

    # tipe numerik: paksa ke angka, nilai yang gagal dicatat sebagai kosong
    for c in FEATURES + [TARGET]:
        before_na = int(df[c].isna().sum())
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if int(df[c].isna().sum()) > before_na:
            report.setdefault("nilai_bukan_angka_dijadikan_kosong", {})[c] = int(df[c].isna().sum()) - before_na

    report["missing_per_kolom"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    report["duplikat_id"] = int(df[ID_COL].duplicated().sum())
    report["duplikat_baris_penuh"] = int(df.duplicated().sum())
    report["duplikat_baris_tanpa_id_(dilaporkan_saja)"] = int(df.drop(columns=[ID_COL]).duplicated().sum())

    removed: list[dict] = []

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal df
        for _id in df.loc[mask, ID_COL].tolist():
            removed.append({"id_mahasiswa": _id, "alasan": reason})
        df = df.loc[~mask].copy()

    drop(df[ID_COL].duplicated(keep="first"), "id duplikat (salinan kedua dst.)")
    drop(df[TARGET].isna() | ~df[TARGET].isin([0, 1]), "target kosong atau bukan 0/1")
    for c, (lo, hi) in VALID_RANGES.items():
        drop(df[c].notna() & ((df[c] < lo) | (df[c] > hi)), f"{c} di luar rentang {lo}-{hi}")
    for c in BINARY:
        drop(df[c].notna() & ~df[c].isin([0, 1]), f"{c} bukan 0/1")

    # peringatan logika (tidak menghapus baris)
    report["peringatan_anak_ke_melebihi_saudara_plus_1"] = int((df["anak_ke"] > df["jumlah_saudara"] + 1).sum())
    report["baris_dikeluarkan"] = removed
    report["jumlah_baris_akhir"] = int(len(df))

    vc = df[TARGET].value_counts().sort_index()
    n_pos, n_neg = int(vc.get(1, 0)), int(vc.get(0, 0))
    report["distribusi_target"] = {"0_bukan_penerima": n_neg, "1_penerima": n_pos,
                                   "proporsi_penerima": round(n_pos / len(df), 4)}
    report["rasio_ketidakseimbangan_(mayoritas:minoritas)"] = round(n_neg / max(n_pos, 1), 2)
    report["akurasi_baseline_tebak_mayoritas"] = round(n_neg / len(df), 4)
    report["catatan_ketidakseimbangan"] = (
        "Kelas penerima minoritas; akurasi menyesatkan sehingga model dipilih berdasarkan F1 kelas penerima "
        "dan memakai class_weight='balanced'.")
    report["statistik_deskriptif_fitur"] = df[FEATURES].describe().T.round(4).to_dict(orient="index")
    for c in report["kolom_tambahan_hanya_pemeriksaan"]:
        report.setdefault("ringkasan_kolom_pemeriksaan", {})[c] = df[c].describe().round(3).to_dict()
    return df.reset_index(drop=True), report


# --------------------------------------------------------------------------------------
# 2. Pipeline dan pencarian hyperparameter
# --------------------------------------------------------------------------------------
def make_logreg_pipeline() -> Pipeline:
    """Imputasi median -> StandardScaler -> Logistic Regression (L2, bobot kelas seimbang).

    Scaling diperlukan agar regularisasi L2 memperlakukan fitur berskala beda secara setara dan
    koefisien dapat dibandingkan. Imputer/scaler hanya di-fit pada lipatan latih (tanpa kebocoran).
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED)),
    ])


def make_adaboost_pipeline() -> Pipeline:
    """Imputasi median -> AdaBoost dengan pohon keputusan dangkal sebagai weak learner.

    Pohon keputusan tidak sensitif terhadap skala fitur, jadi scaling tidak dipakai. Bobot kelas seimbang
    pada pohon menangani ketidakseimbangan kelas. Pohon dangkal (kedalaman 1-3) menjaga weak learner tetap
    lemah; learning_rate kecil + estimator banyak umumnya lebih tahan overfitting pada data kecil.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            random_state=SEED)),
    ])


PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": np.logspace(-3, 3, 13).tolist()},
    "AdaBoost": {
        "clf__n_estimators": [25, 50, 100, 200],
        "clf__learning_rate": [0.1, 0.5, 1.0],
        "clf__estimator__max_depth": [1, 2, 3],
    },
}
PIPELINES = {"Logistic Regression": make_logreg_pipeline, "AdaBoost": make_adaboost_pipeline}

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def run_grid_search(name: str, X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    gs = GridSearchCV(PIPELINES[name](), PARAM_GRIDS[name], scoring=SCORING, refit="f1", cv=cv,
                      n_jobs=1, return_train_score=False)
    gs.fit(X_train, y_train)
    return gs


def cv_results_frame(name: str, gs: GridSearchCV) -> pd.DataFrame:
    res = pd.DataFrame(gs.cv_results_)
    keep = [c for c in res.columns if c.startswith(("mean_test_", "std_test_", "split"))] + ["rank_test_f1"]
    keep = [c for c in keep if "time" not in c]
    out = res[keep].copy()
    out.insert(0, "params", [json.dumps(p, sort_keys=True) for p in res["params"]])
    out.insert(0, "model", name)
    out["terpilih"] = out["rank_test_f1"] == 1
    return out.sort_values(["rank_test_f1"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 3. Evaluasi
# --------------------------------------------------------------------------------------
def metrics_at(y_true, y_pred, y_proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y_true, y_proba, n_boot: int = 1000, seed: int = SEED) -> dict:
    """Interval persentil 95% (bootstrap) untuk menunjukkan ketidakpastian pada data uji kecil."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    vals: dict[str, list[float]] = {"precision": [], "recall": [], "f1": [], "roc_auc": []}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_proba[idx]
        if yt.min() == yt.max():
            continue
        pred = (yp >= 0.5).astype(int)
        vals["precision"].append(precision_score(yt, pred, zero_division=0))
        vals["recall"].append(recall_score(yt, pred, zero_division=0))
        vals["f1"].append(f1_score(yt, pred, zero_division=0))
        vals["roc_auc"].append(roc_auc_score(yt, yp))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()} | \
           {"n_bootstrap_valid": len(vals["f1"])}


def hybrid_decisions(X: pd.DataFrame, proba: np.ndarray, use_rules=True, use_model=True) -> pd.DataFrame:
    rows = []
    for (_, r), p in zip(X.iterrows(), proba):
        res = R.infer(r.to_dict(), p_model=float(p), use_rules=use_rules, use_model=use_model)
        rows.append({"p_model": float(p), "cf_model": res.cf_model, "cf_rules": res.cf_rules,
                     "cf_final": res.cf_final, "keputusan": res.decision,
                     "aturan_aktif": ",".join(f.code for f in res.fired)})
    return pd.DataFrame(rows, index=X.index)


def summarize_decisions(dec: pd.DataFrame, y: pd.Series) -> dict:
    """Ringkasan keputusan akhir terhadap label asli (deskriptif)."""
    out: dict = {"jumlah_per_keputusan": {}, "penerima_asli_per_keputusan": {}}
    for lab in (R.LABEL_LAYAK, R.LABEL_PERLU, R.LABEL_BELUM):
        m = dec["keputusan"] == lab
        out["jumlah_per_keputusan"][lab] = int(m.sum())
        out["penerima_asli_per_keputusan"][lab] = int(y[m].sum())
    for key, positives in (("layak_saja_sebagai_positif", {R.LABEL_LAYAK}),
                           ("layak_atau_perlu_sebagai_positif", {R.LABEL_LAYAK, R.LABEL_PERLU})):
        pred = dec["keputusan"].isin(positives).astype(int)
        out[key] = {"precision": float(precision_score(y, pred, zero_division=0)),
                    "recall": float(recall_score(y, pred, zero_division=0)),
                    "f1": float(f1_score(y, pred, zero_division=0))}
    return out


# --------------------------------------------------------------------------------------
# 4. Grafik
# --------------------------------------------------------------------------------------
def plot_confusion_matrices(results: dict, best: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.8))
    for ax, (name, r) in zip(np.atleast_1d(axes), results.items()):
        cm = r["test"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=15,
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Bukan penerima", "Penerima"])
        ax.set_yticks([0, 1], ["Bukan penerima", "Penerima"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(name + (" (terpilih)" if name == best else ""), fontsize=11)
    fig.suptitle("Confusion matrix pada data uji (ambang probabilitas 0,5)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc(curves: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Acak (AUC = 0,500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Kurva ROC pada data uji")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    lr = imp[imp["model"] == "Logistic Regression"].sort_values("nilai")
    axes[0].barh(lr["fitur"], lr["nilai"], color=np.where(lr["nilai"] >= 0, "#2a6f97", "#c1553b"))
    axes[0].set_title("Logistic Regression: koefisien (fitur terstandarisasi)", fontsize=10)
    axes[0].axvline(0, color="k", lw=0.8)
    ab = imp[imp["model"] == "AdaBoost"].sort_values("nilai")
    axes[1].barh(ab["fitur"], ab["nilai"], color="#2a6f97")
    axes[1].set_title("AdaBoost: feature importance", fontsize=10)
    fig.suptitle("Bobot fitur (asosiasi dalam model, bukan sebab-akibat)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_architecture(path: Path, best: str) -> None:
    """Diagram arsitektur sistem: alur data, dua model, forward chaining, certainty factor, UI."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    colors = {"data": "#e8eef4", "model": "#dcebd5", "rule": "#fbe8c9", "out": "#f3d9d9", "ui": "#e4dcf0"}

    def box(x, y, w, h, text, kind, fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=colors[kind], ec="#444", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", wrap=True)

    def arrow(p1, p2, text=None, rad=0.0):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333",
                                     connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.12, text, fontsize=7.5, ha="center", color="#222")

    # Lapisan pelatihan
    ax.text(0.1, 6.95, "A. Pelatihan model (offline: model.py)", fontsize=10, fontweight="bold")
    box(0.1, 5.55, 2.1, 1.1, "Dataset CSV\n(582 mahasiswa, anonim)", "data")
    box(2.65, 5.55, 2.4, 1.1, "Validasi & praproses\ncek missing/duplikat/rentang\nbuang id & kolom audit_*", "data")
    box(5.5, 5.55, 2.1, 1.1, "Stratified split\n70% latih / 30% uji\nrandom_state=42", "data")
    box(8.05, 6.0, 2.5, 0.8, "Pipeline 1: Imputer →\nStandardScaler → Logistic Regression", "model", 8)
    box(8.05, 5.0, 2.5, 0.8, "Pipeline 2: Imputer →\nAdaBoost (pohon dangkal)", "model", 8)
    box(10.95, 5.45, 2.0, 1.3, "GridSearchCV\nStratified 5-fold\nskor: F1 kelas penerima", "model")
    box(10.95, 3.95, 2.0, 1.0, f"Model terbaik\n(CV F1)\n= {best}", "model", 8.5, True)
    box(8.05, 3.95, 2.5, 0.8, "Evaluasi data uji:\nconfusion matrix, acc, P, R,\nF1, ROC-AUC", "model", 8)
    arrow((2.2, 6.1), (2.65, 6.1))
    arrow((5.05, 6.1), (5.5, 6.1))
    arrow((7.6, 6.2), (8.05, 6.4))
    arrow((7.6, 5.9), (8.05, 5.4))
    arrow((10.55, 6.4), (10.95, 6.2))
    arrow((10.55, 5.4), (10.95, 5.9))
    arrow((11.95, 5.45), (11.95, 4.95))
    arrow((10.95, 4.45), (10.55, 4.35))

    # Lapisan inferensi
    ax.text(0.1, 3.55, "B. Inferensi satu mahasiswa (online: app.py)", fontsize=10, fontweight="bold")
    box(0.1, 2.15, 2.0, 1.1, "Input form\n15 fitur\n(tanpa atribut sensitif)", "ui")
    box(2.65, 2.55, 2.5, 0.8, f"Model terbaik ({best})\n(dimuat dari joblib)\n→ P(penerima) = p", "model")
    box(5.7, 2.55, 2.3, 0.8, "CF model\nCF_m = 2p − 1", "rule")
    box(2.65, 1.2, 2.5, 0.9, "Ekstraksi fakta\n(IPK tinggi, ekonomi rendah, ...)", "rule", 8.5)
    box(5.7, 1.2, 2.3, 0.9, "Forward chaining\naturan D1–D2, R1–R10\n(fakta turunan → aturan lanjut)", "rule", 8)
    box(8.5, 1.2, 2.0, 0.9, "CF aturan\nCF = CF_aturan ×\nmin(CF anteseden)", "rule", 8)
    box(8.5, 2.45, 2.0, 1.0, "Kombinasi CF\n(MYCIN, mendukung\n& melemahkan)", "rule", 8.5, True)
    box(10.95, 2.0, 2.0, 1.4, "Keputusan akhir\nLayak dipertimbangkan /\nPerlu pertimbangan tambahan /\nBelum layak", "out", 8, True)
    box(10.95, 0.45, 2.0, 1.2, "Streamlit: probabilitas,\nfaktor berpengaruh,\njejak aturan, catatan\n'alat bantu'", "ui", 8)
    arrow((2.1, 2.9), (2.65, 2.95))
    arrow((2.1, 2.5), (2.65, 1.75))
    arrow((5.15, 2.95), (5.7, 2.95))
    arrow((5.15, 1.65), (5.7, 1.65))
    arrow((8.0, 1.65), (8.5, 1.65))
    arrow((8.0, 2.95), (8.5, 2.95))
    arrow((9.5, 2.1), (9.5, 2.45))
    arrow((10.5, 2.95), (10.95, 2.8))
    arrow((11.95, 2.0), (11.95, 1.65))

    # Audit bias
    ax.text(0.1, 0.95, "C. Audit bias (terpisah dari model)", fontsize=10, fontweight="bold")
    box(0.1, 0.1, 5.2, 0.7, "Kolom audit_* (jenis kelamin, agama, kabupaten) → hanya untuk membandingkan prediksi\n"
                            "antar kelompok (prediksi out-of-fold); tidak masuk fitur", "data", 8)
    arrow((5.3, 0.45), (10.95, 0.8), None, rad=-0.05)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 5. Audit bias (agregat saja)
# --------------------------------------------------------------------------------------
def build_audit(df: pd.DataFrame, best_estimator: Pipeline) -> pd.DataFrame:
    """Prediksi out-of-fold untuk seluruh data (setiap baris diprediksi oleh model yang tidak melihatnya),
    lalu diringkas per kelompok atribut sensitif. Hanya agregat; tidak ada data per individu yang disimpan."""
    X, y = df[FEATURES], df[TARGET]
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    proba = cross_val_predict(clone(best_estimator), X, y, cv=cv, method="predict_proba")[:, 1]
    dec = hybrid_decisions(X, proba)
    work = pd.concat([df[AUDIT_COLS + [TARGET]], dec], axis=1)
    work["pred_positif"] = (work["p_model"] >= 0.5).astype(int)
    rows = []
    labels = {"audit_jenis_kelamin": "Jenis kelamin", "audit_agama": "Agama", "audit_kabupaten_asal": "Kabupaten asal"}
    for col, nice in labels.items():
        for grp, g in work.groupby(col):
            n_pos = int(g[TARGET].sum())
            rows.append({
                "atribut": nice, "kelompok": grp, "n": int(len(g)), "penerima_aktual": n_pos,
                "rate_penerima_aktual": n_pos / len(g),
                "rata_prob_model": float(g["p_model"].mean()),
                "rate_prediksi_positif": float(g["pred_positif"].mean()),
                "recall_penerima": float(g.loc[g[TARGET] == 1, "pred_positif"].mean()) if n_pos else np.nan,
                "pct_layak_dipertimbangkan": float((g["keputusan"] == R.LABEL_LAYAK).mean()),
                "pct_perlu_pertimbangan": float((g["keputusan"] == R.LABEL_PERLU).mean()),
                "pct_belum_layak": float((g["keputusan"] == R.LABEL_BELUM).mean()),
                "catatan": "kelompok kecil (n<30 atau penerima<5): tafsirkan hati-hati" if (len(g) < 30 or n_pos < 5) else "",
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 6. Fungsi bantu untuk aplikasi
# --------------------------------------------------------------------------------------
def load_artifacts() -> tuple[Pipeline, dict]:
    pipe = joblib.load(MODEL_DIR / "best_model.joblib")
    meta = json.loads((MODEL_DIR / "model_meta.json").read_text(encoding="utf-8"))
    return pipe, meta


def explain_prediction(pipe: Pipeline, row: dict, reference: dict, top_k: int | None = None) -> pd.DataFrame:
    """Sensitivitas satu-fitur: seberapa jauh probabilitas berubah bila fitur diganti nilai rujukan
    (median data latih). Positif = nilai mahasiswa ini menaikkan probabilitas dibanding nilai rujukan.
    Ini penjelasan asosiatif model, BUKAN klaim sebab-akibat."""
    base = float(pipe.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
    alts = []
    for f in FEATURES:
        a = dict(row)
        a[f] = reference[f]
        alts.append(a)
    p_alt = pipe.predict_proba(pd.DataFrame(alts)[FEATURES])[:, 1]
    out = pd.DataFrame({"fitur": FEATURES, "nilai_mahasiswa": [row[f] for f in FEATURES],
                        "nilai_rujukan": [reference[f] for f in FEATURES],
                        "pengaruh_pp": (base - p_alt) * 100})
    out = out.reindex(out["pengaruh_pp"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out.head(top_k) if top_k else out


# --------------------------------------------------------------------------------------
# 7. Program utama
# --------------------------------------------------------------------------------------
def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    np.random.seed(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    # --- data ---
    df, data_report = load_and_validate()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    data_report["pembagian_data"] = {
        "test_size": TEST_SIZE, "random_state": SEED, "stratified": True,
        "n_latih": int(len(X_tr)), "penerima_latih": int(y_tr.sum()),
        "n_uji": int(len(X_te)), "penerima_uji": int(y_te.sum()),
        "akurasi_baseline_mayoritas_data_uji": round(float((y_te == 0).mean()), 4),
    }
    (OUT_DIR / "data_report.json").write_text(json.dumps(data_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Data: {len(df)} baris, penerima {int(y.sum())} ({y.mean():.1%}); "
          f"latih {len(X_tr)} (penerima {int(y_tr.sum())}), uji {len(X_te)} (penerima {int(y_te.sum())})")

    # --- pelatihan + CV ---
    grids, cv_frames, results = {}, [], {}
    curves, probas = {}, {}
    for name in PIPELINES:
        gs = run_grid_search(name, X_tr, y_tr)
        grids[name] = gs
        cv_frames.append(cv_results_frame(name, gs))
        best = gs.best_estimator_
        idx = gs.best_index_
        cv_summary = {m: {"mean": float(gs.cv_results_[f"mean_test_{m}"][idx]),
                          "std": float(gs.cv_results_[f"std_test_{m}"][idx])} for m in SCORING}
        proba_te = best.predict_proba(X_te)[:, 1]
        pred_te = best.predict(X_te)
        probas[name] = proba_te
        fpr, tpr, _ = roc_curve(y_te, proba_te)
        results[name] = {
            "best_params": {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                            for k, v in gs.best_params_.items()},
            "cv_5fold_train": cv_summary,
            "train": metrics_at(y_tr, best.predict(X_tr), best.predict_proba(X_tr)[:, 1]),
            "test": metrics_at(y_te, pred_te, proba_te),
            "test_bootstrap_ci95": bootstrap_ci(y_te, proba_te),
        }
        curves[name] = (fpr, tpr, results[name]["test"]["roc_auc"])
        print(f"{name:20s} CV F1 = {cv_summary['f1']['mean']:.3f} ± {cv_summary['f1']['std']:.3f} | "
              f"uji: F1={results[name]['test']['f1']:.3f} AUC={results[name]['test']['roc_auc']:.3f} "
              f"| {gs.best_params_}")

    pd.concat(cv_frames).to_csv(OUT_DIR / "cv_results.csv", index=False)

    # --- pemilihan model: hanya berdasar CV (F1, lalu ROC-AUC), BUKAN data uji ---
    best_name = max(results, key=lambda n: (round(results[n]["cv_5fold_train"]["f1"]["mean"], 6),
                                            results[n]["cv_5fold_train"]["roc_auc"]["mean"]))
    best_est = grids[best_name].best_estimator_
    print(f"Model terbaik (berdasar CV F1): {best_name}")

    # --- grafik ---
    plot_confusion_matrices(results, best_name, OUT_DIR / "confusion_matrix.png")
    plot_roc(curves, OUT_DIR / "roc_curve.png")
    plot_architecture(OUT_DIR / "architecture.png", best_name)

    # --- bobot fitur (asosiasi, bukan kausalitas) ---
    lr_clf = grids["Logistic Regression"].best_estimator_.named_steps["clf"]
    ab_clf = grids["AdaBoost"].best_estimator_.named_steps["clf"]
    imp = pd.concat([
        pd.DataFrame({"model": "Logistic Regression", "fitur": FEATURES, "nilai": lr_clf.coef_[0],
                      "jenis": "koefisien (fitur terstandarisasi)", "odds_ratio_per_1sd": np.exp(lr_clf.coef_[0])}),
        pd.DataFrame({"model": "AdaBoost", "fitur": FEATURES, "nilai": ab_clf.feature_importances_,
                      "jenis": "feature_importances_", "odds_ratio_per_1sd": np.nan}),
    ])
    imp.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    plot_importance(imp, OUT_DIR / "feature_importance.png")

    # --- sistem hibrida (model + aturan) pada data uji; ambang keputusan tetap, tidak dituning ---
    hybrid = {}
    for label, kw in (("hibrida_model_dan_aturan", {}), ("hanya_model", {"use_rules": False}),
                      ("hanya_aturan", {"use_model": False})):
        dec = hybrid_decisions(X_te, probas[best_name], **kw)
        hybrid[label] = summarize_decisions(dec, y_te)
        if label == "hibrida_model_dan_aturan":
            dec.assign(label_aktual=y_te.values).to_csv(OUT_DIR / "hybrid_decisions_test.csv", index=False)
    hybrid["catatan"] = ("Ambang keputusan CF (>=0,30 layak; <=-0,30 belum layak) ditetapkan sebelum evaluasi dan tidak "
                         "dituning pada data uji. 'hanya_model' memakai CF=2p-1 saja; 'hanya_aturan' memakai CF aturan saja.")

    # --- audit bias (agregat) ---
    audit = build_audit(df, best_est)
    audit.to_csv(OUT_DIR / "audit_bias.csv", index=False)

    # --- tabel aturan untuk dokumentasi ---
    pd.DataFrame(R.rules_table()).to_csv(OUT_DIR / "rules_table.csv", index=False)

    # --- simpan model + preprocessing ---
    joblib.dump(best_est, MODEL_DIR / "best_model.joblib")
    joblib.dump(best_est[:-1], MODEL_DIR / "preprocessor.joblib")
    meta = {
        "best_model": best_name, "features": FEATURES, "seed": SEED,
        "train_median": X_tr.median().to_dict(),
        "train_min": X_tr.min().to_dict(), "train_max": X_tr.max().to_dict(),
        "thresholds": R.THRESHOLDS,
        "decision_thresholds": {"layak": R.DECISION_LAYAK, "belum": R.DECISION_BELUM},
    }
    (MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    metrics = {
        "meta": {"seed": SEED, "test_size": TEST_SIZE, "cv_folds": N_FOLDS, "n_total": int(len(df)),
                 "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
                 "penerima_train": int(y_tr.sum()), "penerima_test": int(y_te.sum()),
                 "fitur": FEATURES, "kolom_dikeluarkan_dari_fitur": [ID_COL, *AUDIT_COLS],
                 "scoring_seleksi_model": "F1 kelas penerima (refit), tie-break ROC-AUC CV",
                 "versi": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                           "pandas": pd.__version__, "numpy": np.__version__},
                 "ambang_klasifikasi_model": 0.5},
        "model_terbaik": best_name,
        "alasan_pemilihan": "F1 kelas penerima rata-rata CV 5-fold pada data latih (bukan data uji).",
        "models": results,
        "sistem_hibrida_data_uji": hybrid,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Selesai. Keluaran di:", OUT_DIR)


if __name__ == "__main__":
    main()
