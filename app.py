"""app.py - Antarmuka Streamlit: prediksi, jejak aturan, audit bias.

Jalankan:  streamlit run app.py   (setelah `python model.py`)
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import model as M
import rules as R

st.set_page_config(page_title="SPK Beasiswa UHO", page_icon="🎓", layout="wide")

LABELS = {
    "ip_kumulatif": "IP kumulatif", "ip_semester": "IP semester",
    "prestasi_akademik": "Jumlah prestasi akademik", "prestasi_non_akademik": "Jumlah prestasi non-akademik",
    "aktif_organisasi": "Aktif organisasi", "status_cuti": "Sedang cuti",
    "penghasilan_ayah_kode": "Kode penghasilan ayah (0-7)", "penghasilan_ibu_kode": "Kode penghasilan ibu (0-7)",
    "pendidikan_ayah_kode": "Kode pendidikan ayah (0-6)", "pendidikan_ibu_kode": "Kode pendidikan ibu (0-6)",
    "ayah_meninggal": "Ayah meninggal", "ibu_meninggal": "Ibu meninggal",
    "orang_tua_menikah": "Orang tua menikah/bersama", "anak_ke": "Anak ke-", "jumlah_saudara": "Jumlah saudara",
}
DECISION_COLOR = {R.LABEL_LAYAK: "green", R.LABEL_PERLU: "orange", R.LABEL_BELUM: "red"}


@st.cache_resource
def get_artifacts():
    return M.load_artifacts()


@st.cache_data
def get_metrics():
    p = M.OUT_DIR / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def get_audit():
    p = M.OUT_DIR / "audit_bias.csv"
    return pd.read_csv(p) if p.exists() else None


st.title("🎓 Sistem Pendukung Keputusan Beasiswa UHO")
st.caption("Logistic Regression / AdaBoost + Forward Chaining + Certainty Factor")

try:
    pipe, meta = get_artifacts()
except FileNotFoundError:
    st.error("Model belum ada. Jalankan `python model.py` terlebih dahulu.")
    st.stop()

tab_pred, tab_audit, tab_eval, tab_about = st.tabs(["Prediksi", "Audit bias", "Evaluasi model", "Tentang"])

# ---------------------------------------------------------------- Prediksi
with tab_pred:
    st.subheader("Data mahasiswa")
    with st.form("form"):
        c1, c2, c3 = st.columns(3)
        v: dict = {}
        with c1:
            st.markdown("**Akademik & aktivitas**")
            v["ip_kumulatif"] = st.number_input(LABELS["ip_kumulatif"], 0.0, 4.0, 3.25, 0.01)
            v["ip_semester"] = st.number_input(LABELS["ip_semester"], 0.0, 4.0, 3.25, 0.01)
            v["prestasi_akademik"] = st.number_input(LABELS["prestasi_akademik"], 0, 20, 0)
            v["prestasi_non_akademik"] = st.number_input(LABELS["prestasi_non_akademik"], 0, 20, 0)
            v["aktif_organisasi"] = int(st.checkbox(LABELS["aktif_organisasi"]))
            v["status_cuti"] = int(st.checkbox(LABELS["status_cuti"]))
        with c2:
            st.markdown("**Ekonomi & pendidikan orang tua**")
            v["penghasilan_ayah_kode"] = st.number_input(LABELS["penghasilan_ayah_kode"], 0, 7, 3)
            v["penghasilan_ibu_kode"] = st.number_input(LABELS["penghasilan_ibu_kode"], 0, 7, 2)
            v["pendidikan_ayah_kode"] = st.number_input(LABELS["pendidikan_ayah_kode"], 0, 6, 3)
            v["pendidikan_ibu_kode"] = st.number_input(LABELS["pendidikan_ibu_kode"], 0, 6, 3)
        with c3:
            st.markdown("**Keluarga**")
            v["ayah_meninggal"] = int(st.checkbox(LABELS["ayah_meninggal"]))
            v["ibu_meninggal"] = int(st.checkbox(LABELS["ibu_meninggal"]))
            v["orang_tua_menikah"] = int(st.checkbox(LABELS["orang_tua_menikah"], value=True))
            v["anak_ke"] = st.number_input(LABELS["anak_ke"], 1, 15, 2)
            v["jumlah_saudara"] = st.number_input(LABELS["jumlah_saudara"], 0, 15, 3)
        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        row = {k: float(x) for k, x in v.items()}
        p = float(pipe.predict_proba(pd.DataFrame([row])[M.FEATURES])[0, 1])
        res = R.infer(row, p_model=p)

        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilitas penerima (model)", f"{p:.1%}")
        m2.metric("CF akhir (model + aturan)", f"{res.cf_final:+.3f}")
        m3.markdown(f"**Keputusan akhir**\n\n### :{DECISION_COLOR[res.decision]}[{res.decision}]")
        st.caption(f"Model: {meta['best_model']}. Probabilitas berasal dari model dengan bobot kelas seimbang, sehingga "
                   "bukan peluang absolut di populasi (penerima hanya ±13% dari data).")

        st.markdown("#### Faktor yang paling memengaruhi prediksi")
        expl = M.explain_prediction(pipe, row, meta["train_median"], top_k=5)
        expl_show = expl.assign(fitur=expl["fitur"].map(LABELS)).rename(columns={
            "fitur": "Fitur", "nilai_mahasiswa": "Nilai", "nilai_rujukan": "Nilai rujukan (median data latih)",
            "pengaruh_pp": "Pengaruh (poin persen)"})
        st.dataframe(expl_show.style.format({"Pengaruh (poin persen)": "{:+.1f}"}), hide_index=True,
                     width="stretch")
        st.caption("Pengaruh = selisih probabilitas bila fitur itu diganti nilai rujukan. Positif berarti nilai "
                   "mahasiswa menaikkan probabilitas dibanding nilai rujukan. Ini penjelasan asosiatif model, bukan "
                   "hubungan sebab-akibat.")

        st.markdown("#### Jejak aturan")
        a, b, c = st.columns(3)
        a.metric("CF model (2p − 1)", f"{res.cf_model:+.3f}")
        b.metric("CF aturan (gabungan)", f"{res.cf_rules:+.3f}")
        c.metric("CF akhir", f"{res.cf_final:+.3f}")
        if res.fired:
            trace = pd.DataFrame([{
                "Putaran": f.iteration, "Aturan": f.code, "IF": f.antecedent, "THEN": f.consequent,
                "CF aturan": f.cf_rule, "CF anteseden": f.cf_antecedent, "CF kontribusi": f.cf_contribution,
                "Keterangan": f.description} for f in res.fired])
            st.dataframe(trace.style.format({"CF aturan": "{:+.2f}", "CF anteseden": "{:.2f}",
                                             "CF kontribusi": "{:+.3f}"}), hide_index=True, width="stretch")
        else:
            st.info("Tidak ada aturan yang aktif; keputusan sepenuhnya ditentukan oleh CF model.")
        st.markdown("**Fakta awal:** " + (", ".join(sorted(res.facts_initial)) or "-"))
        derived = sorted(set(res.facts_final) - set(res.facts_initial))
        st.markdown("**Fakta turunan (hasil forward chaining):** " +
                    (", ".join(f"{d} (CF {res.facts_final[d]:.2f})" for d in derived) or "-"))
        with st.expander("Cara integrasi model dan aturan"):
            st.markdown(
                "1. Model memberi probabilitas *p*; diubah menjadi bukti **CF_model = 2p − 1** (p = 0,5 netral).\n"
                "2. Forward chaining mengaktifkan aturan; kontribusi tiap aturan = **CF aturan × min(CF anteseden)**. "
                "Aturan pelemah memiliki CF negatif.\n"
                "3. Semua bukti digabung dengan rumus MYCIN: dua CF ≥ 0 → CF1 + CF2(1 − CF1); dua CF ≤ 0 → "
                "CF1 + CF2(1 + CF1); beda tanda → (CF1 + CF2) / (1 − min(|CF1|, |CF2|)).\n"
                f"4. Keputusan: CF akhir ≥ {R.DECISION_LAYAK:+.2f} → *{R.LABEL_LAYAK}*; ≤ {R.DECISION_BELUM:+.2f} → "
                f"*{R.LABEL_BELUM}*; selain itu → *{R.LABEL_PERLU}*.\n\n"
                "Nilai CF dan ambang adalah usulan penulis, belum divalidasi terhadap kriteria resmi.")

# ---------------------------------------------------------------- Audit
with tab_audit:
    st.subheader("Audit bias (agregat kelompok)")
    st.caption("Atribut ini tidak dipakai sebagai fitur model. Prediksi berasal dari validasi silang out-of-fold "
               "(tiap mahasiswa diprediksi model yang tidak melihat datanya). Hanya agregat kelompok yang ditampilkan.")
    audit = get_audit()
    if audit is None:
        st.info("Jalankan `python model.py` untuk menghasilkan audit.")
    else:
        for attr in audit["atribut"].unique():
            sub = audit[audit["atribut"] == attr].set_index("kelompok")
            st.markdown(f"**{attr}**")
            st.bar_chart(sub[["pct_layak_dipertimbangkan", "pct_perlu_pertimbangan", "pct_belum_layak"]]
                         .rename(columns={"pct_layak_dipertimbangkan": R.LABEL_LAYAK,
                                          "pct_perlu_pertimbangan": R.LABEL_PERLU,
                                          "pct_belum_layak": R.LABEL_BELUM}))
            show = sub[["n", "penerima_aktual", "rate_penerima_aktual", "rate_prediksi_positif", "recall_penerima",
                        "catatan"]].rename(columns={
                "n": "N", "penerima_aktual": "Penerima aktual", "rate_penerima_aktual": "Rate penerima aktual",
                "rate_prediksi_positif": "Rate prediksi positif", "recall_penerima": "Recall penerima",
                "catatan": "Catatan"})
            st.dataframe(show.style.format({"Rate penerima aktual": "{:.1%}", "Rate prediksi positif": "{:.1%}",
                                            "Recall penerima": "{:.1%}"}, na_rep="-"), width="stretch")
            big = sub[sub["catatan"] == ""]
            if len(big) >= 2:
                gap = big["rate_prediksi_positif"].max() - big["rate_prediksi_positif"].min()
                st.caption(f"Selisih rate prediksi positif antar kelompok berukuran memadai: {gap:.1%} "
                           f"({big['rate_prediksi_positif'].idxmin()} → {big['rate_prediksi_positif'].idxmax()}). "
                           "Selisih tidak otomatis berarti diskriminasi, karena rate penerima aktual juga berbeda.")
        st.info("Kelompok kecil memiliki ketidakpastian besar. Audit ini deskriptif dan belum merupakan uji statistik.")

# ---------------------------------------------------------------- Evaluasi
with tab_eval:
    st.subheader("Evaluasi model (data uji)")
    mt = get_metrics()
    if mt is None:
        st.info("Jalankan `python model.py` untuk menghasilkan metrik.")
    else:
        rows = []
        for name, r in mt["models"].items():
            t = r["test"]
            rows.append({"Model": name, "Accuracy": t["accuracy"], "Precision": t["precision"], "Recall": t["recall"],
                         "F1": t["f1"], "ROC-AUC": t["roc_auc"],
                         "CV F1 (mean±SD)": f"{r['cv_5fold_train']['f1']['mean']:.3f} ± {r['cv_5fold_train']['f1']['std']:.3f}"})
        st.dataframe(pd.DataFrame(rows).style.format({k: "{:.3f}" for k in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}),
                     hide_index=True, width="stretch")
        st.caption(f"Model terbaik berdasarkan CV F1 (bukan data uji): {mt['model_terbaik']}. "
                   f"Data uji: {mt['meta']['n_test']} mahasiswa, {mt['meta']['penerima_test']} penerima.")
        c1, c2 = st.columns(2)
        c1.image(str(M.OUT_DIR / "confusion_matrix.png"))
        c2.image(str(M.OUT_DIR / "roc_curve.png"))
        st.image(str(M.OUT_DIR / "architecture.png"), caption="Arsitektur sistem")

# ---------------------------------------------------------------- Tentang
with tab_about:
    st.subheader("Aturan forward chaining")
    st.dataframe(pd.DataFrame(R.rules_table()), hide_index=True, width="stretch")
    st.markdown(
        "- Fitur model: 15 variabel akademik, prestasi, ekonomi, dan keluarga. ID dan atribut sensitif "
        "(jenis kelamin, agama, kabupaten) **tidak** dipakai.\n"
        "- Kode penghasilan diasumsikan naik seiring penghasilan; ambang \"rendah\" ada di `rules.THRESHOLDS`.\n"
        "- Sistem ini alat bantu; periksa dan verifikasi sebelum keputusan final.")
