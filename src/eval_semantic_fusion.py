"""Test zero-download semantic label-prototype similarity + supervised embedding fusion on CV and Val ONLY."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.config import MODELS_DIR, PROJECT_ROOT, RANDOM_SEED, TRAIN_SPLIT_FILE, VAL_SPLIT_FILE
from src.preprocessing import build_input_text
from src.semantic_model import encode_texts


def softmax(x: np.ndarray, temp: float = 0.05) -> np.ndarray:
    z = (x - x.max(axis=1, keepdims=True)) / temp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    train_df = pd.read_csv(TRAIN_SPLIT_FILE)
    val_df = pd.read_csv(VAL_SPLIT_FILE)
    labels = sorted(train_df["category"].unique().tolist())

    u_tr = train_df.drop_duplicates("title_norm").reset_index(drop=True)
    u_va = val_df.drop_duplicates("title_norm").reset_index(drop=True)
    va_map = val_df["title_norm"].map(u_va.reset_index().set_index("title_norm")["index"]).to_numpy()

    minilm_dir = str((MODELS_DIR / "encoders" / "all-MiniLM-L6-v2").relative_to(PROJECT_ROOT))
    bge_dir = str((MODELS_DIR / "encoders" / "bge-small-en-v1.5").relative_to(PROJECT_ROOT))

    # Pure official category-name descriptions (zero hand-crafted per-item rules!)
    label_texts = [f"E-commerce product category: {lbl}" for lbl in labels]
    label_plain = list(labels)

    for enc_name, enc_dir, pooling in (
        ("MiniLM-L6-v2", minilm_dir, "mean"),
        ("BGE-Small-EN-v1.5", bge_dir, "cls"),
    ):
        print(f"\n=== {enc_name} ===")
        E_lbl_plain = encode_texts(label_plain, enc_dir, pooling=pooling)
        E_lbl_pref = encode_texts(label_texts, enc_dir, pooling=pooling)

        for mode in ("title_only", "title_plus_description"):
            tr_t = build_input_text(u_tr["product_title_clean"], u_tr["description_clean"], mode=mode)
            va_t = build_input_text(u_va["product_title_clean"], u_va["description_clean"], mode=mode)
            X_tr = encode_texts(tr_t, enc_dir, pooling=pooling)
            X_va = encode_texts(va_t, enc_dir, pooling=pooling)

            # A. Pure zero-shot cosine similarity to exact official category names
            sim_plain_va = X_va @ E_lbl_plain.T
            sim_pref_va = X_va @ E_lbl_pref.T
            p_plain = np.array([labels[i] for i in sim_plain_va.argmax(axis=1)])[va_map]
            p_pref = np.array([labels[i] for i in sim_pref_va.argmax(axis=1)])[va_map]
            print(f"  {mode:22s} | ZS plain : Val={accuracy_score(val_df['category'], p_plain)*100:5.2f}% | MF1={f1_score(val_df['category'], p_plain, average='macro'):.4f}")
            print(f"  {mode:22s} | ZS prefix: Val={accuracy_score(val_df['category'], p_pref)*100:5.2f}% | MF1={f1_score(val_df['category'], p_pref, average='macro'):.4f}")

            # B. Zero-leakage hybrid: fuse supervised LR (fit on train) + label cosine similarity (weight chosen on train-only CV!)
            cv = StratifiedGroupKFold(n_splits=6)
            sim_tr_pref = X_tr @ E_lbl_pref.T
            # Precompute out-of-fold LR probs on train
            y_tr_arr = u_tr["category"].to_numpy()
            oof_lr = np.zeros((len(u_tr), len(labels)), dtype=np.float32)
            for tr_i, ho_i in cv.split(X_tr, y_tr_arr, u_tr["family_id"]):
                clf = LogisticRegression(C=2.0, max_iter=2000, random_state=RANDOM_SEED)
                clf.fit(X_tr[tr_i], y_tr_arr[tr_i])
                oof_lr[ho_i] = clf.predict_proba(X_tr[ho_i])

            best_cv = -1.0
            best_cfg = (0.5, 0.08)
            for temp in (0.04, 0.06, 0.08, 0.12):
                p_zs_tr = softmax(sim_tr_pref, temp=temp)
                for alpha in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
                    p_mix = alpha * oof_lr + (1.0 - alpha) * p_zs_tr
                    preds = np.array([labels[i] for i in p_mix.argmax(axis=1)])
                    sc = accuracy_score(y_tr_arr, preds)
                    if sc > best_cv:
                        best_cv = sc
                        best_cfg = (alpha, temp)

            alpha, temp = best_cfg
            clf_full = LogisticRegression(C=2.0, max_iter=2000, random_state=RANDOM_SEED)
            clf_full.fit(X_tr, y_tr_arr)
            p_lr_va = clf_full.predict_proba(X_va)
            p_zs_va = softmax(sim_pref_va, temp=temp)
            p_mix_va = alpha * p_lr_va + (1.0 - alpha) * p_zs_va
            preds_va = np.array([labels[i] for i in p_mix_va.argmax(axis=1)])[va_map]
            print(
                f"  {mode:22s} | Hybrid   : CV={best_cv*100:5.2f}% (a={alpha}, T={temp}) "
                f"| Val={accuracy_score(val_df['category'], preds_va)*100:5.2f}% | MF1={f1_score(val_df['category'], preds_va, average='macro'):.4f}"
            )

    # Also test BOTH encoders averaged (MiniLM + BGE) with label-prototype fusion!
    print("\n=== ENSEMBLE: MiniLM + BGE (ZERO-SHOT & HYBRID) ===")
    E_m_lbl = encode_texts(label_texts, minilm_dir, pooling="mean")
    E_b_lbl = encode_texts(label_texts, bge_dir, pooling="cls")
    for mode in ("title_only", "title_plus_description"):
        tr_t = build_input_text(u_tr["product_title_clean"], u_tr["description_clean"], mode=mode)
        va_t = build_input_text(u_va["product_title_clean"], u_va["description_clean"], mode=mode)
        Xm_tr = encode_texts(tr_t, minilm_dir, pooling="mean")
        Xm_va = encode_texts(va_t, minilm_dir, pooling="mean")
        Xb_tr = encode_texts(tr_t, bge_dir, pooling="cls")
        Xb_va = encode_texts(va_t, bge_dir, pooling="cls")

        sim_tr = 0.5 * (Xm_tr @ E_m_lbl.T) + 0.5 * (Xb_tr @ E_b_lbl.T)
        sim_va = 0.5 * (Xm_va @ E_m_lbl.T) + 0.5 * (Xb_va @ E_b_lbl.T)
        pz_va = np.array([labels[i] for i in sim_va.argmax(axis=1)])[va_map]
        print(f"  {mode:22s} | ENS ZS   : Val={accuracy_score(val_df['category'], pz_va)*100:5.2f}% | MF1={f1_score(val_df['category'], pz_va, average='macro'):.4f}")

        # Pure semantic prototype: mean of (train family embeddings + label embedding) per class!
        X_tr_cat = np.hstack([Xm_tr, Xb_tr])
        X_va_cat = np.hstack([Xm_va, Xb_va])
        y_tr_arr = u_tr["category"].to_numpy()
        cv = StratifiedGroupKFold(n_splits=6)
        oof_lr = np.zeros((len(u_tr), len(labels)), dtype=np.float32)
        for tr_i, ho_i in cv.split(X_tr_cat, y_tr_arr, u_tr["family_id"]):
            clf = LogisticRegression(C=2.0, max_iter=2000, random_state=RANDOM_SEED)
            clf.fit(X_tr_cat[tr_i], y_tr_arr[tr_i])
            oof_lr[ho_i] = clf.predict_proba(X_tr_cat[ho_i])

        best_cv = -1.0
        best_cfg = (0.5, 0.06)
        for temp in (0.04, 0.06, 0.08, 0.12):
            p_zs_tr = softmax(sim_tr, temp=temp)
            for alpha in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
                p_mix = alpha * oof_lr + (1.0 - alpha) * p_zs_tr
                sc = accuracy_score(y_tr_arr, np.array([labels[i] for i in p_mix.argmax(axis=1)]))
                if sc > best_cv:
                    best_cv = sc
                    best_cfg = (alpha, temp)

        alpha, temp = best_cfg
        clf_full = LogisticRegression(C=2.0, max_iter=2000, random_state=RANDOM_SEED).fit(X_tr_cat, y_tr_arr)
        p_mix_va = alpha * clf_full.predict_proba(X_va_cat) + (1.0 - alpha) * softmax(sim_va, temp=temp)
        pv = np.array([labels[i] for i in p_mix_va.argmax(axis=1)])[va_map]
        print(
            f"  {mode:22s} | ENS Hyb  : CV={best_cv*100:5.2f}% (a={alpha}, T={temp}) "
            f"| Val={accuracy_score(val_df['category'], pv)*100:5.2f}% | MF1={f1_score(val_df['category'], pv, average='macro'):.4f}"
        )


if __name__ == "__main__":
    main()
