"""Fast local-only evaluation of MiniLM+BGE ensemble and DistilBERT-MNLI zero-shot."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import MODELS_DIR, PROJECT_ROOT, RANDOM_SEED, TRAIN_SPLIT_FILE, VAL_SPLIT_FILE
from src.preprocessing import build_input_text
from src.semantic_model import encode_texts


def main() -> None:
    train_df = pd.read_csv(TRAIN_SPLIT_FILE)
    val_df = pd.read_csv(VAL_SPLIT_FILE)
    labels = sorted(train_df["category"].unique().tolist())

    u_tr = train_df.drop_duplicates("title_norm").reset_index(drop=True)
    u_va = val_df.drop_duplicates("title_norm").reset_index(drop=True)
    f_va = val_df.drop_duplicates("family_id").reset_index(drop=True)
    va_map = val_df["title_norm"].map(u_va.reset_index().set_index("title_norm")["index"]).to_numpy()
    f_map = val_df["family_id"].map(f_va.reset_index().set_index("family_id")["index"]).to_numpy()

    minilm_dir = str((MODELS_DIR / "encoders" / "all-MiniLM-L6-v2").relative_to(PROJECT_ROOT))
    bge_dir = str((MODELS_DIR / "encoders" / "bge-small-en-v1.5").relative_to(PROJECT_ROOT))
    cv = StratifiedGroupKFold(n_splits=6)

    print("=== 1. CONCATENATED MiniLM + BGE EMBEDDINGS + LR ===", flush=True)
    emb_probs = {}
    for mode in ("title_only", "title_plus_description"):
        tr_t = build_input_text(u_tr["product_title_clean"], u_tr["description_clean"], mode=mode)
        va_t = build_input_text(u_va["product_title_clean"], u_va["description_clean"], mode=mode)
        X_tr = np.hstack([encode_texts(tr_t, minilm_dir, pooling="mean"), encode_texts(tr_t, bge_dir, pooling="cls")])
        X_va = np.hstack([encode_texts(va_t, minilm_dir, pooling="mean"), encode_texts(va_t, bge_dir, pooling="cls")])
        gs = GridSearchCV(
            LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
            {"C": [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]},
            cv=cv, scoring="accuracy", n_jobs=1,
        )
        gs.fit(X_tr, u_tr["category"], groups=u_tr["family_id"])
        p_va_full = gs.predict_proba(X_va)[va_map]
        pv = np.array([gs.classes_[i] for i in p_va_full.argmax(axis=1)])
        acc = accuracy_score(val_df["category"], pv)
        mf1 = f1_score(val_df["category"], pv, average="macro")
        print(f"  {mode:22s} | CV={gs.best_score_*100:.2f}% | Val={acc*100:.2f}% | MacroF1={mf1:.4f} | {gs.best_params_}", flush=True)
        emb_probs[mode] = p_va_full

    print("\n=== 2. ZERO-SHOT DistilBERT-MNLI (24 VAL FAMILIES) ===", flush=True)
    distil_dir = MODELS_DIR / "encoders" / "distilbert-mnli"
    tok = AutoTokenizer.from_pretrained(distil_dir, local_files_only=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(distil_dir, local_files_only=True)
    mdl.eval()
    id2l = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    ent = next(i for i, v in id2l.items() if "entail" in v)
    con = next(i for i, v in id2l.items() if "contra" in v)

    def zs(texts: list[str], tmpl: str = "This e-commerce product belongs to the category {}.") -> np.ndarray:
        pa, pb = [], []
        for t in texts:
            for l in labels:
                pa.append(t)
                pb.append(tmpl.format(l))
        out = np.zeros(len(pa), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(pa), 64):
                enc = tok(pa[s : s + 64], pb[s : s + 64], padding=True, truncation=True, max_length=96, return_tensors="pt")
                lg = mdl(**enc).logits[:, [con, ent]]
                out[s : s + 64] = torch.softmax(lg, dim=-1)[:, 1].cpu().numpy()
        mat = out.reshape(len(texts), len(labels))
        return mat / np.clip(mat.sum(axis=1, keepdims=True), 1e-9, None)

    for mode in ("title_only", "title_plus_description"):
        t0 = time.perf_counter()
        texts = build_input_text(f_va["base_title"], f_va["description_clean"], mode=mode)
        p_f = zs(texts)
        p_full = p_f[f_map]
        pv = np.array([labels[i] for i in p_full.argmax(axis=1)])
        acc = accuracy_score(val_df["category"], pv)
        facc = np.mean([labels[i] for i in p_f.argmax(axis=1)] == f_va["category"].values)
        mf1 = f1_score(val_df["category"], pv, average="macro")
        print(f"  {mode:22s} | Val={acc*100:.2f}% | Fam={facc*100:.2f}% | MacroF1={mf1:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
        for i, r in f_va.iterrows():
            pred = labels[int(p_f[i].argmax())]
            if pred != r["category"]:
                print(f"    MISS: {r['base_title']:34s} | TRUE={r['category']:22s} | PRED={pred} ({p_f[i].max()*100:.1f}%)", flush=True)

        # Quick check of hybrid fusion (0.5 * MiniLM+BGE + 0.5 * DistilBERT-MNLI)
        p_hyb = 0.5 * emb_probs[mode] + 0.5 * p_full
        pv_h = np.array([labels[i] for i in p_hyb.argmax(axis=1)])
        print(f"    HYBRID (50/50)       | Val={accuracy_score(val_df['category'], pv_h)*100:.2f}% | MacroF1={f1_score(val_df['category'], pv_h, average='macro'):.4f}", flush=True)


if __name__ == "__main__":
    main()
