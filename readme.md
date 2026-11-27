# NeuraHack 2026 - Preliminary Round: ScamShield BD

* **Team Name:** Adhunix

* **Challenge:** ScamShield BD — Multilingual Conversation-Level Scam Classification (English, Bangla, Banglish, and mixed-language text)

* **Random Seed:** `SEED = 42` (`random`, `numpy`, `torch`, `StratifiedKFold`)

## Compliance Statement (Section 5 & Section 8)

* **Zero Test Data in Training:** `test.csv` is used strictly for inference only. No pseudo-labeling, self-training, label propagation, clustering, or domain adaptation is performed on `test.csv`.

* **No External Labelled Datasets:** Only `sample.csv` and reproducible in-notebook synthetic examples authored from the competition rubric are used.

* **No Validation Leakage:** All 5-fold Stratified CV metrics, confusion matrices, per-class multipliers, technique thresholds, and temperature calibrations are computed strictly on the 86 original `sample.csv` rows.

## Approach Summary

1. **Adversarial Text Normalization, Noise Detection & Domain Signals:**

   * Applies Unicode NFKC normalization, strips zero-width/format characters (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, etc.), maps Cyrillic/Greek homoglyphs back to Latin characters, normalizes obfuscated URLs (`[.]`, `hxxp`), collapses elongated character repetitions, and normalizes common leetspeak tokens (`P1N` -> `PIN`, `0TP` -> `OTP`).

   * Detects pure gibberish/keyboard-mash noise records (`is_noise_only`) and maps them to `label=0, techniques=NONE, action=0`.

   * Extracts 14 domain-specific multilingual scam signals (URLs, `.apk` downloads, Telegram/WhatsApp links, call/reply prompts, PIN/OTP/NID requests, anti-scam warnings, MFS/courier/prize/job/payment/promo cues, conversation turn count, Bangla script flag).

2. **Reproducible Multilingual Synthetic Augmentation:**

   * Supplements `sample.csv` with balanced domain-grounded examples across all 6 scam/legitimate classes, multi-turn conversations (`|||`), hard legitimate messages, `T1–T6` techniques, and `action 0–5` targets (including `action=5` contact/call/WhatsApp examples) inside `notebook.ipynb`.

3. **3-Model 768-Dim Multilingual Ensemble (500K-Scale GPU Inference):**

   * **Model 1:** Word (1–2) + Character (`char_wb` 2–5) TF-IDF + 14 domain features with class-balanced L2 Logistic Regression.

   * **Model 2:** `intfloat/multilingual-e5-base` (768-dim, `fp16`, `DataParallel`) + 14 domain features with class-balanced Logistic Regression & MLP probes, plus zero-shot rubric prototype matching.

   * **Model 3:** `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-dim, `fp16`, `DataParallel`) + 14 domain features with class-balanced Logistic Regression & MLP probes.

4. **OOF Optimization & Structural Post-Processing:**

   * Uses 5-fold Stratified OOF coordinate ascent to optimize ensemble weights, per-class Task A multipliers, per-action Task C multipliers, per-technique thresholds `T1–T6`, and temperature scaling (`1 - Brier`).

   * Enforces structural consistency (`label in {0, 5} => action=0, techniques=NONE`; `label in {1,2,3,4} => action in 1..5` and at least one technique).

## External Resources Declared (Section 6)

| Resource | Source / License | Role | 
| ----- | ----- | ----- | 
| `intfloat/multilingual-e5-base` | Hugging Face (MIT) | 768-dim multilingual dense sentence encoder | 
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Hugging Face (Apache-2.0) | Complementary 768-dim multilingual semantic encoder | 
| `scikit-learn`, `transformers`, `torch`, `pandas`, `numpy`, `scipy` | Open-source Python libraries | Feature extraction, training, inference | 

No external API keys or external labelled datasets are used (`.env` is empty).

## Instructions for Running

1. Open `notebook.ipynb` in Kaggle Notebooks with **Accelerator: GPU T4 x2** and **Internet: On**.

2. Attach the `nsucec-neurahack-2026-preliminary` competition dataset.

3. Run all cells (`Run All`). The notebook writes the verified 500,000-row `submission.csv` to `/kaggle/working/submission.csv`.