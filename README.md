# HF Analytic Twin

Source code for *Heart Failure Analytic Twin: A Multi-Component Clinical Decision Support System for Intensive Care*.

This repository contains **code only**. It has no patient data, no trained models, and no guideline text. The models are derived from credentialed MIMIC-IV data and are not shared. With your own access to MIMIC-IV, you can regenerate them with the steps below.

Research use only. This is not a medical device and must not be used to guide patient care.

## What it does

| Step | File |
|---|---|
| Find heart failure admissions and label the outcome | `src/cohort/cohort_builder.py` |
| Extract ejection fraction from discharge notes and assign the subtype | `src/cohort/label_pipeline.py` |
| Build 6-hour windows | `src/cohort/window_builder.py` |
| Train and evaluate logistic regression, XGBoost, TCN, GRU, and the ensemble; simulate drug changes | `analysis/train_and_evaluate.py` |
| Guideline checklist and the four safety rules | `analysis/guideline_checklist.py` |
| Four agents (twin, guideline, counterfactual, safety) run in order with LangGraph | `analysis/agents.py` |
| Guideline passage search | `src/rag/rag_scorer.py` |
| Test of a local language model as a scorer (rejected in the paper) | `analysis/language_model_test.py` |
| Clinical interface, runs locally | `analysis/app.py` |

## How to run it

1. Get access to MIMIC-IV v2.2 and MIMIC-IV-Note v2.2. See [`data/README.md`](data/README.md).
2. Install the packages: `pip install -r requirements.txt`
3. Run these commands from this folder, in this order:

```bash
python src/cohort/cohort_builder.py
python src/cohort/label_pipeline.py
python src/cohort/window_builder.py
python analysis/train_and_evaluate.py
python analysis/guideline_checklist.py
python analysis/agents.py
streamlit run analysis/app.py
```

Optional: `python analysis/language_model_test.py` needs [Ollama](https://ollama.com) with the model `llama3.2:3b`, and the two guideline PDFs in `data/raw/guidelines/`.

Keep `data/`, `models_v2/`, and `experiments/` private. The `.gitignore` file excludes them.

## License

The code is released under the [MIT License](LICENSE). MIMIC-IV remains governed by the PhysioNet data use agreement.
