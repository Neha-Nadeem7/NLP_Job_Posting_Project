# nlp job postings — classification

this repo contains the cleaned nlp job-posting dataset and the baseline classifiers. it does not need the app, docker, supabase, or database folders.

## files

- `data/clean/nlp_job_postings.parquet`: cleaned descriptions and labels
- `ml/models.py`: custom logistic regression and naive bayes (adapted from an earlier spam-classification assignment)
- `ml/evaluate.py`: accuracy, fraud precision, recall, f1, and confusion matrix counts
- `ml/compare.py`: loads data, removes duplicate descriptions, splits data, vectorizes text, compares models, and saves results

## run

from the repository root:

```bash
python -m pip install -r requirements.txt
python ml/compare.py
```

results appear in `ml/results/model_comparison.csv`.

## labels and features

- input: `description_clean`
- label: `fraudulent` (0 legitimate, 1 fraudulent)
- 80/20 stratified split, random state 42
- countvectorizer, maximum 3000 features, minimum document frequency 3

## previous run (before this handoff)

| model | accuracy | fraud precision | fraud recall | fraud f1 |
|---|---:|---:|---:|---:|
| logistic regression | 0.9575 | 0.0000 | 0.0000 | 0.0000 |
| naive bayes | 0.8804 | 0.2123 | 0.6694 | 0.3223 |

these are previously reported results, not newly verified results. logistic regression predicted only legitimate postings in that run. rerun the code before reporting final metrics.

## next steps

- investigate duplicate descriptions and possible conflicting labels
- use class-balanced logistic regression and a linear svm as additional baselines
- test tf-idf and cross-validation on the training set
- evaluate fraud f1, recall, precision, and pr-auc, then save the selected classifier and vectorizer

`nlp_job_postings.parquet` is separate from the structured internship and job datasets. do not merge records without verified matching keys.

## included datasets

all seven cleaned parquet files are in `data/clean/`:

- `nlp_job_postings.parquet` — cleaned descriptions and `fraudulent` labels for the current nlp classifier
- `internships.parquet` — structured internship records
- `jobs.parquet` — structured job records
- `company_details.parquet` — company attributes
- `recruiters.parquet` — recruiter attributes
- `postings.parquet` — posting attributes
- `fraud_signals.parquet` — potential fraud features and labels

`ml/compare.py` currently trains only on `nlp_job_postings.parquet`. the other files are provided for possible structured ml work; they are not automatically joined or used by this script. check keys, labels, and leakage before combining datasets.

raw datasets are not needed to run the current classification code. keep the original raw sources and cleaning scripts separately if you need to reproduce preprocessing from scratch.
