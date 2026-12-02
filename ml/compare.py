from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from models import train_logistic_regression, predict_probability, predict_naive_bayes
from evaluate import evaluate_classification

# load cleaned job descriptions
root = Path(__file__).resolve().parents[1]
df = pd.read_parquet(root/"data/clean/nlp_job_postings.parquet")
df = df[["description_clean","fraudulent"]].dropna()
df = df[df["description_clean"].str.strip()!=""].drop_duplicates(subset="description_clean")
texts = df["description_clean"]
labels = df["fraudulent"].astype(int)

# split before fitting the vectorizer
train_texts, test_texts, train_labels, test_labels = train_test_split(texts,labels,test_size=0.2,random_state=42,stratify=labels)
vectorizer = CountVectorizer(max_features=3000,min_df=3,stop_words="english")
train_features = vectorizer.fit_transform(train_texts)
test_features = vectorizer.transform(test_texts)

# logistic regression
weights, losses = train_logistic_regression(train_features,train_labels.to_numpy())
test_intercept = csr_matrix(np.ones((test_features.shape[0],1)))
test_with_intercept = hstack([test_intercept,test_features],format="csr")
lr_predictions = (predict_probability(test_with_intercept,weights)>=0.5).astype(int)

# naive bayes
nb_predictions = predict_naive_bayes(train_features,train_labels.to_numpy(),test_features)
results = pd.DataFrame({
    "logistic regression":evaluate_classification(test_labels,lr_predictions),
    "naive bayes":evaluate_classification(test_labels,nb_predictions)
}).T
print(results.round(4).to_string())
print("logistic regression iterations:",len(losses)-1)
output = root/"ml/results"
output.mkdir(exist_ok=True)
results.to_csv(output/"model_comparison.csv")
