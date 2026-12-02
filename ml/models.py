import numpy as np
from scipy.sparse import hstack, issparse, csr_matrix

def predict_probability(features, weights):
    scores = np.clip(features @ weights, -500, 500)
    return 1/(1+np.exp(-scores))

def gradient_descent(features, labels, weights, learning_rate, regularization=None, reg_strength=0):
    # ∂J/∂w = (1/n) Σ (ŷᵢ - yᵢ) xᵢ w ← w - α * ∂J/∂w
    gradient = np.asarray(features.T @ (predict_probability(features, weights)-labels)).ravel()/features.shape[0]
    if regularization == "l1":
        penalty = reg_strength*np.sign(weights)
    elif regularization == "l2":
        penalty = reg_strength*weights
    else:
        penalty = np.zeros_like(weights)
    penalty[0] = 0
    return weights-learning_rate*(gradient+penalty)

def binary_cross_entropy(features, labels, weights):
    # without this, predictions can saturate to exactly 0/1 and log(0) causes errors
    probabilities = np.clip(predict_probability(features, weights), 1e-12, 1-1e-12)
    return -np.mean(labels*np.log(probabilities)+(1-labels)*np.log(1-probabilities))

def train_logistic_regression(features, labels, learning_rate=0.01, reg_strength=0.001, regularization="l2", max_iter=400, tol=1e-6):
    labels = np.asarray(labels).ravel()
    if issparse(features):
        intercept = csr_matrix(np.ones((features.shape[0], 1)))
        features = hstack([intercept, features], format="csr")
    else:
        features = np.column_stack([np.ones(features.shape[0]), features])
    weights = np.zeros(features.shape[1])
    loss_history = [binary_cross_entropy(features, labels, weights)]
    for _ in range(max_iter):
        weights = gradient_descent(features, labels, weights, learning_rate, regularization, reg_strength)
        loss = binary_cross_entropy(features, labels, weights)
        loss_history.append(loss)
        # stoppage criteria
        if abs(loss_history[-2]-loss) < tol:
            break
    return weights, loss_history

def predict_naive_bayes(train_features, train_labels, test_features, smoothing=1):
    labels = np.asarray(train_labels).astype(int).ravel()
    fraudulent_posts = train_features[labels==1]
    legitimate_posts = train_features[labels==0]
    if fraudulent_posts.shape[0]==0 or legitimate_posts.shape[0]==0:
        raise ValueError("training data needs both classes")
    fraud_counts = np.asarray(fraudulent_posts.sum(axis=0)).ravel()
    legit_counts = np.asarray(legitimate_posts.sum(axis=0)).ravel()
    fraud_prior = np.log(fraudulent_posts.shape[0]/train_features.shape[0])
    legit_prior = np.log(legitimate_posts.shape[0]/train_features.shape[0])
    fraud_likelihood = np.log((fraud_counts+smoothing)/(fraud_counts.sum()+smoothing*train_features.shape[1]))
    legit_likelihood = np.log((legit_counts+smoothing)/(legit_counts.sum()+smoothing*train_features.shape[1]))
    return np.asarray(fraud_prior+test_features@fraud_likelihood > legit_prior+test_features@legit_likelihood).astype(int).ravel()
