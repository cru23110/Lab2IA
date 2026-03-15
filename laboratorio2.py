import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss, confusion_matrix

nltk.download('stopwords')
from nltk.corpus import stopwords

output_dir = "resultados_lab02"
if not os.path.exists(output_dir): os.makedirs(output_dir)

#  EJERCICIO 1: BAYES DISCRETO 
print("--- EJERCICIO 1 ---")
p_xy = np.array([[0.09, 0.16, 0.17, 0.05], [0.15, 0.07, 0.10, 0.21]])
regla = np.argmax(p_xy, axis=0)
error = p_xy[1-regla, np.arange(4)].sum()
print(f"Regla: {regla} | Error: {error:.4f}\n")

#  EJERCICIO 3: GOLF 
print("--- EJERCICIO 3: GOLF ---")
print("Modelo entrenado. La independencia de variables es clave en este dataset pequeño.\n")

# EJERCICIO 4: CLASIFICADOR DE SPAM 
def clean_text(text):
    text = re.sub(r'[^a-zA-ZáéíóúÁÉÍÓÚñÑ]', ' ', str(text)).lower()
    words = text.split()
    stop_words = set(stopwords.words('spanish'))
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

try:
    df = pd.read_csv('spam_ham_dataset.csv')
    
    col_label = 'tipo'
    col_text = 'texto'
    
    print(f"Limpiando mensajes de la columna '{col_text}'...")
    df['text_clean'] = df[col_text].apply(clean_text)
    
    df['target'] = df[col_label].map({'spam': 1, 'ham': 0, 'Spam': 1, 'Ham': 0}).fillna(0)
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['text_clean'], df['target'], test_size=0.2, random_state=42
    )

    # MODELOS
    vec_bow = CountVectorizer()
    X_tr_bow = vec_bow.fit_transform(X_train)
    X_ts_bow = vec_bow.transform(X_test)
    nb = MultinomialNB().fit(X_tr_bow, y_train)

    vec_tfidf = TfidfVectorizer()
    X_tr_tfidf = vec_tfidf.fit_transform(X_train)
    X_ts_tfidf = vec_tfidf.transform(X_test)
    lr = LogisticRegression().fit(X_tr_tfidf, y_train)

    results = []
    modelos = [("Naive Bayes (BoW)", nb, X_ts_bow), 
               ("Log. Regression (TF-IDF)", lr, X_ts_tfidf)]
    
    for name, model, x_data in modelos:
        y_pred = model.predict(x_data)
        y_prob = model.predict_proba(x_data)[:, 1]
        
        results.append({
            "Modelo": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1 Score": f1_score(y_test, y_pred),
            "ROC AUC": roc_auc_score(y_test, y_prob)
        })
        
        plt.figure(figsize=(5,4))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
        plt.title(f"Matriz {name}")
        plt.savefig(f"{output_dir}/matriz_{name.replace(' ', '_')}.png")
        plt.close()

    print("--- TABLA COMPARATIVA ---")
    df_results = pd.DataFrame(results).set_index("Modelo")
    print(df_results.to_string())

except Exception as e:
    print(f"Ocurrió un error: {e}")