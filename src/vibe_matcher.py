import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOP_K = 3
GOOD_THRESHOLD = 0.70

def load_products(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["vibes"] = df["tags"].str.replace(";", ",")
    df["text"] = df["name"] + " | " + df["desc"] + " | vibes: " + df["vibes"]
    return df

class TFIDFEmbedder:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=4096)
        self.doc_matrix = None

    def fit(self, corpus):
        self.doc_matrix = self.vectorizer.fit_transform(corpus)
        return self

    def encode(self, texts):
        return self.vectorizer.transform(texts)

def search(query: str, embedder: TFIDFEmbedder, product_vectors, df: pd.DataFrame, k: int = TOP_K):
        q_vec = embedder.encode([query])
        sims = cosine_similarity(q_vec, product_vectors)[0]
        idxs = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in idxs]

def pretty_results(query: str, results, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, score in results:
        rows.append({
            "query": query,
            "name": df.loc[i, "name"],
            "score": round(score, 4),
            "vibes": df.loc[i, "vibes"],
            "desc": df.loc[i, "desc"]
        })
    return pd.DataFrame(rows)

def run_demo():
    root = Path(__file__).resolve().parents[1]
    df = load_products(str(root / "data" / "products.csv"))

    embedder = TFIDFEmbedder().fit(df["text"].tolist())
    product_vectors = embedder.doc_matrix

    test_queries = [
        "energetic urban chic",
        "cozy diwali glow up",
        "boho beachy summer"
    ]

    print("\n--- RUNNING TEST QUERIES ---\n")

    for q in test_queries:
        t0 = time.perf_counter()
        res = search(q, embedder, product_vectors, df, TOP_K)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        table = pretty_results(q, res, df)

        print(f"QUERY → {q}")
        print(table.to_string(index=False))
        print(f"Latency: {round(latency_ms,2)} ms\n")

if __name__ == "__main__":
    run_demo()
