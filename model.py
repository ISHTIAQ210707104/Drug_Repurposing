# =========================================================
# FINAL WORKING DRUG–DISEASE MODEL PIPELINE FOR DRKG
# WITH FIXED HYERTENSION ID + FDA LOADER
# =========================================================

import os
import math
import random
import heapq
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import joblib


# =========================================================
# 0. PATHS
# =========================================================
BASE = "/content/drive/MyDrive/Drug_Repurposing"
DRKG_F = f"{BASE}/drkg.tsv"
FDA_F = f"{BASE}/FDAApproved.tsv"
DRUGBANK_MAP = f"{BASE}/drugbank_mapping.tsv"

OUT_MODEL = f"{BASE}/graph_model.joblib"
OUT_PRED  = f"{BASE}/predictions_streamed.tsv"
OUT_DIR   = f"{BASE}/disease_results"
os.makedirs(OUT_DIR, exist_ok=True)

POSITIVE_REL = "DRUGBANK::treats::Compound:Disease"   # Correct relation


# =========================================================
# 1. ENTITY DETECTORS
# =========================================================
def is_disease(e):
    return (
        isinstance(e, str) and (
            e.startswith("Disease::MESH:") or
            e.startswith("Disease::DOID:") or
            e.startswith("Disease::UMLS:") or
            e.startswith("Disease::OMIM:") or
            e.startswith("Disease::DISO:")
        )
    )

def is_compound(e):
    return isinstance(e, str) and e.startswith("Compound::")

def is_gene(e):
    return isinstance(e, str) and e.startswith("Gene::")


# =========================================================
# 2. PARSE DRKG INTO ADJACENCY
# =========================================================
print("STEP 1 — Reading DRKG and building adjacency...")

drug_to_genes = defaultdict(set)
disease_to_genes = defaultdict(set)
degree = defaultdict(int)
drug_to_diseases_known = defaultdict(set)

with open(DRKG_F, "r", encoding="utf-8") as f:
    for line in tqdm(f):
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        h, r, t = parts

        degree[h] += 1
        degree[t] += 1

        if is_compound(h) and is_gene(t):
            drug_to_genes[h].add(t)
        elif is_gene(h) and is_compound(t):
            drug_to_genes[t].add(h)

        if is_disease(h) and is_gene(t):
            disease_to_genes[h].add(t)
        elif is_gene(h) and is_disease(t):
            disease_to_genes[t].add(h)

        if r == POSITIVE_REL:
            if is_compound(h) and is_disease(t):
                drug_to_diseases_known[h].add(t)
            elif is_compound(t) and is_disease(h):
                drug_to_diseases_known[t].add(h)

all_drugs = sorted(drug_to_genes.keys())
all_diseases = sorted(disease_to_genes.keys())

print("Drugs:", len(all_drugs))
print("Diseases:", len(all_diseases))
print("Positive edges:", sum(len(v) for v in drug_to_diseases_known.values()))


# =========================================================
# 3. FEATURE FUNCTION
# =========================================================
def pair_features(drug, disease):
    dg = drug_to_genes.get(drug, set())
    dis_g = disease_to_genes.get(disease, set())

    inter = len(dg & dis_g)
    union = len(dg) + len(dis_g) - inter if (dg or dis_g) else 0
    jacc = inter / union if union else 0

    return np.array([
        len(dg),
        len(dis_g),
        inter,
        jacc,
        math.log1p(degree.get(drug, 0)),
        math.log1p(degree.get(disease, 0)),
        len(drug_to_diseases_known.get(drug, [])),
    ], dtype=np.float32)


# =========================================================
# 4. BUILD TRAIN SET
# =========================================================
print("STEP 2 — Building training dataset...")

positives = [(d, dis) for d, s in drug_to_diseases_known.items() for dis in s]
print("Positive samples:", len(positives))

negatives = []
pos_set = set(positives)
while len(negatives) < len(positives):
    d = random.choice(all_drugs)
    dis = random.choice(all_diseases)
    if (d, dis) not in pos_set:
        negatives.append((d, dis))

pairs = positives + negatives
y = np.array([1]*len(positives) + [0]*len(negatives))

print("Building feature matrix...")
X = np.vstack([pair_features(d, dis) for (d, dis) in tqdm(pairs)])

print("X shape:", X.shape)


# =========================================================
# 5. TRAIN MODEL
# =========================================================
print("STEP 3 — Training Logistic Regression...")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

clf = LogisticRegression(max_iter=600, class_weight="balanced")
clf.fit(X_tr, y_tr)
y_prob = clf.predict_proba(X_te)[:,1]

roc = roc_auc_score(y_te, y_prob)
print("ROC-AUC:", roc)

joblib.dump(clf, OUT_MODEL)
print("Model saved:", OUT_MODEL)


# =========================================================
# 6. LOAD FDA LIST (CORRECT FORMAT)
# =========================================================
print("STEP 4 — Loading FDA list...")

fda_df = pd.read_csv(FDA_F, sep="\t", header=None, names=["drug","id"], dtype=str)

fda_list = []

for d in fda_df["drug"]:
    d = d.strip()
    # Example: Compound::DB00605 → already correct format
    if d in all_drugs:
        fda_list.append(d)

print("FDA matched:", len(fda_list))


# =========================================================
# 7. STREAMING PREDICTIONS
# =========================================================
print("STEP 5 — Streaming inference...")

with open(OUT_PRED, "w") as fw:
    fw.write("drug\tdisease\tscore\n")
    for drug in tqdm(fda_list):
        for disease in all_diseases:
            s = clf.predict_proba(pair_features(drug, disease).reshape(1, -1))[0,1]
            fw.write(f"{drug}\t{disease}\t{s}\n")

print("Predictions saved:", OUT_PRED)


# =========================================================
# 8. TOP-K EXTRACTOR
# =========================================================
def top_k_for_disease(disease_id, k=50):
    heap = []
    chunksize = 200000

    for chunk in pd.read_csv(OUT_PRED, sep="\t", chunksize=chunksize):
        block = chunk[chunk["disease"] == disease_id]
        for _, row in block.iterrows():
            score = float(row["score"])
            drug = row["drug"]
            if len(heap) < k:
                heapq.heappush(heap, (score, drug))
            else:
                if score > heap[0][0]:
                    heapq.heapreplace(heap, (score, drug))

    top = sorted(heap, key=lambda x: -x[0])
    df = pd.DataFrame([(drug, score) for (score, drug) in top],
                      columns=["drug","score"])

    if os.path.exists(DRUGBANK_MAP):
        mapdf = pd.read_csv(DRUGBANK_MAP, sep="\t", header=None,
                            names=["drug_id","drug_name"], dtype=str)
        df["drug_id"] = df["drug"].str.replace("Compound::","",regex=False)
        df = df.merge(mapdf, on="drug_id", how="left")

    return df


# =========================================================
# 9. TARGET DISEASE — HYPERTENSION (CORRECT ID)
# =========================================================
TARGET = "Disease::MESH:D006973"   # Hypertension

print("\nTARGET DISEASE:", TARGET)

if TARGET not in all_diseases:
    print("❌ ERROR: Disease not found in DRKG triples")
else:
    print("✔ Disease found. Extracting Top-50...")

    top50 = top_k_for_disease(TARGET, k=50)
    OUT_FILE = f"{OUT_DIR}/Hypertension_MESH_D006973_top50.tsv"
    top50.to_csv(OUT_FILE, sep="\t", index=False)

    print("\nTop-50 predictions saved:", OUT_FILE)
    print("\nTop-10 preview:")
    print(top50.head(10))

print("\nALL DONE.")




import pandas as pd
import matplotlib.pyplot as plt

pred = pd.read_csv(
    "/content/drive/MyDrive/Drug_Repurposing/predictions_streamed.tsv",
    sep="\t",
    usecols=["score"]
)

plt.figure(figsize=(8,5))
plt.hist(pred["score"], bins=50)
plt.xlabel("Prediction Score")
plt.ylabel("Frequency")
plt.title("Distribution of All Drug–Disease Prediction Scores\n(Using DRKG Graph Model)")
plt.tight_layout()

plt.savefig("/content/drive/MyDrive/Drug_Repurposing/score_distribution_ids_only.png", dpi=300)
plt.show()



from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

fpr, tpr, _ = roc_curve(y_te, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],'--',color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Drug–Disease Treatment Prediction Model")
plt.legend(loc="lower right")

plt.savefig("/content/drive/MyDrive/Drug_Repurposing/roc_curve_ids_only.png", dpi=300)
plt.show()


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

y_pred = (y_prob >= 0.5).astype(int)
cm = confusion_matrix(y_te, y_pred)

plt.figure(figsize=(7,7))
disp = ConfusionMatrixDisplay(cm, display_labels=["Not Treats", "Treats"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix — Drug–Disease Treatment Model")

plt.savefig("/content/drive/MyDrive/Drug_Repurposing/visual_confusion_matrix.png", dpi=300)
plt.show()


import networkx as nx
import matplotlib.pyplot as plt

TARGET = "Disease::MESH:D006973"

# Get genes connected to the disease
disease_genes = disease_to_genes.get(TARGET, [])

# Top 5 drugs
top5 = top20["drug"].head(5).tolist()

G = nx.Graph()

# Add disease node
G.add_node(TARGET, color="red", size=800)

# Add genes
for g in disease_genes:
    G.add_node(g, color="orange", size=300)
    G.add_edge(TARGET, g)

# Add drug nodes + their genes
for drug in top5:
    G.add_node(drug, color="blue", size=600)
    for g in drug_to_genes.get(drug, []):
        G.add_node(g, color="green", size=250)
        G.add_edge(drug, g)

# Draw graph
colors = nx.get_node_attributes(G, "color").values()
sizes = nx.get_node_attributes(G, "size").values()

plt.figure(figsize=(14,12))
pos = nx.spring_layout(G, k=0.4)
nx.draw(G, pos, node_color=list(colors), node_size=list(sizes), with_labels=False, alpha=0.7)
plt.title("Hypertension Local Subgraph — Disease, Genes, and Top Predicted Drugs")

plt.savefig("/content/drive/MyDrive/Drug_Repurposing/visual_hypertension_subgraph.png", dpi=300)
plt.show()



import networkx as nx
import matplotlib.pyplot as plt

# Disease genes
disease_genes = set(disease_to_genes.get(TARGET, []))

# Top 2 drugs
top2 = top.head(2)["drug"].tolist()

G = nx.Graph()

G.add_node(TARGET, color="red", size=900)

for drug in top2:
    G.add_node(drug, color="blue", size=700)

    # Find overlapping genes
    drug_genes = set(list(drug_to_genes.get(drug, [])))
    overlap = list(disease_genes.intersection(drug_genes))

    # Add ONLY the shared genes
    for g in overlap[:15]:     # limit to 15 only
        G.add_node(g, color="green", size=300)
        G.add_edge(TARGET, g)
        G.add_edge(drug, g)

colors = nx.get_node_attributes(G, "color").values()
sizes  = nx.get_node_attributes(G, "size").values()

plt.figure(figsize=(12,10))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, node_color=list(colors), node_size=list(sizes), with_labels=False, edge_color="gray")
plt.title("Overlap-Only Mechanistic Network — Hypertension and Predicted Drugs")
plt.savefig("/content/drive/MyDrive/Drug_Repurposing/overlap_network.png", dpi=300)
plt.show()



plt.figure(figsize=(12,10))
pos = nx.circular_layout(G)

nx.draw(
    G, pos,
    with_labels=True,
    node_color="lightblue",
    node_size=1300,
    width=[v*0.08 for v in edges.values()]
)

plt.title("Circular Layout of Drug–Drug Similarity Network")
plt.savefig("/content/drive/MyDrive/Drug_Repurposing/drug_similarity_circular.png", dpi=300)
plt.show()



import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Take top-10 predicted drugs
top10 = df.head(10)

# Use drug_name if available, otherwise fallback to DrugBank ID
labels = top10["drug_name"].fillna(top10["drug_id"])

# Get embedding vectors
vectors = np.array([
    entity_emb[entity2id[d]] for d in top10["drug"]
])

# Compute cosine similarity
norms = np.linalg.norm(vectors, axis=1, keepdims=True)
sim = (vectors @ vectors.T) / (norms @ norms.T)

# Plot heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(
    sim,
    annot=True,
    fmt=".2f",
    cmap="viridis",
    xticklabels=labels,
    yticklabels=labels,
    cbar_kws={"label": "Cosine Similarity"}
)

plt.title("Drug Similarity Heatmap (Top 10 Predicted Drugs )")
plt.tight_layout()
plt.show()



import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

drugs = top10

overlap_matrix = np.zeros((len(drugs), len(drugs)))

for i, d1 in enumerate(drugs):
    for j, d2 in enumerate(drugs):
        g1 = set(drug_to_genes.get(d1, []))
        g2 = set(drug_to_genes.get(d2, []))
        overlap_matrix[i,j] = len(g1.intersection(g2))

plt.figure(figsize=(10,8))
sns.heatmap(overlap_matrix, annot=True, fmt=".0f",
            xticklabels=drugs, yticklabels=drugs,
            cmap="Blues")

plt.title("Gene Overlap Heatmap Between Top Predicted Drugs")
plt.tight_layout()
plt.savefig("/content/drive/MyDrive/Drug_Repurposing/drug_overlap_heatmap.png", dpi=300)
plt.show()


from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

# Use FDA drugs only
drug_feats = []
drug_scores = []
drug_labels = []

for d in fda_list:
    feat = pair_features(d, TARGET)
    drug_feats.append(feat)
    drug_scores.append(clf.predict_proba(feat.reshape(1,-1))[0,1])
    drug_labels.append(d.replace("Compound::",""))

X = np.array(drug_feats)
y = np.array(drug_scores)

tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_2d = tsne.fit_transform(X)

plt.figure(figsize=(10,8))
sc = plt.scatter(X_2d[:,0], X_2d[:,1], c=y, cmap="coolwarm", s=8)
plt.colorbar(sc, label="Prediction Score")

# Label top drugs
top_idx = np.argsort(y)[-10:]
for i in top_idx:
    plt.text(X_2d[i,0], X_2d[i,1], drug_labels[i], fontsize=8)

plt.title("t-SNE Projection of Drug Feature Space (Colored by Prediction Score)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.tight_layout()
plt.show()
