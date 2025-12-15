import numpy as np
import pandas as pd

BASE = "drkg_pretrained"   # folder containing pretrained files


# ================================
# Load entity & relation mappings
# ================================
entity2id = {}
with open(f"{BASE}/entities.tsv") as f:
    for line in f:
        name, idx = line.strip().split("\t")
        entity2id[name] = int(idx)

relation2id = {}
with open(f"{BASE}/relations.tsv") as f:
    for line in f:
        name, idx = line.strip().split("\t")
        relation2id[name] = int(idx)

print("Loaded entities:", len(entity2id))
print("Loaded relations:", len(relation2id))


# ================================
# Load pretrained embeddings
# ================================
entity_emb = np.load(f"{BASE}/DRKG_TransE_l2_entity.npy")
relation_emb = np.load(f"{BASE}/DRKG_TransE_l2_relation.npy")

print("Entity embedding shape:", entity_emb.shape)
print("Relation embedding shape:", relation_emb.shape)


# ================================
# Target disease (Hypertension)
# ================================
TARGET = "Disease::DOID:10763"   # Hypertension

if TARGET not in entity2id:
    raise Exception(f"{TARGET} not found in entities.tsv")

disease_id = entity2id[TARGET]
disease_vec = entity_emb[disease_id]


# ================================
# Valid Compound → Disease relations
# ================================
allowed_relations = [
    "GNBR::T::Compound:Disease",
    "Hetionet::CtD::Compound:Disease"
]

allowed_rids = [relation2id[r] for r in allowed_relations]


# ================================
# FDA-approved drug filter
# ================================
fda = pd.read_csv("FDAApproved.tsv", sep="\t", header=None, names=["drug", "id"])
fda_set = set(fda["drug"])

print("FDA drugs loaded:", len(fda_set))


# ================================
# Compute scores for each FDA drug
# ================================
results = []

for compound, cid in entity2id.items():
    if not compound.startswith("Compound::"):
        continue
    if compound not in fda_set:
        continue

    cvec = entity_emb[cid]
    best_score = -1e12

    for rid in allowed_rids:
        rvec = relation_emb[rid]
        score = -np.linalg.norm(cvec + rvec - disease_vec)

        if score > best_score:
            best_score = score

    results.append((compound, best_score))


# ================================
# Sort & save results
# ================================
results = sorted(results, key=lambda x: x[1], reverse=True)

df = pd.DataFrame(results, columns=["drug", "score"])
df.to_csv("final_predictions.tsv", sep="\t", index=False)

print("\nTop predicted FDA drugs:\n")
print(df.head(20))


# ================================
# Map DrugBank IDs to human names
# ================================
mapping = pd.read_csv("drugbank_mapping.tsv", sep="\t", header=None, names=["id", "name"])

# Extract DBxxxx part
df["drug_id"] = df["drug"].str.replace("Compound::", "", regex=False)

# Merge names
df = df.merge(mapping, left_on="drug_id", right_on="id", how="left")

# Save results with real names
df.to_csv("final_predictions_named.tsv", sep="\t", index=False)

print("\nTop predicted FDA drugs (with real names):\n")
print(df[["drug_id", "name", "score"]].head(20))



import matplotlib.pyplot as plt

# Use first 20 results
top20 = df.head(20)

plt.figure(figsize=(10, 8))
plt.barh(top20["name"], top20["score"])
plt.xlabel("TransE Score (higher is stronger prediction)")
plt.title("Top 20 Predicted FDA Drugs for Hypertension")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()



plt.figure(figsize=(10, 6))
plt.hist(df["score"], bins=40)
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.title("Distribution of Drug Scores (Hypertension)")
plt.tight_layout()
plt.show()


from sklearn.decomposition import PCA
import numpy as np

# Get embedding vectors for predicted drugs
drug_ids = [entity2id[d] for d in df["drug"]]
drug_vectors = entity_emb[drug_ids]

pca = PCA(n_components=2)
points = pca.fit_transform(drug_vectors)

plt.figure(figsize=(10, 7))
plt.scatter(points[:, 0], points[:, 1], alpha=0.6)

plt.title("PCA Projection of Drug Embeddings (Hypertension)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.show()



import seaborn as sns
import numpy as np

top10 = df.head(10)
vectors = np.array([entity_emb[entity2id[d]] for d in top10["drug"]])

# cosine similarity matrix
sim = vectors @ vectors.T / (np.linalg.norm(vectors, axis=1)[:, None] * np.linalg.norm(vectors, axis=1))

plt.figure(figsize=(8, 6))
sns.heatmap(sim, annot=True, xticklabels=top10["name"], yticklabels=top10["name"], cmap="viridis")
plt.title("Drug Similarity Heatmap (Top 10 Predictions)")
plt.tight_layout()
plt.show()



plt.figure(figsize=(10, 6))
plt.plot(range(len(df)), df["score"], marker="o")
plt.xlabel("Rank")
plt.ylabel("Prediction Score")
plt.title("Score vs Rank for FDA Drugs (Hypertension)")
plt.tight_layout()
plt.show()
