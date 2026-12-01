

import math
import re
import os
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata

AFFICHER_GRAPHES = True
DOSSIER = os.path.dirname(os.path.abspath(__file__))


def chemin(nom_fichier):
    return os.path.join(DOSSIER, nom_fichier)


def finir_graphe(nom_image):

    plt.tight_layout()
    plt.savefig(chemin(nom_image), dpi=120)
    if AFFICHER_GRAPHES:
        plt.show()
    plt.close()



#Chargement du corpus
documents = {}
with open(chemin("documents.tsv"), "r", encoding="utf-8") as fichier:
    for ligne in fichier:
        ligne = ligne.strip()
        if ligne:
            doc_id, texte = ligne.split(maxsplit=1)
            documents[doc_id] = texte

N = len(documents)

# Prétraitement
stop_words = {
    "the", "is", "are", "a", "an", "and", "or", "of", "in", "on",
    "to", "for", "with", "use", "using", "as", "by", "this", "that"
}


def preprocess(text, use_stopwords=True):
    # minuscules -> tokens -> (suppression des stopwords)
    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())
    if use_stopwords:
        tokens = [mot for mot in tokens if mot not in stop_words]
    return tokens


def num_id(doc_id):
    return int(re.sub(r"\D", "", doc_id))


# Index inversé enrichi
def construire_index_enrichi(docs, use_stopwords=True):
    index = {}
    for doc_id, texte in docs.items():
        for terme in preprocess(texte, use_stopwords):
            if terme not in index:
                index[terme] = {"df": 0, "postings": {}}
            if doc_id not in index[terme]["postings"]:
                index[terme]["df"] += 1
                index[terme]["postings"][doc_id] = {"tf": 0}
            index[terme]["postings"][doc_id]["tf"] += 1
    return index


index_inverse = construire_index_enrichi(documents)
vocabulary = sorted(index_inverse.keys())



def calculer_idf(terme, index, N):
    return math.log10(N / index[terme]["df"])


def poids_tfidf(terme, doc_id, index, N):
    if terme not in index or doc_id not in index[terme]["postings"]:
        return 0
    tf = index[terme]["postings"][doc_id]["tf"]
    return (1 + math.log10(tf)) * calculer_idf(terme, index, N)


def document_vector(doc_id, vocab, index, N):
    return [poids_tfidf(t, doc_id, index, N) for t in vocab]


def query_vector(query, vocab, index, N):
    tf_requete = {}
    for t in preprocess(query):
        tf_requete[t] = tf_requete.get(t, 0) + 1
    vecteur = []
    for t in vocab:
        if t in tf_requete and t in index:
            vecteur.append((1 + math.log10(tf_requete[t])) * calculer_idf(t, index, N))
        else:
            vecteur.append(0)
    return vecteur


def cosine_similarity(v1, v2):
    produit = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 0
    return produit / (n1 * n2)


# On calcule les vecteurs des documents une seule fois
document_vectors = {d: document_vector(d, vocabulary, index_inverse, N) for d in documents}


def search_cosinus(query, k=5):
    vq = query_vector(query, vocabulary, index_inverse, N)
    resultats = []
    for doc_id, vd in document_vectors.items():
        score = cosine_similarity(vq, vd)
        if score > 0:
            resultats.append((doc_id, score))
    resultats.sort(key=lambda x: (-x[1], num_id(x[0])))
    return resultats[:k]


def recherche_booleenne_and(query, index):

    termes = list(dict.fromkeys(preprocess(query)))
    if not termes:
        return []
    ensemble = None
    for t in termes:
        if t not in index:
            return []
        docs_t = set(index[t]["postings"].keys())
        ensemble = docs_t if ensemble is None else ensemble & docs_t
    return sorted(ensemble, key=num_id)


# Les requêtes de test
queries = {
    "Q1": "information retrieval model",
    "Q2": "vector search embeddings",
    "Q3": "term frequency document",
    "Q4": "boolean search logical operators",
    "Q5": "BM25 ranking function",
    "Q6": "inverted index search engines",
    "Q7": "dense neural retrieval",
    "Q8": "ranking relevance scores",
}



# EXERCICE 1 : STATISTIQUES DE LONGUEUR (|D| et avgdl)

def construire_stats(docs, use_stopwords=True):
    # |D| = nombre de termes indexés (après prétraitement)
    doc_len = {}
    for doc_id, texte in docs.items():
        doc_len[doc_id] = len(preprocess(texte, use_stopwords))
    avgdl = sum(doc_len.values()) / len(doc_len)
    return doc_len, avgdl


doc_len, avgdl = construire_stats(documents)

print("\n EXERCICE 1 : STATISTIQUES DE LONGUEUR")
tries = sorted(doc_len.items(), key=lambda x: (x[1], num_id(x[0])))
print("5 documents les plus courts :")
for d, l in tries[:5]:
    print(f"  {d:<5} |D| = {l}")
print("5 documents les plus longs :")
for d, l in tries[-5:][::-1]:
    print(f"  {d:<5} |D| = {l}")
print(f"N = {N}   avgdl = {avgdl:.4f}")


# EXERCICE 2 : IDF DE BM25

def idf_tfidf(terme, index, N):
    return math.log10(N / index[terme]["df"])


def idf_bm25(terme, index, N):
    df = index[terme]["df"]
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


def idf_rsj(terme, index, N):
    df = index[terme]["df"]
    return math.log((N - df + 0.5) / (df + 0.5))


print("\n========== EXERCICE 2 : COMPARAISON DES IDF ==========")
print(f"{'TERME':<14}{'DF':<5}{'IDF TF-IDF':<13}{'IDF BM25':<12}{'IDF RSJ':<10}")
print("-" * 55)


termes_par_df = sorted(index_inverse, key=lambda t: (-index_inverse[t]["df"], t))
for t in termes_par_df[:10] + termes_par_df[-5:]:
    print(f"{t:<14}{index_inverse[t]['df']:<5}"
          f"{idf_tfidf(t, index_inverse, N):<13.4f}"
          f"{idf_bm25(t, index_inverse, N):<12.4f}"
          f"{idf_rsj(t, index_inverse, N):<10.4f}")

print("\nIDF RSJ en fonction de df (N =", N, ") :")
premier_negatif = None
for df in range(1, N + 1):
    valeur = math.log((N - df + 0.5) / (df + 0.5))
    if valeur < 0 and premier_negatif is None:
        premier_negatif = df
    if df in (1, 5, 10, 12, 13, 20, 25):
        print(f"  df = {df:<3} -> IDF_RSJ = {valeur:8.4f}   IDF_BM25 = {math.log(1 + (N - df + 0.5) / (df + 0.5)):.4f}")
print(f"La forme RSJ devient négative dès df = {premier_negatif}, c'est-à-dire df > N/2 = {N / 2}")

#EXERCICE 3 : SCORE BM25 PAR PARCOURS DES POSTINGS (term-at-a-time)


def facteur_longueur(dl, avgdl, k1, b):
    # K_D = k1 * (1 - b + b * |D| / avgdl)
    return k1 * (1 - b + b * dl / avgdl)


def bm25_scores(query, index, doc_len, avgdl, N, k1=1.2, b=0.75,
                use_stopwords=True, dedupe=True):
    # Renvoie le dictionnaire des accumulateurs : DocID -> score
    termes = preprocess(query, use_stopwords)
    if dedupe:
        termes = list(dict.fromkeys(termes))   # chaque terme compte une seule fois
    scores = {}
    for t in termes:
        if t not in index:
            continue                            # terme absent de la collection
        idf = idf_bm25(t, index, N)
        # On ne parcourt QUE la postings list du terme
        for doc_id, info in index[t]["postings"].items():
            tf = info["tf"]
            K = facteur_longueur(doc_len[doc_id], avgdl, k1, b)
            scores[doc_id] = scores.get(doc_id, 0) + idf * tf * (k1 + 1) / (tf + K)
    return scores


def classer(scores):
    # Liste des DocID triés par score décroissant (égalité -> ordre des DocID)
    return sorted(scores, key=lambda d: (-scores[d], num_id(d)))


def bm25_search(query, index, doc_len, avgdl, N, k1=1.2, b=0.75, k=5,
                use_stopwords=True, dedupe=True):
    scores = bm25_scores(query, index, doc_len, avgdl, N, k1, b, use_stopwords, dedupe)
    resultats = []
    for rang, doc_id in enumerate(classer(scores)[:k], start=1):
        resultats.append((rang, doc_id, scores[doc_id], documents.get(doc_id, "")))
    return resultats


def afficher_resultats(query, resultats):
    print("\n" + "=" * 90)
    print("Query >", query)
    print(f"{'Rank':<7}{'DocID':<8}{'Score':<10}Document")
    print("-" * 90)
    for rang, doc_id, score, texte in resultats:
        print(f"{rang:<7}{doc_id:<8}{score:<10.4f}{texte}")


print("\n========== EXERCICE 3 : BM25 (postings) ==========")
for q in queries.values():
    afficher_resultats(q, bm25_search(q, index_inverse, doc_len, avgdl, N))

print("\nDocuments visités : BM25 (postings) contre cosinus (TP3)")
print(f"{'Requête':<36}{'BM25 visités':<15}{'Cosinus comparés':<18}{'Cosinus > 0'}")
for q in queries.values():
    visites_bm25 = len(bm25_scores(q, index_inverse, doc_len, avgdl, N))
    non_nuls = len(search_cosinus(q, k=N))
    print(f"{q:<36}{visites_bm25:<15}{N:<18}{non_nuls}")

# EXERCICE 4 : VERIFICATION SUR L'EXERCICE GUIDE DU COURS

mini_corpus = {
    "D1": "information retrieval systems",
    "D2": "information retrieval models vector",
    "D3": "boolean retrieval model",
    "D4": "vector space model information",
}
mini_requete = "information retrieval model"

# sans stopwords et sans stemming
mini_index = construire_index_enrichi(mini_corpus, use_stopwords=False)
mini_len, mini_avgdl = construire_stats(mini_corpus, use_stopwords=False)
mini_N = len(mini_corpus)

mini_scores = bm25_scores(mini_requete, mini_index, mini_len, mini_avgdl, mini_N,
                          k1=1.2, b=0.75, use_stopwords=False)

print("\n========== EXERCICE 4 : MINI-CORPUS DU COURS ==========")
print(f"N = {mini_N}   avgdl = {mini_avgdl}")
attendu = {"D3": 1.1150, "D4": 0.9919, "D1": 0.7576, "D2": 0.6740}
print(f"{'Doc':<6}{'Score BM25':<14}{'Attendu':<10}{'Rang'}")
for rang, d in enumerate(classer(mini_scores), start=1):
    print(f"{d:<6}{mini_scores[d]:<14.4f}{attendu[d]:<10.4f}{rang}")
    # Test automatique
    assert abs(mini_scores[d] - attendu[d]) < 1e-3, f"Erreur de score pour {d}"
assert classer(mini_scores) == ["D3", "D4", "D1", "D2"], "Erreur de classement"
print("Test automatique : OK")

# Détail pour D3
print("\nDétail pour D3 :")
K_D3 = facteur_longueur(mini_len["D3"], mini_avgdl, 1.2, 0.75)
print(f"  avgdl = {mini_avgdl}   |D3| = {mini_len['D3']}   K_D3 = {K_D3:.4f}")
total = 0
for t in preprocess(mini_requete, use_stopwords=False):
    idf = idf_bm25(t, mini_index, mini_N)
    if "D3" in mini_index[t]["postings"]:
        tf = mini_index[t]["postings"]["D3"]["tf"]
        contribution = idf * tf * 2.2 / (tf + K_D3)
    else:
        tf, contribution = 0, 0
    total += contribution
    print(f"  {t:<12} tf = {tf}  IDF = {idf:.4f}  contribution = {contribution:.4f}")
print(f"  score(D3) = {total:.4f}")

# Comparaison avec la bibliothèque rank_bm25
try:
    from rank_bm25 import BM25Okapi
    lib = BM25Okapi([texte.split() for texte in mini_corpus.values()], k1=1.2, b=0.75)
    scores_lib = lib.get_scores(mini_requete.split())
    print("\nComparaison avec rank_bm25 (BM25Okapi) :")
    print(f"{'Doc':<6}{'Mon BM25':<12}{'rank_bm25'}")
    for d, s_lib in zip(mini_corpus, scores_lib):
        print(f"{d:<6}{mini_scores[d]:<12.4f}{s_lib:.4f}")
except ImportError:
    print("\nrank_bm25 non installé : pip install rank_bm25")

# EXERCICE 5 : SATURATION DU TF (paramètre k1)

def composante_tf(tf, dl, avgdl, k1, b):
    # TF_sat = tf (k1 + 1) / (tf + K_D)
    if tf == 0:
        return 0
    K = facteur_longueur(dl, avgdl, k1, b)
    return tf * (k1 + 1) / (tf + K)


LONGUEUR = 12
neutres = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
           "golf", "hotel", "india", "juliet", "kilo", "lima"]


def doc_blockchain(nb):
    mots = ["blockchain"] * nb + neutres[:LONGUEUR - nb]
    return " ".join(mots)


corpus5 = {
    "B1": doc_blockchain(1),
    "B3": doc_blockchain(3),
    "B10": doc_blockchain(10),
    "X1": " ".join(neutres),
    "X2": " ".join(reversed(neutres)),
    "X3": " ".join(neutres[::2] + neutres[1::2]),
}
index5 = construire_index_enrichi(corpus5, use_stopwords=False)
len5, avgdl5 = construire_stats(corpus5, use_stopwords=False)
N5 = len(corpus5)

print("\n========== EXERCICE 5 : SATURATION DU TF ==========")
print(f"Longueurs : {set(len5.values())}   avgdl = {avgdl5}   "
      f"IDF(blockchain) = {idf_bm25('blockchain', index5, N5):.4f}")

valeurs_k1 = [0, 0.5, 1.2, 2, 10]
print(f"\n{'k1':<6}{'TFsat tf=1':<13}{'TFsat tf=3':<13}{'TFsat tf=10':<13}"
      f"{'score B1':<11}{'score B3':<11}{'score B10':<11}{'limite k1+1'}")
for k1 in valeurs_k1:
    tfs = [composante_tf(t, LONGUEUR, avgdl5, k1, 0.75) for t in (1, 3, 10)]
    sc = bm25_scores("blockchain", index5, len5, avgdl5, N5, k1=k1, b=0.75,
                     use_stopwords=False)
    print(f"{k1:<6}{tfs[0]:<13.4f}{tfs[1]:<13.4f}{tfs[2]:<13.4f}"
          f"{sc['B1']:<11.4f}{sc['B3']:<11.4f}{sc['B10']:<11.4f}{k1 + 1}")

# Graphique : composante TF en fonction de tf (0 à 30)
plt.figure(figsize=(8, 5))
valeurs_tf = list(range(0, 31))
couleurs = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
for k1, couleur in zip(valeurs_k1, couleurs):
    courbe = [composante_tf(t, LONGUEUR, avgdl5, k1, 0.75) for t in valeurs_tf]
    plt.plot(valeurs_tf, courbe, color=couleur, label=f"BM25 k1={k1}")
    plt.axhline(k1 + 1, color=couleur, linestyle="--", linewidth=0.8)   # asymptote
tf_brut = [0 if t == 0 else 1 + math.log10(t) for t in valeurs_tf]
plt.plot(valeurs_tf, tf_brut, "k-.", label="TF du TP3 : 1 + log10(tf)")
plt.xlabel("tf")
plt.ylabel("Composante TF")
plt.title("Saturation du TF (b = 0.75, document de longueur moyenne)")
plt.ylim(0, 12)
plt.legend()
plt.grid(alpha=0.3)
finir_graphe("ex5_saturation_tf.png")

# EXERCICE 6 : NORMALISATION DE LONGUEUR (paramètre b)

mots_court = ["blockchain"] * 3 + ["mot%d" % i for i in range(3)]
mots_long = ["blockchain"] * 3 + ["mot%d" % i for i in range(57)]
corpus6 = {"court": " ".join(mots_court), "long": " ".join(mots_long)}

index6 = construire_index_enrichi(corpus6, use_stopwords=False)
len6, avgdl6 = construire_stats(corpus6, use_stopwords=False)
N6 = len(corpus6)
print("\n========== EXERCICE 6 : NORMALISATION DE LONGUEUR ==========")
print(f"|court| = {len6['court']}   |long| = {len6['long']}   avgdl = {avgdl6}")

print(f"\n{'b':<7}{'K court':<10}{'K long':<10}{'TF court':<11}{'TF long':<10}"
      f"{'score court':<13}{'score long':<12}{'rho(b)'}")
valeurs_b = [0, 0.25, 0.5, 0.75, 1]
for b in valeurs_b:
    kc = facteur_longueur(len6["court"], avgdl6, 1.2, b)
    kl = facteur_longueur(len6["long"], avgdl6, 1.2, b)
    tc = composante_tf(3, len6["court"], avgdl6, 1.2, b)
    tl = composante_tf(3, len6["long"], avgdl6, 1.2, b)
    sc = bm25_scores("blockchain", index6, len6, avgdl6, N6, k1=1.2, b=b, use_stopwords=False)
    rho = sc["court"] / sc["long"]
    print(f"{b:<7}{kc:<10.4f}{kl:<10.4f}{tc:<11.4f}{tl:<10.4f}"
          f"{sc['court']:<13.4f}{sc['long']:<12.4f}{rho:.4f}")

# Graphique du ratio rho(b) pour b de 0 à 1
b_fin = [i / 20 for i in range(21)]
rho_fin = []
for b in b_fin:
    sc = bm25_scores("blockchain", index6, len6, avgdl6, N6, k1=1.2, b=b, use_stopwords=False)
    rho_fin.append(sc["court"] / sc["long"])
plt.figure(figsize=(7, 4.5))
plt.plot(b_fin, rho_fin, "o-")
plt.axhline(1, color="gray", linestyle="--")
plt.xlabel("b")
plt.ylabel("rho(b) = score(court) / score(long)")
plt.title("Effet de b : court contre long (3 occurrences chacun, k1 = 1.2)")
plt.grid(alpha=0.3)
finir_graphe("ex6_ratio_b.png")

# EXERCICE 7 : BM25 CONTRE TF-IDF + COSINUS

print("\n========== EXERCICE 7 : TF-IDF cosinus contre BM25 ==========")

resume7 = []

for qid, q in queries.items():
    cos_complet = dict(search_cosinus(q, k=N))
    bm_complet = bm25_scores(q, index_inverse, doc_len, avgdl, N)

    top_cos = classer(cos_complet)[:5]
    top_bm = classer(bm_complet)[:5]

    print("\nQuery >", q)
    print(f"{'Rank':<5}| {'TF-IDF cosinus':<22}| BM25 (k1=1.2, b=0.75)")
    print("-----+" + "-" * 23 + "+" + "-" * 24)
    for i in range(5):
        a = f"{top_cos[i]} {cos_complet[top_cos[i]]:.4f}" if i < len(top_cos) else "-"
        c = f"{top_bm[i]} {bm_complet[top_bm[i]]:.4f}" if i < len(top_bm) else "-"
        print(f"{i + 1:<5}| {a:<22}| {c}")


    communs = len(set(top_cos) & set(top_bm))

    liste = [d for d in documents if bm_complet.get(d, 0) > 0 or cos_complet.get(d, 0) > 0]
    v_cos = [cos_complet.get(d, 0) for d in liste]
    v_bm = [bm_complet.get(d, 0) for d in liste]
    rang_cos = rankdata([-x for x in v_cos])
    rang_bm = rankdata([-x for x in v_bm])
    rho_s = spearmanr(rang_cos, rang_bm).correlation


    ecarts = {d: abs(rc - rb) for d, rc, rb in zip(liste, rang_cos, rang_bm)}
    d_max = max(ecarts, key=lambda d: (ecarts[d], -num_id(d)))
    rc = rang_cos[liste.index(d_max)]
    rb = rang_bm[liste.index(d_max)]
    tfs = {t: index_inverse[t]["postings"].get(d_max, {}).get("tf", 0)
           for t in dict.fromkeys(preprocess(q)) if t in index_inverse}

    print(f"Documents communs aux Top-5 : {communs}/{min(5, len(liste))}   Spearman = {rho_s:.4f}")
    print(f"Plus gros changement de rang : {d_max} (rang cosinus {rc:.1f} -> rang BM25 {rb:.1f}), "
          f"|D| = {doc_len[d_max]} (avgdl = {avgdl:.2f}), tf = {tfs}")
    resume7.append((q, communs, rho_s, d_max))

# EXERCICE 8 : JUGEMENTS DE PERTINENCE (qrels)

qrels = {
    "Q1": {"D2": 2, "D3": 2, "D7": 2, "D21": 2, "D1": 1, "D6": 1, "D12": 1, "D13": 1, "D17": 1},
    "Q2": {"D8": 2, "D9": 2, "D17": 2, "D22": 1, "D2": 1, "D13": 1, "D25": 1},
    "Q3": {"D19": 2, "D14": 2, "D4": 1, "D20": 1, "D23": 1},
    "Q4": {"D15": 2, "D3": 2},
    "Q5": {"D6": 2, "D23": 2, "D16": 1, "D5": 1},
    "Q6": {"D10": 2, "D11": 2, "D1": 2, "D18": 1, "D5": 1},
    "Q7": {"D17": 2, "D8": 2, "D7": 2, "D9": 1, "D21": 1},
    "Q8": {"D16": 2, "D5": 2, "D6": 1, "D23": 1, "D12": 1, "D24": 1},
}

# Écriture des fichiers queries.tsv et qrels.tsv
with open(chemin("queries.tsv"), "w", encoding="utf-8") as f:
    f.write("QueryID\tTexte\n")
    for qid, q in queries.items():
        f.write(f"{qid}\t{q}\n")

with open(chemin("qrels.tsv"), "w", encoding="utf-8") as f:
    f.write("QueryID\tDocID\tGrade\n")
    for qid, jugements in qrels.items():
        for doc_id, grade in sorted(jugements.items(), key=lambda x: num_id(x[0])):
            f.write(f"{qid}\t{doc_id}\t{grade}\n")


def charger_qrels(nom):
    # Relecture du fichier qrels.tsv -> dict QueryID -> {DocID: grade}
    resultat = {}
    with open(chemin(nom), "r", encoding="utf-8") as f:
        next(f)   # ligne d'en-tête
        for ligne in f:
            if ligne.strip():
                qid, doc_id, grade = ligne.split()
                resultat.setdefault(qid, {})[doc_id] = int(grade)
    return resultat


qrels = charger_qrels("qrels.tsv")

print("\n========== EXERCICE 8 : QRELS ==========")
for qid, q in queries.items():
    nb2 = sum(1 for g in qrels[qid].values() if g == 2)
    nb1 = sum(1 for g in qrels[qid].values() if g == 1)
    print(f"{qid} : {q:<36} grade 2 : {nb2}   grade 1 : {nb1}")
print("Fichiers créés : queries.tsv et qrels.tsv")


# EXERCICE 9 : METRIQUES D'EVALUATION


def pertinents(qrels_q):
    return {d for d, g in qrels_q.items() if g >= 1}


def precision_at_k(ranking, qrels_q, k):
    rel = pertinents(qrels_q)
    return sum(1 for d in ranking[:k] if d in rel) / k


def recall_at_k(ranking, qrels_q, k):
    rel = pertinents(qrels_q)
    if not rel:
        return 0
    return sum(1 for d in ranking[:k] if d in rel) / len(rel)


def average_precision(ranking, qrels_q):
    rel = pertinents(qrels_q)
    if not rel:
        return 0
    somme = 0
    for i, d in enumerate(ranking, start=1):
        if d in rel:
            somme += precision_at_k(ranking, qrels_q, i)   # P@i aux rangs pertinents
    return somme / len(rel)


def dcg_at_k(grades, k):
    return sum(g / math.log2(i + 1) for i, g in enumerate(grades[:k], start=1))


def ndcg_at_k(ranking, qrels_q, k):
    grades_obtenus = [qrels_q.get(d, 0) for d in ranking[:k]]
    grades_ideaux = sorted(qrels_q.values(), reverse=True)   # classement idéal
    idcg = dcg_at_k(grades_ideaux, k)
    if idcg == 0:
        return 0
    return dcg_at_k(grades_obtenus, k) / idcg

qrels_test = {"a": 2, "b": 2, "c": 1, "d": 1}
ranking_test = ["a", "x", "c", "b", "y"]

print("\n========== EXERCICE 9 : METRIQUES ==========")
p5 = precision_at_k(ranking_test, qrels_test, 5)
r5 = recall_at_k(ranking_test, qrels_test, 5)
ap5 = average_precision(ranking_test, qrels_test)
nd5 = ndcg_at_k(ranking_test, qrels_test, 5)
print(f"Test : P@5 = {p5:.4f}  R@5 = {r5:.4f}  AP = {ap5:.4f}  nDCG@5 = {nd5:.4f}")
assert abs(p5 - 0.6000) < 1e-3
assert abs(r5 - 0.7500) < 1e-3
assert abs(ap5 - 0.6042) < 1e-3
assert abs(nd5 - 0.8017) < 1e-3
print("Test unitaire des métriques : OK")


# --- Trois modèles de recherche, chacun renvoie le classement complet ---
def modele_booleen(q):
    return recherche_booleenne_and(q, index_inverse)


def modele_tfidf(q):
    return [d for d, _ in search_cosinus(q, k=N)]


def modele_bm25(q, k1=1.2, b=0.75):
    return classer(bm25_scores(q, index_inverse, doc_len, avgdl, N, k1, b))


def evaluer(modele, liste_qid, k=5):
    p = r = ap = nd = 0
    for qid in liste_qid:
        ranking = modele(queries[qid])
        p += precision_at_k(ranking, qrels[qid], k)
        r += recall_at_k(ranking, qrels[qid], k)
        ap += average_precision(ranking, qrels[qid])
        nd += ndcg_at_k(ranking, qrels[qid], k)
    n = len(liste_qid)
    return p / n, r / n, ap / n, nd / n


tous_qid = list(queries)
modeles = [("Booléen AND", modele_booleen),
           ("TF-IDF + cosinus", modele_tfidf),
           ("BM25 (1,2 ; 0,75)", modele_bm25)]

print(f"\n{'Modèle':<22}{'P@5':<9}{'R@5':<9}{'MAP':<9}{'nDCG@5'}")
for nom, fonction in modeles:
    p, r, m, nd = evaluer(fonction, tous_qid)
    print(f"{nom:<22}{p:<9.4f}{r:<9.4f}{m:<9.4f}{nd:.4f}")
print("(Booléen AND : l'ordre des résultats est celui des DocID, sans score.)")

# Détail par requête (AP) pour comparer TF-IDF et BM25
print(f"\n{'Requête':<8}{'AP booléen':<13}{'AP TF-IDF':<13}{'AP BM25':<13}{'Vainqueur'}")
for qid in tous_qid:
    ap_b = average_precision(modele_booleen(queries[qid]), qrels[qid])
    ap_t = average_precision(modele_tfidf(queries[qid]), qrels[qid])
    ap_m = average_precision(modele_bm25(queries[qid]), qrels[qid])
    if abs(ap_t - ap_m) < 1e-9:
        gagnant = "égalité"
    else:
        gagnant = "TF-IDF" if ap_t > ap_m else "BM25"
    print(f"{qid:<8}{ap_b:<13.4f}{ap_t:<13.4f}{ap_m:<13.4f}{gagnant}")

# Exemple : même P@5 mais AP différente
exemple_qrels = {"r1": 1, "r2": 1}
classement_A = ["r1", "r2", "x1", "x2", "x3"]
classement_B = ["x1", "x2", "x3", "r1", "r2"]
print("\nExemple : deux Top-5 avec la même P@5")
for nom, c in (("A", classement_A), ("B", classement_B)):
    print(f"  Classement {nom} : P@5 = {precision_at_k(c, exemple_qrels, 5):.2f}   "
          f"AP = {average_precision(c, exemple_qrels):.4f}")

gagne_tfidf = [qid for qid in tous_qid
               if average_precision(modele_tfidf(queries[qid]), qrels[qid])
               > average_precision(modele_bm25(queries[qid]), qrels[qid]) + 1e-9]
gagne_bm25 = [qid for qid in tous_qid
              if average_precision(modele_bm25(queries[qid]), qrels[qid])
              > average_precision(modele_tfidf(queries[qid]), qrels[qid]) + 1e-9]
print("\nRequêtes où TF-IDF bat BM25 :", gagne_tfidf if gagne_tfidf else "aucune")
print("Requêtes où BM25 bat TF-IDF :", gagne_bm25 if gagne_bm25 else "aucune")

# EXERCICE 10 : OPTIMISER k1 ET b (recherche en grille)


def map_bm25(k1, b, liste_qid):
    total = 0
    for qid in liste_qid:
        ranking = modele_bm25(queries[qid], k1, b)
        total += average_precision(ranking, qrels[qid])
    return total / len(liste_qid)


grille_k1 = [0.5, 0.8, 1.2, 1.6, 2.0]
grille_b = [0, 0.25, 0.5, 0.75, 1]

print("\n========== EXERCICE 10 : RECHERCHE EN GRILLE ==========")

matrice = [[map_bm25(k1, b, tous_qid) for b in grille_b] for k1 in grille_k1]

print("MAP (8 requêtes) : lignes = k1, colonnes = b")
print(f"{'k1\\b':<7}" + "".join(f"{b:<9}" for b in grille_b))
for k1, ligne in zip(grille_k1, matrice):
    print(f"{k1:<7}" + "".join(f"{v:<9.4f}" for v in ligne))

# Carte de chaleur
plt.figure(figsize=(6.5, 5))
plt.imshow(matrice, cmap="YlGnBu", aspect="auto")
plt.colorbar(label="MAP")
plt.xticks(range(len(grille_b)), grille_b)
plt.yticks(range(len(grille_k1)), grille_k1)
plt.xlabel("b")
plt.ylabel("k1")
plt.title("MAP selon (k1, b) - 8 requêtes")
for i in range(len(grille_k1)):
    for j in range(len(grille_b)):
        plt.text(j, i, f"{matrice[i][j]:.3f}", ha="center", va="center", fontsize=8)
finir_graphe("ex10_heatmap_map.png")

# 3. Apprentissage (Q1-Q5) et test (Q6-Q8)
qid_app = ["Q1", "Q2", "Q3", "Q4", "Q5"]
qid_test = ["Q6", "Q7", "Q8"]

meilleur = None
meilleur_map = -1
for k1 in grille_k1:
    for b in grille_b:
        valeur = map_bm25(k1, b, qid_app)
        if valeur > meilleur_map + 1e-12:      # on garde le premier en cas d'égalité
            meilleur, meilleur_map = (k1, b), valeur

print(f"\nMeilleur couple sur l'apprentissage : k1 = {meilleur[0]}, b = {meilleur[1]}")
print(f"{'Configuration':<26}{'MAP apprentissage':<20}{'MAP test'}")
print(f"{'Défaut (1,2 ; 0,75)':<26}{map_bm25(1.2, 0.75, qid_app):<20.4f}{map_bm25(1.2, 0.75, qid_test):.4f}")
print(f"{'Meilleur couple trouvé':<26}{map_bm25(*meilleur, qid_app):<20.4f}{map_bm25(*meilleur, qid_test):.4f}")

# Le meilleur couple en test serait-il le même ?
meilleur_test, meilleur_map_test = None, -1
for k1 in grille_k1:
    for b in grille_b:
        valeur = map_bm25(k1, b, qid_test)
        if valeur > meilleur_map_test + 1e-12:
            meilleur_test, meilleur_map_test = (k1, b), valeur
print(f"Meilleur couple si on optimisait sur le test : k1 = {meilleur_test[0]}, "
      f"b = {meilleur_test[1]} (MAP test = {meilleur_map_test:.4f})")

# EXERCICE 11 : PSEUDO-RELEVANCE FEEDBACK

def bm25_avec_expansion(query, m=3, e=5, alpha=0.5, k1=1.2, b=0.75):
    # 1. Première recherche BM25 : on garde les m premiers documents (F)
    scores = bm25_scores(query, index_inverse, doc_len, avgdl, N, k1, b)
    F = classer(scores)[:m]

    # 2. Termes absents de la requête, classés par poids TF-IDF cumulé
    termes_requete = set(preprocess(query))
    poids_cumules = {}
    for terme, donnees in index_inverse.items():
        if terme in termes_requete:
            continue
        for d in F:
            if d in donnees["postings"]:
                tf = donnees["postings"][d]["tf"]
                w = (1 + math.log10(tf)) * math.log10(N / donnees["df"])
                poids_cumules[terme] = poids_cumules.get(terme, 0) + w
    meilleurs = sorted(poids_cumules.items(), key=lambda x: (-x[1], x[0]))[:e]
    ajoutes = [t for t, _ in meilleurs]

    # 3. On ajoute les termes de E avec le poids alpha
    nouveaux_scores = dict(scores)
    for t in ajoutes:
        idf = idf_bm25(t, index_inverse, N)
        for d, info in index_inverse[t]["postings"].items():
            K = facteur_longueur(doc_len[d], avgdl, k1, b)
            tf = info["tf"]
            nouveaux_scores[d] = nouveaux_scores.get(d, 0) + alpha * idf * tf * (k1 + 1) / (tf + K)

    return classer(nouveaux_scores), ajoutes


print("\n========== EXERCICE 11 (BONUS) : PSEUDO-RELEVANCE FEEDBACK ==========")
print(f"{'Requête':<8}{'AP sans':<10}{'AP avec':<10}{'Différence':<12}Termes ajoutés")
total_sans = total_avec = 0
for qid in tous_qid:
    sans = average_precision(modele_bm25(queries[qid]), qrels[qid])
    classement, ajoutes = bm25_avec_expansion(queries[qid])
    avec = average_precision(classement, qrels[qid])
    total_sans += sans
    total_avec += avec
    print(f"{qid:<8}{sans:<10.4f}{avec:<10.4f}{avec - sans:<+12.4f}{', '.join(ajoutes)}")
print(f"\nMAP sans expansion : {total_sans / len(tous_qid):.4f}")
print(f"MAP avec expansion : {total_avec / len(tous_qid):.4f}")

