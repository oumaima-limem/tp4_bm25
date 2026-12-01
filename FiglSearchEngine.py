# ============================================================
# TP4 - Exercice 12 : FIGL SEARCH ENGINE V3
# Trois modèles : TF-IDF cosinus, BM25, Booléen AND
# Fichiers nécessaires dans le même dossier :
#   documents.tsv, queries.tsv, qrels.tsv
# ============================================================

import math
import os
import re


class FiglSearchEngine:

    # Mots qu'on ne garde pas dans l'index
    STOP_WORDS = {
        "the", "is", "are", "a", "an", "and", "or", "of", "in", "on",
        "to", "for", "with", "use", "using", "as", "by", "this", "that"
    }

    # ========================================================
    # 1. CONSTRUCTION (faite une seule fois au lancement)
    # ========================================================
    def __init__(self):
        # Dossier du fichier python (pour trouver documents.tsv)
        self.dossier = os.path.dirname(os.path.abspath(__file__))

        # Réglages qu'on peut changer pendant l'utilisation
        self.modele = 2      # 1 = TF-IDF, 2 = BM25, 3 = Booléen
        self.k = 5           # nombre de résultats affichés
        self.k1 = 1.2        # paramètre k1 de BM25
        self.b = 0.75        # paramètre b de BM25

        # Lire les documents
        self.documents = {}
        self.charger_documents()
        self.N = len(self.documents)

        # Construire l'index et les longueurs des documents
        self.index = {}      # terme -> {"df": ..., "postings": {doc: tf}}
        self.doc_len = {}    # doc -> nombre de termes indexés
        self.construire_index()

        # Longueur moyenne des documents
        self.avgdl = sum(self.doc_len.values()) / self.N

        # Préparer les vecteurs TF-IDF
        self.poids_docs = {}   # doc -> {terme: poids TF-IDF}
        self.normes_docs = {}  # doc -> norme du vecteur
        self.preparer_tfidf()

    def charger_documents(self):
        # Chaque ligne : DocID puis le texte
        chemin = os.path.join(self.dossier, "documents.tsv")
        with open(chemin, "r", encoding="utf-8") as fichier:
            for ligne in fichier:
                ligne = ligne.strip()
                if ligne:
                    doc_id, texte = ligne.split(maxsplit=1)
                    self.documents[doc_id] = texte

    def preprocess(self, texte):
        # Minuscules, découpage en mots, suppression des stopwords
        mots = re.findall(r"\b[a-z0-9]+\b", texte.lower())
        resultat = []
        for mot in mots:
            if mot not in self.STOP_WORDS:
                resultat.append(mot)
        return resultat

    def numero(self, doc_id):
        # "D12" devient 12 (sert à trier D2 avant D10)
        return int(doc_id[1:])

    def construire_index(self):
        for doc_id, texte in self.documents.items():
            termes = self.preprocess(texte)
            self.doc_len[doc_id] = len(termes)   # longueur du document

            for terme in termes:
                # Nouveau terme : on crée son entrée
                if terme not in self.index:
                    self.index[terme] = {"df": 0, "postings": {}}
                # Nouveau document pour ce terme : df + 1
                if doc_id not in self.index[terme]["postings"]:
                    self.index[terme]["df"] += 1
                    self.index[terme]["postings"][doc_id] = 0
                # On compte une occurrence de plus (tf)
                self.index[terme]["postings"][doc_id] += 1

    # ========================================================
    # 2. IDF
    # ========================================================
    def idf_tfidf(self, terme):
        # IDF classique du TP3
        df = self.index[terme]["df"]
        return math.log10(self.N / df)

    def idf_bm25(self, terme):
        # IDF de BM25 (toujours positif)
        df = self.index[terme]["df"]
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    # ========================================================
    # 3. MODELE 1 : TF-IDF + COSINUS
    # ========================================================
    def preparer_tfidf(self):
        # Poids TF-IDF de chaque terme dans chaque document
        for doc_id in self.documents:
            self.poids_docs[doc_id] = {}

        for terme in self.index:
            idf = self.idf_tfidf(terme)
            for doc_id, tf in self.index[terme]["postings"].items():
                self.poids_docs[doc_id][terme] = (1 + math.log10(tf)) * idf

        # Norme de chaque vecteur document
        for doc_id in self.documents:
            somme = 0
            for poids in self.poids_docs[doc_id].values():
                somme += poids * poids
            self.normes_docs[doc_id] = math.sqrt(somme)

    def recherche_tfidf(self, requete):
        # Compter les termes de la requête (seulement ceux de l'index)
        tf_requete = {}
        for terme in self.preprocess(requete):
            if terme in self.index:
                tf_requete[terme] = tf_requete.get(terme, 0) + 1

        # Poids TF-IDF de la requête
        poids_q = {}
        for terme, tf in tf_requete.items():
            poids_q[terme] = (1 + math.log10(tf)) * self.idf_tfidf(terme)

        # Norme de la requête
        somme = 0
        for poids in poids_q.values():
            somme += poids * poids
        norme_q = math.sqrt(somme)
        if norme_q == 0:
            return []

        # Similarité cosinus avec chaque document
        scores = {}
        for doc_id in self.documents:
            produit = 0
            for terme, poids in poids_q.items():
                produit += poids * self.poids_docs[doc_id].get(terme, 0)
            if produit > 0:
                scores[doc_id] = produit / (norme_q * self.normes_docs[doc_id])

        return self.trier(scores)

    # ========================================================
    # 4. MODELE 2 : BM25
    # ========================================================
    def facteur_k(self, doc_id):
        # K = k1 * (1 - b + b * longueur_doc / longueur_moyenne)
        return self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)

    def contribution(self, terme, doc_id):
        # Part d'UN terme dans le score BM25 d'UN document
        postings = self.index[terme]["postings"]
        if doc_id not in postings:
            return 0
        tf = postings[doc_id]
        idf = self.idf_bm25(terme)
        return idf * tf * (self.k1 + 1) / (tf + self.facteur_k(doc_id))

    def termes_requete(self, requete):
        # Termes de la requête sans doublon et présents dans l'index
        liste = []
        for terme in self.preprocess(requete):
            if terme in self.index and terme not in liste:
                liste.append(terme)
        return liste

    def recherche_bm25(self, requete):
        scores = {}
        # On ne regarde que les documents qui contiennent un terme de la requête
        for terme in self.termes_requete(requete):
            for doc_id in self.index[terme]["postings"]:
                ajout = self.contribution(terme, doc_id)
                scores[doc_id] = scores.get(doc_id, 0) + ajout
        return self.trier(scores)

    # ========================================================
    # 5. MODELE 3 : BOOLEEN AND
    # ========================================================
    def recherche_booleen(self, requete):
        # Termes de la requête sans doublon
        termes = []
        for terme in self.preprocess(requete):
            if terme not in termes:
                termes.append(terme)
        if not termes:
            return []

        # On garde les documents qui contiennent TOUS les termes
        resultat = None
        for terme in termes:
            if terme not in self.index:
                return []
            docs_du_terme = set(self.index[terme]["postings"])
            if resultat is None:
                resultat = docs_du_terme
            else:
                resultat = resultat & docs_du_terme

        # Pas de score : ordre des DocID
        liste = sorted(resultat, key=self.numero)
        return [(doc_id, None) for doc_id in liste]

    # ========================================================
    # 6. RECHERCHE SELON LE MODELE CHOISI
    # ========================================================
    def trier(self, scores):
        # Score le plus grand en premier (si égalité : ordre des DocID)
        ordre = sorted(scores, key=lambda d: (-scores[d], self.numero(d)))
        return [(doc_id, scores[doc_id]) for doc_id in ordre]

    def rechercher(self, requete):
        # Renvoie la liste complète de (DocID, score)
        if self.modele == 1:
            return self.recherche_tfidf(requete)
        if self.modele == 2:
            return self.recherche_bm25(requete)
        return self.recherche_booleen(requete)

    def nom_modele(self):
        if self.modele == 1:
            return "TF-IDF cosinus"
        if self.modele == 2:
            return f"BM25 (k1={self.k1}, b={self.b})"
        return "Booléen AND"

    # ========================================================
    # 7. EVALUATION (commande :eval)
    # ========================================================
    def precision_at_k(self, ranking, qrels_q, k):
        # Nombre de pertinents dans le top-k divisé par k
        pertinents = 0
        for doc_id in ranking[:k]:
            if qrels_q.get(doc_id, 0) >= 1:
                pertinents += 1
        return pertinents / k

    def average_precision(self, ranking, qrels_q):
        # Nombre total de documents pertinents pour la requête
        total = 0
        for grade in qrels_q.values():
            if grade >= 1:
                total += 1
        if total == 0:
            return 0

        somme = 0
        trouves = 0
        for rang, doc_id in enumerate(ranking, start=1):
            if qrels_q.get(doc_id, 0) >= 1:
                trouves += 1
                somme += trouves / rang   # précision à ce rang
        return somme / total

    def dcg(self, grades, k):
        total = 0
        for rang, grade in enumerate(grades[:k], start=1):
            total += grade / math.log2(rang + 1)
        return total

    def ndcg_at_k(self, ranking, qrels_q, k):
        # Grades obtenus dans le classement du modèle
        obtenus = [qrels_q.get(doc_id, 0) for doc_id in ranking[:k]]
        # Classement idéal : les meilleurs grades en premier
        ideal = sorted(qrels_q.values(), reverse=True)
        idcg = self.dcg(ideal, k)
        if idcg == 0:
            return 0
        return self.dcg(obtenus, k) / idcg

    def lire_evaluation(self):
        # Lire queries.tsv : QueryID <tab> texte
        requetes = {}
        with open(os.path.join(self.dossier, "queries.tsv"), "r", encoding="utf-8") as f:
            next(f)   # on saute la première ligne (en-tête)
            for ligne in f:
                if ligne.strip():
                    qid, texte = ligne.rstrip("\n").split("\t", 1)
                    requetes[qid] = texte

        # Lire qrels.tsv : QueryID DocID Grade
        qrels = {}
        with open(os.path.join(self.dossier, "qrels.tsv"), "r", encoding="utf-8") as f:
            next(f)
            for ligne in f:
                if ligne.strip():
                    qid, doc_id, grade = ligne.split()
                    if qid not in qrels:
                        qrels[qid] = {}
                    qrels[qid][doc_id] = int(grade)
        return requetes, qrels

    def evaluer(self):
        try:
            requetes, qrels = self.lire_evaluation()
        except FileNotFoundError:
            print("queries.tsv ou qrels.tsv est introuvable.")
            return

        total_p = 0
        total_ap = 0
        total_ndcg = 0

        # On évalue le modèle courant sur chaque requête
        for qid, texte in requetes.items():
            ranking = [doc_id for doc_id, score in self.rechercher(texte)]
            total_p += self.precision_at_k(ranking, qrels[qid], 5)
            total_ap += self.average_precision(ranking, qrels[qid])
            total_ndcg += self.ndcg_at_k(ranking, qrels[qid], 5)

        n = len(requetes)
        print(f"\nEvaluation de : {self.nom_modele()} sur {n} requêtes")
        print(f"  P@5    = {total_p / n:.4f}")
        print(f"  MAP    = {total_ap / n:.4f}")
        print(f"  nDCG@5 = {total_ndcg / n:.4f}")

    # ========================================================
    # 8. AFFICHAGE
    # ========================================================
    def afficher_entete(self):
        print("\n========================================")
        print("          FIGL SEARCH ENGINE V3")
        print("========================================")
        print("Documents indexed :", self.N)
        print("Vocabulary size   :", len(self.index))
        print(f"avgdl             : {self.avgdl:.4f}")
        print("Model : [1] TF-IDF cosinus  [2] BM25  [3] Booléen AND")
        print("Commandes : :model 2   :k 5   :params 1.2 0.75   :eval   :quit")
        print("----------------------------------------")
        print("Modèle courant :", self.nom_modele(), "| k =", self.k)

    def afficher_resultats(self, requete):
        resultats = self.rechercher(requete)

        print(f"\nRésultats pour : {requete}")
        print(f"Modèle : {self.nom_modele()} | k = {self.k}")
        print("----------------------------------------")

        if not resultats:
            print("Aucun document trouvé.")
            return

        termes = self.termes_requete(requete)

        # On affiche seulement les k premiers
        for rang, (doc_id, score) in enumerate(resultats[:self.k], start=1):
            if score is None:
                print(f"\n{rang}. {doc_id}  (booléen : pas de score)")
            else:
                print(f"\n{rang}. {doc_id}  score = {score:.4f}")
            print(self.documents[doc_id])

            # Avec BM25 : contribution de chaque terme de la requête
            if self.modele == 2:
                parties = []
                for terme in termes:
                    valeur = self.contribution(terme, doc_id)
                    parties.append((terme, valeur))
                parties.sort(key=lambda x: -x[1])   # plus grande contribution d'abord
                texte = " | ".join(f"{t}: {v:.2f}" for t, v in parties)
                print(f"[{texte}]")

        print("\n----------------------------------------")
        print(f"{len(resultats)} document(s) trouvé(s) au total.")

    # ========================================================
    # 9. COMMANDES (:model, :k, :params, :eval, :quit)
    # ========================================================
    def traiter_commande(self, saisie):
        # Renvoie False pour arrêter le programme, sinon True
        mots = saisie.split()
        commande = mots[0].lower()
        arguments = mots[1:]

        if commande == ":quit":
            print("Fermeture du moteur.")
            return False

        elif commande == ":model":
            if len(arguments) == 1 and arguments[0] in ("1", "2", "3"):
                self.modele = int(arguments[0])
                print("Modèle choisi :", self.nom_modele())
            else:
                print("Usage : :model 1 (TF-IDF) | :model 2 (BM25) | :model 3 (Booléen)")

        elif commande == ":k":
            if len(arguments) == 1 and arguments[0] in ("3", "5", "10"):
                self.k = int(arguments[0])
                print("k =", self.k)
            else:
                print("Usage : :k 3 | :k 5 | :k 10")

        elif commande == ":params":
            try:
                k1 = float(arguments[0])
                b = float(arguments[1])
            except (IndexError, ValueError):
                print("Usage : :params k1 b   exemple : :params 1.2 0.75")
                return True
            # k1 doit être positif et b entre 0 et 1
            if k1 < 0 or b < 0 or b > 1:
                print("Valeurs invalides : k1 >= 0 et 0 <= b <= 1")
                return True
            self.k1 = k1
            self.b = b
            print(f"Paramètres BM25 : k1 = {self.k1}, b = {self.b}")

        elif commande == ":eval":
            self.evaluer()

        else:
            print("Commande inconnue. Commandes : :model :k :params :eval :quit")

        return True

    # ========================================================
    # 10. BOUCLE PRINCIPALE
    # ========================================================
    def lancer(self):
        self.afficher_entete()

        while True:
            try:
                saisie = input("\nQuery > ").strip()
            except EOFError:
                break

            if saisie == "":
                print("Veuillez saisir une requête.")
            elif saisie.startswith(":"):
                if not self.traiter_commande(saisie):
                    break
            elif saisie.lower() == "exit":
                print("Fermeture du moteur.")
                break
            else:
                self.afficher_resultats(saisie)


# Lancement du moteur
if __name__ == "__main__":
    moteur = FiglSearchEngine()
    moteur.lancer()