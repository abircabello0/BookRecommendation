import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configuration de la page Streamlit
st.set_page_config(page_title="Recommandation de Livres", layout="wide")

st.title("📚 Système de Recommandation de Livres")
st.write(
    "Entrez le titre d'un livre que vous avez aimé, et nous vous en recommanderons 5 similaires basés sur leurs descriptions !"
)


# Charger les données avec mise en cache
@st.cache_data
def load_data():
    df = pd.read_csv("goodreads_data.csv")
    df = df.dropna(subset=["Description"])
    df = df.reset_index(drop=True)
    return df


df = load_data()


# Calculer la matrice TF-IDF et la similarité
@st.cache_resource
def compute_similarity(dataframe):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(dataframe["Description"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim


cosine_sim = compute_similarity(df)


# Fonction de recommandation révisée pour extraire l'URL
def get_recommenders(titre_livre):
    try:
        idx = df[df["Book"].str.lower() == titre_livre.lower()].index[0]
    except IndexError:
        return None

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]  # Top 5
    book_indices = [i[0] for i in sim_scores]

    # On récupère le Titre, l'Auteur, la Note ET l'URL de Goodreads
    return df.iloc[book_indices][["Book", "Author", "Avg_Rating", "URL"]]


# --- INTERFACE UTILISATEUR (UI) ---

liste_livres = df["Book"].unique()
livre_selectionne = st.selectbox(
    "Sélectionnez ou tapez le titre d'un livre :", liste_livres
)

if st.button("Recommander", type="primary"):
    resultats = get_recommenders(livre_selectionne)

    if resultats is not None:
        st.write("---")
        st.subheader(f"Si vous avez aimé '{livre_selectionne}', vous aimerez :")

        # Création de 5 colonnes pour afficher les livres côte à côte comme pour les films !
        cols = st.columns(5)

        for i, (index, row) in enumerate(resultats.iterrows()):
            with cols[i]:
                # On affiche une icône de livre à la place du poster
                st.markdown("### 📖")

                # Titre du livre (coupé si trop long pour que l'affichage reste propre)
                titre = row["Book"]
                if len(titre) > 40:
                    titre = titre[:37] + "..."
                st.markdown(f"**{titre}**")

                # Auteur et Note
                st.markdown(f"*Par {row['Author']}*")
                st.markdown(f"⭐ {row['Avg_Rating']}")

                # Bouton cliquable qui ouvre la fiche du livre avec sa vraie couverture sur le web
                if pd.notna(row["URL"]):
                    st.link_button("Voir la couverture", row["URL"])

    else:
        st.error("Désolé, ce livre n'a pas pu être trouvé.")