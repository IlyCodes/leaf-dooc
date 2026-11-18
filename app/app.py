"""
LeafDoc - Application Web Streamlit
====================================
Interface utilisateur moderne et conviviale pour le diagnostic foliaire :
- Téléversement d'image (drag & drop ou sélection).
- Appel à l'API REST FastAPI.
- Affichage de la prédiction, du score de confiance et du Top 3.
- Visualisation interactive d'explicabilité Grad-CAM côte-à-côte.
- Fiche de conseils agronomiques complète (bio, conventionnel, prophylaxie).
- Explorateur d'encyclopédie des 17 pathologies.
"""

import io
import base64
import requests
import streamlit as st
from PIL import Image

from app.config import (
    API_BASE_URL,
    API_PREDICT_ENDPOINT,
    API_HEALTH_ENDPOINT,
    API_DISEASES_ENDPOINT
)

# -------------------------------------------------------------
# Configuration de la page Streamlit
# -------------------------------------------------------------
st.set_page_config(
    page_title="LeafDoc - Diagnostic Foliaire IA",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2E7D32;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .badge-healthy {
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }
    .badge-disease {
        background-color: #FFEBEE;
        color: #C62828;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }
    .metric-card {
        background-color: #F8F9FA;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #2E7D32;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------
# Fonctions d'interaction avec l'API REST
# -------------------------------------------------------------
def check_api_health():
    """Interroge l'endpoint de santé de l'API FastAPI."""
    try:
        resp = requests.get(API_HEALTH_ENDPOINT, timeout=2)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def query_prediction_api(image_bytes: bytes, gradcam: bool = True):
    """Envoie l'image au backend FastAPI pour diagnostic."""
    files = {"file": ("leaf.jpg", image_bytes, "image/jpeg")}
    params = {"gradcam": str(gradcam).lower()}
    response = requests.post(API_PREDICT_ENDPOINT, files=files, params=params, timeout=30)
    if response.status_code == 200:
        return response.json()
    else:
        raise RuntimeError(f"Erreur API ({response.status_code}): {response.text}")


def fetch_diseases_catalog():
    """Récupère l'encyclopédie des pathologies depuis l'API."""
    try:
        resp = requests.get(API_DISEASES_ENDPOINT, timeout=3)
        if resp.status_code == 200:
            return resp.json().get("diseases", {})
    except Exception:
        pass
    return {}


# -------------------------------------------------------------
# Barre Latérale (Sidebar)
# -------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/leaf.png", width=64)
    st.title("LeafDoc Assistant")
    st.caption("Intelligence Artificielle & Agronomie")

    st.markdown("---")
    st.subheader("📡 État du Serveur")
    health = check_api_health()
    if health and health.get("status") == "healthy":
        st.success("🟢 API FastAPI Connectée")
        if health.get("model_loaded"):
            st.info(f"🧠 Modèle actif ({health.get('classes_count')} classes)")
        else:
            st.warning("⚠️ Modèle non chargé (Entraînez d'abord le CNN)")
    else:
        st.error("🔴 API Backend Inaccessible")
        st.caption(f"Lancez l'API : `uvicorn api.main:app --reload` sur `{API_BASE_URL}`")

    st.markdown("---")
    st.subheader("🌾 Cultures Prises en Charge")
    st.markdown("""
    - 🍅 **Tomate** (10 pathologies/états)
    - 🥔 **Pomme de terre** (3 pathologies/états)
    - 🍇 **Vigne** (4 pathologies/états)
    """)

    st.markdown("---")
    st.caption("Développé pour l'assistance agronomique de précision.")


# -------------------------------------------------------------
# Corps Principal de l'Application
# -------------------------------------------------------------
tab_diagnostic, tab_encyclopedie = st.tabs(["🔍 Diagnostic & Explicabilité", "📚 Encyclopédie des Pathologies"])

# -------------------------------------------------------------
# ONGLET 1 : DIAGNOSTIC
# -------------------------------------------------------------
with tab_diagnostic:
    st.markdown('<div class="main-header">Diagnostic Instantané des Feuilles</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Téléversez une photo de feuille de Tomate, Pomme de terre ou Vigne pour identifier les pathologies foliaires.</div>', unsafe_allow_html=True)

    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.subheader("1. Photographie de la feuille")
        uploaded_file = st.file_uploader(
            "Glissez-déposez ou parcourez une image :",
            type=["jpg", "jpeg", "png"],
            help="Prenez une photo nette de la face supérieure ou inférieure de la feuille."
        )

        enable_gradcam = st.checkbox("Activer l'explicabilité visuelle (Grad-CAM)", value=True)

        image_to_process = None
        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            image_pil = Image.open(io.BytesIO(image_bytes))
            st.image(image_pil, caption="Image d'origine chargée", use_container_width=True)
            image_to_process = image_bytes

    with col_result:
        st.subheader("2. Résultats du Diagnostic")

        if image_to_process is not None:
            if st.button("🚀 Analyser la feuille", type="primary", use_container_width=True):
                if not health or not health.get("model_loaded"):
                    st.error("Impossible de lancer l'analyse : l'API FastAPI ou les poids du modèle ne sont pas disponibles.")
                else:
                    with st.spinner("Analyse CNN & calcul Grad-CAM en cours..."):
                        try:
                            diag = query_prediction_api(image_to_process, gradcam=enable_gradcam)
                            pred = diag["prediction"]
                            adv = diag["agronomic_advice"]
                            exp = diag.get("explainability", {})

                            # Statut & Confiance
                            is_healthy = pred["is_healthy"]
                            badge_class = "badge-healthy" if is_healthy else "badge-disease"
                            badge_text = "Plante Saine" if is_healthy else "Pathologie Détectée"

                            st.markdown(f"""
                            <div class="metric-card">
                                <h3>{pred['disease_name_fr']} <span class="{badge_class}">{badge_text}</span></h3>
                                <p><b>Culture :</b> {pred['crop']} &nbsp;|&nbsp; <b>Code :</b> <code>{pred['disease_code']}</code></p>
                            </div>
                            """, unsafe_allow_html=True)

                            conf = pred["confidence"]
                            st.write(f"**Indice de certitude du modèle :** `{conf * 100:.1f}%`")
                            st.progress(conf)

                            # Affichage Top-3
                            st.write("**Top 3 des probabilités :**")
                            for top in pred.get("top_3", []):
                                col_t1, col_t2 = st.columns([3, 1])
                                col_t1.caption(f"{top['rank']}. {top['class_code']}")
                                col_t2.caption(f"{top['confidence']*100:.1f}%")

                            # Visualisation Grad-CAM
                            gradcam_b64 = exp.get("gradcam_base64")
                            if gradcam_b64:
                                st.markdown("---")
                                st.write("#### 🔥 Explicabilité Visuelle (Grad-CAM)")
                                st.caption("Les zones rouges/jaunes indiquent les régions foliaires ayant motivé la classification.")
                                header, encoded = gradcam_b64.split(",", 1)
                                gradcam_bytes = base64.b64decode(encoded)
                                gradcam_img = Image.open(io.BytesIO(gradcam_bytes))
                                st.image(gradcam_img, caption="Carte de chaleur Grad-CAM superposée", use_container_width=True)

                            # Fiche de recommandation agronomique
                            st.markdown("---")
                            st.write("#### 📋 Fiche Conseil Agronomique")

                            with st.expander("🔍 Symptômes & Conditions d'apparition", expanded=True):
                                st.write(f"**Agent Pathogène :** {adv.get('nom_scientifique', 'N/A')} ({adv.get('type_agent', 'N/A')})")
                                st.write(f"**Niveau de Gravité :** {adv.get('gravite', 'N/A')}")
                                st.write(f"**Symptômes :** {adv.get('symptomes', '')}")
                                st.write(f"**Conditions Favorables :** {adv.get('conditions_favorables', '')}")

                            with st.expander("🛡️ Mesures Préventives & Prophylaxie", expanded=False):
                                for p in adv.get("traitements_preventifs", []):
                                    st.markdown(f"- {p}")

                            with st.expander("🌱 Traitements Biologiques & Biocontrôle", expanded=False):
                                for b in adv.get("traitements_biologiques", []):
                                    st.markdown(f"- {b}")

                            with st.expander("🧪 Traitements Conventionnels Homologués", expanded=False):
                                for c in adv.get("traitements_conventionnels", []):
                                    st.markdown(f"- {c}")

                        except Exception as e:
                            st.error(f"Erreur d'analyse : {str(e)}")
        else:
            st.info("Veuillez charger une photo de feuille pour afficher l'analyse.")


# -------------------------------------------------------------
# ONGLET 2 : ENCYCLOPÉDIE
# -------------------------------------------------------------
with tab_encyclopedie:
    st.markdown('<div class="main-header">Encyclopédie Agronomique des 17 Pathologies</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Consultez les fiches techniques complètes de la base de connaissances.</div>', unsafe_allow_html=True)

    catalog = fetch_diseases_catalog()

    if not catalog:
        # Fallback local direct si l'API n'est pas lancée
        from src.knowledge.agronomy_advisor import AgronomyAdvisor
        try:
            adv = AgronomyAdvisor()
            catalog = adv.get_all_diseases()
        except Exception:
            catalog = {}

    if catalog:
        filter_crop = st.selectbox("Filtrer par culture :", ["Toutes", "Tomate", "Pomme de terre", "Vigne"])

        for code, details in catalog.items():
            if filter_crop != "Toutes" and details.get("culture") != filter_crop:
                continue

            with st.expander(f"🌿 {details.get('nom_francais')} ({details.get('culture')})"):
                st.write(f"**Code interne :** `{code}`")
                st.write(f"**Agent causal :** *{details.get('nom_scientifique')}* ({details.get('type_agent')})")
                st.write(f"**Gravité :** `{details.get('gravite')}` | **Statut :** `{details.get('statut')}`")
                st.write(f"**Symptômes caractéristiques :** {details.get('symptomes')}")
                st.write(f"**Conditions météo favorisantes :** {details.get('conditions_favorables')}")

                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Prévention :**")
                    for prev in details.get("traitements_preventifs", []):
                        st.write(f"• {prev}")
                with col2:
                    st.write("**Solutions de traitement :**")
                    for bio in details.get("traitements_biologiques", []):
                        st.write(f"• *(Bio)* {bio}")
                    for conv in details.get("traitements_conventionnels", []):
                        st.write(f"• *(Conv.)* {conv}")
    else:
        st.warning("Catalogue inaccessible.")

