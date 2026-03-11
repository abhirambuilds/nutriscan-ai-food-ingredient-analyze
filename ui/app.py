import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import io

# --- Page Configuration ---
st.set_page_config(
    page_title="NutriScan AI — Food Analytics",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    .main {
        background-color: #f4f7f6;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .allergen-box {
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
        background-color: #fff2f2;
        margin-bottom: 10px;
    }
    .risk-high { color: #e74c3c; font-weight: bold; }
    .risk-medium { color: #f39c12; font-weight: bold; }
    .risk-low { color: #27ae60; font-weight: bold; }
    
    h1, h2, h3 {
        color: #2c3e50;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
</style>
""", unsafe_allow_html=True)

# --- Constants & Utilities ---
API_URL = "http://127.0.0.1:8000/scan"

RISK_METRICS = {
    "HIGH": {"score": 85, "color": "#e74c3c", "desc": "Health risk detected. Limit consumption."},
    "MEDIUM": {"score": 55, "color": "#f39c12", "desc": "Moderate health risk. Consume in moderation."},
    "LOW": {"score": 20, "color": "#27ae60", "desc": "Low risk. Generally safe for regular consumption."}
}

INGREDIENT_INSIGHTS = {
    "sugar": "High sugar intake is associated with obesity, diabetes, and heart disease.",
    "palm oil": "High in saturated fats. Excessive consumption may impact cardiovascular health.",
    "salt": "High sodium intake is linked to high blood pressure and heart issues.",
    "sodium": "High sodium intake is linked to high blood pressure and heart issues.",
    "corn syrup": "Modified sugar source. Often linked to metabolic issues and weight gain.",
    "msg": "Flavor enhancer that may cause sensitivities or headaches in some individuals.",
    "nitrate": "Preservative often found in processed meats; linked to increased health risks.",
    "artificial": "Synthetically produced. May cause allergic reactions or sensitivity in some."
}

def get_insight(ingredient, risk):
    ing_lower = ingredient.lower()
    for key, value in INGREDIENT_INSIGHTS.items():
        if key in ing_lower:
            return value
    return RISK_METRICS[risk]["desc"]

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2424/2424578.png", width=100)
    st.title("NutriScan AI")
    st.markdown("---")
    st.info("AI-powered analysis of food labels to detect allergens and health risks.")
    
    st.subheader("System Info")
    st.write("Model: RandomForest (v1.0)")
    st.write("OCR Engine: Tesseract 5.5")
    
    show_raw = st.toggle("Show Raw OCR Text", value=False)

# --- Header ---
st.title("🥗 NutriScan — AI Food Ingredient Analyzer")
st.markdown("Discover what's inside your food. Simply upload a label to start analysis.")
st.markdown("---")

# --- File Uploader ---
uploaded_file = st.file_uploader("Upload Food Label Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Analysis Trigger
    with st.spinner("🚀 AI Brain analyzing label..."):
        try:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            response = requests.post(API_URL, files=files, timeout=60)
            
            if response.status_code == 200:
                data = response.json()
                
                # --- Analysis Summary Cards ---
                ingredients = data.get("ingredients", [])
                allergens = data.get("allergens", [])
                risk_mapping = data.get("risk_level", {})
                
                high_risk_count = sum(1 for r in risk_mapping.values() if r == "HIGH")
                
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Ingredients Detected", len(ingredients), delta_color="normal")
                with m2:
                    st.metric("Allergens Detected", len(allergens), delta=len(allergens), delta_color="inverse")
                with m3:
                    st.metric("High Risk Ingredients", high_risk_count, delta=high_risk_count, delta_color="inverse")

                st.markdown("---")

                # --- Layout: Preview & Allergen Warning ---
                col_left, col_right = st.columns([1, 1])

                with col_left:
                    st.subheader("📷 Uploaded Food Label")
                    image = Image.open(uploaded_file)
                    st.image(image, use_container_width=True)
                    
                    if show_raw:
                        with st.expander("📝 Raw OCR Extraction"):
                            st.code(data.get("raw_text", "No text extracted."))

                with col_right:
                    st.subheader("⚠️ Allergen Warning Panel")
                    if allergens:
                        for allergen in allergens:
                            st.error(f"**Detected Allergen:** {allergen.upper()}")
                        st.warning("Please check the label carefully if you have severe sensitivities.")
                    else:
                        st.success("✅ No common allergens detected in this label.")

                    # Risk Distribution Chart
                    st.subheader("📊 Risk Distribution")
                    if risk_mapping:
                        risk_counts = pd.Series(risk_mapping.values()).value_counts()
                        fig_pie = px.pie(
                            values=risk_counts.values, 
                            names=risk_counts.index,
                            color=risk_counts.index,
                            color_discrete_map={"HIGH": "#ff4b4b", "MEDIUM": "#ffa500", "LOW": "#2ecc71"},
                            hole=0.4
                        )
                        fig_pie.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=300)
                        st.plotly_chart(fig_pie, use_container_width=True)

                st.markdown("---")

                # --- Ingredient Dashboard ---
                st.subheader("📋 Detailed Ingredient Analysis")
                
                if ingredients:
                    # Prepare Dataframe
                    df_rows = []
                    for ing in ingredients:
                        # Normalize risk label to handle 'high', 'medium', 'low' from backend
                        raw_risk = risk_mapping.get(ing, "LOW")
                        risk_label = str(raw_risk).upper()
                        
                        # Fix for potential KeyError if risk is not in metrics
                        metric = RISK_METRICS.get(risk_label, RISK_METRICS["LOW"])
                        score = metric["score"]
                        
                        df_rows.append({
                            "Ingredient": ing.title(),
                            "Risk Level": risk_label,
                            "Risk Score (%)": score
                        })
                    
                    df = pd.DataFrame(df_rows)
                    
                    # Sort by risk
                    risk_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
                    df['sort_order'] = df['Risk Level'].map(risk_order)
                    df = df.sort_values('sort_order').drop('sort_order', axis=1)

                    tab1, tab2 = st.tabs(["📊 Risk Score Visualization", "📝 Result Table"])
                    
                    with tab1:
                        fig_bar = px.bar(
                            df, 
                            x="Risk Score (%)", 
                            y="Ingredient", 
                            color="Risk Level",
                            orientation='h',
                            color_discrete_map={"HIGH": "#ff4b4b", "MEDIUM": "#ffa500", "LOW": "#2ecc71"},
                            title="Ingredient Risk Scores"
                        )
                        fig_bar.update_layout(yaxis={'categoryorder':'total ascending'}, height=max(400, len(df)*25))
                        st.plotly_chart(fig_bar, use_container_width=True)

                    with tab2:
                        st.dataframe(df, use_container_width=True, hide_index=True)

                st.markdown("---")

                # --- Detailed Insight Cards ---
                st.subheader("💡 Ingredient Insights")
                rows = [ingredients[i:i + 3] for i in range(0, len(ingredients), 3)]
                for row in rows:
                    cols = st.columns(3)
                    for i, ing in enumerate(row):
                        raw_risk = risk_mapping.get(ing, "LOW")
                        risk = str(raw_risk).upper()
                        metric = RISK_METRICS.get(risk, RISK_METRICS["LOW"])
                        color = metric["color"]
                        insight = get_insight(ing, risk)
                        
                        with cols[i]:
                            st.markdown(f"""
                            <div style="border: 1px solid #ddd; padding: 15px; border-radius: 10px; margin-bottom: 20px;">
                                <h4 style="margin-top:0;">{ing.title()}</h4>
                                <p>Risk: <span style="color:{color}; font-weight:bold;">{risk}</span></p>
                                <p style="font-size: 0.9em; color: #555;">{insight}</p>
                            </div>
                            """, unsafe_allow_html=True)

                # --- Processing Confidence Footer ---
                st.markdown("---")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.caption(f"OCR Characters: {len(data.get('raw_text', ''))}")
                with c2:
                    st.caption(f"Ingredients Parsed: {len(ingredients)}")
                with c3:
                    st.caption(f"Allergens Found: {len(allergens)}")

            else:
                st.error(f"Backend Server Error: {response.status_code}")
        except requests.exceptions.ConnectionError:
            st.error("⚠️ Connection Error: Ensure the FastAPI backend is running on http://127.0.0.1:8000")
        except Exception as e:
            st.error(f"⚠️ App Error: {str(e)}")
            st.exception(e)

else:
    # Landing Page Visual
    st.markdown("<br><br>", unsafe_allow_html=True)
    cl1, cl2, cl3 = st.columns([1, 2, 1])
    with cl2:
        st.image("https://cdn-icons-png.flaticon.com/512/3075/3075977.png", width=200)
        st.markdown("### Please upload an image of a food label to begin the intelligence analysis.")
        st.info("The AI will identify ingredients, check for allergens, and assign health risk scores based on research data.")
