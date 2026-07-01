import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config for a premium, wide-screen dashboard
st.set_page_config(
    page_title="Quezon City School Buildout Planner",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom CSS Styling (Dark/Modern theme vibes)
st.markdown("""
<style>
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    .stApp {
        background-color: #0f172a;
    }
    h1, h2, h3 {
        color: #38bdf8 !important;
        font-family: 'Outfit', sans-serif;
    }
    .stMetric {
        background-color: #1e293b;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #334155;
    }
    .stMetric label {
        color: #94a3b8 !important;
        font-weight: 600;
    }
    .stMetric value {
        color: #38bdf8 !important;
    }
    .card {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 20px;
    }
    .status-critical {
        color: #ef4444;
        font-weight: bold;
    }
    .status-warning {
        color: #f59e0b;
        font-weight: bold;
    }
    .status-normal {
        color: #10b981;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load data and models
@st.cache_data
def load_data():
    df = pd.read_csv("data/gold/quezon_gold_features.csv")
    return df

def load_models():
    models = {}
    model_names = ["k_deficit", "e_deficit", "k_risk", "e_risk"]
    for name in model_names:
        model_path = f"models/{name}_gb_model.joblib"
        if os.path.exists(model_path):
            models[name] = joblib.load(model_path)
    return models

# Helper to determine risk string and color
def get_status_format(ratio):
    if ratio >= 40.0:
        return "Critical 🔴", "status-critical"
    elif ratio >= 35.0:
        return "Warning 🟡", "status-warning"
    else:
        return "Normal 🟢", "status-normal"

def main():
    st.title("🏫 Quezon City Barangay Population & School Buildout Predictor")
    st.markdown("##### *Medallion Data Pipeline & Gradient Boosting Machine Learning Planner*")
    st.markdown("---")
    
    # Check if data and models exist, run orchestrator if they don't
    if not os.path.exists("data/gold/quezon_gold_features.csv") or not os.path.exists("models/e_deficit_gb_model.joblib"):
        st.warning("⚠️ Data or model files not found. Running the central data pipeline to generate datasets and train models...")
        with st.spinner("Executing pipeline..."):
            import subprocess
            subprocess.run(["python", "run_pipeline.py"], capture_output=True)
            st.rerun()
            
    df = load_data()
    models = load_models()
    
    if not models:
        st.error("Error loading machine learning models. Please re-run run_pipeline.py.")
        return
        
    # Sidebar Filters
    st.sidebar.title("🔍 Navigation & Filters")
    district_filter = st.sidebar.multiselect(
        "Select Legislative Districts",
        options=sorted(df["district"].unique()),
        default=sorted(df["district"].unique())
    )
    
    # Filter dataset
    df_filtered = df[df["district"].isin(district_filter)]
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 City-Wide Overview", 
        "🔍 Barangay Explorer", 
        "🔮 ML Interactive Simulator", 
        "📋 Buildout Action Planner"
    ])
    
    # TAB 1: OVERVIEW DASHBOARD
    with tab1:
        st.subheader("Quezon City Demographics & School Capacities")
        
        # Row 1: KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Population (2025)", f"{df_filtered['population_2025'].sum():,}")
        with col2:
            st.metric("Elementary Public Students (2025)", f"{df_filtered['e_student_enrollment_2025'].sum():,}")
        with col3:
            st.metric("Elementary Critical Barangays (2025)", f"{len(df_filtered[df_filtered['e_student_ratio_2025'] >= 40.0])}")
        with col4:
            st.metric("Kindergarten Critical Barangays (2025)", f"{len(df_filtered[df_filtered['k_student_ratio_2025'] >= 40.0])}")
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Row 2: Charts
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("### Elementary School Overcrowding Status by District (2025)")
            # Calculate counts of status per district
            dist_status = df_filtered.groupby(["district", "e_overcrowding_status_2025"]).size().unstack(fill_value=0)
            # Reorder columns if they exist
            cols_order = [c for c in ["Normal", "Warning", "Critical"] if c in dist_status.columns]
            dist_status = dist_status[cols_order]
            
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor('#1e293b')
            ax.set_facecolor('#1e293b')
            
            colors = {"Normal": "#10b981", "Warning": "#f59e0b", "Critical": "#ef4444"}
            dist_status.plot(kind="bar", stacked=True, color=[colors[c] for c in cols_order], ax=ax)
            
            ax.tick_params(colors='#f8fafc', labelsize=10)
            ax.xaxis.label.set_color('#f8fafc')
            ax.yaxis.label.set_color('#f8fafc')
            ax.legend(facecolor='#1e293b', labelcolor='#f8fafc')
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
            
        with col_chart2:
            st.markdown("### Top 10 Most Populous Barangays & School Deficits (2030)")
            top_10 = df_filtered.sort_values(by="population_2025", ascending=False).head(10)
            
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor('#1e293b')
            ax.set_facecolor('#1e293b')
            
            sns.barplot(
                data=top_10, 
                y="barangay", 
                x="e_classroom_deficit_2030", 
                ax=ax, 
                palette="Blues_r"
            )
            
            ax.tick_params(colors='#f8fafc', labelsize=10)
            ax.xaxis.label.set_color('#f8fafc')
            ax.yaxis.label.set_color('#f8fafc')
            ax.set_xlabel("Predicted Elementary Classroom Deficit (2030)")
            ax.set_ylabel("Barangay")
            plt.tight_layout()
            st.pyplot(fig)

    # TAB 2: BARANGAY EXPLORER
    with tab2:
        st.subheader("Search and Analyze Barangay Metrics")
        
        selected_bgy = st.selectbox(
            "Select a Barangay to Explore",
            options=sorted(df_filtered["barangay"].unique())
        )
        
        bgy_data = df[df["barangay"] == selected_bgy].iloc[0]
        
        col_bgy1, col_bgy2 = st.columns(2)
        
        with col_bgy1:
            st.markdown(f"### 📊 Demographic Profile: {selected_bgy}")
            st.write(f"**District:** {bgy_data['district']}")
            st.write(f"**Population (2020 CPH):** {bgy_data['population_2020']:,}")
            st.write(f"**Population (2025 Estimated):** {bgy_data['population_2025']:,}")
            st.write(f"**Land Area:** {bgy_data['land_area_sq_km']} sq km")
            st.write(f"**Population Density (2025):** {bgy_data['pop_density_2025']:.1f} people/sq km")
            st.write(f"**Annual Growth Rate (CAGR):** {bgy_data['population_growth_cagr']*100:.2f}%")
            st.write(f"**Median Family Income Index:** {bgy_data['median_income_index']} / 10.0")
            st.write(f"**Public School Preference Rate:** {bgy_data['public_school_preference_rate']*100:.1f}%")
            
        with col_bgy2:
            st.markdown("### 🏫 School Status & Capacities (2025)")
            
            k_ratio = bgy_data['k_student_ratio_2025']
            k_status, k_class = get_status_format(k_ratio)
            
            e_ratio = bgy_data['e_student_ratio_2025']
            e_status, e_class = get_status_format(e_ratio)
            
            # Sub-table
            st.markdown(f"""
            <div class="card">
                <h4>Kindergarten</h4>
                <p><b>Existing public classrooms:</b> {bgy_data['existing_public_k_classrooms']}</p>
                <p><b>2025 Student Enrollment:</b> {bgy_data['k_student_enrollment_2025']:,}</p>
                <p><b>Active Student-to-Classroom Ratio:</b> {k_ratio:.2f} per shift</p>
                <p><b>Status:</b> <span class="{k_class}">{k_status}</span></p>
            </div>
            <div class="card">
                <h4>Elementary School</h4>
                <p><b>Existing public classrooms:</b> {bgy_data['existing_public_e_classrooms']}</p>
                <p><b>2025 Student Enrollment:</b> {bgy_data['e_student_enrollment_2025']:,}</p>
                <p><b>Active Student-to-Classroom Ratio:</b> {e_ratio:.2f} per shift</p>
                <p><b>Status:</b> <span class="{e_class}">{e_status}</span></p>
            </div>
            """, unsafe_allow_html=True)

    # TAB 3: ML INTERACTIVE SIMULATOR & PLANNER
    with tab3:
        st.subheader("Predict Future Overcrowding & Simulate Classroom Buildouts")
        st.markdown("Adjust population growth rates, public school preferences, and construct classrooms to see the real-time predictions of the trained Gradient Boosting models.")
        
        sim_bgy = st.selectbox(
            "Select Barangay to Simulate",
            options=sorted(df_filtered["barangay"].unique()),
            key="sim_selectbox"
        )
        
        sim_data = df[df["barangay"] == sim_bgy].iloc[0]
        
        col_ctrls, col_preds = st.columns([1, 1])
        
        with col_ctrls:
            st.markdown("### ⚙️ Simulation Controls")
            
            # Interactive Controls
            growth_input = st.slider(
                "Population growth rate (CAGR)",
                min_value=-2.0,
                max_value=6.0,
                value=float(sim_data["population_growth_cagr"] * 100),
                step=0.1,
                format="%.1f%%"
            ) / 100.0
            
            pref_input = st.slider(
                "Public school preference rate",
                min_value=10.0,
                max_value=98.0,
                value=float(sim_data["public_school_preference_rate"] * 100),
                step=1.0,
                format="%.1f%%"
            ) / 100.0
            
            new_k_classrooms = st.slider(
                "Construct new Kindergarten Classrooms",
                min_value=0,
                max_value=30,
                value=0,
                step=1
            )
            
            new_e_classrooms = st.slider(
                "Construct new Elementary Classrooms",
                min_value=0,
                max_value=100,
                value=0,
                step=1
            )
            
        with col_preds:
            st.markdown("### 🔮 Gradient Boosting Real-time Predictions (2030)")
            
            # 1. Perform projections based on input parameters
            sim_pop_2030 = int(sim_data["population_2025"] * (1 + growth_input)**5)
            
            sim_k_target_pop_2030 = int(sim_pop_2030 * sim_data["kindergarten_age_pct"] * pref_input)
            sim_e_target_pop_2030 = int(sim_pop_2030 * sim_data["elementary_age_pct"] * pref_input)
            
            sim_k_classrooms_existing = sim_data["existing_public_k_classrooms"] + new_k_classrooms
            sim_e_classrooms_existing = sim_data["existing_public_e_classrooms"] + new_e_classrooms
            
            # Capacities
            K_CAP = 70.0
            E_CAP = 80.0
            
            sim_k_req_2030 = int(np.ceil(sim_k_target_pop_2030 / K_CAP))
            sim_e_req_2030 = int(np.ceil(sim_e_target_pop_2030 / E_CAP))
            
            # Calculate raw difference features
            sim_k_diff = sim_k_req_2030 - sim_k_classrooms_existing
            sim_e_diff = sim_e_req_2030 - sim_e_classrooms_existing
            
            # Calculate projected ratios
            sim_k_ratio = sim_k_target_pop_2030 / (2 * sim_k_classrooms_existing) if sim_k_classrooms_existing > 0 else sim_k_target_pop_2030 / 2
            sim_e_ratio = sim_e_target_pop_2030 / (2 * sim_e_classrooms_existing) if sim_e_classrooms_existing > 0 else sim_e_target_pop_2030 / 2
            
            # 2. Run Inference using GB Models
            # Deficit Regressors
            k_def_pred = models["k_deficit"]["model"].predict([[sim_k_diff]])[0]
            e_def_pred = models["e_deficit"]["model"].predict([[sim_e_diff]])[0]
            
            k_def_pred = max(0, int(np.round(k_def_pred)))
            e_def_pred = max(0, int(np.round(e_def_pred)))
            
            # Risk Classifiers
            k_risk_pred_idx = models["k_risk"]["model"].predict([[sim_k_ratio]])[0]
            e_risk_pred_idx = models["e_risk"]["model"].predict([[sim_e_ratio]])[0]
            
            risk_labels = ["Low Risk", "Medium Risk", "High Risk"]
            k_risk_pred = risk_labels[k_risk_pred_idx]
            e_risk_pred = risk_labels[e_risk_pred_idx]
            
            # Format outputs
            k_status_class = "status-normal" if k_risk_pred_idx == 0 else "status-warning" if k_risk_pred_idx == 1 else "status-critical"
            e_status_class = "status-normal" if e_risk_pred_idx == 0 else "status-warning" if e_risk_pred_idx == 1 else "status-critical"
            
            st.markdown(f"""
            <div class="card">
                <h4>Projected Population in 2030: <b>{sim_pop_2030:,}</b></h4>
            </div>
            <div class="card">
                <h4>🧸 Kindergarten predictions (2030):</h4>
                <p><b>Target Public Students:</b> {sim_k_target_pop_2030:,}</p>
                <p><b>Projected Active Ratio:</b> {sim_k_ratio:.2f} per shift</p>
                <p><b>ML Predicted Overcrowding Risk:</b> <span class="{k_status_class}">{k_risk_pred}</span></p>
                <p><b>ML Predicted Classroom Deficit:</b> <span class="status-critical">{k_def_pred} classrooms</span></p>
            </div>
            <div class="card">
                <h4>🎒 Elementary School predictions (2030):</h4>
                <p><b>Target Public Students:</b> {sim_e_target_pop_2030:,}</p>
                <p><b>Projected Active Ratio:</b> {sim_e_ratio:.2f} per shift</p>
                <p><b>ML Predicted Overcrowding Risk:</b> <span class="{e_status_class}">{e_risk_pred}</span></p>
                <p><b>ML Predicted Classroom Deficit:</b> <span class="status-critical">{e_def_pred} classrooms</span></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Actionable Recommendation banner
            if k_def_pred == 0 and e_def_pred == 0:
                st.success("🎉 **Buildout Success!** Under this simulation, the current/planned school facilities are sufficient to handle student populations without overcrowding.")
            else:
                build_str = []
                if k_def_pred > 0:
                    build_str.append(f"**{k_def_pred} Kindergarten classrooms**")
                if e_def_pred > 0:
                    build_str.append(f"**{e_def_pred} Elementary classrooms**")
                st.warning(f"⚠️ **Action Needed:** To prevent overcrowding, construct {' and '.join(build_str)} in Barangay {sim_bgy}.")

    # TAB 4: BUILDOUT ACTION PLANNER
    with tab4:
        st.subheader("Quezon City Classroom Deficit & Buildout Recommendations (2030)")
        st.markdown("Sorted list of barangays that require construction projects based on the Gradient Boosting prediction models.")
        
        # Calculate predicted deficits for all selected district barangays
        recs = []
        for idx, row in df_filtered.iterrows():
            bgy_name = row["barangay"]
            
            # Regressors predictions using the static features in the CSV
            k_diff = row["k_classroom_diff_2030"]
            e_diff = row["e_classroom_diff_2030"]
            
            k_def = max(0, int(np.round(models["k_deficit"]["model"].predict([[k_diff]])[0])))
            e_def = max(0, int(np.round(models["e_deficit"]["model"].predict([[e_diff]])[0])))
            
            # Ratios for classifier
            k_ratio_proj = row["k_student_ratio_2030_projected"]
            e_ratio_proj = row["e_student_ratio_2030_projected"]
            
            k_risk_idx = models["k_risk"]["model"].predict([[k_ratio_proj]])[0]
            e_risk_idx = models["e_risk"]["model"].predict([[e_ratio_proj]])[0]
            
            risk_labels = ["Low", "Medium", "High"]
            
            if k_def > 0 or e_def > 0:
                recs.append({
                    "Barangay": bgy_name,
                    "District": row["district"],
                    "Population (2030)": row["population_2030"],
                    "Kindergarten Deficit (2030)": k_def,
                    "Elementary Deficit (2030)": e_def,
                    "Total Deficit": k_def + e_def,
                    "Kindergarten Risk Status": risk_labels[k_risk_idx],
                    "Elementary Risk Status": risk_labels[e_risk_idx]
                })
                
        df_recs = pd.DataFrame(recs)
        
        if df_recs.empty:
            st.success("No buildout projects needed for the selected districts!")
        else:
            df_recs = df_recs.sort_values(by="Total Deficit", ascending=False)
            
            # Format population column
            df_recs_formatted = df_recs.copy()
            df_recs_formatted["Population (2030)"] = df_recs_formatted["Population (2030)"].apply(lambda x: f"{x:,}")
            
            st.dataframe(df_recs_formatted, use_container_width=True)
            
            # Download link
            csv = df_recs.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download Buildout Recommendations (CSV)",
                csv,
                "qc_school_buildout_recs_2030.csv",
                "text/csv",
                key="download-csv"
            )

if __name__ == "__main__":
    main()
