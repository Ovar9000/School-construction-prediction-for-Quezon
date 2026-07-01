import os
import pandas as pd
import numpy as np

def run_bronze_stage(demographics_path, capacity_path, output_dir="data/bronze"):
    """
    Bronze Stage: Read raw files, clean formatting, merge them, and save.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Read raw data
    df_dem = pd.read_csv(demographics_path)
    df_cap = pd.read_csv(capacity_path)
    
    # Strip whitespace from column names and string columns
    df_dem.columns = df_dem.columns.str.strip()
    df_cap.columns = df_cap.columns.str.strip()
    
    df_dem["barangay"] = df_dem["barangay"].str.strip()
    df_cap["barangay"] = df_cap["barangay"].str.strip()
    
    # Merge datasets on barangay
    df_merged = pd.merge(df_dem, df_cap, on="barangay", how="inner")
    
    # Save to bronze
    output_path = os.path.join(output_dir, "quezon_merged_raw.csv")
    df_merged.to_csv(output_path, index=False)
    print(f"[SUCCESS] Bronze stage complete. Merged raw data saved to {output_path}")
    return df_merged

def run_silver_stage(df_bronze, output_dir="data/silver"):
    """
    Silver Stage: Perform feature engineering, compute current overcrowding indices,
    project population to 2030 (5 years out), and compute required classroom buildouts.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = df_bronze.copy()
    
    # 1. Basic Density
    df["pop_density_2025"] = df["population_2025"] / df["land_area_sq_km"]
    
    # 2. Estimate 2025 school-age target populations
    df["k_target_pop_2025"] = (df["population_2025"] * df["kindergarten_age_pct"] * df["public_school_preference_rate"]).astype(int)
    df["e_target_pop_2025"] = (df["population_2025"] * df["elementary_age_pct"] * df["public_school_preference_rate"]).astype(int)
    
    # 3. Calculate 2025 Student-to-Classroom Ratios (accounting for 2 shifts in public schools)
    # Safety check for 0 division
    df["k_student_ratio_2025"] = np.where(
        df["existing_public_k_classrooms"] > 0,
        df["k_student_enrollment_2025"] / (2 * df["existing_public_k_classrooms"]),
        df["k_target_pop_2025"] / 2  # default active ratio if no classrooms exist
    )
    df["e_student_ratio_2025"] = np.where(
        df["existing_public_e_classrooms"] > 0,
        df["e_student_enrollment_2025"] / (2 * df["existing_public_e_classrooms"]),
        df["e_target_pop_2025"] / 2  # default active ratio if no classrooms exist
    )
    
    # 4. Determine current overcrowding status (based on 2025 enrollment)
    # Target levels: Normal < 35, Warning >= 35, Critical >= 40 (based on user inputs)
    def determine_status(ratio):
        if ratio >= 40.0:
            return "Critical"
        elif ratio >= 35.0:
            return "Warning"
        else:
            return "Normal"
            
    df["k_overcrowding_status_2025"] = df["k_student_ratio_2025"].apply(determine_status)
    df["e_overcrowding_status_2025"] = df["e_student_ratio_2025"].apply(determine_status)
    
    # 5. Project population & student demand to 2030 (5 years in future)
    df["population_2030"] = (df["population_2025"] * (1 + df["population_growth_cagr"])**5).astype(int)
    df["k_target_pop_2030"] = (df["population_2030"] * df["kindergarten_age_pct"] * df["public_school_preference_rate"]).astype(int)
    df["e_target_pop_2030"] = (df["population_2030"] * df["elementary_age_pct"] * df["public_school_preference_rate"]).astype(int)
    
    # 6. Compute ideal vs existing capacity to determine 2030 classrooms required and classroom deficits.
    # Assume 1 classroom can handle 2 shifts of students:
    # Kindergarten: 35 students per classroom per shift = 70 students capacity.
    # Elementary: 40 students per classroom per shift = 80 students capacity.
    K_CLASSROOM_CAPACITY = 70.0
    E_CLASSROOM_CAPACITY = 80.0
    
    df["k_classrooms_required_2030"] = np.ceil(df["k_target_pop_2030"] / K_CLASSROOM_CAPACITY).astype(int)
    df["e_classrooms_required_2030"] = np.ceil(df["e_target_pop_2030"] / E_CLASSROOM_CAPACITY).astype(int)
    
    # Calculate raw classroom difference (target - existing)
    df["k_classroom_diff_2030"] = df["k_classrooms_required_2030"] - df["existing_public_k_classrooms"]
    df["e_classroom_diff_2030"] = df["e_classrooms_required_2030"] - df["existing_public_e_classrooms"]
    
    # Deficit is classrooms required minus existing classrooms
    df["k_classroom_deficit_2030"] = np.maximum(0, df["k_classroom_diff_2030"])
    df["e_classroom_deficit_2030"] = np.maximum(0, df["e_classroom_diff_2030"])
    
    # 7. Project future 2030 Student-to-Classroom ratios if no buildouts happen (accounting for 2 shifts)
    df["k_student_ratio_2030_projected"] = np.where(
        df["existing_public_k_classrooms"] > 0,
        df["k_target_pop_2030"] / (2 * df["existing_public_k_classrooms"]),
        df["k_target_pop_2030"] / 2
    )
    df["e_student_ratio_2030_projected"] = np.where(
        df["existing_public_e_classrooms"] > 0,
        df["e_target_pop_2030"] / (2 * df["existing_public_e_classrooms"]),
        df["e_target_pop_2030"] / 2
    )
    
    df["k_overcrowding_status_2030"] = df["k_student_ratio_2030_projected"].apply(determine_status)
    df["e_overcrowding_status_2030"] = df["e_student_ratio_2030_projected"].apply(determine_status)
    
    # 8. Enrollment growth trend feature (slope)
    df["k_enrollment_growth_2023_2025"] = (df["k_student_enrollment_2025"] - df["k_student_enrollment_2023"]) / np.maximum(1, df["k_student_enrollment_2023"])
    df["e_enrollment_growth_2023_2025"] = (df["e_student_enrollment_2025"] - df["e_student_enrollment_2023"]) / np.maximum(1, df["e_student_enrollment_2023"])
    
    # Save to silver
    output_path = os.path.join(output_dir, "quezon_engineered.csv")
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Silver stage complete. Engineered data saved to {output_path}")
    return df

def run_gold_stage(df_silver, output_dir="data/gold"):
    """
    Gold Stage: Clean/encode features, select relevant ML inputs and outputs,
    and save them separately for model ingestion.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = df_silver.copy()
    
    # Map status labels to integers for classification (0 = Normal, 1 = Warning, 2 = Critical)
    status_map = {"Normal": 0, "Warning": 1, "Critical": 2}
    df["k_overcrowding_label_2030"] = df["k_overcrowding_status_2030"].map(status_map)
    df["e_overcrowding_label_2030"] = df["e_overcrowding_status_2030"].map(status_map)
    
    # One-hot encode Legislative Districts
    df_districts = pd.get_dummies(df["district"], prefix="district").astype(int)
    df_ml = pd.concat([df, df_districts], axis=1)
    
    # Save Gold datasets
    # Save full features dataset
    gold_features_path = os.path.join(output_dir, "quezon_gold_features.csv")
    df_ml.to_csv(gold_features_path, index=False)
    print(f"[SUCCESS] Gold stage complete. Gold features saved to {gold_features_path}")
    return df_ml

def run_full_pipeline(demographics_file, capacity_file):
    print("=== STARTING DATA ENGINEERING PIPELINE ===")
    df_bronze = run_bronze_stage(demographics_file, capacity_file)
    df_silver = run_silver_stage(df_bronze)
    df_gold = run_gold_stage(df_silver)
    print("=== PIPELINE STAGE PIPELINES COMPLETE ===\n")
    return df_gold

if __name__ == "__main__":
    run_full_pipeline(
        "data/raw/quezon_barangay_demographics.csv",
        "data/raw/quezon_school_capacity.csv"
    )
