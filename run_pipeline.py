import os
import sys

def main():
    print("=================================================================")
    print("   QUEZON CITY POPULATION & SCHOOL BUILDOUT PREDICTOR PIPELINE   ")
    print("=================================================================")
    
    # 1. Run Data Generator
    print("\n[STEP 1] Running Synthetic Data Generator...")
    from src.data_generator import generate_quezon_data
    generate_quezon_data(output_dir="data/raw")
    
    # 2. Run Data Engineering Pipeline
    print("\n[STEP 2] Running Preprocessing & Medallion Pipeline...")
    from src.pipeline import run_full_pipeline
    run_full_pipeline(
        demographics_file="data/raw/quezon_barangay_demographics.csv",
        capacity_file="data/raw/quezon_school_capacity.csv"
    )
    
    # 3. Train Machine Learning Models
    print("\n[STEP 3] Training Gradient Boosting Regressors & Classifiers...")
    from src.model import train_and_evaluate_models
    train_and_evaluate_models(
        data_path="data/gold/quezon_gold_features.csv",
        models_dir="models"
    )
    
    print("\n=================================================================")
    print("   PIPELINE EXECUTION COMPLETE - ALL MODELS TRAINED & SAVED      ")
    print("=================================================================")

if __name__ == "__main__":
    main()
