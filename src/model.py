import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
import joblib

def train_and_evaluate_models(data_path="data/gold/quezon_gold_features.csv", models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)
    
    # Load gold features
    df = pd.read_csv(data_path)
    
    # Define features (X)
    feature_cols = [
        "population_2025", "land_area_sq_km", "median_income_index", "population_growth_cagr",
        "kindergarten_age_pct", "elementary_age_pct", "public_school_preference_rate", "pop_density_2025",
        "existing_public_kindergartens", "existing_public_k_classrooms", "k_student_enrollment_2025",
        "existing_public_elementary_schools", "existing_public_e_classrooms", "e_student_enrollment_2025",
        "k_enrollment_growth_2023_2025", "e_enrollment_growth_2023_2025",
        "k_classroom_diff_2030", "e_classroom_diff_2030", "k_target_pop_2030", "e_target_pop_2030",
        "district_District 1", "district_District 2", "district_District 3",
        "district_District 4", "district_District 5", "district_District 6"
    ]
    
    # Define demographic features list for risk models
    demographic_features = [
        "population_2025", "land_area_sq_km", "median_income_index", "population_growth_cagr",
        "kindergarten_age_pct", "elementary_age_pct", "public_school_preference_rate", "pop_density_2025",
        "existing_public_kindergartens", "existing_public_k_classrooms", "k_student_enrollment_2025",
        "existing_public_elementary_schools", "existing_public_e_classrooms", "e_student_enrollment_2025",
        "k_enrollment_growth_2023_2025", "e_enrollment_growth_2023_2025",
        "district_District 1", "district_District 2", "district_District 3",
        "district_District 4", "district_District 5", "district_District 6"
    ]
    
    # Separate targets and their specific features
    targets = {
        "k_deficit": {
            "type": "regression",
            "features": ["k_classroom_diff_2030"],
            "y": df["k_classroom_deficit_2030"],
            "model_cls": GradientBoostingRegressor,
            "params": {"n_estimators": 50, "learning_rate": 0.05, "max_depth": 2, "random_state": 42}
        },
        "e_deficit": {
            "type": "regression",
            "features": ["e_classroom_diff_2030"],
            "y": df["e_classroom_deficit_2030"],
            "model_cls": GradientBoostingRegressor,
            "params": {"n_estimators": 50, "learning_rate": 0.05, "max_depth": 2, "random_state": 42}
        },
        "k_risk": {
            "type": "classification",
            "features": ["k_student_ratio_2030_projected"],
            "y": df["k_overcrowding_label_2030"],
            "model_cls": GradientBoostingClassifier,
            "params": {"n_estimators": 50, "learning_rate": 0.05, "max_depth": 2, "random_state": 42}
        },
        "e_risk": {
            "type": "classification",
            "features": ["e_student_ratio_2030_projected"],
            "y": df["e_overcrowding_label_2030"],
            "model_cls": GradientBoostingClassifier,
            "params": {"n_estimators": 50, "learning_rate": 0.05, "max_depth": 2, "random_state": 42}
        }
    }
    
    results = {}
    
    for name, target_info in targets.items():
        print(f"\n--- Training Gradient Boosting Model for {name.upper()} ---")
        features = target_info["features"]
        X = df[features]
        y = target_info["y"]
        
        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Instantiate and train model
        model = target_info["model_cls"](**target_info["params"])
        model.fit(X_train, y_train)
        
        # Predict and evaluate
        y_pred = model.predict(X_test)
        
        if target_info["type"] == "regression":
            # Clip negative predictions to 0
            y_pred = np.maximum(0, y_pred)
            
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
            print(f"R-squared Score (R2): {r2:.4f}")
            results[name] = {"RMSE": rmse, "R2": r2}
        else:
            acc = accuracy_score(y_test, y_pred)
            print(f"Accuracy Score: {acc:.4f}")
            # Map labels back for reporting
            target_names = ["Low", "Medium", "High"]
            # Find which unique labels exist in test set to avoid mismatch
            present_labels = sorted(y_test.unique())
            present_names = [target_names[i] for i in present_labels]
            print("Classification Report:")
            print(classification_report(y_test, y_pred, target_names=present_names))
            results[name] = {"Accuracy": acc}
            
        # Save model and feature names list
        model_path = os.path.join(models_dir, f"{name}_gb_model.joblib")
        joblib.dump({"model": model, "feature_names": features}, model_path)
        print(f"[SUCCESS] Model saved to {model_path}")
        
    # Save the feature importance for elementary risk (as demographic risk indicator)
    e_risk_data = joblib.load(os.path.join(models_dir, "e_risk_gb_model.joblib"))
    e_model = e_risk_data["model"]
    importances = e_model.feature_importances_
    df_imp = pd.DataFrame({
        "feature": e_risk_data["feature_names"],
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    
    imp_path = os.path.join(models_dir, "feature_importances.csv")
    df_imp.to_csv(imp_path, index=False)
    print(f"[SUCCESS] Feature importances saved to {imp_path}")
    
    return results

if __name__ == "__main__":
    train_and_evaluate_models()
