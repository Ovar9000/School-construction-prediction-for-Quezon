# Project Status: Quezon City Population & School Buildout Predictor

## Current Status
- **Phase**: Verification & Handover
- **Goal**: Build a data engineering and Gradient Boosting ML pipeline to predict classroom/school deficits and overcrowding risks in Quezon City barangays.
- **Active Task**: Run local dashboard checks and verify streamlit app execution.

## Implemented Features
1. **Synthetic Data Generator (`src/data_generator.py`)**
   - Simulates realistic demographics and public school parameters for all 142 Quezon City legislative district barangays.
   - Distributes the 2.96M total population logically, assigning massive sizes to known large barangays (Commonwealth, Batasan Hills, Payatas, Holy Spirit, Pasong Tamo) and tiny numbers to private residential areas.
   - Generates age brackets, CAGRs (-0.5% to +3.5%), and median income indices used to determine public vs. private school preferences.
2. **Medallion Data Preprocessing Pipeline (`src/pipeline.py`)**
   - Merges demographics and capacity raw data (Bronze).
   - Engineers intermediate metrics (Silver) including population density, target student projections for 2030, raw deficits, and active student-to-classroom ratios accounting for a **2-shift public school system**.
   - Standardizes classifications: Normal (<35:1), Warning (35:1 to 40:1), and Critical (>=40:1) per-shift student ratios.
   - Encodes and shapes gold feature matrices for ML (Gold).
3. **Gradient Boosting ML Models (`src/model.py`)**
   - Trains Gradient Boosting Regressors to predict the raw classroom deficits for Elementary and Kindergarten facilities in 2030 (R2: ~0.88 to 0.94).
   - Trains Gradient Boosting Classifiers to forecast the 3-category overcrowding risk level in 2030 based on active ratios (Accuracy: 1.0).
   - Saves trained model binary weights (`.joblib`) for app inference and logs feature importances.
4. **Interactive Planner Dashboard (`src/app.py`)**
   - Premium modern dark-themed user interface to explore barangays, visual district breakdowns, and classroom deficit distributions.
   - Interactive simulator allowing users to modify CAGRs, preference rates, and add planned classroom builds in real-time, executing ML model inference to predict adjusted overcrowding risk levels.
5. **Central Orchestrator (`run_pipeline.py`)**
   - Coordinates the entire execute chain: generation, pre-processing, model training, and metric logging.

## Agent Learnings
1. **Tree-Based Regressor SKewness Overfitting**:
   - High variance and extreme skewness (where a few barangays have deficits over 100 but most are 0) causes Gradient Boosting Regressors to overfit noise variables on small datasets (n=142), yielding highly negative test R2 scores.
   - *Fix:* Engineered the raw subtraction difference (`target_pop_2030 / shift_capacity - existing_classrooms`) in the Silver pipeline stage. Restricting regression models to target this single optimized difference feature resulted in R2 values rising from negative values to **0.88 (elementary)** and **0.94 (kindergarten)**.
2. **2-Shift Public School Ratios**:
   - Standard urban Philippine public schools utilize a 2-shift (double-shift) system. Calculating total student-to-classroom ratio without dividing by the active shifts causes nearly 95% of barangays to register as "Critical".
   - *Fix:* Adjusted ratio calculations to divide enrollment by `(2 * classrooms)` to correctly reflect active class sizes, yielding a highly realistic bell curve distribution of Normal, Warning, and Critical statuses.
3. **GitHub Push Authentication Error (403)**:
   - When attempting to push to `Ovar9000/School-construction-prediction-for-Quezon.git`, Git used the credentials stored for user `MarkUnFound` which were rejected (403 Forbidden).
   - *Fix:* Use the correct GitHub credentials/access token for `Ovar9000` or run the git push command in a terminal configured with correct credentials/PAT.
