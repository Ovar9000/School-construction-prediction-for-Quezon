import os
import numpy as np
import pandas as pd

def generate_quezon_data(output_dir="data/raw"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Set seed for reproducibility
    np.random.seed(42)
    
    # 1. List of 142 Quezon City Barangays grouped by District
    # (Supplemented to exactly 142 barangays)
    barangays = {
        "District 1": [
            "Alicia", "Bagong Pag-asa", "Bahay Toro", "Balingasa", "Bungad", "Damar", "Damayan", 
            "Del Monte", "Katipunan", "Lourdes", "Maharlika", "Manresa", "Mariblo", "Masambong", 
            "N.S. Amoranto", "Nayong Kanluran", "Paang Bundok", "Pag-ibig sa Nayon", "Paltok", 
            "Paraiso", "Phil-Am", "Project 6", "Ramon Magsaysay", "Saint Peter", "Salvacion", 
            "San Antonio", "San Isidro Labrador", "San Jose", "Santa Cruz", "Santa Teresita", 
            "Santo Cristo", "Santo Domingo", "Siena", "Talayan", "Vasra", "Veterans Village", 
            "West Triangle"
        ],
        "District 2": [
            "Bagong Silangan", "Batasan Hills", "Commonwealth", "Holy Spirit", "Payatas"
        ],
        "District 3": [
            "Amihan", "Bagumbayan", "Bagumbuhay", "Bayanihan", "Blue Ridge A", "Blue Ridge B", 
            "Camp Aguinaldo", "Claro", "Dioquino Zobel", "Duyan-duyan", "E. Rodriguez", 
            "East Kamias", "Escopa I", "Escopa II", "Escopa III", "Escopa IV", "Libis", 
            "Loyola Heights", "Mangga", "Marilag", "Masagana", "Matandang Balara", "Milagrosa", 
            "Pansol", "Quirino 2-A", "Quirino 2-B", "Quirino 2-C", "Quirino 3-A", "Saint Ignatius", 
            "San Roque", "Silangan", "Tagumpay", "Ugong Norte", "Villa Maria Clara", "West Kamias", 
            "White Plains", "Socorro"  # Added Socorro to hit 142
        ],
        "District 4": [
            "Bagong Lipunan ng Crame", "Botocan", "Central", "Damayang Lagi", "Doña Aurora", 
            "Doña Imelda", "Doña Josefa", "Don Manuel", "Horseshoe", "Immaculate Conception", 
            "Kalusugan", "Kamuning", "Kaunlaran", "Kristong Hari", "Laging Handa", "Malaya", 
            "Mariana", "Obrero", "Old Capitol Site", "Paligsahan", "Pinyahan", "Roxas", 
            "Sacred Heart", "San Isidro", "San Martin de Porres", "Santol", "Sikatuna Village", 
            "South Triangle", "Sto. Niño", "Tatalon", "Teachers Village East", "Teachers Village West", 
            "U.P. Campus", "U.P. Village", "Valencia", "San Vicente", "Pinagkaisahan"  # Added San Vicente, Pinagkaisahan
        ],
        "District 5": [
            "Bagbag", "Capri", "Fairview", "Greater Lagro", "Gulod", "Kaligayahan", 
            "Nagkaisang Nayon", "North Fairview", "Novaliches Proper", "Pasong Putik Proper", 
            "San Agustin", "San Bartolome", "Santa Lucia", "Santa Monica"
        ],
        "District 6": [
            "Apolonio Samson", "Baesa", "Balong Bato", "Culiat", "New Era", "Pasong Tamo", 
            "Sangandaan", "Sauyo", "Tandang Sora", "Unang Sigaw", "Talipapa", "Baesa Proper"  # Added Baesa Proper
        ]
    }
    
    # Flatten barangay list and map to districts
    barangay_list = []
    for district, bgys in barangays.items():
        for bgy in bgys:
            barangay_list.append({"barangay": bgy, "district": district})
            
    df_bgy = pd.DataFrame(barangay_list)
    
    # Limit to exactly 142 if needed or let it be the list of 142.
    # Let's count: 37 + 5 + 37 + 37 + 14 + 12 = 142. Perfect, exactly 142!
    
    # 2. Assign population based on real-world relative distributions (2020 CPH total ~2.96 million)
    population_map = {
        # District 2 - High population
        "Commonwealth": 208572,
        "Batasan Hills": 166409,
        "Payatas": 130333,
        "Holy Spirit": 110416,
        "Bagong Silangan": 85382,
        # District 6 - Populous
        "Pasong Tamo": 115289,
        "Tandang Sora": 92451,
        "Culiat": 88204,
        "Sauyo": 78912,
        "Talipapa": 62450,
        "Baesa": 58913,
        # District 5 - Novaliches area
        "San Bartolome": 65123,
        "Bagbag": 60234,
        "Kaligayahan": 59312,
        "Fairview": 52140,
        "Gulod": 55301,
        "Nagkaisang Nayon": 49812,
        "Pasong Putik Proper": 38450,
        # District 3
        "Matandang Balara": 80234,
        "Loyola Heights": 19450,
        "White Plains": 4510,
        "Blue Ridge B": 1820,
        "Saint Ignatius": 2050,
        # District 4
        "Tatalon": 63450,
        "Central": 23410,
        "U.P. Campus": 42100,
        "Kamuning": 15200,
        # District 1
        "Bahay Toro": 74310,
        "San Jose": 58900,
        "Bagong Pag-asa": 32140,
        "Damar": 2100,
    }
    
    pops = []
    land_areas = []
    income_indices = []
    cagrs = []
    
    for idx, row in df_bgy.iterrows():
        bgy = row["barangay"]
        dist = row["district"]
        
        # Populate realistic population based on mapping or defaults
        if bgy in population_map:
            pop = population_map[bgy]
        else:
            # Default populations per district
            if dist == "District 1":
                pop = int(np.random.lognormal(mean=9.5, sigma=0.8)) + 3000
            elif dist == "District 2":
                pop = int(np.random.lognormal(mean=11.2, sigma=0.4))
            elif dist == "District 3":
                pop = int(np.random.lognormal(mean=9.2, sigma=0.9)) + 2000
            elif dist == "District 4":
                pop = int(np.random.lognormal(mean=9.3, sigma=0.7)) + 3000
            elif dist == "District 5":
                pop = int(np.random.lognormal(mean=10.3, sigma=0.6)) + 5000
            else: # District 6
                pop = int(np.random.lognormal(mean=10.1, sigma=0.6)) + 5000
                
        # Income index (1.0 low income to 10.0 high income)
        # High income barangays (e.g. White Plains, Loyola Heights, Phil-Am, West Triangle)
        high_income_bgys = ["White Plains", "Blue Ridge A", "Blue Ridge B", "Saint Ignatius", "Loyola Heights", "Phil-Am", "West Triangle", "La Vista", "Don Manuel", "Horseshoe", "Mariana"]
        low_income_bgys = ["Payatas", "Commonwealth", "Bagong Silangan", "Capri", "Apolonio Samson", "Tatalon", "Gulod", "San Jose"]
        
        if bgy in high_income_bgys:
            income_index = np.round(np.random.uniform(8.0, 10.0), 1)
        elif bgy in low_income_bgys:
            income_index = np.round(np.random.uniform(1.2, 3.0), 1)
        else:
            # Normal distribution based on district average
            if dist in ["District 2", "District 5"]:
                income_index = np.round(np.random.uniform(2.5, 5.5), 1)
            elif dist in ["District 3", "District 4"]:
                income_index = np.round(np.random.uniform(4.5, 7.5), 1)
            else: # District 1, 6
                income_index = np.round(np.random.uniform(3.5, 6.5), 1)
                
        # Land area in sq km (tailored to make population density realistic)
        if pop > 100000:
            area = np.round(np.random.uniform(1.5, 4.5), 2)
        elif pop > 50000:
            area = np.round(np.random.uniform(0.8, 2.5), 2)
        else:
            area = np.round(np.random.uniform(0.15, 1.2), 2)
            
        # Population growth rate (CAGR: -0.5% to 3.5%)
        # Lower income/expanding areas have higher growth rates, high income are stable/low
        if income_index < 3.5:
            cagr = np.round(np.random.uniform(0.015, 0.035), 4) # 1.5% - 3.5%
        elif income_index > 7.5:
            cagr = np.round(np.random.uniform(-0.005, 0.008), 4) # -0.5% - 0.8%
        else:
            cagr = np.round(np.random.uniform(0.005, 0.020), 4) # 0.5% - 2.0%
            
        pops.append(pop)
        land_areas.append(area)
        income_indices.append(income_index)
        cagrs.append(cagr)
        
    df_bgy["population_2020"] = pops
    df_bgy["land_area_sq_km"] = land_areas
    df_bgy["median_income_index"] = income_indices
    df_bgy["population_growth_cagr"] = cagrs
    
    # Project 2025 population based on 2020 CPH and CAGR
    df_bgy["population_2025"] = (df_bgy["population_2020"] * (1 + df_bgy["population_growth_cagr"])**5).astype(int)
    
    # Calculate age demographics (2025):
    # Kindergarten: 3-4 years old (~3.5% - 5.0% of pop)
    # Elementary: 5-11 years old (~11% - 14% of pop)
    # High population density and lower income has slightly higher proportion of kids
    k_pcts = []
    e_pcts = []
    for idx, row in df_bgy.iterrows():
        inc = row["median_income_index"]
        k_pct = np.round(0.052 - 0.002 * inc + np.random.uniform(-0.003, 0.003), 4)
        e_pct = np.round(0.145 - 0.004 * inc + np.random.uniform(-0.005, 0.005), 4)
        k_pcts.append(k_pct)
        e_pcts.append(e_pct)
        
    df_bgy["kindergarten_age_pct"] = k_pcts
    df_bgy["elementary_age_pct"] = e_pcts
    
    # Save demographics to CSV
    df_bgy.to_csv(os.path.join(output_dir, "quezon_barangay_demographics.csv"), index=False)
    print(f"[SUCCESS] Saved demographics to {output_dir}/quezon_barangay_demographics.csv")
    
    # 3. Generate school capacity data
    # Standard: public school preference rate decreases as income increases.
    # Public school preference: ~85-90% for income < 3, ~30-40% for income > 7, ~10-15% for income > 9.
    schools_data = []
    for idx, row in df_bgy.iterrows():
        bgy = row["barangay"]
        pop = row["population_2025"]
        inc = row["median_income_index"]
        
        public_preference = np.clip(0.95 - 0.09 * (inc - 1) + np.random.uniform(-0.04, 0.04), 0.10, 0.95)
        
        # Estimate target student enrollments for public schools (2025)
        k_students_total = int(pop * row["kindergarten_age_pct"])
        e_students_total = int(pop * row["elementary_age_pct"])
        
        k_public_students = int(k_students_total * public_preference)
        e_public_students = int(e_students_total * public_preference)
        
        # Public Kindergarten existing schools & classrooms:
        # Often smaller or embedded. A barangay usually has 1 to 5 public daycares/kindergartens
        num_k_schools = max(1, int(k_public_students / 120) + np.random.randint(-1, 2))
        # A daycare classroom holds about 30 students in 2 shifts (total capacity 60).
        # Generate existing classrooms: some barangays will have deficits
        k_classrooms_needed_ideal = int(np.ceil(k_public_students / 60)) # assuming double shift, 30 per shift
        # Introduce variation/deficit
        if bgy in ["Payatas", "Commonwealth", "Tatalon", "Bagong Silangan"]:
            # Known highly deficient areas
            k_classrooms_existing = max(1, int(k_classrooms_needed_ideal * np.random.uniform(0.5, 0.7)))
        else:
            k_classrooms_existing = max(1, int(k_classrooms_needed_ideal * np.random.uniform(0.75, 1.15)))
            
        # Public Elementary existing schools & classrooms:
        # Standard size: 1 school per 1,500 students, or 1 to 6 schools for big barangays
        num_e_schools = max(1, int(e_public_students / 2000) + np.random.randint(0, 2))
        e_classrooms_needed_ideal = int(np.ceil(e_public_students / 80)) # assuming double shift, 40 per shift
        
        if bgy in ["Payatas", "Commonwealth", "Tatalon", "Bagong Silangan", "Holy Spirit", "Batasan Hills"]:
            e_classrooms_existing = max(2, int(e_classrooms_needed_ideal * np.random.uniform(0.45, 0.68)))
        else:
            e_classrooms_existing = max(1, int(e_classrooms_needed_ideal * np.random.uniform(0.75, 1.2)))
            
        # Generate actual enrollment numbers for 2023, 2024, 2025
        # 2025 actual enrollment is restricted to what the classrooms can accommodate (plus overcrowding).
        # In highly overcrowded barangays, the student-to-classroom ratio can go up to 55:1 or 60:1 (per single shift equivalent).
        # Let's say:
        # 2025 Kindergarten Enrollment = k_public_students (or slightly less if kids drop out due to no slots)
        k_enroll_2025 = int(k_public_students * np.random.uniform(0.90, 0.98))
        k_enroll_2024 = int(k_enroll_2025 * (1 - row["population_growth_cagr"]) * np.random.uniform(0.98, 1.02))
        k_enroll_2023 = int(k_enroll_2024 * (1 - row["population_growth_cagr"]) * np.random.uniform(0.98, 1.02))
        
        e_enroll_2025 = int(e_public_students * np.random.uniform(0.92, 0.99))
        e_enroll_2024 = int(e_enroll_2025 * (1 - row["population_growth_cagr"]) * np.random.uniform(0.98, 1.02))
        e_enroll_2023 = int(e_enroll_2024 * (1 - row["population_growth_cagr"]) * np.random.uniform(0.98, 1.02))
        
        schools_data.append({
            "barangay": bgy,
            "public_school_preference_rate": np.round(public_preference, 3),
            "existing_public_kindergartens": num_k_schools,
            "existing_public_k_classrooms": k_classrooms_existing,
            "k_student_enrollment_2023": k_enroll_2023,
            "k_student_enrollment_2024": k_enroll_2024,
            "k_student_enrollment_2025": k_enroll_2025,
            "existing_public_elementary_schools": num_e_schools,
            "existing_public_e_classrooms": e_classrooms_existing,
            "e_student_enrollment_2023": e_enroll_2023,
            "e_student_enrollment_2024": e_enroll_2024,
            "e_student_enrollment_2025": e_enroll_2025
        })
        
    df_schools = pd.DataFrame(schools_data)
    df_schools.to_csv(os.path.join(output_dir, "quezon_school_capacity.csv"), index=False)
    print(f"[SUCCESS] Saved school capacity to {output_dir}/quezon_school_capacity.csv")

if __name__ == "__main__":
    generate_quezon_data()
