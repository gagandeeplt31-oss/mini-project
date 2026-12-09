"""
fertilizer_calc.py - Fertilizer & Soil Amendment Calculator for AgriSmart.

Compares user's soil nutrient parameters (N, P, K, pH) against ideal agronomic baselines
derived from crop_recommendation.csv. Generates exact deficit/surplus metrics and
specific, actionable amendment advice (fertilizer applications, withholding recommendations,
agricultural lime, or elemental sulfur).
"""

import pandas as pd
import numpy as np

# Explicit Agronomic Target Means & Ranges for all 42 crops (ICAR/dataset baselines)
CROP_IDEAL_TARGETS = {
    'apple':       {'N': 20.8,   'P': 134.22, 'K': 199.89, 'ph': 5.93, 'N_range': (0.0, 40.0),    'P_range': (120.0, 145.0), 'K_range': (195.0, 205.0), 'ph_range': (5.51, 6.5)},
    'bajra':       {'N': 57.31,  'P': 30.55,  'K': 22.82,  'ph': 7.5,  'N_range': (45.0, 70.0),   'P_range': (20.0, 40.0),   'K_range': (15.0, 30.0),   'ph_range': (6.84, 8.17)},
    'banana':      {'N': 100.23, 'P': 82.01,  'K': 50.05,  'ph': 5.98, 'N_range': (80.0, 120.0),  'P_range': (70.0, 95.0),   'K_range': (45.0, 55.0),   'ph_range': (5.51, 6.49)},
    'barley':      {'N': 67.71,  'P': 37.98,  'K': 27.75,  'ph': 7.73, 'N_range': (55.0, 80.0),   'P_range': (30.0, 48.0),   'K_range': (20.0, 35.0),   'ph_range': (7.01, 8.49)},
    'blackgram':   {'N': 40.02,  'P': 67.47,  'K': 19.24,  'ph': 7.13, 'N_range': (20.0, 60.0),   'P_range': (55.0, 80.0),   'K_range': (15.0, 25.0),   'ph_range': (6.5, 7.78)},
    'cabbage':     {'N': 139.53, 'P': 75.68,  'K': 75.54,  'ph': 6.45, 'N_range': (125.0, 155.0), 'P_range': (65.0, 85.0),   'K_range': (65.0, 85.0),   'ph_range': (6.0, 6.99)},
    'cauliflower': {'N': 101.06, 'P': 99.09,  'K': 102.37, 'ph': 6.73, 'N_range': (85.0, 115.0),  'P_range': (85.0, 110.0),  'K_range': (90.0, 115.0),  'ph_range': (6.2, 7.19)},
    'chickpea':    {'N': 40.09,  'P': 67.79,  'K': 79.92,  'ph': 7.34, 'N_range': (20.0, 60.0),   'P_range': (55.0, 80.0),   'K_range': (75.0, 85.0),   'ph_range': (5.99, 8.87)},
    'chilli':      {'N': 112.1,  'P': 65.92,  'K': 65.2,   'ph': 6.82, 'N_range': (95.0, 125.0),  'P_range': (55.0, 75.0),   'K_range': (55.0, 75.0),   'ph_range': (6.03, 7.48)},
    'coconut':     {'N': 21.98,  'P': 16.93,  'K': 30.59,  'ph': 5.98, 'N_range': (0.0, 40.0),    'P_range': (5.0, 30.0),    'K_range': (25.0, 35.0),   'ph_range': (5.5, 6.47)},
    'coffee':      {'N': 101.2,  'P': 28.74,  'K': 29.94,  'ph': 6.79, 'N_range': (80.0, 120.0),  'P_range': (15.0, 40.0),   'K_range': (25.0, 35.0),   'ph_range': (6.02, 7.49)},
    'cotton':      {'N': 117.77, 'P': 46.24,  'K': 19.56,  'ph': 6.91, 'N_range': (100.0, 140.0), 'P_range': (35.0, 60.0),   'K_range': (15.0, 25.0),   'ph_range': (5.8, 7.99)},
    'garlic':      {'N': 110.23, 'P': 73.54,  'K': 65.56,  'ph': 6.55, 'N_range': (95.0, 125.0),  'P_range': (60.0, 85.0),   'K_range': (55.0, 75.0),   'ph_range': (6.01, 7.17)},
    'ginger':      {'N': 83.93,  'P': 55.26,  'K': 102.14, 'ph': 5.85, 'N_range': (70.0, 95.0),   'P_range': (45.0, 65.0),   'K_range': (85.0, 115.0),  'ph_range': (5.4, 6.38)},
    'grapes':      {'N': 23.18,  'P': 132.53, 'K': 200.11, 'ph': 6.03, 'N_range': (0.0, 40.0),    'P_range': (120.0, 145.0), 'K_range': (195.0, 205.0), 'ph_range': (5.51, 6.5)},
    'groundnut':   {'N': 29.94,  'P': 54.01,  'K': 36.83,  'ph': 6.46, 'N_range': (20.0, 40.0),   'P_range': (45.0, 65.0),   'K_range': (30.0, 45.0),   'ph_range': (6.0, 6.98)},
    'jowar':       {'N': 77.47,  'P': 39.77,  'K': 37.83,  'ph': 7.28, 'N_range': (65.0, 95.0),   'P_range': (30.0, 50.0),   'K_range': (30.0, 45.0),   'ph_range': (6.51, 7.98)},
    'jute':        {'N': 78.4,   'P': 46.86,  'K': 39.99,  'ph': 6.73, 'N_range': (60.0, 100.0),  'P_range': (35.0, 60.0),   'K_range': (35.0, 45.0),   'ph_range': (6.0, 7.49)},
    'kidneybeans': {'N': 20.75,  'P': 67.54,  'K': 20.05,  'ph': 5.75, 'N_range': (0.0, 40.0),    'P_range': (55.0, 80.0),   'K_range': (15.0, 25.0),   'ph_range': (5.5, 6.0)},
    'lentil':      {'N': 18.77,  'P': 68.36,  'K': 19.41,  'ph': 6.93, 'N_range': (0.0, 40.0),    'P_range': (55.0, 80.0),   'K_range': (15.0, 25.0),   'ph_range': (5.92, 7.84)},
    'maize':       {'N': 77.76,  'P': 48.44,  'K': 19.79,  'ph': 6.25, 'N_range': (60.0, 100.0),  'P_range': (35.0, 60.0),   'K_range': (15.0, 25.0),   'ph_range': (5.51, 7.0)},
    'mango':       {'N': 20.07,  'P': 27.18,  'K': 29.92,  'ph': 5.77, 'N_range': (0.0, 40.0),    'P_range': (15.0, 40.0),   'K_range': (25.0, 35.0),   'ph_range': (4.51, 6.97)},
    'mothbeans':   {'N': 21.44,  'P': 48.01,  'K': 20.23,  'ph': 6.83, 'N_range': (0.0, 40.0),    'P_range': (35.0, 60.0),   'K_range': (15.0, 25.0),   'ph_range': (3.5, 9.94)},
    'mungbean':    {'N': 20.99,  'P': 47.28,  'K': 19.87,  'ph': 6.72, 'N_range': (0.0, 40.0),    'P_range': (35.0, 60.0),   'K_range': (15.0, 25.0),   'ph_range': (6.22, 7.2)},
    'muskmelon':   {'N': 100.32, 'P': 17.72,  'K': 50.08,  'ph': 6.36, 'N_range': (80.0, 120.0),  'P_range': (5.0, 30.0),    'K_range': (45.0, 55.0),   'ph_range': (6.0, 6.78)},
    'mustard':     {'N': 80.0,   'P': 45.58,  'K': 31.97,  'ph': 7.04, 'N_range': (65.0, 95.0),   'P_range': (35.0, 55.0),   'K_range': (25.0, 40.0),   'ph_range': (6.4, 7.8)},
    'onion':       {'N': 100.27, 'P': 56.07,  'K': 75.31,  'ph': 6.89, 'N_range': (85.0, 115.0),  'P_range': (45.0, 65.0),   'K_range': (65.0, 85.0),   'ph_range': (6.2, 7.49)},
    'orange':      {'N': 19.58,  'P': 16.55,  'K': 10.01,  'ph': 7.02, 'N_range': (0.0, 40.0),    'P_range': (5.0, 30.0),    'K_range': (5.0, 15.0),    'ph_range': (6.01, 8.0)},
    'papaya':      {'N': 49.88,  'P': 59.05,  'K': 50.04,  'ph': 6.74, 'N_range': (31.0, 70.0),   'P_range': (46.0, 70.0),   'K_range': (45.0, 55.0),   'ph_range': (6.5, 6.99)},
    'pigeonpeas':  {'N': 20.73,  'P': 67.73,  'K': 20.29,  'ph': 5.79, 'N_range': (0.0, 40.0),    'P_range': (55.0, 80.0),   'K_range': (15.0, 25.0),   'ph_range': (4.55, 7.45)},
    'pomegranate': {'N': 18.87,  'P': 18.75,  'K': 40.21,  'ph': 6.43, 'N_range': (0.0, 40.0),    'P_range': (5.0, 30.0),    'K_range': (35.0, 45.0),   'ph_range': (5.56, 7.2)},
    'potato':      {'N': 122.12, 'P': 92.64,  'K': 131.58, 'ph': 5.78, 'N_range': (105.0, 140.0), 'P_range': (80.0, 105.0),  'K_range': (115.0, 145.0), 'ph_range': (5.22, 6.38)},
    'ragi':        {'N': 52.99,  'P': 36.22,  'K': 32.12,  'ph': 5.78, 'N_range': (40.0, 65.0),   'P_range': (25.0, 45.0),   'K_range': (25.0, 40.0),   'ph_range': (5.0, 6.49)},
    'rice':        {'N': 79.89,  'P': 47.58,  'K': 39.87,  'ph': 6.43, 'N_range': (60.0, 99.0),   'P_range': (35.0, 60.0),   'K_range': (35.0, 45.0),   'ph_range': (5.01, 7.87)},
    'rubber':      {'N': 46.87,  'P': 35.45,  'K': 44.92,  'ph': 5.01, 'N_range': (35.0, 60.0),   'P_range': (25.0, 45.0),   'K_range': (35.0, 55.0),   'ph_range': (4.41, 5.6)},
    'soybean':     {'N': 36.6,   'P': 72.58,  'K': 42.26,  'ph': 6.54, 'N_range': (25.0, 50.0),   'P_range': (60.0, 85.0),   'K_range': (35.0, 50.0),   'ph_range': (6.0, 7.2)},
    'sugarcane':   {'N': 190.7,  'P': 78.75,  'K': 110.08, 'ph': 7.05, 'N_range': (160.0, 220.0), 'P_range': (65.0, 95.0),   'K_range': (90.0, 125.0),  'ph_range': (6.23, 7.78)},
    'tea':         {'N': 122.88, 'P': 35.05,  'K': 55.32,  'ph': 4.84, 'N_range': (105.0, 140.0), 'P_range': (25.0, 45.0),   'K_range': (45.0, 65.0),   'ph_range': (4.23, 5.35)},
    'tomato':      {'N': 111.56, 'P': 87.82,  'K': 96.12,  'ph': 6.52, 'N_range': (95.0, 130.0),  'P_range': (75.0, 100.0),  'K_range': (80.0, 110.0),  'ph_range': (6.04, 6.98)},
    'turmeric':    {'N': 117.71, 'P': 59.55,  'K': 114.29, 'ph': 5.86, 'N_range': (100.0, 135.0), 'P_range': (50.0, 70.0),   'K_range': (100.0, 130.0), 'ph_range': (5.2, 6.48)},
    'watermelon':  {'N': 99.42,  'P': 17.0,   'K': 50.22,  'ph': 6.5,  'N_range': (80.0, 120.0),  'P_range': (5.0, 30.0),    'K_range': (45.0, 55.0),   'ph_range': (6.0, 6.96)},
    'wheat':       {'N': 117.88, 'P': 60.47,  'K': 42.66,  'ph': 7.15, 'N_range': (100.0, 135.0), 'P_range': (50.0, 70.0),   'K_range': (35.0, 50.0),   'ph_range': (6.52, 7.8)},
}

# Cache for crop baseline means: {crop_lower: {'N': float, 'P': float, 'K': float, 'ph': float}}
_CROP_BASELINES = None


def load_crop_baselines(dataset_path="crop_recommendation.csv"):
    """
    Computes and caches mean N, P, K, and pH values for each crop in crop_recommendation.csv,
    merged with CROP_IDEAL_TARGETS.
    """
    global _CROP_BASELINES
    if _CROP_BASELINES is not None:
        return _CROP_BASELINES

    merged = {k: {'N': v['N'], 'P': v['P'], 'K': v['K'], 'ph': v['ph']} for k, v in CROP_IDEAL_TARGETS.items()}
    try:
        df = pd.read_csv(dataset_path)
        df['label'] = df['label'].astype(str).str.strip().str.lower()
        grouped = df.groupby('label')[['N', 'P', 'K', 'ph']].mean().round(2)
        for crop, vals in grouped.to_dict(orient='index').items():
            merged[crop] = vals
    except Exception as e:
        print(f"[Warning] Failed to load crop baselines from {dataset_path}: {e}")
    _CROP_BASELINES = merged
    return _CROP_BASELINES


def get_crop_baseline(crop_name, dataset_path="crop_recommendation.csv"):
    """
    Returns ideal baseline dict {'N': float, 'P': float, 'K': float, 'ph': float} for a given crop.
    """
    baselines = load_crop_baselines(dataset_path)
    crop_clean = str(crop_name).strip().lower()
    if crop_clean in baselines:
        return baselines[crop_clean]
    if crop_clean in CROP_IDEAL_TARGETS:
        t = CROP_IDEAL_TARGETS[crop_clean]
        return {'N': t['N'], 'P': t['P'], 'K': t['K'], 'ph': t['ph']}
    
    # Fallback to general agronomic averages if crop not found
    return {'N': 50.0, 'P': 50.0, 'K': 50.0, 'ph': 6.5}


def calculate_soil_amendments(user_soil, crop_name, dataset_path="crop_recommendation.csv", tolerance=2.0, ph_tolerance=0.25):
    """
    Calculates exact deficit/surplus for N, P, K and pH against the crop's ideal baseline.
    
    Args:
        user_soil (dict or list): Either dict with keys 'N', 'P', 'K', 'ph' or list [N, P, K, temp, hum, ph, rain]
        crop_name (str): The recommended crop name (e.g., 'rice', 'coffee')
        dataset_path (str): Path to crop_recommendation.csv
        tolerance (float): Nutrient unit tolerance for optimal classification
        ph_tolerance (float): pH tolerance for optimal classification
        
    Returns:
        dict: Detailed treatment plan with nutrient metrics, deltas, and actionable advice.
    """
    # Normalize user inputs
    if isinstance(user_soil, (list, tuple)):
        # Expected standard index: 0:N, 1:P, 2:K, 5:ph
        u_n = float(user_soil[0])
        u_p = float(user_soil[1])
        u_k = float(user_soil[2])
        u_ph = float(user_soil[5]) if len(user_soil) > 5 else 6.5
    elif isinstance(user_soil, dict):
        u_n = float(user_soil.get('N', user_soil.get('n', 0)))
        u_p = float(user_soil.get('P', user_soil.get('p', 0)))
        u_k = float(user_soil.get('K', user_soil.get('k', 0)))
        u_ph = float(user_soil.get('ph', user_soil.get('pH', 6.5)))
    else:
        raise ValueError("user_soil must be a dict or list/tuple of soil values")

    crop_clean = str(crop_name).strip().lower()
    ideal = get_crop_baseline(crop_clean, dataset_path=dataset_path)
    
    ideal_n = ideal['N']
    ideal_p = ideal['P']
    ideal_k = ideal['K']
    ideal_ph = ideal['ph']
    
    # Calculate deltas (user - ideal)
    # Negative delta = deficit (shortage)
    # Positive delta = surplus
    delta_n = round(u_n - ideal_n, 1)
    delta_p = round(u_p - ideal_p, 1)
    delta_k = round(u_k - ideal_k, 1)
    delta_ph = round(u_ph - ideal_ph, 2)
    
    actionable_advice = []
    nutrients = {}
    
    # 1. NITROGEN (N)
    if delta_n < -tolerance:
        shortage = abs(delta_n)
        urea_equiv = round(shortage / 0.46, 1)  # Urea is ~46% Nitrogen
        status_n = "Deficit"
        advice_n = (
            f"**Nitrogen (N) Deficit:** Soil is short by **{shortage:.1f} kg/ha** compared to {crop_clean.capitalize()}'s "
            f"ideal ({ideal_n:.1f} kg/ha). Apply **{shortage:.1f} kg/ha of pure N** "
            f"(equivalent to approx. **{urea_equiv:.1f} kg/ha of Urea [46% N]**) split across early vegetative stages."
        )
    elif delta_n > tolerance:
        surplus = delta_n
        status_n = "Surplus"
        advice_n = (
            f"**Nitrogen (N) Surplus:** Soil has a surplus of **+{surplus:.1f} kg/ha** above the ideal ({ideal_n:.1f} kg/ha). "
            f"**Withhold nitrogen fertilizers** to prevent excessive vegetative foliar growth, delayed flowering, lodging, "
            f"and nitrate leaching toxicity."
        )
    else:
        status_n = "Optimal"
        advice_n = (
            f"**Nitrogen (N) Balanced:** Soil nitrogen ({u_n:.1f} kg/ha) is right on target for {crop_clean.capitalize()} "
            f"(ideal baseline: {ideal_n:.1f} kg/ha). Maintain standard maintenance application only."
        )
    
    nutrients['N'] = {
        'user': u_n,
        'ideal': ideal_n,
        'delta': delta_n,
        'status': status_n,
        'advice': advice_n
    }
    actionable_advice.append(advice_n)
    
    # 2. PHOSPHORUS (P)
    if delta_p < -tolerance:
        shortage = abs(delta_p)
        dap_equiv = round(shortage / 0.46, 1)  # DAP is ~46% P2O5
        status_p = "Deficit"
        advice_p = (
            f"**Phosphorus (P) Deficit:** Soil is short by **{shortage:.1f} kg/ha** compared to {crop_clean.capitalize()}'s "
            f"ideal ({ideal_p:.1f} kg/ha). Apply **{shortage:.1f} kg/ha of Phosphorus** "
            f"(e.g., via **{dap_equiv:.1f} kg/ha of DAP** or Single Super Phosphate [SSP]) as a basal dressing to promote strong root establishment."
        )
    elif delta_p > tolerance:
        surplus = delta_p
        status_p = "Surplus"
        advice_p = (
            f"**Phosphorus (P) Surplus:** Soil has a surplus of **+{surplus:.1f} kg/ha** above the ideal ({ideal_p:.1f} kg/ha). "
            f"**Withhold phosphate fertilizers** to prevent interference with zinc (Zn) and iron (Fe) micronutrient uptake."
        )
    else:
        status_p = "Optimal"
        advice_p = (
            f"**Phosphorus (P) Balanced:** Soil phosphorus ({u_p:.1f} kg/ha) matches the ideal requirement ({ideal_p:.1f} kg/ha) for {crop_clean.capitalize()}."
        )
        
    nutrients['P'] = {
        'user': u_p,
        'ideal': ideal_p,
        'delta': delta_p,
        'status': status_p,
        'advice': advice_p
    }
    actionable_advice.append(advice_p)
    
    # 3. POTASSIUM (K)
    if delta_k < -tolerance:
        shortage = abs(delta_k)
        mop_equiv = round(shortage / 0.60, 1)  # MOP is ~60% K2O
        status_k = "Deficit"
        advice_k = (
            f"**Potassium (K) Deficit:** Soil is short by **{shortage:.1f} kg/ha** compared to {crop_clean.capitalize()}'s "
            f"ideal ({ideal_k:.1f} kg/ha). Apply **{shortage:.1f} kg/ha of Potassium** "
            f"(equivalent to approx. **{mop_equiv:.1f} kg/ha of Muriate of Potash [MOP 60% K₂O]**) to bolster disease resistance, drought tolerance, and grain/fruit filling."
        )
    elif delta_k > tolerance:
        surplus = delta_k
        status_k = "Surplus"
        advice_k = (
            f"**Potassium (K) Surplus:** Soil has a surplus of **+{surplus:.1f} kg/ha** above the ideal ({ideal_k:.1f} kg/ha). "
            f"**Withhold potassium fertilizers** to avoid antagonizing magnesium (Mg) and calcium (Ca) absorption."
        )
    else:
        status_k = "Optimal"
        advice_k = (
            f"**Potassium (K) Balanced:** Soil potassium ({u_k:.1f} kg/ha) meets {crop_clean.capitalize()}'s optimal baseline ({ideal_k:.1f} kg/ha)."
        )
        
    nutrients['K'] = {
        'user': u_k,
        'ideal': ideal_k,
        'delta': delta_k,
        'status': status_k,
        'advice': advice_k
    }
    actionable_advice.append(advice_k)
    
    # 4. SOIL pH AMENDMENT
    if delta_ph < -ph_tolerance:
        status_ph = "Too Acidic"
        advice_ph = (
            f"**Soil pH is Too Acidic ({u_ph:.2f} vs Ideal {ideal_ph:.2f}):** Soil acidity impairs nutrient availability and microbial health. "
            f"Apply **agricultural lime** (calcium carbonate, CaCO₃) or **dolomitic limestone** to raise soil pH into {crop_clean.capitalize()}'s optimal zone."
        )
    elif delta_ph > ph_tolerance:
        status_ph = "Too Alkaline"
        advice_ph = (
            f"**Soil pH is Too Alkaline ({u_ph:.2f} vs Ideal {ideal_ph:.2f}):** High alkalinity reduces phosphorus and micronutrient solubility. "
            f"Apply **elemental sulfur** (or agricultural gypsum / organic compost) to gently lower soil pH into {crop_clean.capitalize()}'s ideal range."
        )
    else:
        status_ph = "Optimal"
        advice_ph = (
            f"**Soil pH is Optimal ({u_ph:.2f}):** Soil pH is well-balanced and within the ideal range ({ideal_ph:.2f}) for {crop_clean.capitalize()}. No pH amendment required."
        )
        
    ph_info = {
        'user': u_ph,
        'ideal': ideal_ph,
        'delta': delta_ph,
        'status': status_ph,
        'advice': advice_ph
    }
    actionable_advice.append(advice_ph)
    
    return {
        'crop': crop_clean,
        'nutrients': nutrients,
        'ph': ph_info,
        'actionable_advice': actionable_advice
    }


if __name__ == "__main__":
    print("--- Testing fertilizer_calc.py ---")
    sample_soil = [90, 42, 43, 20.8, 82.0, 6.5, 202.9]
    plan = calculate_soil_amendments(sample_soil, 'rice')
    print(f"Crop: {plan['crop']}")
    for k, v in plan['nutrients'].items():
        print(f"{k}: User={v['user']}, Ideal={v['ideal']}, Delta={v['delta']:+g}, Status={v['status']}")
    print(f"pH: User={plan['ph']['user']}, Ideal={plan['ph']['ideal']}, Delta={plan['ph']['delta']:+g}, Status={plan['ph']['status']}")
    print("\nActionable Advice:")
    for a in plan['actionable_advice']:
        print(" -", a)
