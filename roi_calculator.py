"""
roi_calculator.py - Farm Economics & Return on Investment (ROI) Calculator.
Calculates estimated fertilizer amendment costs, seed & cultivation input costs,
projected crop yield, gross market revenue, and estimated net profit based on
live market spot prices and land size in hectares across 42 crops.
"""

# Standard average crop yield baselines (in kg per hectare) under good management
# Derived from ICAR (Indian Council of Agricultural Research) & Ministry of Agriculture statistics
CROP_YIELDS = {
    'apple': 14000.0,       # 14.0 tonnes/ha
    'bajra': 2200.0,        # 2.2 tonnes/ha (Pearl Millet)
    'banana': 35000.0,      # 35.0 tonnes/ha
    'barley': 3000.0,       # 3.0 tonnes/ha
    'blackgram': 800.0,     # 0.8 tonnes/ha
    'cabbage': 28000.0,     # 28.0 tonnes/ha
    'cauliflower': 24000.0, # 24.0 tonnes/ha
    'chickpea': 1100.0,     # 1.1 tonnes/ha
    'chilli': 3200.0,       # 3.2 tonnes/ha (dry chilli eq. / high-value)
    'coconut': 10000.0,     # 10.0 tonnes/ha (fresh nut biomass equivalent)
    'coffee': 1200.0,       # 1.2 tonnes/ha (clean beans)
    'cotton': 2000.0,       # 2.0 tonnes/ha (seed cotton)
    'garlic': 9000.0,       # 9.0 tonnes/ha
    'ginger': 15000.0,      # 15.0 tonnes/ha
    'grapes': 22000.0,      # 22.0 tonnes/ha
    'groundnut': 2100.0,    # 2.1 tonnes/ha
    'jowar': 2400.0,        # 2.4 tonnes/ha (Sorghum)
    'jute': 2600.0,         # 2.6 tonnes/ha (baled raw fiber)
    'kidneybeans': 1200.0,  # 1.2 tonnes/ha
    'lentil': 1000.0,       # 1.0 tonnes/ha
    'maize': 3200.0,        # 3.2 tonnes/ha
    'mango': 8500.0,        # 8.5 tonnes/ha
    'mothbeans': 600.0,     # 0.6 tonnes/ha
    'mungbean': 800.0,      # 0.8 tonnes/ha
    'muskmelon': 18000.0,   # 18.0 tonnes/ha
    'mustard': 1600.0,      # 1.6 tonnes/ha
    'onion': 22000.0,       # 22.0 tonnes/ha
    'orange': 12000.0,      # 12.0 tonnes/ha
    'papaya': 45000.0,      # 45.0 tonnes/ha
    'pigeonpeas': 1000.0,   # 1.0 tonnes/ha
    'pomegranate': 10000.0, # 10.0 tonnes/ha
    'potato': 24000.0,      # 24.0 tonnes/ha
    'ragi': 2000.0,         # 2.0 tonnes/ha (Finger Millet)
    'rice': 3600.0,         # 3.6 tonnes/ha (paddy)
    'rubber': 1600.0,       # 1.6 tonnes/ha (dry latex sheet eq.)
    'soybean': 1800.0,      # 1.8 tonnes/ha
    'sugarcane': 75000.0,   # 75.0 tonnes/ha
    'tea': 2200.0,          # 2.2 tonnes/ha (made tea)
    'tomato': 26000.0,      # 26.0 tonnes/ha
    'turmeric': 6000.0,     # 6.0 tonnes/ha (cured rhizome)
    'watermelon': 30000.0,  # 30.0 tonnes/ha
    'wheat': 3800.0         # 3.8 tonnes/ha
}

# Standard Indian Seed & Baseline Cultivation Input Costs (₹ per hectare)
# Covers certified seeds/planting material, land prep, weeding, and basic plant protection.
# If a crop is absent, calculate_farm_economics falls back to 12% of Gross Revenue.
SEED_INPUT_COSTS = {
    'apple': 65000.0,
    'bajra': 9500.0,
    'banana': 75000.0,
    'barley': 11500.0,
    'blackgram': 10500.0,
    'cabbage': 45000.0,
    'cauliflower': 48000.0,
    'chickpea': 14000.0,
    'chilli': 55000.0,
    'coconut': 32000.0,
    'coffee': 48000.0,
    'cotton': 22000.0,
    'garlic': 72000.0,
    'ginger': 95000.0,
    'grapes': 85000.0,
    'groundnut': 24000.0,
    'jowar': 10000.0,
    'jute': 26000.0,
    'kidneybeans': 15000.0,
    'lentil': 11500.0,
    'maize': 14500.0,
    'mango': 45000.0,
    'mothbeans': 7500.0,
    'mungbean': 10000.0,
    'muskmelon': 28000.0,
    'mustard': 12000.0,
    'onion': 52000.0,
    'orange': 52000.0,
    'papaya': 58000.0,
    'pigeonpeas': 13000.0,
    'pomegranate': 90000.0,
    'potato': 68000.0,
    'ragi': 9500.0,
    'rice': 19500.0,
    'rubber': 42000.0,
    'soybean': 16000.0,
    'sugarcane': 48000.0,
    'tea': 56000.0,
    'tomato': 55000.0,
    'turmeric': 82000.0,
    'watermelon': 32000.0,
    'wheat': 17500.0
}

# Standard Indian retail market prices for common chemical fertilizers (₹/kg)
# Rates based on Government of India subsidized maximum retail prices:
# - Urea (46% N): ₹266.50 / 45kg bag ≈ ₹5.92 - ₹6.00 / kg
# - DAP (18% N, 46% P2O5): ₹1,350 / 50kg bag ≈ ₹27.00 / kg
# - MOP (60% K2O): ₹1,700 / 50kg bag ≈ ₹34.00 / kg
DEFAULT_FERTILIZER_PRICES = {
    'urea': 6.0,  # ₹/kg (Urea 46% N)
    'dap': 27.0,  # ₹/kg (Di-Ammonium Phosphate 46% P2O5)
    'mop': 34.0   # ₹/kg (Muriate of Potash 60% K2O)
}


def calculate_farm_economics(crop_name: str,
                             market_price: float,
                             farm_size_ha: float = 1.0,
                             treatment_plan: dict = None,
                             custom_prices: dict = None) -> dict:
    """
    Computes farm economics, fertilizer amendment costs, seed & cultivation input costs,
    projected revenue, and net profit:
        Net Profit = Gross Revenue - (Fertilizer Cost + Seed & Input Cost)

    Args:
        crop_name (str): The recommended crop name (e.g. 'rice', 'wheat').
        market_price (float): Live or historical market rate in ₹/kg.
        farm_size_ha (float): Farm cultivable size in hectares (defaults to 1.0).
        treatment_plan (dict): The dictionary returned by fertilizer_calc.calculate_soil_amendments.
        custom_prices (dict): Optional custom fertilizer rates in ₹/kg.

    Returns:
        dict: Detailed economics metrics, revenue, cost breakdown, and net profit.
    """
    clean_crop = str(crop_name).strip().lower()
    farm_ha = max(0.01, float(farm_size_ha))
    mkt_price = max(0.0, float(market_price))

    prices = dict(DEFAULT_FERTILIZER_PRICES)
    if custom_prices and isinstance(custom_prices, dict):
        prices.update(custom_prices)

    # 1. EXTRACT NUTRIENT DEFICITS
    deficit_n = 0.0
    deficit_p = 0.0
    deficit_k = 0.0

    if treatment_plan and isinstance(treatment_plan, dict):
        nutrients = treatment_plan.get('nutrients', {})
        delta_n = float(nutrients.get('N', {}).get('delta', 0.0))
        delta_p = float(nutrients.get('P', {}).get('delta', 0.0))
        delta_k = float(nutrients.get('K', {}).get('delta', 0.0))

        # Deficit is positive when delta (user - ideal) is negative
        if delta_n < 0:
            deficit_n = abs(delta_n)
        if delta_p < 0:
            deficit_p = abs(delta_p)
        if delta_k < 0:
            deficit_k = abs(delta_k)

    # 2. CALCULATE COMMERCIAL FERTILIZER REQUIREMENTS (kg)
    # Urea: 46% Nitrogen
    # DAP: 46% Phosphorus (P2O5)
    # MOP: 60% Potassium (K2O)
    urea_kg = (deficit_n / 0.46) * farm_ha
    dap_kg = (deficit_p / 0.46) * farm_ha
    mop_kg = (deficit_k / 0.60) * farm_ha

    urea_cost = urea_kg * prices['urea']
    dap_cost = dap_kg * prices['dap']
    mop_cost = mop_kg * prices['mop']

    total_fertilizer_cost = urea_cost + dap_cost + mop_cost

    # 3. PROJECTED YIELD & GROSS REVENUE
    baseline_yield_ha = CROP_YIELDS.get(clean_crop, 3000.0)
    total_yield_kg = baseline_yield_ha * farm_ha
    gross_revenue = total_yield_kg * mkt_price

    # 4. SEED & CULTIVATION INPUT COST (with 12% of Gross Revenue fallback)
    if clean_crop in SEED_INPUT_COSTS:
        seed_cost_per_ha = SEED_INPUT_COSTS[clean_crop]
        seed_input_cost = seed_cost_per_ha * farm_ha
        seed_cost_is_fallback = False
    else:
        seed_input_cost = gross_revenue * 0.12
        seed_cost_per_ha = seed_input_cost / farm_ha
        seed_cost_is_fallback = True

    total_input_cost = total_fertilizer_cost + seed_input_cost

    # 5. PROFITABILITY & ROI
    net_profit = gross_revenue - total_input_cost
    profit_margin_pct = (net_profit / gross_revenue * 100.0) if gross_revenue > 0 else 0.0
    roi_pct = ((net_profit / total_input_cost) * 100.0) if total_input_cost > 0 else 0.0

    return {
        'crop': clean_crop,
        'farm_size_ha': round(farm_ha, 2),
        'market_price_per_kg': round(mkt_price, 2),
        'yield_per_ha_kg': round(baseline_yield_ha, 1),
        'total_yield_kg': round(total_yield_kg, 1),
        'gross_revenue': round(gross_revenue, 2),
        'fertilizer_cost': round(total_fertilizer_cost, 2),
        'seed_input_cost': round(seed_input_cost, 2),
        'seed_cost_per_ha': round(seed_cost_per_ha, 2),
        'seed_cost_is_fallback': seed_cost_is_fallback,
        'total_input_cost': round(total_input_cost, 2),
        'net_profit': round(net_profit, 2),
        'profit_margin_pct': round(profit_margin_pct, 1),
        'roi_pct': round(roi_pct, 1),
        'fertilizer_breakdown': {
            'Urea': {
                'nutrient': 'Nitrogen (N)',
                'deficit_per_ha': round(deficit_n, 1),
                'total_qty_kg': round(urea_kg, 1),
                'rate_per_kg': prices['urea'],
                'cost': round(urea_cost, 2)
            },
            'DAP': {
                'nutrient': 'Phosphorus (P)',
                'deficit_per_ha': round(deficit_p, 1),
                'total_qty_kg': round(dap_kg, 1),
                'rate_per_kg': prices['dap'],
                'cost': round(dap_cost, 2)
            },
            'MOP': {
                'nutrient': 'Potassium (K)',
                'deficit_per_ha': round(deficit_k, 1),
                'total_qty_kg': round(mop_kg, 1),
                'rate_per_kg': prices['mop'],
                'cost': round(mop_cost, 2)
            }
        }
    }


if __name__ == "__main__":
    print("Testing roi_calculator.py...")
    from fertilizer_calc import calculate_soil_amendments
    sample_soil = [90, 42, 43, 18.0, 52.0, 7.1, 60.0]
    t_plan = calculate_soil_amendments(sample_soil, 'wheat')
    res = calculate_farm_economics(crop_name='wheat', market_price=25.5, farm_size_ha=2.0, treatment_plan=t_plan)
    print(f"Crop: {res['crop'].upper()} | Farm Size: {res['farm_size_ha']} ha")
    print(f"Total Yield: {res['total_yield_kg']} kg @ Rs.{res['market_price_per_kg']}/kg")
    print(f"Gross Revenue: Rs.{res['gross_revenue']:,.2f}")
    print(f"Fertilizer Cost: Rs.{res['fertilizer_cost']:,.2f}")
    print(f"Seed & Input Cost: Rs.{res['seed_input_cost']:,.2f} (Rs.{res['seed_cost_per_ha']:,.2f}/ha)")
    print(f"Net Profit: Rs.{res['net_profit']:,.2f} (Margin: {res['profit_margin_pct']}%, ROI: {res['roi_pct']}%)")
