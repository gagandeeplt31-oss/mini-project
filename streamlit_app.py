import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from market_fetcher import get_crop_price, BADGE_LIVE, BADGE_HISTORICAL
from fertilizer_calc import calculate_soil_amendments
from report_generator import generate_farm_report_pdf
from weather_fetcher import detect_ip_location, geocode_district, fetch_live_weather
from roi_calculator import calculate_farm_economics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CROP_CSV = os.path.join(BASE_DIR, 'crop_recommendation.csv')
MARKET_CSV = os.path.join(BASE_DIR, 'market_prices.csv')
PERF_CSV = os.path.join(BASE_DIR, 'model_performance.csv')

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="AgriSmart: Decision Support System", layout="wide")

# Professional CSS Styling
st.markdown("""
    <style>
    /* Standard / Utility Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #2e7d32 0%, #1b5e20 100%);
        color: #ffffff !important;
        font-size: 15px;
        font-weight: 600;
        letter-spacing: 0.4px;
        height: 44px;
        padding: 8px 16px;
        border-radius: 10px;
        border: none;
        box-shadow: 0 3px 10px rgba(46, 125, 50, 0.22);
        transition: all 0.22s ease-in-out;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #388e3c 0%, #2e7d32 100%);
        box-shadow: 0 5px 16px rgba(46, 125, 50, 0.36);
        transform: translateY(-1px);
        color: #ffffff !important;
    }
    .stButton > button:active {
        transform: translateY(0);
        box-shadow: 0 2px 8px rgba(46, 125, 50, 0.25);
    }

    /* Prominent Primary CTA Button */
    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {
        width: 100%;
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 55%, #388e3c 100%) !important;
        color: #ffffff !important;
        font-size: 21px !important;
        font-weight: 700 !important;
        letter-spacing: 0.6px !important;
        height: 60px !important;
        padding: 14px 28px !important;
        border-radius: 14px !important;
        border: none !important;
        box-shadow: 0 8px 24px rgba(27, 94, 32, 0.35) !important;
        transition: all 0.25s ease-in-out !important;
    }
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background: linear-gradient(135deg, #2e7d32 0%, #388e3c 55%, #43a047 100%) !important;
        box-shadow: 0 10px 28px rgba(27, 94, 32, 0.48) !important;
        transform: translateY(-2px) !important;
        color: #ffffff !important;
    }

    /* Result Card with Modern Soft Shadow & Rounded Corners */
    .result-card {
        padding: 26px 24px;
        border-radius: 20px;
        background: linear-gradient(145deg, #ffffff 0%, #f4fbf5 100%);
        border: 1.5px solid #a5d6a7;
        box-shadow: 0 10px 30px -5px rgba(46, 125, 50, 0.12), 0 4px 12px -2px rgba(46, 125, 50, 0.06);
        text-align: center;
        color: #000000;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .result-card:hover {
        box-shadow: 0 14px 35px -5px rgba(46, 125, 50, 0.16), 0 6px 16px -2px rgba(46, 125, 50, 0.08);
    }

    /* Container Borders */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px !important;
        border: 1px solid #c8e6c9 !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.03);
        padding: 12px;
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        border: 1px solid #c8e6c9;
        border-radius: 14px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. BACKEND LOGIC, CONSTRAINTS & PRESETS
# ==========================================
FEATURE_CONSTRAINTS = {
    'N': {
        'label': 'Nitrogen (N) [kg/ha]',
        'min_value': 0.0,
        'max_value': 300.0,
        'step': 1.0,
        'help': 'Available Nitrogen in topsoil (cannot be negative, 0.0 to 300.0 kg/ha)'
    },
    'P': {
        'label': 'Phosphorus (P) [kg/ha]',
        'min_value': 0.0,
        'max_value': 300.0,
        'step': 1.0,
        'help': 'Available Phosphorus in topsoil (cannot be negative, 0.0 to 300.0 kg/ha)'
    },
    'K': {
        'label': 'Potassium (K) [kg/ha]',
        'min_value': 0.0,
        'max_value': 300.0,
        'step': 1.0,
        'help': 'Available Potassium in topsoil (cannot be negative, 0.0 to 300.0 kg/ha)'
    },
    'ph': {
        'label': 'Soil pH',
        'min_value': 0.0,
        'max_value': 14.0,
        'step': 0.1,
        'help': 'Soil pH scale (strictly 0.0 to 14.0)'
    },
    'temperature': {
        'label': 'Temperature (°C)',
        'min_value': 0.0,
        'max_value': 60.0,
        'step': 0.5,
        'help': 'Average growing season temperature (0.0 to 60.0 °C)'
    },
    'humidity': {
        'label': 'Relative Humidity (%)',
        'min_value': 0.0,
        'max_value': 100.0,
        'step': 1.0,
        'help': 'Ambient relative humidity (strictly 0.0 to 100.0%)'
    },
    'rainfall': {
        'label': 'Seasonal Rainfall (mm)',
        'min_value': 0.0,
        'max_value': 1500.0,
        'step': 5.0,
        'help': 'Total seasonal precipitation (cannot be negative, min 0.0 mm)'
    }
}

OFFLINE_REGIONAL_PRESETS = {
    "Kota (Rajasthan)": {
        "description": "Semi-arid agro-climatic profile with higher daytime temperature, low rainfall, and slightly alkaline-neutral alluvial soil.",
        "N": 65.0,
        "P": 34.0,
        "K": 29.0,
        "temperature": 31.0,
        "humidity": 48.0,
        "ph": 7.5,
        "rainfall": 48.0,
        "farm_size_ha": 2.0
    },
    "Pune (Maharashtra)": {
        "description": "Moderate rainfall Deccan plateau climate with balanced humidity and fertile medium-black soil chemistry.",
        "N": 98.0,
        "P": 62.0,
        "K": 72.0,
        "temperature": 23.5,
        "humidity": 63.0,
        "ph": 6.7,
        "rainfall": 72.0,
        "farm_size_ha": 1.5
    },
    "Mysore (Karnataka)": {
        "description": "Southern transitional zone with higher monsoon rainfall, elevated humidity, and slightly acidic red/loamy soil.",
        "N": 60.0,
        "P": 42.0,
        "K": 38.0,
        "temperature": 26.5,
        "humidity": 72.0,
        "ph": 6.0,
        "rainfall": 120.0,
        "farm_size_ha": 1.5
    }
}


@st.cache_resource
def load_and_train():
    """Trains the Random Forest model once on the 42-crop dataset and caches it."""
    try:
        df = pd.read_csv(CROP_CSV)
        X = df.drop('label', axis=1)
        y = df['label']

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)

        return model, scaler, X.columns.tolist()
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None, None, None


def get_smart_recommendation(user_data, model, scaler, market_df, threshold=0.30, allow_live=True):
    """
    Two-stage recommendation:
    1) Identify top 3 biological candidates via Random Forest probabilities.
    2) Filter viable candidates (>= threshold) and select the highest spot-price crop.
    """
    feature_names = scaler.feature_names_in_ if hasattr(scaler, 'feature_names_in_') else None
    if feature_names is not None:
        user_df = pd.DataFrame([user_data], columns=feature_names)
        user_scaled = scaler.transform(user_df)
    else:
        user_scaled = scaler.transform([user_data])
    probs = model.predict_proba(user_scaled)[0]
    classes = model.classes_

    # Top 3 biological candidates
    top_indices = np.argsort(probs)[-3:][::-1]
    top_candidates = [(str(classes[i]), float(probs[i])) for i in top_indices]

    # Risk Management: Filter by minimum biological viability threshold (30%)
    viable_candidates = [c for c in top_candidates if c[1] >= threshold]

    best_crop = None
    highest_price = -1.0
    best_badge = BADGE_HISTORICAL

    if viable_candidates:
        for crop, prob in viable_candidates:
            price, badge, _ = get_crop_price(crop, fallback_csv=MARKET_CSV, allow_live=allow_live)
            if price > highest_price:
                highest_price = price
                best_crop = crop
                best_badge = badge

    # Fallback: Pick the most biologically suitable regardless of profit if none are viable
    if not best_crop:
        best_crop = top_candidates[0][0]
        highest_price, best_badge, _ = get_crop_price(best_crop, fallback_csv=MARKET_CSV, allow_live=allow_live)

    return best_crop, highest_price, best_badge, top_candidates


def _extract_shap_importance(shap_values, crop_index, n_classes, n_features):
    """Extracts 1D SHAP feature contributions across SHAP versions."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[crop_index][0], dtype=float)
    if isinstance(shap_values, np.ndarray):
        if shap_values.ndim == 3:
            if shap_values.shape[2] == n_classes:
                return np.asarray(shap_values[0, :, crop_index], dtype=float)
            if shap_values.shape[0] == n_classes:
                return np.asarray(shap_values[crop_index, 0, :], dtype=float)
            return np.asarray(shap_values[0, :, crop_index], dtype=float)
        if shap_values.ndim == 2:
            return np.asarray(shap_values[0], dtype=float)
    return np.asarray(np.ravel(shap_values)[:n_features], dtype=float)


def build_recommendation_bundle(
    user_inputs,
    farm_size_ha,
    model,
    scaler,
    market_df,
    feature_names,
    threshold=0.30,
    allow_live=True,
    location_label="Field Location"
):
    """
    Computes and bundles complete payloads (suitability, market valuation, SHAP,
    soil treatment plan, economics/ROI, and PDF bytes) for all Top 3 candidates.
    """
    final_crop, final_price, final_badge, top_candidates = get_smart_recommendation(
        user_inputs, model, scaler, market_df, threshold=threshold, allow_live=allow_live
    )

    # Compute SHAP once for all candidate crops
    shap_values = None
    try:
        user_df = pd.DataFrame([user_inputs], columns=feature_names)
        user_scaled = scaler.transform(user_df)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(user_scaled)
    except Exception:
        shap_values = None

    soil_input_dict = dict(zip(feature_names, user_inputs))
    candidates_payload = []
    winning_idx = 0

    for idx, (crop, prob) in enumerate(top_candidates):
        c_price, c_badge, _ = get_crop_price(crop, fallback_csv=MARKET_CSV, allow_live=allow_live)
        t_plan = calculate_soil_amendments(soil_input_dict, crop, dataset_path=CROP_CSV)
        econ = calculate_farm_economics(
            crop_name=crop,
            market_price=c_price,
            farm_size_ha=farm_size_ha,
            treatment_plan=t_plan
        )

        shap_imp = None
        if shap_values is not None:
            try:
                c_idx = list(model.classes_).index(crop)
                shap_imp = _extract_shap_importance(
                    shap_values, c_idx, len(model.classes_), len(feature_names)
                )
            except Exception:
                shap_imp = None

        pdf_bytes = generate_farm_report_pdf(
            user_inputs=user_inputs,
            feature_names=feature_names,
            recommended_crop=crop,
            market_price=c_price,
            price_badge=c_badge,
            treatment_plan=t_plan,
            top_candidates=top_candidates,
            location=location_label,
            farm_economics=econ
        )

        if crop == final_crop:
            winning_idx = idx

        candidates_payload.append({
            'crop': crop,
            'prob': float(prob),
            'price': float(c_price),
            'badge': str(c_badge),
            'treatment_plan': t_plan,
            'farm_economics': econ,
            'shap_importance': shap_imp,
            'pdf_bytes': pdf_bytes,
            'is_top_recommended': (crop == final_crop)
        })

    return {
        'best_crop': final_crop,
        'winning_idx': winning_idx,
        'farm_size_ha': float(farm_size_ha),
        'user_inputs': list(user_inputs),
        'feature_names': list(feature_names),
        'candidates': candidates_payload
    }


def render_recommendation_results(state_key, feature_names):
    """
    Renders the interactive Top-3 Crop Comparison, XAI chart, Soil Treatment Plan,
    Economic & ROI Dashboard, and synchronized PDF download for the stored bundle.
    """
    bundle = st.session_state.get(state_key)
    if not bundle:
        return

    candidates = bundle['candidates']
    if not candidates:
        return

    crop_names = [c['crop'] for c in candidates]
    crop_labels = [
        f"{c['crop'].title()} ({c['prob'] * 100:.1f}%{' ★ Top Pick' if c['is_top_recommended'] else ''})"
        for c in candidates
    ]

    sel_idx_key = f"{state_key}_selected_idx"
    table_key = f"{state_key}_top3_table"
    radio_key = f"{state_key}_top3_radio"
    last_rows_key = f"{state_key}_last_rows"

    if sel_idx_key not in st.session_state:
        st.session_state[sel_idx_key] = bundle['winning_idx']

    # Synchronize table row click selection if present
    table_state = st.session_state.get(table_key)
    current_rows = []
    if isinstance(table_state, dict):
        current_rows = table_state.get("selection", {}).get("rows", [])
    elif hasattr(table_state, "selection"):
        current_rows = getattr(table_state.selection, "rows", [])

    prev_rows = st.session_state.get(last_rows_key, [])
    if current_rows and current_rows != prev_rows:
        clicked_idx = int(current_rows[0])
        if 0 <= clicked_idx < len(candidates):
            st.session_state[sel_idx_key] = clicked_idx
            st.session_state[radio_key] = crop_labels[clicked_idx]
        st.session_state[last_rows_key] = list(current_rows)

    def _on_radio_change():
        chosen = st.session_state.get(radio_key)
        if chosen in crop_labels:
            st.session_state[sel_idx_key] = crop_labels.index(chosen)

    selected_idx = max(0, min(len(candidates) - 1, int(st.session_state[sel_idx_key])))
    if radio_key not in st.session_state or st.session_state[radio_key] not in crop_labels:
        st.session_state[radio_key] = crop_labels[selected_idx]

    selected_cand = candidates[selected_idx]
    sel_crop = selected_cand['crop']
    sel_price = selected_cand['price']
    sel_badge = selected_cand['badge']
    treatment_plan = selected_cand['treatment_plan']
    econ_data = selected_cand['farm_economics']
    farm_size_ha = bundle['farm_size_ha']

    st.divider()
    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        st.subheader("✅ Final Recommendation")
        badge_bg = "#d4edda" if "Live" in sel_badge else "#fff3cd"
        badge_text = "#155724" if "Live" in sel_badge else "#856404"
        badge_border = "#c3e6cb" if "Live" in sel_badge else "#ffeeba"

        card_header = (
            "Primary Agronomic &amp; Economic Pick"
            if selected_cand['is_top_recommended']
            else f"Alternative Candidate #{selected_idx + 1} (Interactive View)"
        )
        card_subtext = (
            "This crop is biologically viable and economically optimized for your land."
            if selected_cand['is_top_recommended']
            else f"Comparing alternative candidate against Top Pick ({bundle['best_crop'].upper()})."
        )

        st.markdown(f"""
        <div class="result-card">
            <div style='font-size: 13px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; color: #2e7d32; margin-bottom: 4px;'>{card_header}</div>
            <h1 style='color: #1b5e20; margin: 4px 0 10px 0; font-size: 36px; font-weight: 800;'>{sel_crop.upper()}</h1>
            <div style='margin: 14px 0; display: flex; justify-content: center; align-items: center; gap: 10px; flex-wrap: wrap;'>
                <span style='font-size: 22px; font-weight: bold; color: #000000;'>Market Price: ₹{sel_price}/kg</span>
                <span style='display: inline-block; padding: 4px 12px; border-radius: 12px; background-color: {badge_bg}; color: {badge_text}; border: 1px solid {badge_border}; font-size: 13px; font-weight: bold;'>{sel_badge}</span>
            </div>
            <p style='color: #222222; font-size: 15px; margin-top: 6px;'>{card_subtext}</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("#### 🏆 Top-3 Crop Comparison (Click a Row to Inspect)")
        suit_list = []
        for c in candidates:
            suit_list.append({
                "Crop": str(c['crop'].title()),
                "Suitability (%)": float(round(c['prob'] * 100.0, 2)),
                "Price (₹/kg)": float(c['price']),
                "Net Profit (₹)": float(c['farm_economics']['net_profit']),
                "Source": str(c['badge'])
            })

        df_suit = pd.DataFrame(suit_list)
        st.dataframe(
            df_suit,
            on_select="rerun",
            selection_mode="single-row",
            key=table_key,
            use_container_width=True,
            hide_index=True
        )

        st.radio(
            "Select Candidate to Update Plan, ROI & PDF:",
            options=crop_labels,
            horizontal=True,
            key=radio_key,
            on_change=_on_radio_change
        )

    with res_col2:
        st.subheader("🔍 Why this Crop? (XAI)")
        shap_imp = selected_cand.get('shap_importance')
        if shap_imp is not None:
            fig, ax = plt.subplots()
            y_pos = np.arange(len(feature_names))
            bar_colors = ['#2e7d32' if val >= 0 else '#c62828' for val in shap_imp]
            ax.barh(y_pos, shap_imp, align='center', color=bar_colors)
            ax.axvline(0, color='#666666', linewidth=0.8, linestyle='--')
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_names)
            ax.invert_yaxis()
            ax.set_xlabel('SHAP Impact on Suitability')
            ax.set_title(f'Factors influencing {sel_crop.title()}')
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("XAI Visualization unavailable for this candidate.")

    # --- SOIL TREATMENT PLAN ---
    st.divider()
    st.subheader("🌱 Soil Treatment Plan")
    st.markdown(f"Customized nutrient adjustments and soil amendments for **{sel_crop.upper()}** based on your soil profile vs. ideal agronomic baseline:")

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    nutrients = treatment_plan['nutrients']
    ph_info = treatment_plan['ph']

    with col_m1:
        delta_n = nutrients['N']['delta']
        st.metric(
            label="Nitrogen (N)",
            value=f"{nutrients['N']['user']:.1f} kg/ha",
            delta=f"{delta_n:+.1f} kg/ha (Ideal: {nutrients['N']['ideal']:.1f})",
            delta_color="normal"
        )

    with col_m2:
        delta_p = nutrients['P']['delta']
        st.metric(
            label="Phosphorus (P)",
            value=f"{nutrients['P']['user']:.1f} kg/ha",
            delta=f"{delta_p:+.1f} kg/ha (Ideal: {nutrients['P']['ideal']:.1f})",
            delta_color="normal"
        )

    with col_m3:
        delta_k = nutrients['K']['delta']
        st.metric(
            label="Potassium (K)",
            value=f"{nutrients['K']['user']:.1f} kg/ha",
            delta=f"{delta_k:+.1f} kg/ha (Ideal: {nutrients['K']['ideal']:.1f})",
            delta_color="normal"
        )

    with col_m4:
        delta_ph = ph_info['delta']
        ph_delta_color = "off" if ph_info['status'] == "Optimal" else "normal"
        st.metric(
            label="Soil pH",
            value=f"{ph_info['user']:.2f}",
            delta=f"{delta_ph:+.2f} (Ideal: {ph_info['ideal']:.2f})",
            delta_color=ph_delta_color
        )

    st.write("#### 📋 Actionable Amendment Advice")
    for advice in treatment_plan['actionable_advice']:
        st.markdown(f"- {advice}")

    # --- 💰 ECONOMICS & ROI DASHBOARD ---
    st.divider()
    st.subheader("💰 Economics & ROI Dashboard")
    st.markdown(
        f"Projected financial returns, fertilizer amendment budget, and seed/cultivation costs for "
        f"**{sel_crop.upper()}** on **{farm_size_ha:.1f} hectare(s)**:"
    )

    col_e1, col_e2, col_e3, col_e4 = st.columns(4)

    with col_e1:
        st.metric(
            label="Projected Gross Revenue",
            value=f"₹{econ_data['gross_revenue']:,.2f}",
            delta=f"{econ_data['total_yield_kg']:,.0f} kg @ ₹{econ_data['market_price_per_kg']}/kg",
            delta_color="normal"
        )

    with col_e2:
        fert_delta = f"-₹{econ_data['fertilizer_cost']:,.0f} NPK correction" if econ_data['fertilizer_cost'] > 0 else "Balanced (₹0)"
        st.metric(
            label="Fertilizer Cost",
            value=f"₹{econ_data['fertilizer_cost']:,.2f}",
            delta=fert_delta,
            delta_color="inverse"
        )

    with col_e3:
        seed_basis = "12% fallback" if econ_data.get('seed_cost_is_fallback') else f"₹{econ_data['seed_cost_per_ha']:,.0f}/ha"
        st.metric(
            label="Seed & Input Cost",
            value=f"₹{econ_data['seed_input_cost']:,.2f}",
            delta=f"-₹{econ_data['seed_input_cost']:,.0f} ({seed_basis})",
            delta_color="inverse"
        )

    with col_e4:
        margin_delta = f"{econ_data['profit_margin_pct']:.1f}% margin (ROI: {econ_data['roi_pct']:.0f}%)"
        st.metric(
            label="Net Profit",
            value=f"₹{econ_data['net_profit']:,.2f}",
            delta=margin_delta,
            delta_color="normal" if econ_data['net_profit'] >= 0 else "inverse"
        )

    with st.expander("📊 View Detailed Cost & Production Breakdown", expanded=False):
        st.markdown(f"""
        - **Cultivated Land Area:** {econ_data['farm_size_ha']} ha
        - **Crop Benchmark Yield:** {econ_data['yield_per_ha_kg']:,.0f} kg/ha (Total Expected Production: **{econ_data['total_yield_kg']:,.0f} kg**)
        - **Market Rate:** ₹{econ_data['market_price_per_kg']}/kg ({sel_badge})
        - **Gross Expected Revenue:** ₹{econ_data['gross_revenue']:,.2f}
        - **Fertilizer Expenditure:** ₹{econ_data['fertilizer_cost']:,.2f}
        - **Seed & Cultivation Input Cost:** ₹{econ_data['seed_input_cost']:,.2f} (₹{econ_data['seed_cost_per_ha']:,.2f}/ha)
        - **Total Input Expenditure:** ₹{econ_data['total_input_cost']:,.2f}
        - **Estimated Net Profit:** ₹{econ_data['net_profit']:,.2f} (**{econ_data['profit_margin_pct']}% Margin**)
        """)

        fert_list = []
        for fert_name, f_info in econ_data['fertilizer_breakdown'].items():
            fert_list.append({
                "Fertilizer": str(fert_name),
                "Target Nutrient": str(f_info['nutrient']),
                "Deficit (kg/ha)": float(f_info['deficit_per_ha']),
                "Total Required (kg)": float(f_info['total_qty_kg']),
                "Govt Retail Rate (₹/kg)": float(f_info['rate_per_kg']),
                "Cost (₹)": float(f_info['cost'])
            })
        df_econ = pd.DataFrame(fert_list)
        st.dataframe(df_econ, use_container_width=True, hide_index=True)

    # --- PDF REPORT EXPORT ---
    st.divider()
    _, col_dl2, _ = st.columns([1, 2, 1])
    with col_dl2:
        st.download_button(
            label=f"📄 Download Farm Report ({sel_crop.title()})",
            data=selected_cand['pdf_bytes'],
            file_name=f"AgriSmart_Farm_Report_{sel_crop.lower()}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key=f"{state_key}_download_pdf_{sel_crop.lower()}"
        )


# ==========================================
# 3. USER INTERFACE
# ==========================================
def main():
    st.title("🌾 AgriSmart: Crop Decision System")
    st.markdown("### *Maximizing Farmer Profit through Soil Science and Market Analysis*")
    st.divider()

    # Load Assets
    model, scaler, feature_names = load_and_train()
    try:
        market_df = pd.read_csv(MARKET_CSV)
    except Exception:
        st.error("market_prices.csv missing!")
        return

    if model is None:
        return

    # --- SIDEBAR: ABOUT THE SYSTEM ---
    with st.sidebar:
        st.header("🌾 AgriSmart System")
        st.markdown(
            """
            **AgriSmart** is an intelligent crop decision support system designed to maximize farmer revenue by combining machine learning, soil science, and live commodity economics.
            
            ---
            #### 💡 How It Works
            1. **42-Crop Soil & Climate Modeling**: Evaluates farm NPK and meteorological metrics against **42 Indian crop profiles** using an ensemble Random Forest model (~99.1% accuracy).
            2. **Live Market Optimization**: Cross-references biologically viable crops against live APMC mandi spot prices.
            3. **Explainable AI (SHAP)**: Explains the key limiting or boosting factors behind any of the Top-3 crop candidates.
            4. **Soil Treatment Plan**: Delivers exact NPK shortfall/surplus guidance and agricultural lime/sulfur pH recommendations.
            5. **Seed-Inclusive ROI Engine**: Calculates gross revenue, fertilizer + seed/input expenses, and net profit margins.
            6. **PDF Farm Report**: Exports a printable farm advisory document.
            
            ---
            *AgriSmart v3.0 • 42-Crop Production*
            """
        )

    # --- TABS LAYOUT ---
    tab1, tab2, tab3 = st.tabs(['🌾 Crop Recommender', '📊 Developer Analytics', '🧪 Testing'])

    with tab1:
        df_defaults = pd.read_csv(CROP_CSV)

        # --- SESSION STATE INITIALIZATION FOR INPUTS & LOCATION ---
        if 'auto_location' not in st.session_state:
            st.session_state['auto_location'] = detect_ip_location()

        if 'input_n' not in st.session_state:
            st.session_state['input_n'] = float(round(df_defaults['N'].mean(), 1))
        if 'input_p' not in st.session_state:
            st.session_state['input_p'] = float(round(df_defaults['P'].mean(), 1))
        if 'input_k' not in st.session_state:
            st.session_state['input_k'] = float(round(df_defaults['K'].mean(), 1))
        if 'input_ph' not in st.session_state:
            st.session_state['input_ph'] = float(round(df_defaults['ph'].mean(), 2))

        if 'input_temperature' not in st.session_state:
            st.session_state['input_temperature'] = float(round(df_defaults['temperature'].mean(), 1))
        if 'input_humidity' not in st.session_state:
            st.session_state['input_humidity'] = float(round(df_defaults['humidity'].mean(), 1))
        if 'input_rainfall' not in st.session_state:
            st.session_state['input_rainfall'] = float(round(df_defaults['rainfall'].mean(), 1))

        if 'input_farm_size' not in st.session_state:
            st.session_state['input_farm_size'] = 1.0

        if 'weather_status_msg' not in st.session_state:
            st.session_state['weather_status_msg'] = None

        if 'location_mode' not in st.session_state:
            st.session_state['location_mode'] = "Auto-Locate (Locate Me)"

        def handle_autofill_weather(mode="auto"):
            lat, lon, loc_name = None, None, None

            if mode == "manual":
                override_val = st.session_state.get('manual_city_override', '').strip()
                if not override_val:
                    st.session_state['weather_status_msg'] = {
                        'type': 'warning',
                        'text': "Please enter a district or city name in the Manual Override box."
                    }
                    return
                geo = geocode_district(override_val)
                if geo.get('status') == 'success':
                    lat = geo['lat']
                    lon = geo['lon']
                    loc_name = geo['display']
                else:
                    st.session_state['weather_status_msg'] = {
                        'type': 'error',
                        'text': geo.get('message', f"Could not find coordinates for '{override_val}'.")
                    }
                    return
            else:
                ip_loc = detect_ip_location()
                st.session_state['auto_location'] = ip_loc
                if ip_loc.get('status') == 'success':
                    lat = ip_loc['lat']
                    lon = ip_loc['lon']
                    loc_name = ip_loc['display']
                else:
                    st.session_state['weather_status_msg'] = {
                        'type': 'warning',
                        'text': "Could not auto-detect IP location. Switch to 'Manual Override' to enter a city."
                    }
                    return

            weather = fetch_live_weather(lat, lon)
            if weather.get('status') == 'success':
                temp = max(FEATURE_CONSTRAINTS['temperature']['min_value'],
                           min(FEATURE_CONSTRAINTS['temperature']['max_value'], float(weather['temperature'])))
                hum = max(FEATURE_CONSTRAINTS['humidity']['min_value'],
                          min(FEATURE_CONSTRAINTS['humidity']['max_value'], float(weather['humidity'])))
                rain = max(FEATURE_CONSTRAINTS['rainfall']['min_value'],
                           min(FEATURE_CONSTRAINTS['rainfall']['max_value'], float(weather['rainfall'])))

                st.session_state['input_temperature'] = float(temp)
                st.session_state['input_humidity'] = float(hum)
                st.session_state['input_rainfall'] = float(rain)

                st.session_state['weather_status_msg'] = {
                    'type': 'success',
                    'text': f"Live Open-Meteo weather for **{loc_name}**: **{temp}°C** | **{hum}%** | **{rain} mm**"
                }
            else:
                st.session_state['weather_status_msg'] = {
                    'type': 'error',
                    'text': f"Failed to retrieve weather from Open-Meteo: {weather.get('message', 'Network or API error')}"
                }

        # --- MAIN PAGE INPUT GRID ---
        st.markdown("#### 📋 Field Soil & Location Conditions")
        st.caption("Enter your laboratory soil test values and select a location method to fetch or adjust growing season climate parameters:")

        col_soil, col_env = st.columns([1, 1], gap="medium")

        with col_soil:
            with st.container(border=True, height=540):
                st.markdown("##### 🧪 Soil Chemistry & Macronutrients")
                st.caption("Topsoil nutrient concentrations (kg/ha), pH scale & cultivated area")

                c_n, c_p = st.columns(2)
                with c_n:
                    cfg_n = FEATURE_CONSTRAINTS['N']
                    val_n = st.number_input(
                        cfg_n['label'],
                        min_value=cfg_n['min_value'],
                        max_value=cfg_n['max_value'],
                        step=cfg_n['step'],
                        help=cfg_n['help'],
                        key='input_n'
                    )
                with c_p:
                    cfg_p = FEATURE_CONSTRAINTS['P']
                    val_p = st.number_input(
                        cfg_p['label'],
                        min_value=cfg_p['min_value'],
                        max_value=cfg_p['max_value'],
                        step=cfg_p['step'],
                        help=cfg_p['help'],
                        key='input_p'
                    )

                c_k, c_ph = st.columns(2)
                with c_k:
                    cfg_k = FEATURE_CONSTRAINTS['K']
                    val_k = st.number_input(
                        cfg_k['label'],
                        min_value=cfg_k['min_value'],
                        max_value=cfg_k['max_value'],
                        step=cfg_k['step'],
                        help=cfg_k['help'],
                        key='input_k'
                    )
                with c_ph:
                    cfg_ph = FEATURE_CONSTRAINTS['ph']
                    val_ph = st.number_input(
                        cfg_ph['label'],
                        min_value=cfg_ph['min_value'],
                        max_value=cfg_ph['max_value'],
                        step=cfg_ph['step'],
                        help=cfg_ph['help'],
                        key='input_ph'
                    )

                st.divider()
                st.markdown("###### 🚜 Farm Scale")
                val_farm_size = st.number_input(
                    "Farm Size (in hectares)",
                    min_value=0.1,
                    max_value=500.0,
                    step=0.5,
                    help="Total cultivable farm acreage in hectares (1 hectare ≈ 2.47 acres)",
                    key='input_farm_size'
                )

        with col_env:
            with st.container(border=True, height=540):
                st.markdown("##### 📍 Location Information")
                st.caption("Select auto-location or manual city override to populate live weather")

                loc_mode = st.radio(
                    "Location Selection Mode",
                    options=["Auto-Locate (Locate Me)", "Manual Override"],
                    horizontal=True,
                    key="location_mode",
                    label_visibility="collapsed"
                )

                if loc_mode == "Auto-Locate (Locate Me)":
                    auto_l = st.session_state.get('auto_location', {})
                    if auto_l.get('status') == 'success':
                        st.caption(f"🌐 Detected IP Location: **{auto_l['display']}** ({auto_l['lat']:.2f}°, {auto_l['lon']:.2f}°)")
                    else:
                        st.caption("🌐 Click below to auto-detect IP location and fetch live weather.")

                    st.button(
                        "📍 Locate Me & Auto-Fill Weather",
                        on_click=handle_autofill_weather,
                        args=("auto",),
                        use_container_width=True,
                        key="btn_auto_locate",
                        help="Automatically detects your IP location and fetches real-time temperature, humidity, and rainfall from Open-Meteo."
                    )
                else:
                    st.text_input(
                        "District / City (Manual Override)",
                        placeholder="e.g., Pune, Maharashtra or Kota, Rajasthan",
                        key="manual_city_override",
                        help="Enter any district or city name to geocode via Nominatim and fetch Open-Meteo weather."
                    )
                    st.button(
                        "🌍 Fetch Weather for City",
                        on_click=handle_autofill_weather,
                        args=("manual",),
                        use_container_width=True,
                        key="btn_manual_locate",
                        help="Geocodes your entered district/city and fills current temperature, humidity, and rainfall."
                    )

                if st.session_state.get('weather_status_msg'):
                    status = st.session_state['weather_status_msg']
                    if status['type'] == 'success':
                        st.success(status['text'], icon="🌦️")
                    elif status['type'] == 'error':
                        st.error(status['text'], icon="⚠️")
                    elif status['type'] == 'warning':
                        st.warning(status['text'], icon="ℹ️")

                st.divider()

                # Climate Inputs
                c_temp, c_hum = st.columns(2)
                with c_temp:
                    cfg_temp = FEATURE_CONSTRAINTS['temperature']
                    val_temp = st.number_input(
                        cfg_temp['label'],
                        min_value=cfg_temp['min_value'],
                        max_value=cfg_temp['max_value'],
                        step=cfg_temp['step'],
                        help=cfg_temp['help'],
                        key='input_temperature'
                    )
                with c_hum:
                    cfg_hum = FEATURE_CONSTRAINTS['humidity']
                    val_hum = st.number_input(
                        cfg_hum['label'],
                        min_value=cfg_hum['min_value'],
                        max_value=cfg_hum['max_value'],
                        step=cfg_hum['step'],
                        help=cfg_hum['help'],
                        key='input_humidity'
                    )

                c_rain, _ = st.columns(2)
                with c_rain:
                    cfg_rain = FEATURE_CONSTRAINTS['rainfall']
                    val_rain = st.number_input(
                        cfg_rain['label'],
                        min_value=cfg_rain['min_value'],
                        max_value=cfg_rain['max_value'],
                        step=cfg_rain['step'],
                        help=cfg_rain['help'],
                        key='input_rainfall'
                    )

        user_inputs = [val_n, val_p, val_k, val_temp, val_hum, val_ph, val_rain]

        st.write("")
        _, col_center, _ = st.columns([1, 2, 1])
        with col_center:
            run_main = st.button(
                "🎯 Recommend Crop",
                type="primary",
                use_container_width=True,
                key="btn_recommend_main"
            )

        if run_main:
            auto_l = st.session_state.get('auto_location', {})
            loc_str = (
                st.session_state.get('manual_city_override', '').strip()
                if st.session_state.get('location_mode') == "Manual Override"
                else auto_l.get('display', 'Field Location')
            ) or "Field Location"

            bundle = build_recommendation_bundle(
                user_inputs=user_inputs,
                farm_size_ha=val_farm_size,
                model=model,
                scaler=scaler,
                market_df=market_df,
                feature_names=feature_names,
                threshold=0.30,
                allow_live=True,
                location_label=loc_str
            )
            st.session_state['main_results'] = bundle
            st.session_state['main_results_selected_idx'] = bundle['winning_idx']
            st.session_state.pop('main_results_top3_radio', None)
            st.session_state.pop('main_results_last_rows', None)

        render_recommendation_results('main_results', feature_names)

    with tab2:
        st.subheader("📊 Machine Learning Model Analytics")
        st.caption("Empirical statistical benchmark evaluating algorithms trained in ml_engine.py across 42 crop classes (4,200 agronomic samples)")

        try:
            perf_df = pd.read_csv(PERF_CSV, index_col=0)
            perf_df.index.name = "Model"

            rf_acc = float(perf_df.loc['Random Forest', 'Accuracy']) if 'Random Forest' in perf_df.index else 0.9905
            dt_acc = float(perf_df.loc['Decision Tree', 'Accuracy']) if 'Decision Tree' in perf_df.index else 0.9690
            rf_prec = float(perf_df.loc['Random Forest', 'Precision']) if 'Random Forest' in perf_df.index else 0.9911
            rf_f1 = float(perf_df.loc['Random Forest', 'F1-Score']) if 'Random Forest' in perf_df.index else 0.9905

            # KPI Cards
            kpi1, kpi2, kpi3 = st.columns(3)
            with kpi1:
                st.metric("Top Model", "Random Forest", "42-Crop Production Ready")
            with kpi2:
                st.metric("Peak Accuracy", f"{rf_acc * 100:.2f}%", f"+{(rf_acc - dt_acc) * 100:.2f}% vs Tree")
            with kpi3:
                st.metric("Weighted F1-Score", f"{rf_f1:.4f}", "Optimal Generalization")

            st.write("#### 📋 Model Performance Data")
            formatted_df = perf_df.copy()
            for col in formatted_df.columns:
                formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.4f} ({x*100:.2f}%)")
            st.dataframe(formatted_df, use_container_width=True)

            st.write("#### 📈 Multi-Metric Algorithm Comparison")
            metrics = perf_df.columns.tolist()
            models = perf_df.index.tolist()

            fig, ax = plt.subplots(figsize=(9, 4.5))
            fig.patch.set_facecolor('#ffffff')
            ax.set_facecolor('#ffffff')

            x = np.arange(len(metrics))
            width = 0.22
            palette = ['#1b5e20', '#2e7d32', '#81c784']

            for i, mod_name in enumerate(models):
                vals = perf_df.loc[mod_name].values.astype(float)
                rects = ax.bar(
                    x + (i - 1) * width,
                    vals,
                    width,
                    label=mod_name,
                    color=palette[i % len(palette)],
                    edgecolor='#ffffff',
                    linewidth=1.2
                )

                for rect in rects:
                    h = rect.get_height()
                    ax.annotate(
                        f'{h*100:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords='offset points',
                        ha='center',
                        va='bottom',
                        fontsize=7.5,
                        fontweight='bold',
                        color='#1b2e1e'
                    )

            ax.set_xticks(x)
            ax.set_xticklabels(metrics, fontweight='bold', fontsize=10, color='#1b2e1e')
            ax.set_ylim(0.90, 1.025)
            ax.set_ylabel('Evaluation Score (0.0 to 1.0)', fontweight='bold', color='#1b2e1e')
            ax.set_title('42-Crop Model Performance Metrics (Accuracy, Precision, Recall, F1)', fontsize=12, fontweight='bold', color='#1b5e20', pad=12)
            ax.legend(loc='lower left', framealpha=0.95, edgecolor='#c8e6c9')
            ax.grid(axis='y', linestyle='--', alpha=0.35, color='#a5d6a7')

            for spine in ['top', 'right', 'left', 'bottom']:
                ax.spines[spine].set_color('#c8e6c9')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.info(
                f"💡 **Key Finding:** Random Forest achieves the highest generalization accuracy (**{rf_acc * 100:.2f}%**) "
                f"and precision (**{rf_prec * 100:.2f}%**) across all **42 crop classes** with minimal variance, "
                "confirming it as the optimal production model for biological suitability scoring."
            )

            st.divider()
            col_cit, col_enh = st.columns(2, gap="medium")

            with col_cit:
                with st.container(border=True):
                    st.markdown("#### 📚 Data Sources & Citations")
                    st.markdown("""
                    - **Base Dataset:** Kaggle Crop Recommendation Dataset *(extended from 22 to **42 Indian crops**, 4,200 total rows calibrated against ICAR agronomic baselines)*.
                    - **Live Weather:** **Open-Meteo API** (`api.open-meteo.com`) — real-time `temperature_2m`, `relative_humidity_2m`, and `precipitation`.
                    - **Geolocation:** **IP-API** (`ip-api.com`) for zero-key IP localization & **OpenStreetMap Nominatim** for district/city geocoding.
                    - **Market Prices:** **Commodity Online** (`commodityonline.com`) APMC Mandi Spot Prices with curated historical CSV fallback (`market_prices.csv`).
                    """)

            with col_enh:
                with st.container(border=True):
                    st.markdown("#### 🚀 Key Enhancements Over Base Dataset")
                    st.markdown("""
                    1. **42-Crop Expansion (+20 Crops):** Added wheat, sugarcane, groundnut, soybean, tomato, onion, potato, ragi, bajra, jowar, mustard, barley, turmeric, ginger, garlic, chilli, cabbage, cauliflower, tea, and rubber.
                    2. **Two-Stage Bio-Economic Filtering:** Combines a 30% biological viability threshold with live market spot-price maximization.
                    3. **Interactive SHAP Explainability:** Inspect feature-level positive/negative drivers across all Top-3 crop candidates.
                    4. **Seed-Inclusive ROI Modeling:** Deducts both NPK fertilizer correction expenses and per-hectare seed/cultivation costs from gross harvest revenue.
                    5. **Automated PDF Farm Advisory:** Generates synchronized, printable advisory reports via ReportLab.
                    """)

        except FileNotFoundError:
            st.error("`model_performance.csv` not found! Please run `python ml_engine.py` to generate the evaluation dataset.")
        except Exception as e:
            st.error(f"Error loading model analytics: {e}")

    with tab3:
        st.subheader("🧪 Offline Regional Presets & Demo Mode")
        st.caption("Execute the complete two-stage recommendation, interactive Top-3 comparison, ROI dashboard, and PDF export completely offline using regional agronomic presets.")

        preset_names = list(OFFLINE_REGIONAL_PRESETS.keys())
        selected_preset_name = st.radio(
            "Select Regional Demo Profile",
            options=preset_names,
            horizontal=True,
            key="testing_preset_selector"
        )

        preset = OFFLINE_REGIONAL_PRESETS[selected_preset_name]

        with st.container(border=True):
            st.markdown(f"##### 📍 Preset Profile: {selected_preset_name}")
            st.caption(preset['description'])

            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            p_col1.metric("Nitrogen (N)", f"{preset['N']} kg/ha")
            p_col2.metric("Phosphorus (P)", f"{preset['P']} kg/ha")
            p_col3.metric("Potassium (K)", f"{preset['K']} kg/ha")
            p_col4.metric("Soil pH", f"{preset['ph']:.1f}")

            p_col5, p_col6, p_col7, p_col8 = st.columns(4)
            p_col5.metric("Temperature", f"{preset['temperature']} °C")
            p_col6.metric("Humidity", f"{preset['humidity']} %")
            p_col7.metric("Rainfall", f"{preset['rainfall']} mm")
            p_col8.metric("Farm Size", f"{preset['farm_size_ha']} ha")

        st.write("")
        _, col_test_cta, _ = st.columns([1, 2, 1])
        with col_test_cta:
            run_preset = st.button(
                "🚀 Run Preset Recommendation",
                type="primary",
                use_container_width=True,
                key="btn_run_preset_offline"
            )

        if run_preset:
            preset_inputs = [
                preset['N'],
                preset['P'],
                preset['K'],
                preset['temperature'],
                preset['humidity'],
                preset['ph'],
                preset['rainfall']
            ]
            testing_bundle = build_recommendation_bundle(
                user_inputs=preset_inputs,
                farm_size_ha=preset['farm_size_ha'],
                model=model,
                scaler=scaler,
                market_df=market_df,
                feature_names=feature_names,
                threshold=0.30,
                allow_live=False,
                location_label=selected_preset_name
            )
            st.session_state['testing_results'] = testing_bundle
            st.session_state['testing_results_selected_idx'] = testing_bundle['winning_idx']
            st.session_state.pop('testing_results_top3_radio', None)
            st.session_state.pop('testing_results_last_rows', None)

        render_recommendation_results('testing_results', feature_names)


if __name__ == "__main__":
    main()
