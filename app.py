"""
Natural Dye Advisor — AI-Powered Textile Dyeing Decision Support Web App
Course: Artificial Intelligence (AI234) | Department of Textile Engineering, MUET Jamshoro
Student: Muqadas Zubair (Roll No: 25TE045)
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dye_engine import (
    QA_KNOWLEDGE_BASE,
    SOURCE_METADATA,
    adjust_shade_for_conditions,
    answer_textile_query,
    build_recipe_steps,
    calculate_batch_recipe,
    find_closest_natural_dyes,
    load_dye_dataset,
    lookup_or_predict_recipe,
    rgb_to_hex,
    train_advisor_models,
)

st.set_page_config(
    page_title="Natural Dye Advisor | 25TE045",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-mode refined CSS for woven fabric swatches, elevated cards, inputs, and buttons
st.markdown(
    """
    <style>
    /* Global spacing & dark surface polish */
    .block-container {
        padding-top: 4.25rem;
        padding-bottom: 2.25rem;
    }
    /* Top Header Bar */
    .top-header {
        display: grid;
        grid-template-columns: 1fr auto 1fr;
        align-items: center;
        gap: 16px;
        background: linear-gradient(135deg, #111A22 0%, #16232D 100%);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 14px;
        padding: 14px 20px;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.30);
    }
    .header-left-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -0.01em;
        line-height: 1.15;
    }
    .header-left-sub {
        font-size: 0.80rem;
        color: #94A3B8;
        margin-top: 2px;
    }
    .header-center-badge {
        background: rgba(16, 185, 129, 0.14);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 7px 16px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-align: center;
        white-space: nowrap;
    }
    .header-right-meta {
        text-align: right;
        font-size: 0.80rem;
        color: #94A3B8;
        line-height: 1.35;
    }
    @media (max-width: 980px) {
        .top-header {
            grid-template-columns: 1fr;
            text-align: center;
        }
        .header-right-meta {
            text-align: center;
        }
    }
    /* Sidebar refinement */
    [data-testid="stSidebar"] {
        background-color: #0F171E;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    /* Rounded inputs, dropdowns, and buttons */
    .stSelectbox > div > div,
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {
        border-radius: 10px !important;
        border-color: rgba(255, 255, 255, 0.14) !important;
        background-color: #16202A !important;
    }
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.18s ease-in-out;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.22);
    }
    /* Hero header badge */
    .hero-meta {
        display: inline-block;
        background: rgba(16, 185, 129, 0.12);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.30);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    /* Woven fabric swatch preview */
    .swatch-box {
        border-radius: 14px;
        height: 175px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
        background-image:
            repeating-linear-gradient(45deg, rgba(255,255,255,0.06) 0px, rgba(255,255,255,0.06) 2px, transparent 2px, transparent 6px),
            repeating-linear-gradient(-45deg, rgba(0,0,0,0.08) 0px, rgba(0,0,0,0.08) 2px, transparent 2px, transparent 6px);
        display: flex;
        align-items: flex-end;
        padding: 14px;
        margin-bottom: 14px;
    }
    .swatch-caption {
        background: rgba(11, 17, 22, 0.86);
        backdrop-filter: blur(6px);
        color: #F8FAFC;
        border: 1px solid rgba(255, 255, 255, 0.14);
        padding: 6px 12px;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    /* Step-by-step recipe cards */
    .step-card {
        background-color: #131C24;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 4px solid #10B981;
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 10px;
        color: #E2E8F0;
        line-height: 1.5;
    }
    .step-title {
        color: #6EE7B7;
        font-weight: 700;
        font-size: 0.96rem;
        margin-bottom: 4px;
        display: block;
    }
    /* Chemistry info box */
    .chem-card {
        background-color: #131C24;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 14px 16px;
        margin-top: 10px;
        color: #CBD5E1;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    .chem-card b {
        color: #F8FAFC;
    }
    /* Reverse shade match card */
    .match-swatch {
        padding: 16px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.16);
        margin-bottom: 10px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_data_and_models():
    df = load_dye_dataset()
    models = train_advisor_models(df)
    return df, models


def _contrast_text_color(rgb: tuple[int, int, int]) -> str:
    luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return "#0F172A" if luminance > 140 else "#F8FAFC"


def _render_swatch(hex_code: str, shade_name: str, rgb: tuple[int, int, int]) -> None:
    st.markdown(
        f"""
        <div class="swatch-box" style="background-color: {hex_code};">
            <div class="swatch-caption">{shade_name} &nbsp;|&nbsp; {hex_code} &nbsp;|&nbsp; RGB{rgb}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.dialog("Step-by-Step Dyeing Recipe", width="large", icon=":material/list_alt:")
def show_recipe_dialog(
    dye_source: str,
    variant: str,
    fiber_type: str,
    mordant: str,
    shade_name: str,
    adj_hex: str,
    batch: dict[str, float],
    fabric_weight_g: float,
    liquor_ratio: int,
    bath_temp_c: int,
    bath_time_min: int,
    bath_ph: float,
    steps: list[dict[str, str]],
    recipe_txt: str,
) -> None:
    st.caption(
        f"**{dye_source}** ({variant}) on **{fiber_type}** | Mordant: **{mordant}** | "
        f"Expected Shade: **{shade_name}** (`{adj_hex}`)"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fabric", f"{fabric_weight_g:.0f} g")
    c2.metric("Dye Needed", f"{batch['dye_weight_g']:.1f} g", f"{batch['effective_dye_owf']:.1f}% OWF")
    c3.metric("Mordant", f"{batch['mordant_weight_g']:.1f} g")
    c4.metric("Water (1:{})".format(liquor_ratio), f"{batch['water_volume_l']:.2f} L", f"{bath_temp_c}°C | pH {bath_ph}")

    st.divider()
    for s in steps:
        st.markdown(
            f"""
            <div class="step-card">
                <span class="step-title">{s['stage']}</span>
                {s['detail']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.download_button(
        label="Download Recipe Card (.txt)",
        data=recipe_txt,
        file_name=f"recipe_{dye_source.lower().replace(' ', '_')}_{fiber_type.lower()}.txt",
        mime="text/plain",
        icon=":material/download:",
        type="primary",
        width="stretch",
    )


@st.dialog("Textile Dyeing AI Answer", width="large", icon=":material/forum:")
def show_qa_dialog(query_text: str) -> None:
    st.markdown(f"**Question:** {query_text}")
    st.divider()
    answers = answer_textile_query(query_text)
    if not answers:
        st.info(
            "No close match found. Try asking about turmeric pH, fastness, mordants, henna, onion peel, or polyester.",
            icon=":material/info:",
        )
    else:
        for idx, ans in enumerate(answers):
            with st.container(border=True):
                st.markdown(f"**:material/lightbulb: {ans['category']}** &nbsp;·&nbsp; Match `{ans['similarity']*100:.0f}%`")
                st.caption(f"Matched topic: {ans['question']}")
                st.write(ans["answer"])


def main() -> None:
    df, models = get_data_and_models()

    # Header
    st.markdown(
        """
        <div class="top-header">
            <div>
                <div class="header-left-title">Natural Dye Advisor</div>
                <div class="header-left-sub">Sustainable Textile Dyeing Decision Support</div>
            </div>
            <div class="header-center-badge">
                AI234 CAPSTONE PROJECT &nbsp;|&nbsp; ROLL NO: 25TE045 — MUQADAS ZUBAIR
            </div>
            <div class="header-right-meta">
                MUET Jamshoro<br/>Dept. of Textile Engineering
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Controls
    with st.sidebar:
        st.header(":material/tune: Dyeing Controls")

        with st.container(border=True):
            dye_source = st.pills(
                "Natural Dye Source",
                options=["Turmeric", "Tea Waste", "Henna", "Onion Peel"],
                default="Turmeric",
                selection_mode="single",
            )
            if not dye_source:
                dye_source = "Turmeric"

            variants = sorted(df.loc[df["dye_source"] == dye_source, "variant"].unique().tolist())
            variant = st.selectbox("Source Variant / Cultivar", options=variants, index=0)

            fiber_type = st.selectbox(
                "Target Textile Fiber",
                options=["Cotton", "Silk", "Wool", "Linen", "Polyester"],
                index=0,
            )

            mordant = st.selectbox(
                "Mordant System",
                options=[
                    "Alum (Potash Alum)",
                    "None (Direct)",
                    "Ferrous Sulfate (Iron)",
                    "Tannin + Alum",
                ],
                index=0,
            )

        with st.container(border=True):
            st.subheader(":material/science: Batch Parameters")
            fabric_weight_g = st.number_input(
                "Fabric Weight (g)",
                min_value=10.0,
                max_value=50000.0,
                value=500.0,
                step=50.0,
            )
            shade_depth = st.segmented_control(
                "Target Shade Depth",
                options=["Light (Pastel)", "Medium (Standard)", "Dark (Deep)"],
                default="Medium (Standard)",
            )
            if not shade_depth:
                shade_depth = "Medium (Standard)"

            liquor_ratio = st.slider("Liquor Ratio (1 : M)", min_value=10, max_value=40, value=20, step=5)

            default_row = df[df["dye_source"] == dye_source].iloc[0]
            bath_temp_c = st.slider(
                "Dye Bath Temp (°C)",
                min_value=45,
                max_value=95,
                value=int(default_row["bath_temp_c"]),
                step=5,
            )
            bath_ph = st.slider(
                "Dye Bath pH",
                min_value=4.0,
                max_value=9.5,
                value=float(default_row["optimal_ph"]),
                step=0.5,
            )
            bath_time_min = st.slider(
                "Dyeing Time (min)",
                min_value=30,
                max_value=90,
                value=int(default_row["bath_time_min"]),
                step=15,
            )

    # Core Prediction & Batch Calculation
    result = lookup_or_predict_recipe(
        df=df,
        models=models,
        dye_source=dye_source,
        variant=variant,
        fiber_type=fiber_type,
        mordant=mordant,
        bath_temp_c=float(bath_temp_c),
        bath_ph=float(bath_ph),
    )

    ref_row = result["ref_row"]
    base_rgb = (int(ref_row["rgb_r"]), int(ref_row["rgb_g"]), int(ref_row["rgb_b"]))
    adj_rgb, shade_name, ph_note = adjust_shade_for_conditions(
        base_rgb=base_rgb,
        base_shade_name=str(ref_row["expected_shade"]),
        dye_source=dye_source,
        shade_depth=shade_depth,
        bath_ph=float(bath_ph),
    )
    adj_hex = rgb_to_hex(adj_rgb)

    batch = calculate_batch_recipe(
        fabric_weight_g=float(fabric_weight_g),
        dye_owf_pct=float(result["recommended_owf_pct"]),
        mordant_owf_pct=float(result["mordant_owf_pct"]),
        liquor_ratio=int(liquor_ratio),
        shade_depth=shade_depth,
    )

    steps = build_recipe_steps(
        dye_source=dye_source,
        variant=variant,
        fiber_type=fiber_type,
        mordant=mordant,
        batch=batch,
        fabric_weight_g=float(fabric_weight_g),
        liquor_ratio=int(liquor_ratio),
        temp_c=float(bath_temp_c),
        time_min=int(bath_time_min),
        bath_ph=float(bath_ph),
    )

    meta = SOURCE_METADATA[dye_source]

    tab1, tab2, tab3 = st.tabs(
        [
            ":material/palette: Dye Advisor & Recipe",
            ":material/auto_awesome: AI Shade Matcher & ML Insights",
            ":material/forum: Dyeing Q&A Assistant",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: NATURAL DYE ADVISOR & RECIPE
    # ------------------------------------------------------------------
    with tab1:
        col_left, col_right = st.columns([1.15, 1.0], gap="large")

        with col_left:
            st.subheader(":material/texture: Expected Shade Preview")
            _render_swatch(adj_hex, shade_name, adj_rgb)

            if ph_note:
                st.warning(ph_note, icon=":material/warning:")

            st.subheader(":material/biotech: Fiber Suitability & Chemistry")
            suit_label = result["ml_suitability"]
            score = result["pred_suitability_score"]
            if suit_label == "Highly Recommended":
                st.success(
                    f"**{suit_label}** for **{fiber_type}** (ML Suitability Score: **{score:.0f}/100**)",
                    icon=":material/check_circle:",
                )
            elif suit_label == "Suitable (Mordant Needed)":
                st.info(
                    f"**{suit_label}** for **{fiber_type}** (ML Suitability Score: **{score:.0f}/100**)",
                    icon=":material/info:",
                )
            else:
                st.error(
                    f"**{suit_label}** for **{fiber_type}** (ML Suitability Score: **{score:.0f}/100**) — "
                    "Hydrophobic synthetic fibers lack polar binding sites for natural dyes.",
                    icon=":material/error:",
                )

            st.markdown(
                f"""
                <div class="chem-card">
                    <b>Botanical Source:</b> <i>{meta['botanical_name']}</i> ({variant})<br/>
                    <b>Active Chromophore:</b> {meta['chromophore']}<br/>
                    <b>Dye–Fiber Mechanism:</b> {meta['bonding_note']}<br/>
                    <b>Local Sourcing (Pakistan):</b> {meta['pakistan_context']}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_right:
            recipe_txt = "\n".join(
                [
                    "NATURAL DYE ADVISOR - LAB RECIPE CARD (25TE045)",
                    f"Source: {dye_source} ({variant}) | Fiber: {fiber_type} | Mordant: {mordant}",
                    f"Expected Shade: {shade_name} ({adj_hex}) | Suitability: {suit_label} ({score:.0f}/100)",
                    f"Batch: {fabric_weight_g:.0f} g fabric | Dye: {batch['dye_weight_g']:.1f} g | "
                    f"Mordant: {batch['mordant_weight_g']:.1f} g | Liquor: {batch['water_volume_l']:.2f} L (1:{liquor_ratio})",
                    f"Bath Conditions: {bath_temp_c} C, {bath_time_min} min, pH {bath_ph}",
                    "-" * 60,
                ]
                + [f"{s['stage']}\n  {s['detail']}" for s in steps]
            )

            res_hdr_col, res_btn_col = st.columns([1.3, 1.0], vertical_alignment="center")
            with res_hdr_col:
                st.subheader(":material/calculate: Batch Recipe Result")
            with res_btn_col:
                if st.button(
                    "Step-by-Step Recipe",
                    key="open_recipe_btn",
                    icon=":material/list_alt:",
                    type="primary",
                    width="stretch",
                ):
                    show_recipe_dialog(
                        dye_source=dye_source,
                        variant=variant,
                        fiber_type=fiber_type,
                        mordant=mordant,
                        shade_name=shade_name,
                        adj_hex=adj_hex,
                        batch=batch,
                        fabric_weight_g=float(fabric_weight_g),
                        liquor_ratio=int(liquor_ratio),
                        bath_temp_c=int(bath_temp_c),
                        bath_time_min=int(bath_time_min),
                        bath_ph=float(bath_ph),
                        steps=steps,
                        recipe_txt=recipe_txt,
                    )

            with st.container(border=True):
                m1, m2 = st.columns(2)
                m1.metric("Dry Dye Source", f"{batch['dye_weight_g']:.1f} g", f"{batch['effective_dye_owf']:.1f}% OWF")
                m2.metric("Mordant Needed", f"{batch['mordant_weight_g']:.1f} g", f"{result['mordant_owf_pct']:.1f}% OWF")

                m3, m4 = st.columns(2)
                m3.metric("Total Water / Liquor", f"{batch['water_volume_l']:.2f} L", f"M:L = 1:{liquor_ratio}")
                m4.metric(
                    "Predicted Fastness (ISO)",
                    f"Wash {result['pred_wash_fastness']:.1f} / 5",
                    f"Light {result['pred_light_fastness']:.1f} / 5",
                )

            st.download_button(
                label="Download Recipe Card (.txt)",
                data=recipe_txt,
                file_name=f"recipe_{dye_source.lower().replace(' ', '_')}_{fiber_type.lower()}.txt",
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
            )

            st.subheader(":material/bar_chart: Fiber Affinity Across Textiles")
            fiber_chart_df = (
                df[df["dye_source"] == dye_source]
                .groupby("fiber_type", as_index=False)["suitability_score"]
                .max()
                .set_index("fiber_type")
                .rename(columns={"suitability_score": "Suitability Score (0–100)"})
            )
            st.bar_chart(fiber_chart_df, height=235, color="#10B981", width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: AI SHADE MATCHER & ML INSIGHTS
    # ------------------------------------------------------------------
    with tab2:
        st.subheader(":material/colorize: Reverse Shade Finder (Nearest-Neighbor RGB Matching)")
        st.write("Pick any target fabric color to find the closest natural dye, fiber, and mordant recipes using `NearestNeighbors`.")

        with st.container(border=True):
            c_pick, c_filt = st.columns([1, 1.5], vertical_alignment="center")
            with c_pick:
                target_hex = st.color_picker("Choose Target Shade", value="#C87E22")
            with c_filt:
                fiber_filter = st.segmented_control(
                    "Filter by Fiber",
                    options=["All", "Cotton", "Silk", "Wool", "Linen"],
                    default="All",
                )
                if not fiber_filter:
                    fiber_filter = "All"

        matches = find_closest_natural_dyes(df, models, target_hex, fiber_filter=fiber_filter)
        if matches.empty:
            st.warning("No suitable natural dye matches found for that fiber filter.", icon=":material/warning:")
        else:
            cols = st.columns(len(matches))
            for idx, row in matches.iterrows():
                with cols[idx]:
                    with st.container(border=True):
                        txt_col = _contrast_text_color((int(row["rgb_r"]), int(row["rgb_g"]), int(row["rgb_b"])))
                        st.markdown(
                            f"""
                            <div class="match-swatch" style="background:{row['shade_hex']}; color:{txt_col};">
                                <strong>#{idx + 1}: {row['expected_shade']}</strong><br/>
                                <span>{row['shade_hex']} &nbsp;|&nbsp; Match: {row['match_pct']}%</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"- **Dye:** {row['dye_source']} ({row['variant']})\n"
                            f"- **Fiber:** {row['fiber_type']}\n"
                            f"- **Mordant:** {row['mordant']}\n"
                            f"- **ISO Wash / Light:** {row['wash_fastness']} / {row['light_fastness']}"
                        )

        st.divider()
        st.subheader(":material/psychology: Scikit-Learn Model Diagnostics (CLO 2)")
        ml_c1, ml_c2 = st.columns([1, 1.3], gap="large")
        with ml_c1:
            with st.container(border=True):
                st.metric(
                    "3-Fold Stratified CV Accuracy",
                    f"{models.cv_accuracy * 100:.1f}%",
                    f"± {models.cv_std * 100:.1f}% across {len(df)} trials",
                )
                st.write("**Current Input Class Probabilities (`RandomForestClassifier`):**")
                prob_df = pd.DataFrame(
                    {
                        "Suitability Class": list(result["class_probs"].keys()),
                        "Probability (%)": [round(v * 100, 1) for v in result["class_probs"].values()],
                    }
                )
                st.dataframe(prob_df, hide_index=True, width="stretch")

        with ml_c2:
            with st.container(border=True):
                st.write("**Top Features Driving Dye–Fiber Suitability:**")
                fi_plot = models.feature_importance.copy()
                fi_plot["feature"] = (
                    fi_plot["feature"]
                    .str.replace("cat__", "", regex=False)
                    .str.replace("num__", "", regex=False)
                )
                st.bar_chart(fi_plot.set_index("feature")["importance"], height=270, color="#10B981", width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: DYEING Q&A ASSISTANT
    # ------------------------------------------------------------------
    with tab3:
        st.subheader(":material/support_agent: Natural Dyeing Troubleshooting & Prompt Assistant")
        st.write(
            "Ask a question or click any quick prompt below to open the answer in a focused dialog box "
            "(powered by `TfidfVectorizer` cosine similarity)."
        )

        sample_prompts = [item["question"] for item in QA_KNOWLEDGE_BASE[:4]]
        p_cols = st.columns(2)
        for idx, prompt_txt in enumerate(sample_prompts):
            with p_cols[idx % 2]:
                if st.button(prompt_txt, key=f"prompt_btn_{idx}", icon=":material/bolt:", width="stretch"):
                    show_qa_dialog(prompt_txt)

        st.divider()
        with st.form("qa_form", clear_on_submit=False):
            q_col, sub_col = st.columns([4, 1], vertical_alignment="bottom")
            with q_col:
                user_query = st.text_input(
                    "Ask Your Own Textile Dyeing Question",
                    placeholder="e.g., Why did my turmeric cotton turn reddish after washing?",
                )
            with sub_col:
                submitted = st.form_submit_button(
                    "Ask AI",
                    icon=":material/send:",
                    type="primary",
                    width="stretch",
                )

        if submitted:
            if user_query.strip():
                show_qa_dialog(user_query.strip())
            else:
                st.warning("Please enter a question before submitting.", icon=":material/warning:")

    # ------------------------------------------------------------------
    # CLO 3: SHORT RESPONSIBLE AI NOTE
    # ------------------------------------------------------------------
    st.divider()
    with st.container(border=True):
        st.subheader(":material/policy: Limitations & Responsible Use (CLO 3)")
        st.markdown(
            """
- **Dataset & Accuracy Limits:** Predictions and RGB shade previews rely on a curated textbook/literature sample dataset (49 trials) rather than live spectrophotometer (`CIE L*a*b*`) readings; screen HEX colors are approximations.
- **Natural Variability & Bias:** Chromophore yield in turmeric, tea waste, henna, and onion peel varies with harvest season, cultivar, storage age, and water hardness.
- **Chemical Safety & Effluent Care:** Metallic mordants (such as Ferrous Sulfate above 3% OWF or aluminum salts) require controlled dosing and proper effluent treatment before discharge.
- **Decision Support & Privacy:** Use this tool strictly for educational and preliminary lab-dip planning—always verify with physical lab trials and ISO/AATCC fastness testing before bulk dyeing. Zero personal user data is collected or stored.
            """
        )


if __name__ == "__main__":
    main()
