"""
Core textile engineering calculations, scikit-learn ML pipeline, and NLP Q&A engine
for the Natural Dye Advisor application (AI234 Capstone - 25TE045).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "natural_dyes_dataset.csv"

CATEGORICAL_FEATURES = ["dye_source", "variant", "fiber_type", "mordant"]
NUMERIC_FEATURES = ["recommended_owf_pct", "mordant_owf_pct", "bath_temp_c", "optimal_ph"]

SOURCE_METADATA: dict[str, dict[str, str]] = {
    "Turmeric": {
        "botanical_name": "Curcuma longa",
        "chromophore": "Curcumin (Diarylheptanoid)",
        "part_used": "Dried & ground rhizome powder",
        "extraction": "Simmer turmeric powder in water (75–80 °C) for 45 min; filter through fine muslin cloth.",
        "bonding_note": (
            "Curcumin acts as a substantive direct dye on protein fibers (silk, wool) via hydrogen bonding "
            "and dipolar interactions, while cellulosic fibers (cotton, linen) benefit strongly from Alum or "
            "Tannin + Alum chelation to improve wash fastness."
        ),
        "pakistan_context": "Widely available across Sindh and Punjab spice processing waste and local markets (Kasur/Mirpurkhas).",
    },
    "Tea Waste": {
        "botanical_name": "Camellia sinensis",
        "chromophore": "Polyphenolic Tannins & Theaflavins",
        "part_used": "Spent black/green tea leaves (beverage agro-waste)",
        "extraction": "Boil/simmer spent tea leaves at 85–90 °C for 60 min; strain spent leaves before dyeing.",
        "bonding_note": (
            "High natural tannin content gives Tea Waste built-in bio-mordanting properties, forming strong "
            "hydrogen bonds with cellulose (cotton/linen) and ionic/H-bonds with protein fibers (silk/wool). "
            "Iron mordant chelates tannins to produce deep charcoal/slate shades."
        ),
        "pakistan_context": "Abundant zero-cost agro-waste from commercial tea dhabas, hospitality, and packaging units.",
    },
    "Henna": {
        "botanical_name": "Lawsonia inermis",
        "chromophore": "Lawsone (2-Hydroxy-1,4-naphthoquinone)",
        "part_used": "Dried, finely milled henna leaves",
        "extraction": "Steep/simmer dried henna powder at 65–75 °C for 45–60 min; avoid boiling >90 °C to preserve lawsone brightness.",
        "bonding_note": (
            "Lawsone binds strongly to keratin/fibroin amino groups in wool and silk under mildly acidic pH (4.5–5.5). "
            "On cotton and linen, pre-mordanting with Tannin + Alum is essential to achieve good color depth and wash fastness."
        ),
        "pakistan_context": "Cultivated extensively in Sindh and Southern Punjab (e.g., Bahawalpur/Sanghar), ideal for sustainable textiles.",
    },
    "Onion Peel": {
        "botanical_name": "Allium cepa",
        "chromophore": "Quercetin & Flavonoid Glycosides (plus Anthocyanins in red skin)",
        "part_used": "Dry papery outer skins (yellow or red cultivars)",
        "extraction": "Simmer dry outer skins at 80–85 °C for 45–60 min; decant clear dye extract.",
        "bonding_note": (
            "Flavonol hydroxyl/carbonyl groups readily form coordination complexes with aluminum (Alum) or "
            "iron (Ferrous Sulfate) ions anchored onto cellulose and protein fibers, yielding high wash and light fastness."
        ),
        "pakistan_context": "Readily collected from household, mandi, and dehydrated-food processing waste streams.",
    },
}

QA_KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "question": "Why did my turmeric-dyed cotton fabric turn reddish-brown or brick-red after washing?",
        "category": "pH Sensitivity & Curcumin Chemistry",
        "answer": (
            "Curcumin is a natural pH indicator (keto-enol tautomerism). Above pH 8.0–8.5—often caused by "
            "alkaline household detergents or soda ash—curcumin shifts from bright yellow to reddish-orange/brown. "
            "Remedy: Rinse and wash turmeric-dyed textiles using a pH-neutral non-ionic soap, and finish with a mild "
            "citric acid or vinegar rinse (pH 5.5–6.0) to restore yellow tone."
        ),
    },
    {
        "question": "How can I improve the poor light fastness and wash fastness of turmeric on cotton?",
        "category": "Fastness Improvement",
        "answer": (
            "Turmeric has inherently low-to-moderate light fastness (ISO Blue Wool 2–3) because UV light degrades "
            "curcumin. To maximize wash fastness (up to Grade 3.5–4), pre-treat scoured cotton with a bio-tannin "
            "(such as 8–10% OWF myrobalan/harda or pomegranate rind) followed by 10–12% OWF Potash Alum mordant, "
            "and shade-dry away from direct harsh sunlight."
        ),
    },
    {
        "question": "Which natural dye source works best without a metallic mordant on cotton?",
        "category": "Substantivity & Bio-Mordanting",
        "answer": (
            "Tea Waste (Camellia sinensis) performs best on cotton without synthetic or metallic mordants because "
            "it is naturally rich in polyphenolic tannins. It acts as both a dye and a self-mordant, giving warm "
            "beige-to-tan shades with ISO wash fastness around Grade 4."
        ),
    },
    {
        "question": "Why do natural dyes like turmeric, henna, and onion peel barely stain polyester?",
        "category": "Fiber Chemistry",
        "answer": (
            "Polyester (PET) is hydrophobic, highly crystalline, and lacks polar hydroxyl (-OH) or amino (-NH2) "
            "sites required for hydrogen bonding or metal-mordant chelation with water-soluble natural dyes. "
            "Natural dyes are best suited for hydrophilic natural fibers: Cotton, Linen, Silk, and Wool."
        ),
    },
    {
        "question": "How do Alum and Ferrous Sulfate (Iron) mordants change expected shades?",
        "category": "Mordant Effects",
        "answer": (
            "Potash Alum (10–15% OWF) brightens and stabilizes hues (e.g., golden yellow with turmeric, copper gold "
            "with yellow onion peel, caramel with tea waste). Ferrous Sulfate / Iron (1–3% OWF) 'saddens' or shifts "
            "shades toward olive, moss green, espresso, or charcoal slate via iron-polyphenol chelation. Keep iron "
            "below 3% OWF to prevent fiber tendering (strength loss)."
        ),
    },
    {
        "question": "Why is henna (Lawsonia inermis) recommended at mildly acidic pH for wool and silk?",
        "category": "Protein Fiber Dyeing",
        "answer": (
            "At pH 4.5–5.5, wool and silk protein chains carry positive ammonium (-NH3+) sites below their isoelectric "
            "point, attracting anionic/polar lawsone molecules and promoting covalent/H-bond fixation. Keep dye bath "
            "temperature at 65–75 °C to protect wool/silk fiber strength and prevent felting."
        ),
    },
    {
        "question": "What is the difference between yellow and red onion peel in textile dyeing?",
        "category": "Cultivar Pigment Differences",
        "answer": (
            "Yellow onion skins are rich in quercetin and yield luminous gold, amber, and copper shades with Alum "
            "(or moss olive with Iron). Red onion skins contain both quercetin and anthocyanins, producing muted "
            "rosewood-mauve, plum, or sage-green tones depending on mordant and bath pH."
        ),
    },
    {
        "question": "What are eco-friendly alternatives to heavy-metal mordants like copper or chrome?",
        "category": "Sustainability & Effluent Safety",
        "answer": (
            "Avoid potassium dichromate (toxic Cr6+) and minimize copper sulfate in bulk mills. Instead, use Potash "
            "Alum (aluminum potassium sulfate, widely accepted under GOTS/OEKO-TEX limits at controlled dosage) or "
            "plant-based bio-mordants such as Myrobalan (Terminalia chebula), pomegranate rind, or spent tea tannins."
        ),
    },
    {
        "question": "How do I calculate dye weight, mordant weight, and water volume for a batch?",
        "category": "Textile Dyeing Formulas",
        "answer": (
            "Use standard textile % OWF (On Weight of Fabric) and Liquor Ratio (M:L) formulas: "
            "Dye Weight (g) = Fabric Weight (g) * (Dye % OWF / 100); "
            "Mordant Weight (g) = Fabric Weight (g) * (Mordant % OWF / 100); "
            "Water Volume (L) = (Fabric Weight (g) * Liquor Ratio) / 1000."
        ),
    },
    {
        "question": "Why did my cotton fabric dye unevenly (patchy or streaky shade)?",
        "category": "Troubleshooting Levelness",
        "answer": (
            "Uneven dyeing usually stems from incomplete scouring (residual waxes/pectins on raw cotton), "
            "insufficient liquor ratio (<1:15 in manual baths), or adding fabric dry into the dye bath. "
            "Always scour cotton thoroughly, wet-out evenly before mordanting/dyeing, strain solid plant particles, "
            "and agitate continuously."
        ),
    },
]


@dataclass
class AdvisorModels:
    """Container for trained scikit-learn models and validation metrics."""

    suitability_pipeline: Pipeline
    fastness_pipeline: Pipeline
    rgb_nn: NearestNeighbors
    cv_accuracy: float
    cv_std: float
    feature_importance: pd.DataFrame


def load_dye_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the curated natural dyes CSV dataset."""
    return pd.read_csv(csv_path)


def train_advisor_models(df: pd.DataFrame) -> AdvisorModels:
    """Preprocess features and train scikit-learn classifier, regressor, and RGB matcher."""
    features = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y_class = df["suitability_class"]
    y_reg = df[["wash_fastness", "light_fastness", "suitability_score"]]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )

    suitability_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=120, random_state=42)),
        ]
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_val_score(suitability_pipeline, features, y_class, cv=cv, scoring="accuracy")
    suitability_pipeline.fit(features, y_class)

    fastness_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("reg", RandomForestRegressor(n_estimators=120, random_state=42)),
        ]
    )
    fastness_pipeline.fit(features, y_reg)

    rgb_nn = NearestNeighbors(n_neighbors=3, metric="euclidean")
    rgb_nn.fit(df[["rgb_r", "rgb_g", "rgb_b"]].values)

    feature_names = suitability_pipeline.named_steps["prep"].get_feature_names_out()
    importances = suitability_pipeline.named_steps["clf"].feature_importances_
    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(8)
        .reset_index(drop=True)
    )

    return AdvisorModels(
        suitability_pipeline=suitability_pipeline,
        fastness_pipeline=fastness_pipeline,
        rgb_nn=rgb_nn,
        cv_accuracy=float(np.mean(cv_scores)),
        cv_std=float(np.std(cv_scores)),
        feature_importance=fi_df,
    )


def _clamp_rgb(r: float, g: float, b: float) -> tuple[int, int, int]:
    return (
        int(max(0, min(255, round(r)))),
        int(max(0, min(255, round(g)))),
        int(max(0, min(255, round(b)))),
    )


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def adjust_shade_for_conditions(
    base_rgb: tuple[int, int, int],
    base_shade_name: str,
    dye_source: str,
    shade_depth: str,
    bath_ph: float,
) -> tuple[tuple[int, int, int], str, str]:
    """Adjust expected shade RGB and label for shade depth and pH sensitivity."""
    r, g, b = map(float, base_rgb)
    ph_note = ""
    shade_label = base_shade_name

    # Shade depth adjustment relative to Medium (1.0x)
    if shade_depth == "Light (Pastel)":
        r = r + (255.0 - r) * 0.30
        g = g + (255.0 - g) * 0.30
        b = b + (255.0 - b) * 0.30
        shade_label = f"Light {base_shade_name}"
    elif shade_depth == "Dark (Deep)":
        r *= 0.78
        g *= 0.78
        b *= 0.78
        shade_label = f"Deep {base_shade_name}"

    # Curcumin keto-enol alkaline shift in Turmeric
    if dye_source == "Turmeric" and bath_ph >= 8.0:
        r = min(255.0, r * 0.92 + 20.0)
        g = g * 0.56
        b = b * 0.75
        shade_label = "Alkaline Reddish-Orange / Brick Shift"
        ph_note = (
            "Alkaline pH (>= 8.0) triggers curcumin keto-enol tautomerism, shifting Turmeric from "
            "golden yellow toward reddish-orange/brick brown. Lower pH to 5.5–6.5 with vinegar/citric acid for yellow."
        )
    elif dye_source == "Henna" and bath_ph > 7.5:
        r *= 0.88
        g *= 0.85
        b *= 0.90
        ph_note = "Henna yields brighter copper-orange in mildly acidic baths (pH 4.5–5.5); alkaline pH dulls lawsone."

    adj_rgb = _clamp_rgb(r, g, b)
    return adj_rgb, shade_label, ph_note


def lookup_or_predict_recipe(
    df: pd.DataFrame,
    models: AdvisorModels,
    dye_source: str,
    variant: str,
    fiber_type: str,
    mordant: str,
    bath_temp_c: float,
    bath_ph: float,
    custom_owf_pct: float | None = None,
) -> dict[str, Any]:
    """Retrieve exact dataset record if available, augmented with ML suitability & fastness predictions."""
    subset = df[
        (df["dye_source"] == dye_source)
        & (df["variant"] == variant)
        & (df["fiber_type"] == fiber_type)
        & (df["mordant"] == mordant)
    ]

    if subset.empty:
        # Fallback to closest matching row for same dye_source & fiber_type, else same dye_source
        fiber_sub = df[(df["dye_source"] == dye_source) & (df["fiber_type"] == fiber_type)]
        ref_row = fiber_sub.iloc[0] if not fiber_sub.empty else df[df["dye_source"] == dye_source].iloc[0]
        exact_match = False
    else:
        ref_row = subset.iloc[0]
        exact_match = True

    rec_owf = float(custom_owf_pct if custom_owf_pct is not None else ref_row["recommended_owf_pct"])
    mordant_owf = float(ref_row["mordant_owf_pct"]) if mordant != "None (Direct)" else 0.0

    input_df = pd.DataFrame(
        [
            {
                "dye_source": dye_source,
                "variant": variant,
                "fiber_type": fiber_type,
                "mordant": mordant,
                "recommended_owf_pct": rec_owf,
                "mordant_owf_pct": mordant_owf,
                "bath_temp_c": bath_temp_c,
                "optimal_ph": bath_ph,
            }
        ]
    )

    ml_suitability = str(models.suitability_pipeline.predict(input_df)[0])
    ml_probs = models.suitability_pipeline.predict_proba(input_df)[0]
    ml_classes = list(models.suitability_pipeline.classes_)
    confidence = float(np.max(ml_probs))
    pred_wash, pred_light, pred_score = models.fastness_pipeline.predict(input_df)[0]

    # Guardrail for hydrophobic polyester where natural dye affinity is inherently poor
    if fiber_type == "Polyester":
        ml_suitability = "Not Recommended"
        pred_score = min(float(pred_score), 30.0)
        pred_wash = min(float(pred_wash), 2.0)

    return {
        "exact_match": exact_match,
        "ref_row": ref_row,
        "ml_suitability": ml_suitability,
        "ml_confidence": confidence,
        "class_probs": dict(zip(ml_classes, ml_probs)),
        "pred_wash_fastness": float(np.clip(pred_wash, 1.0, 5.0)),
        "pred_light_fastness": float(np.clip(pred_light, 1.0, 5.0)),
        "pred_suitability_score": float(np.clip(pred_score, 0.0, 100.0)),
        "recommended_owf_pct": rec_owf,
        "mordant_owf_pct": mordant_owf,
    }


def calculate_batch_recipe(
    fabric_weight_g: float,
    dye_owf_pct: float,
    mordant_owf_pct: float,
    liquor_ratio: int,
    shade_depth: str,
) -> dict[str, float]:
    """Compute batch dye weight (g), mordant weight (g), and water volume (L) using % OWF formulas."""
    depth_multiplier = {"Light (Pastel)": 0.5, "Medium (Standard)": 1.0, "Dark (Deep)": 1.5}[shade_depth]
    effective_dye_owf = dye_owf_pct * depth_multiplier
    dye_weight_g = fabric_weight_g * (effective_dye_owf / 100.0)
    mordant_weight_g = fabric_weight_g * (mordant_owf_pct / 100.0)
    water_volume_l = (fabric_weight_g * liquor_ratio) / 1000.0

    return {
        "effective_dye_owf": effective_dye_owf,
        "dye_weight_g": dye_weight_g,
        "mordant_weight_g": mordant_weight_g,
        "water_volume_l": water_volume_l,
    }


def build_recipe_steps(
    dye_source: str,
    variant: str,
    fiber_type: str,
    mordant: str,
    batch: dict[str, float],
    fabric_weight_g: float,
    liquor_ratio: int,
    temp_c: float,
    time_min: int,
    bath_ph: float,
) -> list[dict[str, str]]:
    """Generate structured textile wet-processing recipe steps tailored to user inputs."""
    meta = SOURCE_METADATA[dye_source]
    water_l = batch["water_volume_l"]

    if fiber_type in ("Cotton", "Linen"):
        scour_step = (
            f"Scour {fabric_weight_g:.0f} g of {fiber_type} in {water_l:.2f} L water with 2 g/L soda ash "
            "and 1 g/L non-ionic wetting/scouring detergent at 85 °C for 45 min to remove natural waxes and pectins; rinse well."
        )
    elif fiber_type in ("Silk", "Wool"):
        scour_step = (
            f"Gently degum/scour {fabric_weight_g:.0f} g of {fiber_type} in {water_l:.2f} L water with 1–2 g/L "
            "mild neutral soap at 50–60 °C for 30 min (avoid high alkali or vigorous agitation to prevent fiber damage); rinse."
        )
    else:
        scour_step = (
            f"Wash {fabric_weight_g:.0f} g of Polyester in {water_l:.2f} L warm water (60 °C) with 1 g/L non-ionic detergent. "
            "Note: Polyester lacks polar binding sites and is not recommended for conventional water-based natural dyeing."
        )

    if mordant == "None (Direct)":
        mordant_step = (
            "Direct dyeing selected (no metallic mordant). Pre-wet the scoured fabric thoroughly in clean water "
            "for 20 min before entering the dye bath to ensure level uptake."
        )
    elif mordant == "Tannin + Alum":
        tannin_g = fabric_weight_g * 0.08
        mordant_step = (
            f"Two-stage eco-mordanting: First treat fabric with {tannin_g:.1f} g (8% OWF) myrobalan/tannin at 70 °C for 45 min, "
            f"then mordant in a fresh {water_l:.2f} L bath with {batch['mordant_weight_g']:.1f} g Potash Alum at 75 °C for 45 min; squeeze gently."
        )
    else:
        mordant_step = (
            f"Dissolve {batch['mordant_weight_g']:.1f} g of {mordant} in {water_l:.2f} L warm water (M:L 1:{liquor_ratio}). "
            "Immerse pre-wetted fabric and heat at 75 °C for 45 min with gentle stirring, then allow to cool in the bath."
        )

    extraction_step = (
        f"Weigh {batch['dye_weight_g']:.1f} g ({batch['effective_dye_owf']:.1f}% OWF) of {dye_source} ({variant}). "
        f"{meta['extraction']} Top up strained extract with water to {water_l:.2f} L."
    )

    dyeing_step = (
        f"Adjust dye bath pH to {bath_ph:.1f} (use dilute acetic acid/vinegar to lower pH if needed). "
        f"Enter mordanted fabric at 40 °C, raise temperature gradually to {temp_c:.0f} °C, and dye for {time_min} min "
        "with periodic agitation for level shade."
    )

    post_step = (
        "Cool bath to ~45 °C, rinse fabric in cold running water until clear, soap lightly with a pH-neutral "
        "detergent (critical for Turmeric to avoid alkaline red shift), rinse, and shade-dry away from direct sunlight."
    )

    return [
        {"stage": "1. Scouring & Wetting Out", "detail": scour_step},
        {"stage": "2. Mordanting Pretreatment", "detail": mordant_step},
        {"stage": "3. Natural Dye Extraction", "detail": extraction_step},
        {"stage": "4. Exhaustion Dyeing Bath", "detail": dyeing_step},
        {"stage": "5. Washing & Shade Fixation", "detail": post_step},
    ]


def find_closest_natural_dyes(
    df: pd.DataFrame,
    models: AdvisorModels,
    target_hex: str,
    fiber_filter: str = "All",
) -> pd.DataFrame:
    """Find top 3 natural dye + fiber + mordant recipes closest to a target RGB/HEX shade."""
    target_rgb = np.array([hex_to_rgb(target_hex)], dtype=float)
    candidate_df = df if fiber_filter == "All" else df[df["fiber_type"] == fiber_filter]
    candidate_df = candidate_df[candidate_df["suitability_class"] != "Not Recommended"].copy()

    if candidate_df.empty:
        return pd.DataFrame()

    candidate_rgb = candidate_df[["rgb_r", "rgb_g", "rgb_b"]].values.astype(float)
    distances = np.linalg.norm(candidate_rgb - target_rgb, axis=1)
    # Max Euclidean distance in RGB cube is sqrt(255^2 * 3) ~= 441.67
    candidate_df["rgb_distance"] = np.round(distances, 1)
    candidate_df["match_pct"] = np.round(np.maximum(0.0, (1.0 - distances / 441.67) * 100.0), 1)
    return candidate_df.sort_values("rgb_distance", ascending=True).head(3).reset_index(drop=True)


def answer_textile_query(query: str) -> list[dict[str, Any]]:
    """Return top matching textile engineering answers using TF-IDF cosine similarity."""
    if not query.strip():
        return []

    corpus = [f"{item['question']} {item['category']} {item['answer']}" for item in QA_KNOWLEDGE_BASE]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [query])
    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    top_indices = np.argsort(scores)[::-1][:3]
    results = []
    for idx in top_indices:
        if scores[idx] > 0.05:
            item = QA_KNOWLEDGE_BASE[int(idx)]
            results.append({**item, "similarity": float(scores[idx])})
    return results
