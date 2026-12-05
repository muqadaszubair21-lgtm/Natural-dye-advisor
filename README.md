# Natural Dye Advisor — AI-Powered Textile Dyeing Assistant

**Course:** Artificial Intelligence (AI234) — Capstone Web Application Project  
**Department:** Department of Textile Engineering, Mehran University of Engineering & Technology (MUET), Jamshoro  
**Student:** Muqadas Zubair (**Roll No:** `25TE045`)  
**Course Instructor:** Dr. Pardeep Kumar Gianchandani  

---

## Overview
**Natural Dye Advisor** is a dark-mode Python + Streamlit web application that helps textile engineering students, researchers, and eco-dyers select natural agro-waste dye sources (**Turmeric**, **Tea Waste**, **Henna**, and **Onion Peel**), preview expected fabric shades, evaluate fiber–dye–mordant suitability using machine learning (`scikit-learn`), and calculate exact batch dyeing recipes.

---

## Key Features
1. **Dye Advisor & Recipe:**
   - Pill & segmented controls for natural source (**Turmeric**, **Tea Waste**, **Henna**, **Onion Peel**), cultivar variant, target textile fiber (**Cotton**, **Silk**, **Wool**, **Linen**, **Polyester**), mordant (**Potash Alum**, **None/Direct**, **Ferrous Sulfate/Iron**, **Tannin + Alum**), and shade depth.
   - Live woven-look fabric swatch preview with dynamic **shade depth** and **bath pH** simulation (including Turmeric curcumin's alkaline reddish-orange shift at pH >= 8.0).
   - Batch calculator computing **Dry Dye Weight (g)**, **Mordant Weight (g)**, and **Liquor Volume (L)** using standard textile **% OWF** and **Liquor Ratio (M:L)** formulas.
   - 5-stage wet-processing procedure with downloadable `.txt` lab recipe card.
2. **AI Shade Matcher & ML Insights:**
   - `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) + `RandomForestClassifier` (suitability classification with 3-fold stratified CV) + `RandomForestRegressor` (wash/light fastness prediction).
   - **Reverse Shade Finder** using `NearestNeighbors` in RGB space to recommend the top 3 closest natural dye recipes for any chosen target color.
3. **Dyeing Q&A Assistant:**
   - Quick-prompt buttons and free-text Q&A powered by `TfidfVectorizer` cosine similarity over curated natural dyeing engineering knowledge.

---

## Project Structure
```text
natural-dye-advisor/
├── app.py                     # Dark-mode Streamlit web application (Material icons)
├── dye_engine.py              # ML pipelines, textile % OWF calculations, TF-IDF Q&A
├── natural_dyes_dataset.csv   # Curated natural dyeing dataset (49 trials)
├── requirements.txt           # Python dependencies for Streamlit Community Cloud
├── .streamlit/config.toml       # Dark-mode emerald/obsidian theme
└── README.md                  # Project documentation
```

---

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Deployment on Streamlit Community Cloud
1. Push the contents of `natural-dye-advisor/` to a **public GitHub repository**.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository, branch (`main`), and main file path (`app.py`), then click **Deploy**.
