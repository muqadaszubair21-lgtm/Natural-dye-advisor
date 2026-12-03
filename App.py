
import streamlit as st

st.set_page_config(
    page_title="Natural Dye Advisor",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Natural Dye Advisor")
st.subheader("AI234 | Textile Engineering | Roll No. 25TE045")

st.write("Explore natural dyes and their textile applications.")

dyes = {
    "Turmeric": {
        "shade": "Yellow",
        "fibers": "Cotton, Wool and Silk",
        "steps": [
            "Prepare turmeric extract.",
            "Filter the extract.",
            "Prepare the textile fabric.",
            "Apply the dye using a suitable process.",
            "Rinse and dry the fabric."
        ]
    },
    "Tea Waste": {
        "shade": "Beige to Brown",
        "fibers": "Cotton, Wool and Silk",
        "steps": [
            "Collect tea waste.",
            "Extract color using hot water.",
            "Filter the extract.",
            "Prepare the textile fabric.",
            "Apply dye, rinse and dry."
        ]
    },
    "Henna": {
        "shade": "Orange to Reddish Brown",
        "fibers": "Cotton, Wool and Silk",
        "steps": [
            "Prepare henna powder.",
            "Make a dye extract.",
            "Filter the extract.",
            "Prepare the fabric.",
            "Apply dye, rinse and dry."
        ]
    },
    "Onion Peel": {
        "shade": "Yellow to Golden Brown",
        "fibers": "Cotton, Wool and Silk",
        "steps": [
            "Collect onion peels.",
            "Extract color using water.",
            "Filter the extract.",
            "Prepare the fabric.",
            "Apply dye, rinse and dry."
        ]
    }
}

selected = st.selectbox(
    "Select Natural Dye:",
    list(dyes.keys())
)

info = dyes[selected]

st.header("Dye Information")
st.write("Natural Source:", selected)
st.success("Expected Shade: " + info["shade"])
st.info("Suitable Fibers: " + info["fibers"])

st.header("Dyeing Process")

for i, step in enumerate(info["steps"], 1):
    st.write(f"{i}. {step}")

st.subheader("Limitations & Responsible Use")
st.write(
    "Actual dye shades depend on fiber type, "
    "temperature, pH and dye concentration. "
    "These are educational recommendations."
)

st.caption("MUET Jamshoro | AI234 | 25TE045")
