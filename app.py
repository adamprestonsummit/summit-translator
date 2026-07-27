"""
Summit Media — Ad Copy Translator
Translates Google Ads Headlines, Descriptions and Search Themes from English
into a target language, respecting Google Ads character limits, and back-
translates into English so changes can be checked.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

MODEL = "gemini-2.5-flash"

HEADLINE_LIMIT = 30
DESCRIPTION_LIMIT = 90

LANGUAGES = {
    "German": "German (Germany)",
    "French": "French (France)",
    "Spanish": "Spanish (Spain)",
    "Italian": "Italian (Italy)",
    "Dutch": "Dutch (Netherlands)",
    "Polish": "Polish (Poland)",
    "Portuguese": "Portuguese (Portugal)",
    "Swedish": "Swedish (Sweden)",
    "Danish": "Danish (Denmark)",
    "Norwegian": "Norwegian (Bokmål)",
    "Finnish": "Finnish (Finland)",
    "Czech": "Czech (Czechia)",
    "Irish": "Irish (Gaeilge)",
    "Welsh": "Welsh (Cymraeg)",
    "Turkish": "Turkish (Türkiye)",
    "Greek": "Greek (Greece)",
    "Romanian": "Romanian (Romania)",
    "Hungarian": "Hungarian (Hungary)",
    "Japanese": "Japanese (Japan)",
    "Simplified Chinese": "Simplified Chinese (Mainland China)",
}

COLUMN_ALIASES = {
    "headlines": "Headlines",
    "headline": "Headlines",
    "descriptions": "Descriptions",
    "description": "Descriptions",
    "search themes": "Search Themes",
    "search theme": "Search Themes",
    "searchthemes": "Search Themes",
}

SUMMIT_ORANGE = "#D93A0E"
SUMMIT_NAVY = "#3E405B"

st.set_page_config(
    page_title="Summit | Ad Copy Translator",
    page_icon="assets/summit-logo.png",
    layout="wide",
)

# --------------------------------------------------------------------------
# Branding
# --------------------------------------------------------------------------

LOGO_PATH = Path(__file__).parent / "assets" / "summit-logo.png"


def logo_data_uri() -> str:
    if LOGO_PATH.exists():
        return "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode()
    return ""


st.markdown(
    f"""
    <style>
      :root {{
        --summit-orange: {SUMMIT_ORANGE};
        --summit-navy: {SUMMIT_NAVY};
      }}
      .stApp {{ background: #FFFFFF; }}
      h1, h2, h3, h4 {{ color: var(--summit-navy); letter-spacing: -0.02em; }}
      .summit-header {{
        display: flex; align-items: center; gap: 1.1rem;
        border-bottom: 3px solid var(--summit-orange);
        padding: 0.25rem 0 1.1rem 0; margin-bottom: 1.6rem;
      }}
      .summit-header img {{ height: 54px; }}
      .summit-header .title {{ font-size: 1.9rem; font-weight: 700;
        color: var(--summit-navy); line-height: 1.1; }}
      .summit-header .sub {{ font-size: 0.95rem; color: #6b6e85; margin-top: 0.15rem; }}
      .stButton > button, .stDownloadButton > button {{
        background: var(--summit-orange); color: #fff; border: 0;
        border-radius: 4px; font-weight: 600; padding: 0.55rem 1.4rem;
      }}
      .stButton > button:hover, .stDownloadButton > button:hover {{
        background: #b52f0b; color: #fff;
      }}
      [data-testid="stSidebar"] {{ background: #F5F5F7; border-right: 1px solid #e4e4ea; }}
      [data-testid="stMetricValue"] {{ color: var(--summit-navy); }}
      .stProgress > div > div > div > div {{ background-color: var(--summit-orange); }}
      footer {{ visibility: hidden; }}
    </style>
    <div class="summit-header">
      <img src="{logo_data_uri()}" alt="Summit Media" />
      <div>
        <div class="title">Ad Copy Translator</div>
        <div class="sub">Headlines, Descriptions &amp; Search Themes — translated, length-checked, back-translated.</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Gemini client
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_client() -> genai.Client:
    api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    if not api_key:
        st.error(
            "No Gemini API key found. Add GEMINI_API_KEY to your Streamlit secrets "
            "(Manage app → Settings → Secrets)."
        )
        st.stop()
    return genai.Client(api_key=api_key)


def call_model(prompt: str, temperature: float = 0.2, retries: int = 3) -> dict:
    """Send a prompt, expect a JSON object back."""
    client = get_client()
    last_error = None
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    max_output_tokens=1024,
                ),
            )
            text = (response.text or "").strip()
            text = re.sub(r"^```(?:json)?|```$", "", text).strip()
            return json.loads(text)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Gemini request failed after {retries} attempts: {last_error}")


# --------------------------------------------------------------------------
# Translation logic
# --------------------------------------------------------------------------

BRIEF = (
    "You are a senior localisation copywriter for a UK performance marketing agency, "
    "working on Google Ads copy. You translate marketing copy so it reads naturally to "
    "a native speaker, keeping the persuasive intent, tone and any brand names, product "
    "names, model numbers, URLs and prices exactly as they are."
)


def translate_direct(text: str, language: str, field: str) -> str:
    prompt = f"""{BRIEF}

Translate the following English Google Ads {field} into {language}.
Produce the most faithful, natural translation you can. Do NOT shorten,
summarise, rewrite or "optimise" it at this stage.

English {field}: "{text}"

Return only JSON: {{"translation": "<your translation>"}}"""
    return str(call_model(prompt)["translation"]).strip()


def shorten(text_en: str, current: str, language: str, field: str, limit: int, attempt: int) -> str:
    prompt = f"""{BRIEF}

This {language} Google Ads {field} is too long for the ad format.

English source: "{text_en}"
Current {language} version: "{current}" ({len(current)} characters)
Hard limit: {limit} characters, including spaces and punctuation.

Rewrite it in {language} so it is {limit} characters or fewer. Keep the core
message, offer and call to action. You may use shorter synonyms, drop filler
words, or restructure the phrase. Do not use ellipses, do not abbreviate brand
names, and do not leave the phrase mid-sentence. Count characters carefully.
{"Your previous attempt was still too long — be more aggressive this time." if attempt > 1 else ""}

Return only JSON: {{"translation": "<rewritten text>", "characters": <integer character count>}}"""
    return str(call_model(prompt, temperature=0.4)["translation"]).strip()


def back_translate(text: str, language: str, field: str) -> str:
    prompt = f"""Translate the following {language} Google Ads {field} into English.
Be literal and faithful so a reviewer can see exactly what the {language} copy says.
Do not improve or embellish it.

{language} {field}: "{text}"

Return only JSON: {{"translation": "<literal English translation>"}}"""
    return str(call_model(prompt, temperature=0.0)["translation"]).strip()


def hard_trim(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-–—")
    return cut if cut else text[:limit]


def process_field(text: str, language: str, field: str, limit: int | None, cache: dict) -> dict:
    """Translate one cell, enforce the limit, then back-translate."""
    text = (text or "").strip()
    if not text:
        return {"original": "", "translated": "", "back": "", "chars": 0,
                "within": True, "adjusted": "No"}

    key = (text, language, field, limit)
    if key in cache:
        return cache[key]

    translated = translate_direct(text, language, field)
    adjusted = "No"

    if limit and len(translated) > limit:
        adjusted = "Yes — shortened to fit"
        for attempt in range(1, 4):
            candidate = shorten(text, translated, language, field, limit, attempt)
            translated = candidate
            if len(translated) <= limit:
                break
        if len(translated) > limit:
            translated = hard_trim(translated, limit)
            adjusted = "Yes — trimmed (needs review)"

    result = {
        "original": text,
        "translated": translated,
        "back": back_translate(translated, language, field),
        "chars": len(translated),
        "within": (limit is None) or (len(translated) <= limit),
        "adjusted": adjusted,
    }
    cache[key] = result
    return result


# --------------------------------------------------------------------------
# CSV handling
# --------------------------------------------------------------------------


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[key]
    df = df.rename(columns=renamed)
    for required in ("Headlines", "Descriptions", "Search Themes"):
        if required not in df.columns:
            df[required] = ""
    return df[["Headlines", "Descriptions", "Search Themes"]].fillna("")


def read_csv(uploaded) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            uploaded.seek(0)
            return pd.read_csv(uploaded, dtype=str, encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    uploaded.seek(0)
    return pd.read_csv(uploaded, dtype=str, encoding="latin-1", engine="python")


SAMPLE = pd.DataFrame(
    {
        "Headlines": ["Free Next Day Delivery", "Shop The Winter Sale", "Up To 50% Off Beds"],
        "Descriptions": [
            "Order before 10pm for free next day delivery on thousands of products.",
            "Save on top brands this winter. Limited stock — shop online today.",
            "Comfort you can count on, with a 60 night trial on every mattress.",
        ],
        "Search Themes": ["cheap mattresses online", "winter sale bedding", "next day delivery beds"],
    }
)

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.subheader("Settings")
    language = st.selectbox("Translate into", list(LANGUAGES.keys()), index=0)
    target = LANGUAGES[language]

    st.markdown("**Character limits**")
    headline_limit = st.number_input("Headlines", 10, 200, HEADLINE_LIMIT)
    description_limit = st.number_input("Descriptions", 10, 400, DESCRIPTION_LIMIT)
    st.caption("Search Themes are translated without a limit.")

    st.divider()
    st.download_button(
        "Download CSV template",
        SAMPLE.to_csv(index=False).encode("utf-8-sig"),
        file_name="summit-translator-template.csv",
        mime="text/csv",
    )

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

uploaded = st.file_uploader(
    "Upload your CSV — column A Headlines, column B Descriptions, column C Search Themes",
    type=["csv"],
)

if uploaded is None:
    st.info("Upload a CSV to begin, or grab the template from the sidebar.")
    st.markdown("**Expected format**")
    st.dataframe(SAMPLE, use_container_width=True, hide_index=True)
    st.stop()

try:
    raw = read_csv(uploaded)
except Exception as exc:  # noqa: BLE001
    st.error(f"That file couldn't be read as a CSV: {exc}")
    st.stop()

df = normalise_columns(raw)
df = df[(df["Headlines"].str.strip() != "") |
        (df["Descriptions"].str.strip() != "") |
        (df["Search Themes"].str.strip() != "")].reset_index(drop=True)

if df.empty:
    st.warning("No rows with content found. Check the column headings and try again.")
    st.stop()

st.success(f"{len(df)} rows loaded.")
with st.expander("Preview upload"):
    st.dataframe(df, use_container_width=True, hide_index=True)

over_headline = (df["Headlines"].str.len() > headline_limit).sum()
over_description = (df["Descriptions"].str.len() > description_limit).sum()
if over_headline or over_description:
    st.warning(
        f"Heads up — {over_headline} English headline(s) and {over_description} "
        "English description(s) already exceed the limit before translation."
    )

if st.button("Translate", type="primary"):
    cache: dict = {}
    rows = []
    progress = st.progress(0.0, text="Translating…")
    status = st.empty()

    try:
        for i, row in df.iterrows():
            h = process_field(row["Headlines"], target, "headline", headline_limit, cache)
            d = process_field(row["Descriptions"], target, "description", description_limit, cache)
            s = process_field(row["Search Themes"], target, "search theme", None, cache)

            rows.append({
                "Headline (English)": h["original"],
                f"Headline ({language})": h["translated"],
                "Headline (Back to English)": h["back"],
                "Headline Chars": h["chars"],
                "Headline Within Limit": "Yes" if h["within"] else "No",
                "Headline Adjusted": h["adjusted"],
                "Description (English)": d["original"],
                f"Description ({language})": d["translated"],
                "Description (Back to English)": d["back"],
                "Description Chars": d["chars"],
                "Description Within Limit": "Yes" if d["within"] else "No",
                "Description Adjusted": d["adjusted"],
                "Search Theme (English)": s["original"],
                f"Search Theme ({language})": s["translated"],
                "Search Theme (Back to English)": s["back"],
            })

            progress.progress((i + 1) / len(df), text=f"Translating row {i + 1} of {len(df)}")
            status.caption(f"Last completed: {h['original'] or d['original'] or s['original']}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Translation stopped: {exc}")
        if not rows:
            st.stop()
        st.info(f"Showing the {len(rows)} rows completed before the error.")

    progress.empty()
    status.empty()
    out = pd.DataFrame(rows)
    st.session_state["result"] = out
    st.session_state["language"] = language

if "result" in st.session_state:
    out = st.session_state["result"]
    lang = st.session_state["language"]

    adjusted_h = (out["Headline Adjusted"] != "No").sum()
    adjusted_d = (out["Description Adjusted"] != "No").sum()
    flagged = (out["Headline Within Limit"] == "No").sum() + (out["Description Within Limit"] == "No").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows translated", len(out))
    c2.metric("Headlines adjusted", int(adjusted_h))
    c3.metric("Descriptions adjusted", int(adjusted_d))
    c4.metric("Still over limit", int(flagged))

    if flagged:
        st.warning("Some fields could not be brought under the limit automatically — check the rows marked 'needs review'.")

    st.subheader("Results")
    st.dataframe(out, use_container_width=True, hide_index=True)

    buffer = io.BytesIO()
    buffer.write(out.to_csv(index=False).encode("utf-8-sig"))
    st.download_button(
        "Download results CSV",
        buffer.getvalue(),
        file_name=f"summit-translations-{lang.lower().replace(' ', '-')}.csv",
        mime="text/csv",
        type="primary",
    )

st.markdown(
    f"<hr style='border:0;border-top:1px solid #e4e4ea;margin-top:2.5rem'>"
    f"<p style='color:#8a8da3;font-size:0.8rem'>Summit Media — internal tool. "
    f"Machine translation should be reviewed by a native speaker before launch.</p>",
    unsafe_allow_html=True,
)
