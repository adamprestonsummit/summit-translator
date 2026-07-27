"""
Summit Media — Ad Copy Translator
Translates Google Ads Headlines, Descriptions and Search Themes from English
into a target language, respecting character limits, and back-translates into
English so any changes can be checked.
"""

from __future__ import annotations

import difflib
import io
import json
import os
import re
import time

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

from logo import LOGO_DATA_URI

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

st.set_page_config(page_title="Summit | Ad Copy Translator", page_icon="🔶", layout="wide")

# --------------------------------------------------------------------------
# Branding
# --------------------------------------------------------------------------

st.markdown(
    f"""
    <style>
      .stApp {{ background: #FFFFFF; }}
      h1, h2, h3, h4 {{ color: {SUMMIT_NAVY}; letter-spacing: -0.02em; }}
      .summit-header {{
        display: flex; align-items: center; gap: 1.1rem;
        border-bottom: 3px solid {SUMMIT_ORANGE};
        padding: 0.25rem 0 1.1rem 0; margin-bottom: 1.6rem;
      }}
      .summit-header img {{ height: 46px; width: auto; }}
      .summit-header .title {{ font-size: 1.9rem; font-weight: 700;
        color: {SUMMIT_NAVY}; line-height: 1.1; }}
      .summit-header .sub {{ font-size: 0.95rem; color: #6b6e85; margin-top: 0.15rem; }}
      .stButton > button, .stDownloadButton > button {{
        background: {SUMMIT_ORANGE}; color: #fff; border: 0;
        border-radius: 4px; font-weight: 600; padding: 0.55rem 1.4rem;
      }}
      .stButton > button:hover, .stDownloadButton > button:hover {{
        background: #b52f0b; color: #fff;
      }}
      [data-testid="stSidebar"] {{ background: #F5F5F7; border-right: 1px solid #e4e4ea; }}
      .stProgress > div > div > div > div {{ background-color: {SUMMIT_ORANGE}; }}
      footer {{ visibility: hidden; }}
    </style>
    <div class="summit-header">
      <img src="{LOGO_DATA_URI}" alt="Summit Media" />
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


class ModelError(RuntimeError):
    """Raised when the model can't be reached or won't return usable JSON."""


@st.cache_resource(show_spinner=False)
def get_client() -> genai.Client:
    api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    if not api_key:
        st.error(
            "No Gemini API key found. Add GEMINI_API_KEY to your Streamlit secrets "
            "(Manage app → Settings → Secrets)."
        )
        st.stop()
    return genai.Client(api_key=str(api_key).strip())


def build_config(temperature: float) -> types.GenerateContentConfig:
    """Thinking is disabled — on 2.5 Flash it eats the output budget and can
    return an empty body, which is what an unexplained JSON error usually is."""
    base = dict(
        temperature=temperature,
        response_mime_type="application/json",
        max_output_tokens=4096,
    )
    try:
        return types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0), **base
        )
    except (TypeError, AttributeError):
        return types.GenerateContentConfig(**base)


def extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?", "", text.strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return json.loads(match.group(0))
        raise


def call_model(prompt: str, temperature: float = 0.2, retries: int = 4) -> dict:
    client = get_client()
    attempts: list[str] = []

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=prompt, config=build_config(temperature)
            )
            text = (response.text or "").strip()
            if not text:
                reason = "unknown"
                try:
                    reason = str(response.candidates[0].finish_reason)
                except Exception:  # noqa: BLE001
                    pass
                raise ModelError(f"empty response from the model (finish reason: {reason})")
            return extract_json(text)

        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            attempts.append(f"attempt {attempt + 1} — {message}")
            lowered = message.lower()

            if any(k in lowered for k in ("api key", "unauthenticated", "permission denied", "401", "403")):
                raise ModelError(
                    "The API key was rejected. Check GEMINI_API_KEY in your Streamlit "
                    "secrets — it should be a Google AI Studio key with no quotes or "
                    "spaces around it."
                ) from exc

            if "not found" in lowered and "model" in lowered:
                raise ModelError(
                    f"The model '{MODEL}' isn't available to this key. Try "
                    "'gemini-2.0-flash' by changing MODEL at the top of app.py."
                ) from exc

            # Rate limits and transient server errors: back off harder.
            if any(k in lowered for k in ("429", "resource_exhausted", "quota", "rate limit")):
                time.sleep([8, 20, 40, 60][min(attempt, 3)])
            else:
                time.sleep(2 * (attempt + 1))

    raise ModelError("Gemini didn't return a usable response.\n\n" + "\n".join(attempts))


# --------------------------------------------------------------------------
# Translation logic
# --------------------------------------------------------------------------

BRIEF = (
    "You are a senior localisation copywriter for a UK performance marketing agency, "
    "working on Google Ads copy. You translate marketing copy so it reads naturally to "
    "a native speaker, keeping the persuasive intent, tone, and any brand names, product "
    "names, model numbers, URLs and prices exactly as they are."
)


def translate_row(headline: str, description: str, theme: str, language: str) -> dict:
    """One call for all three fields — fewer calls means fewer rate-limit failures."""
    prompt = f"""{BRIEF}

Translate each of the following English Google Ads fields into {language}.
Give the most faithful, natural translation you can. Do NOT shorten, summarise,
rewrite or "optimise" anything at this stage. If a field is empty, return an
empty string for it.

Fidelity rules — these matter more than elegance:
- Translate every meaningful word. Do not drop verbs, calls to action, or
  qualifiers because the target language has a neat single word for the idea.
- Keep the grammatical form. If the English is an imperative call to action,
  the translation must stay an imperative call to action — do not collapse it
  into a bare noun. For example, "Shop the winter sale" must keep its verb; a
  bare noun like "Winterschlussverkauf" would be wrong because the instruction
  to shop has been lost.
- Keep numbers, percentages, prices, timeframes and brand names exactly.

Headline: "{headline}"
Description: "{description}"
Search theme: "{theme}"

Return only JSON, exactly this shape:
{{"headline": "...", "description": "...", "search_theme": "..."}}"""

    data = call_model(prompt)
    return {
        "headline": str(data.get("headline", "") or "").strip(),
        "description": str(data.get("description", "") or "").strip(),
        "search_theme": str(data.get("search_theme", "") or "").strip(),
    }


def shorten(source_en: str, current: str, language: str, field: str, limit: int, attempt: int) -> str:
    nudge = "Your previous attempt was still too long — cut harder this time." if attempt > 1 else ""
    prompt = f"""{BRIEF}

This {language} Google Ads {field} is too long for the ad format.

English source: "{source_en}"
Current {language} version: "{current}" ({len(current)} characters)
Hard limit: {limit} characters, including spaces and punctuation.

Rewrite it in {language} so it is {limit} characters or fewer. Keep the core
message, offer and call to action. You may use shorter synonyms, drop filler
words, or restructure the phrase. Do not use ellipses, do not abbreviate brand
names, and do not leave the phrase mid-sentence. Count the characters carefully
before answering. {nudge}

Return only JSON: {{"translation": "...", "characters": <integer>}}"""

    return str(call_model(prompt, temperature=0.4).get("translation", "") or "").strip()


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9äöüßàâçéèêëîïôùûñáíóúü%]+", "", text.lower())


def is_echo(source: str, result: str) -> bool:
    """The model sometimes copies the source straight into the output field."""
    if not source or not result:
        return False
    # Short words are often identical in both languages ("Sale", "Bonus", "Set"),
    # so only treat longer phrases as suspicious.
    return len(source) > 6 and normalise(source) == normalise(result)


def back_translate_one(text: str, language: str, field: str) -> str:
    """Single-field fallback with a worked example — used when the batch echoes."""
    if not text:
        return ""
    prompt = f"""You are translating OUT of {language} and INTO English.

The input below is written in {language}. Your output must be written in
English. Never repeat the {language} text back. Be literal and faithful — a
reviewer is using your English to check what the {language} copy actually says,
so do not improve, shorten or embellish it.

Worked example (German to English):
Input: "Gratis Lieferung am Folgetag"
Output: {{"english": "Free delivery the next day"}}

Now do the same for this {language} {field}.
Input: "{text}"

Return only JSON: {{"english": "<the English translation>"}}"""
    return str(call_model(prompt, temperature=0.0).get("english", "") or "").strip()


def back_translate_row(headline: str, description: str, theme: str, language: str) -> dict:
    prompt = f"""You are translating OUT of {language} and INTO English.

Each field below is written in {language}. Every value you return must be
written in English. Never copy the {language} text into your answer — if your
output for a field looks the same as the input, you have made a mistake.

Be literal and faithful: a reviewer is using your English to check what the
{language} copy actually says, so do not improve, shorten or embellish it. If a
field is empty, return an empty string for it.

Worked example (German to English):
Input headline: "Gratis Lieferung am Folgetag"
Correct output: "Free delivery the next day"
Wrong output: "Gratis Lieferung am Folgetag"

Now translate these {language} fields into English:
Headline: "{headline}"
Description: "{description}"
Search theme: "{theme}"

Return only JSON, exactly this shape:
{{"headline": "<English>", "description": "<English>", "search_theme": "<English>"}}"""

    data = call_model(prompt, temperature=0.0)
    result = {
        "headline": str(data.get("headline", "") or "").strip(),
        "description": str(data.get("description", "") or "").strip(),
        "search_theme": str(data.get("search_theme", "") or "").strip(),
    }

    # Retry any field the model simply echoed, one at a time.
    for key, source, label in (
        ("headline", headline, "headline"),
        ("description", description, "description"),
        ("search_theme", theme, "search theme"),
    ):
        if is_echo(source, result[key]):
            retry = back_translate_one(source, language, label)
            if retry and not is_echo(source, retry):
                result[key] = retry
        elif source and not result[key]:
            retry = back_translate_one(source, language, label)
            if retry:
                result[key] = retry

    return result


STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "for", "of", "on", "in", "with",
    "your", "our", "at", "is", "it", "from", "by", "this", "that",
}


def meaning_check(source_en: str, back_en: str) -> str:
    """Free, local check for meaning drift — no extra API calls."""
    if not source_en.strip() or not back_en.strip():
        return ""
    words_in = set(re.findall(r"[a-z0-9%]+", source_en.lower())) - STOPWORDS
    words_out = set(re.findall(r"[a-z0-9%]+", back_en.lower())) - STOPWORDS
    if not words_in:
        return ""
    coverage = len(words_in & words_out) / len(words_in)
    ratio = difflib.SequenceMatcher(None, source_en.lower(), back_en.lower()).ratio()
    if coverage >= 0.75 or ratio >= 0.85:
        return "Match"
    if coverage >= 0.5:
        return "Close — check wording"
    return "Review — meaning may have shifted"


def hard_trim(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-–—")
    return cut if cut else text[:limit]


def enforce_limit(source_en: str, translated: str, language: str, field: str, limit: int) -> tuple[str, str]:
    """Returns (final_text, adjusted_label)."""
    if not translated or len(translated) <= limit:
        return translated, "No"

    for attempt in range(1, 4):
        candidate = shorten(source_en, translated, language, field, limit, attempt)
        if candidate:
            translated = candidate
        if len(translated) <= limit:
            return translated, "Yes — shortened to fit"

    return hard_trim(translated, limit), "Yes — trimmed (needs review)"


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
    return df[["Headlines", "Descriptions", "Search Themes"]].fillna("").astype(str)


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
    pause = st.slider(
        "Pause between rows (seconds)", 0.0, 10.0, 0.0, 0.5,
        help="Raise this if you hit rate limits on the free Gemini tier.",
    )

    st.divider()
    if st.button("Test connection"):
        with st.spinner("Calling Gemini…"):
            try:
                reply = call_model(
                    'Reply with only this JSON: {"status": "ok"}', retries=1
                )
                st.success(f"Connected. Model replied: {reply}")
            except ModelError as exc:
                st.error(str(exc))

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
df = df[
    (df["Headlines"].str.strip() != "")
    | (df["Descriptions"].str.strip() != "")
    | (df["Search Themes"].str.strip() != "")
].reset_index(drop=True)

if df.empty:
    st.warning("No rows with content found. Check the column headings and try again.")
    st.stop()

st.success(f"{len(df)} rows loaded.")
with st.expander("Preview upload"):
    st.dataframe(df, use_container_width=True, hide_index=True)

over_headline = int((df["Headlines"].str.len() > headline_limit).sum())
over_description = int((df["Descriptions"].str.len() > description_limit).sum())
if over_headline or over_description:
    st.warning(
        f"Heads up — {over_headline} English headline(s) and {over_description} English "
        "description(s) already exceed the limit before translation."
    )

if st.button("Translate", type="primary"):
    rows: list[dict] = []
    failed: list[str] = []
    progress = st.progress(0.0, text="Translating…")
    status = st.empty()

    for i, row in df.iterrows():
        headline_en = row["Headlines"].strip()
        description_en = row["Descriptions"].strip()
        theme_en = row["Search Themes"].strip()

        try:
            translated = translate_row(headline_en, description_en, theme_en, target)

            headline_t, headline_adj = enforce_limit(
                headline_en, translated["headline"], target, "headline", headline_limit
            )
            description_t, description_adj = enforce_limit(
                description_en, translated["description"], target, "description", description_limit
            )
            theme_t = translated["search_theme"]

            back = back_translate_row(headline_t, description_t, theme_t, target)

            rows.append({
                "Headline (English)": headline_en,
                f"Headline ({language})": headline_t,
                "Headline (Back to English)": back["headline"],
                "Headline Chars": len(headline_t),
                "Headline Within Limit": "Yes" if len(headline_t) <= headline_limit else "No",
                "Headline Adjusted": headline_adj,
                "Headline Meaning Check": meaning_check(headline_en, back["headline"]),
                "Description (English)": description_en,
                f"Description ({language})": description_t,
                "Description (Back to English)": back["description"],
                "Description Chars": len(description_t),
                "Description Within Limit": "Yes" if len(description_t) <= description_limit else "No",
                "Description Adjusted": description_adj,
                "Description Meaning Check": meaning_check(description_en, back["description"]),
                "Search Theme (English)": theme_en,
                f"Search Theme ({language})": theme_t,
                "Search Theme (Back to English)": back["search_theme"],
                "Search Theme Meaning Check": meaning_check(theme_en, back["search_theme"]),
            })

        except ModelError as exc:
            failed.append(f"Row {i + 1}: {exc}")
            rows.append({
                "Headline (English)": headline_en,
                f"Headline ({language})": "",
                "Headline (Back to English)": "",
                "Headline Chars": 0,
                "Headline Within Limit": "",
                "Headline Adjusted": "FAILED",
                "Headline Meaning Check": "",
                "Description (English)": description_en,
                f"Description ({language})": "",
                "Description (Back to English)": "",
                "Description Chars": 0,
                "Description Within Limit": "",
                "Description Adjusted": "FAILED",
                "Description Meaning Check": "",
                "Search Theme (English)": theme_en,
                f"Search Theme ({language})": "",
                "Search Theme (Back to English)": "",
                "Search Theme Meaning Check": "",
            })

        progress.progress((i + 1) / len(df), text=f"Translating row {i + 1} of {len(df)}")
        status.caption(f"Last row: {headline_en or description_en or theme_en}")
        if pause:
            time.sleep(pause)

    progress.empty()
    status.empty()
    st.session_state["result"] = pd.DataFrame(rows)
    st.session_state["language"] = language
    st.session_state["failed"] = failed

if "result" in st.session_state:
    out = st.session_state["result"]
    lang = st.session_state["language"]
    failed = st.session_state.get("failed", [])

    if failed:
        st.error(f"{len(failed)} row(s) failed. Everything else completed.")
        with st.expander("What went wrong"):
            for line in failed:
                st.code(line)

    adjusted_h = int((~out["Headline Adjusted"].isin(["No", "FAILED"])).sum())
    adjusted_d = int((~out["Description Adjusted"].isin(["No", "FAILED"])).sum())
    flagged = int((out["Headline Within Limit"] == "No").sum() + (out["Description Within Limit"] == "No").sum())

    drift_cols = [c for c in out.columns if c.endswith("Meaning Check")]
    drifted = int(sum((out[c].astype(str).str.startswith(("Close", "Review"))).sum() for c in drift_cols))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows processed", len(out))
    c2.metric("Headlines adjusted", adjusted_h)
    c3.metric("Descriptions adjusted", adjusted_d)
    c4.metric("Still over limit", flagged)
    c5.metric("Wording to review", drifted)

    if flagged:
        st.warning("Some fields couldn't be brought under the limit automatically — check the rows marked 'needs review'.")
    if drifted:
        st.info(
            f"{drifted} field(s) came back from the round trip meaningfully different from the "
            "English source. That's not always wrong — languages differ — but it's where to look "
            "first. See the Meaning Check columns."
        )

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
    "<hr style='border:0;border-top:1px solid #e4e4ea;margin-top:2.5rem'>"
    "<p style='color:#8a8da3;font-size:0.8rem'>Summit Media — internal tool. "
    "Machine translation should be reviewed by a native speaker before launch.</p>",
    unsafe_allow_html=True,
)
