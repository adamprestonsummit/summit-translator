"""
Summit Media — Ad Copy Translator
Translates Google Ads Headlines, Descriptions and Search Themes from English
into a target language, respecting character limits, and back-translates into
English so any changes can be checked.

Processing is column-wise, deduplicated and batched: ad copy files are usually
sparse (hundreds of search themes, a handful of headlines), so translating
row-by-row wastes most of the API calls on empty cells.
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

# How many items to send per API call, per field type.
BATCH_SIZES = {"headline": 12, "description": 8, "search theme": 20}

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
    return an empty body, which surfaces as an unexplained JSON error."""
    base = dict(
        temperature=temperature,
        response_mime_type="application/json",
        max_output_tokens=8192,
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

            if any(k in lowered for k in ("429", "resource_exhausted", "quota", "rate limit")):
                time.sleep([8, 20, 40, 60][min(attempt, 3)])
            else:
                time.sleep(2 * (attempt + 1))

    raise ModelError("Gemini didn't return a usable response.\n\n" + "\n".join(attempts))


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

BRIEF = (
    "You are a senior localisation copywriter for a UK performance marketing agency, "
    "working on Google Ads copy. You translate marketing copy so it reads naturally to "
    "a native speaker, keeping the persuasive intent, tone, and any brand names, product "
    "names, model numbers, URLs and prices exactly as they are."
)

FIDELITY_RULES = """Fidelity rules — these matter more than elegance:
- Translate every meaningful word. Do not drop verbs, calls to action or
  qualifiers because the target language has a neat single word for the idea.
- Keep the grammatical form. If the English is an imperative call to action,
  the translation must stay an imperative call to action — do not collapse it
  into a bare noun. For example "Shop the winter sale" must keep its verb; a
  bare noun like "Winterschlussverkauf" would be wrong, because the instruction
  to shop has been lost.
- Keep numbers, percentages, prices, timeframes and brand names exactly.
- Do not shorten, summarise or "optimise" anything."""


def parse_indexed(data: dict, count: int, key: str = "results") -> list[str] | None:
    """Read back a list of {id, text} objects and align it to the input order."""
    items = data.get(key)
    if not isinstance(items, list):
        return None

    out = [""] * count
    seen = 0
    for entry in items:
        if not isinstance(entry, dict):
            continue
        try:
            index = int(entry.get("id", 0)) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= index < count:
            out[index] = str(entry.get("text", "") or "").strip()
            seen += 1

    return out if seen == count else None


def translate_batch(items: list[str], language: str, field: str) -> list[str]:
    payload = json.dumps(
        [{"id": i + 1, "text": t} for i, t in enumerate(items)], ensure_ascii=False
    )
    prompt = f"""{BRIEF}

Translate each English Google Ads {field} below into {language}.

{FIDELITY_RULES}

Input ({len(items)} items):
{payload}

Return only JSON with exactly {len(items)} results, one per input id:
{{"results": [{{"id": 1, "text": "<{language} translation>"}}, ...]}}"""

    result = parse_indexed(call_model(prompt), len(items))
    if result is None:
        raise ModelError(f"the model returned a mismatched batch for {field}s")
    return result


def back_translate_batch(items: list[str], language: str, field: str) -> list[str]:
    payload = json.dumps(
        [{"id": i + 1, "text": t} for i, t in enumerate(items)], ensure_ascii=False
    )
    prompt = f"""You are translating OUT of {language} and INTO English.

Each item below is written in {language}. Every value you return must be written
in English. Never copy the {language} text into your answer — if your output for
an item looks the same as the input, you have made a mistake.

Be literal and faithful: a reviewer is using your English to check what the
{language} copy actually says, so do not improve, shorten or embellish it.

Worked example (German to English):
Input: "Gratis Lieferung am Folgetag"
Correct output: "Free delivery the next day"
Wrong output: "Gratis Lieferung am Folgetag"

Input ({len(items)} {language} {field}s):
{payload}

Return only JSON with exactly {len(items)} results, one per input id:
{{"results": [{{"id": 1, "text": "<English translation>"}}, ...]}}"""

    result = parse_indexed(call_model(prompt, temperature=0.0), len(items))
    if result is None:
        raise ModelError(f"the model returned a mismatched batch for {field}s")
    return result


def shorten_candidates(source_en: str, current: str, language: str, field: str,
                       limit: int, attempt: int) -> list[str]:
    """Ask for several complete alternatives at once, then pick the best that fits."""
    nudge = (
        "Your previous attempt was still too long. Cut harder — drop a whole idea "
        "if you must, but the result must still be a complete phrase."
        if attempt > 1 else ""
    )
    prompt = f"""{BRIEF}

This {language} Google Ads {field} is too long for the ad format.

English source: "{source_en}"
Current {language} version: "{current}" ({len(current)} characters)
Hard limit: {limit} characters, including spaces and punctuation.

Write THREE different {language} alternatives, each {limit} characters or fewer.

Every alternative must be a complete, grammatical, natural phrase that a native
speaker would accept as finished ad copy. This is the most important rule:
- Never end on a preposition, article, possessive or conjunction.
- Never cut a phrase off mid-thought. "Werde fit mit unseren" is unacceptable
  because it dangles; "Werde fit mit uns" is acceptable because it is complete.
- Never use ellipses or abbreviate brand names.
- If you cannot fit the full idea, express a smaller but complete idea instead.

Keep as much of the offer and call to action as the limit allows. Count the
characters in each alternative carefully. {nudge}

Return only JSON: {{"options": ["<alt 1>", "<alt 2>", "<alt 3>"]}}"""

    data = call_model(prompt, temperature=0.5)
    options = data.get("options", [])
    if isinstance(options, str):
        options = [options]
    return [str(o).strip() for o in options if str(o).strip()]


def enforce_limit(source_en: str, translated: str, language: str, field: str,
                  limit: int) -> tuple[str, str]:
    """Returns (final_text, status). Never truncates mechanically — a cut-off
    fragment is worse than an honest failure, so an unfittable field keeps its
    full translation and is marked FAILED for a human to rewrite."""
    if not translated or len(translated) <= limit:
        return translated, "No"

    best = translated
    for attempt in range(1, 4):
        options = shorten_candidates(source_en, best, language, field, limit, attempt)
        fitting = [o for o in options if len(o) <= limit]
        if fitting:
            return max(fitting, key=len), "Yes — shortened to fit"
        if options:
            best = min(options, key=len)

    return best, "FAILED — no version fits the limit"


# --------------------------------------------------------------------------
# Quality checks (all local — no API cost)
# --------------------------------------------------------------------------


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9äöüßàâçéèêëîïôùûñáíóúü%]+", "", text.lower())


def is_echo(source: str, result: str) -> bool:
    """The model sometimes copies the source straight into the output field.
    Short words are often identical across languages ("Sale", "Bonus", "Set"),
    so only longer phrases are treated as suspicious."""
    if not source or not result:
        return False
    return len(source) > 6 and normalise(source) == normalise(result)


DANGLING_WORDS = {
    "our", "your", "the", "a", "an", "with", "and", "or", "for", "to", "of",
    "in", "on", "at", "by", "from", "is", "are", "was", "were", "that", "this",
    "my", "its", "their", "his", "her", "up", "as", "but", "than", "into",
    "over", "without", "about", "under", "every", "all", "more", "most",
}


def looks_incomplete(text_en: str) -> bool:
    """The back-translation is English, so a dangling function word at the end
    is a reliable sign the target-language copy was cut off mid-thought."""
    words = re.findall(r"[a-z']+", text_en.lower())
    return bool(words) and words[-1] in DANGLING_WORDS


STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "for", "of", "on", "in", "with",
    "your", "our", "at", "is", "it", "from", "by", "this", "that",
}


def meaning_check(source_en: str, back_en: str) -> str:
    """Word-overlap comparison between the English source and the round trip."""
    if not source_en.strip() or not back_en.strip():
        return ""
    if looks_incomplete(back_en):
        return "FAIL — reads as cut off"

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


# --------------------------------------------------------------------------
# Column processing
# --------------------------------------------------------------------------


def chunk(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def run_batches(items: list[str], size: int, worker, *args) -> tuple[dict[str, str], dict[str, str]]:
    """Run a batched worker over unique items. If a batch fails, fall back to
    one-item batches so a single bad item can't take the whole group down.
    Returns (results_by_source, errors_by_source)."""
    results: dict[str, str] = {}
    errors: dict[str, str] = {}

    for group in chunk(items, size):
        try:
            for source, value in zip(group, worker(group, *args)):
                results[source] = value
        except ModelError as exc:
            if len(group) == 1:
                errors[group[0]] = str(exc)
                continue
            for item in group:
                try:
                    results[item] = worker([item], *args)[0]
                except ModelError as inner:
                    errors[item] = str(inner)

    return results, errors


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
    out = df[["Headlines", "Descriptions", "Search Themes"]].fillna("").astype(str)
    return out.apply(lambda s: s.str.strip())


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

FIELDS = [
    ("Headlines", "Headline", "headline"),
    ("Descriptions", "Description", "description"),
    ("Search Themes", "Search Theme", "search theme"),
]

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.subheader("Settings")
    language = st.selectbox("Translate into", list(LANGUAGES.keys()), index=0)
    target = LANGUAGES[language]

    st.markdown("**Character limits**")
    headline_limit = int(st.number_input("Headlines", 10, 200, HEADLINE_LIMIT))
    description_limit = int(st.number_input("Descriptions", 10, 400, DESCRIPTION_LIMIT))
    st.caption("Search Themes are translated without a limit.")

    st.divider()
    pause = st.slider(
        "Pause between calls (seconds)", 0.0, 10.0, 0.0, 0.5,
        help="Raise this if you hit rate limits on the free Gemini tier.",
    )

    st.divider()
    if st.button("Test connection"):
        with st.spinner("Calling Gemini…"):
            try:
                reply = call_model('Reply with only this JSON: {"status": "ok"}', retries=1)
                st.success(f"Connected. Model replied: {reply}")
            except ModelError as exc:
                st.error(str(exc))

    st.download_button(
        "Download CSV template",
        SAMPLE.to_csv(index=False).encode("utf-8-sig"),
        file_name="summit-translator-template.csv",
        mime="text/csv",
    )

LIMITS = {"headline": headline_limit, "description": description_limit, "search theme": None}

# --------------------------------------------------------------------------
# Upload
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
df = df[(df != "").any(axis=1)].reset_index(drop=True)

if df.empty:
    st.warning("No rows with content found. Check the column headings and try again.")
    st.stop()

unique_values = {
    col: sorted({v for v in df[col] if v}) for col, _, _ in FIELDS
}

st.success(f"{len(df)} rows loaded.")

cols = st.columns(3)
estimated_calls = 0
for (col, label, field), box in zip(FIELDS, cols):
    filled = int((df[col] != "").sum())
    unique = len(unique_values[col])
    box.metric(label, f"{unique} unique", f"{filled} filled cells")
    estimated_calls += -(-unique // BATCH_SIZES[field]) * 2

st.caption(
    f"Roughly {estimated_calls} API calls — duplicates are translated once and empty cells "
    "are skipped, so this is far fewer than one call per row."
)

with st.expander("Preview upload"):
    st.dataframe(df.head(50), use_container_width=True, hide_index=True)

over = {
    "Headlines": int(((df["Headlines"].str.len() > headline_limit) & (df["Headlines"] != "")).sum()),
    "Descriptions": int(((df["Descriptions"].str.len() > description_limit) & (df["Descriptions"] != "")).sum()),
}
if over["Headlines"] or over["Descriptions"]:
    st.warning(
        f"Heads up — {over['Headlines']} English headline(s) and {over['Descriptions']} English "
        "description(s) already exceed the limit before translation."
    )

# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

if st.button("Translate", type="primary"):
    progress = st.progress(0.0, text="Starting…")
    status = st.empty()
    problems: list[str] = []

    translated_map: dict[str, dict[str, str]] = {}
    back_map: dict[str, dict[str, str]] = {}
    status_map: dict[str, dict[str, str]] = {}

    total_phases = len(FIELDS) * 3
    phase = 0

    try:
        for col, label, field in FIELDS:
            sources = unique_values[col]
            limit = LIMITS[field]
            translated_map[col] = {}
            back_map[col] = {}
            status_map[col] = {}

            if not sources:
                phase += 3
                progress.progress(phase / total_phases, text=f"No {label.lower()}s to translate")
                continue

            # 1. Translate
            phase += 1
            progress.progress(phase / total_phases, text=f"Translating {len(sources)} {label.lower()}s…")
            results, errors = run_batches(sources, BATCH_SIZES[field], translate_batch, target, field)
            for src, err in errors.items():
                problems.append(f"{label} — could not translate {src!r}: {err}")
            if pause:
                time.sleep(pause)

            # 2. Enforce character limits, only where needed
            phase += 1
            oversize = [s for s, t in results.items() if limit and t and len(t) > limit]
            progress.progress(
                phase / total_phases,
                text=f"Fitting {len(oversize)} {label.lower()}s to {limit} characters…"
                if oversize else f"All {label.lower()}s already fit",
            )
            for i, src in enumerate(oversize):
                try:
                    final, state = enforce_limit(src, results[src], target, field, limit)
                    results[src] = final
                    status_map[col][src] = state
                except ModelError as exc:
                    status_map[col][src] = "FAILED — API error"
                    problems.append(f"{label} — could not shorten {src!r}: {exc}")
                status.caption(f"Shortening {label.lower()} {i + 1} of {len(oversize)}")
                if pause:
                    time.sleep(pause)

            for src, text in results.items():
                status_map[col].setdefault(src, "No" if text else "FAILED — no translation")
            translated_map[col] = results

            # 3. Back-translate
            phase += 1
            finals = sorted({t for t in results.values() if t})
            progress.progress(phase / total_phases, text=f"Back-translating {len(finals)} {label.lower()}s…")
            backs, back_errors = run_batches(finals, BATCH_SIZES[field], back_translate_batch, target, field)
            for src, err in back_errors.items():
                problems.append(f"{label} — could not back-translate {src!r}: {err}")

            # Retry anything the model echoed straight back.
            echoed = [t for t, b in backs.items() if is_echo(t, b)]
            if echoed:
                status.caption(f"Re-checking {len(echoed)} echoed {label.lower()}s…")
                retried, _ = run_batches(echoed, 1, back_translate_batch, target, field)
                for src, value in retried.items():
                    if value and not is_echo(src, value):
                        backs[src] = value

            back_map[col] = backs
            if pause:
                time.sleep(pause)

    except ModelError as exc:
        progress.empty()
        status.empty()
        st.error(f"Translation stopped: {exc}")
        st.stop()

    progress.empty()
    status.empty()

    # ---- Assemble output, preserving the original row layout ----
    rows = []
    for _, row in df.iterrows():
        record = {}
        for col, label, field in FIELDS:
            source = row[col]
            translated = translated_map[col].get(source, "")
            back = back_map[col].get(translated, "") if translated else ""
            limit = LIMITS[field]

            record[f"{label} (English)"] = source
            record[f"{label} ({language})"] = translated
            record[f"{label} (Back to English)"] = back
            if limit:
                record[f"{label} Chars"] = len(translated)
                record[f"{label} Within Limit"] = (
                    "" if not translated else ("Yes" if len(translated) <= limit else "No")
                )
                record[f"{label} Adjusted"] = status_map[col].get(source, "") if source else ""
            record[f"{label} Meaning Check"] = meaning_check(source, back)
        rows.append(record)

    st.session_state["result"] = pd.DataFrame(rows)
    st.session_state["language"] = language
    st.session_state["problems"] = problems

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

if "result" in st.session_state:
    out = st.session_state["result"]
    lang = st.session_state["language"]
    problems = st.session_state.get("problems", [])

    check_cols = [c for c in out.columns if c.endswith("Meaning Check")]
    adjust_cols = [c for c in out.columns if c.endswith("Adjusted")]

    def count(columns, prefixes):
        return int(sum(out[c].astype(str).str.startswith(prefixes).sum() for c in columns))

    hard_fails = count(check_cols + adjust_cols, ("FAIL",))
    review = count(check_cols, ("Close", "Review"))
    adjusted = count(adjust_cols, ("Yes",))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(out))
    c2.metric("Shortened to fit", adjusted)
    c3.metric("Failed", hard_fails)
    c4.metric("Wording to review", review)

    if hard_fails:
        st.error(
            f"{hard_fails} field(s) failed and are not usable as-is — either no version could be "
            "made to fit the character limit, or the copy reads as cut off. The full translation "
            "is kept in the CSV so it can be rewritten by hand."
        )
    if review:
        st.info(
            "Some fields came back from the round trip meaningfully different from the English "
            "source. Not always wrong — languages differ — but it's where to look first."
        )
    if problems:
        with st.expander(f"{len(problems)} item(s) hit an API error"):
            for line in problems[:50]:
                st.code(line)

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
