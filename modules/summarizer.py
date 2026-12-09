import os
import re
import time
import streamlit as st

from groq import Groq, RateLimitError
from dotenv import load_dotenv


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

# Read API key from Streamlit Cloud Secrets
try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    GROQ_API_KEY = ""

# Fallback to local .env file
GROQ_API_KEY = GROQ_API_KEY or os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. "
        "Please configure it in Streamlit Cloud Secrets or your .env file."
    )

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

# Model configuration
try:
    SUMMARY_MODEL = st.secrets.get(
        "GROQ_SUMMARY_MODEL",
        os.getenv("GROQ_SUMMARY_MODEL", "openai/gpt-oss-20b")
    )
except Exception:
    SUMMARY_MODEL = os.getenv(
        "GROQ_SUMMARY_MODEL",
        "openai/gpt-oss-20b"
    )

REQUEST_TOKEN_BUDGET = 5200


# ==========================================
# 2. RATE LIMIT HANDLING
# ==========================================

def _retry_after_seconds(error, fallback):

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}

    retry_after = headers.get("retry-after")

    if retry_after:
        try:
            return max(1.0, float(retry_after) + 0.5)
        except ValueError:
            pass

    match = re.search(
        r"try again in\s+([\d.]+)\s*s",
        str(error),
        re.IGNORECASE
    )

    if match:
        return float(match.group(1)) + 0.5

    return fallback


# ==========================================
# 3. GROQ API REQUEST
# ==========================================

def groq_request(prompt, max_tokens=1200):

    rate_limit_attempt = 0

    while True:

        try:

            response = client.chat.completions.create(
                model=SUMMARY_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.2,
                max_tokens=max_tokens,
                reasoning_effort="low",
                include_reasoning=False,
            )

            return response.choices[0].message.content

        except Exception as exc:

            status_code = getattr(exc, "status_code", None)

            is_oversized = (
                status_code == 413
                or "Request too large" in str(exc)
            )

            # Reduce completion tokens if request is too large
            if is_oversized:

                if max_tokens <= 384:
                    raise

                max_tokens = max(
                    384,
                    int(max_tokens * 0.6)
                )

                continue

            # Handle rate limits
            if (
                not isinstance(exc, RateLimitError)
                or rate_limit_attempt >= 5
            ):
                raise

            wait_time = _retry_after_seconds(
                exc,
                min(5 * (rate_limit_attempt + 1), 30)
            )

            time.sleep(wait_time)

            rate_limit_attempt += 1


# ==========================================
# 4. AUDIO AND VIDEO TRANSCRIPTION
# ==========================================

def transcribe_media(file_name, file_bytes):
    """Transcribe an uploaded audio or video file using Groq Whisper."""

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if len(file_bytes) > 25 * 1024 * 1024:
        raise ValueError(
            "Audio and video uploads must be 25 MB or smaller."
        )

    transcription = client.audio.transcriptions.create(
        file=(file_name, file_bytes),
        model="whisper-large-v3-turbo",
        response_format="text",
    )

    text = getattr(transcription, "text", transcription)

    return text.strip()


# ==========================================
# 5. SUMMARY PROMPT
# ==========================================

def _summary_prompt(source, summary_length, language):

    depth = {

        "Short": (
            "Be concise. Cover only the main ideas, "
            "key terms, and essential takeaways."
        ),

        "Medium": (
            "Explain the main ideas clearly, "
            "with useful definitions and examples."
        ),

        "Detailed": (
            "Cover the important ideas thoroughly. "
            "Include definitions, examples, formulas, "
            "and steps where supported."
        )

    }.get(
        summary_length,
        "Explain the main ideas clearly, with useful definitions and examples."
    )

    return f"""
Create clear study notes from the supplied source.

Write in {language}. {depth}

Preserve the source's meaning and important terminology.
Do not invent facts.

Use headings, concise bullets, and valid LaTeX.

Put inline formulas in $...$ and displayed equations in $$...$$
on their own lines.

Never wrap equations in square brackets.

Include only sections supported by the source:

1. Overview
2. Topic-by-topic notes
3. Key terms
4. Examples or formulas
5. Quick review points

Avoid filler and repetition.

SOURCE:

{source}
"""


# ==========================================
# 6. MATHEMATICAL MARKDOWN FORMATTING
# ==========================================

def normalize_math_markdown(text):

    if not text:
        return text

    text = re.sub(
        r"!\s*\\cdot",
        r"\\cdot",
        text
    )

    text = re.sub(
        r"\\\[(.*?)\\\]",
        lambda match: f"$$\n{match.group(1).strip()}\n$$",
        text,
        flags=re.DOTALL,
    )

    text = re.sub(
        r"\\\((.*?)\\\)",
        r"$\1$",
        text,
        flags=re.DOTALL,
    )

    bracketed_equation = re.compile(
        r"(?m)^[ \t]*\[\s*(?=[^\n]*=)(?=[^\n]*\\[A-Za-z]+)"
        r"([^\[\]\n]+?)\s*\][ \t]*$"
    )

    text = bracketed_equation.sub(
        lambda match: f"$$\n{match.group(1).strip()}\n$$",
        text,
    )

    return text


# ==========================================
# 7. LONG SOURCE CHUNKING
# ==========================================

def _chunk_prompt(chunk, index, total):

    return f"""
Extract the essential study information from source section
{index} of {total}.

Keep the notes compact but retain:

- Key concepts
- Definitions
- Examples
- Formulas
- Important distinctions

Do not add an introduction or conclusion.
Do not invent information.

SOURCE SECTION:

{chunk}
"""


def _compact_prompt(notes):

    return f"""
Condense these intermediate study notes into a compact,
factual outline.

Keep important:

- Topics
- Definitions
- Formulas
- Examples
- Distinctions

Remove repetition and do not add new information.

NOTES:

{notes}
"""


# ==========================================
# 8. TOKEN ESTIMATION
# ==========================================

def _estimate_tokens(text):
    """Conservatively estimate tokens without an extra tokenizer."""

    non_ascii = sum(
        not char.isascii() and not char.isspace()
        for char in text
    )

    ascii_chars = len(text) - non_ascii

    return (ascii_chars + 2) // 3 + non_ascii


def _split_source(source, max_tokens=3000):

    chunks = []

    start = 0
    used_tokens = 0

    for match in re.finditer(r"\S+\s*", source):

        word = match.group()

        word_tokens = max(
            1,
            _estimate_tokens(word)
        )

        if (
            used_tokens
            and used_tokens + word_tokens > max_tokens
        ):

            chunks.append(
                source[start:match.start()].strip()
            )

            start = match.start()
            used_tokens = 0

        used_tokens += word_tokens

    tail = source[start:].strip()

    if tail:
        chunks.append(tail)

    return chunks


def _completion_budget(
    prompt,
    desired_tokens,
    total_budget=REQUEST_TOKEN_BUDGET
):

    estimated_prompt_tokens = (
        _estimate_tokens(prompt) + 180
    )

    available_tokens = (
        total_budget - estimated_prompt_tokens
    )

    if available_tokens < 256:

        raise ValueError(
            "This source is too large for one AI request. "
            "Try a smaller document or split it into sections."
        )

    return min(
        desired_tokens,
        available_tokens
    )


# ==========================================
# 9. MAIN SUMMARIZATION FUNCTION
# ==========================================

def generate_summary(
    transcript,
    summary_length="Medium",
    language="English",
    progress_callback=None
):
    """Generate structured AI-powered study notes."""

    if not transcript or not transcript.strip():
        return "No source text available."

    try:

        output_tokens = {

            "Short": 700,
            "Medium": 1100,
            "Detailed": 1700

        }.get(summary_length, 1700)

        direct_prompt = _summary_prompt(
            transcript,
            summary_length,
            language
        )

        # Direct summarization for smaller inputs
        if (
            _estimate_tokens(direct_prompt)
            + output_tokens
            + 180
            <= REQUEST_TOKEN_BUDGET
        ):

            summary = groq_request(
                direct_prompt,
                max_tokens=_completion_budget(
                    direct_prompt,
                    output_tokens
                ),
            )

            return normalize_math_markdown(summary)

        # Split long sources into chunks
        chunks = _split_source(transcript)

        progress_total = len(chunks) + 1

        if progress_callback:

            progress_callback(
                0,
                progress_total,
                "Preparing long source"
            )

        partial_budget = min(
            350,
            max(160, 2500 // len(chunks))
        )

        partial_notes = []

        # Analyze each chunk
        for index, chunk in enumerate(chunks):

            prompt = _chunk_prompt(
                chunk,
                index + 1,
                len(chunks)
            )

            notes = groq_request(
                prompt,
                max_tokens=_completion_budget(
                    prompt,
                    partial_budget
                ),
            )

            partial_notes.append(notes)

            if progress_callback:

                progress_callback(
                    index + 1,
                    progress_total,
                    f"Analyzed section {index + 1} of {len(chunks)}"
                )

        # Compact intermediate notes if necessary
        while (
            _estimate_tokens(
                "\n\n".join(partial_notes)
            ) > 3000
        ):

            note_groups = [
                partial_notes[i:i + 4]
                for i in range(0, len(partial_notes), 4)
            ]

            compacted_notes = []

            for group in note_groups:

                prompt = _compact_prompt(
                    "\n\n".join(group)
                )

                compacted_notes.append(
                    groq_request(
                        prompt,
                        max_tokens=_completion_budget(
                            prompt,
                            350
                        ),
                    )
                )

            partial_notes = compacted_notes

        # Generate final study notes
        combined_notes = "\n\n".join(partial_notes)

        final_prompt = _summary_prompt(
            combined_notes,
            summary_length,
            language
        )

        if progress_callback:

            progress_callback(
                len(chunks),
                progress_total,
                "Writing your final study notes"
            )

        summary = groq_request(
            final_prompt,
            max_tokens=_completion_budget(
                final_prompt,
                output_tokens
            ),
        )

        if progress_callback:

            progress_callback(
                progress_total,
                progress_total,
                "Study notes ready"
            )

        return normalize_math_markdown(summary)

    except Exception as e:

        return f"Error generating summary: {str(e)}"


# ==========================================
# 10. COMMON STUDY TOOL
# ==========================================

def _generate_study_tool(
    notes,
    instructions,
    max_tokens=900
):
    """Generate a learning aid from existing study notes."""

    if not notes or not notes.strip():

        raise ValueError(
            "Create study notes before using this study tool."
        )

    prompt = f"""
Use only the study notes below.

Do not invent facts or rely on outside knowledge.

{instructions}

If the notes do not contain enough information,
say so briefly instead of guessing.

STUDY NOTES:

{notes}
"""

    return groq_request(
        prompt,
        max_tokens=_completion_budget(
            prompt,
            max_tokens
        ),
    )


# ==========================================
# 11. QUIZ GENERATION
# ==========================================

def generate_quiz(
    notes,
    question_count=8,
    difficulty="Mixed"
):

    return _generate_study_tool(
        notes,

        f"""
Create {question_count} {difficulty.lower()}
multiple-choice questions.

Give four options (A-D) for each question.

Put a compact answer key with a one-sentence
explanation at the end.
""",

        max_tokens=1100
    )


# ==========================================
# 12. FLASHCARD GENERATION
# ==========================================

def generate_flashcards(
    notes,
    card_count=10
):

    return _generate_study_tool(
        notes,

        f"""
Create {card_count} useful flashcards.

Format each as:

### Card N

**Front:** Question or prompt

**Back:** Concise answer

Test distinct concepts and avoid duplicate cards.
""",

        max_tokens=1000
    )


# ==========================================
# 13. ASK QUESTIONS FROM NOTES
# ==========================================

def answer_study_question(
    notes,
    question
):

    if not question or not question.strip():

        raise ValueError(
            "Enter a question first."
        )

    return _generate_study_tool(
        notes,

        f"""
Answer the learner's question clearly and directly.

Explain the reasoning in a few sentences.

Cite the relevant note heading when possible.

LEARNER QUESTION:

{question.strip()}
""",

        max_tokens=700
    )


# ==========================================
# 14. IMPORTANT EXAM QUESTIONS
# ==========================================

def generate_important_questions(
    notes,
    question_count=10
):

    return _generate_study_tool(
        notes,

        f"""
Identify {question_count} important exam or revision
questions from these notes.

Prioritize:

- Core concepts
- Cause and effect
- Comparisons
- Applications

Include concise answer points after each question.
""",

        max_tokens=1100
    )