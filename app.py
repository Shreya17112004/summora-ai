import base64
import re
import textwrap
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi

from modules.content_extractors import extract_article_text, extract_document_text
from modules.summarizer import (
    answer_study_question,
    generate_flashcards,
    generate_important_questions,
    generate_quiz,
    generate_summary,
    normalize_math_markdown,
    transcribe_media,
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Summora | AI Learning Assistant",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# LOAD CUSTOM CSS
# ==========================================

project_dir = Path(__file__).resolve().parent
css_path = project_dir / "style.css"

if not css_path.exists():
    css_path = project_dir / "assets" / "style.css"

if css_path.exists():

    css = css_path.read_text()
    background_path = project_dir / "assets" / "summora-tech.svg"
    if background_path.exists():
        background_data = base64.b64encode(background_path.read_bytes()).decode("ascii")
        css = css.replace(
            "/* SUMMORA_BACKGROUND_IMAGE */",
            f'--summora-background-image: url("data:image/svg+xml;base64,{background_data}");',
        )
    hero_image_path = project_dir / "assets" / "summora-hero-robot.jpeg"
    if hero_image_path.exists():
        hero_image_data = base64.b64encode(hero_image_path.read_bytes()).decode("ascii")
        css = css.replace(
            "/* SUMMORA_HERO_IMAGE */",
            f'--summora-hero-image: url("data:image/jpeg;base64,{hero_image_data}");',
        )

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


# ==========================================
# SESSION STATE
# ==========================================

if "summary" not in st.session_state:
    st.session_state.summary = None

if "transcript" not in st.session_state:
    st.session_state.transcript = None

if "active_page" not in st.session_state:
    st.session_state.active_page = "New Summary"
st.session_state.setdefault("summary_input_mode", "Text")

for tool_state in ("study_quiz", "study_flashcards", "study_questions"):
    st.session_state.setdefault(tool_state, None)
st.session_state.setdefault("study_chat", [])

if st.session_state.summary:
    st.session_state.summary = normalize_math_markdown(st.session_state.summary)


def set_active_page(page_name):
    st.session_state.active_page = page_name


def open_input_mode(mode):
    st.session_state.active_page = "New Summary"
    st.session_state.summary_input_mode = mode


def set_summary_input_mode(mode):
    st.session_state.summary_input_mode = mode


def open_sidebar_input_mode(mode):
    st.session_state.active_page = "New Summary"
    st.session_state.summary_input_mode = mode


# ==========================================
# HTML RENDER HELPER
# ==========================================

def render_html(html):
    # Render HTML directly so indented child elements aren't treated as
    # Markdown code blocks by st.markdown.
    st.html(textwrap.dedent(html))


# ==========================================
# YOUTUBE VIDEO ID EXTRACTION
# ==========================================

def extract_video_id(url):

    try:

        url = url.strip()

        if not url.startswith(("https://", "http://")):
            url = "https://" + url

        parsed = urlparse(url)

        hostname = parsed.hostname
        path = parsed.path.strip("/")

        if hostname not in [
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com",
            "music.youtube.com",
            "youtu.be"
        ]:
            return None

        video_id = None

        if hostname == "youtu.be":

            video_id = path.split("/")[0]

        elif path == "watch":

            video_id = parse_qs(
                parsed.query
            ).get("v", [None])[0]

        elif path.startswith(("live/", "shorts/", "embed/")):

            parts = path.split("/")

            if len(parts) > 1:
                video_id = parts[1]

        if video_id and re.fullmatch(
            r"[A-Za-z0-9_-]{11}",
            video_id
        ):

            return video_id

        return None

    except Exception:

        return None


# ==========================================
# TRANSCRIPT EXTRACTION
# ==========================================

def get_transcript(video_id):

    try:

        api = YouTubeTranscriptApi()

        transcript_list = api.list(video_id)

        try:

            transcript = (
                transcript_list.find_manually_created_transcript(
                    ["en"]
                )
            )

        except Exception:

            try:

                transcript = (
                    transcript_list.find_generated_transcript(
                        ["en"]
                    )
                )

            except Exception:

                transcript = next(iter(transcript_list))

        fetched_transcript = transcript.fetch()

        transcript_text = " ".join(
            snippet.text
            for snippet in fetched_transcript.snippets
        )

        return transcript_text

    except Exception as e:

        raise Exception(
            f"Transcript extraction failed: {str(e)}"
        )


# The native Streamlit sidebar becomes the phone navigation drawer. It starts
# collapsed and is opened with Streamlit's menu button in the page header.
with st.sidebar:
    render_html('<div class="mobile-drawer-brand"><span>✦</span> Summora<span>.</span></div>')
    st.caption("NAVIGATION")
    st.button("✦  New Summary", key="drawer_new_summary", use_container_width=True,
              on_click=set_active_page, args=("New Summary",))
    st.button("▤  My Notes", key="drawer_my_notes", use_container_width=True,
              on_click=set_active_page, args=("My Summary",))
    st.button("ⓘ  About Summora", key="drawer_about", use_container_width=True,
              on_click=set_active_page, args=("About Summora",))
    st.divider()
    with st.expander("Features", expanded=False):
        st.caption("CHOOSE WHAT TO SUMMARIZE")
        for mode, icon in [
            ("Text", "📝"), ("Document", "📄"), ("Article", "📰"),
            ("YouTube", "▶️"), ("Video", "🎬"), ("Audio", "🎧"),
        ]:
            st.button(
                f"{icon}  {mode}", key=f"drawer_mode_{mode.lower()}",
                type="primary" if st.session_state.summary_input_mode == mode else "secondary",
                use_container_width=True, on_click=open_sidebar_input_mode, args=(mode,),
            )
    with st.expander("Solutions", expanded=False):
        st.markdown(
            "**For Students**  \nStudy smarter with AI-powered notes.\n\n"
            "**For Self-Learners**  \nLearn anything on your own terms.\n\n"
            "**For Educators**  \nBuild study materials from lessons.\n\n"
            "**For Professionals**  \nTurn work content into useful insights."
        )
    with st.expander("Resources", expanded=False):
        st.markdown(
            "Choose a source, set the summary depth and language, then generate your notes.\n\n"
            "**Supported documents:** PDF, DOCX, PPTX, TXT, and Markdown."
        )

with st.container(key="site_navbar"):
    nav_cols = st.columns([1.65, 1.15, 1.15, 1.15, 0.7, 0.7, 1.15], vertical_alignment="center", gap="small")

    with nav_cols[0]:
        render_html('<div class="site-brand"><span>✦</span> Summora<span class="brand-period">.</span></div>')

    with nav_cols[1]:
        with st.popover("Features", use_container_width=True, key="nav_features"):
            st.caption("CHOOSE WHAT TO SUMMARIZE")
            for mode, icon in [
                ("Text", "📝"), ("Document", "📄"), ("Article", "📰"),
                ("YouTube", "▶️"), ("Video", "🎬"), ("Audio", "🎧"),
            ]:
                st.button(
                    f"{icon}  {mode}",
                    key=f"feature_mode_{mode.lower()}",
                    use_container_width=True,
                    on_click=open_input_mode,
                    args=(mode,),
                )

    with nav_cols[2]:
        with st.popover("Solutions", use_container_width=True, width=850, key="nav_solutions"):
            solutions_left, solutions_right = st.columns([1.05, 1], gap="medium")
            with solutions_left:
                render_html("""
                    <div class="solutions-audience-list">
                        <div class="solutions-audience">
                            <span class="solutions-icon">♙</span>
                            <span><strong>For Students</strong><small>Study smarter with AI-powered notes</small></span>
                        </div>
                        <div class="solutions-audience">
                            <span class="solutions-icon">✧</span>
                            <span><strong>For Self-Learners</strong><small>Learn anything on your own terms</small></span>
                        </div>
                        <div class="solutions-audience">
                            <span class="solutions-icon">▤</span>
                            <span><strong>For Educators</strong><small>Build study materials from lessons</small></span>
                        </div>
                        <div class="solutions-audience">
                            <span class="solutions-icon">⌘</span>
                            <span><strong>For Professionals</strong><small>Turn work content into insights</small></span>
                        </div>
                    </div>
                """)
            with solutions_right:
                render_html("""
                    <div class="solutions-promo">
                        <span class="solutions-promo-kicker">YOUR AI STUDY WORKSPACE</span>
                        <h2>Your next study session can be smarter.</h2>
                        <p>Turn lectures, readings, and recordings into clear notes and useful practice material.</p>
                        <div class="solutions-preview">
                            <div class="preview-brand"><span>✦</span> Summora <small>New summary&nbsp; +</small></div>
                            <div class="preview-tabs"><span>Source</span><span>AI Notes</span><span>Quiz</span><span>Flashcards</span></div>
                            <div class="preview-lines"><i></i><i></i><i></i><i></i><i></i></div>
                        </div>
                    </div>
                """)
                st.button(
                    "Start a summary  →",
                    key="solutions_start_summary",
                    type="primary",
                    use_container_width=True,
                    on_click=set_active_page,
                    args=("New Summary",),
                )

    with nav_cols[3]:
        with st.popover("Resources", use_container_width=True, key="nav_resources"):
            st.markdown("**How it works**\n\nChoose a source, set the depth and language, then generate your notes.")
            st.markdown("**Supported documents**\n\nPDF, DOCX, PPTX, TXT, and Markdown.")
            st.button(
                "My notes",
                key="nav_my_notes",
                use_container_width=True,
                on_click=set_active_page,
                args=("My Summary",),
            )

    with nav_cols[4]:
        st.button(
            "About",
            key="nav_about",
            type="secondary",
            use_container_width=True,
            on_click=set_active_page,
            args=("About Summora",),
        )

    with nav_cols[5]:
        with st.popover("Log in", use_container_width=True, key="nav_login"):
            st.markdown("Sign-in is not enabled in this local version of Summora.")

    with nav_cols[6]:
        st.button(
            "Get Started →",
            key="nav_get_started",
            type="primary",
            use_container_width=True,
            on_click=set_active_page,
            args=("New Summary",),
        )

page = st.session_state.active_page


# ==========================================
# NEW SUMMARY PAGE
# ==========================================

if page == "New Summary":

    # --------------------------------------
    # HERO SECTION
    # --------------------------------------

    render_html("""
        <section class="hero-section">
            <div class="hero-copy">
                <div class="hero-eyebrow"><span></span> YOUR AI LEARNING COMPANION</div>
                <h1 class="main-title">
                    Make learning<br>feel <span class="gradient-text">lighter.</span>
                </h1>
                <p class="hero-description">
                    Turn long videos, documents, and articles into clear study notes.
                    Focus on the ideas that matter and move through your learning with confidence.
                </p>
                <div class="hero-tags">
                    <span>6 source types</span><i></i><span>3 summary depths</span><i></i><span>3 languages</span>
                </div>
            </div>
            <div class="hero-visual" aria-hidden="true">
                <div class="hero-glow"></div>
                <div class="hero-orbit orbit-one"></div>
                <div class="hero-orbit orbit-two"></div>
                <div class="hero-core">
                    <div class="core-star">✦</div>
                    <div class="core-lines"></div>
                    <span>SUMMORA AI</span>
                </div>
                <div class="floating-note note-top"><b>✦</b><span>KEY IDEAS</span><strong>Organized</strong></div>
                <div class="floating-note note-bottom"><b>↗</b><span>YOUR NOTES</span><strong>Ready to review</strong></div>
                <div class="hero-spark spark-one"></div>
                <div class="hero-spark spark-two"></div>
                <div class="hero-spark spark-three"></div>
            </div>
        </section>
    """)

    render_html("""
        <div class="tool-kicker"><span></span> CHOOSE YOUR SUMMORA WORKFLOW</div>
    """)

    source_modes = {
        "Text": "📝 Text",
        "Document": "📄 Document",
        "Article": "📰 Article",
        "YouTube": "▶️ YouTube",
        "Video": "🎬 Video",
        "Audio": "🎧 Audio",
    }
    with st.container(key="source_mode_switch"):
        mode_columns = st.columns(len(source_modes), gap="small")
        for (mode, label), mode_column in zip(source_modes.items(), mode_columns):
            with mode_column:
                st.button(
                    label,
                    key=f"source_mode_{mode.lower()}",
                    type="primary" if st.session_state.summary_input_mode == mode else "secondary",
                    use_container_width=True,
                    on_click=set_summary_input_mode,
                    args=(mode,),
                )
        input_mode = st.session_state.summary_input_mode

    workflow_copy = {
        "Text": (
            "Text Summarizer",
            "Turn pasted reading, class notes, or research into clear study material.",
            [
                ("Paste your text", "Add the passage, notes, or explanation you want to study."),
                ("Choose your format", "Set the summary depth and output language."),
                ("Review your notes", "Generate organized notes with the key ideas made easy to revisit."),
            ],
        ),
        "Document": (
            "Document Summarizer",
            "Upload a supported file and Summora will turn its readable content into study notes.",
            [
                ("Upload a document", "Choose a PDF, Word, PowerPoint, text, or Markdown file."),
                ("Summora reads the file", "Text is extracted from the document and prepared for summarizing."),
                ("Get structured notes", "Review the main ideas in your chosen depth and language."),
            ],
        ),
        "Article": (
            "Article Summarizer",
            "Summarize an online article without copying the entire page into the app.",
            [
                ("Paste the article link", "Enter the URL of the article you want to understand."),
                ("Article text is extracted", "Summora fetches the readable article content for analysis."),
                ("Review the key points", "Get clear notes with the central ideas and supporting details."),
            ],
        ),
        "YouTube": (
            "YouTube Video Summarizer",
            "Turn a lecture or educational video into focused notes using its available transcript.",
            [
                ("Paste the YouTube URL", "Add the link to the video you want to summarize."),
                ("The transcript is analyzed", "Summora organizes available transcript content into topics and key ideas."),
                ("Get your study notes", "Read and download a structured summary in your selected language."),
            ],
        ),
        "Video": (
            "Video Summarizer",
            "Upload a supported video and turn its spoken content into useful notes.",
            [
                ("Upload your video", "Choose a supported video file within the upload size limit."),
                ("Speech is transcribed", "Summora converts detected speech into text for analysis."),
                ("Review the summary", "Get organized notes based on the video transcript."),
            ],
        ),
        "Audio": (
            "Audio Summarizer",
            "Turn recordings, interviews, or spoken lessons into concise study notes.",
            [
                ("Upload your audio", "Choose a supported audio file within the upload size limit."),
                ("Speech is transcribed", "Summora converts the recording into text before summarizing it."),
                ("Get your notes", "Review the main ideas and download your notes when they are ready."),
            ],
        ),
    }
    workflow_title, workflow_intro, workflow_steps = workflow_copy[input_mode]
    steps_html = "".join(
        f'<li><span class="workflow-number">{index:02}</span><div><h3>{title}</h3><p>{description}</p></div></li>'
        for index, (title, description) in enumerate(workflow_steps, start=1)
    )
    render_html(f"""
        <section class="workflow-section">
            <div class="workflow-heading">
                <span class="section-eyebrow">HOW IT WORKS</span>
                <h2>How does the AI {workflow_title} work?</h2>
                <p>{workflow_intro}</p>
            </div>
            <ol class="workflow-steps">{steps_html}</ol>
        </section>
    """)

    if input_mode == "Text":
        with st.expander("Try an example"):
            st.caption("Explore Summora with a short sample about photosynthesis.")
            if st.button("Use sample text", key="use_sample_text"):
                st.session_state["summary_source_text"] = (
                    "Photosynthesis is the process by which green plants convert "
                    "light energy into chemical energy. It mainly takes place in "
                    "chloroplasts, where chlorophyll absorbs sunlight. During the "
                    "light-dependent reactions, water molecules are split, oxygen "
                    "is released, and energy-rich molecules are produced. The Calvin "
                    "cycle then uses this energy to convert carbon dioxide into "
                    "glucose. The overall process gives plants stored energy for "
                    "growth and releases oxygen into the atmosphere."
                )

    # --------------------------------------
    # INPUT FORM
    # --------------------------------------

    render_html('<div id="summary-form-anchor"></div>')
    with st.form("summary_form"):

        st.markdown(f"### Summarize {input_mode.lower()} content")

        uploaded_source = None
        source_value = ""

        if input_mode == "Text":
            source_value = st.text_area(
                "Text to summarize",
                placeholder="Paste your notes, reading, or study material here...",
                height=190,
                key="summary_source_text",
            )
        elif input_mode == "Document":
            uploaded_source = st.file_uploader(
                "Upload a document",
                type=["pdf", "docx", "pptx", "txt", "md", "markdown"],
                help="PDF, Word, PowerPoint, text, or Markdown. Maximum 20 MB.",
            )
        elif input_mode == "Article":
            source_value = st.text_input(
                "Article URL",
                placeholder="https://example.com/article",
            )
        elif input_mode == "YouTube":
            source_value = st.text_input(
                "YouTube Video URL",
                placeholder="Paste your YouTube video link here...",
            )
        elif input_mode in {"Video", "Audio"}:
            accepted_types = ["mp4", "webm", "mpeg", "mpga"] if input_mode == "Video" else [
                "mp3", "m4a", "wav", "flac", "ogg", "webm"
            ]
            uploaded_source = st.file_uploader(
                f"Upload {input_mode.lower()}",
                type=accepted_types,
                help="Maximum 25 MB. Summora transcribes the speech before creating notes.",
            )

        col1, col2 = st.columns(2)

        with col1:

            summary_length = st.selectbox(
                "Summary Depth",
                [
                    "Short",
                    "Medium",
                    "Detailed"
                ],
                index=1
            )

        with col2:

            language = st.selectbox(
                "Output Language",
                [
                    "English",
                    "Hindi",
                    "Hinglish"
                ]
            )

        generate = st.form_submit_button(
            "✦ Generate My Notes →",
            use_container_width=True
        )

    # --------------------------------------
    # GENERATE SUMMARY
    # --------------------------------------

    if generate:
        try:
            source_text = ""

            if input_mode == "Text":
                source_text = source_value.strip()
            elif input_mode == "Document":
                if not uploaded_source:
                    st.warning("Choose a document to upload.")
                elif uploaded_source.size > 20 * 1024 * 1024:
                    st.error("Documents must be 20 MB or smaller.")
                else:
                    with st.spinner("Reading your document..."):
                        source_text = extract_document_text(uploaded_source)
            elif input_mode == "Article":
                if not source_value.strip():
                    st.warning("Enter an article URL.")
                else:
                    with st.spinner("Reading the article..."):
                        source_text = extract_article_text(source_value)
            elif input_mode == "YouTube":
                if not source_value.strip():
                    st.warning("Enter a YouTube URL.")
                else:
                    video_id = extract_video_id(source_value)
                    if not video_id:
                        st.error("Enter a valid YouTube URL.")
                    else:
                        with st.spinner("Extracting the lecture transcript..."):
                            source_text = get_transcript(video_id)
            elif input_mode in {"Video", "Audio"}:
                if not uploaded_source:
                    st.warning(f"Choose a {input_mode.lower()} file to upload.")
                elif uploaded_source.size > 25 * 1024 * 1024:
                    st.error("Audio and video files must be 25 MB or smaller.")
                else:
                    with st.spinner("Transcribing speech from your media..."):
                        source_text = transcribe_media(
                            uploaded_source.name,
                            uploaded_source.getvalue(),
                        )

            if source_text and source_text.strip():
                progress_bar = None
                progress_callback = None
                if len(source_text) > 12_000:
                    progress_bar = st.progress(0, text="Preparing long source")

                    def update_summary_progress(done, total, status):
                        progress_bar.progress(done / total, text=status)

                    progress_callback = update_summary_progress

                with st.spinner("Summora is preparing your study notes..."):
                    summary = generate_summary(
                        source_text,
                        summary_length,
                        language,
                        progress_callback=progress_callback,
                    )

                if progress_bar is not None:
                    progress_bar.empty()

                if summary.startswith("Error generating summary:"):
                    st.error(summary)
                else:
                    st.session_state.summary = summary
                    st.session_state.transcript = source_text
                    st.session_state.study_quiz = None
                    st.session_state.study_flashcards = None
                    st.session_state.study_questions = None
                    st.session_state.study_chat = []
                    st.success("Your study notes are ready!")
            elif input_mode == "Text" and not source_text:
                st.warning("Paste some text to summarize.")
            elif input_mode == "Document" and uploaded_source and not source_text:
                st.error("No readable text was found. Scanned PDFs need OCR before they can be summarized.")
            elif input_mode in {"Audio", "Video"} and uploaded_source and not source_text:
                st.error("No speech was detected in that file.")
        except Exception as e:
            st.error(f"Could not prepare this source: {str(e)}")

    # ======================================
    # AI STUDY NOTES DASHBOARD
    # ======================================

    if st.session_state.summary:

        st.markdown("---")

        # NOTES HEADER

        render_html("""
            <div class="notes-header">

                <p class="notes-label">
                    ✦ SUMMORA AI WORKSPACE
                </p>

                <h2>
                    Your Study Notes
                </h2>

                <p class="notes-description">
                    Your source has been transformed
                    into structured study material.
                </p>

            </div>
        """)

        # ACTION BUTTONS

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                label="↓ Download Notes",
                data=st.session_state.summary,
                file_name="Summora_Study_Notes.md",
                mime="text/markdown",
                use_container_width=True
            )

        with col2:

            if st.button(
                "＋ New Summary",
                use_container_width=True
            ):

                st.session_state.summary = None

                st.session_state.transcript = None
                st.session_state.study_quiz = None
                st.session_state.study_flashcards = None
                st.session_state.study_questions = None
                st.session_state.study_chat = []

                st.rerun()

        st.write("")

        # NOTES DOCUMENT

        with st.container():

            render_html("""
                <div class="notes-document-header">

                    <span>
                        ✦ AI GENERATED STUDY MATERIAL
                    </span>

                    <span>
                        SUMMORA
                    </span>

                </div>
            """)

            st.markdown(
                st.session_state.summary
            )

            render_html("""
                <div class="notes-end">
                    Generated with Summora AI
                    <br>
                    Turn Hours into Insights.
                </div>
            """)

        st.markdown("### Keep learning from these notes")
        st.caption("Create practice material or ask a follow-up grounded in your generated notes.")
        quiz_tab, flashcard_tab, ask_tab, question_tab = st.tabs([
            "🧠 AI Quiz Generator",
            "🗂️ AI Flashcards",
            "💬 Ask AI About Your Content",
            "❓ Important Questions Generator",
        ])

        with quiz_tab:
            quiz_col1, quiz_col2 = st.columns([1, 1])
            with quiz_col1:
                quiz_count = st.selectbox("Number of questions", [5, 8, 10], index=1, key="quiz_count")
            with quiz_col2:
                quiz_difficulty = st.selectbox("Difficulty", ["Mixed", "Easy", "Medium", "Challenging"], key="quiz_difficulty")
            if st.button("Generate quiz", key="generate_study_quiz", type="primary"):
                try:
                    with st.spinner("Building your quiz..."):
                        st.session_state.study_quiz = generate_quiz(
                            st.session_state.summary, quiz_count, quiz_difficulty
                        )
                except Exception as exc:
                    st.error(f"Could not generate the quiz: {exc}")
            if st.session_state.study_quiz:
                st.markdown(st.session_state.study_quiz)

        with flashcard_tab:
            flashcard_count = st.selectbox("Number of cards", [5, 10, 15], index=1, key="flashcard_count")
            if st.button("Create flashcards", key="generate_study_flashcards", type="primary"):
                try:
                    with st.spinner("Creating your flashcards..."):
                        st.session_state.study_flashcards = generate_flashcards(
                            st.session_state.summary, flashcard_count
                        )
                except Exception as exc:
                    st.error(f"Could not create flashcards: {exc}")
            if st.session_state.study_flashcards:
                st.markdown(st.session_state.study_flashcards)

        with ask_tab:
            with st.form("ask_about_notes_form", clear_on_submit=True):
                learner_question = st.text_input(
                    "Your question",
                    placeholder="Ask about a concept, example, or formula in your notes...",
                )
                ask_submitted = st.form_submit_button("Ask Summora", type="primary")
            if ask_submitted:
                try:
                    with st.spinner("Finding the answer in your notes..."):
                        answer = answer_study_question(st.session_state.summary, learner_question)
                    st.session_state.study_chat.append({"question": learner_question, "answer": answer})
                except Exception as exc:
                    st.error(f"Could not answer that question: {exc}")
            for exchange in st.session_state.study_chat:
                st.markdown(f"**You asked:** {exchange['question']}")
                st.markdown(exchange["answer"])

        with question_tab:
            important_count = st.selectbox("Number of questions", [5, 8, 10], index=2, key="important_question_count")
            if st.button("Generate important questions", key="generate_important_questions", type="primary"):
                try:
                    with st.spinner("Finding the most important questions..."):
                        st.session_state.study_questions = generate_important_questions(
                            st.session_state.summary, important_count
                        )
                except Exception as exc:
                    st.error(f"Could not generate questions: {exc}")
            if st.session_state.study_questions:
                st.markdown(st.session_state.study_questions)

        # EXTRACTED SOURCE

        with st.expander(
            "View Extracted Source Text"
        ):

            st.write(
                st.session_state.transcript
            )

    render_html("""
        <section class="content-section benefits-section">
            <div class="section-heading">
                <span class="section-eyebrow">MADE FOR REAL STUDY SESSIONS</span>
                <h2>Everything you need to get started</h2>
            </div>
            <div class="info-grid">
                <article class="info-card">
                    <div class="benefit-icon">✦</div>
                    <h3>One workspace, many sources</h3>
                    <p>Bring together text, documents, articles, YouTube lectures, audio, and video.</p>
                </article>
                <article class="info-card">
                    <div class="benefit-icon">↗</div>
                    <h3>Notes with useful structure</h3>
                    <p>Get topic-by-topic explanations, definitions, examples, and revision points.</p>
                </article>
                <article class="info-card">
                    <div class="benefit-icon">Aa</div>
                    <h3>Study on your terms</h3>
                    <p>Choose the level of detail and create notes in English, Hindi, or Hinglish.</p>
                </article>
            </div>
        </section>

        <section class="content-section faq-section">
            <div class="section-heading">
                <span class="section-eyebrow">GOOD TO KNOW</span>
                <h2>Frequently asked questions</h2>
            </div>
            <div class="faq-list">
                <details>
                    <summary>Which document formats can I upload?</summary>
                    <p>Summora supports text-based PDF, DOCX, PPTX, TXT, and Markdown files. Scanned PDFs without selectable text are not OCR processed yet.</p>
                </details>
                <details>
                    <summary>Can I summarize audio and video?</summary>
                    <p>Yes. Summora transcribes supported audio or video files before creating notes. Uploads are limited to 25 MB.</p>
                </details>
                <details>
                    <summary>Can I choose the language and summary length?</summary>
                    <p>Yes. Choose Short, Medium, or Detailed notes, with output in English, Hindi, or Hinglish.</p>
                </details>
                <details>
                    <summary>Should I verify the generated notes?</summary>
                    <p>Yes. AI summaries can miss context or make mistakes, so check important facts against the original source.</p>
                </details>
            </div>
        </section>
    """)


# ==========================================
# MY SUMMARY PAGE
# ==========================================

elif page == "My Summary":

    render_html("""
        <h1 class="main-title">
            My
            <span class="gradient-text">
                Summary.
            </span>
        </h1>

        <p class="subtitle">
            Access your generated study material.
        </p>
    """)

    if st.session_state.summary:

        st.markdown(
            st.session_state.summary
        )

        st.download_button(
            "↓ Download Notes",
            data=st.session_state.summary,
            file_name="Summora_Study_Notes.md",
            mime="text/markdown"
        )

    else:

        st.info(
            "Your generated notes will appear here "
            "after you create your first summary."
        )


# ==========================================
# ABOUT SUMMORA PAGE
# ==========================================

elif page == "About Summora":

    render_html("""
        <div class="about-hero">
            <span class="section-eyebrow">ABOUT SUMMORA</span>
            <h1 class="main-title">Make room for <span class="gradient-text">understanding.</span></h1>
            <p class="subtitle">Summora helps turn the information you study into clear, organized notes you can return to.</p>
        </div>

        <section class="about-story">
            <div class="about-story-copy">
                <span class="section-eyebrow">WHY WE BUILT IT</span>
                <h2>Learning should feel clear, not overwhelming.</h2>
                <p>Study materials come in many forms: a lecture recording, a long article, a presentation, or a page of notes. Summora brings those sources into one simple workspace and helps shape them into material that is easier to review.</p>
                <p>Our aim is straightforward: spend less time sorting information and more time understanding it.</p>
            </div>
            <div class="about-callout">
                <span>OUR PURPOSE</span>
                <strong>Turn hours of material into a clearer next step.</strong>
                <p>Useful notes should help you think, learn, and keep moving.</p>
            </div>
        </section>

        <section class="content-section about-values">
            <div class="section-heading">
                <span class="section-eyebrow">WHAT MATTERS TO US</span>
                <h2>Designed around the learner</h2>
            </div>
            <div class="info-grid">
                <article class="info-card"><div class="benefit-icon">01</div><h3>Clarity</h3><p>Organize important ideas into useful topics, definitions, examples, and takeaways.</p></article>
                <article class="info-card"><div class="benefit-icon">02</div><h3>Flexibility</h3><p>Choose from different source types, summary depths, and output languages.</p></article>
                <article class="info-card"><div class="benefit-icon">03</div><h3>Learning first</h3><p>Use AI notes as a study aid, while keeping the original source close for context and verification.</p></article>
            </div>
        </section>

        <section class="content-section about-audience">
            <div class="section-heading">
                <span class="section-eyebrow">WHO IT'S FOR</span>
                <h2>A helpful companion for every kind of learner</h2>
            </div>
            <div class="info-grid">
                <article class="info-card"><div class="benefit-icon">学</div><h3>Students</h3><p>Review lectures, organize class material, and prepare revision notes at your own pace.</p></article>
                <article class="info-card"><div class="benefit-icon">✎</div><h3>Educators</h3><p>Turn learning resources into structured material that is easier to revisit and share.</p></article>
                <article class="info-card"><div class="benefit-icon">↗</div><h3>Curious minds</h3><p>Make long articles, presentations, and recordings easier to navigate and understand.</p></article>
            </div>
        </section>

        <section class="about-sources">
            <div>
                <span class="section-eyebrow">ONE STUDY WORKSPACE</span>
                <h2>Bring your materials together.</h2>
                <p>Create study notes from text, PDF, Word, PowerPoint, articles, YouTube links, audio, and video.</p>
            </div>
            <div class="source-pills"><span>Text</span><span>PDF</span><span>DOCX</span><span>PPTX</span><span>Articles</span><span>YouTube</span><span>Audio</span><span>Video</span></div>
        </section>

        <p class="about-note">Summora-generated notes are a starting point for learning. Review important details against the original material.</p>
    """)


# ==========================================
# FOOTER
# ==========================================

render_html("""
    <div class="custom-footer">
        <strong>Summora<span>.</span></strong>
        <p>Turn hours of material into clear study notes.</p>
        <small>© 2026 Summora · Made for curious minds</small>
    </div>
""")
