import re
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi


# Extract YouTube Video ID
def extract_video_id(url):

    parsed_url = urlparse(url)
    hostname = parsed_url.hostname or ""

    video_id = None

    if hostname in ["youtu.be", "www.youtu.be"]:
        video_id = parsed_url.path.lstrip("/").split("/")[0]

    elif hostname.endswith("youtube.com"):

        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [None])[0]

        else:
            match = re.match(
                r"^/(?:shorts|embed|live)/([^/?]+)",
                parsed_url.path
            )

            if match:
                video_id = match.group(1)

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL. Please enter a valid video link.")

    return video_id


# Fetch YouTube Transcript
def get_transcript(video_url):

    video_id = extract_video_id(video_url)

    api = YouTubeTranscriptApi()

    transcript = api.fetch(
        video_id,
        languages=["en", "hi"]
    )

    transcript_text = " ".join(
        snippet.text for snippet in transcript
    )

    if not transcript_text.strip():
        raise ValueError("No transcript available for this video.")

    return transcript_text