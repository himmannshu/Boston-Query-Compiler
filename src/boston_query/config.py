import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# Groq's constrained-decoding "strict" JSON schema mode is currently only supported on the
# gpt-oss models, not Llama 3.3 -- see data/schema_notes.md / the build plan for why the planner
# and synthesizer default to different models.
PLANNER_MODEL = os.environ.get("BOSTON_QUERY_PLANNER_MODEL", "openai/gpt-oss-120b")
# Groq's hosted catalog no longer includes Llama 3.3 70B (checked live via client.models.list());
# gpt-oss-20b is the lighter sibling of the planner's gpt-oss-120b, plenty for prose synthesis.
SYNTHESIZER_MODEL = os.environ.get("BOSTON_QUERY_SYNTHESIZER_MODEL", "openai/gpt-oss-20b")
