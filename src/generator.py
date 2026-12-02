from google import genai
from src.config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-3.8-flash"


def generate_answer(question, context):

    prompt = f"""
    Answer the question using only the context below.

    If the answer is not available in the context,
    say you cannot find the answer in the document.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text