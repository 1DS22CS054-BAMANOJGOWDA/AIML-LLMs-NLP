import os
import json
import textwrap
from PyPDF2 import PdfReader
from transformers import pipeline
from openai import OpenAI

OPENAI_MODEL = "gpt-4o-mini"
FALLBACK_MODEL = "google/flan-t5-large"

FIELDS = [
    "Bid Number", "Title", "Due Date", "Bid Submission Type", "Term of Bid",
    "Pre Bid Meeting", "Installation", "Bid Bond Requirement", "Delivery Date",
    "Payment Terms", "Any Additional Documentation Required", "MFG for Registration",
    "Contract or Cooperative to use", "Model_no", "Part_no", "Product",
    "contact_info", "company_name", "Bid Summary", "Product Specification"
]


def read_all_texts(folder_path):
    """Read all PDF, HTML, TXT content from a folder."""
    text_data = ""
    for filename in os.listdir(folder_path):
        path = os.path.join(folder_path, filename)
        if filename.lower().endswith(".pdf"):
            try:
                pdf = PdfReader(path)
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    text_data += page_text + "\n"
            except Exception as e:
                print(f"⚠️ Error reading {filename}: {e}")
        elif filename.lower().endswith((".html", ".txt")):
            with open(path, "r", encoding="utf-8") as f:
                text_data += f.read() + "\n"
    return text_data.strip()


def force_json(text):
    """Try to extract JSON even if GPT gives extra words."""
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return {"raw_output": text[:2000]}  # store partial if invalid


def chunk_text(text, max_len=6000):
    """Split text into manageable chunks."""
    for i in range(0, len(text), max_len):
        yield text[i:i + max_len]


def extract_with_gpt(folder_path, output_file):
    print(f"\n📂 Processing folder: {folder_path}")
    text = read_all_texts(folder_path)
    print(f"Total characters: {len(text)}")

    client = None
    use_fallback = False

    # Try loading GPT first
    try:
        client = OpenAI()
        _ = client.models.list()
        print("✅ Connected to OpenAI API")
    except Exception as e:
        print(f"⚠️ GPT API unavailable ({e}), switching to local fallback.")
        use_fallback = True

    results = {}
    chunks = list(chunk_text(text))
    print(f"Split into {len(chunks)} chunks")

    for i, chunk in enumerate(chunks[:3]):  # Limit to first few chunks for speed
        print(f"🔹 Processing chunk {i+1}/{len(chunks)}")

        prompt = textwrap.dedent(f"""
        You are an AI RFP analyzer. Extract the following fields from this text:
        {FIELDS}

        Return ONLY valid JSON. Do not include explanations or text outside JSON.
        Text to analyze:
        {chunk[:6000]}
        """)

        try:
            if not use_fallback:
                response = client.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a strict JSON extractor."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                )
                result_text = response.choices[0].message.content
            else:
                generator = pipeline("text2text-generation", model=FALLBACK_MODEL)
                result_text = generator(prompt, max_new_tokens=400)[0]["generated_text"]
        except Exception as e:
            print(f"⚠️ Error: {e}")
            continue

        json_data = force_json(result_text)
        for k, v in json_data.items():
            if k not in results or results[k] in ["Not Available", "", None]:
                results[k] = v

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"✅ Extraction complete! Output saved to {output_file}")


if __name__ == "__main__":
    for bid in ["bid1", "bid2"]:
        extract_with_gpt(f"data/{bid}", f"output/{bid}_output.json")
