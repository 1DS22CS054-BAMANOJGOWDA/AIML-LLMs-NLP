import os
import json
import re
from transformers import pipeline
from PyPDF2 import PdfReader

def chunk_text(text, max_words=500):
    """Split long text into manageable 500-word chunks."""
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])

def clean_text(text):
    text = re.sub(r'Page \d+ ?\| ?\d+', '', text)
    text = re.sub(r'[\r\n\t]+', ' ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    # Remove repeated Addendum headers
    text = re.sub(r'ADDENDUM[^A-Za-z0-9]+RFP[^A-Za-z0-9]+JA[- ]?\d+', '', text, flags=re.I)
    return text.strip()


class RFPExtractor:
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.fields = [
            "Bid Number", "Title", "Due Date", "Bid Submission Type",
            "Term of Bid", "Pre Bid Meeting", "Installation", "Bid Bond Requirement",
            "Delivery Date", "Payment Terms", "Any Additional Documentation Required",
            "MFG for Registration", "Contract or Cooperative to use",
            "Model_no", "Part_no", "Product", "contact_info",
            "company_name", "Bid Summary", "Product Specification"
        ]

        print("🔹 Loading model: google/flan-t5-large ...")
        self.generator = pipeline("text2text-generation", model="google/flan-t5-large")

    def read_all_texts(self):
        """Read text from PDFs, HTML, and TXT files."""
        text_data = ""
        for file in os.listdir(self.folder_path):
            path = os.path.join(self.folder_path, file)
            if file.lower().endswith(".pdf"):
                try:
                    pdf = PdfReader(path)
                    for page in pdf.pages:
                        text_data += page.extract_text() or ""
                except Exception as e:
                    print(f"⚠️ Error reading {file}: {e}")
            elif file.lower().endswith((".html", ".txt")):
                with open(path, "r", encoding="utf-8") as f:
                    text_data += f.read()
        return clean_text(text_data)

    def extract_fields(self):
        """LLM-based extraction for each required field."""
        context = self.read_all_texts()
        results = {}

        print(f"Total characters: {len(context)}")
        chunks = list(chunk_text(context, max_words=80))
        print(f"Split into {len(chunks)} chunks")

        for field in self.fields:
            best_answer = "Not Available"
            for chunk in chunks:
                prompt = (
                    f"Extract the {field} from this RFP text. "
                    f"Return only the short value, no explanation:\n\n{chunk}"
                )
                try:
                    response = self.generator(prompt, max_new_tokens=30)[0]["generated_text"].strip()
                    # basic cleaning
                    response = re.sub(r"(?i)^(Answer:|Response:|The )", "", response).strip()
                    if 2 < len(response) < 120 and not response.lower().startswith("addendum"):
                        best_answer = response
                        break
                except Exception as e:
                    print(f"⚠️ Error extracting {field}: {e}")
                    break
            results[field] = best_answer

        return results
