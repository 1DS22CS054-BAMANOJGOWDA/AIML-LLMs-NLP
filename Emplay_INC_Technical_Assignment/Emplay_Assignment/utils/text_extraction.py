import fitz
import re
from bs4 import BeautifulSoup
import os

def extract_from_html(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()

def extract_from_pdf(file_path):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    return re.sub(r"\s+", " ", text).strip()

def get_combined_text(folder_path):
    """Combine text from all PDFs and HTMLs in a folder."""
    combined_text = ""
    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)
        if file.endswith(".html"):
            combined_text += extract_from_html(path) + "\n"
        elif file.endswith(".pdf"):
            combined_text += extract_from_pdf(path) + "\n"
    return combined_text
