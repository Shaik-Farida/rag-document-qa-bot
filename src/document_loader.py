import re
from pathlib import Path
import fitz
from docx import Document


def clean_text(text: str) -> str:
    text = re.sub(r"\n\s*\n", "\n", text)
    text = re.sub(r"Page\s+\d+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_pdf(file_path: Path):
    documents = []
    pdf = fitz.open(file_path)

    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text("text")
        text = clean_text(text)

        if text:
            documents.append({
                "text": text,
                "metadata": {
                    "source": file_path.name,
                    "page": page_number
                }
            })

    return documents


def load_txt(file_path: Path):
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    text = clean_text(text)

    return [{
        "text": text,
        "metadata": {
            "source": file_path.name,
            "page": "N/A"
        }
    }]


def load_docx(file_path: Path):
    doc = Document(file_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    text = clean_text(text)

    return [{
        "text": text,
        "metadata": {
            "source": file_path.name,
            "page": "N/A"
        }
    }]


def load_documents(data_dir: Path):
    all_documents = []

    for file_path in data_dir.iterdir():
        if file_path.suffix.lower() == ".pdf":
            all_documents.extend(load_pdf(file_path))

        elif file_path.suffix.lower() == ".txt":
            all_documents.extend(load_txt(file_path))

        elif file_path.suffix.lower() == ".docx":
            all_documents.extend(load_docx(file_path))

    return all_documents