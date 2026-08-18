import os
import re
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader


BASE_DIR = Path(__file__).resolve().parent

documents = []


# ============================================================
# OCR / PDF extraction corrections
# ============================================================

replacements = {
    "PI\\/": "PM",
    "PI/": "PM",
    "PIV": "PM",
}


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    # -----------------------------------------
    # Remove website
    # -----------------------------------------

    text = text.replace(
        "www.pmfby.gov.in",
        ""
    )

    # -----------------------------------------
    # Remove PDF header/footer
    # -----------------------------------------

    text = re.sub(
        r"Operational Guidelines 2023 of PMFBY\s*\d+",
        "",
        text,
        flags=re.IGNORECASE
    )

    # -----------------------------------------
    # Remove excessive spaces
    # -----------------------------------------

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # -----------------------------------------
    # Normalize blank lines
    # -----------------------------------------

    text = re.sub(
        r"\n\s*\n+",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# LOAD ALL PDF DOCUMENTS
# ============================================================

for root, dirs, files in os.walk(BASE_DIR):

    for file in files:

        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(root, file)

        # print(f"Loading: {file}")

        loader = PyMuPDFLoader(pdf_path)

        docs = loader.load()

        scheme_name = os.path.basename(root)

        for doc in docs:

            text = doc.page_content

            # -----------------------------------------
            # OCR / PDF extraction corrections
            # -----------------------------------------

            for wrong, correct in replacements.items():

                text = text.replace(
                    wrong,
                    correct
                )

            # -----------------------------------------
            # Clean text
            # -----------------------------------------

            text = clean_text(text)

            doc.page_content = text

            # -----------------------------------------
            # Metadata
            # -----------------------------------------

            doc.metadata["scheme"] = scheme_name

            doc.metadata["file_name"] = file

            doc.metadata["source"] = file

            documents.append(doc)


# print("Total Pages:", len(documents))


