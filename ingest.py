import os
from PIL import Image
import fitz  # PyMuPDF
import docx

DATA_FOLDER = "data"


# ----------------------------
# TEXT FILE LOADER
# ----------------------------
def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ----------------------------
# PDF LOADER
# ----------------------------
def load_pdf(path):

    text = ""

    pdf = fitz.open(path)

    for page in pdf:
        text += page.get_text()

    return text


# ----------------------------
# DOCX LOADER
# ----------------------------
def load_docx(path):

    doc = docx.Document(path)

    text = "\n".join([para.text for para in doc.paragraphs])

    return text


# ----------------------------
# IMAGE LOADER
# ----------------------------
def load_image(path):

    try:
        img = Image.open(path).convert("RGB")
        return img
    except():
        return None


# ----------------------------
# MAIN DOCUMENT LOADER
# ----------------------------
def load_documents():

    documents = []

    for filename in os.listdir(DATA_FOLDER):

        path = os.path.join(DATA_FOLDER, filename)

        doc = {
            "doc_id": filename,
            "text": "",
            "image": None
        }

        ext = filename.lower().split(".")[-1]

        try:

            if ext == "txt":
                doc["text"] = load_txt(path)

            elif ext == "pdf":
                doc["text"] = load_pdf(path)

            elif ext == "docx":
                doc["text"] = load_docx(path)

            elif ext in ["png", "jpg", "jpeg", "webp"]:
                doc["image"] = load_image(path)
                doc["text"] = f"Image file: {filename}"

            else:
                print(f"⚠️ Skipping unsupported file: {filename}")
                continue

            documents.append(doc)

        except Exception as e:
            print(f"❌ Failed to process {filename}: {e}")

    print(f"✅ Loaded {len(documents)} documents")

    return documents
