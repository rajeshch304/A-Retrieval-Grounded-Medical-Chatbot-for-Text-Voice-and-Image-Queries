
import argparse
import hashlib
import re
from pathlib import Path

import fitz

from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.knowledge import ensure_index, embed


# --------------------------------------------------
# 1. MEDICAL HEADINGS
# --------------------------------------------------

HEADINGS = {
    "definition",
    "purpose",
    "precaution",
    "precautions",
    "description",
    "preparation",
    "risks",
    "normal results",
    "abnormal results",
    "aftercare",
    "resources",
}


def is_heading(line):

    """
    Check whether a line is one of our known headings.
    """

    cleaned = line.strip().lower()

    # Remove punctuation at the end of the heading
    cleaned = re.sub(r"[\s:.-]+$", "", cleaned)

    return cleaned in HEADINGS


# --------------------------------------------------
# 2. EXTRACT TEXT AND SECTIONS FROM PDF
# --------------------------------------------------

def extract_sections(pdf_path):

    """
    Extract PDF text and group it under medical headings.

    Each section remembers the page where it started.
    """

    sections = []

    current_section = "Introduction"
    current_text = []
    section_start_page = 1
    occurrence = 0

    with fitz.open(pdf_path) as doc:

        for page_number, page in enumerate(doc, start=1):

            page_text = page.get_text("text")

            for line in page_text.splitlines():

                line = line.strip()

                if not line:
                    continue

                if is_heading(line):

                    # Save the previous section before starting another
                    if current_text:

                        sections.append({
                            "section": current_section,
                            "text": "\n".join(current_text),
                            "page": section_start_page,
                            "occurrence": occurrence
                        })

                    # Start the new section
                    current_section = re.sub(
                        r"[\s:.-]+$",
                        "",
                        line.strip()
                    ).title()

                    current_text = []
                    section_start_page = page_number
                    occurrence += 1

                else:

                    current_text.append(line)

    # Save the final section
    if current_text:

        sections.append({
            "section": current_section,
            "text": "\n".join(current_text),
            "page": section_start_page,
            "occurrence": occurrence
        })

    return sections


# --------------------------------------------------
# 3. RECURSIVE CHUNKING
# --------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1800,
    chunk_overlap=250,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ],
    length_function=len
)


def create_chunks(sections):

    """
    Split each section separately.

    Small sections remain intact.
    Long sections are divided into smaller chunks.
    """

    all_chunks = []

    for section_data in sections:

        section_name = section_data["section"]
        section_text = section_data["text"]

        smaller_chunks = splitter.split_text(section_text)

        for chunk_number, chunk_text in enumerate(smaller_chunks):

            if len(chunk_text.strip()) < 80:
                continue

            all_chunks.append({
                "text": chunk_text,
                "section": section_name,
                "page": section_data["page"],
                "occurrence": section_data["occurrence"],
                "chunk_number": chunk_number
            })

    return all_chunks


# --------------------------------------------------
# 4. STORE CHUNKS IN PINECONE
# --------------------------------------------------

def store_chunks(
    chunks,
    index,
    pdf_name,
    article_name,
    batch_size=50
):

    """
    Embed chunks and upload them to Pinecone in batches.
    """

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        # Extract the text from this batch
        texts = [
            item["text"]
            for item in batch
        ]

        # Convert text into 384-dimensional vectors
        embeddings = embed(texts)

        vectors_to_upload = []

        for item, vector in zip(batch, embeddings):

            # Create a unique and repeatable ID
            unique_text = (
                f"{pdf_name}:"
                f"{article_name}:"
                f"{item['occurrence']}:"
                f"{item['chunk_number']}:"
                f"{item['text']}"
            )

            vector_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            # Store original text and its information
            metadata = {
                "text": item["text"],
                "source": "Gale Encyclopedia of Medicine",
                "file": pdf_name,
                "article": article_name,
                "section": item["section"],
                "page": item["page"],
                "occurrence": item["occurrence"],
                "chunk_number": item["chunk_number"]
            }

            vectors_to_upload.append({
                "id": vector_id,
                "values": vector,
                "metadata": metadata
            })

        # Send this batch to Pinecone
        index.upsert(vectors=vectors_to_upload)

        print(
            f"Uploaded {min(start + batch_size, len(chunks))}"
            f" / {len(chunks)} chunks",
            flush=True
        )


# --------------------------------------------------
# 5. MAIN INGESTION PIPELINE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Ingest medical PDF sections into Pinecone"
    )

    parser.add_argument(
        "--pdf",
        default="data/Medical_book.pdf",
        help="Path to the medical PDF"
    )

    parser.add_argument(
        "--article",
        default="Unknown",
        help="Medical article name, if known"
    )

    args = parser.parse_args()

    pdf_path = Path(args.pdf)

    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    print("Step 1: Extracting medical sections...")

    sections = extract_sections(pdf_path)

    print(f"Found {len(sections)} section occurrences")

    for section in sections:
        print(
            f"  {section['section']} "
            f"(page {section['page']})"
        )

    print("\nStep 2: Applying recursive chunking...")

    chunks = create_chunks(sections)

    print(f"Created {len(chunks)} chunks")

    if not chunks:
        raise SystemExit(
            "No usable chunks found. Check the extracted PDF text "
            "and heading detection."
        )

    print("\nStep 3: Connecting to Pinecone...")

    index = ensure_index()

    print("\nStep 4: Creating embeddings and uploading...")

    store_chunks(
        chunks=chunks,
        index=index,
        pdf_name=pdf_path.name,
        article_name=args.article
    )

    print("\nIngestion complete!")


if __name__ == "__main__":
    main()