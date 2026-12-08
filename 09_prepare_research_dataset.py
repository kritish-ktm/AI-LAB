
import arxiv
import json
import random
import unicodedata
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

number_of_papers = 5000

base_path = Path(__file__).resolve().parent

dataset_path = base_path / "09_research_dataset.txt"
metadata_path = base_path / "09_research_metadata.json"

random.seed(42)

# ==========================================
# 2. RESEARCH CATEGORIES
# ==========================================

query = (
    "cat:cs.AI OR "
    "cat:cs.LG OR "
    "cat:cs.CL OR "
    "cat:cs.CV OR "
    "cat:cs.NE OR "
    "cat:cs.RO OR "
    "cat:stat.ML"
)

# ==========================================
# 3. CONNECT TO ARXIV
# ==========================================

client = arxiv.Client(
    page_size=100,
    delay_seconds=3.1,
    num_retries=5
)

search = arxiv.Search(
    query=query,
    max_results=number_of_papers,
    sort_by=arxiv.SortCriterion.SubmittedDate,
    sort_order=arxiv.SortOrder.Descending
)

# ==========================================
# 4. CLEAN TEXT
# ==========================================

def clean_text(text):

    text = unicodedata.normalize("NFKC", text)

    # Remove unnecessary whitespace
    text = " ".join(text.split())

    return text

# ==========================================
# 5. DOWNLOAD RESEARCH PAPERS
# ==========================================

papers = []
seen = set()

print("AI Lab - ResearchGPT Dataset")
print("Connecting to arXiv...")
print("Downloading research abstracts...\n")

for result in client.results(search):

    paper_id = result.get_short_id()

    title = clean_text(result.title)
    abstract = clean_text(result.summary)

    # Skip empty or duplicate abstracts
    if not abstract or abstract in seen:
        continue

    seen.add(abstract)

    paper = {
        "id": paper_id,
        "title": title,
        "abstract": abstract,
        "categories": result.categories,
        "published": result.published.isoformat(),
        "url": result.entry_id
    }

    papers.append(paper)

    if len(papers) % 100 == 0:

        print(
            f"Collected {len(papers)} "
            f"research papers",
            flush=True
        )

if len(papers) < 10:
    raise RuntimeError(
        "Not enough research papers downloaded."
    )

# ==========================================
# 6. SHUFFLE DATASET
# ==========================================

random.shuffle(papers)

# ==========================================
# 7. PREPARE TRAINING TEXT
# ==========================================

documents = []

for paper in papers:

    document = (
        f"Title: {paper['title']}\n"
        f"Abstract: {paper['abstract']}\n"
        f"---"
    )

    documents.append(document)

full_text = "\n\n".join(documents)

# ==========================================
# 8. SAVE TEXT DATASET
# ==========================================

dataset_path.write_text(
    full_text,
    encoding="utf-8"
)

# ==========================================
# 9. SAVE ORIGINAL METADATA
# ==========================================

metadata_path.write_text(
    json.dumps(
        papers,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# ==========================================
# 10. DISPLAY DATASET INFORMATION
# ==========================================

print("\nDataset prepared successfully!")

print("Research papers:", len(papers))
print("Characters:", f"{len(full_text):,}")
print("Words:", f"{len(full_text.split()):,}")
print("Unique characters:", len(set(full_text)))

print(
    f"Dataset size: "
    f"{dataset_path.stat().st_size / 1024**2:.2f} MB"
)

print("\nTraining dataset:", dataset_path)
print("Metadata file:", metadata_path)

print("\nDataset preview:")
print("=" * 60)
print(full_text[:2000])
print("=" * 60)

print(
    "\nThank you to arXiv for use of "
    "its open access interoperability."
)
