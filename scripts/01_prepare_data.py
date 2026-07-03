# scripts/01_prepare_data.py
import json
import os
import re

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

INPUT_FILE = os.getenv("ARXIV_INPUT_FILE", "arxiv-metadata-oai-snapshot.json")
OUTPUT_FILE = os.getenv("PREPARED_PARQUET", "data/arxiv_subset.parquet")
MAX_RECORDS = int(os.getenv("MAX_RECORDS", "10000"))
MAX_AUTHORS = int(os.getenv("MAX_AUTHORS", "10"))


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])

def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:MAX_AUTHORS]:
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last}{first}".strip())
        return ", ".join(parts)
    # Запасний варіант: сирий рядок авторів
    return clean_text(paper.get("authors", ""))


def main() -> None:
    output_dir = os.path.dirname(OUTPUT_FILE)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Читаємо датасет"):
            if len(records) >= MAX_RECORDS:
                break
            line = line.strip()
            if not line:
                continue
            paper = json.loads(line)

            abstract = clean_text(paper.get("abstract", ""))
            title = clean_text(paper.get("title", ""))

            # Пропускаємо записи без анотації або заголовка
            if not abstract or not title:
                continue

            # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
            # Беремо першу як основну
            categories_raw = paper.get("categories", "unknown")
            primary_category = categories_raw.split()[0]

            records.append({
                "id": paper["id"],
                "title": title,
                "abstract": abstract,
                "authors": format_authors(paper),
                "year": extract_year(paper),
                "category": primary_category,
            })

    df = pd.DataFrame(records)
    print(f"\nЗавантажено статей: {len(df)}")
    print("\nРозподіл за категоріями (топ-10):")
    print(df["category"].value_counts().head(10))
    print("\nРозподіл за роками:")
    print(df["year"].value_counts().sort_index().tail(10))
    print("\nПриклад запису:")
    print(df.iloc[0].to_dict())

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nЗбережено в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
