"""Target labels for P4 (decided by the PM on Nov 28, 2026). Every approach is scored with these.

- category: articleType for the 70 types with >= 50 products (97.5% of products); the rest become "Other".
- colour: the 46 colour names grouped into 14 families (target); exact-name accuracy is reported too.
- gender, usage, season: as in the data. Season is kept and reported honestly, though mostly not visible.
"""
from pathlib import Path

import pandas as pd

LABELS = Path(__file__).resolve().parent.parent / "data" / "labels.csv"
CATEGORY_MIN_PRODUCTS = 50

COLOUR_FAMILIES = {
    "Black": ["Black", "Charcoal"],
    "White": ["White", "Off White", "Cream"],
    "Grey": ["Grey", "Grey Melange", "Steel"],
    "Blue": ["Blue", "Navy Blue", "Turquoise Blue", "Teal"],
    "Green": ["Green", "Olive", "Sea Green", "Lime Green", "Fluorescent Green"],
    "Red": ["Red", "Maroon", "Burgundy"],
    "Pink": ["Pink", "Magenta", "Rose", "Peach"],
    "Purple": ["Purple", "Lavender", "Mauve"],
    "Yellow": ["Yellow", "Mustard"],
    "Orange": ["Orange", "Rust"],
    "Brown": ["Brown", "Coffee Brown", "Mushroom Brown", "Tan", "Taupe"],
    "Beige": ["Beige", "Skin", "Nude", "Khaki"],
    "Metallic": ["Silver", "Gold", "Bronze", "Copper", "Metallic"],
    "Multi": ["Multi"],
}
COLOUR_TO_FAMILY = {c: fam for fam, cs in COLOUR_FAMILIES.items() for c in cs}
TARGETS = ["category", "colour_family", "baseColour", "gender", "usage", "season"]


def load_labels(path: Path | str = LABELS) -> pd.DataFrame:
    """labels.csv plus the derived targets `category` and `colour_family`."""
    df = pd.read_csv(path)
    counts = df["articleType"].value_counts()
    keep = set(counts[counts >= CATEGORY_MIN_PRODUCTS].index)
    df["category"] = df["articleType"].where(df["articleType"].isin(keep), "Other")
    df["colour_family"] = df["baseColour"].map(COLOUR_TO_FAMILY)
    return df


if __name__ == "__main__":
    d = load_labels()
    unmapped = set(d["baseColour"].dropna()) - set(COLOUR_TO_FAMILY)
    assert not unmapped, unmapped
    print("category classes:", d["category"].nunique(), "| 'Other' share:", f"{(d.category == 'Other').mean():.1%}")
    print("colour families:", d["colour_family"].value_counts().to_dict())
