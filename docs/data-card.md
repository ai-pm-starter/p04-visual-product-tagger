# Data card: Fashion Product Images (Small)

Checked Nov 28, 2026 (P4-02).

| | |
|---|---|
| Source | Kaggle [paramaggarwal/fashion-product-images-small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) (Param Aggarwal, 2019) |
| Licence | **MIT**, per Kaggle's dataset API (the page doesn't show it) |
| Provenance | The description says the data was scraped from e-commerce, without naming the site. The zip's folder is called `myntradataset`, which points to the Indian fashion shop Myntra. Product photos are probably owned by that shop and the brands |
| How we use it | Non-commercial portfolio. Images stay in `data/raw/` (git-ignored) and are **not republished**; the app shows only a few sample photos with a credit. `data/labels.csv` (labels and split, no images) is committed |
| Download | `kaggle datasets download paramaggarwal/fashion-product-images-small -p data/raw --unzip` (565 MB zip). Needs a free Kaggle token in `~/.kaggle/`, never in the repo. The zip has a duplicate copy in `myntradataset/`, which was removed |

## Size
- **44,441 products** with an image (44,446 label rows; 5 have no image).
- **Images: 60 × 80 px** (some 60 × 60): tiny thumbnails on a plain white background. Mostly the product alone; some clothing photos show a model wearing it.
- `styles.csv`: 22 rows have commas in the product name and break a normal CSV parse. `scripts/prepare_data.py` recovers them, since the name is the last column.

## Columns
| Column | Classes | Missing | Notes |
|---|---|---|---|
| `masterCategory` | 7 | 0 | Apparel 21,397 · Accessories 11,274 · Footwear 9,219 · Personal Care 2,403 · then 3 tiny ones (Free Items, Sporting Goods, Home) |
| `subCategory` | 45 | 0 | Topwear 15,402 · Shoes 7,343 · Bags 3,055 · Bottomwear 2,694 · Watches 2,542 … 15 classes have < 50 products |
| `articleType` | 143 | 0 | Tshirts 7,067 · Shirts 3,217 · Casual Shoes 2,845 · Watches 2,542 · Sports Shoes 2,036 … **73 classes have < 50 products**. 70 classes with ≥ 50 cover 97.5% of products |
| `baseColour` | 46 | 15 | Black 9,728 · White 5,538 · Blue 4,918 · Brown 3,494 · Grey 2,741 … many near-duplicates: Navy Blue / Blue / Turquoise Blue, White / Off White / Cream, Grey / Grey Melange / Charcoal / Steel, Brown / Coffee Brown / Mushroom Brown / Tan |
| `gender` | 5 | 0 | Men 22,147 · Women 18,631 · Unisex 2,161 · Boys 830 · Girls 655 |
| `season` | 4 | 21 | Summer 21,472 · Fall 11,431 · Winter 8,517 · Spring 2,983 |
| `usage` | 8 | 317 | Casual 34,406 (77%) · Sports 4,025 · Ethnic 3,208 · Formal 2,345 · then 3 tiny ones |
| `year`, `productDisplayName` | | | catalogue year 2007–2019; product title (not used as input: we tag from the image only) |

## Split (`data/labels.csv`, column `split`)
70 / 15 / 15, stratified by `articleType`, seed 42: **train 31,153 · validation 6,644 · test 6,644**. Article types with fewer than 10 products go to train only. Every approach (A, B, C) is evaluated on the same test images; Gemini (C) on a fixed 200-image sample of them.

## Known gaps and risks
- **Tiny images (60 × 80).** Fine detail (fabric, small logos, exact shade) is lost. CLIP-style models expect about 224 × 224, so images are upscaled. This will hurt colour and fine-grained article types most.
- **Imbalance.** Casual is 77% of `usage`; a model that always says "Casual" already scores 77%, so accuracy alone flatters it. Report balanced accuracy too.
- **Colour labels are fine-grained and overlap** (46 names, many near-duplicates). Exact-name accuracy will be low even when a human would call the answer right.
- **Season can't really be seen** in most photos (a T-shirt sold in Fall looks the same in Summer). It reflects the catalogue, not the image. Expect low accuracy; it may be better to drop it.
- **Gender is partly invisible** too (Unisex vs Men for a watch or bag).
- **Indian-market catalogue from 2007–2019:** Kurtas, Sarees and other ethnic wear are common; Western shops will see a different mix.
- **Few lifestyle shots:** some clothing photos show a model on a white background, but there are no lifestyle or street scenes, so the tool is not tested on those.

## Decisions (PM, Nov 28, 2026)
1. **Category** for the ≥ 90% target = `articleType` for the **70 types with ≥ 50 products** (97.5% of products); the rest become "Other" (71 classes in all).
2. **Colour** for the ≥ 80% target = **14 colour families** (Black, White, Grey, Blue, Green, Red, Pink, Purple, Yellow, Orange, Brown, Beige, Metallic, Multi); exact-name accuracy (46 names) is reported too. Mapping in `app/labels.py`.
3. **Season is kept** as a predicted tag and reported honestly, even though it is mostly not visible in a photo.
