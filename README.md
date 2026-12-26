# StockLens — Retail Shelf Gap & Analytics Platform

Computer Vision & Analytics platform for retail shelf gap detection, stock-out tracking, and human-in-the-loop review.

**Live App:** https://stocklens-aov3vttjrfbocy8t6c6ava.streamlit.app/

## Features
- **Shelf Audit (`Audit Shelf`):** Upload retail shelf photos (`jpg`, `jpeg`, `png`), run detection, and view annotated bounding boxes + gap metrics.
- **Dual Detection Modes:**
  - `void` mode (default with `best.pt`): Detects empty shelf voids directly using your fine-tuned YOLOv8 checkpoint.
  - `coco` mode (fallback with `yolov8n.pt`): Groups detected items into horizontal rows and flags gaps using configurable row-gap sensitivity.
- **Human-in-the-Loop Review (`Review & Logs`):** Inspect audit history (`logs/shelf_audits.csv`) and update individual gap statuses (`Pending Review`, `Confirmed Out-of-Stock`, `Restocked`, `False Positive`) in `logs/gap_reviews.csv`.
- **Analytics (`Analytics`):** Tracks total audits, total flagged gaps, mean estimated gap % by aisle, reviewed precision, and review status breakdown.

## Model Weights
`best.pt` is hosted as a GitHub Release asset under tag `v1.0-weights`:
- Asset URL: `https://github.com/Cha9chalKumari/StockLens/releases/download/v1.0-weights/best.pt`
- `ShelfDetector` automatically downloads `best.pt` into `models/best.pt` when missing (with a `.part` temp file guard) and falls back to `yolov8n.pt` if unavailable.

## Project Structure
- `app/dashboard.py` — Streamlit UI (`Audit Shelf`, `Review & Logs`, `Analytics`)
- `src/detector.py` — `ShelfDetector`, GitHub Release weight fetching, and overlay rendering
- `src/logger.py` — CSV audit/review logging and safe snapshot encoding
- `models/` — Local weights directory (gitignored; `best.pt` fetched from `v1.0-weights` on demand)
- `requirements.txt` & `packages.txt` — Python and system dependencies for deployment

## Local Setup
```bash
git clone [https://github.com/Cha9chalKumari/StockLens.git](https://github.com/Cha9chalKumari/StockLens.git)
cd StockLens
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/dashboard.py


