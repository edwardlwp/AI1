# Image Processing & Computer Vision - Visual Damage Assessment (Prototype)

This repository contains a Python + Streamlit **offline/mocked** prototype for:
- Uploading or capturing a car image and getting **damage + priority** suggestions
- Recommending **repair shops** (mocked ratings/prices) and **official dealers** (mocked)
- Built-in **chat** for car repair/damage/OBD-II guidance (offline retrieval)
- An **OBD-II DTC** reader (offline; can optionally download a larger DTC mapping)

## Quick start

1. Install Python 3.10+
2. Create and activate a virtual environment
3. Install dependencies:
   - `pip install -r requirements.txt`
4. Prepare local data/models (runs fast, uses offline mocks by default):
   - `python scripts/setup.py --download-obd-dtc`
5. Run the app:
   - `streamlit run app.py`

## Notes

- The damage detector supports a **trained YOLO/segmentation** model when you provide training data / weights.
- If trained weights are not present, the prototype falls back to a **heuristic demo** mode so the UI still works.

