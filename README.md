# Residential Embodied Carbon Prediction Tool

A web-based tool for predicting embodied carbon emission intensity of residential buildings based on a CatBoost machine learning model.  
It supports **single prediction** (with multiple building types per project), **batch prediction** via Excel upload, and **random parameter combination analysis**.  
The tool automatically matches city-level economic tiers, grid emission factors, and climate zones using built-in Excel databases.

## Features

- **Single Prediction**  
  Manually input building parameters. After selecting province and city, the tool automatically fills:
  - Economic level
  - Provincial grid emission factor (kg CO₂e/kWh)
  - Climate type  
  Supports multiple building types per project, each with its own count, green label, height, basement floors, area, material, and prefabrication rate.  
  Results include project summary, per-building type details, bar charts comparing predictions with category averages, and **optimization recommendations** based on area, height, and material.

- **Batch Prediction**  
  Upload an Excel file (template provided) with multiple cases. Each row must contain:  
  `Case`, `Province`, `City`, `Green label`, `Building height (m)`, `Number of basement floors`, `Total building area (㎡)`, `Main building material type`, `Prefabrication rate`.  
  The tool predicts embodied carbon emission intensity for each case, returns an Excel file with results, and lists any errors (e.g., unsupported city).

- **Random Prediction**  
  Select which parameters to randomize (green label, basement floors, material type, prefabrication rate) and optionally specify ranges for building height and area with step sliders.  
  All combinations are predicted, results are shown in a table and a line chart with maximum/minimum points marked. Results can be exported to Excel.

- **History & Export**  
  The last 100 single predictions are automatically saved. Users can view detailed inputs and outputs of each historical prediction (including all building types) via a modal window.  
  History can be exported to Excel (last N predictions or all) with full details (project summary + per-building type data).

- **Optimization Suggestions**  
  For each building type in single prediction, if the predicted intensity is **below** the averages of its economic level, climate type, and building height category, a positive message is shown.  
  Otherwise, a ranked list of recommendations is provided:
  - Area advice: keep out of 15,000–20,000 m² or reduce total area
  - Height advice: keep out of 50–70 m or reduce building height
  - Material advice: for steel → include recycling phase calculation; for height < 27 m and not brick → recommend brick

## Requirements

- Python 3.8 – 3.10 (recommended)
- Packages listed in `requirements.txt` (Flask, CatBoost, pandas, openpyxl, numpy)

## Installation & Running

1. **Clone or download** this repository.
2. Place the following files in the project root directory (already provided in the repository):
   - `catboost_best.pkl` (trained CatBoost model)
   - Four Excel data files: `city.xlsx`, `climate.xlsx`, `economy.xlsx`, `grid_emission.xlsx`
3. Install dependencies (preferably in a virtual environment):
   ```bash
   pip install -r requirements.txt
4. Run the application:

Windows: double-click start.bat

Mac/Linux: open terminal, navigate to the project folder, make start.sh executable (chmod +x start.sh), then run ./start.sh

The web server will start at http://127.0.0.1:8000. Open this URL in your browser.

## File Structure
text
├── app.py                         # Flask backend application
├── templates/
│   └── index.html                 # Frontend user interface
├── catboost_best.pkl              # Trained CatBoost regression model
├── city.xlsx                      # Province – city mapping
├── climate.xlsx                   # Climate type per city
├── economy.xlsx                   # Economic level per city
├── grid_emission.xlsx             # Provincial grid emission factors (kg CO₂e/kWh)
├── requirements.txt               # Python dependencies
├── start.bat                      # Windows startup script
├── start.sh                       # Mac/Linux startup script
├── .gitignore                     # Git ignore rules (Python cache, IDE files, etc.)
└── LICENSE                        # MIT License

## Data Notes
Economic level: Based on 2025 city tier classification (First-tier, New first-tier, Second-tier, Third-tier and below).

Grid emission factors: Based on 2023 provincial data (unit: kg CO₂e/kWh).

Climate types: Following Chinese building thermal design zones (Cold, Hot-Summer and Cold-Winter, Hot-Summer and Warm-Winter, Severe Cold).
Mild climate zone and Tibet Province are not supported due to data limitations.

## License
This project is licensed under the MIT License – see the LICENSE file for details.

## Acknowledgments
CatBoost library for efficient gradient boosting.

Flask, pandas, openpyxl, Chart.js, SheetJS for building the interactive web tool.