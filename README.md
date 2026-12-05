# Anomaly Detection in Mobile Network Signaling Data
Authors: Taivo Kask, Mikk Javoiš, Magnus Pikksaar

## Motivation and goal
Mobile network signaling data can contain unrealistic location changes that make trajectory reconstruction inaccurate. Detecting these anomalies normally requires analyzing multiple consecutive records.

Our goal is to investigate whether machine learning can detect unrealistic trajectory anomalies using only individual record attributes while removing as few normal records as possible.

## Repository structure
| File                | Description                                                                           |
|---------------------|---------------------------------------------------------------------------------------|
| `data/data-original.csv`   | Original dataset provided by Reach-U.                                                 |
| `data/data-labeled.csv`    | Dataset with generated anomaly labels.                                                |
| `src/detect_anomalies.py` | Rule-based trajectory anomaly detection algorithm.                                    |
| `src/geo_util.py`         | Functions for geographical distance and angle calculations.                           |
| `src/map_app.py`          | Interactive web application for visualizing cellular tower connections and anomalies. |
| `IDS2026_HW10.ipynb`  | Data preparation, model training, evaluation and visualizations.                      |
| `requirements.txt`    | Required Python libraries.                                                            |

## How to reproduce the analysis
1. Clone the repository:
```bash
git clone https://github.com/mikkjavois/data-science-project.git
cd data-science-project
```

2. Install the required libraries:
```bash
python -m pip install -r requirements.txt
```
**Tip:** Make sure to install the libraries in the same Python environment that your notebook uses. You can check which Python executable your notebook uses by running the following code in a cell:
```py
import sys
print(sys.executable)
```

3. Run the rule-based anomaly detection algorithm:
```bash
python -m src.detect_anomalies
```
This reads `data/data-original.csv`, detects trajectory anomalies and generates `data/data-labeled.csv` with two additional columns: `is_anomaly`, indicating whether a record is anomalous, and `anomaly_reason`, specifying the type of anomaly detected.

4. Open `IDS2026_HW10.ipynb` in Jupyter Notebook and run all cells from top to bottom to reproduce the data preparation, model training, evaluation and visualizations.

5. (Optional) To explore the interactive map, run:
```bash
python -m streamlit run map_app.py
```
