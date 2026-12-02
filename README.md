# Food Label Intelligence

### AI-Based Packaged Food Intelligence System

An AI-powered system designed to analyze packaged food labels and provide insights into allergens, food processing levels, and nutritional quality.

## Project Overview

Packaged food products contain important information about ingredients, allergens, nutritional values, and processing methods. Understanding this information can be difficult for consumers.

This project aims to develop an AI-based solution that analyzes packaged food information and helps identify potential allergens, classify food processing levels, and predict nutrition grades.

## Key Features

- **Allergen Detection:** Identifies potential allergens from packaged food ingredient information.
- **Processing-Level Classification:** Classifies food products based on their processing level using the NOVA classification approach.
- **Nutrition Grading:** Predicts nutritional grades based on available food and nutrient information.
- **Food Label Analysis:** Processes packaged food information to generate useful insights.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Machine Learning

## Machine Learning Models

The project includes trained models for:

- Allergen prediction
- Nutrition grade prediction
- NOVA processing-level prediction

## Project Structure

```text
Food-Label-Intelligence/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── allergen_model.joblib
│   ├── grade_model.joblib
│   ├── nova_model.joblib
│   └── model_summary.json
│
├── notebooks/
│   ├── 03_eda.ipynb
│   └── 04_modeling.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│   ├── foodintel.py
│   ├── ocr.py
│   └── pipeline.py
│
├── data_collection.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tejas296004/Food-Label-Intelligence.git
```

### 2. Navigate to the project directory

```bash
cd Food-Label-Intelligence
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

## Project Outputs

The project generates insights related to:

- Potential allergens in packaged food products
- Food processing-level classification
- Predicted nutrition grades
- Food analysis and visualisation reports

## Dataset

The project uses packaged food product information for data analysis and model development.

Large raw and processed datasets are not included in this GitHub repository. Refer to the project documentation for dataset availability and access details.

## Future Enhancements

- Integration of OCR for extracting information directly from food package images.
- Improved allergen identification.
- Enhanced nutrition analysis.
- Development of a more interactive food label analysis interface.

## Author

**Tejas Paul J**

GitHub: [tejas296004](https://github.com/tejas296004)
