# Machine Learning Weather Prediction – Forecasting the Future #

# Project Overview
This project implements a **supervised machine learning pipeline** to classify weather conditions using the **Kaggle Seattle Weather Dataset**.  
The work focuses on **exploratory data analysis (EDA)**, **data preprocessing**, **model comparison**, and **robust evaluation** using classical machine learning algorithms.

Rather than relying on black-box models, the project emphasizes **interpretability, reproducibility, and data-centric evaluation**, making it suitable for applied research and real-world analytics.



# Dataset
- **Source:** Kaggle–Seattle Weather Dataset  
- **Location:** Seattle, Washington, USA  
- **Description:** Daily weather observations containing meteorological variables and categorical weather labels  

# Features
- `temp_max` - Maximum daily temperature  
- `temp_min` - Minimum daily temperature  
- `wind` - Wind speed  
- `precipitation` - Daily precipitation  
- `weather` - Weather condition *(target variable)*  
- `date` - Date of observation  



# Exploratory Data Analysis (EDA)
EDA was conducted to understand the structure and behavior of the data:
- Weather category distribution analysis
- Time-series visualization of:
  - Maximum temperature
  - Wind speed
- Pairwise feature relationship analysis using Seaborn pair plots
- Categorical comparison of temperature variations across weather classes

Visualization tools used:
- `seaborn`
- `matplotlib`
- `plotly.express`



#Data Preprocessing
The following preprocessing steps were applied:
- Conversion of the `date` column to `datetime` format
- Validation of missing values and data consistency
- Encoding of categorical target variable using **Label Encoding**
- Feature scaling using **StandardScaler**
- Stratified split into training (75%) and testing (25%) sets



# Models Implemented
The following supervised learning models were trained and evaluated:
- **Logistic Regression**
- **Support Vector Machine (Linear Kernel)**
- **Gaussian Naive Bayes**



# Cross-Validation
To assess model robustness and generalization:
- **5-fold Stratified Cross-Validation** was applied
- Mean accuracy and standard deviation were reported for each model
- Cross-validation results were compared with train–test performance



#Model Evaluation
Models were evaluated using:
- Confusion matrices (visualized with heatmaps)
- Accuracy score
- Classification report (precision, recall, F1-score)
- Consolidated comparison table across all models



# Key Findings
- Feature scaling significantly improved Logistic Regression and SVM performance
- Simple, interpretable models achieved competitive results
- Cross-validation increased confidence in model stability
- Data exploration and preprocessing had a strong impact on predictive performance


# Limitations
- Temporal dependencies were not explicitly modeled
- Evaluation was limited to classical machine learning algorithms
- Non-linear decision boundaries were not explored


# Future Work
- Experiment with non-linear kernels and ensemble models
- Extend to time-series forecasting methods (e.g., ARIMA, LSTM)
- Incorporate additional meteorological or external features
- Explore explainability techniques for model interpretation


# Technologies Used
- Python  
- Pandas, NumPy  
- scikit-learn  
- Seaborn, Matplotlib  
- Plotly  



# Author
**Azize Kondago**  
M.Sc. Data Science & Analytics  



# References
- Kaggle: Seattle Weather Dataset

