# CBSE-Result-Comparison-and-Academic-Predictions
End-to-end Python &amp; MySQL academic analytics and AI stream prediction pipeline
EduMetrics: Multi-School Academic Analytics & AI Stream Counsellor




EduMetrics is an end-to-end Data Engineering, Statistical Analytics, and Machine Learning pipeline designed to benchmark student academic performance across multiple CBSE schools, detect subject-specific learning outliers, and build predictive models for Class XI stream recommendations.

Data Privacy & Synthetic Data Disclaimer

Disclaimer: All student names, roll numbers, individual marks, and school-level performance metrics in this repository are 100% synthetically generated for educational, statistical modeling, and data science portfolio demonstration purposes only. Any resemblance to real individuals or actual institutional records is purely coincidental.

Key Features & Architecture


1. Relational Database & ETL Pipeline (MySQL + SQLAlchemy)

• Engineered a normalized multi-sheet synthetic dataset simulating longitudinal student records (Classes IX–XII) with realistic categorical variables (Mathematics Type, Language Options, Section, Session).
• Ingested structured data into MySQL using Board Roll Number as the primary key and secured database credentials using environment variables (os.environ).

2. Deep Statistical Profiling (SciPy + Pandas)

• Built a 650+ line modular Python pipeline (CBSE RESULT ANALYSIS.py) to evaluate section-wise and batch-wise academic distributions.
• Computes Quartiles (IQR), Skewness, and Kurtosis to identify grade inflation, subject difficulty ("killer subjects"), and distribution anomalies across batches (2022–23 & 2024–25).
• Generates automated Distinction Matrices and tie-handled Subject Topper Reports.

3. Unsupervised Machine Learning & Outlier Detection (Scikit-Learn)

• Feature Engineering: Created a Subject Imbalance Index (Standard Deviation across subjects) vs. Overall Percentage feature space.
• DBSCAN Clustering: Implemented automated hyperparameter tuning (eps=0.6, min_samples=4), achieving a 0.484 Silhouette Score to isolate high-performing students struggling with a single subject.
• K-Means Evaluation: Benchmarked cluster cohesion across K = 2, 3, 4 using Inertia (SSE) and Mean Squared Error (MSE).

Visual Insights


1. Section-Wise Score Distribution & Skewness (KDE Plot)


2. Student Personas & DBSCAN Outlier Detection


Tech Stack

• Language: Python
• Database: MySQL, SQLAlchemy
• Data Manipulation & Stats: Pandas, NumPy, SciPy
• Machine Learning: Scikit-Learn (DBSCAN, K-Means, StandardScaler, Silhouette Score)
• Visualization: Matplotlib, Seaborn
• Upcoming Deployment: Random Forest Classifier/Regressor + Streamlit Interactive Dashboard

Project Roadmap

• Synthetic multi-session dataset design & MySQL schema ingestion
• Descriptive statistical profiling (Skewness, Kurtosis, IQR) & KDE visualizations
• Unsupervised clustering (DBSCAN & K-Means) for outlier detection
• Scale dataset to 25,000+ longitudinal records across 25 regional schools
• Train Random Forest models for Class XI stream recommendation & board rank forecasting
• Deploy interactive Streamlit web dashboard with "What-If" trajectory simulator

How to Run Locally

bash
# 1. Clone the repository
git clone https://github.com/shanviox2006-web/CBSE-Result-Comparison-and-Academic-Predictions.git
cd CBSE-Result-Comparison-and-Academic-Predictions

# 2. Install dependencies
pip install pandas numpy scipy scikit-learn matplotlib seaborn sqlalchemy mysql-connector-python

# 3. Set your MySQL password environment variable
export MYSQL_PASS="your_mysql_password"

# 4. Run the analytics pipeline
python "CBSE RESULT ANALYSIS.py"
Use code with caution.
