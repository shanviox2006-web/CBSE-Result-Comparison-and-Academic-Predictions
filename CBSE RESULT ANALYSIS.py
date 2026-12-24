import os
import pandas as pd
from sqlalchemy import create_engine
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import textwrap

try:
    from google import genai
except ImportError:
    genai = None

mysql_pass = os.environ.get("MYSQL_PASS")
if not mysql_pass:
    raise RuntimeError("Set the MYSQL_PASS environment variable before running this script.")

engine = create_engine(f"mysql+pymysql://root:{mysql_pass}@localhost/edumetrics")
query1 = "SELECT `Name`, `Section`, `Percentage` FROM studentdata WHERE `Percentage` > 90 ORDER BY `Percentage` DESC;"
query2 = 'SELECT * FROM studentdata WHERE `Section` = \'A\' AND `school name` = \'Oxford Senior Secondary School\';'
query_section_b = 'SELECT * FROM studentdata WHERE `Section` = \'B\' AND `school name` = \'Oxford Senior Secondary School\';'
query_section_c = 'SELECT * FROM studentdata WHERE `Section` = \'C\' AND `school name` = \'Oxford Senior Secondary School\';'
query_section_d = 'SELECT * FROM studentdata WHERE `Section` = \'D\' AND `school name` = \'Oxford Senior Secondary School\';'
query_ver = '''
SELECT `Name`, `Section`, `English Marks`, `Optional language marks`, `Science Marks`,
       `Social Science Marks`, `Mathematics Marks`,
       `language options (hindi/sanskrit)`, `Mathematics type (Standard/Basic)`
FROM studentdata;
'''
query3 = """
SELECT `Name`, `Section`, `Percentage`
FROM studentdata
WHERE `English Marks` >= 80
    AND `Optional language marks` >= 80
    AND `Science Marks` >= 80
    AND `Social Science Marks` >= 80
    AND `Mathematics Marks` >= 80;
"""
query4 = """
SELECT `Name`, `Section`, `Percentage`
FROM studentdata
WHERE `English Marks` >= 90
    AND `Optional language marks` >= 90
    AND `Science Marks` >= 90
    AND `Social Science Marks` >= 90
    AND `Mathematics Marks` >= 90;
"""

query5 = """
SELECT `Gender`, COUNT(*) AS student_count
FROM studentdata
WHERE `Percentage` >= 90
GROUP BY `Gender`;
"""
query6="SELECT `Name`, `Section`, `Percentage` FROM studentdata WHERE `Percentage` > 80 ORDER BY `Percentage` DESC;"
query7="SELECT `Name`, `Section`, `Percentage` FROM studentdata WHERE `Percentage` > 75 ORDER BY `Percentage` DESC;"
query8="SELECT `Name`, `Section`, `Percentage` FROM studentdata WHERE `Percentage` BETWEEN 60 AND 74.9 ORDER BY `Percentage` DESC;"
query9="""
SELECT `Name`, `Section`, `Percentage`
FROM studentdata
WHERE `English Marks` >= 75
    AND `Optional language marks` >= 75
    AND `Science Marks` >= 75
    AND `Social Science Marks` >= 75
    AND `Mathematics Marks` >= 75;
"""
query9="""
SELECT COUNT(*) FROM studentdata WHERE `Percentage`>=75;
"""
query10="""
SELECT COUNT(*) FROM studentdata WHERE `Percentage`>=80;
"""
query11="""
SELECT COUNT(*) FROM studentdata WHERE `Percentage`>=90;
"""
q_school_toppers="""
SELECT `Name`,`Percentage` FROM(
SELECT `Name`,`Percentage`,DENSE_RANK() OVER (ORDER BY `Percentage` DESC) AS rnk
FROM studentdata
)t 
WHERE rnk<=5;
"""
q_school_gender_toppers="""
SELECT `Gender`,`Name`,`Percentage` FROM(
SELECT `Gender`,`Name`,`Percentage`,DENSE_RANK() OVER (PARTITION BY `Gender` ORDER BY `Percentage` DESC) AS rnk
FROM studentdata
)t 
WHERE rnk<=3 ORDER BY `Gender`,rnk;
"""
q_section_topper="""
SELECT `Section`,`Name`,`Percentage` FROM(
SELECT `Section`,`Name`,`Percentage`,DENSE_RANK() OVER (PARTITION BY `Section` ORDER BY `Percentage` DESC) AS rnk
FROM studentdata
)t 
WHERE rnk<=3 ORDER BY `Section`,rnk;
"""
q_section_gender_topper="""
SELECT `Section`,`Gender`,`Name`,`Percentage` FROM(
SELECT `Section`,`Gender`,`Name`,`Percentage`,DENSE_RANK() OVER (PARTITION BY `Section`,`Gender` ORDER BY `Percentage` DESC) AS rnk
FROM studentdata
)t 
WHERE rnk=1
ORDER BY `Section`,`Gender`;
"""


df_90 = pd.read_sql(query1, engine)
df_stats = pd.read_sql(query2, engine)
df_stats_b = pd.read_sql(query_section_b, engine)
df_stats_c = pd.read_sql(query_section_c, engine)
df_stats_d=pd.read_sql(query_section_d, engine)
df_ver = pd.read_sql(query_ver, engine)
df = df_ver.copy()

df = df.rename(columns={
    "language options (hindi/sanskrit)": "language options (Hindi/Sanskrit)",
    "Mathematics type (Standard/Basic)": "Mathematics type (Standard/Basic)"
})

df_res = pd.read_sql(query3, engine)
df_po = pd.read_sql(query4, engine)
df_gend=pd.read_sql(query5, engine)
df_80 = pd.read_sql(query6, engine)
df_75 = pd.read_sql(query7, engine)
df_60_74 = pd.read_sql(query8, engine)
df_75_plus = pd.read_sql(query9, engine)


pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
pd.set_option("display.colheader_justify", "center")

print("\n" + "=" * 60)
print("Top Performers")
print("=" * 60)
print(df_90)

print("\n" + "=" * 60)
print("Students with 80+ Marks Across All Subjects")
print("=" * 60)
print(df_res)


print("\n" + "=" * 60)
print("Students with 90+ Marks Across All Subjects")
print("=" * 60)
print(df_po)


print("\n"+"="*60)
print("Gender-wise elite student count")
print("="*60)
print(df_gend)

print("\n" + "=" * 60)
print("Students with 80+ Marks")
print("=" * 60)
print(df_80)

print("\n" + "=" * 60)
print("Students with 75+ Marks")
print("=" * 60)
print(df_75)

print("\n" + "=" * 60)
print("Students with 60-74.9 Marks")
print("=" * 60)
print(df_60_74)

print("\n" + "=" * 60)
print("Students with 75+ Marks in All Subjects")
print("=" * 60)
print(df_75_plus)
print("\n" + "=" * 60)


def get_subject_wise_topper(df_subset, marks_column, subject_name):
    if df_subset.empty:
        return {'Subject': subject_name, 'Topper Name': 'N/A', 'Marks': 0}

    valid_scores=pd.to_numeric(df_subset[marks_column],errors='coerce')
    max_marks=valid_scores.max()

    if pd.isna(max_marks):
        return{'Subject':subject_name,'Topper Name':'N/A','Marks':0}
    
    toppers = (
        df_subset.loc[valid_scores == max_marks, 'Name']
        .dropna()
        .astype(str)
        .str.title()
        .tolist()
    )
    topper_name = ", ".join(toppers) if toppers else 'N/A'
    return {'Subject': subject_name, 'Topper Name': topper_name, 'Marks': max_marks}

df_sanskrit = df[df['language options (Hindi/Sanskrit)'].str.contains('sanskrit', case=False, na=False)]
df_hindi = df[df['language options (Hindi/Sanskrit)'].str.contains('hindi', case=False, na=False)]
df_math = df[df['Mathematics type (Standard/Basic)'].str.contains('standard', case=False, na=False)]
df_basic_math = df[df['Mathematics type (Standard/Basic)'].str.contains('basic', case=False, na=False)]

exact_toppers = [
    get_subject_wise_topper(df_hindi, 'Optional language marks', 'Hindi'),
    get_subject_wise_topper(df_sanskrit, 'Optional language marks', 'Sanskrit'),
    get_subject_wise_topper(df_math, 'Mathematics Marks', 'Mathematics'),
    get_subject_wise_topper(df_basic_math, 'Mathematics Marks', 'Basic Mathematics'),
    get_subject_wise_topper(df, 'English Marks', 'English'),
    get_subject_wise_topper(df, 'Science Marks', 'Science'),
    get_subject_wise_topper(df, 'Social Science Marks', 'Social Science')
]

print("\n" + "=" * 82)
print(f"{'SUBJECT-WISE HIGHEST SCORERS':^82}")
print("="*82)
print(f"|{'SUBJECT':<24} | {'TOPPER NAME':<45} | {'MARKS':<8}|")
print("=" * 82)

for row in exact_toppers:
    wrapped_names=textwrap.wrap(row['Topper Name'],width=42) or ["N/A"]
    for idx,line in enumerate(wrapped_names):
        sub_col=row['Subject'] if idx==0 else ""
        marks_col=str(row['Marks']) if idx==0 else ""   
        print(f"|{sub_col:<24} | {line:<45} | {marks_col:<8}|")
    print("-" * 82)


def print_perfect_scorers(df):
    df_sanskrit = df[df['language options (Hindi/Sanskrit)'].str.contains('sanskrit', case=False, na=False)]
    df_hindi = df[df['language options (Hindi/Sanskrit)'].str.contains('hindi', case=False, na=False)]
    df_math = df[df['Mathematics type (Standard/Basic)'].str.contains('standard', case=False, na=False)]
    df_basic_math = df[df['Mathematics type (Standard/Basic)'].str.contains('basic', case=False, na=False)]
    
    student_centums={}
    checks=[
        (df_hindi, 'Optional language marks', 'HINDI'),
        (df_sanskrit, 'Optional language marks', 'SANSKRIT'),
        (df_math, 'Mathematics Marks', 'MATHEMATICS STANDARD'),
        (df_basic_math, 'Mathematics Marks', 'MATHEMATICS BASIC'),
        (df, 'English Marks', 'ENGLISH'),
        (df, 'Science Marks', 'SCIENCE'),
        (df, 'Social Science Marks', 'SOCIAL SCIENCE')
    ]

    for sub_df,col_name,sub_title in checks:
        scores=pd.to_numeric(sub_df[col_name],errors='coerce')
        for _,row in sub_df.loc[scores==100].iterrows():
            roll_col=next((c for c in df.columns if 'roll' in c.lower()),None)
            key=(str(row[roll_col]) if roll_col else str(row.get('Section','')),str(row['Name']).upper())
            student_centums.setdefault(key,[]).append(sub_title)
    
    print("\n"+"="*96)
    print(f"{'PERFECT SCORERS (100/100) - HALL OF THE FAME':^96}")
    print("="*96)

    if not student_centums:
        print(f"{'No 100/100 Perfect Scorers in this batch.':^96}")
        return

    sorted_winners=sorted(
        [(name,subs) for (_,name),subs in student_centums.items()],
        key=lambda x:(-len(x[1]),x[0])
    )
    for i in range(0,len(sorted_winners),4):
        batch=sorted_winners[i:i+4]
        print("".join([f"{name:^24}" for name,_ in batch]))
        print("".join([f"{('100 (x'+str(len(subs))+')' if len(subs)>1 else '100'):^24}" for _,subs in batch]))
        wrapped_cols=[textwrap.wrap(", ".join(subs),width=20) for _,subs in batch]
        max_lines=max(len(w) for w in wrapped_cols)
        for line_idx in range(max_lines):
            print("".join([f"{(w[line_idx] if line_idx<len(w) else ''):^24}" for w in wrapped_cols]))
        print("-"*96)

def print_subject_90_above_board(df_subset, marks_column, subject_name):
    print(f"\n{'='*45}")
    print(f"{subject_name.upper()}")
    print(f"{'='*45}")

    if df_subset.empty:
        print("No Student Found!")
        return
    above_90=df_subset[pd.to_numeric(df_subset[marks_column],errors='coerce')>=90].copy()
    above_90[marks_column]=pd.to_numeric(above_90[marks_column])
    above_90=above_90.sort_values(by=[marks_column,'Name'],ascending=[False,True])
    if above_90.empty:
        print("No student scored 90 or above.")
    else:
        for _,row in above_90.iterrows():
            print(f"{str(row['Name']).title():<30}{int(row[marks_column])}")
        print(f"{'-'*45}")
        print(f"Total 90+ Scorers:{len(above_90)}")


df_sanskrit = df[df['language options (Hindi/Sanskrit)'].str.contains('sanskrit', case=False, na=False)]
df_hindi = df[df['language options (Hindi/Sanskrit)'].str.contains('hindi', case=False, na=False)]
df_math = df[df['Mathematics type (Standard/Basic)'].str.contains('standard', case=False, na=False)]
df_basic_math = df[df['Mathematics type (Standard/Basic)'].str.contains('basic', case=False, na=False)]

subjects_list = [
    (df_hindi, 'Optional language marks', 'Hindi'),
    (df_sanskrit, 'Optional language marks', 'Sanskrit'),
    (df_math, 'Mathematics Marks', 'Mathematics (Standard)'),
    (df_basic_math, 'Mathematics Marks', 'Basic Mathematics'),
    (df, 'English Marks', 'English'),
    (df, 'Science Marks', 'Science'),
    (df, 'Social Science Marks', 'Social Science')
]

for sub_df, col_name, sub_title in subjects_list:
    print_subject_90_above_board(sub_df, col_name, sub_title)
print_perfect_scorers(df)

def print_distinction_summary_table(df):
    df_sanskrit = df[df['language options (Hindi/Sanskrit)'].str.contains('sanskrit', case=False, na=False)]
    df_hindi = df[df['language options (Hindi/Sanskrit)'].str.contains('hindi', case=False, na=False)]
    
    subjects_map=[
        ("ENGLISH",df,'English Marks'),
        ("MATHS",df,'Mathematics Marks'),
        ("SCIENCE",df,'Science Marks'),
        ("SOCIAL SCIENCE",df,'Social Science Marks'),
        ("SANSKRIT",df_sanskrit,'Optional language marks'),
        ("HINDI",df_hindi,'Optional language marks'),
    ]
    above_90_counts=[]
    distinction_counts=[]
    for _,sub_df,col_name in subjects_map:
        scores=pd.to_numeric(sub_df[col_name],errors='coerce')
        above_90_counts.append(int((scores>=90).sum()))
        distinction_counts.append(int((scores>=75).sum()))

    total_distinctions=sum(distinction_counts)
    print("\n"+"="*117)
    print(f"{f'Total Distinctions Scored - {total_distinctions}':^105}")
    print("="*117)

    header=f"|{'Subject':<15}|"+"".join([f" {name:^14} |" for name, _, _ in subjects_map])
    print(header)
    print("="*117)

    row_90=f"|{'90% & ABOVE':<15}|"+"".join([f" {cnt:^14} |" for cnt in above_90_counts])
    print(row_90)
    print("="*117)

    row_75=f"|{'DISTINCTIONS':<15}|"+"".join([f" {cnt:^14} |" for cnt in distinction_counts])
    print(row_75)
    print("="*117)

print_distinction_summary_table(df)

# 6. Statistical report
mean_val = df_stats["Percentage"].mean()
median_val = df_stats["Percentage"].median()
std_val = df_stats["Percentage"].std()
skewness = df_stats["Percentage"].skew()
kurtosis = df_stats["Percentage"].kurt()

mean_val_b = df_stats_b["Percentage"].mean()
median_val_b = df_stats_b["Percentage"].median()
std_val_b = df_stats_b["Percentage"].std()
skewness_b = df_stats_b["Percentage"].skew()
kurtosis_b = df_stats_b["Percentage"].kurt()

mean_val_c = df_stats_c["Percentage"].mean()
median_val_c = df_stats_c["Percentage"].median()
std_val_c = df_stats_c["Percentage"].std()
skewness_c = df_stats_c["Percentage"].skew()
kurtosis_c = df_stats_c["Percentage"].kurt()

mean_val_d = df_stats_d["Percentage"].mean()
median_val_d = df_stats_d["Percentage"].median()
std_val_d = df_stats_d["Percentage"].std()
skewness_d = df_stats_d["Percentage"].skew()
kurtosis_d = df_stats_d["Percentage"].kurt()

c_75=int(pd.read_sql(query9,engine).iloc[0,0])
c_80=int(pd.read_sql(query10,engine).iloc[0,0])
c_90=int(pd.read_sql(query11,engine).iloc[0,0])
tot=len(df)
summary=pd.DataFrame({
    'Performance Bracket':[
        '90% or Above',
        '80% or Above', 
        '75% or Above',
    ],
    'Student Count':[c_90,c_80,c_75],
    'Batch%':[
        f"{c_90/tot*100:.2f}%", 
        f"{c_80/tot*100:.2f}%", 
        f"{c_75/tot*100:.2f}%"
    ]
})

print("\n" + "=" * 68)
print(f"{'AGGREGATE PERFORMANCE SUMMARY FOR THE BATCH':^69}")
print("=" * 68)
print(f"|{'Performance Bracket':<36} | {'Student Count':^13} | {'Batch%':^10}|")
print("=" * 68)
for _, row in summary.iterrows():
    print(f"|{row['Performance Bracket']:<36} | {row['Student Count']:^13} | {row['Batch%']:^10}|")

print("=" * 68)

df_sch=pd.read_sql(q_school_toppers,engine)
print("\n"+"="*50)
print(f"{'SCHOOL OVERALL TOP 5 ACHIEVERS':^50}")
print("="*50)
for _,r in df_sch.iterrows():
    print(f"{str(r['Name']).upper():<32} | {r['Percentage']:.2f}%")
print("="*50)

df_sch_gen=pd.read_sql(q_school_gender_toppers,engine)
for gen,grp in df_sch_gen.groupby('Gender'):
    label="TOP 3 MALE ACHIEVERS" if str(gen).upper().startswith('M') else "TOP 3 FEMALE "
    print(f"\n---{label}---")
    for _,r in grp.iterrows():
        print(f"{str(r['Name']).upper():<32} | {r['Percentage']:.2f}%")

df_sec=pd.read_sql(q_section_topper,engine)
print("\n"+"="*50)
print(f"{'SECTION-WISE ACHIEVERS':^50}")
print("="*50)
for sec,grp in df_sec.groupby('Section'):
    print(f"\n>>> SECTION {str(sec).upper()} ACHIEVERS <<<")
    for _,r in grp.iterrows():
            print(f"{str(r['Name']).upper():<32} | {r['Percentage']:.2f}%")

df_sec_gen=pd.read_sql(q_section_gender_topper,engine)
print("\n"+"="*50)
print(f"{'SECTION-WISE GENDER-BASED ACHIEVERS':^50}")
print("="*50)
for gen,grp in df_sec_gen.groupby('Section'):
    print(f"\n>>> SECTION {str(gen).upper()} <<<")
    for _,r in grp.iterrows():
        tag="Boy Toppers" if str(r['Gender']).upper().startswith('M') else "Girl Toppers"
        print(f"{tag:<14}: {str(r['Name']).upper():<26} | {r['Percentage']:.2f}%")
  

print("\n" + "=" * 60)
print(" SECTION-A PERCENTAGE STATISTICAL REPORT ")
print("=" * 60)
print(f"Mean: {mean_val:.2f}%")
print(f"Median: {median_val:.2f}%")
print(f"Standard Deviation: {std_val:.2f}%")
print(f"Skewness: {skewness:.2f}")
print(f"Kurtosis: {kurtosis:.2f}")
print("=" * 60)

print("\n--- SECTION-A QUANTILES AND PERCENTILES ---")
print(df_stats["Percentage"].describe(percentiles=[0.25, 0.5, 0.75, 0.90]))
print("=" * 60)

print("\n" + "=" * 60)
print(" SECTION-B PERCENTAGE STATISTICAL REPORT ")
print("=" * 60)
print(f"Mean: {mean_val_b:.2f}%")
print(f"Median: {median_val_b:.2f}%")
print(f"Standard Deviation: {std_val_b:.2f}%")
print(f"Skewness: {skewness_b:.2f}")
print(f"Kurtosis: {kurtosis_b:.2f}")
print("=" * 60)

print("\n--- SECTION-B QUANTILES AND PERCENTILES ---")
print(df_stats_b["Percentage"].describe(percentiles=[0.25, 0.5, 0.75, 0.90]))
print("=" * 60)

print("\n" + "=" * 60)
print(" SECTION-C PERCENTAGE STATISTICAL REPORT ")
print("=" * 60)
print(f"Mean: {mean_val_c:.2f}%")
print(f"Median: {median_val_c:.2f}%")
print(f"Standard Deviation: {std_val_c:.2f}%")
print(f"Skewness: {skewness_c:.2f}")
print(f"Kurtosis: {kurtosis_c:.2f}")
print("=" * 60)


print("\n--- SECTION-C QUANTILES AND PERCENTILES ---")
print(df_stats_c["Percentage"].describe(percentiles=[0.25, 0.5, 0.75, 0.90]))
print("=" * 60)

print("\n" + "=" * 60)
print(" SECTION-D PERCENTAGE STATISTICAL REPORT ")
print("=" * 60)
print(f"Mean: {mean_val_d:.2f}%")
print(f"Median: {median_val_d:.2f}%")
print(f"Standard Deviation: {std_val_d:.2f}%")
print(f"Skewness: {skewness_d:.2f}")
print(f"Kurtosis: {kurtosis_d:.2f}")
print("=" * 60)


print("\n--- SECTION-D QUANTILES AND PERCENTILES ---")
print(df_stats_d["Percentage"].describe(percentiles=[0.25, 0.5, 0.75, 0.90]))
print("=" * 60)

# 8. Density plot
plt.figure(figsize=(8, 5))
df_stats["Percentage"].plot(
    kind="density",
    color="darkblue",
    linewidth=2.5,
    label=f"Section A (Skewness: {skewness:.2f}, Kurtosis: {kurtosis:.2f})",
)
df_stats_b["Percentage"].plot(
    kind="density",
    color="red",
    linewidth=2.5,
    label=f"Section B (Skewness: {skewness_b:.2f}, Kurtosis: {kurtosis_b:.2f})",

)

df_stats_c["Percentage"].plot(
    kind="density",
    color="darkgreen",
    linewidth=2.5,
    label=f"Section C (Skewness: {skewness_c:.2f}, Kurtosis: {kurtosis_c:.2f})",
    

 )

df_stats_d["Percentage"].plot(
    kind="density",
    color="yellow",
    linewidth=2.5,
    label=f"Section D (Skewness: {skewness_d:.2f}, Kurtosis: {kurtosis_d:.2f})",

)

plt.title("Percentage Distribution: Sections A,B,C and D", fontsize=12, fontweight="bold")
plt.xlabel("Percentage", fontsize=10)
plt.ylabel("Density", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.xlim(0,100)


mark_columns = [
    "English Marks",
    "Optional language marks",
    "Science Marks",
    "Social Science Marks",
    "Mathematics Marks",
]
mark_data = df[mark_columns].apply(pd.to_numeric, errors="coerce")
valid_marks = mark_data.dropna()

if len(valid_marks) < len(mark_data):
    print(f"\nSkipping {len(mark_data) - len(valid_marks)} students with missing marks.")

if len(valid_marks) < 2:
    raise ValueError("DBSCAN requires at least two students with complete numeric marks.")

features = pd.DataFrame({
    "Mean_Score": valid_marks.mean(axis=1),
    "Subject_Consistency_SD": valid_marks.std(axis=1)
}, index=valid_marks.index)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

results = []
eps_values = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
min_samples_values = [3, 4, 5, 8]

for eps in eps_values:
    for min_samples in min_samples_values:
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise = list(labels).count(-1)
        mask = labels != -1
        if n_clusters >= 2 and mask.sum() > n_clusters:
            score = silhouette_score(X_scaled[mask], labels[mask])
            results.append((score, eps, min_samples, n_clusters, noise, labels))

if results:
    best_score, best_eps, best_ms, best_k, best_noise, best_labels = max(results, key=lambda x: x[0])
    print(f"\nBest DBSCAN -> eps={best_eps}, min_samples={best_ms}, Clusters={best_k}, Outliers={best_noise}, Silhouette={best_score:.3f}")
else:
    best_labels = DBSCAN(eps=0.5, min_samples=3).fit_predict(X_scaled)
    print("\nUsed fallback DBSCAN parameters.")

plot_df = features.copy()
plot_df['Cluster'] = best_labels
normal_df = plot_df[plot_df['Cluster'] != -1]
outliers_df = plot_df[plot_df['Cluster'] == -1]

plt.figure(figsize=(11, 7))
if not normal_df.empty:
    palette = sns.color_palette("rainbow", n_colors=normal_df['Cluster'].nunique())
    sns.scatterplot(
        data=normal_df,
        x='Mean_Score',
        y='Subject_Consistency_SD',
        hue='Cluster',
        palette=palette,
        s=70,
        alpha=0.8,
        edgecolor='black'
    )

plt.scatter(
    outliers_df['Mean_Score'],
    outliers_df['Subject_Consistency_SD'],
    color='red',
    marker='X',
    s=130,
    label=f'Outliers/Killer-Subject Victims ({len(outliers_df)})',
    zorder=5
)

plt.title("Module 3: Student Personas & DBSCAN Outlier Detection", fontsize=14, fontweight='bold')
plt.xlabel("Overall Average Marks (%)", fontsize=12)
plt.ylabel("Subject Imbalance (Standard Deviation)", fontsize=12)
plt.legend(title="Student Groups", bbox_to_anchor=(1.02, 1), loc='upper left')
plt.grid(True, linestyle=':', alpha=0.5)
plt.xlim(0,100)
plt.axvline(90,color='grey',linestyle='--',alpha=0.5,label='90% Excellence Line')
plt.legend(loc='upper left',frameon=True)
plt.tight_layout()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)  
k_results = [] 

for k in [2, 3, 4]: 
    model = KMeans(
        n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=42     
    )     
    model.fit(X_scaled)  
    mse = model.inertia_ / len(X_scaled)     
    k_results.append(
        {"K": k, "Iterations": model.n_iter_, "MSE": mse, "SSE": model.inertia_}     
    ) 

df = pd.DataFrame(k_results) 
print("\nK-Means Performance Comparison") 
print(df.round(4)) 
plt.show()

engine.dispose()

# # 7. AI summary (safe: API key from environment only)
# api_key = os.environ.get("GEMINI_API_KEY")
# if api_key and genai is not None:
#     client = genai.Client(api_key=api_key)

#     data_summary_for_ai = f"""
# --- PROJECT DATA FOR ANALYSIS ---
# TOP PERFORMERS (ABOVE 90% OVERALL): {df_90.to_string()}
# STUDENTS WITH 80+ IN ALL SUBJECTS: {df_res.to_string()}
# STUDENTS WITH 90+ IN ALL SUBJECTS: {df_po.to_string()}
# GENDER-WISE ELITE STUDENTS COUNT:{df_gend.to_string()}
# STUDENTS WITH 80+ MARKS: {df_80.to_string()}
# STUDENTS WITH 75+ MARKS: {df_75.to_string()}
# STUDENTS WITH 60-74.9 MARKS: {df_60_74.to_string()}
# SECTION-A STATISTICAL METRICS: Mean: {mean_val:.2f}%, Median: {median_val:.2f}%, SD: {std_val:.2f}%, Skewness: {skewness:.2f}, Kurtosis: {kurtosis:.2f}
# SECTION-B STATISTICAL METRICS: Mean: {mean_val_b:.2f}%, Median: {median_val_b:.2f}%, SD: {std_val_b:.2f}%, Skewness: {skewness_b:.2f}, Kurtosis: {kurtosis_b:.2f}
# SECTION-C STATISTICAL METRICS: Mean: {mean_val_c:.2f}%, Median: {median_val_c:.2f}%, SD: {std_val_c:.2f}%, Skewness: {skewness_c:.2f}, Kurtosis: {kurtosis_c:.2f}
# SECTION-D STATISTICAL METRICS: Mean: {mean_val_d:.2f}%, Median: {median_val_d:.2f}%, SD: {std_val_d:.2f}%, Skewness: {skewness_d:.2f}, Kurtosis: {kurtosis_d:.2f}
# get_subject_wise_topper: {exact_toppers_df.to_string()}

# """

#     prompt = f"""
# You are an expert academic data scientist. Analyze the student performance data provided below.
# Provide a concise executive summary without jargon which will be understandable to even a 9th grader summarizing:
# 1. Outstanding achievements from the Top Performers list.
# 2. An analysis of the students who managed to maintain 80+ and 90+ marks across ALL subjects.
# 3. A simple, plain-English explanation of Section-A,B,C and D's performance, including what its Mean, Skewness, and Kurtosis tell us about the student cohort and compare 
#    as well as the differences between the sections.
# 4. Also explain thoroughly about quantiles and percentiles.
# 5. Compare genders using average percentage, total student count, and the number of students above 90%. Do not claim that one gender is better based on only one metric.
# 6. Provide a brief summary of the subject-wise top performers and their scores.
# 7. Provide a brief summary of the subject-wise perfect scorers and their scores.
# 8. Provide a brief summary of the students with distinction in all subjects (75+ marks in all subjects).
# 9. Provide a brief summary of the students holding first division.
# Data to analyze: {data_summary_for_ai}
# """

#     print("\n--- GENERATING AI SUMMARY REPORT... PLEASE WAIT ---")
#     try:
#         response = client.models.generate_content(
#             model="gemini-2.5-flash",
#             contents=prompt,
#         )
#         print(response.text)
#     except Exception as e:
#         print(f"\n[AI Error] Could not connect to Gemini API. Error: {e}")
#         print("[Action Required] Ensure your internet is connected or check your VPN settings.")
# else:
#     print("\n--- AI SUMMARY SKIPPED ---")
#     print("Set the GEMINI_API_KEY environment variable and install google-genai before enabling the AI summary.")
