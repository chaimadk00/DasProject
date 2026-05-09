Lab 0: Initiation to Data Analysis with Python
Student Name: dokkar chaima
Dataset Source: Kaggle (Titanic Dataset)
1. What is the type of the Dataset?
This is a Multivariate dataset. It contains a collection of data presented in a tabular pattern where every column describes a particular variable (such as Age, Sex, or Fare) and each row corresponds to an individual passenger. It is considered multivariate because it consists of measurements acquired as a function of three or more variables.
2. What is the type of Data in it?
The Titanic dataset contains a mix of different data types:
• Numerical/Quantitative Data: Features such as Age and Fare are expressed in numbers, allowing us to perform arithmetic operations on them.
• Categorical/Qualitative Data: Features such as Sex and Survived represent characteristics or categories. In this set, Survived is a dichotomous variable because it takes exactly two values (0 for no, 1 for yes).
3. Appropriate Mathematical Operations and Statistical Methods
To analyze this dataset properly, the following methods are appropriate:
• Statistical Analysis: Using Pandas and NumPy, we can perform statistical operations to find the mean (average) or median of numerical values like Age to understand the passenger demographics.
• Correlation: We can use a correlation matrix or heatmap to see if variables are dependent on each other. For example, we can check for a positive correlation between Fare and Survival to see if those who paid more had a higher chance of moving in the same direction (surviving).
• Data Visualization: Since we have continuous numerical data (Age), Line graphs or Histograms are representative for showing distributions. For categorical data (Sex), Bar charts would be the best practice for visualization.
4. Tasks Completed
Following the Lab 0 instructions, I have performed:
• Data Manipulation: Loading the CSV and inspecting the first 10 rows using Pandas.
• Numerical Operations: Handled data arrays using NumPy.
• Matplotlib Visualization: Created a univariate scatter plot.
• Plotly Visualization: Created an interactive, browser-based histogram for data distribution
///
Lab 1 Report: Titanic Data Analysis
1. Initial Exploration
• Method: Used head(10), head(20), and head(50) to view the beginning of the dataset.
• The "Fish" Hint: Used tail() to view the last few records, ensuring the full dataset (891 rows) was loaded correctly.
2. Dataset Attributes
• Dimensions: The shape attribute confirmed 891 records, while size calculated the total elements.
• Data Types: Using dtypes, we identified a mix of int64/float64 (numeric) and object (string) columns. This confirmed that columns like "Sex" and "Name" are strings and cannot be used for mathematical calculations.
3. Statistical Summary & Error Handling
• General Stats: describe() provided a summary for all numeric columns, showing an overall survival rate of 38.4% and an average age of 29.7.
• Error Resolution: Attempting df.std() caused a TypeError: Cannot perform reduction 'std' with string dtype because of the "Name" and "Sex" columns. We resolved this by using numeric_only=True.
4. Targeted Analysis: The "Fare" Column
• Why Fare? We chose "Fare" because it is a numeric attribute required for mathematical methods like mean() and std(). Analytically, it serves as a proxy for the socio-economic status of passengers.
• Financial Insights:
    ◦ Average vs. Median: The mean (32.20)∗∗ismuchhigherthanthe∗∗median(14.45), showing the data is skewed by a few extremely expensive tickets.
    ◦ Wealth Gap: The maximum fare (512.33)∗∗andhigh∗∗standarddeviation(49.69) confirm a massive disparity between luxury and economy passengers.
    ◦ Count: The count() of 891 matches the record total, meaning there are no missing values for ticket prices.
5. Subset Analysis & Aggregation
• Method Chaining: Using df.head(50).mean(), we found the first 50 passengers had a higher survival rate (44%) and a lower average fare ($27.90) than the general population.
• Aggregation: Using agg(['min', 'mean', 'max']), we simultaneously calculated the range and average for "Fare" and "Age" to conclude the statistical exploration.

# Lab 2: Inferential Statistics — Titanic Dataset

## Overview
In this lab, I applied inferential statistics on the Titanic dataset to understand relationships and patterns between variables like fare, class, gender, and survival.

The goal was to move from simple data exploration to statistical reasoning (probability, hypothesis testing, confidence intervals, etc.).

## Dataset
- Source: Titanic dataset (891 passengers)
- Main variables used: Fare, Survived, Pclass, Sex, Age

---

## What I did in this lab

### 1. Basic Probability
- Estimated the probability of selecting a 3rd-class passenger
- Result was around 55%

### 2. Conditional Probability
- Calculated the probability of selecting two 3rd-class passengers in a row (without replacement)

### 3. Fare Distribution
- Fare is highly skewed because of a few very expensive tickets
- The distribution is not normal due to outliers

### 4. Z-Score
- Standardized the Fare column to see how each passenger compares to the average

### 5. Sample vs Population Mean
- Used a sample of size 200
- The sample mean of Fare is close to the overall mean (~32$)

### 6. Central Limit Theorem
- Showed that when sample size increases, the distribution of the mean becomes more normal
- Tested different sample sizes (1 to 100)

### 7. Confidence Intervals
- Built 95% confidence intervals for the mean Fare
- Repeated the experiment 25 times to see how often the true mean is captured

### 8. Hypothesis Testing (Z-test)
- Compared average fare of female passengers to overall average
- Result: significant difference (females paid higher fares)

### 9. T-test
- Compared 1st class fares with overall fares
- Result: strong significant difference

### 10. Chi-Square Test (Goodness of Fit)
- Checked if gender distribution is 50/50
- Result: not equal, more males than females

### 11. Chi-Square Test (Independence)
- Tested relationship between survival and passenger class
- Result: strong dependency — 1st class had higher survival rate

---

## Main Conclusion
The analysis shows that survival was strongly influenced by passenger class and fare, while gender and class distributions were not balanced on the Titanic.

 Lab 3 — Web Scraping the CISA KEV Catalog

## What this is

Scraping the CISA Known Exploited Vulnerabilities catalog using `requests` and `BeautifulSoup`, then saving everything to a CSV for the next lab.

Site: https://www.cisa.gov/known-exploited-vulnerabilities-catalog

---

## Why this dataset

The KEV catalog is maintained by the US cybersecurity agency (CISA) and lists vulnerabilities that have been confirmed as actively exploited in the real world. It's public, well-structured, and updated regularly — good practice data for a scraping lab.

---

## Libraries used

| Library | What it does here |
|---|---|
| `requests` | sends HTTP GET requests to fetch each page |
| `BeautifulSoup` | parses the HTML so we can navigate and extract fields |
| `csv` | writes the scraped data to a CSV file |
| `time` | adds a 1s delay between requests |
| `pandas` | quick sanity check at the end |

---

## How the scraper works

**Step 1 — fetch page 0**  
Send a GET request to the base URL and parse the HTML. Check for a 200 status before continuing.

**Step 2 — detect page count**  
The pagination bar has a "Last" button whose `href` is `?page=N`. Read that number and add 1 (pages are 0-indexed) to get the total.

**Step 3 — parse each page**  
Every entry is inside an `<article class="c-teaser">` element. CSS selectors pull out each field. The ransomware field needs a text search inside `<p>` tags since it's not a dedicated class.

**Step 4 — loop with delay**  
Pages 1 through N are fetched in a loop with `time.sleep(1)` between each request.

**Step 5 — write CSV**  
`csv.DictWriter` writes all rows at once. Column names come directly from the dict keys.

**Step 6 — sanity check**  
Reload with pandas and check shape + nulls.

---

## Output: `kev_raw.csv`

| Column | Description |
|---|---|
| `cve_id` | CVE identifier eg. CVE-2021-44228 |
| `vendor_product` | vendor and product name |
| `vulnerability_name` | full vulnerability description |
| `cwes` | related CWE ids (comma separated if multiple) |
| `known_ransomware` | whether it's been used in ransomware campaigns |
| `date_added` | date added to the KEV catalog |
| `due_date` | federal remediation deadline |

Around 1566+ rows depending on when you run it (CISA adds new CVEs regularly).

# Lab 4 — Data Cleaning & Preprocessing (Titanic Dataset)

## What this lab does

Even though the Titanic dataset comes from Kaggle and looks structured, it still needs serious cleaning before it's usable. This notebook goes through all the preprocessing steps — handling missing values, fixing types, engineering features, and checking for outliers.

Input: `titanic.csv`  
Output: `titanic_clean.csv`

---

## Does Kaggle data need cleaning?

Yes. Kaggle datasets are formatted (no broken encoding, consistent delimiters) but the data itself is still messy. The Titanic dataset specifically has:

| Column | Problem |
|---|---|
| `Age` | ~20% missing values |
| `Cabin` | ~77% missing — mostly useless |
| `Embarked` | 2 missing values |
| `Name` | raw strings, not a usable feature as-is |
| `Ticket` | inconsistent format, no clear meaning |
| `Survived`, `Pclass` | stored as int but are actually categories |

---

## Cleaning steps

### 1. Load & inspect
Check shape, column names, dtypes, and null counts upfront.

### 2. Missing value heatmap
Visualizing the nulls with a seaborn heatmap makes it immediately obvious where the gaps are — `Age` has scattered nulls, `Cabin` is almost entirely missing.

### 3. Drop low-value columns
- `Cabin` — 77% missing, too many gaps to impute reliably
- `PassengerId` — just a row index, carries no information
- `Ticket` — inconsistent format, no predictive value as-is

### 4. Extract titles from Name before dropping it
`Name` contains titles like Mr., Mrs., Miss., Dr. — these actually carry useful information about age and social status. Extracted into a new `Title` column, rare titles grouped into `'Rare'`, then `Name` is dropped.

### 5. Impute missing Age
Three options were considered:
- drop rows with missing age → lose 20% of the data, not worth it
- fill with global median → ignores that age varies heavily by title and class
- **fill with median grouped by Title + Pclass** → chosen — a Mr. in 3rd class has a very different expected age than a Master in 1st class

Any remaining nulls (edge case where a whole group has no age data) are filled with the global median.

### 6. Fill missing Embarked
Only 2 rows affected. Filled with the mode (`'S'` — Southampton, the most common port).

### 7. Remove duplicates
No duplicates expected in Titanic but checking anyway and resetting the index after.

### 8. Fix data types
`Survived`, `Pclass`, `Sex`, `Embarked`, and `Title` are all stored as int or object but are categorical variables. Converted to `category` dtype.

### 9. Feature engineering
Two new features added:
- **`FamilySize`** = `SibSp + Parch + 1` — total number of people in the passenger's family group (including themselves)
- **`IsAlone`** = 1 if `FamilySize == 1`, 0 otherwise — traveling alone vs with family

These tend to be more useful than `SibSp` and `Parch` separately in analysis and modeling.

### 10. Outlier check (IQR method)
Applied to `Age` and `Fare`. Outliers are flagged and visualized with boxplots but **not removed** — high Fare values are real 1st class tickets, elderly passengers are real people. Removing them would distort the analysis.

---

## Output schema: `titanic_clean.csv`

| Column | Type | Description |
|---|---|---|
| `Survived` | category | 0 = did not survive, 1 = survived |
| `Pclass` | category | passenger class (1, 2, 3) |
| `Sex` | category | male / female |
| `Age` | float | age in years (imputed where missing) |
| `SibSp` | int | number of siblings/spouses aboard |
| `Parch` | int | number of parents/children aboard |
| `Fare` | float | ticket price |
| `Embarked` | category | port of embarkation (S / C / Q) |
| `Title` | category | extracted from name (Mr, Mrs, Miss, Master, Rare) |
| `FamilySize` | int | SibSp + Parch + 1 |
| `IsAlone` | int | 1 if traveling alone, 0 otherwise |

# Lab 5 — Exploratory Data Analysis (Titanic)

## What this lab does

EDA on the cleaned Titanic dataset (`titanic_clean.csv` from lab 4). The goal is to understand the data, find patterns, and identify which features have the strongest relationship to survival — before touching any model.

---

## Dataset

- **Input:** `titanic_clean.csv` (891 rows, 11 columns — output of lab 4)
- **Target variable:** `Survived` (0 = did not survive, 1 = survived)
- **Survival rate:** ~38.4% — moderately imbalanced

---

## Analysis steps

### 1. Target variable distribution
Visualized how many passengers survived vs didn't. About 62% died, 38% survived. The imbalance isn't extreme but worth tracking — accuracy alone won't be a reliable metric in the modeling phase.

### 2. Numerical data distribution
Histograms across all numerical features:
- `Age` — roughly bell-shaped, slight right skew
- `Fare` — heavily right-skewed, long tail (high-paying 1st class tickets)
- `SibSp`, `Parch`, `FamilySize` — all concentrated near 0, most people traveled alone or in small groups

### 3. Correlation with Survived
Used a threshold of |r| > 0.1 instead of 0.5 — `Survived` is binary so raw correlations are naturally lower than with a continuous target. Features passing the threshold:

| Feature | Correlation | Direction |
|---|---|---|
| `Fare` | strongest positive | higher fare → more likely to survive |
| `IsAlone` | negative | traveling alone → less likely to survive |
| `Parch` | slight positive | having family aboard helped slightly |
| `Age` | slight negative | older passengers had marginally lower survival odds |

### 4. Pairplots
Scatter plots of each numerical feature against `Survived`. Heavy concentration at y=0 and y=1 (binary target), but trends are visible — especially with `Fare`.

### 5. Correlation after removing zero values
Re-ran correlations after filtering out zero values in each feature. `SibSp` and `Parch` show slightly different signals once solo passengers (zeros) are removed — small family groups (1–2) actually had better survival odds than very large ones.

### 6. Feature-to-feature heatmap
Key finding: `FamilySize` is heavily correlated with both `SibSp` and `Parch` (expected, since it was built from them). No need to keep all three in a model — `FamilySize` is sufficient.

### 7. Q → Q: quantitative features vs Survived
Logistic regression plots (since target is binary) on the golden features list. `Fare` shows the clearest trend. `Age` has a weak but visible negative slope. `IsAlone` shows a clear separation.

### 8. C → Q: categorical features vs Survived
Boxplots for each categorical feature against `Survived`, then a deeper survival rate bar chart per category.

**Key findings:**

| Feature | Finding |
|---|---|
| `Sex` | strongest predictor — females survived at ~74%, males at ~19% |
| `Pclass` | clear gradient — 1st class ~63%, 2nd ~47%, 3rd ~24% |
| `Embarked` | Cherbourg (`C`) passengers had the highest survival rate (~55%), likely due to more 1st class passengers boarding there |
| `Title` | Miss and Mrs survived at much higher rates than Mr — consistent with the sex finding. Master (young boys) also had elevated survival |

### 9. Distribution of categorical features
Count plots for all categorical columns. `Sex` is nearly balanced, `Embarked` is dominated by Southampton (`S`).

---

## Key takeaways going into modeling

- **`Sex`** is the most powerful single predictor
- **`Pclass`** and **`Fare`** are strongly linked (higher class = higher fare = higher survival) — watch for multicollinearity
- **`FamilySize`** covers `SibSp` and `Parch` — use it instead of both
- **`Title`** is a useful engineered feature — it captures age + sex + social status in one column
- **`IsAlone`** is a clean binary signal for solo travelers
- `Embarked` has some signal but likely a proxy for class composition at each port

---

# Lab 6 — Linear Regression Modeling (Titanic)

## What this lab does

Applies linear regression techniques to `titanic_clean.csv` to model survival probability.
Even though `Survived` is a binary variable (0 or 1), linear regression can still be applied as a **Linear Probability Model (LPM)** — the predicted values represent estimated probabilities of survival and the coefficients are directly interpretable as probability changes.

Input: `titanic_clean.csv`  
Output: trained models + evaluation metrics + comparison plots

---

## Why Linear Regression on a binary target?

The goal of this lab is to practice regression techniques — OLS, Ridge, and Lasso — and understand how regularization affects coefficients. Logistic regression is more appropriate for binary classification, but LPM using OLS is a recognized statistical approach and is widely used in econometrics for binary outcomes. The model is still useful and interpretable here.

---

## Steps

### 1. Load & Inspect
Loaded the clean dataset (891 rows, 11 columns), verified no missing values or duplicates remain.

### 2. EDA
- Scatter plots of numerical features vs `Survived` with trend lines
- Correlation heatmap
- Key finding: `Fare` has the strongest positive correlation with survival, `IsAlone` and `Pclass` are negative predictors

### 3. Encode & Prepare Features
- One-hot encoded: `Sex`, `Embarked`, `Title` (drop_first=True to avoid dummy variable trap)
- `Pclass` converted from category to int
- Dropped `SibSp` and `Parch` — `FamilySize` already captures both

Final features used: `Age`, `Fare`, `Pclass`, `FamilySize`, `IsAlone` + all encoded dummies

### 4. Split & Scale
- 80/20 train/test split with `random_state=42`
- `StandardScaler` fitted on training set only — no data leakage

### 5. OLS Linear Regression
- Fitted with `sklearn.linear_model.LinearRegression`
- Intercept ≈ baseline survival probability across the dataset

**Key coefficient interpretations:**

| Feature | Direction | Meaning |
|---|---|---|
| `Sex_male` | strong negative | being male drops survival probability the most |
| `Pclass` | negative | lower class = lower survival odds |
| `Fare` | positive | higher fare = higher survival probability |
| `IsAlone` | negative | solo travelers had lower survival odds |
| `Age` | slight negative | older passengers slightly less likely to survive |
| `Title_Mrs`, `Title_Miss` | positive | female titles → higher survival |

### 6. Evaluation

| Metric | What it measures |
|---|---|
| MAE | average absolute error in probability |
| RMSE | penalizes large errors more, same unit as target |
| R² | % of variance in Survived explained by the model |

### 7. Residual Analysis
- Residuals are roughly centered at 0 — good sign
- Two-cluster pattern in the residual scatter (because the true values are only 0 and 1) — this is expected with a binary target and a linear model

### 8. Overfitting Check
- Compared train R² vs test R² — small gap indicates the model generalizes well
- 5-fold cross-validation on training set confirmed stable performance

### 9. Regularization

**Ridge (L2, alpha=1.0):**  
Shrinks all coefficients toward 0 but keeps all features. Small difference from OLS here — the dataset isn't large enough for heavy overfitting.

**Lasso (L1, alpha=0.01):**  
Can zero out weak coefficients. Used a small alpha since the correlations with a binary target are inherently weaker. Lasso identified which features contribute the least.

**Regularization path:**  
Plotted how Lasso coefficients shrink to 0 as lambda increases — confirms which features are dropped first (weakest predictors).

---

## Results summary

| Model | MAE | RMSE | R² |
|---|---|---|---|
| OLS | ~0.33 | ~0.41 | ~0.40 |
| Ridge (a=1.0) | similar | similar | similar |
| Lasso (a=0.01) | similar | similar | similar |


