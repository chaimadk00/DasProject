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

# Lab 4 — Data Cleaning & Preprocessing (KEV Catalog)

## What this lab does

Takes the raw scraped file from lab 3 (`kev_raw.csv`) and cleans it so it's actually usable for analysis. Raw scraped data is never clean — dates are strings, columns are mixed together, there are stray characters from the HTML parser, missing values, etc. This lab fixes all of that.

Output: `kev_clean.csv`


## Input / Output

| File | Role |
|---|---|
| `kev_raw.csv` | input — raw output from lab 3 |
| `kev_clean.csv` | output — cleaned and ready for analysis |

---

## Cleaning steps

### 1. Load & inspect
Check shape, column names, and data types before touching anything.

### 2. Missing values
Only `cwes` has nulls — some CVEs just don't have a CWE assigned yet in the catalog. This is **MCAR** (Missing Completely at Random), meaning the absence of a CWE has nothing to do with the vulnerability itself. Filling with `'Unknown'` is appropriate here.

### 3. Duplicates
Check and drop any duplicate rows, then reset the index.

### 4. Strip whitespace
All string columns are stripped of leading/trailing spaces. Without this, `'Microsoft'` and `'Microsoft '` would count as different vendors when grouping.

### 5. Fix dirty CWE values
BeautifulSoup left `|` characters in some CWE fields when scraping the HTML. These get removed and extra spaces cleaned up.

### 6. Split combined columns
Two columns were packing multiple values together:
- `vendor_product` → `"Vendor | Product"` → split into `vendor` and `product`
- `vulnerability_name` → `"Short name: full description"` → split into `vuln_name` and `description`

Both original columns are dropped after splitting.

### 7. Type conversion
- `date_added` and `due_date` → converted from strings to proper **datetime** objects
- `known_ransomware` → converted from `'Known'`/`'Unknown'` strings to **boolean** (`True`/`False`)

### 8. Inconsistency check
Logical rule: `due_date` should always be after `date_added`. Any row where that's violated is flagged — it would indicate either a scraping error or bad source data.

### 9. Outlier check
IQR method applied to `date_added` (converted to int64). Flags entries outside `Q1 - 1.5×IQR` or `Q3 + 1.5×IQR`. These would be CVEs with suspiciously old or future-dated entries.

---

## Output schema: `kev_clean.csv`

| Column | Type | Description |
|---|---|---|
| `cve_id` | string | CVE identifier eg. CVE-2021-44228 |
| `vendor` | string | vendor name (split from vendor_product) |
| `product` | string | product name (split from vendor_product) |
| `vuln_name` | string | short vulnerability name |
| `description` | string | full description |
| `cwes` | string | CWE identifiers, cleaned |
| `known_ransomware` | boolean | True if used in ransomware campaigns |
| `date_added` | datetime | date added to the KEV catalog |
| `due_date` | datetime | federal remediation deadline |

---

# lab5:Titanic — Exploratory Data Analysis (EDA)

## Overview

This notebook explores the Titanic dataset to understand patterns between passenger features and survival.

The process follows a basic EDA workflow: data exploration, understanding the data, and extracting simple insights.

---

## Dataset

- File: `titanic.csv`
- 891 passengers
- Target variable: `Survived` (0 = did not survive, 1 = survived)
- About 38% of passengers survived

---

## What I did

### 1. Data overview
I loaded the dataset using pandas and checked its structure, missing values, and data types.  
I removed columns that were not useful for analysis such as PassengerId, Name, Ticket, and Cabin.

---

### 2. Survival distribution
I checked how many passengers survived and found that the dataset is slightly imbalanced, with most passengers not surviving.

---

### 3. Numerical features
I analyzed features like Age, Fare, SibSp, Parch, and Pclass.

Age and Fare are not evenly distributed and are skewed.  
Most passengers were traveling alone since SibSp and Parch are mostly zero.

---

### 4. Correlation with survival
I looked at how features are related to survival.

Fare has a positive relationship with survival, meaning higher fares tend to have higher survival rates.  
Pclass has a strong negative relationship, meaning lower class passengers had lower survival chances.  
Age shows a weak negative trend where younger passengers survived slightly more.  
SibSp and Parch have weak influence overall.

---

### 5. Relationships between features
Some features are linked with each other.  
Pclass and Fare are strongly related since higher class tickets cost more.  
SibSp and Parch are also related because families tend to travel together.  
Pclass and Age show a slight relationship where higher class passengers tend to be older.

---

### 6. Key numerical insights
Fare and Pclass are the most useful numerical features for predicting survival.  
Age has a smaller effect but still shows a weak pattern.

---

### 7. Categorical features
Sex is the strongest factor affecting survival, with females having a much higher survival rate than males.  
Pclass also shows a clear pattern where 1st class passengers survived more than 2nd and 3rd class.  
Embarked shows that passengers from Cherbourg had higher survival rates.

---

## Main conclusions

Sex is the strongest predictor of survival.

Passengers in higher classes had better chances of survival.

Higher fares are linked to higher survival probability.

Younger passengers had slightly better survival chances.

Small families performed better than solo travelers or large families.
