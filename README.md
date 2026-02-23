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
