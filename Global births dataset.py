from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# from matplotlib.ticker import MaxNLocator

path = Path('C:/Users/Oluwatoyin Atoloye/PythonForDataScience/data/births.csv')
df = pd.read_csv(path) 

print(df)
print(df.head())
print(df.tail())
print(df.info())
print(df.describe())
print(df.columns)
print(df['gender'])
print(df.isnull)
print(df.max())
print(df.min())


print(df['births'].sum()) # From the 'births' column, we are summing all the values to get the total number of births from 1969 to 2008.
print(df['births'].mean()) # From the 'births' column, we are calculating the average number of births per year from 1969 to 2008.
print(df['births'].std())  # From the 'births' column, we are calculating the standard deviation of the number of births per year from 1969 to 2008.

print(df['births'].min()) # From the 'births' column, we are finding the minimum number of births in a year from 1969 to 2008.
print(df['births'].max()) # From the 'births' column, we are finding the maximum number of births in a year from 1969 to 2008.
print(df['births'].median()) # From the 'births' column, we are calculating the median number of births per year from 1969 to 2008.
print(df['gender'].value_counts()) # From the 'gender' column, we are counting the number of occurrences of each unique value (e.g., 'M' for male and 'F' for female) to see the distribution of genders in the dataset.
print(df['births'].value_counts()) # From the 'births' column, we are counting the number of occurrences of each unique value to see the distribution of birth counts in the dataset.
print(df['births'].unique()) # From the 'births' column, we are retrieving the unique values to see the different birth counts that occur in the dataset.
print(df['births'].nunique()) # From the 'births' column, we are counting the number of unique values to see how many different birth counts there are in the dataset.
print(df['births'].idxmax()) # From the 'births' column, we are finding the index of the maximum value to identify the year with the highest number of births in the dataset.
print(df['births'].idxmin()) # From the 'births' column, we are finding the index of the minimum value to identify the year with the lowest number of births in the dataset.


print(df[df['births'] == df['births'].max()]) # From the 'births' column, we are filtering the DataFrame to find the row(s) where the number of births is equal to the maximum value, which will give us the year(s) with the highest number of births in the dataset.  
print(df[df['births'] == df['births'].min()]) # From the 'births' column, we are filtering the DataFrame to find the row(s) where the number of births is equal to the minimum value, which will give us the year(s) with the lowest number of births in the dataset.   



copy2 = df.copy() # To create a copy of the original DataFrame 'df' and assign it to a new variable 'copy2', allowing us to work with the copied DataFrame without modifying the original data.
print(copy2)


# Keep only the years that contain true daily records
year_before_1989 = copy2[copy2['year'] < 1989 ].copy() # To filter the DataFrame to include only the years before 1989, which have true daily records.
print(year_before_1989)
print(year_before_1989['births'].sum())

day_data = year_before_1989[year_before_1989['day'] != 99] # To filter out the rows where the 'day' column has a value of 99, which indicates missing or invalid day data in the dataset.
print(day_data) 
# To calculate the sum of births before year 1989
print(day_data['births'].sum()) # To calculate the sum of all numeric columns in the 'day_data' DataFrame, which will give us the total number of births and other relevant statistics for the years before 1989 with valid daily records.


# To create a datetime column in the right date standard while storing temporary in a day column after dropping the days with 99
# The second month in year 1969 is not a leap year but the dataset has an entry for day 29 hence the use of coerce to convert it to not a time
temporary_date = pd.to_datetime(day_data[['year', 'month', 'day']], errors='coerce') # TO create a temporary date column, converting invalid dates into NaT
day_data['day'] = temporary_date # To assign the newly created datetime column back to the 'day' column in the DataFrame, replacing the original 'day' values with proper datetime objects for better date handling and analysis.
print(day_data) # To display the updated 'day_data' DataFrame, which now includes the new datetime values in the 'day' column, allowing us to see the changes and verify that the date conversion was successful.
print(day_data.info()) # To display the summary information of the 'day_data' DataFrame, which will show the data types of each column, including the updated 'day' column with datetime objects, and help us understand the structure of the DataFrame after the date conversion.
print(day_data['day'].isnull().sum()) # To count the number of null values in the 'day' column of the 'day_data' DataFrame, which will indicate how many invalid dates were converted to NaT during the date conversion process.


# To drop the invalid datetime in the day column by assigning it to a new varaible.
new_day_data = day_data.dropna(subset=['day']) # To create a new DataFrame called 'new_day_data' by dropping any rows from the 'day_data' DataFrame that contain null values in the 'day' column, ensuring that we only keep rows with valid date information for further analysis.
print(new_day_data) # To display the 'new_day_data' DataFrame, which now contains only rows with valid date information in the 'day' column, allowing us to work with a cleaner dataset for analysis.
print(new_day_data['births'].sum()) # To calculate the sum of the 'births' column in the 'new_day_data' DataFrame, which will give us the total number of births for the valid daily records after removing rows with null values in the 'day' column.
print(new_day_data.info()) # To display the summary information of the 'new_day_data' DataFrame, which will show the data types of each column and confirm that the 'day' column no longer contains null values, providing insights into the structure of the cleaned dataset.


# To calculate the difference between the total number of births in the original 'day_data' DataFrame and the total number of births in the 'new_day_data' DataFrame, which will give us the number of births that were lost due to dropping rows with null values in the 'day' column.
births_days_diff = day_data['births'].sum() - new_day_data['births'].sum()
print(births_days_diff)

# To calculate the sum of births by gender before year 1989 after dropping invalid day column
print(new_day_data.groupby('gender')['births'].sum()) # To get the nummber of birth by gender in the dataset
print(new_day_data['births'].describe())
print(new_day_data[new_day_data['births'] == new_day_data['births'].max()]) # index 14711,  year1988, month7,  date1988-07-07, gender M has the 'highest' births (6527) from 1969 t0 1988
print(new_day_data[new_day_data['births'] == new_day_data['births'].min()]) # index 3309,  year1973, month4,  date1988-04-29, gender F has the 'lowest' births (3249) from 1969 t0 1988
new_day_data['year'] = new_day_data['year'].astype(int)
print(new_day_data)

# Group by both year and gender
yearly_gender_totals = new_day_data.groupby(['year', 'gender'])['births'].sum().reset_index()
print(yearly_gender_totals) 


# Graph presentation of valid day births from 1969 to 1988
plt.figure(figsize=(10,6))
sns.set_theme(style='whitegrid')

# 3. Create the line plot
sns.lineplot(
    data=yearly_gender_totals, 
    x='year', 
    y='births', 
    hue='gender', 
    marker='o',
    linewidth=2.5
)
# 4. Add clear titles and labels
plt.title('Annual Birth Trends by Gender from 1969 to 1988', fontsize=14, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Total Births (in Millions)', fontsize=12)
# Force the x-axis to show ticks every 2 years as clean integers
plt.xticks(range(1968, 1990, 2))
# 4. Add data labels to each point
for index, row in yearly_gender_totals.iterrows():
    # Format the birth number into millions with 2 decimals (e.g., 1.85M)
    label_text = f"{row['births'] / 1_000_000:.2f}M"
    # Adjust position slightly depending on gender to prevent overlap
    v_offset = 12000 if row['gender'] == 'M' else -18000
    v_align = 'bottom' if row['gender'] == 'M' else 'top'
    plt.text(
        x=row['year'], 
        y=row['births'] + v_offset, 
        s=label_text, 
        color='black', 
        fontsize=8, 
        horizontalalignment='center',
        verticalalignment=v_align
    )
# Display the graph
plt.tight_layout()
plt.show()


'''This is a classic trait of this specific historical births dataset. 
Starting exactly in 1989, the data collection agency (the CDC/NCHS) stopped releasing daily birth records to protect individual privacy. 
Instead, they switched entirely to reporting monthly aggregates.'''

# Calculation of births from 1989 to 2008
# Keep only the years that contain monthly aggregates
year_after_1988 = copy2[copy2['year'] >= 1989 ].copy() # To filter the DataFrame to include only the years after 1989, which do not have true daily records and instead contain monthly aggregates, allowing us to see the difference in data collection before and after 1989.
print(year_after_1988)

print(year_after_1988['births'].sum())
print(year_after_1988[year_after_1988['births'] == year_after_1988['births'].max()]) # index 15514,  year2007, month8, gender M has the 'highest' births (199622) from 1989 t0 2008
print(year_after_1988[year_after_1988['births'] == year_after_1988['births'].min()]) # index 15261,  year1997, month2,  gender F has the 'lowest' births (142259) from 1989 t0 2008
print(year_after_1988.info())
print(year_after_1988.describe())

yearly_birth_group_1989 = year_after_1988.groupby(['year', 'gender'])['births'].sum().reset_index()
print(yearly_birth_group_1989)



# Graph presentation of valid day births from 1969 to 1988
plt.figure(figsize=(10,6))
sns.set_theme(style='whitegrid')

# 3. Create the line plot
sns.lineplot(
    data=yearly_birth_group_1989, 
    x='year', 
    y='births', 
    hue='gender', 
    marker='o',
    linewidth=2.5,
    palette=['#1f77b4', '#ff7f0e']
)
# 4. Add clear titles and labels

for index, row in yearly_birth_group_1989.iterrows():
    label_text = f"{row['births'] / 1_000_000:.2f}M"
    
    # Large offsets to actually move the labels cleanly above/below the 2-million line markers
    v_offset = 5000 if row['gender'] == 'M' else -9000
    v_align = 'bottom' if row['gender'] == 'M' else 'top'
    
    plt.text(
        x=row['year'], 
        y=row['births'] + v_offset, 
        s=label_text, 
        color='black', 
        fontsize=8.5, 
        horizontalalignment='center',
        verticalalignment=v_align,
        weight='semibold'
    )

# 5. FIX: Match the X-axis ticks exactly to your data range (1989 to 2008)
plt.xticks(range(1989, 2010, 2))
plt.xlim(1988, 2009) # Crops out the big empty gap on the left

# 6. Titles and Clean Labels
plt.title('Annual Birth Trends by Gender from 1989 to 2008', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Year', fontsize=12, labelpad=10)
plt.ylabel('Total Births (in Millions)', fontsize=12, labelpad=10)

# Clean up Y-axis formatting to match millions style
plt.gca().get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x/1e6:.2f}M"))

# 7. Show the polished plot
plt.tight_layout()
plt.show()


monthly_birth_group_1989 = year_after_1988.groupby(['month', 'gender'])['births'].mean().reset_index()
print(monthly_birth_group_1989)

# Graph presentation of valid day births from 1969 to 1988
plt.figure(figsize=(10,6))
sns.set_theme(style='whitegrid')
# 3. Create the line plot
sns.lineplot(
    data=monthly_birth_group_1989, 
    x='month', 
    y='births', 
    hue='gender', 
    marker='o',
    linewidth=2.5,
    palette=['#1f77b4', '#ff7f0e']
)
for index, row in monthly_birth_group_1989.iterrows():
    # Format text cleanly (e.g., 165K)
    label_text = f"{row['births'] / 1_000:.0f}K"
    # Scale down the offset since individual monthly figures sit around 160,000
    v_offset = 1200 if row['gender'] == 'M' else -1000
    v_align = 'bottom' if row['gender'] == 'M' else 'top'
    
    plt.text(
        x=row['month'],  # <--- Matches the X-axis exactly
        y=row['births'] + v_offset, 
        s=label_text, 
        color='black', 
        fontsize=8.5, 
        horizontalalignment='center',
        verticalalignment=v_align,
        weight='semibold'
    )
5. # FIX: Label the X-axis with actual month names instead of numbers
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
plt.xticks(range(1, 13), month_names)
plt.xlim(0.5, 12.5) # Clips the empty space on the edges perfectly
# 6. Titles and Clean Labels
plt.title('Average Monthly Birth Trends by Gender (1989-2008)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Calendar Month', fontsize=12, labelpad=10)
plt.ylabel('Average Births', fontsize=12, labelpad=10)
# Format Y-axis to show clear thousands (e.g., 160,000)
plt.gca().get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:,.0f}"))
# 7. Show the polished plot
plt.tight_layout()
plt.show()



# The difference between the birth before 1989 and after 1988
birth_diff = year_after_1988['births'].sum() - year_before_1989['births'].sum() 
print(birth_diff) # The difference between total births from the dataset

birth_diff2 = year_after_1988['births'].sum() - new_day_data['births'].sum()
print(birth_diff2) # The difference between total births after filtering out the inrelevant day column before year 1989 from the dataset

print(copy2['births'].sum())

