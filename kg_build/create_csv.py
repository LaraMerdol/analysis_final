#Write a code that inner join table 1 csv and table 2 csv kg_build\table1.csv and kg_build\table2.csv on model_id

import pandas as pd
# Read the two CSV files into DataFrames
table1 = pd.read_csv('kg_build/table1.csv')
table2 = pd.read_csv('kg_build/table2.csv')
# Perform an inner join on the 'model_id' column
merged_table = pd.merge(table1, table2, on='model_id', how='inner')
# Save the merged DataFrame to a new CSV file
merged_table.to_csv('kg_build/merged_table.csv', index=False)
print("Inner join completed and saved to kg_build/merged_table.csv")
