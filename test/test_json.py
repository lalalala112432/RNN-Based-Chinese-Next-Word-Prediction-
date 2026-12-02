# This file is for learning how to read and write json files with pandas

import pandas as pd


dfjo = pd.DataFrame(
    # First parameter: the data itself, represented as a dictionary
    # The dictionary keys become column names, and the values are the data of each column (integer sequences generated with range)
    dict(
        A = range(1, 4),  # Column A data: [1, 2, 3] (range(1,4) does not include 4)
        B = range(4, 7),  # Column B data: [4, 5, 6]
        C = range(7, 10)  # Column C data: [7, 8, 9]
    ),

    columns = list('ABC'),  # Specify the column order as A, B, C
    # list('ABC') splits the string into a list of single characters ['A', 'B', 'C']

    index = list('xyz')  # Specify the row labels (index) of each row as x, y, z
    # list('xyz') likewise splits into ['x', 'y', 'z']
    # If not specified, 0, 1, 2 are used as the row index by default
)

print(dfjo)
# The final dfjo is a 3-row x 3-column table:
#      A  B  C
#   x  1  4  7
#   y  2  5  8
#   z  3  6  9

# Convert the DataFrame into a json file
dfjo.to_json('df.json', orient = 'records', lines = True)
# Different orient values organize the json in different ways:
#
# 'columns' (default, applies to both Series/DataFrame)
#   -> {column name: {row index: value}}
#   Example: {"A":{"x":1,"y":2,"z":3}, "B":{"x":4,"y":5,"z":6}}
#
# 'records'
#   -> [{column name: value}, {column name: value}, ...]   each row is a dictionary, forming a list (most common in front-end API data)
#   Example: [{"A":1,"B":4,"C":7}, {"A":2,"B":5,"C":8}, {"A":3,"B":6,"C":9}]
#
# 'index'
#   -> {row index: {column name: value}}   the opposite of 'columns', the outer layer is organized by row
#   Example: {"x":{"A":1,"B":4,"C":7}, "y":{"A":2,"B":5,"C":8}}
#
# 'split'
#   -> {"index": [...], "columns": [...], "data": [[...], [...]]}
#   Stores the index, column names and data separately; the structure is clear and makes it easy to restore the DataFrame
#   Example: {"index":["x","y","z"],"columns":["A","B","C"],"data":[[1,4,7],[2,5,8],[3,6,9]]}
#
# 'values'
#   -> keeps only the data itself, without row/column labels
#   Example: [[1,4,7],[2,5,8],[3,6,9]]
#
# 'table'
#   -> follows the JSON Table Schema specification, containing two parts: schema (meta information such as field types) and data
#   Example: {"schema": {...field type definitions...}, "data": [{"A":1,"B":4,"C":7,"index":"x"}, ...]}



# Explanation of the lines parameter:
#
# lines=False (default)
#   -> generates one "whole" standard JSON file/string, with all data wrapped in one big JSON structure
#   Example content: [{"A":1,"B":4,"C":7},{"A":2,"B":5,"C":8},{"A":3,"B":6,"C":9}]
#   (Note: the whole file is actually "one line", it is just logically a JSON array)
#
# lines=True
#   -> generates JSON Lines (JSONL) format: each line is an independent, complete JSON object
#      no commas are needed between lines, and there is no outermost [ ] wrapper
#   Example content:
#     {"A":1,"B":4,"C":7}
#     {"A":2,"B":5,"C":8}
#     {"A":3,"B":6,"C":9}
#
# Usage restrictions:
#   - lines=True usually requires orient='records'
#     (because only a structure where "each record is an independent dictionary" can map one line to one record)
#   - Using it with other orient values (such as 'columns', 'index') raises an error or does not behave as expected
#
# Use cases:
#   - When processing very large datasets, you can read/write line by line without loading the whole JSON into memory at once
#   - Commonly used for log files, stream data processing, big data pipelines (tools like Spark, Hadoop natively support JSONL)
#   - Together with pd.read_json('df.json', lines=True), each line can be correctly parsed back into one row of the DataFrame
