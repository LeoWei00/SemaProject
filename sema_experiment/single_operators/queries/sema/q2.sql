COPY (SELECT s'Classify the given {"Product Name"} into exactly one of these categories:
[Furniture, Office Supplies, Technology].
Output only the category name, with no explanations, no quotes, and no extra words.
Example:
Input1: Hon Metal Bookcases, Black Output1: Furniture
Input2: AT&T CL2909 Output2: Technology
Input3: Belkin F9S820V06 8 Outlet Surge Output: Office Supplies' AS predicted_category FROM product) TO 'q2_result.csv' WITH (FORMAT CSV, HEADER);