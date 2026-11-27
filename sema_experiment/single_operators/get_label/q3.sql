COPY (SELECT iucr_no FROM IUCR) TO 'q3_all.csv' WITH (FORMAT CSV, HEADER);


COPY (SELECT iucr_no FROM IUCR 
WHERE s'The index_code label rules are:
- index_code = I -> Indexed (severe, such as murder, rape, arson, and robbery)
- index_code = N -> Non-Indexed (less serve, such as vandalism, weapons violations, and peace disturbance)
Task: Determine whether the crime''s {primary_description} and {secondary_description} indicates this crime is consisted with {index_code}') TO 'q3_label.csv' WITH (FORMAT CSV, HEADER);