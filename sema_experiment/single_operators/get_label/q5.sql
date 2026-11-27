COPY (SELECT inspection_id FROM (
    SELECT distinct inspection_id,inspector_comment, fine FROM violation
    WHERE inspector_comment IS NOT NULL
      AND fine IN [100, 250, 500]
    LIMIT 16384
)) TO 'q5_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT inspection_id FROM (
    SELECT distinct inspection_id,inspector_comment, fine FROM violation
    WHERE inspector_comment IS NOT NULL
      AND fine IN [100, 250, 500]
    LIMIT 16384
)
WHERE s'The fine of more serious food safety problems will be higher.
The fine label rules are:
- fine = 100 -> Minor
- fine = 250 -> Serious
- fine = 500 -> Critical
Fine example:
1. {{inspector_comment}}: REPAIR THE DRAIN STOPPER FOR THE RIGHT COMPARTMENT OF THE 3 COMPARTMENT SINK SO THAT IT CAN BE USED TO HOLD WATER. {{fine}}: 100
2. {{inspector_comment}}: NO CHEMICAL TEST STRIPS ON PREMISES-MUST PROVIDE. SERIOUS VIOLATION 7-38-030. {{fine}}: 250
3. {{inspector_comment}}: FOUND WALK IN COOLER TEMPERATURE AT 45.3F. CRITICAL VIOLATION.7-38-005( A)  {{fine}}: 500
Task: Determine the {inspector_comment} is consistent with the {fine}. Output true or false only') TO 'q5_label.csv' WITH (FORMAT CSV, HEADER);