COPY (SELECT s'Task: Classify the given violation {description} into exactly one of these categories:
- Low Risk
- Moderate Risk
- High Risk
Example:
{{Input}}: Inadequate and inaccessible handwashing facilities {{Output}}: Moderate Risk
{{Input}}: Unclean or degraded floors walls or ceilings {{Output}}: Low Risk
{{Input}}: Unclean or unsanitary food contact surfaces {{Output}}: High Risk
Output only the risk category, with no explanations, no quotes, and no extra words.'
AS predicated_category FROM violations) TO 'q4_result.csv' WITH (FORMAT CSV, HEADER);