---q8 app_store 免费应用的客观评价 (with rowid)

COPY (SELECT 
    ur.id as user_review_rowid,
FROM user_reviews ur
JOIN playstore p ON ur.App = p.App  
WHERE p.Type = 'Free'
AND ur.Sentiment_Subjectivity IS NOT NULL
AND ur.Translated_Review != 'nan'
AND length(ur.Translated_Review) < 255
AND CAST(ur.Sentiment_Subjectivity AS REAL) < 0.3
) TO 'q8_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT ur.id AS user_review_rowid FROM user_reviews ur
JOIN playstore p ON ur.App = p.App  
WHERE p.Type = 'Free'
AND ur.Sentiment_Subjectivity IS NOT NULL
AND ur.Translated_Review != 'nan'
AND length(ur.Translated_Review) < 255
AND CAST(ur.Sentiment_Subjectivity AS REAL) < 0.3
AND s'{Translated_review} is a valid user review (which is a complete sentence and has informative content)'
AND s'{Translated_review} is negative'
AND s'{Translated_Review} reports a bug or crash with this app') TO 'q8_label.csv' WITH (FORMAT CSV, HEADER);
