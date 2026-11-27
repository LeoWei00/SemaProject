---q7 app_store 高评分应用的倾向支持的评价 (with rowid)

COPY (SELECT 
    DISTINCT ur.id AS user_review_rowid,
FROM user_reviews ur
JOIN playstore p ON ur.App = p.App
WHERE p.Rating >= 4.5
AND ur.Sentiment_Subjectivity IS NOT NULL 
AND ur.Translated_Review != 'nan'
AND length(ur.Translated_Review) < 255
AND CAST(ur.Sentiment_Polarity AS REAL) >0.3
) TO 'q7_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT 
    DISTINCT ur.id AS user_review_rowid,
FROM user_reviews ur
JOIN playstore p ON ur.App = p.App 
WHERE p.Rating >= 4.5
AND ur.Sentiment_Subjectivity IS NOT NULL
AND ur.Translated_Review != 'nan'
AND length(ur.Translated_Review) < 255
AND CAST(ur.Sentiment_Polarity AS REAL) >0.3
AND s'{ur.Translated_review} is a valid user review (which is a complete sentence and has informative content)'
AND s'{ur.Translated_review} is a positive user review'
AND s'{ur.Translated_Review} shows that this app is easy to use and has a good user experience') TO 'q7_label.csv' WITH (FORMAT CSV, HEADER);
