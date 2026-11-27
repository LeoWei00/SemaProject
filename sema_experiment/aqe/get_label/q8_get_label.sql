COPY (SELECT id AS id
FROM (SELECT id, Translated_Review
      FROM user_reviews ur JOIN playstore p
      ON ur.App = p.App AND p.Type = 'Free'
      AND ur.Sentiment_Subjectivity IS NOT NULL
      AND ur.Translated_Review != 'nan'
      AND length(ur.Translated_Review) < 255
      AND CAST(ur.Sentiment_Subjectivity AS REAL) < 0.3)
) TO 'q8_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT id AS id
FROM (SELECT id, Translated_Review
      FROM user_reviews ur JOIN playstore p
      ON ur.App = p.App AND p.Type = 'Free'
      AND ur.Sentiment_Subjectivity IS NOT NULL
      AND ur.Translated_Review != 'nan'
      AND length(ur.Translated_Review) < 255
      AND CAST(ur.Sentiment_Subjectivity AS REAL) < 0.3)
WHERE s'{Translated_Review} is a valid user review (which is a complete sentence and has informative content)'
AND s'{Translated_Review} is a negative or neutral user review'
AND s'{Translated_Review} reports someone has a problem with this app') TO 'q8_label.csv' WITH (FORMAT CSV, HEADER);