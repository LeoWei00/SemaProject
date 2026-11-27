COPY (SELECT t.TweetID AS twitter_id
FROM twitter t JOIN user u
On t.UserID = u.UserID
WHERE u.Gender = 'Female'
AND t.TweetID IS NOT NULL
AND Klout > 50
AND t.Sentiment = 0.0

) TO 'q16_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT t.TweetID AS twitter_id, s'From the job posting tweet {text}, extract the specific job titles and required skills mentioned.
Return them as a comma-separated list (e.g., Software Engineer, Python, AWS, Machine Learning).
Focus on concrete job titles and technical skills. Do not return any other text or reasoning.' AS info
FROM twitter t JOIN user u
On t.UserID = u.UserID
WHERE u.Gender = 'Female'
AND t.TweetID IS NOT NULL
AND t.Sentiment = 0.0
AND Klout > 50
AND s'Tweets with content as {text} are about job postings, recruitment announcements, hiring notices, or career opportunities related to AWS or cloud computing (has contents like hiring, job opening, career opportunity, we are looking for, join our team, etc.)') TO 'q16_label.csv' WITH (FORMAT CSV, HEADER);