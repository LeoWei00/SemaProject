--q17 高影响力用户高点赞评论
COPY (SELECT t.TweetID AS twitter_id
FROM twitter t 
WHERE Sentiment < -2.5 AND Klout > 20
AND t.TweetID IS NOT NULL
) TO 'q17_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT t.TweetID AS twitter_id, s'Based on the tweet content :"{text}", identify the main type of security or privacy concern being expressed.
Classify it into one of the categories like [data breach, unauthorized access, encryption weakness, compliance violation, identity theft, service vulnerability, configuration error, monitoring concerns, other].
Output only the category that best fits the tweet, without any other text or reasoning.'
AS type FROM twitter t 
WHERE Sentiment < -2.5 AND Klout > 20
AND t.TweetID IS NOT NULL
AND s'Tweets with content as {text} discuss security concerns, privacy issues, data protection, cybersecurity threats, authentication problems, or confidentiality matters related to AWS services') TO 'q17_label.csv' WITH (FORMAT CSV, HEADER);