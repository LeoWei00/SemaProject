--q18 英语国家用户正向高浏览量评论
COPY (SELECT t.TweetID AS twitter_id
FROM twitter t JOIN location l
On t.LocationID = l.LocationID
WHERE l.Country IN ('United States', 'Canada', 'United Kingdom')
AND Sentiment >= 3.0 AND Reach>1000
AND t.TweetID IS NOT NULL
) TO 'q18_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT t.TweetID AS twitter_id, s'From this tweet "{t.text}", extract the main topic or subject being discussed about programming or development.
Return the matching category in one of the following categories: [performance optimization, learning resources, job opportunities, technical issues, new features, other].
Output only the category that best fits the tweet, without any other text or reasoning.'
FROM twitter t JOIN location l
On t.LocationID = l.LocationID
WHERE l.Country IN ('United States', 'Canada', 'United Kingdom')
AND Sentiment >= 3.0 AND Reach>1000
AND t.TweetID IS NOT NULL
AND s'Tweet with content as {t.text} mentions amazon web services or cloud services, including specific AWS products or general cloud computing issues') TO 'q18_label.csv' WITH (FORMAT CSV, HEADER);