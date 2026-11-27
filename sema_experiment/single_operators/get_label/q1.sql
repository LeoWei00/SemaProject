COPY (SELECT id FROM (
    SELECT TweetID AS id FROM twitter LIMIT 32768
)) TO 'q1_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT id, sentiment FROM (
    SELECT TweetID AS id, sentiment, text FROM twitter LIMIT 32768
) WHERE s'The sentiment label rules are:
- sentiment > 0 -> Positive
- sentiment = 0 -> Neutral
- sentiment < 0 -> Negative
Task: Judge whether the {sentiment} is consistent with the {text} content.') TO 'q1_label.csv' WITH (FORMAT CSV, HEADER);