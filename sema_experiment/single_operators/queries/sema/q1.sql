COPY (SELECT id FROM (
    SELECT TweetID AS id, sentiment, text FROM twitter LIMIT 32768
) WHERE s'The sentiment label rules are:
- sentiment > 0 -> Positive
- sentiment = 0 -> Neutral
- sentiment < 0 -> Negative
Task: Judge whether the {sentiment} is consistent with the {text} content.') TO 'q1_result.csv' WITH (FORMAT CSV, HEADER);