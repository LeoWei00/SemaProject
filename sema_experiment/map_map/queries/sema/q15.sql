--q15 movies_4 美国固定时间段的高评分电影，
COPY (SELECT movie_id,
s'This is a multi-label classification task. Given the {conflict}, identify what the main character is in conflict with, and classify the it in the format "character vs X", where X is one or more of: [Character, Self, Society, Nature, Technology, Machine, Supernatural, Fate, Other].
Output only X, as a comma-separated list (e.g., Self, Society).
Do not include explanations or reasoning.' AS categories
FROM (SELECT movie_id, s'Extract all conflicts from movie {overview} as one sentence.' AS conflict
    FROM movie
    SEMI JOIN
        (SELECT pc.movie_id 
         FROM production_country pc JOIN country c
         ON pc.country_id = c.country_id AND c.country_iso_code = 'US')
    pc ON movie.movie_id = pc.movie_id AND (movie.release_date BETWEEN '2000-01-01' AND '2015-12-31') AND movie.vote_average > 6.0 AND length(overview) < 255
)) TO 'q15_result.csv' WITH (FORMAT CSV, HEADER);