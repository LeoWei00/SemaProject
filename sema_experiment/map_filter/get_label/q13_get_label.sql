--q13 movies_4 固定类型的盈利电影
COPY (SELECT movie_id FROM 
(SELECT m.movie_id AS movie_id
    FROM movie m
    SEMI JOIN (
      SELECT mg.movie_id
      FROM movie_genres mg JOIN genre g ON mg.genre_id = g.genre_id
      WHERE g.genre_name IN ('Thriller','Comedy','Western')
    ) mg ON m.movie_id = mg.movie_id
    WHERE revenue > budget
      AND length(overview) < 255
)
) TO 'q13_all.csv' WITH (FORMAT CSV, HEADER);

COPY (
SELECT movie_id FROM 
(SELECT s'Summarize the geographic and temporal background of the movie according to {overview}.' AS background, m.movie_id AS movie_id
    FROM movie m
    SEMI JOIN (
      SELECT mg.movie_id
      FROM movie_genres mg JOIN genre g ON mg.genre_id = g.genre_id
      WHERE g.genre_name IN ('Thriller','Comedy','Western')
    ) mg ON m.movie_id = mg.movie_id
    WHERE revenue > budget
      AND length(overview) < 255
 )
WHERE s'{background} indicates the story is set in modern times rather than historical periods.'
) TO 'q13_label.csv' WITH (FORMAT CSV, HEADER);