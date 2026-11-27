---q10 movies_4 已发布的固定类型电影 (with rowid)

COPY (SELECT m.movie_id AS movie_id FROM movie m
SEMI JOIN 
  (SELECT movie_id
   FROM movie_genres mg JOIN genre g ON mg.genre_id = g.genre_id
  ) mg ON m.movie_id = mg.movie_id
  AND length(overview) < 255 AND m.overview IS NOT NULL AND m.movie_status = 'Released'
) TO 'q10_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT m.movie_id AS movie_id FROM movie m
SEMI JOIN 
  (SELECT movie_id
   FROM movie_genres mg JOIN genre g ON mg.genre_id = g.genre_id
  ) mg ON m.movie_id = mg.movie_id
  AND length(overview) < 255 AND m.overview IS NOT NULL AND m.movie_status = 'Released'
WHERE s'The {overview} shows that the movie is set in the past'
AND s'The {overview} shows that the movie focuses on a central role'
AND s'The {overview} shows that the movie is based on historical events or a folk story') TO 'q10_label.csv' WITH (FORMAT CSV, HEADER);
