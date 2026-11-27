---q10 movies_4 已发布的固定类型电影
COPY (SELECT m.movie_id 
FROM (SELECT movie_id, overview, movie_status 
      FROM movie 
      SEMI JOIN 
        ( SELECT mg.movie_id 
          FROM movie_genres mg JOIN genre g 
          ON mg.genre_id = g.genre_id 
        ) mg ON movie.movie_id = mg.movie_id
      AND length(overview) < 255 AND overview IS NOT NULL AND movie_status = 'Released') m
WHERE s'The {m.overview} shows that the movie is set in the past'
AND s'The {m.overview} shows that the movie focuses on a central role'
AND s'The {m.overview} shows that the movie is based on historical events or a folk story') TO 'q10_result.csv' WITH (FORMAT CSV, HEADER);