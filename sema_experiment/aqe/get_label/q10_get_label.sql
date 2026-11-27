COPY (SELECT movie_id
FROM (SELECT movie.movie_id, overview
      FROM movie 
      SEMI JOIN 
        ( SELECT mg.movie_id 
          FROM movie_genres mg JOIN genre g 
          ON mg.genre_id = g.genre_id 
        ) mg ON movie.movie_id = mg.movie_id
      AND length(overview) < 255 AND overview IS NOT NULL AND movie.movie_status = 'Released'
      )
) TO 'q10_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT movie_id 
FROM (SELECT movie.movie_id, overview
      FROM movie 
      SEMI JOIN 
        ( SELECT mg.movie_id 
          FROM movie_genres mg JOIN genre g 
          ON mg.genre_id = g.genre_id 
        ) mg ON movie.movie_id = mg.movie_id
      AND length(overview) < 255 AND overview IS NOT NULL AND movie.movie_status = 'Released'
      )
WHERE s'The {overview} shows that the movie is set in the past'
AND s'The {overview} shows that the movie focuses on a central role'
AND s'The {overview} shows that the movie is based on historical events or a folk story') TO 'q10_label.csv' WITH (FORMAT CSV, HEADER);