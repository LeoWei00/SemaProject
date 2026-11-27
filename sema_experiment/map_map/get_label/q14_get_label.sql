COPY (SELECT movie_id, s'Classify {plot} into one of the following categories:
[Sci-Fi, Crime, Thriller, Romance, Drama, Horror, Comedy, War, Fantasy, Family, Animation, Biography, Other]
Output only the category that best fits the movie, without any other text or reasoning content.' AS category FROM
(SELECT movie_id, s'Summarize the main plot of {overview}' AS plot 
    FROM movie m
    SEMI JOIN (
        SELECT DISTINCT ml.movie_id
        FROM movie_languages ml
        JOIN "language" l ON ml.language_id = l.language_id AND l.language_name = 'English'
    ) ml ON m.movie_id = ml.movie_id AND movie_status = 'Released' AND popularity > 10 AND length(overview) < 255 AND length(overview) > 0
)
) TO 'q14_label.csv' WITH (FORMAT CSV, HEADER);