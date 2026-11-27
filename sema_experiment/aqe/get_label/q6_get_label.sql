COPY (SELECT id AS coin_id
FROM 
    ( SELECT id, description FROM coins 
      WHERE category = 'coin'
      AND description is NOT NULL
    )
) TO 'q6_all.csv' WITH (FORMAT CSV, HEADER);


COPY (SELECT id AS coin_id
FROM 
    ( SELECT id, description FROM coins 
      WHERE category = 'coin'
      AND description is NOT NULL
    )
WHERE s'The {description} shows that this cryptocurrency has a big supply amount.'
AND s'The {description} indicates that this cryptocurrency is still in circulation.'
AND s'It can be inferred from the {description} that the price of this cryptocurrency is rising.') TO 'q6_label.csv' WITH (FORMAT CSV, HEADER);