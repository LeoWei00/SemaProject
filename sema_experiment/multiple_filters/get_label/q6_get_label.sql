---q6 coinmarketcap 活跃的非代币

COPY (SELECT DISTINCT coins.id AS coin_id FROM coins 
WHERE category = 'coin' AND description is NOT NULL) TO 'q6_all.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT DISTINCT coins.id AS coin_id FROM coins 
WHERE category = 'coin' AND description is NOT NULL
AND s'The {description} shows that this cryptocurrency has a big supply amount.'
AND s'The {description} indicates that this cryptocurrency is still in circulation.'
AND s'It can be inferred from the {description} that the price of this cryptocurrency is rising.') TO 'q6_label.csv' WITH (FORMAT CSV, HEADER);