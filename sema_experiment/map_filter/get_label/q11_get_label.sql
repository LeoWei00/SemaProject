--q11 coinmarketcap 非活跃且交易数据稀疏 (with rowid)
COPY
(SELECT c.id AS coin_id
    FROM coins c JOIN historical h ON h.coin_id = c.id
    AND h.date = '2019-01-09'
    AND c.status IN ('untracked','inactive')
    AND c.description IS NOT NULL)
TO 'q11_all.csv' WITH (FORMAT CSV, HEADER);

COPY (
SELECT coin_id FROM 
(SELECT s'According to {c.description},introduce the situation of cryptocurrency circulation' AS circulation, c.id AS coin_id
    FROM coins c JOIN historical h ON h.coin_id = c.id
    AND h.date = '2019-01-09'
    AND c.status IN ('untracked','inactive')
    AND c.description IS NOT NULL)
WHERE s'{circulation} indicates cryptocurrency is under development or in testnet.'
) TO 'q11_label.csv' WITH (FORMAT CSV, HEADER);
