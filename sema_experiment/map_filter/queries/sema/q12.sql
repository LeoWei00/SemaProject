--q12 coinmarketcap 不依赖于其他平台，有流通，稳定供应，
COPY (
SELECT coin_id FROM 
(SELECT s'From the description {description}, extract information about the underlying technology of cryptocurrency, focusing on whether it mentions a proprietary blockchain, a native consensus mechanism, or an independent network. Provide a concise summary of these technological characteristics.' AS tech_features, 
    c.id AS coin_id
    FROM coins c JOIN historical h ON h.coin_id = c.id
    WHERE c.platform_id IS NULL AND c.description IS NOT NULL
    AND h.circulating_supply IS NOT NULL
    AND h.total_supply IS NOT NULL
    AND h.date = '2019-01-10'
    )
WHERE s'Based on the technological characteristics {tech_features}, determine whether cryptocurrency has its own independent blockchain or consensus mechanism'
) TO 'q12_result.csv' WITH (HEADER, DELIMITER ',');