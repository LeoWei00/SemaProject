--q20 机构合作发表的
COPY (SELECT p.id AS id
FROM paper p 
JOIN Conference c ON p.ConferenceId = c.Id
SEMI JOIN (
SELECT DISTINCT pa.PaperId
  FROM PaperAuthor pa
  WHERE pa.AuthorId IS NOT NULL
    AND (LOWER(COALESCE(pa.Affiliation,'')) LIKE '%institute%'
    OR LOWER(pa.Affiliation) LIKE '%laboratory%'
    OR LOWER(pa.Affiliation) LIKE '%research center%')
) filtered_papers
ON p.Id = filtered_papers.PaperId
AND p.Keyword IS NOT NULL
AND length(p.Keyword) > 0
) TO 'q20_all_ids.csv' WITH (FORMAT CSV, HEADER);


COPY (SELECT p.id AS id
FROM paper p 
JOIN Conference c ON p.ConferenceId = c.Id
SEMI JOIN (
SELECT DISTINCT pa.PaperId
  FROM PaperAuthor pa
  WHERE pa.AuthorId IS NOT NULL
    AND (LOWER(COALESCE(pa.Affiliation,'')) LIKE '%institute%'
    OR LOWER(pa.Affiliation) LIKE '%laboratory%'
    OR LOWER(pa.Affiliation) LIKE '%research center%')
) filtered_papers
ON p.Id = filtered_papers.PaperId
AND p.Keyword IS NOT NULL
AND length(p.Keyword) > 0
WHERE s'Determine whether the paper with keyword as {Keyword} is related to interdisciplinary methods.'
) TO 'q20_filtered_ids.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT ConferenceId, string_agg(Keyword, ',') AS concatened_keywords
FROM paper p 
JOIN Conference c ON p.ConferenceId = c.Id
SEMI JOIN (
SELECT DISTINCT pa.PaperId
  FROM PaperAuthor pa
  WHERE pa.AuthorId IS NOT NULL
    AND (LOWER(COALESCE(pa.Affiliation,'')) LIKE '%institute%'
    OR LOWER(pa.Affiliation) LIKE '%laboratory%'
    OR LOWER(pa.Affiliation) LIKE '%research center%')
) filtered_papers
ON p.Id = filtered_papers.PaperId
AND p.Keyword IS NOT NULL
AND length(p.Keyword) > 0
WHERE s'Determine whether the paper with keyword as {Keyword} is related to interdisciplinary methods.'
GROUP BY ConferenceId
HAVING COUNT(*) >= 3
) TO 'q20_all_keywords.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT ConferenceId, sem_agg('Identify and summarize the major interdisciplinary research trends from the following keywords: {p.Keyword}. Return only one sentence.',Keyword) AS trends
FROM paper p 
JOIN Conference c ON p.ConferenceId = c.Id
SEMI JOIN (
SELECT DISTINCT pa.PaperId
  FROM PaperAuthor pa
  WHERE pa.AuthorId IS NOT NULL
    AND (LOWER(COALESCE(pa.Affiliation,'')) LIKE '%institute%'
    OR LOWER(pa.Affiliation) LIKE '%laboratory%'
    OR LOWER(pa.Affiliation) LIKE '%research center%')
) filtered_papers
ON p.Id = filtered_papers.PaperId
AND p.Keyword IS NOT NULL
AND length(p.Keyword) > 0
WHERE s'Determine whether the paper with keyword as {Keyword} is related to interdisciplinary methods.'
GROUP BY ConferenceId
HAVING COUNT(*) >= 3
) TO 'q20_label.csv' WITH (FORMAT CSV, HEADER);