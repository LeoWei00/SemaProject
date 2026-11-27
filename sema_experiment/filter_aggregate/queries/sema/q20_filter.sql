COPY (SELECT p.Id AS id FROM Paper p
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
) TO 'q20_filter_result.csv' WITH (FORMAT CSV, HEADER);