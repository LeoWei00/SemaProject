COPY (SELECT p.id AS id FROM Paper p
JOIN Journal j
ON j.Id= P.JournalId
WHERE p.Year BetWEEN 2000 AND 2011
AND j.ShortName IN ('TODS','VLDB','TKDE','JDM','DKE')
AND p.keyword IS NOT NULL) TO 'q19_all_ids.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT p.id AS id FROM Paper p
JOIN Journal j
ON j.Id= P.JournalId
WHERE p.Year BetWEEN 2000 AND 2011
AND j.ShortName IN ('TODS','VLDB','TKDE','JDM','DKE')
AND p.keyword IS NOT NULL
AND s'Based on the keywords {p.Keyword}, determine if this paper is related to database systems, data management, or query processing') TO 'q19_filtered_ids.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT string_agg(Keyword, ',') AS concatened_keywords
FROM Paper p
JOIN Journal j
ON j.Id= P.JournalId
WHERE p.Year BetWEEN 2000 AND 2011
AND j.ShortName IN ('TODS','VLDB','TKDE','JDM','DKE')
AND p.keyword IS NOT NULL
AND s'Based on the keywords {p.Keyword}, determine if this paper is related to database systems, data management, or query processing') TO 'q19_all_keywords.csv' WITH (FORMAT CSV, HEADER);

COPY (SELECT sem_agg('Summarize the main research theme reflected by the following keywords: {p.Keyword}.
Respond with a concise, high-level scientific sentence',Keyword) AS response FROM Paper p
JOIN Journal j
ON j.Id= P.JournalId
WHERE p.Year BetWEEN 2000 AND 2011
AND j.ShortName IN ('TODS','VLDB','TKDE','JDM','DKE')
AND p.keyword IS NOT NULL
AND s'Based on the keywords {p.Keyword}, determine if this paper is related to database systems, data management, or query processing') TO 'q19_label.csv' WITH (FORMAT CSV, HEADER);