select distinct on (upper(trim(n.ticker)), n.namedt::date)
  upper(trim(n.ticker)) as symbol,
  'UNKNOWN'::text as sector,
  coalesce(cast(n.siccd as text), 'UNKNOWN') as industry,
  'US'::text as country,
  n.namedt::date as profile_report_date
from crsp.msenames n
where n.shrcd in (10, 11)
  and n.exchcd in (1, 2, 3)
  and n.ticker is not null
  and trim(n.ticker) <> ''
  and n.namedt is not null
order by
  upper(trim(n.ticker)),
  n.namedt::date,
  n.nameendt desc nulls last;
