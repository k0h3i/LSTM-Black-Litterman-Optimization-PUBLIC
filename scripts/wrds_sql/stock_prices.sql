select
  upper(trim(n.ticker)) as symbol,
  d.date::date as report_date,
  abs(d.prc)::double precision as close,
  coalesce(d.vol, 0)::double precision as volume
from crsp.dsf d
join crsp.msenames n
  on d.permno = n.permno
 and d.date between n.namedt and n.nameendt
where n.shrcd in (10, 11)
  and n.exchcd in (1, 2, 3)
  and n.ticker is not null
  and trim(n.ticker) <> ''
  and d.prc is not null
  and d.date >= date '1990-01-01';
