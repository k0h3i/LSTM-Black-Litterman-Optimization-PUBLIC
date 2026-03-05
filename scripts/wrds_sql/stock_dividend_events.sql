select
  upper(trim(n.ticker)) as symbol,
  d.date::date as report_date,
  d.divamt::double precision as dividend
from crsp.dsf d
join crsp.msenames n
  on d.permno = n.permno
 and d.date between n.namedt and n.nameendt
where n.shrcd in (10, 11)
  and n.exchcd in (1, 2, 3)
  and n.ticker is not null
  and trim(n.ticker) <> ''
  and d.divamt is not null
  and d.divamt <> 0
  and d.date >= date '1990-01-01';
