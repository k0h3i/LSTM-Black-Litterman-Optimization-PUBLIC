with base as (
  select
    upper(trim(n.ticker)) as symbol,
    d.date::date as report_date,
    d.cfacshr::double precision as cfacshr,
    lag(d.cfacshr::double precision) over (partition by d.permno order by d.date) as prev_cfacshr
  from crsp.dsf d
  join crsp.msenames n
    on d.permno = n.permno
   and d.date between n.namedt and n.nameendt
  where n.shrcd in (10, 11)
    and n.exchcd in (1, 2, 3)
    and n.ticker is not null
    and trim(n.ticker) <> ''
    and d.cfacshr is not null
    and d.date >= date '1990-01-01'
)
select
  symbol,
  report_date,
  (cfacshr / nullif(prev_cfacshr, 0.0))::double precision as split_multiplier
from base
where prev_cfacshr is not null
  and abs((cfacshr / nullif(prev_cfacshr, 0.0)) - 1.0) > 1e-12;
