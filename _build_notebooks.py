"""Build and execute notebooks 01-03 for 'Analysis of Hotel Booking Cancellation Pattern'.

usage: python build_notebooks.py <project_dir> [01 02 03]
<project_dir> must contain data/hotels.csv
"""
import sys
import nbformat as nbf
from nbclient import NotebookClient

OUT = sys.argv[1]
M = lambda s: ("MD", s.strip("\n"))
C = lambda s: ("CODE", s.strip("\n"))


def build(cells, name):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(s) if k == "MD" else nbf.v4.new_code_cell(s) for k, s in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(n, timeout=900, kernel_name="python3", resources={"metadata": {"path": OUT}}).execute()
    nbf.write(n, f"{OUT}/{name}")
    print("wrote", name)


# =============================================================================== 01
nb01 = [
M("""# 01 · Dataset Selection and Data Understanding

**Project:** Analysis of Hotel Booking Cancellation Pattern (CCS3133 Information Visualisation)

**Brief part (a):** source, number of records, number of variables, variable descriptions, data types and measurement levels.

**Source:** Antonio, N., de Almeida, A. & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49.
Copy used: TidyTuesday repository (2020-02-11), `hotels.csv`
https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv

Two hotels in Portugal: a **City Hotel** (Lisbon) and a **Resort Hotel** (Algarve). One row = one booking. Arrivals from 1 July 2015 to 31 August 2017."""),
C("""import pandas as pd
pd.set_option('display.max_columns', 50)
pd.set_option('display.max_colwidth', 70)

df = pd.read_csv('data/hotels.csv')
print('Number of records (rows):   ', f'{df.shape[0]:,}')
print('Number of variables (cols): ', df.shape[1])
print('Arrival period:', df.arrival_date_year.min(), df.arrival_date_month.iloc[0], 'to', df.arrival_date_year.max())
df.head()"""),
M("## 1. Data types as read by pandas"),
C("""df.info()"""),
C("""df.dtypes.astype(str).value_counts().rename('number of variables')"""),
M("""## 2. Variable dictionary with measurement levels

* **Nominal** – categories with no order (hotel, country, deposit type)
* **Ordinal** – ordered categories (arrival month)
* **Interval** – numeric with no true zero (year, week number, dates)
* **Ratio** – numeric with a true zero (counts, nights, money)"""),
C("""dictionary = [
 ('hotel','City Hotel or Resort Hotel','Categorical','Nominal'),
 ('is_canceled','1 = booking cancelled, 0 = not cancelled (target)','Binary','Nominal'),
 ('lead_time','Days between booking date and arrival date','Numeric (int)','Ratio'),
 ('arrival_date_year','Year of arrival','Numeric (int)','Interval'),
 ('arrival_date_month','Month of arrival (January..December)','Categorical','Ordinal'),
 ('arrival_date_week_number','Week number of arrival','Numeric (int)','Interval'),
 ('arrival_date_day_of_month','Day of month of arrival','Numeric (int)','Interval'),
 ('stays_in_weekend_nights','Weekend nights (Sat/Sun) booked','Numeric (int)','Ratio'),
 ('stays_in_week_nights','Week nights (Mon-Fri) booked','Numeric (int)','Ratio'),
 ('adults','Number of adults','Numeric (int)','Ratio'),
 ('children','Number of children','Numeric (float)','Ratio'),
 ('babies','Number of babies','Numeric (int)','Ratio'),
 ('meal','Meal package: BB, HB, FB, SC (no meal), Undefined','Categorical','Nominal'),
 ('country','Country of origin (ISO 3166-1 alpha-3)','Categorical','Nominal'),
 ('market_segment','Market segment (Online TA, Offline TA/TO, Groups, Direct, Corporate ...)','Categorical','Nominal'),
 ('distribution_channel','Booking distribution channel (TA/TO, Direct, Corporate, GDS)','Categorical','Nominal'),
 ('is_repeated_guest','1 = guest has stayed before','Binary','Nominal'),
 ('previous_cancellations','Earlier bookings cancelled by this guest','Numeric (int)','Ratio'),
 ('previous_bookings_not_canceled','Earlier bookings not cancelled by this guest','Numeric (int)','Ratio'),
 ('reserved_room_type','Room type reserved (anonymised code)','Categorical','Nominal'),
 ('assigned_room_type','Room type assigned at check-in (code)','Categorical','Nominal'),
 ('booking_changes','Number of changes made to the booking','Numeric (int)','Ratio'),
 ('deposit_type','No Deposit, Non Refund, Refundable','Categorical','Nominal'),
 ('agent','Travel agency ID (anonymised)','Categorical (stored as number)','Nominal'),
 ('company','Company ID that paid (anonymised)','Categorical (stored as number)','Nominal'),
 ('days_in_waiting_list','Days on waiting list before confirmation','Numeric (int)','Ratio'),
 ('customer_type','Transient, Transient-Party, Contract, Group','Categorical','Nominal'),
 ('adr','Average daily rate: room revenue / nights (EUR)','Numeric (float)','Ratio'),
 ('required_car_parking_spaces','Car parking spaces requested','Numeric (int)','Ratio'),
 ('total_of_special_requests','Number of special requests','Numeric (int)','Ratio'),
 ('reservation_status','Canceled, Check-Out, No-Show','Categorical','Nominal'),
 ('reservation_status_date','Date the last status was set','Date (stored as text)','Interval'),
]
dd = pd.DataFrame(dictionary, columns=['variable', 'description', 'data_type', 'measurement_level'])
dd['pandas_dtype'] = dd['variable'].map(df.dtypes.astype(str))
dd['unique_values'] = dd['variable'].map(df.nunique())
dd"""),
C("""dd['measurement_level'].value_counts().rename('number of variables')"""),
M("## 3. First look at the values"),
C("""df.describe().T.round(2)"""),
C("""df.describe(include='object').T"""),
M("## 4. Records by hotel and year"),
C("""pd.crosstab(df.arrival_date_year, df.hotel, margins=True)"""),
M("""Note: 2015 starts in July and 2017 ends in August, so month totals over all years are uneven (July and August appear three times, other months twice). Notebook 03 uses the **average per year** when comparing months."""),
M("## 5. Quality checks (handled in notebook 02)"),
C("""checks = pd.Series({
    'missing cells (total)': int(df.isna().sum().sum()),
    'exact duplicate rows': int(df.duplicated().sum()),
    'adr below 0': int((df['adr'] < 0).sum()),
    'adr equal to 0': int((df['adr'] == 0).sum()),
    'adr above 1000': int((df['adr'] > 1000).sum()),
    'bookings with 0 guests': int((df['adults'] + df['children'].fillna(0) + df['babies'] == 0).sum()),
    'bookings with 0 nights': int((df['stays_in_weekend_nights'] + df['stays_in_week_nights'] == 0).sum()),
    "'Undefined' meal": int((df['meal'] == 'Undefined').sum()),
    "'Undefined' market_segment": int((df['market_segment'] == 'Undefined').sum()),
    "'Undefined' distribution_channel": int((df['distribution_channel'] == 'Undefined').sum()),
}).rename('count')
checks"""),
C("""df.isna().sum()[lambda s: s > 0].to_frame('missing').assign(pct=lambda t: (t.missing / len(df) * 100).round(2))"""),
M("""## Summary (rewrite in your own words for the report)
- Size of the dataset, the two hotels and the time period.
- Mix of measurement levels (mostly nominal categories plus ratio-level counts and money).
- Problems found: missing values, duplicates, impossible prices, zero-guest and zero-night bookings, 'Undefined' labels, dates split across columns."""),
]

# =============================================================================== 02
nb02 = [
M("""# 02 · Data Pre-processing (Objective 1)

> **Objective 1.** Assess and preprocess the Hotel Booking Demand dataset by identifying and addressing missing values, duplicate records, invalid observations (such as negative ADR and zero-guest bookings), inconsistent formats and outliers.

Every step is recorded in `clean/cleaning_log.csv`. New analysis columns (season, revenue, revenue lost, party type) are added at the end."""),
C("""import pandas as pd, numpy as np, os
import matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style='whitegrid', font_scale=0.95)
os.makedirs('clean', exist_ok=True)

raw = pd.read_csv('data/hotels.csv')
df = raw.copy()
log = []
def note(step, check, issue, action, rows_before, rows_after):
    log.append(dict(step=step, check=check, issue=issue, action=action,
                    rows_before=rows_before, rows_after=rows_after, rows_removed=rows_before - rows_after))
print('Raw shape:', df.shape)"""),

M("## 1. Missing values"),
C("""miss = df.isna().sum()[lambda s: s > 0].to_frame('missing')
miss['pct'] = (miss.missing / len(df) * 100).round(2)
miss"""),
C("""fig, ax = plt.subplots(figsize=(7, 2.6))
(miss.pct.sort_values()).plot.barh(ax=ax, color='#4d98fe')
for i, v in enumerate(miss.pct.sort_values()): ax.text(v + 1, i, f'{v:.2f}%', va='center')
ax.set_xlabel('% of rows missing'); ax.set_xlim(0, 105); ax.set_title('Missing values by column'); plt.show()"""),
M("""Decisions:
- **company** – 94% empty, too sparse to analyse → column dropped; the flag `has_company` keeps whether a company paid.
- **agent** – empty means no travel agent was used → filled with `No agent`.
- **country** – 488 rows (0.4%) → filled with `Unknown`, so the rows stay in non-country analysis.
- **children** – 4 rows → filled with 0 (the mode)."""),
C("""n = len(df)
df['has_company'] = df['company'].notna().astype(int)
df = df.drop(columns='company')
df['agent'] = df['agent'].fillna(0).astype(int).astype(str).replace('0', 'No agent')
df['country'] = df['country'].fillna('Unknown')
df['children'] = df['children'].fillna(0).astype(int)
note(1, 'Missing values', 'company 94%, agent 13.7%, country 0.4%, children 4 rows',
     'drop company (keep has_company flag); agent -> No agent; country -> Unknown; children -> 0', n, len(df))
print('Missing cells left:', df.isna().sum().sum())"""),

M("""## 2. Duplicate records

The dataset has **no booking ID** (removed by the authors for privacy), so rows that match in every column could be either a record entered twice, or separate rooms booked together (group and travel-agent blocks)."""),
C("""dup = df.duplicated(keep='first')
print('Exact duplicate rows:', f'{dup.sum():,}', f'({dup.mean()*100:.1f}% of rows)')
pd.DataFrame({'all rows %': (df['deposit_type'].value_counts(normalize=True) * 100).round(1),
              'duplicate rows %': (df.loc[dup, 'deposit_type'].value_counts(normalize=True) * 100).round(1)})"""),
C("""cmp = pd.DataFrame({'keep duplicates': df.groupby('hotel')['is_canceled'].mean(),
                    'drop duplicates': df[~dup].groupby('hotel')['is_canceled'].mean()})
cmp.loc['Overall'] = [df['is_canceled'].mean(), df.loc[~dup, 'is_canceled'].mean()]
(cmp * 100).round(1).rename(columns=lambda c: c + ' (cancel %)')"""),
M("""Duplicate rows are much more often **Non Refund** bookings than the data as a whole, which fits the group/agent block explanation. Dropping them would remove real group bookings and lower the cancellation rate a lot.

**Decision:** keep them and add the flag `is_dup_row`. Set `DROP_DUPLICATES = True` to test the other choice; every later number updates when the notebooks are re-run."""),
C("""DROP_DUPLICATES = False
n = len(df)
df['is_dup_row'] = dup.astype(int)
if DROP_DUPLICATES:
    df = df[~dup].copy()
note(2, 'Duplicate records', f'{int(dup.sum()):,} exact duplicate rows, no booking ID',
     'dropped' if DROP_DUPLICATES else 'kept + flagged is_dup_row (likely multi-room group bookings)', n, len(df))
len(df)"""),

M("## 3. Invalid observations"),
C("""guests = df['adults'] + df['children'] + df['babies']
nights = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
pd.Series({
    'adr < 0 (negative price)': int((df.adr < 0).sum()),
    '0 guests (no adults, children or babies)': int((guests == 0).sum()),
    '0 nights': int((nights == 0).sum()),
    'adr = 0, segment not Complementary': int(((df.adr == 0) & (df.market_segment != 'Complementary')).sum()),
}).rename('rows')"""),
M("""- **Negative ADR** – a room price cannot be negative → removed.
- **Zero-guest bookings** – a stay with nobody in the room is invalid → removed.
- **Zero-night bookings** – a stay needs at least one night; these look like day-use or entry errors and would give 0 revenue → removed.
- **ADR = 0** – valid for complimentary rooms and some promotions → kept, but ADR charts use paid stays (ADR > 0)."""),
C("""n = len(df); df = df[df.adr >= 0]
note(3, 'Invalid observations', 'Negative ADR', 'removed', n, len(df))
n = len(df); df = df[df.adults + df.children + df.babies > 0]
note(4, 'Invalid observations', 'Bookings with 0 guests', 'removed', n, len(df))
n = len(df); df = df[df.stays_in_weekend_nights + df.stays_in_week_nights > 0]
note(5, 'Invalid observations', 'Bookings with 0 nights', 'removed', n, len(df))
len(df)"""),

M("## 4. Inconsistent formats and labels"),
C("""print(df['meal'].value_counts(), '\\n')
print(df['market_segment'].value_counts().tail(3), '\\n')
print(df['distribution_channel'].value_counts().tail(3), '\\n')
print('arrival month stored as:', df.arrival_date_month.dtype, '| status date stored as:', df.reservation_status_date.dtype)"""),
M("""- Meal **'Undefined'** and **'SC'** both mean *no meal package* in the source paper → merged into `SC`, then given readable names.
- **market_segment / distribution_channel 'Undefined'** – a handful of rows with no meaning → removed.
- Arrival date is split over three columns, month stored as text → combined into one `arrival_date` (datetime) and `arrival_month_num`.
- `reservation_status_date` stored as text → converted to datetime.
- Text values trimmed of spaces; `CN` (2-letter code) corrected to `CHN` so all countries use ISO-3."""),
C("""n = len(df)
df['meal'] = df['meal'].replace('Undefined', 'SC')
df = df[(df.market_segment != 'Undefined') & (df.distribution_channel != 'Undefined')]
note(6, 'Inconsistent formats', "'Undefined' meal / market_segment / distribution_channel",
     'meal Undefined merged into SC; Undefined segment/channel rows removed', n, len(df))

for c in df.select_dtypes(include=['object', 'string']).columns:
    df[c] = df[c].str.strip()
df['country'] = df['country'].replace({'CN': 'CHN'})
MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']
df['arrival_month_num'] = df['arrival_date_month'].map({m: i + 1 for i, m in enumerate(MONTHS)})
df['arrival_date'] = pd.to_datetime(dict(year=df.arrival_date_year, month=df.arrival_month_num, day=df.arrival_date_day_of_month))
df['reservation_status_date'] = pd.to_datetime(df['reservation_status_date'])
df['meal_package'] = df['meal'].map({'BB': 'Bed & Breakfast', 'HB': 'Half board', 'FB': 'Full board', 'SC': 'No meal'})
note(7, 'Inconsistent formats', 'Arrival date split over 3 columns; status date as text; country code CN',
     'built arrival_date; status date -> datetime; CN -> CHN; text trimmed; meal names added', len(df), len(df))
df[['arrival_date', 'reservation_status_date']].dtypes"""),

M("""## 5. Outliers

IQR rule: a value is an outlier if it is above Q3 + 1.5 × IQR."""),
C("""def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); upper = q3 + 1.5 * (q3 - q1)
    return pd.Series({'Q1': q1, 'median': s.median(), 'Q3': q3, 'upper_fence': upper, 'max': s.max(),
                      'n_outliers': int((s > upper).sum()), 'pct_outliers': round((s > upper).mean() * 100, 2)})
num = ['adr', 'lead_time', 'stays_in_week_nights', 'stays_in_weekend_nights', 'adults', 'days_in_waiting_list']
pd.DataFrame({c: iqr_outliers(df[c]) for c in num}).T.round(1)"""),
C("""fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, c in zip(axes, ['adr', 'lead_time', 'stays_in_week_nights']):
    sns.boxplot(x=df[c], ax=ax, color='#ffe3d9', flierprops=dict(markersize=2, alpha=.4)); ax.set_title(c)
plt.suptitle('Outliers before treatment'); plt.tight_layout(); plt.show()
df.nlargest(5, 'adr')[['hotel', 'arrival_date', 'adr', 'adults', 'total_nights' if 'total_nights' in df else 'stays_in_week_nights', 'market_segment', 'is_canceled']]"""),
M("""- **ADR €5,400** – one booking about 10× the next-highest price, for a single night → treated as an entry error and removed. Other high prices (up to about €510) fit peak summer demand and are kept.
- **Lead time** up to ~2 years, **long stays** and **large groups** are unusual but possible → kept as genuine. Charts use clipping or sampling instead of deleting real bookings."""),
C("""n = len(df)
df = df[df.adr < 1000]
note(8, 'Outliers', 'ADR 5,400 EUR (one booking, ~10x next highest)', 'removed; other IQR outliers kept as genuine', n, len(df))
len(df)"""),

M("""## 6. New variables for the objectives

| New column | Rule | Used for |
|---|---|---|
| `season` | Dec–Feb Winter, Mar–May Spring, Jun–Aug Summer, Sep–Nov Autumn (from arrival month) | Obj 2, 3 |
| `arrival_weekday` | day of week of arrival | Obj 2 |
| `total_nights`, `total_guests` | weekend + week nights; adults + children + babies | all |
| `booking_value` | ADR × total nights (value of the booking if the guest stays) | Obj 4, 5 |
| `revenue` | booking_value for stays that went ahead, else 0 | Obj 3, 5 |
| `revenue_lost` | booking_value for cancelled bookings, else 0 (estimated) | Obj 4, 5 |
| `party_type` | **Family** if any children or babies, else **Adults only** | Obj 5 |
| `guest_group` | Single adult / Couple / Group of adults / Family (more detail) | Obj 5 |
| `lead_time_band` | 0-7, 8-30, 31-90, 91-180, 181-365, 365+ days | Obj 4 |
| `prev_cancel_band` | 0, 1, 2+ previous cancellations | Obj 4 |
| `room_changed` | reserved room type ≠ assigned room type | EDA |

`revenue_lost` is an **estimate**: it is the room revenue the hotel would have earned if the cancelled guest had stayed. It ignores re-sold rooms and kept deposits (Non Refund), so it is an upper bound."""),
C("""SEASON = {12:'Winter',1:'Winter',2:'Winter',3:'Spring',4:'Spring',5:'Spring',
          6:'Summer',7:'Summer',8:'Summer',9:'Autumn',10:'Autumn',11:'Autumn'}
df['season'] = df.arrival_month_num.map(SEASON)
df['arrival_weekday'] = df.arrival_date.dt.day_name()
df['total_nights'] = df.stays_in_weekend_nights + df.stays_in_week_nights
df['total_guests'] = df.adults + df.children + df.babies
df['has_kids'] = ((df.children + df.babies) > 0).astype(int)
df['party_type'] = np.where(df.has_kids == 1, 'Family', 'Adults only')
df['guest_group'] = np.select([df.has_kids == 1, df.adults == 1, df.adults == 2],
                              ['Family', 'Single adult', 'Couple'], 'Group of adults')
df['booking_value'] = (df.adr * df.total_nights).round(2)
df['revenue'] = np.where(df.is_canceled == 0, df.booking_value, 0.0)
df['revenue_lost'] = np.where(df.is_canceled == 1, df.booking_value, 0.0)
df['lead_time_band'] = pd.cut(df.lead_time, [-1, 7, 30, 90, 180, 365, 1000],
                              labels=['0-7 days', '8-30', '31-90', '91-180', '181-365', '365+'])
df['prev_cancel_band'] = pd.cut(df.previous_cancellations, [-1, 0, 1, 100], labels=['0', '1', '2+'])
df['room_changed'] = (df.reserved_room_type != df.assigned_room_type).astype(int)
df['repeat_guest'] = df.is_repeated_guest.map({0: 'New guest', 1: 'Repeat guest'})
df['cancel_label'] = df.is_canceled.map({0: 'Not cancelled', 1: 'Cancelled'})
df[['arrival_date', 'season', 'arrival_weekday', 'total_nights', 'adr', 'booking_value', 'revenue', 'revenue_lost', 'party_type', 'guest_group']].head(8)"""),
C("""check = df.groupby('cancel_label')[['booking_value', 'revenue', 'revenue_lost']].sum().div(1e6).round(2)
check.columns = [c + ' (EUR m)' for c in check.columns]
check"""),

M("## 7. Before vs after and save"),
C("""df.to_csv('clean/hotels_clean.csv', index=False)
log_df = pd.DataFrame(log)
log_df.to_csv('clean/cleaning_log.csv', index=False)
print(f'Raw: {raw.shape}  ->  Clean: {df.shape}')
print(f'Rows removed: {len(raw) - len(df):,} ({(len(raw) - len(df)) / len(raw) * 100:.2f}%)')
log_df"""),
C("""pd.DataFrame({
  'raw': [len(raw), raw.isna().sum().sum(), (raw.adr < 0).sum(), raw.adr.max(), round(raw.is_canceled.mean() * 100, 2)],
  'clean': [len(df), df.drop(columns=['prev_cancel_band']).isna().sum().sum(), (df.adr < 0).sum(), df.adr.max(), round(df.is_canceled.mean() * 100, 2)],
}, index=['rows', 'missing cells', 'negative adr', 'max adr', 'cancellation rate %'])"""),
]

# =============================================================================== 03
nb03 = [
M("""# 03 · Exploratory Data Analysis (Objectives 2–5)

Brief parts (c) and (d): descriptive statistics, frequency analysis, histograms, box plots, scatter plots, correlation and distribution analysis.

Each objective has its own section. Every chart has a one-line *why this chart*. The **findings are left for you to write** in your own words from the numbers printed below (the brief does not allow pasted AI text)."""),
C("""import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import chi2_contingency
sns.set_theme(style='whitegrid', font_scale=0.95)
pd.set_option('display.float_format', lambda x: f'{x:,.2f}')
HOTEL = {'City Hotel': '#fd4b23', 'Resort Hotel': '#4d98fe'}
STATUS = {'Not cancelled': '#18b170', 'Cancelled': '#e5484d'}
MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']
SEASONS = ['Winter', 'Spring', 'Summer', 'Autumn']
WEEKDAYS = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

df = pd.read_csv('clean/hotels_clean.csv', parse_dates=['arrival_date', 'reservation_status_date'])
df['arrival_date_month'] = pd.Categorical(df['arrival_date_month'], MONTHS, ordered=True)
df['season'] = pd.Categorical(df['season'], SEASONS, ordered=True)
df['arrival_weekday'] = pd.Categorical(df['arrival_weekday'], WEEKDAYS, ordered=True)
df['lead_time_band'] = pd.Categorical(df['lead_time_band'], ['0-7 days','8-30','31-90','91-180','181-365','365+'], ordered=True)
df['prev_cancel_band'] = pd.Categorical(df['prev_cancel_band'].astype(str), ['0', '1', '2+'], ordered=True)
stay = df[df.is_canceled == 0]          # bookings that went ahead
paid = stay[stay.adr > 0]               # paid stays, used for ADR
print(df.shape)"""),

M("## 0. Descriptive statistics, KPIs and frequencies"),
C("""num = ['lead_time', 'adr', 'total_nights', 'total_guests', 'booking_changes', 'previous_cancellations',
       'total_of_special_requests', 'days_in_waiting_list', 'booking_value']
desc = df[num].describe().T
desc['skew'] = df[num].skew()
desc['kurtosis'] = df[num].kurt()
desc"""),
C("""def kpis(d):
    s = d[d.is_canceled == 0]
    return pd.Series({
        'Booking volume': len(d),
        'Cancellation rate %': d.is_canceled.mean() * 100,
        'ADR (EUR, paid stays)': s.loc[s.adr > 0, 'adr'].mean(),
        'Realised revenue (EUR m)': d.revenue.sum() / 1e6,
        'Revenue lost to cancellations (EUR m)': d.revenue_lost.sum() / 1e6,
        'Revenue lost % of booked value': d.revenue_lost.sum() / d.booking_value.sum() * 100,
        'Average stay (nights)': s.total_nights.mean(),
    })
pd.concat({'All': kpis(df), **{h: kpis(g) for h, g in df.groupby('hotel')}}, axis=1)"""),
C("""for c in ['hotel', 'market_segment', 'distribution_channel', 'deposit_type', 'customer_type', 'meal_package', 'party_type']:
    t = pd.concat([df[c].value_counts(), (df[c].value_counts(normalize=True) * 100).round(1)], axis=1, keys=['count', '%'])
    print(t, '\\n')"""),

# ---------------- Objective 2
M("""---
## Objective 2 · Booking demand and peak / off-peak periods

> Analyse booking demand and temporal patterns to identify peak and off-peak periods across City and Resort hotels (staffing, room inventory, low-season promotions).

Demand is measured on **stays that went ahead** (arrivals and room-nights), because cancelled bookings do not need staff or rooms."""),
M("""### Chart 2.1 · Line: arrivals per month over time
*Why:* a time series line shows trend and repeating seasonal peaks across the 26 months."""),
C("""ts = stay.groupby([pd.Grouper(key='arrival_date', freq='MS'), 'hotel']).size().unstack()
ax = ts.plot(figsize=(12, 4), marker='o', ms=3, color=HOTEL)
ax.set_title('Arrivals per month (stays that went ahead)'); ax.set_xlabel(''); ax.set_ylabel('Arrivals'); plt.show()"""),
M("""### Chart 2.2 · Bar: average arrivals per calendar month
*Why:* because July and August appear in three years and other months in two, totals are divided by the number of years each month appears. Grouped bars compare the two hotels month by month."""),
C("""years_per_month = df.groupby('arrival_month_num').arrival_date_year.nunique()
m = stay.groupby(['arrival_month_num', 'hotel']).size().unstack().div(years_per_month, axis=0)
m.index = [x[:3] for x in MONTHS]
ax = m.plot.bar(figsize=(12, 4), color=HOTEL, width=.75, rot=0)
ax.axhline(m['City Hotel'].mean(), color=HOTEL['City Hotel'], ls='--', lw=1)
ax.axhline(m['Resort Hotel'].mean(), color=HOTEL['Resort Hotel'], ls='--', lw=1)
ax.set_ylabel('Average arrivals per month'); ax.set_title('Average monthly arrivals (dashed = hotel average)'); plt.show()"""),
M("""### Peak / shoulder / off-peak classification
Months are ranked within each hotel by average monthly **room-nights** (arrivals × nights, the real load on rooms and staff). Top 4 = **Peak**, bottom 4 = **Off-peak**, middle 4 = **Shoulder**."""),
C("""rn = stay.groupby(['hotel', 'arrival_month_num']).total_nights.sum().unstack(0).div(years_per_month, axis=0)
def classify(s):
    r = s.rank(ascending=False)
    return np.select([r <= 4, r >= 9], ['Peak', 'Off-peak'], 'Shoulder')
period = pd.DataFrame({h: classify(rn[h]) for h in rn.columns}, index=[x[:3] for x in MONTHS])
pd.concat([rn.round(0).set_axis(period.index).add_suffix(' room-nights'), period.add_suffix(' period')], axis=1)"""),
M("""### Chart 2.3 · Heatmap: room-nights by month and hotel
*Why:* colour intensity makes the busiest months stand out without reading numbers."""),
C("""fig, ax = plt.subplots(figsize=(12, 2.6))
sns.heatmap(rn.T.set_axis([x[:3] for x in MONTHS], axis=1), annot=True, fmt='.0f', cmap='Oranges', cbar=False, ax=ax)
ax.set_title('Average room-nights per month'); ax.set_ylabel(''); plt.show()"""),
M("""### Chart 2.4 · Bar: arrivals by season and by weekday
*Why:* bars compare counts across a few categories; weekday helps plan front-desk staffing."""),
C("""fig, axes = plt.subplots(1, 2, figsize=(13, 4))
stay.groupby(['season', 'hotel'], observed=True).size().unstack().plot.bar(ax=axes[0], color=HOTEL, rot=0)
axes[0].set_title('Arrivals by season'); axes[0].set_xlabel(''); axes[0].set_ylabel('Arrivals')
(stay.groupby(['arrival_weekday', 'hotel'], observed=True).size().unstack()
     .pipe(lambda t: t / t.sum() * 100)).plot.bar(ax=axes[1], color=HOTEL, rot=0)
axes[1].set_title('Share of arrivals by weekday (%)'); axes[1].set_xlabel(''); axes[1].set_xticklabels([w[:3] for w in WEEKDAYS])
plt.tight_layout(); plt.show()"""),
M("""### Chart 2.5 · Histogram: length of stay
*Why:* a histogram shows the distribution shape (resort guests stay longer, more weekly stays)."""),
C("""fig, ax = plt.subplots(figsize=(11, 3.8))
sns.histplot(data=stay.assign(n=stay.total_nights.clip(upper=15)), x='n', hue='hotel', discrete=True, stat='percent',
             common_norm=False, multiple='dodge', palette=HOTEL, shrink=.85, ax=ax)
ax.set_xlabel('Nights (15 = 15 or more)'); ax.set_title('Length of stay'); plt.show()
stay.groupby('hotel').total_nights.agg(['mean', 'median', 'std'])"""),

# ---------------- Objective 3
M("""---
## Objective 3 · ADR by season, hotel type, room type and meal package

> Examine variations in average daily rate (ADR) to identify pricing patterns and revenue opportunities that support seasonal pricing strategies.

ADR here = mean daily rate of **paid stays that went ahead** (`adr > 0`, not cancelled)."""),
M("""### Chart 3.1 · Line: ADR by month and hotel
*Why:* a line over ordered months shows how price follows the seasonal demand curve."""),
C("""r = paid.groupby(['arrival_date_month', 'hotel'], observed=True).adr.mean().unstack()
ax = r.plot(marker='o', figsize=(11, 4), color=HOTEL)
ax.set_xticks(range(12)); ax.set_xticklabels([x[:3] for x in MONTHS]); ax.set_xlabel('')
ax.set_ylabel('ADR (EUR)'); ax.set_title('Average daily rate by month'); plt.show()
r.T"""),
M("""### Chart 3.2 · Box plot: ADR by season and hotel
*Why:* a box plot shows median, spread and outliers, so price ranges can be compared fairly."""),
C("""fig, ax = plt.subplots(figsize=(11, 4.5))
sns.boxplot(data=paid, x='season', y='adr', hue='hotel', palette=HOTEL, showfliers=False, ax=ax)
ax.set_ylabel('ADR (EUR)'); ax.set_xlabel(''); ax.set_title('ADR by season (outliers hidden)'); plt.show()
paid.groupby(['hotel', 'season'], observed=True).adr.describe()[['count', 'mean', '25%', '50%', '75%']]"""),
M("""### Chart 3.3 · Bar: ADR by reserved room type
*Why:* bars rank room types by price; the count table shows which rooms carry the volume."""),
C("""t = paid.groupby(['reserved_room_type', 'hotel']).adr.mean().unstack()
ax = t.plot.bar(figsize=(11, 4), color=HOTEL, rot=0)
ax.set_ylabel('ADR (EUR)'); ax.set_xlabel('Reserved room type'); ax.set_title('ADR by reserved room type'); plt.show()
pd.concat({'stays': paid.groupby(['reserved_room_type', 'hotel']).size().unstack(), 'ADR': t.round(1)}, axis=1)"""),
M("""### Chart 3.4 · Bar: ADR by meal package
*Why:* compares price for each meal package; a bigger package should earn a higher rate."""),
C("""t = paid.groupby(['meal_package', 'hotel']).adr.agg(['mean', 'size']).unstack()
ax = t['mean'].reindex(['No meal', 'Bed & Breakfast', 'Half board', 'Full board']).plot.bar(figsize=(9, 3.8), color=HOTEL, rot=0)
ax.set_ylabel('ADR (EUR)'); ax.set_xlabel(''); ax.set_title('ADR by meal package'); plt.show()
t.round(1)"""),
M("""### Chart 3.5 · Heatmap: ADR by season × room type (City and Resort)
*Why:* shows two factors at once, so the highest-priced combinations (revenue opportunities) are easy to see."""),
C("""fig, axes = plt.subplots(1, 2, figsize=(14, 3.6))
for ax, (h, g) in zip(axes, paid.groupby('hotel')):
    p = g.pivot_table(index='season', columns='reserved_room_type', values='adr', aggfunc='mean', observed=True)
    sns.heatmap(p, annot=True, fmt='.0f', cmap='YlOrRd', cbar=False, ax=ax); ax.set_title(f'{h}: ADR (EUR)'); ax.set_ylabel('')
plt.tight_layout(); plt.show()"""),
M("""### Chart 3.6 · Bar: revenue by season
*Why:* links price to money: a high ADR in a quiet season earns less than a mid ADR in a busy one."""),
C("""rev = stay.groupby(['season', 'hotel'], observed=True).revenue.sum().unstack() / 1e6
ax = rev.plot.bar(figsize=(9, 3.8), color=HOTEL, rot=0)
ax.set_ylabel('Revenue (EUR m)'); ax.set_xlabel(''); ax.set_title('Realised room revenue by season'); plt.show()
rev.round(2)"""),
M("""### Chart 3.7 · Scatter: lead time vs ADR
*Why:* a scatter plot checks whether two numeric variables move together (do early bookers pay less?). 5,000 random paid stays keep it readable."""),
C("""s = paid.sample(5000, random_state=1)
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.scatterplot(data=s, x='lead_time', y='adr', hue='hotel', palette=HOTEL, alpha=.35, s=12, ax=ax)
ax.set_title('Lead time vs ADR'); plt.show()
print('Pearson r (lead_time, adr):', round(paid[['lead_time', 'adr']].corr().iloc[0, 1], 3))
print('Spearman rho (lead_time, adr):', round(paid[['lead_time', 'adr']].corr('spearman').iloc[0, 1], 3))"""),

# ---------------- Objective 4
M("""---
## Objective 4 · Cancellation behaviour and revenue lost

> Investigate booking characteristics associated with cancellation (lead time, deposit type, market segment, distribution channel, customer type, repeat-guest status, previous cancellations) and estimate the revenue lost through cancellations."""),
M("""### Chart 4.1 · Donut: share of bookings cancelled, by hotel
*Why:* a donut shows part of a whole at a glance; two donuts compare the hotels."""),
C("""fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (h, g) in zip(axes, df.groupby('hotel')):
    v = g.cancel_label.value_counts().reindex(['Not cancelled', 'Cancelled'])
    ax.pie(v, labels=v.index, autopct='%1.1f%%', startangle=90, colors=list(STATUS.values()), wedgeprops=dict(width=.4))
    ax.set_title(f'{h} (n={len(g):,})')
plt.suptitle('Share of bookings cancelled'); plt.tight_layout(); plt.show()"""),
M("""### Chart 4.2 · Histogram + line: lead time
*Why:* the histogram compares the lead-time distribution of cancelled vs kept bookings; the line over ordered bands shows the trend."""),
C("""fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(data=df, x='lead_time', hue='cancel_label', bins=60, element='step', stat='density', common_norm=False,
             palette=STATUS, ax=axes[0])
axes[0].set_title('Lead time distribution'); axes[0].set_xlabel('Lead time (days)')
r = df.groupby(['lead_time_band', 'hotel'], observed=True).is_canceled.mean().unstack() * 100
r.plot(marker='o', ax=axes[1], color=HOTEL); axes[1].set_ylabel('Cancellation rate (%)'); axes[1].set_xlabel('Booked ahead')
axes[1].set_title('Cancellation rate by lead-time band')
plt.tight_layout(); plt.show()
print(df.groupby('cancel_label').lead_time.describe()[['mean', '50%', '75%']])"""),
M("""### Chart 4.3 · Box plot: lead time by status and deposit type
*Why:* shows whether the lead-time gap holds inside each deposit type."""),
C("""fig, ax = plt.subplots(figsize=(10, 4))
sns.boxplot(data=df, x='deposit_type', y='lead_time', hue='cancel_label', palette=STATUS, showfliers=False, ax=ax)
ax.set_title('Lead time by deposit type and status'); ax.set_xlabel(''); plt.show()"""),
M("""### Chart 4.4 · Bar: cancellation rate by each booking characteristic
*Why:* the same horizontal-bar layout for every driver makes the rates directly comparable; bar labels give the exact %. The grey number is the booking count, so tiny groups are not over-read."""),
C("""drivers = ['deposit_type', 'market_segment', 'distribution_channel', 'customer_type', 'repeat_guest', 'prev_cancel_band']
fig, axes = plt.subplots(3, 2, figsize=(14, 12))
for ax, col in zip(axes.flat, drivers):
    t = df.groupby(col, observed=True).is_canceled.agg(['mean', 'size']).sort_values('mean')
    ax.barh(t.index.astype(str), t['mean'] * 100, color='#fd4b23')
    for i, (v, n) in enumerate(zip(t['mean'] * 100, t['size'])):
        ax.text(v + 1, i, f'{v:.0f}%  ', va='center'); ax.text(104, i, f'n={n:,}', va='center', color='grey', fontsize=8)
    ax.set_xlim(0, 120); ax.set_title(col.replace('_', ' ').capitalize()); ax.set_xlabel('Cancellation rate (%)')
plt.tight_layout(); plt.show()"""),
M("""### Which characteristic is most strongly linked to cancellation?
Chi-square test of independence for each characteristic vs `is_canceled`, with **Cramér's V** as effect size (0 = no link, 1 = perfect link). Lead time uses the bands."""),
C("""def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = chi2_contingency(ct)
    n = ct.values.sum(); k = min(ct.shape) - 1
    return chi2, p, dof, np.sqrt(chi2 / (n * k))
rows = []
for col in ['lead_time_band'] + drivers:
    chi2, p, dof, v = cramers_v(df[col].astype(str), df.is_canceled)
    rows.append(dict(characteristic=col, chi2=round(chi2), dof=dof, p_value=p, cramers_v=round(v, 3)))
assoc = pd.DataFrame(rows).sort_values('cramers_v', ascending=False)
assoc"""),
C("""ax = assoc.set_index('characteristic').cramers_v.sort_values().plot.barh(figsize=(8, 3.6), color='#4d98fe')
ax.set_xlabel("Cramér's V with cancellation"); ax.set_title('Strength of link with cancellation'); plt.show()"""),
M("""### Revenue lost to cancellations (estimate)
`revenue_lost` = ADR × nights of each cancelled booking. It is an upper bound: some rooms are re-sold and Non Refund deposits are kept by the hotel. The table also shows the figure **excluding Non Refund** bookings as a lower, more cautious estimate."""),
C("""rl = df.groupby('hotel').agg(bookings=('is_canceled', 'size'), cancelled=('is_canceled', 'sum'),
                             booked_value_m=('booking_value', 'sum'), realised_m=('revenue', 'sum'), lost_m=('revenue_lost', 'sum'))
rl.loc['Total'] = rl.sum()
rl['lost_excl_non_refund_m'] = list(df[df.deposit_type != 'Non Refund'].groupby('hotel').revenue_lost.sum()) + [df.loc[df.deposit_type != 'Non Refund', 'revenue_lost'].sum()]
for c in ['booked_value_m', 'realised_m', 'lost_m', 'lost_excl_non_refund_m']: rl[c] /= 1e6
rl['lost_% of booked'] = rl.lost_m / rl.booked_value_m * 100
rl['avg lost per cancellation (EUR)'] = rl.lost_m * 1e6 / rl.cancelled
rl"""),
M("""### Chart 4.5 · Line: revenue lost by month
*Why:* shows when cancellations hurt most; peak-season cancellations cost more because ADR is higher."""),
C("""t = df.groupby([pd.Grouper(key='arrival_date', freq='MS'), 'hotel']).revenue_lost.sum().unstack() / 1e3
ax = t.plot(figsize=(12, 4), color=HOTEL, marker='o', ms=3)
ax.set_ylabel('Revenue lost (EUR thousand)'); ax.set_xlabel(''); ax.set_title('Estimated revenue lost to cancellations by arrival month'); plt.show()"""),
M("""### Chart 4.6 · Bar: revenue lost by deposit type, market segment and lead-time band
*Why:* ranks where the lost money comes from, which points to the policy to change."""),
C("""fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, ['deposit_type', 'market_segment', 'lead_time_band']):
    t = df.groupby(col, observed=True).revenue_lost.sum() / 1e6
    (t if col == 'lead_time_band' else t.sort_values()).plot.barh(ax=ax, color='#e5484d')
    ax.set_xlabel('Revenue lost (EUR m)'); ax.set_ylabel(''); ax.set_title(col.replace('_', ' ').capitalize())
plt.tight_layout(); plt.show()"""),

# ---------------- Objective 5
M("""---
## Objective 5 · Guest markets: country, market segment, party type

> Analyse guest profiles by country of origin, market segment and party composition (adult-only and family) in terms of booking volume, revenue contribution and cancellation risk, to identify high-value guest markets."""),
C("""def market_table(col, d=df):
    g = d.groupby(col, observed=True)
    t = pd.DataFrame({
        'bookings': g.size(),
        'cancel_rate_%': g.is_canceled.mean() * 100,
        'realised_revenue_k': g.revenue.sum() / 1e3,
        'revenue_lost_k': g.revenue_lost.sum() / 1e3,
        'adr_paid_stays': d[(d.is_canceled == 0) & (d.adr > 0)].groupby(col, observed=True).adr.mean(),
        'avg_nights': d[d.is_canceled == 0].groupby(col, observed=True).total_nights.mean(),
    })
    t['booking_share_%'] = t.bookings / t.bookings.sum() * 100
    t['revenue_share_%'] = t.realised_revenue_k / t.realised_revenue_k.sum() * 100
    return t.sort_values('realised_revenue_k', ascending=False)
ct = market_table('country')
ct.head(15)"""),
M("""### Chart 5.1 · Bar: top 10 countries by realised revenue, with cancellation rate
*Why:* bars show revenue contribution; the dots on a second axis show cancellation risk for the same countries."""),
C("""top = ct.head(10)
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(top.index, top.realised_revenue_k / 1e3, color='#fd4b23'); ax.set_ylabel('Realised revenue (EUR m)')
ax2 = ax.twinx(); ax2.plot(top.index, top['cancel_rate_%'], 'o-', color='#202020'); ax2.set_ylabel('Cancellation rate (%)'); ax2.set_ylim(0, 80); ax2.grid(False)
ax.set_title('Top 10 countries: revenue (bars) and cancellation rate (line)'); plt.show()"""),
M("""### Chart 5.2 · Bubble scatter: revenue vs cancellation risk (countries with ≥ 500 bookings)
*Why:* puts value (y) against risk (x) with volume as bubble size. Dashed lines at the medians split the chart into four groups. **Top-left = high revenue, low cancellation = high-value markets.**"""),
C("""big = ct[(ct.bookings >= 500) & (ct.index != 'Unknown')].copy()
xm, ym = big['cancel_rate_%'].median(), big.realised_revenue_k.median()
big['quadrant'] = np.select(
    [(big.realised_revenue_k >= ym) & (big['cancel_rate_%'] < xm), (big.realised_revenue_k >= ym)],
    ['High value, low risk', 'High value, high risk'],
    np.where(big['cancel_rate_%'] < xm, 'Low value, low risk', 'Low value, high risk'))
fig, ax = plt.subplots(figsize=(11, 6))
ax.scatter(big['cancel_rate_%'], big.realised_revenue_k, s=big.bookings / 60, alpha=.55, color='#4d98fe', edgecolor='#202020')
for c, r in big.iterrows(): ax.annotate(c, (r['cancel_rate_%'], r.realised_revenue_k), fontsize=8, ha='center', va='center')
ax.axvline(xm, ls='--', c='grey'); ax.axhline(ym, ls='--', c='grey'); ax.set_yscale('log')
ax.set_xlabel('Cancellation rate (%)'); ax.set_ylabel('Realised revenue (EUR thousand, log scale)')
ax.set_title('Guest markets: value vs cancellation risk (bubble = bookings)'); plt.show()
big.sort_values(['quadrant', 'realised_revenue_k'], ascending=[True, False])[['quadrant', 'bookings', 'cancel_rate_%', 'realised_revenue_k', 'adr_paid_stays']]"""),
M("""Note: Portugal (PRT) is the home market and has by far the most bookings and the highest cancellation rate, so it sits apart from the international markets. Comparing domestic vs international:"""),
C("""market_table('country', df.assign(country=np.where(df.country == 'PRT', 'Domestic (PRT)', 'International')))"""),
M("""### Chart 5.3 · Bar: market segment — revenue share vs booking share
*Why:* side-by-side shares show which segments bring more money than their share of bookings."""),
C("""seg = market_table('market_segment')
ax = seg[['booking_share_%', 'revenue_share_%']].plot.bar(figsize=(11, 4), color=['#a6a6a6', '#fd4b23'], rot=0)
ax.set_ylabel('% of total'); ax.set_xlabel(''); ax.set_title('Market segment: share of bookings vs share of realised revenue'); plt.show()
seg"""),
M("""### Chart 5.4 · Party type: adults-only vs family
*Why:* compares the two party types on volume, value and risk in one view."""),
C("""pt = market_table('party_type')
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, (c, lab) in zip(axes, [('bookings', 'Bookings'), ('cancel_rate_%', 'Cancellation rate (%)'),
                               ('adr_paid_stays', 'ADR (EUR)'), ('avg_nights', 'Average nights')]):
    ax.bar(pt.index, pt[c], color=['#4d98fe', '#ff72ab']); ax.set_title(lab)
plt.tight_layout(); plt.show()
pd.concat([pt, market_table('guest_group')])"""),
C("""pd.crosstab(df.party_type, df.hotel, values=df.is_canceled, aggfunc='mean').mul(100).round(1).add_suffix(' cancel %')"""),

# ---------------- correlation
M("""---
## Correlation analysis (all objectives)
### Chart C.1 · Correlation heatmap of numeric variables
*Why:* shows many pairwise relationships at once; colour makes strong links stand out."""),
C("""cols = ['is_canceled', 'lead_time', 'adr', 'total_nights', 'total_guests', 'has_kids', 'is_repeated_guest',
        'previous_cancellations', 'previous_bookings_not_canceled', 'booking_changes', 'days_in_waiting_list',
        'required_car_parking_spaces', 'total_of_special_requests']
corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1, ax=ax, mask=np.triu(np.ones_like(corr, bool), 1))
ax.set_title('Correlation between numeric variables'); plt.show()
corr['is_canceled'].drop('is_canceled').sort_values().to_frame('r with is_canceled')"""),

M("""---
## Findings to write (in your own words)

Use the tables above. One short paragraph per objective:
1. **Obj 1** – what was wrong with the data and what each fix changed (cleaning log, before/after table in notebook 02).
2. **Obj 2** – peak and off-peak months for each hotel, the busiest weekday, and what that means for staffing and low-season promotions.
3. **Obj 3** – how ADR changes by season, hotel, room type and meal package; where the revenue opportunities are.
4. **Obj 4** – the characteristics with the highest cancellation rates and the largest Cramér's V; total revenue lost and where it comes from; implications for deposit, cancellation and overbooking policy.
5. **Obj 5** – which countries, segments and party types are high value / low risk, and how marketing could target them.
6. **Obj 6** – how the dashboard pages answer each question (see the dashboard README)."""),
]

which = sys.argv[2:] or ['01', '02', '03']
if '01' in which: build(nb01, '01_data_understanding.ipynb')
if '02' in which: build(nb02, '02_data_preprocessing.ipynb')
if '03' in which: build(nb03, '03_eda.ipynb')
