Analysis of Hotel Booking Cancellation Pattern  (CCS3133 Information Visualisation)
==================================================================================

Folder contents
  data/hotels.csv                    raw data (TidyTuesday 2020-02-11, Antonio et al. 2019), 119,390 x 32
  01_data_understanding.ipynb        brief (a): source, records, variables, descriptions, data types, measurement levels
  02_data_preprocessing.ipynb        Objective 1 + new columns (season, revenue, revenue_lost, party_type ...)
  03_eda.ipynb                       Objectives 2-5 (descriptive stats, frequencies, histograms, box plots,
                                     scatter, correlation, chi-square / Cramer's V)
  clean/hotels_clean.csv             cleaned data, 118,558 x 51  (written by notebook 02)
  clean/cleaning_log.csv             every cleaning step and rows removed
  dashboard/                         Objective 6: Streamlit dashboard (app.py) + screenshots
  _build_notebooks.py                script that rebuilt notebooks 01-03 (not needed to run them)

Run order: 01 -> 02 -> 03 in Jupyter (run from this folder), then the dashboard.

Dashboard
  1. pip install -r dashboard/requirements.txt     (streamlit 1.42 or newer)
  2. cd dashboard
  3. python -m streamlit run app.py
  The world map needs an internet connection (Plotly downloads the country shapes).

Objective -> where it is answered
  Obj 1 data quality        notebook 02, dashboard page "Data quality"
  Obj 2 demand / peaks      notebook 03 section 2, dashboard page "Demand & seasons"
  Obj 3 ADR patterns        notebook 03 section 3, dashboard page "Pricing (ADR)"
  Obj 4 cancellations       notebook 03 section 4, dashboard page "Cancellations" (Cancellations & revenue lost)
  Obj 5 guest markets       notebook 03 section 5, dashboard page "Guest markets"
  Obj 6 dashboard + KPIs    dashboard page "Overview" (cancellation rate, revenue lost, ADR, booking volume)

Brief checklist (dashboard)
  Visualisations: 25+ charts (bar, line, histogram, box plot, scatter/bubble, donut, heatmap, map, area)  [needs 5]
  Filters on every page: Hotel, Arrival year, Arrival months, Market segment, Party (adults / family)   [needs 2]
  Extra controls: characteristic picker (Cancellations), map metric (Guest markets), hotel for ADR heatmap
  Titles, axis labels and legends on every chart; sidebar navigation grouped Summary / Analysis / Data.

Definitions used
  Season         Winter Dec-Feb, Spring Mar-May, Summer Jun-Aug, Autumn Sep-Nov (arrival month)
  ADR            mean daily rate of paid stays that went ahead (adr > 0, not cancelled)
  Booking value  adr x total nights
  Revenue        booking value of stays that went ahead
  Revenue lost   booking value of cancelled bookings. An upper-bound estimate: it ignores re-sold rooms and
                 kept Non Refund deposits; the figure without Non Refund bookings is also shown.
  Party type     Family = any children or babies, otherwise Adults only
  Peak/off-peak  months ranked per hotel by average room-nights per year: top 4 peak, bottom 4 off-peak
  Duplicates     31,998 identical rows are kept and flagged (is_dup_row); set DROP_DUPLICATES = True in
                 notebook 02 to drop them and re-run 02, 03 and the dashboard.

Design: colours and components follow the open-source Loopo design system by Ingot UI (MIT licence,
https://github.com/jubayer910/Loopo).
