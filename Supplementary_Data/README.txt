SUPPLEMENTARY DATA (21 November 2026)

Twelve tables of the 18 November version converted to CSV (UTF-8, comma-separated, one header row). Cell contents are
verbatim; LaTeX markup was removed (e.g. "-" for minus, ">=" for the greater-or-equal sign). The same files are in the
public repository (https://github.com/UPC-HDYang/glacier-geometry-failure-ranking, folder Supplementary_Data/).

Supplementary Data 1  Supplementary_Data_01_predictor_information_periods.csv
    Predictors and the information period used in each window (8 rows x 6 columns; Extended Data Table 1 of the 18 November version)
    Note: Design-missing values are set to zero after standardization and absorbed by unpenalized window effects. Static source observations may postdate early events, including possible overlap of IceBoost input epochs with early evaluation events; Extended Data Fig. 1 and Supplementary Table S1 report the outline-date and IceBoost-free sensitivity analyses. Imputation (second-order regional median plus a missingness indicator) and standardization use training rows only.

Supplementary Data 2  Supplementary_Data_02_event_types_top_decile.csv
    Event types among the 28 first-reported failures of 2016-2025 and their top-decile ranks under the geometry model (6 rows x 3 columns; Extended Data Table 5 of the 18 November version)
    Note: Top decile counts events whose within-region percentile under the geometry model B2 is at or above the 90th percentile. The detachment subclass is descriptive only and too few for a separate test.

Supplementary Data 3  Supplementary_Data_03_label_changes_v1_v2.csv
    Glaciers whose labels changed between v1.0 and v2.0 (24 rows x 5 columns; Supplementary Table S2 of the 18 November version)
    Note: '-': not in the risk set (an earlier or undated historical event is recorded). In v2 the training label is 'event' if the glacier's first event falls in any of the three training windows.

Supplementary Data 4  Supplementary_Data_04_synthetic_outcome_permutation_tests.csv
    Permutation tests on synthetic outcomes (5 rows x 6 columns; Supplementary Table S3 of the 18 November version)
    Note: Ten replicates per scenario-test combination, 99 permutations each; the tested comparison is FULL versus B2. Expected events per window as in the real data. Rejection counts are limited diagnostic checks, not precise estimates of type-I error.

Supplementary Data 5  Supplementary_Data_05_standardized_coefficients_B2_FULL.csv
    Standardized coefficients of the fitted B2 and FULL models (19 rows x 3 columns; Supplementary Table S4 of the 18 November version)
    Note: Coefficients per training standard deviation; L2 shrinkage applies, so magnitudes are not effect sizes. Regional effects are not shown.

Supplementary Data 6  Supplementary_Data_06_leave_one_region_out_increment.csv
    Full-model increment after leaving out one second-order region (14 rows x 3 columns; Supplementary Table S5 of the 18 November version)
    Note: All-data G = 0.076. Both models were refitted (with penalty re-selection) after removing all units of the region.

Supplementary Data 7  Supplementary_Data_07_matched_budget_capture.csv
    Reported-event capture under identical regional allocations (7 rows x 5 columns; Supplementary Table S6 of the 18 November version)
    Note: Entries are captured events out of 28. Each method selects exactly ceil(f*N_r) glaciers per region: 1,345, 6,631, 13,237 and 26,453 across all 39 regions at the four nominal budgets. The historical evaluation risk set has 132,195 glaciers. Fixed rules use decreasing area, decreasing relief or the equally weighted mean of their strict-lower regional percentiles. B0-FULL use unchanged frozen model predictions. Ties are resolved by RGI identifier. These post hoc comparisons reuse the historical catalogue.

Supplementary Data 8  Supplementary_Data_08_paired_capture_differences_B2.csv
    Paired top-decile capture differences for B2 (4 rows x 5 columns; Supplementary Table S7 of the 18 November version)
    Note: B2 only and comparator only count discordantly captured event glaciers. Differences are B2 minus comparator in percentage points (pp) of the 28 events. Intervals are the 2.5th-97.5th percentiles from 20,000 paired resamples of the 14 event-containing regions, with fixed rankings and seed 20261103. They exclude model-fitting and ascertainment uncertainty and are not independent validation.

Supplementary Data 9  Supplementary_Data_09_regional_capture_region_excluded.csv
    Regional event capture at the matched top-decile budget (39 rows x 7 columns; Supplementary Table S8 of the 18 November version)
    Note: Each held-out prediction comes from a model trained on 2000-2015 rows outside that second-order region. All 39 regions were processed; 25 contain no reported evaluation event. Captured counts use the same per-region allocation as Supplementary Data 7. The frozen B2 comparison retains all training regions and is the original temporal evaluation. Regional sample sizes vary, so pooled event capture is not the average of regional capture fractions.

Supplementary Data 10  Supplementary_Data_10_first_report_rates_by_class.csv
    First-report rates by glacier area and relief class (12 rows x 7 columns; Supplementary Table S9 of the 18 November version)
    Note: Rates are first reports per 1,000 glacier-decades (events per glacier-year x 10^4) with exact Poisson 95% intervals in brackets. Training rows are glacier-window pairs at risk in W1-W3 (5, 5 and 6 years); the 2016-2025 glaciers are the 132,195 evaluation glaciers (10 years each). Classes include their lower bound. Static RGI 7.0 attributes. Post hoc and descriptive.

Supplementary Data 11  Supplementary_Data_11_glacier_bootstrap_intervals.csv
    Glacier-bootstrap intervals for the model ladder, event capture and coefficients (30 rows x 4 columns; Supplementary Table S11 of the 18 November version)
    Note: Two hundred glacier-level Poisson(1) resamples (the stored weight vectors of the registered bootstrap), each refitting B0, B1, B2 and FULL with penalty reselection; the FULL vs B2 values reproduce the stored registered bootstrap exactly. Capture shares weight events by their bootstrap multiplicity. Coefficients are standardized and penalized (Supplementary Data 5); missingness indicators and window effects are omitted. Post hoc and descriptive.

Supplementary Data 12  Supplementary_Data_12_event_percentiles_size_matched.csv
    Percentiles of the 28 evaluation event glaciers with and without size matching (13 rows x 6 columns; Supplementary Table S12 of the 18 November version)
    Note: Strict-lower percentiles among the 132,195 evaluation glaciers. Size-matched sets restrict the comparison to the same region and within-region area class; the residual version ranks residuals from a within-region least-squares fit on log area and its square. Pooled within-region rank correlations with area: relief 0.75, mean slope -0.44, maximum elevation 0.32. Of the 28 event glaciers, 21 are in the largest area quintile of their region. Post hoc and descriptive.

