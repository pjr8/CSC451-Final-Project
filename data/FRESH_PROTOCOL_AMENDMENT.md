# NOAA archive source amendment

The initial 2026 GHCNh archive retrieval contained a source and quality-code change. The frozen quality policy excluded every observation in the planned span. The archived initial source and exclusion counts record this result.

Use NOAA Local Climatological Data version 2 for the same USW00014740 station and calendar. Keep finite dry-bulb Celsius observations from the embedded KBDL routine METAR and special SPECI records. Convert the LCD standard-time report date with the station's UTC−05:00 offset, and verify that the result matches the day, hour, and minute in the embedded UTC weather report. Verify each LCD dry-bulb value against the decoded Celsius temperature in the weather report. Prefer tenths from the METAR T group, or use the report body's whole-degree value when the T group is absent. Reject timestamp conflicts, temperature conflicts, and missing values. Keep the last passing report per hour under the existing window rules. This checks value consistency with the original report and timestamp alignment. It makes no claim that a blank upstream quality flag passed NOAA quality control.

The original date window, daily 00:00 UTC origin rule, first 30 complete cases, and frozen seed 11 model remain the scoring specification. This source amendment was set after discovering missing legacy quality codes and before generating any forecasts or comparing accuracy. Historical training files and filters are unchanged.

- [NOAA LCDv2 station data](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2026/LCD_USW00014740_2026.csv)
- [NOAA LCDv2 documentation](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2_DOCUMENTATION.pdf)
- [NOAA Aviation Weather Center METAR and SPECI decoding](https://aviationweather.gov/help/data/)
