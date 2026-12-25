# Recheck of EPA greenhouse gas fuel records

Recomputes methane and nitrous oxide for each fuel record in EPA's Greenhouse Gas Reporting Program (2010 to 2023) from its own
inputs and lists the ones that do not add up, with the likely cause and metric tons of CO2-equivalent.

**The low coal methane is not an error.** The note under Table C-2 lets "Energy Industry" coal users apply 0.001 kg CH4/mmBtu
instead of 0.011. Such records are marked `permitted alternate`, or `alternate, eligibility unclear` outside power plants.

| File | What it does |
|---|---|
| `engine.py` | power plants and Part 75 units, from the published heat input |
| `heatcheck.py` | wrong heat inputs, from unit CO2 and EPA's hourly monitors |
| `tier12.py`, `tier34.py` | other fuel units and pulp mills |
| `findings.py` | one list, without double counting, 5 t floor |
| `run.sh` | runs all of the above |
| `corrections_test.py` | tests the rule on reports that were later corrected |
| `build_page.py`, `page.html` | the page; plants appear under code names only |
| `fetch_aa.py`, `cems/` | download the pulp-mill tables and monitor data |

`run.sh` needs the Envirofacts tables `C_` and `D_FUEL_LEVEL_INFORMATION`, `C_` and `D_CONFIGURATION_LEVEL_INFO`
(data.epa.gov/efservice), and EPA's "Emissions by Unit and Fuel Type" file as pickles. The scripts in `cems/` still contain
paths from the session they were written in.

A mismatch is a discrepancy between published numbers, not evidence of misconduct. Do not name a facility publicly before the
owner of this repository agrees. Named outputs go to `audit/private/`, which git ignores.
