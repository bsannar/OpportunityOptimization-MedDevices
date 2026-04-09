# README

## Overview

This module provides a structured way to pull data from a Supabase table and expose it as a modular component within a larger Python software suite.

The system is designed around a few ideas:

- Supabase access is isolated in a dedicated getter
- the rest of the software interacts with data by integer `id`
- configuration determines whether Supabase is used
- configuration also determines which columns are returned
- returned data is ordered and does not include column names

This makes the data layer easier to swap, extend, and maintain.

---

## Project Structure

A typical layout looks like this:

```text
Optimization_FinalProject/
│
├── data/
│   └── MedicalDeviceSurvey.csv
│
├── data_utilities/
│   ├── __init__.py
│   ├── data_access.py
│   ├── data_config.py
│   ├── csv_data_source.py
│   ├── data_source_factory.py
│   ├── supabase_data_source.py
│   └── supabase_getter.py
│
└── test_data_utilities.py
```

## How To Call For Data

    id = [int > 0]
    data_source = create_device_data_source()
    datapoints = data_source.get_datapoints_by_id(id)

    datapoints will become a dictionary containing all values set to "True" in data_config.py in the order that the values appear in that file.
