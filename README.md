# CS301 Project: Minimum Area Polygonization (Group 67)

Given n points in the plane, find a simple polygon whose vertices are exactly those points and whose area is as small as possible. The problem is NP-hard (Fekete, 2000).

## Layout
```
CS301_Project_Supplementary_Materials_Group67/
├── Source_Codes/
│   ├── geometry.py      exact integer predicates, shoelace area, simplicity checker
│   ├── generator.py     random instance generator (Section 4)
│   ├── brute_force.py   exact backtracking algorithm (Section 2.1)
│   ├── heuristic.py     greedy sweep-insertion heuristic (Section 2.2)
│   ├── test_map.py      functional tests (Section 7)
│   ├── performance.py   running-time experiment (Section 5)
│   ├── quality.py       solution-quality experiment (Section 6)
│   └── extra_checks.py  two small measurements quoted in Section 8
└── Experiment_Results/  CSVs and charts written by the experiment scripts
```

## Running
Requires Python 3.10 or later. The experiment scripts also need matplotlib (`pip install matplotlib`).
```
cd CS301_Project_Supplementary_Materials_Group67/Source_Codes
python -m unittest -v test_map   # functional tests
python performance.py            # Section 5 -> Experiment_Results/performance.{csv,png}
python quality.py                # Section 6 -> Experiment_Results/quality*.csv, quality.png
python extra_checks.py           # Section 8 -> prints to the terminal
python generator.py 20 1         # print a random 20-point instance (seed 1)
```

## Submission
`CS301_Project_Submission_Group67.zip` must contain `CS301_Project_Report_Group67.pdf`, `CS301_Project_Presentation_Group67.pdf` and the `CS301_Project_Supplementary_Materials_Group67/` folder.
