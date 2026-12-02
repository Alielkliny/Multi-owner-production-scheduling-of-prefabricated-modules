# Factory sequencing code for phased module deliveries

Factory sequencing of prefabricated power and cooling modules ordered by several data-center owners, where each building has its own power-on date. The scheduler searches building-block release orders with the practice schedule built in as the disagreement point of a client bargaining game, so that no client is worse off than under practice. A CP-SAT model, dispatching rules and the practice schedule are the comparison methods. Campus and building delivery events come from public data-center timelines.

## Scope of this repository

This repository holds the code of the method, the comparison methods and the evaluation, with the split,
protocol and settings files that the scripts read. It does not hold the input data, run outputs, figures or tables.

## Repository layout

| Path | Contents |
|---|---|
| `code/build_campuses.py` | Campus table and building-delivery events from the public timelines |
| `code/s13_core.py` | Instances, decoder and solvers |
| `code/s13_cpsat.py` | CP-SAT comparison model |
| `code/mcdm.py` | Practice multi-criteria scoring |
| `code/s13_experiment.py`, `s13_dev.py`, `s13_analyze.py` | Experiment runner, development comparison and paired tests |
| `code/s13_redesign.py` | The client-bounded scheduler |
| `code/s13_fresh_data.py` | Confirmation campuses |
| `code/s13_rd_*.py` | Analyses of the client-bounded scheduler: development roster, fairness front, bargaining rules, exhaustive check, global sensitivity, date-slip replay and robustness |
| `code/s13_bargain.py`, `s13_correct2.py`, `s13_extras.py` | Bargaining selection, exact correctness check and further analyses |
| `results/s13_*.json` | Splits and analysis plans read by the scripts |

## Environment

The code was run with Python 3.13 on Windows 11. Install the packages with

```
python -m pip install -r requirements.txt
```

The versions in `requirements.txt` are those of the Python environment the code was run in.

## Input data

The input data are public and are not redistributed here. Place them as follows.

- Epoch AI data-center timelines (`data_center_timelines.csv`, `data_centers.csv`) under `data_raw/epoch/`.

## Running the code

```
cd code
python build_campuses.py
python s13_dev.py
python s13_fresh_data.py
python s13_redesign.py split u_list inst_from inst_to out.csv [variant]
python s13_rd_analyze.py out.json file1.csv [...]
python s13_rd_devsup.py u variant out.csv
python s13_rd_front.py inst_from inst_to out.csv
python s13_rd_bargain.py
python s13_rd_enum.py
python s13_rd_gsa.py point_from point_to out.csv
python s13_rd_gsa_summary.py
python s13_rd_slip.py
python s13_rd_extras.py <part> <variant>
python s13_rd_revisit.py u out.csv
python s13_rd_details.py
```

Run the scripts from `code/`; they read and write `../data` and `../results`.
