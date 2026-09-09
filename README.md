# Spectral Data-Cube Spectral-Line Analysis

Python tools for identifying molecular/atomic spectral lines in astronomical spectral data cubes and generating velocity and moment maps.

## Overview

This project contains Python routines for analysing astronomical spectral data cubes.

Given:

1. a spectral data cube, and
2. a list of spectral lines,

the code searches for the specified spectral features and can generate velocity and moment maps for the detected emission.

The workflow was developed for analysing spectral-line emission in astronomical data cubes, with the line catalogue supplied separately through `lineli.csv`.

## My Contribution

The primary code developed in this repository consists of:

* `line.py`
* `linec.py`
* `lineli.csv`

These files implement the spectral-line detection workflow and provide the list of spectral transitions used for the analysis.

### `linec.py`

`linec.py` searches for the specified spectral lines within a selected region of the data cube defined in right ascension (RA) and declination (Dec).

The output identifies the spectral features detected in the selected spatial region.

### `line.py`

`line.py` extends the spectral-line analysis and provides functionality for generating:

* detected spectral lines
* velocity information
* moment-0 maps

The velocity and moment maps provide spatial information about the distribution and kinematics of the detected emission.

### `lineli.csv`

`lineli.csv` contains the spectral-line list used by the code.

The supplied line catalogue defines the transitions that the program searches for in the spectral cube.

## Workflow

The basic analysis workflow is:

```text
Spectral Data Cube
        │
        ▼
   Input line list
     (lineli.csv)
        │
        ▼
 Spectral-line search
        │
        ├───────────────┐
        ▼               ▼
  Detected lines    Spatial/velocity
                        analysis
                            │
                            ▼
                   Velocity / Moment maps
```

## Requirements

The analysis uses Python and astronomical data-analysis packages.

Depending on the data cube format and configuration, the required packages may include:

```text
numpy
astropy
spectral-cube
matplotlib
```

Install the commonly required packages with:

```bash
pip install numpy astropy spectral-cube matplotlib
```

## Usage

Clone the repository:

```bash
git clone https://github.com/Hello23World/-data-cubes-spectral-analysis.git
cd -data-cubes-spectral-analysis
```

Place the relevant spectral data cube and `lineli.csv` in the appropriate locations and modify the input parameters in the Python scripts as required.

Run:

```bash
python linec.py
```

for spectral-line identification in a selected RA/Dec region.

For the extended analysis including velocity and moment-map generation:

```bash
python line.py
```

The exact input parameters depend on the data cube being analysed.

## Spectral-Line Catalogue

The analysis is driven by a predefined list of spectral transitions in `lineli.csv`.

This approach allows the same analysis code to be applied to different spectral data cubes by changing the supplied line list.

## Outputs

Depending on the selected analysis, the code can provide:

* identified spectral transitions
* spectral information for selected regions
* velocity information
* moment-0 maps
* spatial distributions of detected emission

## Scope and Attribution

This repository contains code developed for spectral-line analysis of astronomical data cubes.

The primary original contribution in this repository is:

```text
line.py
linec.py
lineli.csv
```

Other files that may appear in the repository were obtained from or developed by other sources and are **not part of my original code contribution**.

## Future Improvements

Possible extensions include:

* automated line identification
* improved noise-based detection thresholds
* additional moment-map products
* uncertainty estimation
* automated generation of line reports
* support for larger line catalogues
* improved visualization of spectral-line detections

## Author

**Pragya Mohapatra**

Integrated BS-MS in Physics
Indian Institute of Science Education and Research Thiruvananthapuram

## Acknowledgements

This project makes use of established astronomical Python tools for handling and analysing spectral data cubes.

