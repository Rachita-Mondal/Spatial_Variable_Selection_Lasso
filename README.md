# Scalable Bayesian LASSO for High-Dimensional Spatial Variable Selection with Strong Selection Guarantees

This repository contains the reproducibility materials for the manuscript *Scalable Bayesian LASSO for High-Dimensional Spatial Variable Selection with Strong Selection Guarantees*.

## 1. Overview

The repository provides Python implementations of the following three methods:

- **VB-Lapl:** The proposed scalable Bayesian LASSO method for high-dimensional spatial variable selection using a hybrid variational–Gibbs algorithm.
- **VB-Gauss:** A spatial variable selection method using a Gaussian slab instead of a Laplace slab.
- **VB-NS:** A non-spatial variable selection method.

The repository also includes data-generation scripts for all simulation configurations considered in the manuscript and the main scripts for executing the three algorithms.

## 2. Software Requirements

The computational methods are implemented in Python. The following Python libraries are required:

- NumPy 
- PyTorch
- SciPy
- scikit-learn
- NetworkX
- Matplotlib

R and the Bioconductor package `breastCancerMAINZ` are required to access the real dataset.

## 3. Repository Structure

- `[data]`: Data-generation scripts for the simulation studies.
- `[VB-Lapl]`: Implementation of VB-Lapl.
- `[VB-Gauss]`: Implementation of VB-Gauss.
- `[VB-NS]`: Implementation of VB-NS.

## 4. Simulation Studies

To reproduce the simulation studies:

1. Install the required Python libraries.
2. Generate the simulated dataset under the desired simulation configuration.
3. Specify the parameter settings described in the manuscript.
4. Execute the corresponding main script for VB-Lapl, VB-Gauss, or VB-NS.
5. Repeat the analysis for the required number of simulation replicates.


## 5. Real Data

The real data application uses the publicly available MAINZ breast cancer dataset, which can be accessed through the Bioconductor R package `breastCancerMAINZ`.

The package can be installed in R using:

```r
if (!requireNamespace("BiocManager", quietly = TRUE))
    install.packages("BiocManager")

BiocManager::install("breastCancerMAINZ")

library(breastCancerMAINZ)
data(mainz)
```

The documentation is available at:

https://bioconductor.org/packages/breastCancerMAINZ/

The description of the dataset and the corresponding analysis are provided in the manuscript.


## 6. License

This repository is licensed under the MIT License.
See the [LICENSE](LICENSE) file for details.


