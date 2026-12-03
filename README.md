# Adaptive Gaussian approximation of elliptic problems

Numerical code, figures and saved results for Section 4 and Appendix D of the paper by Daniel Fernández and Enrique Zuazua. Run the commands below from the repository root.

The descent routine called Algorithm 3.1 in the code and SIAM manuscript is Algorithm 1 in the arXiv manuscript. To install the dependencies used to verify the results in a Python 3.14.0 virtual environment, run

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.7 mpmath==1.3.0 threadpoolctl==3.6.0
```

Rebuilding the figure PDFs requires pdfLaTeX with PGF and Latin Modern.

## Table 1 and Figures 1–2

The [saved descent results](block_descent_results.json) contain the 2,200 runs, including the random initializations and interacting sites in Section 4.3. To verify the endpoint errors, print Table 1 and rebuild both figures, run

```sh
python check_block_descent.py --latex
python figure_block_descent.py
python figure_planar_solutions.py
```

Figure 1 reruns one linear fit. Figure 2 reads the saved planar endpoints. [Figure 1 · Descent on a second-derivative target](paper-block_descent.pdf) · [Figure 2 · Planar fits and errors](paper-planar_solutions.pdf)

To repeat the full sweep, run `python run_block_descent.py --jobs 8 --output new_block_descent_results.json`. It took about 100 minutes on the authors' machine. The saved file uses Python's JSON spelling `Infinity` for divergent ordinary weights at coincident centers.

## Tables 2–3 and Figure 3

The first two commands compute the four-center fits in Table 2 and the two-site fits in Section 4.2. The third reproduces Table 3 from two closed pairs and checks the final states against high-precision whole-line calculations. The fourth reproduces the empty-start runs. The repository includes the [closed-pair results](split_recovery_results.json) and [empty-start results](splitting_descent_results.json).

```sh
python check_release.py
python check_two_site_release.py
python check_split_recovery.py
python run_splitting_descent.py --jobs 2 --output new_splitting_descent_results.json
python figure_site_splitting.py
```

Figure 3 computes its local fits directly. [Figure 3 · Splitting at one and two sites](paper-site_splitting.pdf)

## Table 4

The [comparison CSV](prescribed_load_results/comparison.csv) gives the center counts, evaluation counts and relative errors for all eight entries in Table 4, plus the matched-work checkpoints in Appendix D. The [saved runs](prescribed_load_results/) include all forty fixed-grid fits and the final block parameters for each moving-center method and load.

To check a saved moving-center run against the independent finite-difference reference, run

```sh
python run_prescribed_load_descent.py --validate-only prescribed_load_results/odd.json --output checked_odd.json
```

To repeat the optimizations, run the fixed-grid fits first. Their evaluation counts set the comparison points for the moving-center runs.

```sh
python check_grid_cap.py
python run_prescribed_load_descent.py --load odd --output odd.json
python run_prescribed_load_descent.py --load odd --singleton-only --output odd-singletons.json
python run_prescribed_load_descent.py --load asymmetric --output asymmetric.json
python run_prescribed_load_descent.py --load asymmetric --singleton-only --output asymmetric-singletons.json
```
