# Adaptive Gaussian approximation of elliptic problems

Numerical code and figures for Section 4 of the paper by Daniel Fernández and Enrique Zuazua. Run the commands below from the repository root.

The paper used Python 3.14, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.7 and mpmath 1.3.0. The solvers also use threadpoolctl. To install the Python dependencies in a virtual environment, run

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.7 mpmath==1.3.0 threadpoolctl
```

Rebuilding the figure PDFs requires pdfLaTeX with PGF and Latin Modern.

## Table 1 and Figures 1–2

Generate the seeded line and planar fits, then check the endpoint errors and print the table. The same sweep includes the random initializations and interacting sites in Section 4.3. The full run has 2,200 cases and took about 100 minutes with eight processes on the authors' machine.

```sh
python run_block_descent.py --jobs 8
python check_block_descent.py --latex
python figure_block_descent.py
python figure_planar_solutions.py
```

Figure 1 reruns one linear fit. Figure 2 reads the generated `block_descent_results.json`. [Figure 1 · Descent on a second-derivative target](paper-block_descent.pdf) · [Figure 2 · Planar fits and errors](paper-planar_solutions.pdf)

## Tables 2–3 and Figure 3

The first two commands compute the four-center and two-site fits. The third runs load-only descent from two closed pairs and checks the final states against high-precision whole-line calculations. The fourth reproduces the empty-start runs in Section 4.2.

```sh
python check_release.py
python check_two_site_release.py
python check_split_recovery.py
python run_splitting_descent.py --jobs 2
python figure_site_splitting.py
```

Figure 3 computes its local fits directly. [Figure 3 · Splitting at one and two sites](paper-site_splitting.pdf)

## Table 4

Run the fixed-grid fits first. Their evaluation counts set the comparison points for the moving-center runs. Each moving-center command generates a results file with its grouping, evaluation counts and error against the independent finite-difference reference.

```sh
python check_grid_cap.py
python run_prescribed_load_descent.py --load odd --output odd.json
python run_prescribed_load_descent.py --load odd --singleton-only --output odd-singletons.json
python run_prescribed_load_descent.py --load asymmetric --output asymmetric.json
python run_prescribed_load_descent.py --load asymmetric --singleton-only --output asymmetric-singletons.json
```
