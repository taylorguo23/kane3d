# Manuscripts for Kane3D 2.6.1rc3

These drafts by **Tianle Guo** accompany the [software snapshot](https://github.com/taylorguo23/kane3d/tree/3583d1ac8d7ae40017e0d97b7d25c28250de50d5). No journal acceptance or publication is implied.

## Software guide

[Read the 53-page PDF](Kane3D_guide.pdf) · [Download the LaTeX source and figures](Kane3D_guide_latex_source.zip)

The guide introduces Studio, distinguishes the three Hamiltonians and describes the numerical checks behind the worked examples. The [migration guide](../docs/migration.md) explains how to keep a separate v1 environment. The [validation notes](../docs/validation.md) identify which calculations require new finite-field results and what current tests establish.

## Contact energy relaxation

[Read the 15-page PDF](Contact_energy_relaxation.pdf) · [Download the LaTeX source and figures](Contact_energy_relaxation_latex_source.zip)

The theory paper compares energy-conserving and voltage probes. Its [eight-dot example](../examples/contact/eight_dot.py) uses a fixed Hamiltonian and the stored scattering inputs. Run it from the repository root with the package installed. All four percentages in the [example table](../docs/contact_response.md) use the voltage-probe conductance at the same fixed internal field. They do not measure microscopic phonon rates.

## Rebuild a paper

Extract each archive in its own directory. Both include a `README.md`, figures, numerical macros and bibliography files. Use TeX Live with pdfLaTeX and BibTeX. The guide includes the local SciPost class and bibliography style. The contact paper needs REVTeX 4.2 and the APS bibliography styles.

```bash
pdflatex -no-shell-escape -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
```

These files reproduce the typeset manuscripts. Historical study tables retain their original 2.6.0 provenance. Rebuilding the PDFs does not rerun those studies.
