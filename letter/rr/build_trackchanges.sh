#!/usr/bin/env bash
# Tracked-changes version: submitted manuscript (manuscript/submitted_v1, reconstructed to match the
# PDF submitted to AEL) against the revised journal manuscript. Deleted text is red and struck out;
# added text is blue. The submitted tables are shown in red after the new tables.
set -e
cd "$(dirname "$0")/../manuscript"
mkdir -p trackchanges
python3 ../rr/flatten_ifdefined.py manuscript.tex trackchanges/revised.tex
sed -i 's#\\input{tables/#\\input{../tables/#; s#\\input{wordcount_line}#\\input{../wordcount_line}#; s#\\IfFileExists{wordcount_line.tex}#\\IfFileExists{../wordcount_line.tex}#' trackchanges/revised.tex
cp submitted_v1/manuscript_submitted.tex trackchanges/submitted.tex
cp submitted_v1/references_submitted.bib trackchanges/references_submitted.bib
cp references.bib trackchanges/references.bib
cd trackchanges
for f in submitted revised; do latexmk -pdf -interaction=nonstopmode $f.tex >/dev/null 2>&1; done
latexdiff --flatten --type=UNDERLINE --math-markup=whole \
  --config="PICTUREENV=(?:picture|DIFnomarkup|table|tabular\*?)[\w\d*@]*" submitted.tex revised.tex > manuscript_trackchanges.tex 2>/dev/null
python3 - << 'PY'
p = 'manuscript_trackchanges.tex'; s = open(p).read()
old = (r"\clearpage\begingroup\color{red}\setcounter{table}{0}"
       r"\renewcommand{\thetable}{\arabic{table} of the submitted version (deleted)}"
       + "\n" + open('../tables/table1_signal.tex').read() + "\n" + open('../tables/table2_age.tex').read() + "\n\\endgroup\n")
i = s.rindex(r"\end{document}")
s = s[:i] + old + s[i:]
open(p, 'w').write(s)
PY
latexmk -pdf -interaction=nonstopmode manuscript_trackchanges.tex >/dev/null 2>&1
echo "tracked changes: $(pdfinfo manuscript_trackchanges.pdf | grep Pages)"
