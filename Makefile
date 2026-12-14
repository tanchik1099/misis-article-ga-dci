LATEX ?= tectonic

.PHONY: all article experiment clean

all: article

article:
	mkdir -p build
	$(LATEX) -o build article.tex

experiment:
	python3 experiment.py

clean:
	rm -rf build
