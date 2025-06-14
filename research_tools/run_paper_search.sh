#!/bin/bash

# Default number of papers to search for
NUM_PAPERS=60

# Parse command line arguments
if [ $# -gt 0 ]; then
    NUM_PAPERS=$1
fi

# Get current timestamp for the folder
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
SEARCH_DIR="search_results_${TIMESTAMP}"

echo "===== Running CDK4/6 Cancer Research Paper Search Tool ====="
echo "Number of papers to retrieve: $NUM_PAPERS"
echo "Results will be saved in folders with timestamp: ${TIMESTAMP}"
echo ""

# Step 1: Run the enhanced scholar search
echo "Step 1: Running enhanced scholar search..."
python enhanced_scholar_search.py --num_papers $NUM_PAPERS
echo ""

# Step 2: Run the improved bibtex generator
echo "Step 2: Generating BibTeX files with abstracts from search results..."
python improved_bibtex_generator.py
echo ""

# Step 3: Run the fetch complete abstracts script to get more detailed abstracts
echo "Step 3: Fetching complete abstracts for papers..."
python fetch_complete_abstracts.py
echo ""

echo "===== All processes completed ====="
echo "Results are available in:"
echo "- Latest results: cdk46_cancer_*_latest.* files"
echo "- Timestamped search results: ${SEARCH_DIR}"
echo "- Timestamped BibTeX: bibtex_results_${TIMESTAMP}"
echo "- Timestamped abstracts: abstract_results_${TIMESTAMP}" 