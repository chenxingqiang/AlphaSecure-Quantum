#!/usr/bin/env python3
import os
import json
import requests
import re
import argparse
from datetime import datetime
import time
from bs4 import BeautifulSoup

# API keys
SERPAPI_KEY = "082111056d72a84aec957a8211707fdc072d2655d6df8050fc95a0ddb8f45497"
CROSSREF_EMAIL = "xqchen@ustc.edu.cn"  # For polite Crossref API usage

def search_google_scholar(query, num_results=10):
    """
    Search Google Scholar using SerpAPI
    
    Args:
        query (str): Search query
        num_results (int): Number of results to return
        
    Returns:
        list: Search results list with enhanced abstract information
    """
    base_url = "https://serpapi.com/search"

    params = {
        "engine": "google_scholar",
        "q": query,
        "api_key": SERPAPI_KEY,
        "num": num_results,
        "as_ylo": 2015,  # 2015 and later for quantum computing papers
        "as_yhi": 2025,  # Until 2024
        "hl": "en"
    }

    try:
        print(f"Searching for: {query}")
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        results = response.json()

        if "organic_results" in results:
            enhanced_results = []
            
            # Enhance results with more complete abstracts
            for i, paper in enumerate(results["organic_results"]):
                print(f"Processing result {i+1}/{len(results['organic_results'])}: {paper.get('title', 'No title')[:50]}...")
                
                # Try to get a more complete abstract
                enhanced_paper = enhance_paper_with_abstract(paper)
                enhanced_results.append(enhanced_paper)
                
                # Sleep briefly to avoid rate limiting
                time.sleep(1)
                
            return enhanced_results
        else:
            print(f"No results found for query: {query}")
            return []

    except requests.exceptions.RequestException as e:
        print(f"Error during API request: {e}")
        return []

def enhance_paper_with_abstract(paper):
    """
    Enhance paper with more complete abstract information
    
    Args:
        paper (dict): Original paper information from Google Scholar
        
    Returns:
        dict: Enhanced paper with more complete abstract
    """
    # First, check if we already have a snippet (partial abstract)
    snippet = paper.get("snippet", "")
    
    # If there's a link to the paper, try to get a more complete abstract
    link = paper.get("link", "")
    title = paper.get("title", "")
    
    # Extract author information
    authors = extract_authors_from_paper(paper)
    
    # Try to get a better abstract using Crossref API
    better_abstract = fetch_abstract_via_crossref(title, authors)
    
    # If Crossref didn't work and we have a link, try SerpAPI general search
    if not better_abstract and link:
        better_abstract = fetch_abstract_via_serpapi(title, link)
    
    # Update the paper with the best abstract we could find
    if better_abstract:
        # Keep the original snippet
        paper["original_snippet"] = snippet
        # Add the enhanced abstract
        paper["abstract"] = better_abstract
        # Also update the snippet field for backward compatibility
        paper["snippet"] = better_abstract
        print(f"  -> Enhanced abstract found ({len(better_abstract)} chars)")
    else:
        # If we couldn't find a better abstract, just use the original snippet
        paper["abstract"] = snippet
        print(f"  -> Using original snippet as abstract ({len(snippet)} chars)")
    
    return paper

def extract_authors_from_paper(paper):
    """Extract author information from paper data"""
    pub_info = paper.get("publication_info", {})
    authors = pub_info.get("authors", [])
    
    # If no authors in the authors field, try to extract from summary
    if not authors and "summary" in pub_info:
        summary = pub_info["summary"]
        # Try to extract authors from the summary (usually before the dash)
        parts = summary.split("-")
        if parts:
            potential_authors = parts[0].strip()
            # Split by common separators
            author_list = re.split(r',|\u2026', potential_authors)
            authors = [a.strip() for a in author_list if a.strip()]
    
    return authors

def fetch_abstract_via_crossref(title, authors):
    """
    Fetch abstract using Crossref API
    
    Args:
        title (str): Paper title
        authors (list): List of author names
        
    Returns:
        str or None: Abstract text if found, None otherwise
    """
    print(f"  -> Searching Crossref for: {title[:50]}...")
    
    # Prepare query - use first author's last name and title
    first_author = ""
    if authors:
        if isinstance(authors[0], dict) and "name" in authors[0]:
            first_author = authors[0]["name"]
        elif isinstance(authors[0], str):
            first_author = authors[0]
            
        # Extract last name if possible
        if " " in first_author:
            first_author = first_author.split()[-1]  # Get last name
    
    # Build query URL
    base_url = "https://api.crossref.org/works"
    query = f"{first_author} {title}"
    
    params = {
        "query": query,
        "rows": 3,  # Get top 3 results
        "mailto": CROSSREF_EMAIL  # Be polite
    }
    
    try:
        response = requests.get(base_url, params=params)
        data = response.json()
        
        if "message" in data and "items" in data["message"] and data["message"]["items"]:
            items = data["message"]["items"]
            
            # Find best match
            for item in items:
                if "abstract" in item:
                    # Clean up the abstract (remove HTML tags)
                    abstract = BeautifulSoup(item["abstract"], "html.parser").get_text()
                    print(f"  -> Found abstract via Crossref!")
                    return abstract
        
        print(f"  -> No abstract found via Crossref")
        return None
    
    except Exception as e:
        print(f"  -> Error fetching from Crossref: {e}")
        return None

def fetch_abstract_via_serpapi(title, url):
    """
    Try to fetch a more complete abstract using SerpAPI's Google search
    
    Args:
        title (str): Paper title
        url (str): URL to the paper
        
    Returns:
        str or None: Abstract text if found, None otherwise
    """
    print(f"  -> Searching for full abstract via SerpAPI for: {title[:50]}...")
    
    # If we have a URL, use it in the query for better results
    query = f"{title} abstract"
    if url:
        domain = url.split("//")[1].split("/")[0]  # Extract domain from URL
        query += f" site:{domain}"
    
    params = {
        "engine": "google",
        "q": query,
        "api_key": SERPAPI_KEY,
        "num": 3  # Limit to top 3 results
    }
    
    try:
        response = requests.get("https://serpapi.com/search", params=params)
        data = response.json()
        
        if "organic_results" in data and data["organic_results"]:
            # Look for abstract in snippet or description
            for result in data["organic_results"]:
                if "snippet" in result and len(result["snippet"]) > 200:  # Require longer snippet
                    print(f"  -> Found improved abstract via SerpAPI!")
                    return result["snippet"]
        
        print(f"  -> No improved abstract found via SerpAPI")
        return None
    
    except Exception as e:
        print(f"  -> Error fetching from SerpAPI: {e}")
        return None

def format_reference(paper):
    """Format paper information as a reference"""
    title = paper.get("title", "")

    # Extract authors
    authors = paper.get("publication_info", {}).get("authors", [])
    if not authors and "authors" in paper:
        authors = paper["authors"]

    author_names = []
    for author in authors:
        if isinstance(author, dict) and "name" in author:
            author_names.append(author["name"])
        elif isinstance(author, str):
            author_names.append(author)

    # Format author list
    if len(author_names) > 3:
        authors_str = f"{author_names[0]}, {author_names[1]}, et al."
    else:
        authors_str = ", ".join(author_names)

    # Extract year
    year = ""
    pub_info = paper.get("publication_info", {})
    if "summary" in pub_info:
        # Try to extract year from summary
        summary = pub_info["summary"]
        year_match = re.search(r'20\d{2}', summary)
        if year_match:
            year = year_match.group(0)

    if not year and "year" in paper:
        year = paper["year"]

    if not year:
        year = str(datetime.now().year)  # Default to current year

    # Extract journal/conference information
    venue = ""
    if "venue" in paper:
        venue = paper["venue"]
    elif "publisher" in pub_info:
        venue = pub_info["publisher"]
    elif "summary" in pub_info:
        venue = pub_info["summary"].split(",")[0]

    # Extract link
    link = paper.get("link", "")

    # Format reference
    reference = f"{authors_str} ({year}). {title}. "
    if venue:
        reference += f"{venue}. "
    if link:
        reference += f"Retrieved from {link}"

    return reference

def analyze_relevance(paper, keywords):
    """Analyze paper relevance based on keywords"""
    title = paper.get("title", "").lower()
    
    # Use enhanced abstract if available, otherwise use snippet
    abstract = paper.get("abstract", "").lower()
    if not abstract:
        abstract = paper.get("snippet", "").lower()

    score = 0
    matched_keywords = []

    for keyword, weight in keywords:
        keyword_lower = keyword.lower()
        if keyword_lower in title:
            score += weight * 2  # Title match has double weight
            matched_keywords.append(keyword)
        elif keyword_lower in abstract:
            score += weight
            matched_keywords.append(keyword)

    return score, matched_keywords

def get_quantum_crypto_keywords():
    """Get keywords related to quantum cryptography and circuit optimization"""
    
    # Quantum fault-tolerant computing keywords
    quantum_ft_keywords = [
        ("T-gate optimization", 20),
        ("quantum fault-tolerant", 18),
        ("surface code", 15),
        ("magic state distillation", 18),
        ("Clifford+T circuits", 20),
        ("T-count minimization", 20),
        ("quantum error correction", 15),
        ("non-Clifford gates", 18),
        ("quantum circuit synthesis", 16),
        ("fault-tolerant quantum computing", 18),
    ]
    
    # Reinforcement learning and optimization keywords
    rl_optimization_keywords = [
        ("reinforcement learning", 15),
        ("AlphaTensor", 20),
        ("tensor decomposition", 18),
        ("Waring decomposition", 20),
        ("symmetric tensor", 16),
        ("deep reinforcement learning", 15),
        ("circuit optimization", 18),
        ("automated circuit design", 16),
        ("quantum circuit optimization", 20),
        ("multi-objective optimization", 14),
    ]
    
    # Quantum cryptography keywords
    quantum_crypto_keywords = [
        ("quantum cryptography", 18),
        ("homomorphic encryption", 16),
        ("zero-knowledge proof", 16),
        ("post-quantum cryptography", 18),
        ("quantum-safe cryptography", 16),
        ("BGV scheme", 15),
        ("CKKS scheme", 15),
        ("zk-SNARK", 16),
        ("Kyber", 14),
        ("Dilithium", 14),
        ("lattice-based cryptography", 15),
        ("quantum AES", 14),
        ("quantum SHA", 14),
    ]
    
    # Security and gadgetization keywords
    security_keywords = [
        ("gadgetization", 18),
        ("security-preserving", 16),
        ("side-channel resistance", 14),
        ("cryptographic security", 16),
        ("confusion and diffusion", 14),
        ("randomization techniques", 13),
        ("modular decomposition", 15),
        ("Hadamard gadget", 16),
        ("measurement-based", 14),
        ("adaptive partitioning", 15),
    ]
    
    # Combine all keywords and remove duplicates
    all_keywords = quantum_ft_keywords + rl_optimization_keywords + quantum_crypto_keywords + security_keywords
    unique_keywords = []
    seen_keywords = set()
    
    for keyword, weight in all_keywords:
        if keyword.lower() not in seen_keywords:
            unique_keywords.append((keyword, weight))
            seen_keywords.add(keyword.lower())
    
    return unique_keywords

def generate_search_queries():
    """Generate search queries for quantum cryptography and circuit optimization"""
    
    # Core quantum circuit optimization queries
    core_queries = [
        '"T-gate optimization" AND "quantum circuit" AND ("reinforcement learning" OR "machine learning")',
        '"AlphaTensor" AND "quantum" AND "tensor decomposition"',
        '"Clifford+T" AND "optimization" AND ("synthesis" OR "minimization")',
        '"quantum fault-tolerant" AND "T-count" AND "optimization"',
        '"magic state distillation" AND "T-gate" AND "cost"',
    ]
    
    # Quantum cryptography optimization queries
    crypto_queries = [
        '"quantum cryptography" AND "circuit optimization" AND "T-gate"',
        '"homomorphic encryption" AND "quantum circuit" AND "optimization"',
        '"zero-knowledge proof" AND "quantum" AND "circuit synthesis"',
        '"post-quantum cryptography" AND "quantum implementation" AND "optimization"',
        '"BGV" OR "CKKS" AND "quantum circuit" AND "T-count"',
        '"zk-SNARK" AND "quantum circuit" AND "optimization"',
        '"Kyber" OR "Dilithium" AND "quantum implementation"',
    ]
    
    # Security-preserving optimization queries
    security_queries = [
        '"gadgetization" AND "quantum circuit" AND "T-gate"',
        '"security-preserving" AND "circuit optimization" AND "quantum"',
        '"side-channel" AND "quantum cryptography" AND "optimization"',
        '"Hadamard gadget" AND "T-count" AND "optimization"',
        '"measurement-based" AND "quantum circuit" AND "gadget"',
    ]
    
    # Tensor decomposition and mathematical queries
    math_queries = [
        '"Waring decomposition" AND "quantum" AND "tensor"',
        '"symmetric tensor decomposition" AND "quantum circuit"',
        '"tensor rank" AND "quantum gate" AND "optimization"',
        '"multilinear algebra" AND "quantum circuit synthesis"',
    ]
    
    # Reinforcement learning in quantum computing queries
    rl_quantum_queries = [
        '"reinforcement learning" AND "quantum circuit synthesis"',
        '"deep learning" AND "quantum gate optimization"',
        '"neural network" AND "quantum circuit" AND "T-gate"',
        '"automated discovery" AND "quantum circuit" AND "optimization"',
    ]
    
    # Combine all queries
    all_queries = core_queries + crypto_queries + security_queries + math_queries + rl_quantum_queries
    
    return all_queries

def generate_detailed_markdown(analyzed_papers, keywords, search_queries, timestamp):
    """Generate detailed Markdown report of search results"""
    markdown = f"# Quantum Cryptography and Circuit Optimization Literature Search\n\n"

    # Add search information
    markdown += f"## Search Information\n\n"
    markdown += f"**Date:** {timestamp}\n\n"
    markdown += f"**Number of Papers:** {len(analyzed_papers)}\n\n"
    markdown += f"**Research Focus:** AlphaSecure-Quantum: Reinforcement Learning for T-Gate Optimization in Quantum Cryptographic Circuits\n\n"
    
    markdown += f"**Search Queries:**\n\n"
    for query in search_queries:
        markdown += f"- {query}\n"

    markdown += f"\n**Keywords and Weights:**\n\n"
    for keyword, weight in keywords:
        markdown += f"- {keyword}: {weight}\n"

    # Add search results
    markdown += f"\n## Top Relevant Papers\n\n"

    for i, (paper, score, matched_keywords) in enumerate(analyzed_papers, 1):
        reference = format_reference(paper)
        markdown += f"### {i}. {paper.get('title', 'No Title')}\n\n"
        markdown += f"**Reference:** {reference}\n\n"
        markdown += f"**Relevance Score:** {score}\n\n"
        markdown += f"**Matched Keywords:** {', '.join(matched_keywords)}\n\n"
        
        # Use enhanced abstract if available
        abstract = paper.get("abstract", paper.get("snippet", "No abstract available"))
        markdown += f"**Abstract:** {abstract}\n\n"

        # Add link
        if "link" in paper:
            markdown += f"**Link:** [{paper['link']}]({paper['link']})\n\n"

        # Add citation information
        if "cited_by" in paper and "value" in paper["cited_by"]:
            markdown += f"**Cited by:** {paper['cited_by']['value']} papers\n\n"

        markdown += f"---\n\n"

    return markdown

def generate_categorized_references(analyzed_papers, timestamp):
    """Generate categorized references for different research areas"""
    # Define categories based on the paper's structure
    categories = {
        "量子容错计算与T门优化": [
            "t-gate optimization", "quantum fault-tolerant", "surface code", "magic state distillation",
            "clifford+t circuits", "t-count minimization", "quantum error correction", "non-clifford gates"
        ],
        
        "强化学习与电路优化": [
            "reinforcement learning", "alphatensor", "tensor decomposition", "deep reinforcement learning",
            "circuit optimization", "automated circuit design", "quantum circuit optimization", "neural network"
        ],
        
        "量子密码学应用": [
            "quantum cryptography", "homomorphic encryption", "zero-knowledge proof", "post-quantum cryptography",
            "bgv scheme", "ckks scheme", "zk-snark", "kyber", "dilithium", "lattice-based cryptography"
        ],
        
        "安全性保持与Gadgetization": [
            "gadgetization", "security-preserving", "side-channel resistance", "cryptographic security",
            "hadamard gadget", "measurement-based", "adaptive partitioning", "randomization techniques"
        ],
        
        "张量分解与数学方法": [
            "waring decomposition", "symmetric tensor decomposition", "tensor rank", "multilinear algebra",
            "symmetric tensor", "tensor decomposition"
        ]
    }

    # Initialize categorized papers
    categorized_papers = {category: [] for category in categories}

    # Categorize papers
    for paper, score, keywords in analyzed_papers:
        title = paper.get("title", "").lower()
        
        # Use enhanced abstract if available
        abstract = paper.get("abstract", "").lower()
        if not abstract:
            abstract = paper.get("snippet", "").lower()
            
        content = title + " " + abstract
        
        for category, category_keywords in categories.items():
            if any(kw in content for kw in category_keywords):
                categorized_papers[category].append((paper, score, keywords))

    # Generate Markdown
    markdown = f"# AlphaSecure-Quantum 相关文献分类整理\n\n"
    markdown += f"**生成时间:** {timestamp}\n\n"
    markdown += f"**论文主题:** 量子密码电路的强化学习T门优化\n\n"

    for category, papers in categorized_papers.items():
        if papers:
            markdown += f"## {category}\n\n"
            for i, (paper, score, _) in enumerate(sorted(papers, key=lambda x: x[1], reverse=True), 1):
                reference = format_reference(paper)
                markdown += f"{i}. {reference}\n\n"

    return markdown

def generate_bibtex_references(analyzed_papers, timestamp):
    """Generate BibTeX format references"""
    bibtex = f"% BibTeX references for AlphaSecure-Quantum paper\n"
    bibtex += f"% Generated on: {timestamp}\n\n"
    
    for i, (paper, score, _) in enumerate(analyzed_papers, 1):
        title = paper.get("title", "").replace("{", "").replace("}", "")
        
        # Extract authors
        authors = paper.get("publication_info", {}).get("authors", [])
        author_names = []
        for author in authors:
            if isinstance(author, dict) and "name" in author:
                author_names.append(author["name"])
            elif isinstance(author, str):
                author_names.append(author)
        
        authors_str = " and ".join(author_names) if author_names else "Unknown"
        
        # Extract year
        year = ""
        pub_info = paper.get("publication_info", {})
        if "summary" in pub_info:
            summary = pub_info["summary"]
            year_match = re.search(r'20\d{2}', summary)
            if year_match:
                year = year_match.group(0)
        
        if not year:
            year = "2024"  # Default year
        
        # Generate citation key
        first_author = author_names[0].split()[-1] if author_names else "unknown"
        cite_key = f"{first_author.lower()}{year}quantum{i}"
        
        # Extract venue
        venue = ""
        if "venue" in paper:
            venue = paper["venue"]
        elif "publisher" in pub_info:
            venue = pub_info["publisher"]
        
        # Generate BibTeX entry
        bibtex += f"@article{{{cite_key},\n"
        bibtex += f"  title={{{title}}},\n"
        bibtex += f"  author={{{authors_str}}},\n"
        bibtex += f"  year={{{year}}},\n"
        if venue:
            bibtex += f"  journal={{{venue}}},\n"
        if "link" in paper:
            bibtex += f"  url={{{paper['link']}}},\n"
        bibtex += f"  note={{Relevance score: {score}}}\n"
        bibtex += f"}}\n\n"
    
    return bibtex

def save_to_file(content, filename):
    """Save content to a file"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Saved to {filename}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Search for academic papers related to AlphaSecure-Quantum research")
    parser.add_argument("--num_papers", type=int, default=80, help="Number of papers to retrieve (default: 80)")
    args = parser.parse_args()

    # Generate timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    formatted_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Create a timestamped directory
    timestamp_dir = f"quantum_crypto_search_{timestamp}"
    os.makedirs(timestamp_dir, exist_ok=True)
    
    # Get keywords
    print("Extracting quantum cryptography and circuit optimization keywords...")
    keywords = get_quantum_crypto_keywords()

    # Generate search queries
    search_queries = generate_search_queries()

    # Calculate papers per query
    papers_per_query = max(4, args.num_papers // len(search_queries))

    all_papers = []

    for query in search_queries:
        print(f"\nSearching for: {query}")
        results = search_google_scholar(query, num_results=papers_per_query)
        all_papers.extend(results)
        time.sleep(2)  # Avoid API rate limits

    # Remove duplicates
    unique_papers = []
    seen_titles = set()

    for paper in all_papers:
        title = paper.get("title", "")
        if title and title not in seen_titles:
            seen_titles.add(title)
            unique_papers.append(paper)

    # Analyze relevance and sort
    analyzed_papers = []
    for paper in unique_papers:
        relevance_score, matched_keywords = analyze_relevance(paper, keywords)
        if relevance_score > 0:  # Only keep relevant papers
            analyzed_papers.append((paper, relevance_score, matched_keywords))

    # Sort by relevance
    analyzed_papers.sort(key=lambda x: x[1], reverse=True)

    # Limit paper count
    analyzed_papers = analyzed_papers[:args.num_papers]

    # Output results
    print(f"\n=== Found {len(analyzed_papers)} relevant academic papers ===\n")

    for i, (paper, score, matched_keywords) in enumerate(analyzed_papers[:10], 1):
        reference = format_reference(paper)
        print(f"{i}. {reference}")
        print(f"   Relevance score: {score}")
        print(f"   Matched keywords: {', '.join(matched_keywords)}")
        
        # Print first 200 chars of abstract
        abstract = paper.get("abstract", paper.get("snippet", "No abstract"))
        print(f"   Abstract: {abstract[:200]}...\n")

    if len(analyzed_papers) > 10:
        print(f"... and {len(analyzed_papers) - 10} more papers (see generated files)\n")

    # Generate filenames
    results_filename = "quantum_crypto_search_results.md"
    categorized_filename = "quantum_crypto_categorized_references.md"
    bibtex_filename = "quantum_crypto_references.bib"
    data_filename = "quantum_crypto_search_data.json"

    # Generate files
    detailed_markdown = generate_detailed_markdown(analyzed_papers, keywords, search_queries, formatted_timestamp)
    categorized_markdown = generate_categorized_references(analyzed_papers, formatted_timestamp)
    bibtex_content = generate_bibtex_references(analyzed_papers, formatted_timestamp)
    
    # Save files in the timestamped directory
    save_to_file(detailed_markdown, os.path.join(timestamp_dir, results_filename))
    save_to_file(categorized_markdown, os.path.join(timestamp_dir, categorized_filename))
    save_to_file(bibtex_content, os.path.join(timestamp_dir, bibtex_filename))

    # Save raw data for further analysis
    with open(os.path.join(timestamp_dir, data_filename), "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": formatted_timestamp,
            "search_queries": search_queries,
            "keywords": keywords,
            "papers": [p[0] for p in analyzed_papers]
        }, f, indent=2)
    print(f"Saved data in folder: {timestamp_dir}")

    # Save latest versions without timestamp in the main directory
    save_to_file(detailed_markdown, "quantum_crypto_search_results_latest.md")
    save_to_file(categorized_markdown, "quantum_crypto_categorized_references_latest.md")
    save_to_file(bibtex_content, "quantum_crypto_references_latest.bib")
    with open("quantum_crypto_search_data_latest.json", "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": formatted_timestamp,
            "search_queries": search_queries,
            "keywords": keywords,
            "papers": [p[0] for p in analyzed_papers]
        }, f, indent=2)

if __name__ == "__main__":
    main() 