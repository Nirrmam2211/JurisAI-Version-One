# This script scrapes legal acts (BNS, IDA, CrPC) from the Devgan.in website.
# It is organized into distinct sections for configuration, utility functions,
# core scraping logic, and the main execution block.

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import re
import json
import time
from pathlib import Path
from collections import defaultdict
import logging
from typing import List, Dict, Tuple

# --- 1. Headers and Configuration ---

# This dictionary drives the scraper. We're targeting BNS, IDA, and CrPC.
# The chapter_pattern has been made more flexible to find the correct links.
ACTS_CONFIG = {
    "BNS": {
        "name": "Bharatiya Nyaya Sanhita",
        "base_url": "https://devgan.in/bns/",
        "chapter_pattern": r"chapter",
        "code": "bns"
    },
    "IDA": {
        "name": "Indian Divorce Act",
        "base_url": "https://devgan.in/ida/",
        "chapter_pattern": r"chapter",
        "code": "ida"
    },
    "CrPC": {
        "name": "Code of Criminal Procedure",
        "base_url": "https://devgan.in/crpc/",
        "chapter_pattern": r"chapter",
        "code": "crpc"
    }
}

# General request settings
HEADERS = {"User-Agent": "Mozilla/5.0 (Legal-Text-Scraper/1.0)"}
DELAY = 0.5
REQUEST_RETRIES = 3
TIMEOUT = 30

# Output configuration
OUTPUT_DIR = Path("./")
ERROR_LOG = OUTPUT_DIR / "scraper_errors.log"


# Regex patterns
SECTION_RE = re.compile(r"\bSection[.\s]*([\w()-]+)\b", re.IGNORECASE)

# This is our comprehensive list of keywords to provide detailed tags for BNS, CrPC, and IDA.
META_KEYS = [
    "offence", "punishment", "cognizable", "bailable", "triable_by", "explanation", "exception",
    "FIR", "Police Investigation", "Charge Sheet", "Arrest", "Warrant", "Summons", "Search", "Seizure",
    "Magistrate", "Sessions Court", "Public Prosecutor", "Trial", "Evidence", "Examination of Witness",
    "Cross-examination", "Plea Bargaining", "Appeal", "Bail", "Trade Union", "Industry",
    "Industrial Dispute", "Lock-out", "Lay-off", "Retrenchment", "Unfair Labour Practices",
    "Notice of Change", "Conciliation Officer", "Board of Conciliation", "Court of Inquiry",
    "Arbitration", "Labour Court", "Industrial Tribunal", "National Tribunal", "Award",
    "Settlement", "Workman", "Employer"
]


# --- 2. Utility Functions ---

def setup_logging():
    """
    Sets up a robust logging system that prints to the console and saves to a file.
    """
    logger = logging.getLogger(__name__)
    if logger.hasHandlers():
        logger.handlers.clear()
        
    logger.setLevel(logging.INFO)
    
    # Create file handler
    fh = logging.FileHandler(OUTPUT_DIR / 'scraper.log')
    fh.setLevel(logging.INFO)
    
    # Create console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Create formatter and add it to the handlers
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    # Add the handlers to the logger
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger

def request_get(url: str) -> requests.Response:
    """
    A tough little function to fetch a web page with retries.
    """
    last_exc = None
    for attempt in range(REQUEST_RETRIES):
        try:
            response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            response.raise_for_status()
            return response
        except Exception as e:
            last_exc = e
            time.sleep(0.5 + attempt * 0.5)
    raise last_exc

def fetch_soup(url: str) -> BeautifulSoup:
    """Fetches a URL and returns a BeautifulSoup object."""
    response = request_get(url)
    return BeautifulSoup(response.content, "html.parser")

def clean_text(text: str) -> str:
    """
    A handy function to clean up text by removing extra whitespace.
    """
    if not text:
        return ""
    return re.sub(r'\s+', ' ', text).strip()


# --- 3. Scraping Functions ---

def get_chapter_links(base_url: str, pattern: str) -> List[Tuple[str, str]]:
    """Extract chapter links from the main page."""
    soup = fetch_soup(base_url)
    chapters = []

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if re.search(pattern, href, re.IGNORECASE):
            full_url = urljoin(base_url, href)
            title = clean_text(a.get_text()) or f"Chapter {href}"
            chapters.append((title, full_url))

    # Sort chapters by number, handling different URL formats.
    def extract_chapter_num(url):
        match = re.search(r'(?:chapter-|chapter_)(\d+)', url)
        return int(match.group(1)) if match else 999

    chapters.sort(key=lambda x: extract_chapter_num(x[1]))
    return list(dict.fromkeys(chapters)) # Deduplicate while preserving order

def find_section_headers(soup: BeautifulSoup) -> List:
    """
    Finds section headers in the page by checking various common tags.
    """
    headers = soup.find_all(re.compile(r"^h[1-6]$"))
    section_headers = [h for h in headers if SECTION_RE.search(h.get_text(" ", strip=True) or "")]

    if not section_headers:
        for tag in soup.find_all(["p", "div", "strong", "b", "span"]):
            text = tag.get_text(" ", strip=True)
            if SECTION_RE.search(text) and len(text) < 200:
                section_headers.append(tag)

    return section_headers

def extract_following_content(start_tag, all_headers: List) -> str:
    """
    Extracts all text following a section header until the next header.
    """
    content_parts = []
    for sibling in start_tag.find_next_siblings():
        if sibling in all_headers:
            break
        text = clean_text(sibling.get_text(" ", strip=True))
        if text:
            content_parts.append(text)

    return " ".join(content_parts)

def parse_metadata(text: str) -> Dict[str, str]:
    """
    Extracts key metadata (like Punishment, Offence, etc.) from section text
    and also tags the section by searching for keywords.
    """
    if not text:
        return {}

    meta = {}
    # Define patterns for specific key-value metadata
    patterns = {
        "offence": r"(Offence[.\s:—-]+)(.+?)(?=\n[A-Z][a-z]+[.\s:—-]|$)",
        "punishment": r"(Punishment[.\s:—-]+)(.+?)(?=\n[A-Z][a-z]+[.\s:—-]|$)",
        "penalty": r"(Penalty[.\s:—-]+)(.+?)(?=\n[A-Z][a-z]+[.\s:—-]|$)",
        "fine": r"(Fine[.\s:—-]+)(.+?)(?=\n[A-Z][a-z]+[.\s:—-]|$)",
        "cognizable": r"(Cogniz(?:e|a)ble[.\s:—-]*)(.+?)(?=\n|$)",
        "bailable": r"(Bailable[.\s:—-]*)(.+?)(?=\n|$)",
        "triable_by": r"(Triable\s+by[.\s:—-]*)(.+?)(?=\n|$)",
        "explanation": r"(Explanation[.\s:—-]+)(.+?)(?=\n[A-Z][a-z]+[.\s:—-]|$)",
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            meta[key] = clean_text(match.group(2))
            
    # Add tagging logic using the comprehensive META_KEYS list
    tags = []
    text_lower = text.lower()
    for keyword in META_KEYS:
        # We search for the keyword as a whole word (\b is a word boundary).
        if re.search(r'\b' + re.escape(keyword.lower()) + r'\b', text_lower):
            tags.append(keyword)
    if tags:
        # Remove duplicates and sort the tags alphabetically.
        meta['tags'] = sorted(list(set(tags)))

    return meta

def extract_sections_from_chapter(chapter_soup: BeautifulSoup, chapter_url: str) -> List[Dict]:
    """
    Takes a chapter page, finds all section headers, and extracts content for each.
    """
    sections = []
    headers = find_section_headers(chapter_soup)

    if not headers:
        full_text = clean_text(chapter_soup.get_text(" ", strip=True))
        sections.append({
            "section_number": None,
            "section_title": "Full Chapter Content",
            "section_text": full_text[:5000],
            "section_url": chapter_url,
            "meta": {}
        })
        return sections

    for header in headers:
        header_text = clean_text(header.get_text(" ", strip=True))
        content = extract_following_content(header, headers)
        section_num = None
        match = SECTION_RE.search(header_text)
        if match:
            section_num = match.group(1)

        full_text = f"{header_text} {content}"
        metadata = parse_metadata(full_text)

        sections.append({
            "section_number": section_num,
            "section_title": header_text,
            "section_text": content,
            "section_url": None,
            "meta": metadata
        })

    return sections

def scrape_act(act_code: str, config: Dict, logger) -> List[Dict]:
    """Scrapes all chapters and sections for a given act."""
    logger.info(f"Starting scrape of {config['name']}")
    try:
        chapters = get_chapter_links(config['base_url'], config['chapter_pattern'])
        logger.info(f"Found {len(chapters)} chapters for {act_code}")
        all_sections = []

        for chapter_title, chapter_url in chapters:
            logger.info(f"Scraping chapter: {chapter_title}")
            try:
                chapter_soup = fetch_soup(chapter_url)
                sections = extract_sections_from_chapter(chapter_soup, chapter_url)

                for section in sections:
                    section.update({
                        "act_name": config['name'],
                        "act_code": act_code,
                        "chapter_title": chapter_title,
                        "chapter_url": chapter_url
                    })
                all_sections.extend(sections)
                logger.info(f"Extracted {len(sections)} sections from this chapter.")
                time.sleep(DELAY)
            except Exception as e:
                logger.error(f"Error scraping chapter {chapter_url}: {e}", exc_info=True)
                continue

        logger.info(f"Completed {act_code}: {len(all_sections)} total sections found.")
        return all_sections
    except Exception as e:
        logger.error(f"FATAL: Failed to scrape {act_code}: {e}", exc_info=True)
        return []

# --- 4. Main Execution ---

def main():
    """Main execution function."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    logger = setup_logging()

    logger.info("Starting Legal Acts Scraping Project")
    logger.info(f"Output directory: {OUTPUT_DIR.resolve()}")

    errors = []
    act_counts = defaultdict(int)
    total_records = 0

    # Scrape each act and save it to its own file
    for act_code, config in ACTS_CONFIG.items():
        try:
            sections = scrape_act(act_code, config, logger)
            if sections:
                # Define the output file for this specific act
                output_filename = OUTPUT_DIR / f"{act_code}.json"
                try:
                    # Save the list of sections as a JSON array
                    with open(output_filename, "w", encoding="utf-8") as f:
                        json.dump(sections, f, ensure_ascii=False, indent=4)
                    
                    logger.info(f"Successfully saved {len(sections)} records for {act_code} to {output_filename.resolve()}")
                    act_counts[act_code] = len(sections)
                    total_records += len(sections)

                except Exception as e:
                    error_msg = f"Error saving JSON for {act_code}: {e}"
                    logger.error(error_msg, exc_info=True)
                    errors.append(error_msg)
        
        except Exception as e:
            error_msg = f"Failed to scrape {act_code}: {e}"
            logger.error(error_msg, exc_info=True)
            errors.append(error_msg)

    # Save error log if any errors occurred
    if errors:
        try:
            with open(ERROR_LOG, "w", encoding="utf-8") as f:
                f.write("\n".join(errors))
            logger.info(f"Saved {len(errors)} errors to {ERROR_LOG.resolve()}")
        except Exception as e:
            logger.error(f"Could not save error log: {e}", exc_info=True)

    # Print summary
    print("\n" + "="*20 + " SCRAPING SUMMARY " + "="*20)
    print(f"Total records scraped: {total_records}")
    print(f"Total errors logged: {len(errors)}")

    print("\nSections per act:")
    for act, count in act_counts.items():
        print(f"- {act}: {count} sections")

    print("\nOutput files:")
    for act_code in ACTS_CONFIG:
        print(f"- Data for {act_code}: {(OUTPUT_DIR / f'{act_code}.json').resolve()}")

    if errors:
        print(f"- Errors: {ERROR_LOG.resolve()}")
    print(f"- Log: {(OUTPUT_DIR / 'scraper.log').resolve()}")
    print("=" * 58 + "\n")

if __name__ == "__main__":
    main()