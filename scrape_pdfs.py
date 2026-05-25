# scrape_pdfs.py
import os
import time
import requests
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
from urllib.parse import urljoin

# --- Configuration ---
BASE_URL = (
    "https://www.tn.gov/tenncare/policy-guidelines"
    "/eligibility-policy/families-and-children-manual.html"
)
OUTPUT_DIR = "tenncare_pdfs"
DOMAIN = "https://www.tn.gov"


def get_driver():
    """
    Launch headless Chrome browser.
    Mimics real browser — bypasses SSL/bot detection.
    """
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option(
        "excludeSwitches", ["enable-automation"]
    )
    options.add_experimental_option(
        "useAutomationExtension", False
    )
    options.add_argument(
        "user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    
    # Remove webdriver fingerprint
    driver.execute_script(
        "Object.defineProperty(navigator, 'webdriver', "
        "{get: () => undefined})"
    )
    
    return driver


def get_pdf_links(driver) -> list:
    """
    Uses Selenium to load the page and extract PDF links.
    Returns list of (filename, url) tuples.
    """
    print(f"Loading page: {BASE_URL}\n")
    driver.get(BASE_URL)
    
    # Wait for page to fully render
    time.sleep(3)
    
    # Find all links ending in .pdf
    anchors = driver.find_elements(By.TAG_NAME, "a")
    
    pdf_links = []
    seen_urls = set()
    
    for anchor in anchors:
        href = anchor.get_attribute("href") or ""
        
        if not href.lower().endswith(".pdf"):
            continue
        
        if href in seen_urls:
            continue
        
        seen_urls.add(href)
        
        # Build absolute URL
        if not href.startswith("http"):
            href = urljoin(DOMAIN, href)
        
        # Get link text for filename
        link_text = anchor.text.strip()
        if not link_text:
            link_text = href.split("/")[-1].replace(".pdf", "")
        
        # Sanitize filename
        safe_name = (
            link_text
            .replace(" ", "_")
            .replace("/", "-")
            .replace("\\", "-")
            .replace(":", "")
            .replace("?", "")
            .replace("&", "and")
            .replace(".", "_")
        )
        safe_name += ".pdf"
        
        pdf_links.append((safe_name, href))
        print(f"  Found: {link_text}")
        print(f"    URL: {href}")
    
    print(f"\nTotal PDFs found: {len(pdf_links)}")
    return pdf_links


def download_pdf(
    filename: str,
    url: str,
    output_dir: str,
    driver
) -> bool:
    """
    Downloads PDF using cookies from Selenium session.
    Reuses browser session cookies to bypass auth/bot checks.
    """
    output_path = Path(output_dir) / filename
    
    if output_path.exists():
        print(f"  [SKIP] Already exists: {filename}")
        return True
    
    try:
        # Extract cookies from Selenium session
        selenium_cookies = driver.get_cookies()
        session = requests.Session()
        
        for cookie in selenium_cookies:
            session.cookies.set(
                cookie["name"],
                cookie["value"]
            )
        
        # Use same headers as browser
        headers = {
            "User-Agent": driver.execute_script(
                "return navigator.userAgent"
            ),
            "Referer": BASE_URL,
        }
        
        response = session.get(
            url,
            headers=headers,
            timeout=30,
            stream=True,
            verify=True
        )
        response.raise_for_status()
        
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(
                chunk_size=8192
            ):
                if chunk:
                    f.write(chunk)
        
        size_kb = output_path.stat().st_size / 1024
        print(f"  [OK] {filename} ({size_kb:.1f} KB)")
        return True
        
    except Exception as e:
        print(f"  [FAIL] {filename}: {e}")
        return False


def scrape_all_pdfs():
    print("="*60)
    print("TENNCARE PDF SCRAPER — SELENIUM MODE")
    print("="*60)
    
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    print(f"\nSaving PDFs to: {OUTPUT_DIR}/\n")
    
    driver = get_driver()
    
    try:
        # Get all PDF links via browser
        pdf_links = get_pdf_links(driver)
        
        if not pdf_links:
            print("No PDFs found. Check the URL.")
            return
        
        # Download each PDF
        print("\nDownloading PDFs...")
        print("-"*60)
        
        success = 0
        failed = 0
        failed_files = []
        
        for filename, url in pdf_links:
            result = download_pdf(
                filename, url, OUTPUT_DIR, driver
            )
            if result:
                success += 1
            else:
                failed += 1
                failed_files.append(filename)
            
            # Polite delay
            time.sleep(1.5)
        
        # Summary
        print("\n" + "="*60)
        print("SCRAPE COMPLETE")
        print(f"  Downloaded: {success}")
        print(f"  Failed:     {failed}")
        
        if failed_files:
            print("\n  Failed files:")
            for f in failed_files:
                print(f"    - {f}")
        
        print(f"\n  Location: {OUTPUT_DIR}/")
        print("\nNext step: python ingest.py")
        print("="*60)
        
    finally:
        driver.quit()


if __name__ == "__main__":
    scrape_all_pdfs()