"""
PDF Metadata Extractor

Extracts metadata from PDF documents including:
- Title, Author, Subject, Keywords
- ISBN (from filename or PDF metadata)
- Page count
- Creation date
"""

import os
import re
import logging
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


def extract_pdf_metadata(file_path: str) -> Dict[str, Any]:
    """
    Extract metadata from a PDF file.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        Dictionary containing extracted metadata:
        - title: Document title
        - author: Author name(s)
        - subject: Document subject
        - keywords: Keywords list
        - isbn: ISBN if found
        - page_count: Number of pages
        - creation_date: When PDF was created
        - producer: PDF producer software
    """
    metadata = {
        "title": None,
        "author": None,
        "subject": None,
        "keywords": [],
        "isbn": None,
        "page_count": 0,
        "creation_date": None,
        "producer": None,
        "file_name": os.path.basename(file_path),
    }
    
    # Try to extract ISBN from filename (common pattern: 978-X-XXX-XXXXX-X)
    isbn_from_filename = extract_isbn_from_string(os.path.basename(file_path))
    if isbn_from_filename:
        metadata["isbn"] = isbn_from_filename
    
    try:
        from pypdf import PdfReader
        
        reader = PdfReader(file_path)
        
        # Get page count
        metadata["page_count"] = len(reader.pages)
        
        # Extract PDF metadata
        if reader.metadata:
            pdf_meta = reader.metadata
            
            # Title
            if pdf_meta.title:
                metadata["title"] = clean_metadata_string(pdf_meta.title)
            
            # Author
            if pdf_meta.author:
                metadata["author"] = clean_metadata_string(pdf_meta.author)
            
            # Subject
            if pdf_meta.subject:
                metadata["subject"] = clean_metadata_string(pdf_meta.subject)
            
            # Keywords (often comma or semicolon separated)
            if hasattr(pdf_meta, 'keywords') and pdf_meta.keywords:
                keywords_str = clean_metadata_string(pdf_meta.keywords)
                if keywords_str:
                    # Split by comma or semicolon
                    keywords = re.split(r'[,;]', keywords_str)
                    metadata["keywords"] = [k.strip() for k in keywords if k.strip()]
            
            # Producer
            if pdf_meta.producer:
                metadata["producer"] = clean_metadata_string(pdf_meta.producer)
            
            # Creation date
            if pdf_meta.creation_date:
                try:
                    # PDF dates are often in format: D:YYYYMMDDHHmmSS
                    date_str = str(pdf_meta.creation_date)
                    if date_str.startswith('D:'):
                        date_str = date_str[2:]
                    # Parse first 8 chars as YYYYMMDD
                    if len(date_str) >= 8:
                        metadata["creation_date"] = date_str[:8]
                except:
                    pass
            
            # Try to find ISBN in metadata
            # Some PDFs have custom metadata fields
            for key in ['/ISBN', '/isbn', 'ISBN', 'isbn']:
                if hasattr(pdf_meta, 'get') and pdf_meta.get(key):
                    isbn = extract_isbn_from_string(str(pdf_meta.get(key)))
                    if isbn:
                        metadata["isbn"] = isbn
                        break
        
        # If no title from metadata, try to extract from first page
        if not metadata["title"]:
            try:
                first_page_text = reader.pages[0].extract_text()[:500]
                # First non-empty line is often the title
                lines = [l.strip() for l in first_page_text.split('\n') if l.strip()]
                if lines and len(lines[0]) < 200:  # Reasonable title length
                    metadata["title"] = lines[0]
            except:
                pass
        
        # Try to extract ISBN from document text if not found
        if not metadata["isbn"]:
            try:
                # Check first few pages for ISBN
                for page in reader.pages[:5]:
                    text = page.extract_text()
                    isbn = extract_isbn_from_string(text)
                    if isbn:
                        metadata["isbn"] = isbn
                        break
            except:
                pass
                
        logger.info(f"[METADATA] Extracted from {metadata['file_name']}: "
                   f"title='{metadata['title'][:30] if metadata['title'] else 'N/A'}...', "
                   f"author='{metadata['author'] or 'N/A'}', "
                   f"isbn='{metadata['isbn'] or 'N/A'}', "
                   f"pages={metadata['page_count']}")
                
    except ImportError:
        logger.warning("[METADATA] pypdf not installed, skipping PDF metadata extraction")
    except Exception as e:
        logger.warning(f"[METADATA] Error extracting PDF metadata: {e}")
    
    return metadata


def extract_isbn_from_string(text: str) -> Optional[str]:
    """
    Extract ISBN-10 or ISBN-13 from a string.
    
    Patterns:
    - ISBN-13: 978-X-XXX-XXXXX-X or 9780000000000
    - ISBN-10: X-XXX-XXXXX-X or 0000000000
    """
    if not text:
        return None
    
    # ISBN-13 pattern (with or without hyphens)
    isbn13_patterns = [
        r'(?:ISBN[:\s-]?)?(?:13[:\s-]?)?(97[89][-\s]?\d[-\s]?\d{3}[-\s]?\d{5}[-\s]?\d)',
        r'(?:ISBN[:\s-]?)?(?:13[:\s-]?)?(97[89]\d{10})',
    ]
    
    for pattern in isbn13_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            isbn = re.sub(r'[-\s]', '', match.group(1))
            if len(isbn) == 13 and isbn.isdigit():
                return format_isbn(isbn)
    
    # ISBN-10 pattern
    isbn10_patterns = [
        r'(?:ISBN[:\s-]?)?(?:10[:\s-]?)?(\d[-\s]?\d{3}[-\s]?\d{5}[-\s]?[\dXx])',
        r'(?:ISBN[:\s-]?)?(?:10[:\s-]?)?(\d{9}[\dXx])',
    ]
    
    for pattern in isbn10_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            isbn = re.sub(r'[-\s]', '', match.group(1)).upper()
            if len(isbn) == 10:
                return isbn
    
    return None


def format_isbn(isbn: str) -> str:
    """Format ISBN-13 with hyphens: 978-X-XXX-XXXXX-X"""
    if len(isbn) == 13:
        return f"{isbn[:3]}-{isbn[3]}-{isbn[4:7]}-{isbn[7:12]}-{isbn[12]}"
    return isbn


def clean_metadata_string(value: Any) -> Optional[str]:
    """Clean and normalize metadata string values."""
    if value is None:
        return None
    
    # Convert to string
    s = str(value).strip()
    
    # Remove common PDF encoding artifacts
    s = s.replace('\x00', '')
    
    # Remove excessive whitespace
    s = ' '.join(s.split())
    
    return s if s else None


def get_document_info_string(metadata: Dict[str, Any]) -> str:
    """
    Create a human-readable document info string for display.
    
    Example output:
    "978-3-031-94687-5 | Agent AI for Finance by Chen & Takamura (92 pages)"
    """
    parts = []
    
    if metadata.get("isbn"):
        parts.append(metadata["isbn"])
    
    title = metadata.get("title")
    author = metadata.get("author")
    
    if title and author:
        # Shorten author if too long
        if len(author) > 30:
            author = author.split(',')[0] + " et al."
        parts.append(f"{title[:50]} by {author}")
    elif title:
        parts.append(title[:60])
    elif metadata.get("file_name"):
        parts.append(metadata["file_name"])
    
    if metadata.get("page_count"):
        parts.append(f"({metadata['page_count']} pages)")
    
    return " | ".join(parts) if parts else metadata.get("file_name", "Unknown document")
